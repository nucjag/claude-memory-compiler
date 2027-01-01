"""Exercise index generation through the existing command entry points without an LLM."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
STALE_INDEX = "# Knowledge Base Index\n\n<!-- Generated from article frontmatter by wiki_index.py. -->\n\nstale index\n"
NESTED = """---
title: Nested topic
summary: A nested summary
index_section: Topics
---
# Nested topic
"""


def run(wiki, *arguments):
    return subprocess.run(
        [sys.executable, *arguments],
        env={
            **os.environ,
            "CLAUDE_PROJECT_ROOT": str(wiki),
            "CLAUDE_WIKI_ROOT": str(wiki),
            "PYTHONPATH": str(SCRIPTS),
            "LLM_PROVIDER_ORDER": "codex,local",
            "CLAUDE_WIKI_SEMANTIC": "0",
            "CLAUDE_WIKI_RERANK": "0",
        },
        cwd=wiki,
        capture_output=True,
        encoding="utf-8",
        timeout=15,
        check=False,
    )


def article(wiki, name, content=NESTED):
    path = wiki / "knowledge" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


@pytest.mark.parametrize("valid", [True, False])
def test_compile_rebuilds_before_provider_and_before_success(tmp_path, valid):
    nested = article(tmp_path, "architecture/layers/topic.md")
    index = article(tmp_path, "index.md", STALE_INDEX)
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2026-12-29.md"
    source.write_text("# Daily log\n", encoding="utf-8")
    generated = (
        NESTED.replace("Nested topic", "New topic").replace("A nested summary", "New summary")
        if valid else "---\ntitle: [\n---\n# Invalid\n"
    )

    result = run(tmp_path, "-c", f"""
import compile
from llm_client import LLMResult

async def model(*, prompt, **kwargs):
    assert {str(nested)!r} in prompt
    assert "[[architecture/layers/topic]]" in prompt
    assert "stale index" not in prompt
    assert "index_section" in prompt
    assert "do not write or edit that file" in prompt
    (compile.KNOWLEDGE_DIR / "new.md").write_text({generated!r}, encoding="utf-8")
    (compile.KNOWLEDGE_DIR / "log.md").write_text(
        next(line.strip() for line in prompt.splitlines() if line.lstrip().startswith("## [") and "(topic " in line) + "\\n",
        encoding="utf-8",
    )
    return LLMResult(ok=True, provider="test")

compile.run_compile_with_fallback = model
compile.main()
""")
    manifest = tmp_path / "knowledge/compiled-daily.json"
    if valid:
        assert result.returncode == 0, result.stderr
        assert "[[new]]" in index.read_text(encoding="utf-8")
        assert source.name in manifest.read_text(encoding="utf-8")
    else:
        assert result.returncode == 2, result
        assert "INDEX_REBUILD_FAILED" in result.stderr
        assert "[[new]]" not in index.read_text(encoding="utf-8")
        assert not manifest.exists()


def test_noop_compile_migrates_legacy_summary_without_a_provider(tmp_path):
    path = article(tmp_path, "architecture/layers/topic.md", "# Nested topic\n\nAn article.")
    index = article(tmp_path, "index.md", """# Knowledge Base Index

## Architecture

| Article | Summary | Compiled From | Updated |
| --- | --- | --- | --- |
| [[architecture/layers/topic]] | An established description | | |
""")
    dry_run = run(tmp_path, str(SCRIPTS / "compile.py"), "--dry-run")
    assert dry_run.returncode == 0, dry_run.stderr
    assert "summary:" not in path.read_text(encoding="utf-8")

    result = run(tmp_path, str(SCRIPTS / "compile.py"))
    assert result.returncode == 0, result.stderr
    assert "Nothing to compile" in result.stdout
    assert "An established description" in index.read_text(encoding="utf-8")
    assert "An established description" in path.read_text(encoding="utf-8")


def test_query_file_back_rebuilds_index_for_nested_selection_and_answer(tmp_path):
    article(tmp_path, "architecture/layers/topic.md")
    index = article(tmp_path, "index.md", STALE_INDEX)
    result = run(tmp_path, "-c", f"""
import asyncio
import query
from llm_client import LLMResult

calls = []

async def model(prompt, cwd, *, writable):
    calls.append(writable)
    assert writable is True
    assert "# Nested topic" in prompt
    assert "titles and aliases" in prompt
    assert "index_section" in prompt
    assert "stale index" not in prompt
    path = query.QA_DIR / "nested" / "how.md"
    path.parent.mkdir(parents=True)
    path.write_text({NESTED.replace("Nested topic", "Q&A topic")!r}, encoding="utf-8")
    return LLMResult(ok=True, provider="test", text="Answer")

query._run_codex = model
assert asyncio.run(query.run_query("Nested topic?", file_back=True)) == ("Answer", 1, 1)
assert calls == [True]
""")
    assert result.returncode == 0, result.stderr
    assert "[[qa/nested/how]]" in index.read_text(encoding="utf-8")


def test_lint_and_freshness_report_stale_index_until_manual_rebuild(tmp_path):
    article(tmp_path, "architecture/layers/topic.md")
    index = article(tmp_path, "index.md", STALE_INDEX)
    original = index.read_bytes()
    lint = run(tmp_path, str(SCRIPTS / "lint.py"), "--structural-only")
    assert lint.returncode == 1, lint.stderr
    assert "Index consistency" in lint.stdout
    assert index.read_bytes() == original

    freshness = run(tmp_path, str(SCRIPTS / "check_freshness.py"))
    assert freshness.returncode == 1, freshness.stderr
    assert "index.md" in freshness.stdout

    rebuild = run(tmp_path, str(SCRIPTS / "wiki_index.py"))
    assert rebuild.returncode == 0, rebuild.stderr
    assert run(tmp_path, str(SCRIPTS / "check_freshness.py")).returncode == 0



@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks on Windows can require privileges")
def test_index_discovery_ignores_symlinks_that_leave_knowledge(tmp_path):
    article(tmp_path, "nested/index.md")
    external = tmp_path / "secret.md"
    external.write_text("not a wiki article", encoding="utf-8")
    (tmp_path / "knowledge/linked.md").symlink_to(external)

    result = run(tmp_path, str(SCRIPTS / "wiki_index.py"))
    assert result.returncode == 0, result.stderr
    index = (tmp_path / "knowledge/index.md").read_text(encoding="utf-8")
    assert "[[nested/index]]" in index
    assert "[[linked]]" not in index


def test_catalog_rebuild_waits_for_compiler(tmp_path):
    article(tmp_path, "topic.md")
    result = run(tmp_path, "-c", f"""
import subprocess
import sys
from pathlib import Path
from utils import index_write_lock

with index_write_lock():
    child = subprocess.Popen([sys.executable, {str(SCRIPTS / 'wiki_index.py')!r}])
    try:
        child.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    else:
        raise AssertionError("rebuild must wait for the other writer")
    assert not Path("knowledge/index.md").exists()
assert child.wait(timeout=10) == 0
""")
    assert result.returncode == 0, result.stderr
    assert "[[topic]]" in (tmp_path / "knowledge/index.md").read_text(encoding="utf-8")


def test_compile_resumes_after_unverified_topic_without_marking_the_day(tmp_path):
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2026-12-29.md"
    source.write_text(
        "# Daily Log\n\n## Sessions\n\n### Session (10:00) - Orchid cultivation\n\n"
        "Orchids grow in porous bark.\n\n### Session (10:00) - Database migrations\n\n"
        "SQLite migration rolls back all statements after an error.\n",
        encoding="utf-8",
    )
    result = run(tmp_path, "-c", """
import compile
from llm_client import LLMResult

compile.now_iso = lambda: "2026-12-29T10:00:00"
calls = []

async def model(*, prompt, **kwargs):
    context = prompt.split("## Daily Log to Compile", 1)[1].split("## Your Task", 1)[0]
    header = next(line.strip() for line in prompt.splitlines() if line.lstrip().startswith("## [") and "(topic " in line)
    build_log = compile.KNOWLEDGE_DIR / "log.md"
    calls.append(header)
    if len(calls) == 1:
        assert "Orchids grow" in context and "SQLite migration" not in context
        (compile.KNOWLEDGE_DIR / "orchid.md").write_text(
            "---\\ntitle: Orchid cultivation\\nsummary: Grow orchids in bark.\\nindex_section: Topics\\n---\\n",
            encoding="utf-8",
        )
    else:
        assert "SQLite migration" in context and "Orchids grow" not in context
        assert "[[orchid]]" in prompt.split("## Current Wiki Index", 1)[1].split(
            "## Most Related Existing Articles", 1,
        )[0]
    with build_log.open("a", encoding="utf-8") as stream:
        stream.write((header + "-unverified" if len(calls) == 2 else header) + "\\n")
    return LLMResult(ok=True, provider="test")

compile.run_compile_with_fallback = model
try:
    compile.main()
except SystemExit as failure:
    assert failure.code == 2
else:
    raise AssertionError("The old pass marker was incorrectly accepted")
assert not (compile.KNOWLEDGE_DIR / "compiled-daily.json").exists()
assert not compile.load_state()["ingested"]
assert len(calls) == 2
compile.main()
assert len(calls) == 3 and len(set(calls)) == 3
assert "topic 2/2" in calls[2]
assert compile.load_state()["ingested"]["2026-12-29.md"]["hash"]
assert not compile.load_state()["compile_progress"]
""")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "COMPILE_INCOMPLETE" in result.stdout


def test_compile_reuses_verified_prefix_after_k1011_tail_edit_and_rejects_incompatible_journal(
    tmp_path,
):
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2027-01-01.md"
    source.write_text(
        "K10.11: the owner decided to wait for K10.8c before review and merge.\n"
        "---TOPIC---\n"
        "K10.11: the assistant proposed splitting engineering and final acceptance. "
        "The owner had not agreed to this proposal.\n",
        encoding="utf-8",
    )
    result = run(tmp_path, "-c", """
import hashlib
import re

import compile
from llm_client import LLMResult

name = "2027-01-01.md"
source = compile.DAILY_DIR / name
compile.now_iso = lambda: "2027-01-01T03:33:00"
compile.split_topics = lambda text: text.split("---TOPIC---")
calls = []
mode = "first"

async def provider(*, prompt, **kwargs):
    global mode
    context = prompt.split("## Daily Log to Compile", 1)[1].split("## Your Task", 1)[0]
    header = next(line.strip() for line in prompt.splitlines() if line.lstrip().startswith("## [") and "(topic " in line)
    match = re.search(r"\\(topic (\\d+)/(\\d+),", header)
    calls.append((match.group(1), context, prompt))
    number = int(match.group(1))
    if mode == "first":
        assert number == 1 and "decided to wait for K10.8c" in context
        (compile.KNOWLEDGE_DIR / "k10.md").write_text(
            "---\\ntitle: K10.11 delivery decision\\nsummary: K10.11 wait for K10.8c before review.\\nindex_section: Decisions\\n---\\n# K10.11\\n",
            encoding="utf-8",
        )
        with (compile.KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as stream:
            stream.write(header + "\\n")
        mode = "fail_tail"
        return LLMResult(ok=True, provider="test")
    if mode == "fail_tail":
        assert number == 2 and "owner had not agreed" in context
        return LLMResult(ok=False, provider="test", error_type="SIMULATED_FAILURE")
    if mode == "approved_tail":
        assert number == 2
        assert "K10.11" in context and "owner explicitly approved the split" in context
        assert "decided to wait for K10.8c before review" not in context
        assert "K10.12 owns final acceptance" in context
        assert "wait for K10.8c before review" in prompt
        with (compile.KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as stream:
            stream.write(header + "\\n")
        return LLMResult(ok=True, provider="test")
    if number == 1:
        assert "decided to wait for K10.8c" in context
        with (compile.KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as stream:
            stream.write(header + "\\n")
        return LLMResult(ok=True, provider="test")
    return LLMResult(ok=False, provider="test", error_type="SIMULATED_INCOMPATIBLE_JOURNAL")

compile.run_compile_with_fallback = provider
try:
    compile.main()
except SystemExit as failure:
    assert failure.code == 2
else:
    raise AssertionError("The simulated tail failure did not stop the compile")
state = compile.load_state()
progress = state["compile_progress"][name]
assert len(progress["topics"]) == 2 and len(progress["completed"]) == 1
trusted_header = progress["completed"][0]["header"]

source.write_text(
    "K10.11: the owner decided to wait for K10.8c before review and merge.\\n"
    "---TOPIC---\\n"
    "K10.11: the assistant proposed splitting engineering and final acceptance. "
    "Later the owner explicitly approved the split, while K10.8c remains paused and "
    "K10.12 owns final acceptance.\\n",
    encoding="utf-8",
)
mode = "approved_tail"
compile.main()
assert [number for number, _, _ in calls] == ["1", "2", "2"]
assert calls[-1][1].find("owner explicitly approved the split") >= 0
state = compile.load_state()
assert not state["compile_progress"] and name in state["ingested"]

old_topics = [hashlib.sha256(topic.encode("utf-8")).hexdigest() for topic in compile.split_topics(source.read_text())]
state["compile_progress"][name] = {
    "topics": old_topics,
    "completed": [{"header": trusted_header, "cost_usd": 0, "provider": "test"}],
}
compile.write_json(compile.STATE_FILE, state)
source.write_text(source.read_text() + "---TOPIC---\\nA third section changes the topic count.\\n", encoding="utf-8")
mode = "incompatible"
try:
    compile.main()
except SystemExit as failure:
    assert failure.code == 2
else:
    raise AssertionError("The simulated incompatible journal did not stop the compile")
assert [number for number, _, _ in calls[-2:]] == ["1", "2"]
assert "decided to wait for K10.8c" in calls[-2][1]
assert "Later the owner explicitly approved the split" in calls[-1][1]

current_topics = compile.split_topics(source.read_text())
current_hashes = [hashlib.sha256(topic.encode("utf-8")).hexdigest() for topic in current_topics]
first_header = "## [2027-01-01T03:34:00] compile | daily/" + name + " (topic 1/3, " + "a" * 32 + ")"
second_header = "## [2027-01-01T03:35:00] compile | daily/" + name + " (topic 2/3, " + "b" * 32 + ")"
with (compile.KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as stream:
    stream.write(second_header + "\\n" + first_header + "\\n")
state = compile.load_state()
state["compile_progress"][name] = {
    "topics": current_hashes,
    "completed": [
        {"header": first_header, "cost_usd": 0, "provider": "test"},
        {"header": second_header, "cost_usd": 0, "provider": "test"},
    ],
}
compile.write_json(compile.STATE_FILE, state)
try:
    compile.main()
except SystemExit as failure:
    assert failure.code == 2
else:
    raise AssertionError("The out-of-order confirmation journal was accepted")
assert [number for number, _, _ in calls[-1:]] == ["2"]
""")
    assert result.returncode == 0, result.stdout + result.stderr


def test_query_calls_readonly_provider_once_and_preserves_wiki(tmp_path):
    article(tmp_path, "architecture/layers/topic.md")
    index = article(tmp_path, "index.md", STALE_INDEX)
    result = run(tmp_path, "-c", """
import asyncio
import query
from llm_client import LLMResult

calls = []

async def model(prompt, cwd, *, writable):
    calls.append(writable)
    assert "# Nested topic" in prompt
    assert "architecture/layers/topic.md" in prompt
    assert "stale index" not in prompt
    return LLMResult(ok=True, provider="test", text="Answer [[architecture/layers/topic]]")

query._run_codex = model
assert asyncio.run(query.run_query("Nested topic?")) == (
    "Answer [[architecture/layers/topic]]", 1, 1,
)
assert calls == [False]
assert "No relevant articles" in asyncio.run(query.run_query("porcupine", file_back=True))[0]
assert calls == [False]
""")
    assert result.returncode == 0, result.stdout + result.stderr
    assert index.read_text(encoding="utf-8") == STALE_INDEX
    assert not (index.parent / "qa").exists()
    assert not (index.parent / "log.md").exists()
    assert "WIKI_QUERY story=unknown selected=1 total=1" in (
        tmp_path / ".sdd/token-usage.log"
    ).read_text(encoding="utf-8")


@pytest.mark.parametrize("saved_manifest", [False, True])
def test_compile_recovers_after_interrupted_manifest_publication(tmp_path, saved_manifest):
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2026-12-29.md"
    source.write_text(
        "## Orchid cultivation\n\nOrchids grow in porous bark.\n\n"
        "## Database migrations\n\nSQLite rolls back a failed migration.\n",
        encoding="utf-8",
    )
    result = run(tmp_path, "-c", f"""
import sys
import compile
from llm_client import LLMResult

calls = []
name = "2026-12-29.md"

async def model(*, prompt, **kwargs):
    header = next(
        line.strip() for line in prompt.splitlines()
        if line.lstrip().startswith("## [") and "(topic " in line
    )
    calls.append(header)
    with (compile.KNOWLEDGE_DIR / "log.md").open("a", encoding="utf-8") as stream:
        stream.write(header + "\\n")
    return LLMResult(ok=True, provider="test", cost_usd=0.25)

save_manifest = compile.save_compiled_daily

def interrupted(files):
    if {saved_manifest!r}:
        save_manifest(files)
    raise OSError("manifest publication interrupted")

compile.run_compile_with_fallback = model
compile.save_compiled_daily = interrupted
try:
    compile.main()
except OSError as failure:
    assert str(failure) == "manifest publication interrupted"
else:
    raise AssertionError("Manifest failure did not interrupt compile")
manifest = compile.KNOWLEDGE_DIR / "compiled-daily.json"
assert manifest.exists() is {saved_manifest!r}
state = compile.load_state()
assert name not in state["ingested"]
assert state["total_cost"] == 0
assert len(state["compile_progress"][name]["completed"]) == len(calls) == 2

compile.save_compiled_daily = save_manifest
compile.main()
assert len(calls) == 2
assert compile.load_compiled_daily()[name] == compile.file_hash(compile.DAILY_DIR / name)
state = compile.load_state()
assert state["total_cost"] == 0.5
assert state["ingested"][name]["cost_usd"] == 0.5
assert not state["compile_progress"]

compile.main()
assert len(calls) == 2 and compile.load_state()["total_cost"] == 0.5
sys.argv[1:] = ["--all"]
compile.main()
assert len(calls) == 4 and compile.load_state()["total_cost"] == 1.0
sys.argv[1:] = ["--file", name]
compile.main()
assert len(calls) == 6 and compile.load_state()["total_cost"] == 1.5
""")
    assert result.returncode == 0, result.stdout + result.stderr
