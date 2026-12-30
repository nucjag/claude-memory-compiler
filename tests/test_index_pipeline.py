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
        "## [2026-12-29T20:00:00] compile | daily/2026-12-29.md\\n", encoding="utf-8"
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

async def model(prompt, cwd, *, writable):
    if writable:
        assert "# Nested topic" in prompt
        assert "titles and aliases" in prompt
        assert "index_section" in prompt
        path = query.QA_DIR / "nested" / "how.md"
        path.parent.mkdir(parents=True)
        path.write_text({NESTED.replace("Nested topic", "Q&A topic")!r}, encoding="utf-8")
        return LLMResult(ok=True, provider="test", text="Answer")
    assert "[[architecture/layers/topic]]" in prompt
    assert "stale index" not in prompt
    return LLMResult(ok=True, provider="test", text="[[architecture/layers/topic]]")

query._run_codex = model
assert asyncio.run(query.run_query("How?", file_back=True)) == ("Answer", 1, 1)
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
