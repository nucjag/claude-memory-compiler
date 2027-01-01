"""Exercise bounded related-article context through the compile entry point."""

import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_compile_renders_eight_articles_with_one_large_excerpt(tmp_path):
    knowledge = tmp_path / "knowledge" / "concepts"
    knowledge.mkdir(parents=True)
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2026-12-29.md"
    needles = [
        "cerulean cobalt",
        "saffron",
        "hazelnut",
        "jasmine",
        "lavender",
        "rosemary",
        "juniper",
        "tamarind",
        "vermilion",
    ]
    for index, needle in enumerate(needles):
        article = (
            f"---\ntitle: Topic {index}\nsummary: Context for topic {index}.\n"
            f"index_section: Topics\n---\n# Topic {index}\n\n"
            f"## Relevant detail\n\nThis article documents {needle} in detail.\n"
        )
        if index == 0:
            article += "\n## Extensive background\n\n" + "General background information.\n" * 3_000
            assert len(article) > 60_000
        (knowledge / f"topic-{index}.md").write_text(article, encoding="utf-8")
    source.write_text("# Daily log\n\n[[concepts/topic-0]]\n" + "\n".join(needles), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import re

import compile
from llm_client import LLMResult

async def provider(*, prompt, **kwargs):
    block = prompt.split("## Most Related Existing Articles\\n\\n", 1)[1]
    block = block.split("\\n\\n## All Existing Article Paths\\n", 1)[0]
    instructions, rendered = block.split("\\n\\n", 1)
    paths = re.findall(r"^### (.+\\.md)$", rendered, re.MULTILINE)
    assert paths[0] == "concepts/topic-0.md", paths
    assert len(paths) == len(set(paths)) == 8, paths
    assert len(rendered) <= 60_000
    first, small = rendered.split("\\n### ", 1)
    assert "excerpt" in first.lower()
    assert "This article documents cerulean cobalt in detail." in first
    assert "This article documents " in small
    assert "Entries without that marker contain the full text." in instructions
    assert "Open the full original with the Read tool before editing or linking" in instructions
    assert "Never replace an article based on an excerpt." in instructions
    (compile.KNOWLEDGE_DIR / "log.md").write_text(
        next(line.strip() for line in prompt.splitlines() if line.lstrip().startswith("## [") and "(topic " in line) + "\\n",
        encoding="utf-8",
    )
    return LLMResult(ok=True, provider="test")

compile.run_compile_with_fallback = provider
compile.main()
""",
        ],
        env={
            **os.environ,
            "CLAUDE_PROJECT_ROOT": str(tmp_path),
            "CLAUDE_WIKI_ROOT": str(tmp_path),
            "CLAUDE_WIKI_SEMANTIC": "0",
            "CLAUDE_WIKI_RERANK": "0",
            "PYTHONPATH": str(SCRIPTS),
        },
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Provider: test" in result.stdout
    assert "2026-12-29.md" in (knowledge.parent / "compiled-daily.json").read_text(encoding="utf-8")


def test_compile_prompt_preserves_k1011_decision_evolution_and_evidence(tmp_path):
    daily = tmp_path / "daily"
    daily.mkdir()
    source = daily / "2027-01-01.md"
    source.write_text(
        "# Daily Log\n\n## Sessions\n\n### Session (03:33) — K10.11\n\n"
        "The owner said to wait for K10.8c before review and merge. The assistant proposed "
        "splitting engineering from final acceptance, and the owner had not agreed yet.\n\n"
        "### Session (later) — K10.11 decision\n\n"
        "The owner explicitly approved the split. K10.11 can proceed after its own checks, "
        "while K10.8c stays paused and K10.12 owns final acceptance.\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import compile
from llm_client import LLMResult

async def provider(*, prompt, **kwargs):
    assert "the owner had not agreed yet" in prompt
    assert "The owner explicitly approved the split" in prompt
    assert "K10.8c stays paused and K10.12 owns final acceptance" in prompt
    assert "Distinguish reported facts, proposals, explicit decisions, conditional agreement" in prompt
    assert "An acknowledgment of information is not consent" in prompt
    assert "Include the reason and conditions only when the source states them" in prompt
    assert "Do not invent a reason," in prompt and "source, condition, assent, or cancellation" in prompt
    assert "A measurement at another time cannot establish that a goal was met" in prompt
    assert "never keep the old and the new version side by side" in prompt
    header = next(line.strip() for line in prompt.splitlines() if line.lstrip().startswith("## [") and "(topic " in line)
    (compile.KNOWLEDGE_DIR / "log.md").write_text(header + "\\n", encoding="utf-8")
    return LLMResult(ok=True, provider="test")

compile.run_compile_with_fallback = provider
compile.main()
""",
        ],
        env={
            **os.environ,
            "CLAUDE_PROJECT_ROOT": str(tmp_path),
            "CLAUDE_WIKI_ROOT": str(tmp_path),
            "CLAUDE_WIKI_SEMANTIC": "0",
            "CLAUDE_WIKI_RERANK": "0",
            "PYTHONPATH": str(SCRIPTS),
        },
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Provider: test" in result.stdout
