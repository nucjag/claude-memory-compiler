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
    source.write_text("# Daily log\n\n" + "\n".join(needles), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import re

import compile
from llm_client import LLMResult
from utils import select_related_articles

source = compile.DAILY_DIR / "2026-12-29.md"
log = source.read_text(encoding="utf-8")
bounded = select_related_articles(log)
assert [path.name for path in bounded] == ["topic-0.md"]

async def provider(*, prompt, **kwargs):
    block = prompt.split("## Most Related Existing Articles\\n\\n", 1)[1]
    block = block.split("\\n\\n## All Existing Article Paths\\n", 1)[0]
    instructions, rendered = block.split("\\n\\n", 1)
    paths = re.findall(r"^### (.+\\.md)$", rendered, re.MULTILINE)
    assert paths == [f"concepts/topic-{index}.md" for index in range(8)], paths
    assert len(rendered) <= 60_000
    first, small = rendered.split("### concepts/topic-1.md\\n", 1)
    assert "excerpt" in first.lower()
    assert "This article documents cerulean cobalt in detail." in first
    assert "This article documents saffron in detail." in small
    assert "Entries without that marker contain the full text." in instructions
    assert "Open the full original with the Read tool before editing or linking" in instructions
    assert "Never replace an article based on an excerpt." in instructions
    (compile.KNOWLEDGE_DIR / "log.md").write_text(
        "## [2026-12-29T20:00:00] compile | daily/2026-12-29.md\\n", encoding="utf-8"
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
