"""Legacy migration must validate every matched article before replacing any file."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "migrate_index.py"
ROW = "| [[projects/nested/one]] | Описание: A \\| B | daily/a.md | 2026-01-02 |\n"
SECOND = "| [[two]] | Other | source | 2026-01-02 |\n"


def run_cli(knowledge, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env={**os.environ, "CLAUDE_WIKI_ROOT": str(knowledge.parent)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def wiki(tmp_path):
    knowledge = tmp_path / "knowledge"
    (knowledge / "projects/nested").mkdir(parents=True)
    (knowledge / "projects/nested/one.md").write_bytes(
        b"---\r\ntitle: 'Title'  # comment\r\ntags: [a, b]\r\n---\r\n# Title\r\n"
    )
    (knowledge / "two.md").write_text("# Plain article\n\nBody\n")
    (knowledge / "index.md").write_text(
        "# Index\n| Article | Summary | Compiled From | Updated |\n|---|---|---|---|\n"
        + ROW
        + "\n## Other: 'group'\n"
        + SECOND
    )
    return knowledge


def test_dry_run_then_apply_preserves_bytes_and_is_idempotent(wiki):
    one = wiki / "projects/nested/one.md"
    two = wiki / "two.md"
    missing = wiki / "absent.md"
    missing.write_text("# Unindexed\n")
    before = one.read_bytes()
    plain = two.read_bytes()
    dry = run_cli(wiki)
    assert dry.returncode == 0 and "2 article" in dry.stdout
    assert not (wiki.parent / ".runtime").exists()
    assert one.read_bytes() == before and two.read_bytes() == plain
    result = run_cli(wiki, "--apply")
    assert result.returncode == 0, result.stderr
    assert (wiki.parent / ".runtime/wiki-index.lock").is_file()
    expected = 'summary: "Описание: A | B"\r\nindex_section: ""\r\nsources: ["daily/a.md"]\r\nupdated: "2026-01-02"\r\n'.encode()
    assert one.read_bytes() == before[:5] + expected + before[5:]
    assert two.read_bytes().endswith(plain)
    assert yaml.safe_load(two.read_text().split("---")[1]) == {
        "summary": "Other",
        "index_section": "Other: 'group'",
        "sources": ["source"],
        "updated": "2026-01-02",
    }
    assert missing.read_text() == "# Unindexed\n"
    again = run_cli(wiki, "--apply")
    assert again.returncode == 0 and "0 article" in again.stdout


def test_existing_values_take_precedence(wiki):
    one = wiki / "projects/nested/one.md"
    one.write_text(
        "---\nsources: [original]\nupdated: 2021-01-01\nsummary: 'custom' # retain\n---\n# One\n"
    )
    two = wiki / "two.md"
    two.write_text('---\nindex_section: ""\n---\n# Two\n')
    assert run_cli(wiki, "--apply").returncode == 0
    assert (
        one.read_text()
        == """---
index_section: ""
sources: [original]\nupdated: 2021-01-01\nsummary: 'custom' # retain
---
# One
"""
    )
    assert (
        two.read_text()
        == '---\nsummary: "Other"\nsources: ["source"]\nupdated: "2026-01-02"\nindex_section: ""\n---\n# Two\n'
    )


@pytest.mark.parametrize(
    "row",
    [
        SECOND + ROW,
        SECOND.replace("Other", "more | columns"),
        "| [[bad]] | summary | src | date |\n",
    ],
)
def test_ambiguous_index_stops_before_writes(wiki, row):
    one = wiki / "projects/nested/one.md"
    before = one.read_bytes()
    (wiki / "index.md").write_text(ROW + row)
    assert run_cli(wiki, "--apply").returncode != 0
    assert one.read_bytes() == before


@pytest.mark.parametrize(
    "bad", ["---\ntitle: [broken\n---", "---\nmissing: end\n", "---\ntitle: a\ntitle: b\n---"]
)
def test_broken_yaml_stops_before_writes(wiki, bad):
    one = wiki / "projects/nested/one.md"
    before = one.read_bytes()
    (wiki / "two.md").write_text(bad)
    assert run_cli(wiki, "--apply").returncode != 0
    assert one.read_bytes() == before


def test_generated_index_never_migrates_fallback_values(wiki):
    (wiki / "index.md").write_text(
        "<!-- Generated from article frontmatter by wiki_index.py. -->\n" + ROW
    )
    result = run_cli(wiki, "--apply")
    assert result.returncode == 0 and "0 article" in result.stdout


@pytest.mark.parametrize(
    "note", ["Do not overwrite this description", "### Notes", "# Other title"]
)
def test_unexpected_content_fails_before_writes(wiki, note):
    index = wiki / "index.md"
    index.write_text("# Knowledge Base Index\n" + ROW + note + "\n")
    original = {path: path.read_bytes() for path in wiki.rglob("*.md")}
    result = run_cli(wiki, "--apply")
    assert result.returncode != 0
    assert "index.md:3" in result.stderr and "Move notes to articles" in result.stderr
    assert all(path.read_bytes() == data for path, data in original.items())


def test_symlink_index_rejected_before_reading(wiki):
    outside = wiki.parent / "external.md"
    outside.write_bytes(b"\xff")
    index = wiki / "index.md"
    index.unlink()
    index.symlink_to(outside)
    result = run_cli(wiki, "--apply")
    assert result.returncode != 0 and "index.md is a symlink" in result.stderr
    assert index.is_symlink() and outside.read_bytes() == b"\xff"


@pytest.mark.parametrize("edit", ["two.md", "index.md"])
def test_concurrent_edit_after_first_replace_stops_migration(wiki, monkeypatch, edit):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    import config
    import migrate_index
    import utils

    monkeypatch.setattr(config, "KNOWLEDGE_DIR", wiki)
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", wiki)
    first = wiki / "projects/nested/one.md"
    second = wiki / "two.md"
    index = wiki / "index.md"
    changed = wiki / edit
    expected = {path: path.read_bytes() for path in (second, index)}
    expected[changed] = expected[changed].replace(b"Other", b"FRESH").replace(b"Plain", b"FRESH")
    replace = Path.replace

    def race(source, target):
        result = replace(source, target)
        if target == first:
            changed.write_bytes(expected[changed])
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", race)
        with pytest.raises(ValueError, match="changed during migration"):
            migrate_index.migrate_index(apply=True)
    assert all(path.read_bytes() == data for path, data in expected.items())
    migrated_first = first.read_bytes()
    assert migrate_index.migrate_index(apply=True) == 1
    assert first.read_bytes() == migrated_first
    assert b"FRESH" in second.read_bytes()


def test_external_knowledge_root_rejected(wiki):
    outside = wiki.parent / "outside"
    wiki.rename(outside)
    other = wiki.parent / "wiki"
    other.mkdir()
    link = other / "knowledge"
    link.symlink_to(outside, target_is_directory=True)
    before = (outside / "two.md").read_bytes()
    result = run_cli(link, "--apply")
    assert result.returncode != 0 and "outside the wiki" in result.stderr
    assert (outside / "two.md").read_bytes() == before


def test_sources_keep_ambiguous_text_and_qa_fields(wiki):
    qa = wiki / "qa/question.md"
    qa.parent.mkdir()
    qa.write_text("---\nconsulted: [concepts/original]\nfiled: 2020-01-01\n---\n# Q\n")
    (wiki / "index.md").write_text(
        ROW.replace("daily/a.md", "daily/a.md, daily/b.md")
        + SECOND.replace("source", "plan.md, section 2")
        + "| [[qa/question]] | Question | legacy | 2025-01-01 |\n"
    )
    assert run_cli(wiki, "--apply").returncode == 0
    one = wiki / "projects/nested/one.md"
    assert yaml.safe_load(one.read_text().split("---")[1])["sources"] == [
        "daily/a.md",
        "daily/b.md",
    ]
    assert yaml.safe_load((wiki / "two.md").read_text().split("---")[1])["sources"] == [
        "plan.md, section 2"
    ]
    assert "sources:" not in qa.read_text() and "updated:" not in qa.read_text()
    assert "consulted: [concepts/original]\nfiled: 2020-01-01" in qa.read_text()
