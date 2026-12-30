"""Regression tests for indexing the article tree without an existing index."""

from pathlib import Path

import pytest


@pytest.fixture
def wiki(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import config
    import utils
    import wiki_index

    monkeypatch.setattr(config, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(utils, "STATE_DIR", tmp_path / ".runtime")
    return wiki_index


def write(root, relative, content):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_rebuild_from_articles_is_deterministic(wiki, tmp_path):
    a = write(
        tmp_path,
        "domains/sub/a.md",
        "---\ntitle: Page A\nsummary: left | right\nindex_section: ''\n"
        "sources: [daily/2026-12-29.md, daily/2026-12-30.md]\n"
        "updated: 2026-12-30\n---\n# Ignored title\n",
    )
    write(tmp_path, "domains/sub/z.md", "# Page Z\n")
    write(tmp_path, "domains/sub/index.md", "# Nested Index\n")
    write(tmp_path, "log.md", "# Excluded Log\n")
    index = tmp_path / "index.md"
    original = a.read_bytes()

    assert wiki.rebuild_index() is True
    generated = index.read_text()
    assert wiki.INDEX_MARKER in generated
    assert (
        r"| [[domains/sub/a]] | left \| right | daily/2026-12-29.md, daily/2026-12-30.md | 2026-12-30 |"
        in generated
    )
    assert generated.index("[[domains/sub/a]]") < generated.index("## Sub")
    assert "| [[domains/sub/z]] | Page Z |" in generated
    assert "| [[domains/sub/index]] | Nested Index |" in generated
    assert "[[log]]" not in generated
    stat = index.stat()
    assert wiki.rebuild_index() is False
    assert index.stat() == stat
    assert a.read_bytes() == original
    assert wiki.check_index() == []


def test_reports_missing_extra_duplicate_broken_and_alias_conflict(wiki, tmp_path):
    write(tmp_path, "concepts/a.md", "---\ntitle: Same Name\n---\n# A\n")
    write(tmp_path, "special/b.md", "---\naliases: [same name, b]\n---\n# B\n")
    write(
        tmp_path,
        "index.md",
        f"# Index\n{wiki.TABLE_HEADER}\n{wiki.TABLE_RULE}\n"
        "| [[concepts/a]] | left \\| right | | |\n"
        "| [[concepts/a]] | repeated | | |\n"
        "| [[absent]] | broken | | |\n",
    )
    checks = {(issue["check"], issue["severity"]) for issue in wiki.check_index()}
    assert checks == {
        ("index_missing", "error"),
        ("index_extra", "error"),
        ("index_duplicate", "error"),
        ("index_broken_link", "error"),
        ("index_name_collision", "warning"),
    }


def test_generated_index_detects_metadata_drift_and_uses_qa_fields(wiki, tmp_path):
    article = write(
        tmp_path,
        "qa/answer.md",
        "---\nsummary: Current description\nindex_section: Answers\n"
        'consulted: ["[[concepts/a]]"]\nfiled: 2026-12-30\n---\n# Answer\n',
    )
    assert wiki.rebuild_index()
    index = tmp_path / "index.md"
    assert "| [[qa/answer]] | Current description | [[concepts/a]] | 2026-12-30 |" in (
        index.read_text()
    )
    article.write_text(article.read_text().replace("Current description", "Edited description"))
    assert [(issue["check"], issue["severity"]) for issue in wiki.check_index()] == [
        ("index_stale", "error")
    ]
    assert wiki.rebuild_index()
    assert wiki.check_index() == []


def test_external_symlink_is_not_read_or_indexed(wiki, tmp_path, tmp_path_factory):
    external = write(tmp_path_factory.mktemp("external"), "other.md", "---\nbroken yaml\n")
    link = tmp_path / "link.md"
    link.symlink_to(external)

    assert wiki.rebuild_index()
    index = tmp_path / "index.md"
    assert "[[link]]" not in index.read_text()
    assert wiki.check_index() == []


def test_knowledge_root_outside_wiki_is_rejected(wiki, tmp_path, monkeypatch):
    external = write(tmp_path, "outside/index.md", "# External index\n")
    knowledge = tmp_path / "wiki" / "knowledge"
    knowledge.parent.mkdir()
    knowledge.symlink_to(external.parent, target_is_directory=True)
    monkeypatch.setattr(wiki.config, "KNOWLEDGE_DIR", knowledge)

    with pytest.raises(wiki.IndexMetadataError, match="outside the wiki"):
        wiki.rebuild_index()
    assert wiki.check_index()[0]["check"] == "index_metadata"
    assert external.read_text() == "# External index\n"


def test_cli_blocks_overwriting_legacy_metadata(wiki, tmp_path, capsys):
    write(tmp_path, "topics/topic.md", "# Article title\n")
    old_text = (
        f"# Index\n{wiki.TABLE_HEADER}\n{wiki.TABLE_RULE}\n"
        "| [[topics/topic]] | Legacy description | | |\n"
    )
    index = write(tmp_path, "index.md", old_text)

    assert wiki.main([]) == 1
    assert "migrate_index.py --apply" in capsys.readouterr().err
    assert index.read_text() == old_text


@pytest.mark.parametrize(("argument", "code"), [("--help", 0), ("--bad", 2)])
def test_cli_options_do_not_rebuild_index(wiki, tmp_path, argument, code):
    write(tmp_path, "topics/topic.md", "# Article title\n")
    content = f"# Knowledge Base Index\n\n{wiki.INDEX_MARKER}\n"
    index = write(tmp_path, "index.md", content)
    before = index.stat()

    with pytest.raises(SystemExit) as result:
        wiki.main([argument])

    assert result.value.code == code
    assert index.read_text() == content
    assert index.stat().st_mtime_ns == before.st_mtime_ns
    assert not (tmp_path / ".runtime").exists()


@pytest.mark.parametrize(
    ("content", "detail"),
    [
        ("---\nsummary: [unfinished\n---\n", "Invalid YAML"),
        ("---\nmissing terminator\n", "closing delimiter"),
        ("---\n- item\n---\n", "must be a mapping"),
        ("---\nupdated: 2026-13-30\n---\n", "Invalid YAML"),
        ("---\nsummary: first\nsummary: repeated\n---\n", "Duplicate YAML key 'summary'"),
        ("---\nextra: {nested: first, nested: repeated}\n---\n", "Duplicate YAML key 'nested'"),
    ],
)
def test_invalid_frontmatter_preserves_existing_index(wiki, tmp_path, capsys, content, detail):
    original = f"# Knowledge Base Index\n\n{wiki.INDEX_MARKER}\n"
    index = write(tmp_path, "index.md", original)
    write(tmp_path, "topics/broken.md", content)
    with pytest.raises(wiki.IndexMetadataError, match=f"topics/broken.md: .*{detail}"):
        wiki.rebuild_index()
    assert wiki.main([]) == 1
    assert detail in capsys.readouterr().err
    assert index.read_text() == original
    assert any(issue["check"] == "index_metadata" for issue in wiki.check_index())
