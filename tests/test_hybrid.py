"""Verify hybrid compile selection and local semantic lint without a model."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import lint
import utils

LOG_TEXT = "alpha bravo charlie delta echo foxtrot"


@pytest.fixture
def articles(tmp_path, monkeypatch):
    contents = ["alpha bravo charlie", "delta echo", "foxtrot", *["unrelated"] * 6]
    paths = [tmp_path / f"{index}.md" for index in range(len(contents))]
    for path, content in zip(paths, contents, strict=True):
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(utils, "list_all_knowledge_articles", lambda: paths)
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC", raising=False)
    return paths


def install_stub(monkeypatch, *, available=True, ranked=(), pairs=()):
    encoder = SimpleNamespace(available=Mock(return_value=available))
    semantic = SimpleNamespace(
        rank=Mock(return_value=list(ranked)),
        duplicate_pairs=Mock(return_value=list(pairs)),
    )
    monkeypatch.setitem(sys.modules, "local_bge", encoder)
    monkeypatch.setitem(sys.modules, "semantic", semantic)
    return encoder, semantic


def test_hybrid_anchors_and_interleaves_without_duplicates(monkeypatch, articles):
    first, second, third, near, closer, *_ = articles
    _, semantic = install_stub(
        monkeypatch,
        ranked=[first, second, closer, closer, third, near, *articles[5:]],
    )
    assert utils.select_related_articles(LOG_TEXT, n=5) == [first, second, closer, third, near]
    semantic.rank.assert_called_once()
    assert semantic.rank.call_args.args[1] == LOG_TEXT


def test_semantic_contribution_is_limited_without_idf_matches(monkeypatch, articles):
    install_stub(monkeypatch, ranked=articles[::-1])
    assert utils.select_related_articles("different query") == articles[-4:][::-1]
    assert utils.select_related_articles("different query", n=6) == articles[-3:][::-1]


def test_hybrid_reserves_room_for_four_semantic_matches(monkeypatch, articles):
    first, second, third, fourth, fifth, *ranked = articles
    fourth.write_text("golf", encoding="utf-8")
    fifth.write_text("hotel", encoding="utf-8")
    _, semantic = install_stub(monkeypatch, ranked=ranked)
    query = f"{LOG_TEXT} golf hotel"
    close, near, related, fourth_match = ranked
    assert utils.select_related_articles(query, n=8) == [
        first,
        second,
        close,
        third,
        near,
        fourth,
        related,
        fourth_match,
    ]
    semantic.rank.return_value = ranked[:2]
    assert utils.select_related_articles(query, n=8) == [
        first,
        second,
        close,
        third,
        near,
        fourth,
        fifth,
    ]


def test_budget_skips_oversized_candidates_and_keeps_legacy_first(monkeypatch, articles):
    install_stub(monkeypatch, ranked=articles[3:])
    assert utils.select_related_articles(LOG_TEXT, max_chars=36) == articles[:3]
    assert utils.select_related_articles(LOG_TEXT, max_chars=1) == articles[:1]


def test_idf_fallback_and_empty_query(monkeypatch, caplog, articles):
    encoder, semantic = install_stub(monkeypatch)
    semantic.rank.side_effect = OSError("bad cache")
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    assert utils.select_related_articles(LOG_TEXT) == articles[:3]
    encoder.available.assert_not_called()
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
    assert utils.select_related_articles(" \n ") == []
    encoder.available.assert_not_called()

    encoder.available.return_value = False
    assert utils.select_related_articles(LOG_TEXT) == articles[:3]
    semantic.rank.assert_not_called()
    encoder.available.return_value = True
    assert utils.select_related_articles(LOG_TEXT) == articles[:3]
    assert "Local semantic ranking failed, using IDF: bad cache" in caplog.text


def test_hybrid_prioritizes_only_exact_multiword_slugs(monkeypatch, tmp_path, articles):
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", tmp_path)
    first, second, _, _, unrelated, *_ = articles
    nested = tmp_path / "nested"
    nested.mkdir()
    exact = nested / "trace-mcp-indexed-filetypes.md"
    same_slug = tmp_path / exact.name
    for path in (exact, same_slug):
        path.write_text("Unrelated article text", encoding="utf-8")
        articles.append(path)
    _, semantic = install_stub(monkeypatch, ranked=[unrelated, exact, same_slug])
    query = f"{LOG_TEXT} [[nested/trace-mcp-indexed-filetypes.md#Details|the article]]"
    assert utils.select_related_articles(query, n=3) == [exact, first, unrelated]
    assert utils.select_related_articles(f"{LOG_TEXT} TRACE-MCP-INDEXED-FILETYPES.", n=1) == [exact]
    assert utils.select_related_articles(f"{LOG_TEXT} other-trace-mcp-indexed-filetypes", n=2) == [
        first,
        second,
    ]
    semantic.rank.side_effect = OSError("model failed")
    assert utils.select_related_articles(query, n=2) == [first, second]
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    assert utils.select_related_articles(query, n=2) == [first, second]


def test_hybrid_prioritizes_explicit_wikilink_to_single_word_filename(
    monkeypatch, tmp_path, articles
):
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", tmp_path)
    exact = tmp_path / "personalos" / "architecture.md"
    exact.parent.mkdir()
    exact.write_text("Unrelated article text", encoding="utf-8")
    articles.append(exact)
    install_stub(monkeypatch, ranked=articles[3:5])
    assert utils.select_related_articles(f"{LOG_TEXT} [[personalos/architecture]]", n=2) == [
        exact,
        articles[0],
    ]
    assert utils.select_related_articles(f"{LOG_TEXT} architecture", n=2) == articles[:2]


def test_hybrid_prioritizes_all_wikilinks_in_order_of_mention(monkeypatch, tmp_path, articles):
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", tmp_path)
    explicit = tmp_path / "personalos" / "architecture.md"
    bare_first = tmp_path / "codex-cli-account-switching.md"
    bare_second = tmp_path / "cps-hook-scope-architecture.md"
    explicit.parent.mkdir()
    for path in (bare_first, bare_second, explicit):
        path.write_text("Article", encoding="utf-8")
        articles.append(path)
    install_stub(monkeypatch, ranked=[articles[4], bare_first, bare_second, explicit])

    query = "[[personalos/architecture]] codex-cli-account-switching cps-hook-scope-architecture"
    assert utils.select_related_articles(query, n=2) == [explicit, bare_first]

    links = (
        "[[personalos/architecture]] [[personalos/architecture|alias]] "
        "[[cps-hook-scope-architecture]] [[codex-cli-account-switching]]"
    )
    assert utils.select_related_articles(links, n=3) == [explicit, bare_second, bare_first]
    assert utils.select_related_articles(links, n=3, max_chars=14) == [explicit, bare_second]


def test_hybrid_strips_daily_wrapper_for_both_rankings(monkeypatch, articles):
    boilerplate, relevant = articles[3:5]
    boilerplate.write_text("daily sessions maintenance session context exchanges", encoding="utf-8")
    relevant.write_text("SQLite", encoding="utf-8")
    encoder, semantic = install_stub(monkeypatch)
    log = (
        "# Daily Log: 2026-12-30\n\n## Sessions\n## Memory Maintenance\n"
        "### Session (13:33) - Migration\n\n**Context:** SQLite\n"
        "**Key Exchanges:** indexing\n**Decisions Made:** sort\n"
        "**Lessons Learned:** testing\n**Action Items:** verify\n"
    )
    assert utils.select_related_articles(log, n=1) == [relevant]
    assert semantic.rank.call_args.args[1] == "Migration\n\nSQLite\nindexing\nsort\ntesting\nverify"
    encoder.available.return_value = False
    assert utils.select_related_articles(log, n=1) == [boilerplate]
    encoder.available.return_value = True
    semantic.rank.side_effect = OSError("bad cache")
    assert utils.select_related_articles(log, n=1) == [boilerplate]


@pytest.mark.parametrize("acknowledgment", ["", "ок", "Да, спасибо!", "OK.", "thank you"])
def test_hybrid_skips_empty_or_acknowledgment_only_daily_queries(
    monkeypatch, articles, acknowledgment
):
    _, semantic = install_stub(monkeypatch, ranked=articles)
    log = (
        f"# Daily Log: 2026-12-30\n## Sessions\n### Session (10:00)\n**Context:** {acknowledgment}"
    )
    assert utils.select_related_articles(log) == []
    semantic.rank.assert_not_called()
    assert utils.select_related_articles("Go", n=1) == [articles[0]]
    assert semantic.rank.call_args.args[1] == "Go"


@pytest.mark.parametrize("count", [1, 3])
def test_hybrid_skips_daily_noop_flush_entries(monkeypatch, articles, count):
    _, semantic = install_stub(monkeypatch, ranked=articles)
    log = "# Daily Log: 2026-12-30\n\n## Sessions\n\n## Memory Maintenance\n\n"
    log += "\n\n".join(
        f"### Memory Flush (16:0{index})\n\nFLUSH_OK - Nothing worth saving from this session"
        for index in range(count)
    )
    assert utils.select_related_articles(log) == []
    semantic.rank.assert_not_called()


def test_hybrid_removes_only_the_generated_flush_entry(monkeypatch, articles):
    _, semantic = install_stub(monkeypatch)
    log = (
        "### Memory Flush (16:01)\n\nFLUSH_OK - Nothing worth saving from this session\n\n"
        "### Session (16:03)\n\n**Context:** Discussed FLUSH_OK and SQLite.\n"
    )
    utils.select_related_articles(log)
    assert semantic.rank.call_args.args[1] == "Discussed FLUSH_OK and SQLite."


@pytest.fixture
def lint_wiki(tmp_path, monkeypatch):
    knowledge = tmp_path / "knowledge"
    first, second = knowledge / "first.md", knowledge / "nested" / "second.md"
    second.parent.mkdir(parents=True)
    for path in (first, second):
        path.write_text("# Article\n", encoding="utf-8")
    monkeypatch.setattr(lint, "KNOWLEDGE_DIR", knowledge)
    monkeypatch.setattr(lint, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(lint, "list_all_knowledge_articles", lambda: [first, second])
    monkeypatch.setattr(lint, "list_wiki_articles", lambda: [first, second])
    monkeypatch.setattr(lint, "list_raw_files", list)
    monkeypatch.setattr(lint, "check_index", Mock(return_value=[]))
    monkeypatch.setattr(lint, "load_state", dict)
    monkeypatch.setattr(lint, "save_state", Mock())
    monkeypatch.setattr(lint, "enforce_backlinks", Mock(side_effect=AssertionError))
    monkeypatch.setattr(lint, "check_contradictions", Mock(side_effect=AssertionError))
    return first, second


def test_semantic_lint_reports_relative_paths_and_similarity(monkeypatch, lint_wiki):
    first, second = lint_wiki
    _, semantic = install_stub(monkeypatch, pairs=[(0.95, first, second)])
    monkeypatch.setattr(sys, "argv", ["lint.py", "--semantic"])
    before = {path: path.read_bytes() for path in lint_wiki}
    assert lint.main() == 0
    report = next(lint.REPORTS_DIR.glob("lint-*.md")).read_text(encoding="utf-8")
    assert "## Suggestions" in report
    assert (
        "`first.md` - Possible duplicate of `nested/second.md` (cosine similarity 0.950)" in report
    )
    assert "Sparse article" in report
    assert {path: path.read_bytes() for path in lint_wiki} == before
    semantic.duplicate_pairs.assert_called_once_with(dict.fromkeys(lint_wiki, "# Article\n"))
    lint.check_index.assert_called_once()


def test_semantic_lint_unavailable_is_technical_failure(monkeypatch, capsys, lint_wiki):
    _, semantic = install_stub(monkeypatch, available=False)
    monkeypatch.setattr(sys, "argv", ["lint.py", "--semantic"])
    assert lint.main() == 2
    assert "local BGE-M3 model is unavailable" in capsys.readouterr().err
    lint.check_index.assert_called_once()
    lint.save_state.assert_not_called()
    semantic.duplicate_pairs.assert_not_called()


def test_semantic_lint_disallows_backlink_writes(monkeypatch, lint_wiki):
    monkeypatch.setattr(sys, "argv", ["lint.py", "--semantic", "--fix-backlinks"])
    with pytest.raises(SystemExit) as exc:
        lint.main()
    assert exc.value.code == 2
    lint.enforce_backlinks.assert_not_called()
