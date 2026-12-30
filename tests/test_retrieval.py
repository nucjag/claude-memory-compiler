"""Contracts for hybrid wiki search and bounded context."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import retrieval
import utils


@pytest.fixture(autouse=True)
def wiki(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    monkeypatch.setenv("CLAUDE_WIKI_RERANK", "0")

    def write(name, text):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    return write


def test_bm25_matches_full_article_with_unicode_and_ignores_catalog(wiki):
    wiki("index.md", "Восстановление PostgreSQL")
    wiki("log.md", "Восстановление PostgreSQL")
    wiki("short.md", "Обновление PostgreSQL")
    article = wiki(
        "nested/guide.md",
        "# Справочник\n\n" + "Дежурство команды. " * 400 + "\n\n"
        "## Инциденты\n\nВосстановление PostgreSQL. Проверьте pg_restore.",
    )
    assert retrieval.search("восстановление pg_restore", n=1) == [article]
    rendered = retrieval.render([article], utils.KNOWLEDGE_DIR, "восстановление pg_restore", 240)
    assert len(rendered) <= 240
    assert "### nested/guide.md" in rendered
    assert "(Excerpt." in rendered
    assert "Восстановление PostgreSQL. Проверьте pg_restore." in rendered


def test_exact_wikilinks_slug_and_alias_precede_lexical_hits(wiki):
    alias = wiki(
        "architecture.md",
        "---\naliases: [Граф знаний]\n---\n\nМодель данных",
    )
    slug = wiki("nested/full-text.md", "Поддерживаемые команды")
    link = wiki("concepts/index.md", "Тематический указатель")
    wiki("other.md", "граф знаний full-text " * 10)
    query = "ГРАФ ЗНАНИЙ и full-text. См. [[concepts/index.md#Раздел|оглавление]]"
    assert retrieval.search(query, n=3) == [link, alias, slug]


def test_rrf_keeps_shared_match_and_best_semantic_section(wiki, monkeypatch):
    lexical = wiki("word.md", "кобальт")
    common = wiki("overlap.md", "Вводный абзац.\n" * 160 + "\n## Пигменты\n\nЦвет лазури.")
    semantic = wiki("other.md", "Частный случай.")
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
    monkeypatch.setattr(retrieval.local_bge, "available", lambda: True)
    calls = []

    def rank_sections(texts, query):
        calls.append((texts, query))
        return [(semantic, "Частный случай."), (common, "## Пигменты\n\nЦвет лазури.")]

    monkeypatch.setitem(sys.modules, "semantic", SimpleNamespace(rank_sections=rank_sections))
    # Add the lexical terms outside the matched semantic section.
    common.write_text(common.read_text() + "\n\nкобальт", encoding="utf-8")
    paths, context = retrieval.select("кобальт", n=3, max_chars=240)
    assert paths == [common, lexical, semantic]
    assert len(calls) == 1
    assert "Цвет лазури." in context
    assert "(Excerpt." in context
    assert "Вводный абзац" not in context


def test_wikilink_expansion_is_deduplicated_bounded_and_one_hop(wiki):
    root = wiki(
        "sqlite.md",
        "[[sqlite]], [[calibration|first]], [[calibration]], [[release]], [[roadmap]]",
    )
    first = wiki("calibration.md", "[[nested]]")
    second = wiki("release.md", "Deployment")
    wiki("nested.md", "Transitive dependency")
    wiki("roadmap.md", "Priorities")
    assert retrieval.search("sqlite") == [root, first, second]


def test_missing_embeddings_warn_and_fall_back(wiki, monkeypatch, caplog):
    article = wiki("db.md", "restore")
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
    monkeypatch.setattr(retrieval.local_bge, "available", lambda: False)
    assert retrieval.search("restore") == [article]
    assert "unavailable, using BM25" in caplog.text
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "strict")
    with pytest.raises(RuntimeError, match="model is unavailable"):
        retrieval.search("restore")


def test_empty_or_noop_daily_input_does_not_load_models(monkeypatch):
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
    monkeypatch.setattr(
        retrieval.local_bge, "available", lambda: pytest.fail("embeddings should not be checked")
    )
    assert retrieval.search("  ") == []
    assert retrieval.search("query", 0) == []
    assert retrieval.select("# Daily Log: 2026-12-30\n\n## Sessions\n") == ([], "")


def test_ranked_wikilink_target_can_fill_reserved_slot(wiki):
    anchor = wiki("anchor.md", "Restore [[deployment]]")
    strong = [wiki(f"direct-{i}.md", "Restore transactional snapshot.") for i in range(3)]
    neighbor = wiki("deployment.md", "Restore." + " Access procedure." * 40)
    wiki("generic.md", "Restore")
    assert retrieval.search("anchor restore transactional snapshot", n=5) == [
        anchor,
        *strong,
        neighbor,
    ]


def test_daily_context_guides_reranker_without_discarding_lexical_material(wiki, monkeypatch):
    first = wiki("first.md", "Восстановление")
    second = wiki("second.md", "Калибровка")
    monkeypatch.setattr(retrieval.reranker, "enabled", lambda query, count: True)

    def rerank(query, candidates):
        assert query == "Восстановление базы."
        assert {path for path, _ in candidates} == {first, second}
        return [first, second]

    monkeypatch.setattr(retrieval.reranker, "rerank", rerank)
    log = (
        "# Daily Log: 2026-12-30\n\n## Sessions\n\n### Session (12:00)\n\n"
        "**Context:** Восстановление базы.\n\n"
        "**Key Exchanges:** Калибровка. " + "Другие сведения. " * 900
    )
    assert retrieval.search(log) == [first, second]


@pytest.mark.parametrize("semantic", [False, True])
def test_full_article_keeps_two_separate_facts_when_it_fits(wiki, monkeypatch, semantic):
    restore = "Restore tickets after validating the latest checkpoint."
    expire = "Expire tickets only after three verified snapshots."
    priority = "## Restore\n\n" + restore
    content = "# Tickets\n\n" + priority + "\n\n" + "Administrative details. " * 45
    content += "\n\n## Expire\n\n" + expire
    article = wiki("ticket-retention.md", content)

    if semantic:
        monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
        monkeypatch.setattr(retrieval.local_bge, "available", lambda: True)
        monkeypatch.setitem(
            sys.modules, "semantic", SimpleNamespace(rank_sections=lambda *_: [(article, priority)])
        )
    paths, context = retrieval.select("When to restore tickets and when to expire tickets?")
    assert paths == [article]
    assert content in context
    assert "(Excerpt." not in context


@pytest.mark.parametrize("semantic", [False, True])
def test_excerpt_keeps_multiple_facts_without_repeating_preferred_fragment(
    wiki, monkeypatch, semantic
):
    restore = "Restore tickets after validating the latest checkpoint."
    expire = "Expire tickets only after three verified snapshots."
    priority = "## Restore\n\n" + restore
    content = "# Tickets\n\n" + priority + "\n\n" + "Administrative details. " * 500
    content += "\n\n## Expire\n\n" + expire
    article = wiki("ticket-retention.md", content)

    if semantic:
        monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC")
        monkeypatch.setattr(retrieval.local_bge, "available", lambda: True)
        monkeypatch.setitem(
            sys.modules, "semantic", SimpleNamespace(rank_sections=lambda *_: [(article, priority)])
        )
    paths, context = retrieval.select(
        "When to restore tickets and when to expire tickets?", max_chars=310
    )
    assert paths == [article]
    assert "(Excerpt." in context
    assert context.count(restore) == 1
    assert context.count(expire) == 1
    assert len(context) <= 310


def test_bm25_ignores_question_words_but_keeps_short_technical_terms(wiki):
    go = wiki("languages.md", "Как заменить обработчик в Go.")
    assert retrieval.search("Какая погода в Антарктиде?") == []
    assert retrieval.search("Как заменить жернов в кофемолке?") == []
    assert retrieval.search("Как приготовить тирамису?") == []
    assert retrieval.search("Как это сделать в Go?") == [go]


def test_single_incidental_match_does_not_seed_wikilink_expansion(wiki):
    wiki("release.md", "Релиз будет в октябре. См. [[schedule]].")
    wiki("schedule.md", "Календарь.")
    wiki("maintenance.md", "Для миграции нужны права.")
    wiki("help.md", "Порты находятся в панели. Почему так?")
    assert retrieval.search("Какая погода будет в Антарктиде в июле?") == []
    assert retrieval.search("Какие ингредиенты нужны для тирамису без маскарпоне?") == []
    assert retrieval.search("Где находятся мои кроссовки?") == []
    assert retrieval.search("Почему кошка мяукает и не ест?") == []


@pytest.mark.parametrize("term", ["Go", "uv", "SQLite", "PG17", "pg_dump"])
def test_multiword_question_can_retrieve_a_single_technical_identifier(wiki, term):
    article = wiki("procedures.md", f"The package includes {term}.")
    assert retrieval.search(f"How can I schedule {term} for a different retention window?") == [
        article
    ]


def test_multiword_question_keeps_short_and_precise_matches(wiki):
    main = wiki("storage.md", "Настройка хранилища занимает сутки.")
    other = wiki("details.md", "Характеристики хранилища.")
    assert retrieval.search("Как работает настройка хранилища ночью?") == [main, other]
    assert retrieval.search("хранилища") == [other, main]
    assert retrieval.search("Подробности настройки архива и [[details|рекомендации]]", n=1) == [
        other
    ]


@pytest.mark.parametrize(
    "topic",
    [
        "## Рабочие заметки\n\nВосстановление базы. Калибровка.",
        "### Как проверить независимые темы восстановления и калибровки?",
        "Как закончить восстановление базы?\nКогда будет калибровка?",
    ],
)
def test_markdown_topics_and_multiline_logs_keep_independent_matches(wiki, topic):
    # The matching words are deliberately split across separate wiki articles.
    first = wiki("restore.md", "Восстановление восстановления.")
    second = wiki("calibrate.md", "Калибровка калибровки.")
    assert set(retrieval.search(topic)) == {first, second}
