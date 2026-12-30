"""Contracts for bounded context supplied to the wiki compiler."""

import re
from pathlib import Path

import pytest


@pytest.fixture
def render(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from article_context import render_related_context

    return render_related_context


def _write(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_large_first_article_leaves_room_for_short_article_and_uses_remainder(render, tmp_path):
    filler = "\n\n".join("Стандартные детали процесса. " * 12 for _ in range(20))
    large = _write(
        tmp_path,
        "a/большая.md",
        "# Первая статья\n\nВводный абзац.\n\n" + filler,
    )
    short_text = "# Вторая статья\n\nВесь короткий текст.\n"
    short = _write(tmp_path, "короткая.md", short_text)
    before = [path.read_bytes() for path in (large, short)]

    result = render([large, short], tmp_path, "процесс", max_chars=700)

    assert len(result) <= 700
    assert result.index("### a/большая.md\n") < result.index("### короткая.md\n")
    assert result.count("(Excerpt.") == 1
    assert short_text in result
    assert result.split("### короткая.md")[0].count("Стандартные детали") >= 12
    assert [path.read_bytes() for path in (large, short)] == before


def test_all_eight_large_articles_get_nearly_equal_shares(render, tmp_path):
    articles = [
        _write(
            tmp_path,
            f"{index}.md",
            "\n\n".join(f"Passage number {index}. " * 20 for _ in range(15)),
        )
        for index in range(8)
    ]

    result = render(articles, tmp_path, "", max_chars=4096)

    assert len(result) <= 4096
    assert re.findall(r"^### (.+)", result, re.MULTILINE) == [path.name for path in articles]
    assert result.count("(Excerpt.") == len(articles)
    lengths = [len(chunk) for chunk in re.split(r"(?m)(?=^### \d\.md$)", result) if chunk]
    assert max(lengths) - min(lengths) <= 5
    assert all("Passage number" in chunk for chunk in re.split(r"(?m)(?=^### )", result) if chunk)


def test_excerpt_preserves_metadata_and_prioritizes_relevant_tail(render, tmp_path):
    content = (
        "---\ntitle: Русская статья\nsummary: Как морфология помогает памяти\n"
        + "sources: ["
        + "пустой-источник, " * 1200
        + "last]\n---\n"
        + "# Заголовок\n\nПервый абзац объясняет задачу.\n\n"
        + "Обычные вводные сведения. " * 600
        + "\n\n## Удалённая секция\n\nТокенизатор различает падежи русского языка.\n\n"
        + "## Источники\n\nТокенизатор падежи русского языка ЛИШНИЙ_ИСТОЧНИК.\n"
    )
    article = _write(tmp_path, "concepts/язык.md", content)

    result = render([article], tmp_path, "ПАДЕЖИ русского языка и токенизатор", max_chars=420)

    assert len(result) <= 420
    assert "### concepts/язык.md" in result
    assert "Русская статья\nКак морфология помогает памяти" in result
    assert "Первый абзац объясняет задачу." in result
    assert "Токенизатор различает падежи русского языка." in result
    assert "ЛИШНИЙ_ИСТОЧНИК" not in result
    assert "пустой-источник" not in result


def test_tiny_budget_keeps_whole_paths_and_maximizes_useful_entries(render, tmp_path):
    long_path = _write(tmp_path, f"{'long-' * 19}.md", "Long intro. " * 500)
    a = _write(tmp_path, "first.md", "Текст A")
    b = _write(tmp_path, "b.md", "Текст B")

    assert render([long_path, a, b], tmp_path, "", max_chars=5) == ""
    assert render([], tmp_path, "") == ""
    result = render([long_path, a, b], tmp_path, "", max_chars=74)
    assert len(result) <= 74
    assert re.findall(r"^### (.+)", result, re.MULTILINE) == ["first.md", "b.md"]
    assert "Текст A" in result and "Текст B" in result


def test_embedded_markdown_fences_are_kept_inside_the_article(render, tmp_path):
    backticks = chr(96) * 3
    body = f"# Heading\n\n{backticks}md\n### Fake heading\n{backticks}\n~~~text\ncontent\n~~~"
    article = _write(tmp_path, "safe.md", body)
    result = render([article], tmp_path, "")

    assert result.startswith("### safe.md\n" + chr(96) * 4 + "markdown\n")
    assert body in result
    assert result.endswith("\n" + chr(96) * 4)


def test_excerpt_keeps_document_order_and_preserves_table_lines(render, tmp_path):
    ticks = chr(96) * 6
    intro = f"Intro uses {ticks} and ~~~~~~ inside the same line."
    content = (
        "# Title\n\n" + intro + "\n\n"
        "## Early\n\nFirst matching cobalt entry.\n\nSecond cobalt entry.\n\n"
        "| Mineral | Color |\n| --- | --- |\n| cobalt | blue |\n\n"
        "## Later\n\nSecond section documents cerulean cobalt.\n\n"
        "## Filler\n\n" + "Irrelevant material. " * 700
    )
    article = _write(tmp_path, "excerpt.md", content)
    result = render([article], tmp_path, "cerulean cobalt", max_chars=750)

    assert len(result) <= 750 and "(Excerpt." in result
    assert chr(96) * 7 + "markdown\n" in result
    assert intro in result
    assert result.count("## Early\n") == 1
    assert result.index("First matching cobalt") < result.index("Second section documents")
    assert "| Mineral | Color |\n| --- | --- |\n| cobalt | blue |" in result


def test_excerpt_reopens_preferred_heading_after_another_section(render, tmp_path):
    preferred = "## Current\nThe default endpoint restores tickets from the journal."
    old = "The deprecated endpoint restores tickets from the archive."
    current = "The current endpoint keeps the journal for three days."
    article = _write(
        tmp_path,
        "tickets.md",
        f"# Tickets\n\n## Deprecated\n\n{old}\n\n"
        f"{preferred}\n\n{current}\n\n## Background\n\n" + "Other material. " * 300,
    )

    result = render(
        [article],
        tmp_path,
        "Which endpoint restores tickets from the journal?",
        max_chars=330,
        fragments={article: preferred},
    )

    assert len(result) <= 330
    assert "(Excerpt." in result
    assert preferred in result
    assert result.index(f"## Deprecated\n{old}") < result.index(f"## Current\n{current}")
    assert result.count("## Current\n") == 2
