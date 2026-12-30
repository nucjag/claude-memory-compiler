"""Tests for local semantic ranking without an installed model."""

import json
import math
from pathlib import Path

import pytest


def _vector(*coordinates):
    return [*coordinates, *([0.0] * (1024 - len(coordinates)))]


class FakeEncoder:
    fingerprint = "fake-bge-m3"

    def __init__(self):
        self.calls = []

    def encode(self, texts, *, query=False):
        self.calls.append((texts, query))
        return [self._embedding(text, query) for text in texts]

    @staticmethod
    def _embedding(text, query):
        if query:
            return _vector(0.0, 1.0) if "tailword" in text else _vector(1.0, 0.0)
        if "subject a" in text:
            return _vector(0.8, 0.6)
        if "subject b" in text:
            return _vector(0.0, 1.0)
        if "subject c" in text:
            return _vector(0.96, 0.28)
        return _vector(1.0, 0.0)


@pytest.fixture
def semantic_wiki(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import config
    import semantic

    encoder = FakeEncoder()
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(semantic, "_load_encoder", lambda: encoder)
    return semantic, encoder


def test_ranking_uses_late_chunks_and_orders_ties_by_path(semantic_wiki, tmp_path):
    semantic, encoder = semantic_wiki
    a, b, c, d = (tmp_path / f"{name}.md" for name in "abcd")
    texts = {d: "subject c", c: "subject c", b: "subject b", a: "subject a"}
    daily_log = "Сначала состоялось обсуждение. " * 40 + " tailword"

    assert semantic.rank(texts, daily_log) == [b, c, d, a]
    (articles, article_mode), (chunks, query_mode) = encoder.calls
    assert len(articles) == 4 and article_mode is False
    assert len(chunks) > 1 and query_mode is True
    assert "tailword" in chunks[-1]
    assert all(len(chunk.encode("utf-8")) <= semantic._QUERY_BYTES for chunk in chunks)
    assert semantic.rank(dict(reversed(list(texts.items()))), daily_log) == [b, c, d, a]


def test_small_corpus_filters_each_query_chunk_by_raw_similarity(semantic_wiki, tmp_path):
    semantic, _ = semantic_wiki
    a, b, c = (tmp_path / f"{name}.md" for name in "abc")
    texts = {b: "subject b", c: "subject c", a: "subject a"}

    assert semantic.rank(texts, "daily") == [c, a]
    assert semantic.rank(texts, "tailword") == [b, a]


def test_ranking_cosine_threshold_is_inclusive(semantic_wiki, tmp_path, monkeypatch):
    semantic, encoder = semantic_wiki
    articles = {tmp_path / f"{name}.md": f"article {name}" for name in "abcd"}
    scores = {"a": 0.469, "b": 0.47, "c": 0.471, "d": 0.81}

    def encode(texts, *, query=False):
        if query:
            return [_vector(1.0) for _ in texts]
        similarities = [scores[text[-1]] for text in texts]
        return [_vector(score, math.sqrt(1 - score**2)) for score in similarities]

    monkeypatch.setattr(encoder, "encode", encode)

    assert [path.stem for path in semantic.rank(articles, "daily")] == ["d", "c", "b"]


def test_article_text_uses_metadata_and_intro_without_reference_noise(semantic_wiki, tmp_path):
    semantic, encoder = semantic_wiki
    article = tmp_path / "subject.md"
    text = """---
title: Как устроен компилятор
summary: Компиляция журнала по HTTP/2
aliases: [сборка, memory compiler]
sources: [daily/2026-01-01.md]
---
# Заголовок в исходнике

Первый абзац с [содержательной подписью](https://example.com) и [[concepts/secret]].
Путь scripts/hidden.py описан отдельно.

## Sources
- [[daily/2026-01-02.md]] Служебные сведения

## Related Concepts
- [[concepts/noise]]

## Детали
Сравнение методов.
"""
    semantic.rank({article: text}, "log")

    prepared = encoder.calls[0][0][0]
    for visible in (
        "Как устроен компилятор",
        "Компиляция журнала по HTTP/2",
        "сборка, memory compiler",
        "Первый абзац",
        "содержательной подписью",
        "Сравнение методов.",
    ):
        assert visible in prepared
    for suppressed in (
        "daily/",
        "concepts/",
        "https:",
        "scripts/",
        "Служебные сведения",
        "Заголовок в исходнике",
    ):
        assert suppressed not in prepared


def test_duplicate_pairs_are_unique_and_sorted_by_score(semantic_wiki, tmp_path):
    semantic, _ = semantic_wiki
    a, b, c, d = (tmp_path / f"{name}.md" for name in "abcd")
    texts = {d: "subject c", b: "subject b", c: "subject c", a: "subject a"}

    pairs = semantic.duplicate_pairs(texts, threshold=0.9)
    assert [(left, right) for _, left, right in pairs] == [(c, d), (a, c), (a, d)]
    assert [score for score, _, _ in pairs] == pytest.approx([1.0, 0.936, 0.936])
    assert semantic.duplicate_pairs(texts, threshold=0.99) == [(1.0, c, d)]

    assert semantic.duplicate_pairs(texts) == pairs


@pytest.mark.parametrize(("score", "included"), [(0.819, False), (0.82, True)])
def test_duplicate_default_threshold(semantic_wiki, tmp_path, monkeypatch, score, included):
    semantic, encoder = semantic_wiki
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    edge = _vector(score, math.sqrt(1.0 - score**2))
    monkeypatch.setattr(encoder, "encode", lambda texts, query=False: [_vector(1.0), edge])

    assert semantic.duplicate_pairs({a: "one", b: "two"}) == ([(score, a, b)] if included else [])


def test_cache_reuses_vectors_and_updates_full_content_hash(semantic_wiki, tmp_path):
    semantic, encoder = semantic_wiki
    a = tmp_path / "knowledge" / "a.md"
    b = tmp_path / "knowledge" / "b.md"
    cache = tmp_path / ".runtime" / "semantic-vectors.json"
    a_text = "subject a\n\n## Sources\nEdit suppressed by preparation."
    texts = {a: a_text, b: "subject b"}

    semantic.rank(texts, "daily")
    prepared = encoder.calls[0][0][0]
    first_cache = json.loads(cache.read_text(encoding="utf-8"))
    encoder.calls.clear()

    semantic.duplicate_pairs(texts)
    assert encoder.calls == []

    semantic.rank({a: a_text + " Edited."}, "daily")
    assert encoder.calls == [([prepared], False), (["daily"], True)]
    next_cache = json.loads(cache.read_text(encoding="utf-8"))
    assert set(next_cache["articles"]) == {"knowledge/a.md"}
    assert (
        next_cache["articles"]["knowledge/a.md"]["hash"]
        != (first_cache["articles"]["knowledge/a.md"]["hash"])
    )

    encoder.calls.clear()
    encoder.fingerprint = "new-model"
    semantic.duplicate_pairs({a: a_text})
    assert encoder.calls == [([prepared], False)]
    assert json.loads(cache.read_text(encoding="utf-8"))["model"] == "new-model"


@pytest.mark.parametrize("operation", ["duplicates", "rank"])
def test_empty_corpus_prunes_existing_cache(semantic_wiki, tmp_path, operation):
    semantic, encoder = semantic_wiki
    cache = tmp_path / ".runtime" / "semantic-vectors.json"
    semantic.duplicate_pairs({tmp_path / "a.md": "subject a"})
    assert cache.is_file()
    encoder.calls.clear()

    result = semantic.duplicate_pairs({}) if operation == "duplicates" else semantic.rank({}, "log")
    assert result == []
    assert not cache.exists()
    assert encoder.calls == []


@pytest.mark.parametrize("corruption", ["json", "vector", "e5", "version"])
def test_bad_cache_is_rebuilt(semantic_wiki, tmp_path, corruption):
    semantic, encoder = semantic_wiki
    a = tmp_path / "a.md"
    texts = {a: "subject a"}
    cache = tmp_path / ".runtime" / "semantic-vectors.json"
    semantic.duplicate_pairs(texts)
    valid = json.loads(cache.read_text(encoding="utf-8"))
    damaged = json.loads(json.dumps(valid))
    if corruption == "json":
        cache.write_text("{invalid", encoding="utf-8")
    elif corruption == "vector":
        damaged["articles"]["a.md"]["vector"][0] = math.nan
        cache.write_text(json.dumps(damaged), encoding="utf-8")
    elif corruption == "e5":
        damaged["model"] = "legacy-e5"
        damaged["articles"]["a.md"]["vector"] = damaged["articles"]["a.md"]["vector"][:384]
        cache.write_text(json.dumps(damaged), encoding="utf-8")
    else:
        damaged["preparation"] = 0
        cache.write_text(json.dumps(damaged), encoding="utf-8")
    encoder.calls.clear()

    semantic.duplicate_pairs(texts)
    assert encoder.calls == [(["A\nsubject a"], False)]
    assert json.loads(cache.read_text(encoding="utf-8")) == valid


def test_encoder_error_propagates_without_writing_cache(semantic_wiki, tmp_path, monkeypatch):
    semantic, encoder = semantic_wiki

    def broken_encode(texts, *, query=False):
        raise RuntimeError("missing model")

    monkeypatch.setattr(encoder, "encode", broken_encode)
    with pytest.raises(RuntimeError, match="missing model"):
        semantic.rank({tmp_path / "a.md": "subject a"}, "daily")
    assert not (tmp_path / ".runtime" / "semantic-vectors.json").exists()


def test_encoder_must_return_valid_vectors(semantic_wiki, tmp_path, monkeypatch):
    semantic, encoder = semantic_wiki
    monkeypatch.setattr(encoder, "encode", lambda texts, query=False: [[]])
    with pytest.raises(ValueError, match="invalid vectors"):
        semantic.duplicate_pairs({tmp_path / "a.md": "subject a"})
