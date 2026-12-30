"""Test reranker bounds and failure handling without local weights."""

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reranker


def test_reranking_bounds_shortlist_and_preserves_paths(monkeypatch):
    monkeypatch.setattr(reranker, "enabled", lambda query, count: True)
    candidates = [
        (Path(f"{index}.md"), str(index)) for index in range(reranker.CANDIDATE_LIMIT + 2)
    ]

    def scores(query, passages):
        assert query == "проверка"
        assert len(passages) == reranker.CANDIDATE_LIMIT
        return [float(value) for value in passages]

    monkeypatch.setattr(reranker, "_scores", scores)
    order = reranker.rerank(" проверка ", candidates)
    paths = [path for path, _ in candidates]
    assert order == paths[: reranker.CANDIDATE_LIMIT][::-1] + paths[reranker.CANDIDATE_LIMIT :]


def test_reranking_stays_off_for_long_or_explicitly_disabled_queries(tmp_path, monkeypatch):
    monkeypatch.setattr(reranker, "_MODEL_DIR", tmp_path)
    for name in reranker._SHA256:
        (tmp_path / name).touch()
    candidates = [(Path("one.md"), "one"), (Path("two.md"), "two")]
    paths = [path for path, _ in candidates]
    monkeypatch.setattr(reranker, "_scores", lambda *args: pytest.fail("unexpected inference"))
    assert reranker.rerank("a" * (reranker._MAX_QUERY_CHARS + 1), candidates) == paths
    monkeypatch.setenv("CLAUDE_WIKI_RERANK", "0")
    assert reranker.rerank("query", candidates) == paths
    monkeypatch.delenv("CLAUDE_WIKI_RERANK")
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    assert reranker.rerank("query", candidates) == paths


def test_invalid_local_files_preserve_existing_order(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("CLAUDE_WIKI_RERANK", raising=False)
    monkeypatch.delenv("CLAUDE_WIKI_SEMANTIC", raising=False)
    monkeypatch.setattr(reranker, "_MODEL_DIR", tmp_path)
    for name in reranker._SHA256:
        (tmp_path / name).write_bytes(b"corrupt")
    monkeypatch.setattr(
        reranker,
        "_SHA256",
        dict.fromkeys(reranker._SHA256, hashlib.sha256(b"expected").hexdigest()),
    )
    first, second = Path("a.md"), Path("b.md")
    assert reranker.rerank("words", [(first, "first"), (second, "second")]) == [first, second]
    assert "SHA-256 mismatch" in caplog.text


def test_reports_score_attempts_and_budget_skips(monkeypatch):
    monkeypatch.setattr(reranker, "available", lambda: True)
    scores = iter(([0.0, 1.0], []))
    monkeypatch.setattr(reranker, "_scores", lambda *_: next(scores))
    first, second = Path("a.md"), Path("b.md")
    candidates = [(first, "first"), (second, "second")]

    with reranker.measure() as stats:
        assert reranker.rerank("question", candidates) == [second, first]
        assert reranker.rerank("g" * (reranker._MAX_QUERY_CHARS + 1), candidates) == [first, second]
        assert reranker.rerank("question", candidates) == [first, second]

    assert (stats.attempted, stats.applied, stats.budget_skipped) == (1, 1, 2)


def test_strict_mode_preserves_inference_errors(monkeypatch):
    monkeypatch.setattr(reranker, "available", lambda: True)

    def fail(*_):
        raise OSError("invalid tensor")

    monkeypatch.setattr(reranker, "_scores", fail)
    with (
        reranker.measure(strict=True) as stats,
        pytest.raises(RuntimeError, match="reranking failed: invalid tensor"),
    ):
        reranker.rerank("question", [(Path("a.md"), "first"), (Path("b.md"), "second")])
    assert stats.attempted == 1
    assert stats.applied == 0
