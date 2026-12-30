"""Exercise metrics and reproducible history cases without an embedding model."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import benchmark

    return benchmark


def test_question_metrics_and_lexical_mode(benchmark, tmp_path, monkeypatch, capsys):
    import local_bge
    import retrieval

    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    monkeypatch.setattr(local_bge, "load_encoder", lambda: pytest.fail("model requested"))
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        '{"query":"first","expected":["a.md"]}\n{"query":"second","expected":["b.md","c.md"]}\n',
        encoding="utf-8",
    )

    def search(query, n):
        assert n == 8
        names = ["a.md"] if query == "first" else ["d.md", "b.md"]
        return [benchmark.config.KNOWLEDGE_DIR / name for name in names]

    monkeypatch.setattr(retrieval, "search", search)
    monkeypatch.setattr("sys.argv", ["benchmark.py", "--questions", str(questions)])
    assert benchmark.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["semantic"] is False
    assert report["reranker"] == {
        "enabled": False,
        "attempted": 0,
        "applied": 0,
        "budget_skipped": 0,
    }
    assert report["hit@3"] == report["hit@5"] == report["hit@8"] == 1
    assert report["recall@8"] == report["mrr"] == 0.75
    assert report["matched_articles"] == 2
    assert report["expected_articles"] == 3


@pytest.mark.parametrize("path", ["../outside.md", "/outside.md", "index.md", "other\\a.md"])
def test_invalid_expected_path(benchmark, tmp_path, path):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(json.dumps({"query": "example", "expected": [path]}), encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        benchmark.load_questions(questions)


def test_historical_cases_only_use_existing_articles(benchmark, tmp_path, monkeypatch):
    import retrieval
    import topics

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init")
    git("config", "user.name", "Wiki test")
    git("config", "user.email", "wiki@example.test")
    knowledge = repo / ".wiki" / "knowledge"
    daily = repo / ".wiki" / "daily"
    knowledge.mkdir(parents=True)
    daily.mkdir()
    old = knowledge / "old.md"
    old.write_text("Original version.\n", encoding="utf-8")
    manifest = knowledge / "compiled-daily.json"
    manifest.write_text('{"files":{}}', encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Before compilation")
    parent = git("rev-parse", "HEAD").stdout.decode().strip()

    day = "2026-01-01.md"
    text = "There is substantive discussion of many relevant wiki topics in this daily log.\n"
    (daily / day).write_text(text, encoding="utf-8")
    reference = f"[[daily/{day}]]\n"
    old.write_text(reference, encoding="utf-8")
    (knowledge / "new.md").write_text(reference, encoding="utf-8")
    manifest.write_text(
        json.dumps({"files": {day: hashlib.sha256(text.encode()).hexdigest()[:16]}}),
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "Compile")
    cases, _ = benchmark.history_cases(repo, "HEAD", 15)
    assert cases == [benchmark.Case(text, frozenset({Path("old.md")}), parent)]

    def search(query, n):
        assert n == 8
        root = benchmark.config.KNOWLEDGE_DIR
        assert (root / "old.md").read_text() == "Original version.\n"
        assert not (root / "new.md").exists()
        return [] if query == text else [root / "old.md"]

    monkeypatch.setattr(retrieval, "search", search)
    monkeypatch.setattr(topics, "split_topics", lambda _: ["topic 1", "topic 2"])
    metrics = benchmark._result(cases, repo)
    assert metrics["matched_articles"] == metrics["recall@8"] == 0
    assert metrics["union_matched_articles"] == metrics["union_recall@8"] == 1
    assert metrics["union_hit_days"] == 1
    assert metrics["topic_queries"] == 2
    assert old.read_text() == reference
    assert not git("status", "--porcelain").stdout


def test_explicit_reranker_rejects_missing_model(benchmark, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CLAUDE_WIKI_RERANK", "1")
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "strict")
    monkeypatch.setattr(benchmark.reranker, "_MODEL_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["benchmark.py", "--questions", str(tmp_path / "questions")])

    assert benchmark.main() == 1
    captured = capsys.readouterr()
    assert not captured.out
    assert "Local BGE reranker unavailable or disabled" in captured.err


@pytest.mark.parametrize("bad_inference", [False, True])
def test_benchmark_records_reranking_and_rejects_explicit_inference_failure(
    benchmark, tmp_path, monkeypatch, capsys, bad_inference
):
    import local_bge
    import retrieval

    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "strict")
    monkeypatch.setenv("CLAUDE_WIKI_RERANK", "1")
    monkeypatch.setattr(local_bge, "load_encoder", lambda: None)
    monkeypatch.setattr(benchmark.reranker, "require_model", lambda: None)
    monkeypatch.setattr(benchmark.reranker, "available", lambda: True)
    questions = tmp_path / "questions.jsonl"
    questions.write_text('{"query":"first","expected":["a.md"]}\n', encoding="utf-8")

    def scores(*_):
        if bad_inference:
            raise OSError("invalid tensor")
        return [0.0, 1.0]

    def search(query, n):
        assert n == 8
        root = benchmark.config.KNOWLEDGE_DIR
        return benchmark.reranker.rerank(query, [(root / "b.md", "b"), (root / "a.md", "a")])

    monkeypatch.setattr(benchmark.reranker, "_scores", scores)
    monkeypatch.setattr(retrieval, "search", search)
    monkeypatch.setattr("sys.argv", ["benchmark.py", "--questions", str(questions)])
    assert benchmark.main() == int(bad_inference)
    result = capsys.readouterr()
    if bad_inference:
        assert "reranking failed: invalid tensor" in result.err
        return
    report = json.loads(result.out)
    assert report["reranker"] == {
        "enabled": True,
        "attempted": 1,
        "applied": 1,
        "budget_skipped": 0,
    }
    assert report["mrr"] == 1.0
