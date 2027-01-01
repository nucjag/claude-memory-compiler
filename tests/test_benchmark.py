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
    assert cases == [benchmark.Case(text, frozenset({Path("old.md")}), parent, day)]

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
    assert metrics["daily"] == [
        {
            "day": day,
            "passes": 2,
            "matched_articles": 0,
            "topic_matched_articles": 1,
            "expected_articles": 1,
        }
    ]
    assert old.read_text() == reference
    assert not git("status", "--porcelain").stdout


def test_historical_topic_comparison_reports_article_changes_and_reuses_queries(
    benchmark, tmp_path, monkeypatch, capsys
):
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
    new = knowledge / "new.md"
    new.write_text("Second original version.\n", encoding="utf-8")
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
    new.write_text(reference, encoding="utf-8")
    manifest.write_text(
        json.dumps({"files": {day: hashlib.sha256(text.encode()).hexdigest()[:16]}}),
        encoding="utf-8",
    )
    git("add", ".")
    git("commit", "-m", "Compile")
    cases, _ = benchmark.history_cases(repo, "HEAD", 15)
    assert cases == [
        benchmark.Case(text, frozenset({Path("new.md"), Path("old.md")}), parent, day)
    ]

    calls = {}

    def select(query, n, *, root, max_chars):
        assert n == 8
        assert max_chars == 60_000
        calls[query] = calls.get(query, 0) + 1
        assert (root / "old.md").read_text() == "Original version.\n"
        assert (root / "new.md").read_text() == "Second original version.\n"
        if query == "topic 1":
            return [root / "old.md"], "original selected passage"
        if query == "merged topic":
            return [root / "new.md"], "proposed selected passage"
        return [], ""

    monkeypatch.setattr(retrieval, "select", select)
    monkeypatch.setattr(topics, "split_topics", lambda _: ["topic 1", "topic 2"])
    monkeypatch.setattr(
        topics, "propose_topic_merges", lambda *_args, **_kwargs: ["merged topic"]
    )
    monkeypatch.setenv("CLAUDE_WIKI_SEMANTIC", "0")
    monkeypatch.setattr(
        "sys.argv",
        ["benchmark.py", "--history", str(repo), "--revision", "HEAD", "--compare-topics"],
    )
    assert benchmark.main() == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["matched_articles"] == metrics["recall@8"] == 0
    assert metrics["union_matched_articles"] == 1
    assert metrics["union_recall@8"] == 0.5
    assert metrics["union_hit_days"] == 1
    assert metrics["topic_queries"] == 2
    assert metrics["daily"] == [
        {
            "day": day,
            "passes": 2,
            "matched_articles": 0,
            "topic_matched_articles": 1,
            "expected_articles": 2,
        }
    ]
    comparison = metrics["topic_comparison"]["daily"][0]
    assert comparison["original_hit_articles"] == ["old.md"]
    assert comparison["proposed_hit_articles"] == ["new.md"]
    assert comparison["lost_articles"] == ["old.md"]
    assert comparison["added_articles"] == ["new.md"]
    assert comparison["support_articles_available"] == ["new.md", "old.md"]
    assert comparison["context_size_chars"]["article_block_max"]["budget"] == 60_000
    assert comparison["context_size_chars"]["article_block_max"]["within_budget"] is True
    assert comparison["context_size_chars"]["mutable_context_max"]["definition"].startswith(
        "topic text plus"
    )
    assert calls == {text: 1, "topic 1": 1, "topic 2": 1, "merged topic": 1}
    assert old.read_text() == reference
    assert not git("status", "--porcelain").stdout


def test_quality_benchmark_detects_false_approval_against_pinned_sources(
    benchmark, tmp_path, monkeypatch, capsys
):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)

    git("init")
    git("config", "user.name", "Wiki test")
    git("config", "user.email", "wiki@example.test")
    source = repo / "source.md"
    publication = repo / "publication.md"
    source.write_text("The proposal is pending until the owner chooses.", encoding="utf-8")
    publication.write_text(
        "The proposal remains pending.\n\nOther topic: The owner approved the proposal.",
        encoding="utf-8",
    )

    def write_dataset(published_excerpt):
        git("add", ".")
        git("commit", "-m", "Evidence snapshot")
        revision = git("rev-parse", "HEAD").stdout.decode().strip()
        files = {}
        for path in (source, publication):
            content = git("show", f"{revision}:{path.name}").stdout
            files[path.name] = {"sha256": hashlib.sha256(content).hexdigest()}
        data = {
            "version": 1,
            "source_revision": revision,
            "cases": [
                {
                    "id": "pending-decision",
                    "files": files,
                    "evidence": [
                        {
                            "id": "owner-status",
                            "kind": "source",
                            "file": "source.md",
                            "text": "The proposal is pending until the owner chooses.",
                        },
                        {
                            "id": "published-status",
                            "kind": "publication",
                            "file": "publication.md",
                            "text": published_excerpt,
                        },
                    ],
                    "checks": [
                        {
                            "id": "pending-not-approved",
                            "category": "decision_status",
                            "assessment": "explicitly_preserved",
                            "source_evidence": ["owner-status"],
                            "publication_checks": [
                                {
                                    "id": "pending-status",
                                    "file": "publication.md",
                                    "text": "The proposal remains pending.",
                                    "within_evidence": "published-status",
                                    "present": True,
                                },
                                {
                                    "id": "false-approval-absent",
                                    "file": "publication.md",
                                    "text": "The owner approved the proposal.",
                                    "within_evidence": "published-status",
                                    "present": False,
                                },
                            ],
                            "rationale": "The publication preserves the pending status without inventing approval.",
                        },
                        {
                            "id": "completion-is-missing",
                            "category": "missing_knowledge",
                            "assessment": "missing",
                            "source_evidence": ["owner-status"],
                            "publication_checks": [
                                {
                                    "id": "completion-claim-absent",
                                    "file": "publication.md",
                                    "text": "The work is complete.",
                                    "present": False,
                                }
                            ],
                            "rationale": "The source has no completion result to preserve.",
                        }
                    ],
                }
            ],
        }
        path = tmp_path / "quality.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    data_path = write_dataset("The proposal remains pending.")
    monkeypatch.setattr(
        "sys.argv", ["benchmark.py", "--quality", str(data_path), "--source-repo", str(repo)]
    )
    assert benchmark.main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["categories"] == {
        "decision_status": {"expectations_met": 2, "total": 2},
        "missing_knowledge": {"expectations_met": 1, "total": 1},
    }
    assert report["assessments"]["explicitly_preserved"] == 1
    assert report["assessments"]["missing"] == 1

    publication.write_text(
        "The proposal remains pending. The owner approved the proposal.", encoding="utf-8"
    )
    data_path = write_dataset("The proposal remains pending. The owner approved the proposal.")
    monkeypatch.setattr(
        "sys.argv", ["benchmark.py", "--quality", str(data_path), "--source-repo", str(repo)]
    )
    assert benchmark.main() == 0
    report = json.loads(capsys.readouterr().out)
    checks = report["results"][0]["checks"][0]["publication_checks"]
    assert checks[1]["id"] == "false-approval-absent"
    assert checks[1]["actual_present"] is True
    assert checks[1]["expectation_met"] is False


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
