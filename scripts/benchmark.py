"""Measure local wiki retrieval on labeled questions or historical compiler inputs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import config
import reranker
import utils

_WIKI = Path(".wiki")
_KNOWLEDGE = _WIKI / "knowledge"
_MANIFEST = _KNOWLEDGE / "compiled-daily.json"
_DAILY = _WIKI / "daily"
_DAILY_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.md")
_CUTOFFS = (3, 5, 8)
_HISTORY_COMMITS = 30


@dataclass(frozen=True)
class Case:
    query: str
    expected: frozenset[Path]
    snapshot: str | None = None


def _article_path(name: str) -> Path:
    path = Path(name)
    if (
        path.is_absolute()
        or ".." in path.parts
        or "\\" in name
        or "\0" in name
        or path.as_posix() != name
        or path.suffix != ".md"
        or path in {Path("index.md"), Path("log.md")}
    ):
        raise ValueError("Expected paths must be relative Markdown article paths")
    return path


def load_questions(path: Path) -> list[Case]:
    cases = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                query = record.get("query") if isinstance(record, dict) else None
                expected = record.get("expected") if isinstance(record, dict) else None
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("missing question")
                if (
                    not isinstance(expected, list)
                    or not expected
                    or not all(isinstance(name, str) for name in expected)
                ):
                    raise ValueError("missing expected articles")
                cases.append(Case(query, frozenset(_article_path(name) for name in expected)))
            except ValueError as exc:
                raise ValueError(f"Invalid question at line {line_number}") from exc
    return cases


def _git(repo: Path, *args: str | Path) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *map(str, args)],
        check=True,
        capture_output=True,
        env={
            **os.environ,
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_LITERAL_PATHSPECS": "1",
        },
    ).stdout


def _blob(repo: Path, revision: str, path: Path) -> bytes | None:
    try:
        return _git(repo, "cat-file", "blob", f"{revision}:{path}")
    except subprocess.CalledProcessError:
        return None


def _manifest(repo: Path, revision: str) -> dict:
    payload = json.loads(_blob(repo, revision, _MANIFEST) or b"null")
    files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(files, dict):
        raise TypeError("Missing or invalid manifest")
    return files


def _substantive(text: str) -> bool:
    body = re.sub(r"\A---\s*\n.*?\n---\s*\n", "", text, count=1, flags=re.DOTALL)
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    lines = (line.strip() for line in body.splitlines())
    body = " ".join(line for line in lines if line and not line.startswith(("#", "http")))
    return len(re.findall(r"[^\W\d_]{2,}", body)) >= 8


def _articles_in_tree(repo: Path, revision: str) -> set[Path]:
    paths = set()
    records = _git(repo, "ls-tree", "-r", "-z", revision, "--", _KNOWLEDGE)
    for record in records.split(b"\0"):
        if not record:
            continue
        header, raw_path = record.split(b"\t", 1)
        if header.split()[0] not in {b"100644", b"100755"}:
            continue
        path = Path(os.fsdecode(raw_path)).relative_to(_KNOWLEDGE)
        if path.suffix == ".md" and path.as_posix() not in {"index.md", "log.md"}:
            paths.add(path)
    return paths


def _added_lines(repo: Path, parent: str, commit: str, article: Path) -> str:
    diff = _git(
        repo,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "-U0",
        parent,
        commit,
        "--",
        _KNOWLEDGE / article,
    ).decode("utf-8", errors="replace")
    in_hunk = False
    lines = []
    for line in diff.splitlines():
        if line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith("+"):
            lines.append(line[1:])
    return "\n".join(lines)


def history_cases(repo: Path, revision: str, limit: int) -> tuple[list[Case], Counter]:
    commit_id = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}")
    history = (
        _git(
            repo,
            "log",
            "--format=%H %P",
            f"-{_HISTORY_COMMITS}",
            commit_id.decode().strip(),
            "--",
            _MANIFEST,
        )
        .decode()
        .splitlines()
    )
    result = []
    seen = set()
    rejected = Counter()
    for line in history:
        commit, *parents = line.split()
        if not parents:
            rejected["missing_parent"] += 1
            continue
        parent = parents[0]
        try:
            previous, latest = _manifest(repo, parent), _manifest(repo, commit)
        except (TypeError, ValueError):
            rejected["invalid_manifest_pair"] += 1
            continue
        changed = [
            (name, digest)
            for name, digest in latest.items()
            if _DAILY_NAME.fullmatch(name)
            and isinstance(digest, str)
            and previous.get(name) != digest
        ]
        if not changed:
            continue
        changed_articles = None
        for name, digest in sorted(changed, reverse=True):
            if name in seen:
                rejected["older_daily_version"] += 1
                continue
            payload = _blob(repo, commit, _DAILY / name)
            if payload is None or hashlib.sha256(payload).hexdigest()[:16] != digest:
                rejected["daily_hash_mismatch"] += 1
                continue
            seen.add(name)
            try:
                query = payload.decode("utf-8")
            except UnicodeError:
                rejected["invalid_daily_utf8"] += 1
                continue
            if len(query) > 20_000 or not _substantive(query):
                rejected["daily_length_or_content"] += 1
                continue
            if changed_articles is None:
                existing = _articles_in_tree(repo, parent)
                paths = _git(
                    repo,
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    parent,
                    commit,
                    "--",
                    _KNOWLEDGE,
                ).split(b"\0")
                changed_articles = {
                    article: _added_lines(repo, parent, commit, article)
                    for path in filter(None, paths)
                    if (article := Path(os.fsdecode(path)).relative_to(_KNOWLEDGE)) in existing
                }
            reference = re.compile(rf"(?<![\w/])daily/{re.escape(name)}(?![\w./-])")
            expected = frozenset(
                article
                for article, additions in changed_articles.items()
                if reference.search(additions)
            )
            if not expected:
                rejected["no_existing_article_added_reference"] += 1
                continue
            result.append(Case(query, expected, parent))
            if len(result) == limit:
                return result, rejected
    return result, rejected


def _snapshot(repo: Path, revision: str, wiki_root: Path) -> None:
    archive = _git(repo, "archive", "--format=tar", revision, _KNOWLEDGE)
    knowledge = wiki_root / "knowledge"
    if knowledge.exists():
        shutil.rmtree(knowledge)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            path = Path(member.name)
            if not member.isfile() or path.suffix != ".md":
                continue
            if not path.is_relative_to(_KNOWLEDGE) or ".." in path.parts:
                raise ValueError("Unsafe path in historical snapshot")
            target = knowledge / path.relative_to(_KNOWLEDGE)
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)


@contextmanager
def _history_root(directory: Path):
    root = directory / ".wiki"
    knowledge = root / "knowledge"
    with (
        patch.multiple(
            config, ROOT_DIR=root, KNOWLEDGE_DIR=knowledge, INDEX_FILE=knowledge / "index.md"
        ),
        patch.object(utils, "KNOWLEDGE_DIR", knowledge),
        patch.dict(os.environ, {"CLAUDE_WIKI_SECTION_CACHE_DIR": str(directory / "cache")}),
    ):
        yield root


def _result(cases: list[Case], history: Path | None = None) -> dict:
    import retrieval
    from topics import split_topics

    if not cases:
        raise ValueError("No eligible benchmark cases")
    totals = Counter()

    def ranked(query: str) -> list[Path]:
        return [path.relative_to(config.KNOWLEDGE_DIR) for path in retrieval.search(query, n=8)]

    def score(case: Case) -> None:
        results = ranked(case.query)
        positions = [index for index, result in enumerate(results, 1) if result in case.expected]
        for cutoff in _CUTOFFS:
            totals[f"hit@{cutoff}"] += bool(positions and positions[0] <= cutoff)
        matched = len(set(results) & case.expected)
        totals["matched_articles"] += matched
        totals["recall@8"] += matched / len(case.expected)
        totals["mrr"] += 1 / positions[0] if positions else 0
        totals["expected_articles"] += len(case.expected)
        if history is not None:
            found = set()
            for topic in split_topics(case.query):
                found.update(results if topic == case.query else ranked(topic))
                totals["topic_queries"] += 1
            matched = len(found & case.expected)
            totals["union_matched_articles"] += matched
            totals["union_hit_days"] += bool(matched)
            totals["union_recall@8"] += matched / len(case.expected)

    if history is None:
        for case in cases:
            score(case)
    else:
        with (
            TemporaryDirectory(prefix="wiki-benchmark-") as directory,
            _history_root(Path(directory)) as root,
        ):
            previous = None
            for case in cases:
                if case.snapshot != previous:
                    _snapshot(history, case.snapshot, root)
                    previous = case.snapshot
                score(case)
    count = len(cases)
    metrics = [*(f"hit@{cutoff}" for cutoff in _CUTOFFS), "recall@8", "mrr"]
    result = {
        "cases": count,
        "expected_articles": totals["expected_articles"],
        "matched_articles": totals["matched_articles"],
    }
    if history is not None:
        for key in ("topic_queries", "union_matched_articles", "union_hit_days"):
            result[key] = totals[key]
        metrics.append("union_recall@8")
    return {
        **result,
        **{metric: round(totals[metric] / count, 6) for metric in metrics},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--questions", type=Path, help="JSONL file with query and expected fields")
    mode.add_argument(
        "--history", type=Path, help="Git repository holding historical wiki snapshots"
    )
    mode.add_argument(
        "--warm", action="store_true", help="Warm the section cache for the configured wiki"
    )
    parser.add_argument("--revision", default="HEAD", help="Starting revision for history mode")
    parser.add_argument("--limit", type=int, default=15, help="Maximum historical cases")
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")

    try:
        from local_bge import load_encoder

        start = perf_counter()
        semantic = os.environ.get("CLAUDE_WIKI_SEMANTIC") != "0"
        strict_rerank = not args.warm and os.environ.get("CLAUDE_WIKI_RERANK") == "1"
        if strict_rerank:
            reranker.require_model()
        if args.warm or semantic:
            load_encoder()
        if args.warm:
            from semantic import warm_sections

            articles = {
                path: path.read_text(encoding="utf-8-sig")
                for path in utils.list_all_knowledge_articles()
            }
            report = {
                "mode": "warm",
                "articles": len(articles),
                "sections": warm_sections(articles),
            }
        else:
            with (
                patch.dict(os.environ, {"CLAUDE_WIKI_SEMANTIC": "strict" if semantic else "0"}),
                reranker.measure(strict=strict_rerank) as stats,
            ):
                if args.questions is not None:
                    report = {"mode": "questions", **_result(load_questions(args.questions))}
                else:
                    cases, rejected = history_cases(args.history, args.revision, args.limit)
                    report = {
                        "mode": "history",
                        **_result(cases, args.history),
                        "rejected": dict(rejected),
                    }
            report["reranker"] = {
                "enabled": reranker.available(),
                "attempted": stats.attempted,
                "applied": stats.applied,
                "budget_skipped": stats.budget_skipped,
            }
        report["semantic"] = args.warm or semantic
        report["time_s"] = round(perf_counter() - start, 3)
    except subprocess.CalledProcessError:
        print("Cannot read the requested Git history or snapshot", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
