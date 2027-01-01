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
    day: str | None = None


def _repo_path(name: str) -> Path:
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or "\0" in name:
        raise ValueError("Evidence paths must be relative to the source repository")
    return path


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
            result.append(Case(query, expected, parent, name))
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


def _result(
    cases: list[Case], history: Path | None = None, *, compare_topics: bool = False
) -> dict:
    import retrieval
    from topics import propose_topic_merges, split_topics

    if not cases:
        raise ValueError("No eligible benchmark cases")
    totals = Counter()
    query_cache: dict[tuple[str | None, str], tuple[list[Path], str]] = {}

    def ranked(query: str, snapshot: str | None = None) -> list[Path]:
        key = (snapshot, query)
        if compare_topics:
            if key not in query_cache:
                paths, block = retrieval.select(
                    query, n=8, root=config.KNOWLEDGE_DIR, max_chars=60_000
                )
                query_cache[key] = (
                    [path.relative_to(config.KNOWLEDGE_DIR) for path in paths], block
                )
            return query_cache[key][0]
        result = [path.relative_to(config.KNOWLEDGE_DIR) for path in retrieval.search(query, n=8)]
        if history is not None:
            query_cache[key] = (result, "")
        return result

    daily = []
    topic_comparisons = []

    def score(case: Case) -> None:
        results = ranked(case.query, case.snapshot if history is not None else None)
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
            topics = split_topics(case.query)
            original_topic_results = []
            for topic in topics:
                topic_result = (
                    results if topic == case.query else ranked(topic, case.snapshot)
                )
                original_topic_results.append(topic_result)
                found.update(topic_result)
                totals["topic_queries"] += 1
            matched = len(found & case.expected)
            totals["union_matched_articles"] += matched
            totals["union_hit_days"] += bool(matched)
            totals["union_recall@8"] += matched / len(case.expected)
            daily.append(
                {
                    "day": case.day,
                    "passes": len(topics),
                    "matched_articles": len(set(results) & case.expected),
                    "topic_matched_articles": matched,
                    "expected_articles": len(case.expected),
                }
            )
            if compare_topics:
                proposed = propose_topic_merges(case.query, max_topic_chars=20_000)
                proposed_topic_results = [
                    results if topic == case.query else ranked(topic, case.snapshot)
                    for topic in proposed
                ]
                proposed_found = set().union(*proposed_topic_results)
                original_hits = found & case.expected
                proposed_hits = proposed_found & case.expected
                available = {
                    path
                    for path in case.expected
                    if (config.KNOWLEDGE_DIR / path).is_file()
                }
                snapshot_key = case.snapshot

                def context_size(topic_queries: list[str]) -> tuple[int, int]:
                    blocks = [query_cache[(snapshot_key, topic)][1] for topic in topic_queries]
                    return (
                        max((len(block) for block in blocks), default=0),
                        max(
                            (len(topic) + len(block) for topic, block in zip(topic_queries, blocks)),
                            default=0,
                        ),
                    )

                original_block_chars, original_mutable_chars = context_size(topics)
                proposed_block_chars, proposed_mutable_chars = context_size(proposed)
                topic_comparisons.append(
                    {
                        "day": case.day,
                        "original_passes": len(topics),
                        "proposed_passes": len(proposed),
                        "expected_articles": len(case.expected),
                        "original_hit_articles": sorted(path.as_posix() for path in original_hits),
                        "proposed_hit_articles": sorted(path.as_posix() for path in proposed_hits),
                        "lost_articles": sorted(
                            path.as_posix() for path in original_hits - proposed_hits
                        ),
                        "added_articles": sorted(
                            path.as_posix() for path in proposed_hits - original_hits
                        ),
                        "support_articles_available": sorted(path.as_posix() for path in available),
                        "support_articles_missing": sorted(
                            path.as_posix() for path in case.expected - available
                        ),
                        "topic_chars": {
                            "original": sum(map(len, topics)),
                            "proposed": sum(map(len, proposed)),
                            "limit_per_topic": 20_000,
                            "proposed_within_limit": all(len(topic) <= 20_000 for topic in proposed),
                        },
                        "context_size_chars": {
                            "article_block_max": {
                                "original": original_block_chars,
                                "proposed": proposed_block_chars,
                                "budget": 60_000,
                                "within_budget": max(
                                    original_block_chars, proposed_block_chars
                                )
                                <= 60_000,
                            },
                            "mutable_context_max": {
                                "original": original_mutable_chars,
                                "proposed": proposed_mutable_chars,
                                "definition": "topic text plus the rendered article block; fixed instructions and index are excluded",
                            },
                        },
                    }
                )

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
        **({"daily": daily} if history is not None else {}),
        **(
            {
                "topic_comparison": {
                    "scope": "local historical snapshots; repeated identical queries reused per snapshot",
                    "daily": topic_comparisons,
                }
            }
            if compare_topics
            else {}
        ),
    }


def load_quality(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Quality dataset must have version 1")
    revision = data.get("source_revision")
    cases = data.get("cases")
    if not isinstance(revision, str) or not revision or not isinstance(cases, list) or not cases:
        raise ValueError("Quality dataset needs a source revision and cases")
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise TypeError("Every quality case needs an id")
        if case["id"] in seen:
            raise ValueError("Quality case ids must be unique")
        seen.add(case["id"])
        files = case.get("files")
        evidence = case.get("evidence")
        checks = case.get("checks")
        if not isinstance(files, dict) or not isinstance(evidence, list) or not isinstance(checks, list):
            raise TypeError(f"Invalid quality case {case['id']}")
        if not files or not evidence or not checks:
            raise ValueError(f"Quality case {case['id']} must include files, evidence and checks")
        if not isinstance(case.get("source_revision", revision), str):
            raise TypeError(f"Invalid source revision in quality case {case['id']}")
        for name, record in files.items():
            _repo_path(name)
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])
            ):
                raise ValueError(f"Invalid pinned file in quality case {case['id']}")
        evidence_ids = set()
        for item in evidence:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("id"), str)
                or item["id"] in evidence_ids
                or item.get("file") not in files
                or item.get("kind") not in {"source", "publication"}
                or not isinstance(item.get("text"), str)
                or not item["text"]
            ):
                raise ValueError(f"Invalid evidence in quality case {case['id']}")
            evidence_ids.add(item["id"])
        for check in checks:
            if (
                not isinstance(check, dict)
                or not isinstance(check.get("id"), str)
                or not isinstance(check.get("category"), str)
                or not check["category"]
                or not isinstance(check.get("source_evidence"), list)
                or not check["source_evidence"]
                or check.get("assessment") not in {"explicitly_preserved", "partial", "missing"}
                or not isinstance(check.get("publication_checks"), list)
                or not check["publication_checks"]
                or not isinstance(check.get("rationale"), str)
            ):
                raise ValueError(f"Invalid check in quality case {case['id']}")
            if not set(check["source_evidence"]) <= evidence_ids:
                raise ValueError(f"Unknown source evidence in quality case {case['id']}")
            for rule in check["publication_checks"]:
                if (
                    not isinstance(rule, dict)
                    or not isinstance(rule.get("id"), str)
                    or not isinstance(rule.get("file"), str)
                    or rule["file"] not in files
                    or not isinstance(rule.get("text"), str)
                    or not rule["text"]
                    or not isinstance(rule.get("present"), bool)
                ):
                    raise ValueError(f"Invalid publication check in quality case {case['id']}")
                section = rule.get("within_section")
                if section is not None and (
                    not isinstance(section, dict)
                    or set(section) != {"heading"}
                    or not isinstance(section.get("heading"), str)
                    or not re.fullmatch(r"## nx\d{2}", section["heading"])
                ):
                    raise ValueError(f"Invalid section scope in quality case {case['id']}")
                row = rule.get("within_row")
                if row is not None and (
                    not isinstance(row, dict)
                    or set(row) != {"link"}
                    or not isinstance(row.get("link"), str)
                    or not re.fullmatch(r"\[[^]\r\n]+\]\([^\s)\r\n]+\)", row["link"])
                ):
                    raise ValueError(f"Invalid row scope in quality case {case['id']}")
                scope_count = sum(
                    rule.get(key) is not None
                    for key in ("within_evidence", "within_section", "within_row")
                )
                if scope_count > 1:
                    raise ValueError(f"Publication scopes are mutually exclusive in {case['id']}")
                scope_id = rule.get("within_evidence")
                if scope_id is not None:
                    scope_item = next(
                        (item for item in evidence if item["id"] == scope_id), None
                    )
                    if (
                        not isinstance(scope_id, str)
                        or scope_item is None
                        or scope_item["kind"] != "publication"
                        or scope_item["file"] != rule["file"]
                    ):
                        raise ValueError(f"Invalid publication scope in quality case {case['id']}")
    return data


def _publication_section(text: str, heading: str, case_id: str) -> str:
    """Return one complete Markdown section or fail closed on a bad boundary."""
    lines = text.splitlines(keepends=True)
    headings: list[tuple[int, int]] = []
    fence = ""
    for index, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", stripped)
        if marker:
            delimiter, suffix = marker.groups()
            if not fence:
                fence = delimiter
            elif delimiter[0] == fence[0] and len(delimiter) >= len(fence) and not suffix.strip():
                fence = ""
            continue
        if fence:
            continue
        match = re.match(r"^ {0,3}(#{1,6})[ \t]+", stripped)
        if match:
            headings.append((index, len(match[1])))

    starts = [index for index, _ in headings if lines[index].rstrip("\r\n") == heading]
    if len(starts) != 1:
        raise ValueError(
            f"Publication section boundary missing or ambiguous: {case_id}/{heading}"
        )
    start = starts[0]
    level = len(heading.split(" ", 1)[0])
    end = next(
        (index for index, other_level in headings if index > start and other_level <= level),
        len(lines),
    )
    return "".join(lines[start:end])


def _publication_row(text: str, link: str, case_id: str) -> str:
    lines = [line.rstrip("\r\n") for line in text.splitlines(keepends=True)]
    rows = [line for line in lines if link in line and re.match(r"^\s*\|.*\|\s*$", line)]
    if text.count(link) != 1 or len(rows) != 1:
        raise ValueError(f"Publication row boundary missing or ambiguous: {case_id}/{link}")
    return rows[0]


def _quality_result(data: dict, repo: Path, case_id: str | None = None) -> dict:
    selected = [case for case in data["cases"] if case_id is None or case["id"] == case_id]
    if not selected:
        raise ValueError(f"Unknown quality case: {case_id}")
    reports = []
    counts = Counter()
    category_counts = {}
    revisions = set()
    for case in selected:
        revision = case.get("source_revision", data["source_revision"])
        actual_revision = _git(
            repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"
        ).decode().strip()
        if actual_revision != revision:
            raise ValueError(f"Quality case source revision did not resolve: {case['id']}")
        revisions.add(revision)
        payloads = {}
        for name, record in case["files"].items():
            payload = _blob(repo, revision, _repo_path(name))
            if payload is None:
                raise ValueError(f"Pinned evidence file is missing: {name}")
            digest = hashlib.sha256(payload).hexdigest()
            if digest != record["sha256"]:
                raise ValueError(f"Pinned evidence file changed: {name}")
            try:
                payloads[name] = payload.decode("utf-8")
            except UnicodeError as exc:
                raise ValueError(f"Evidence file is not UTF-8: {name}") from exc
        evidence_ok = {}
        evidence_paths = {}
        evidence_kinds = {}
        for item in case["evidence"]:
            name = item["file"]
            evidence_ok[item["id"]] = item["text"] in payloads[name]
            evidence_paths[item["id"]] = name
            evidence_kinds[item["id"]] = item["kind"]
            if not evidence_ok[item["id"]]:
                raise ValueError(f"Pinned evidence excerpt is missing: {case['id']}/{item['id']}")
        if any(
            evidence_kinds[item_id] != "source"
            for check in case["checks"]
            for item_id in check["source_evidence"]
        ):
            raise ValueError(f"Quality case {case['id']} cites publication text as source evidence")
        check_reports = []
        for check in case["checks"]:
            rules = []
            for rule in check["publication_checks"]:
                scope_id = rule.get("within_evidence")
                section = rule.get("within_section")
                row = rule.get("within_row")
                if section is not None:
                    scope = _publication_section(
                        payloads[rule["file"]],
                        section["heading"],
                        case["id"],
                    )
                elif row is not None:
                    scope = _publication_row(payloads[rule["file"]], row["link"], case["id"])
                elif scope_id is not None:
                    scope = next(
                        item for item in case["evidence"] if item["id"] == scope_id
                    )["text"]
                else:
                    scope = payloads[rule["file"]]
                actual = rule["text"] in scope
                expectation_met = actual is rule["present"]
                rules.append(
                    {
                        "id": rule["id"],
                        "expected_present": rule["present"],
                        "actual_present": actual,
                        "expectation_met": expectation_met,
                        "file": rule["file"],
                        "match_method": "literal_substring",
                        **(
                            {"within_section": section}
                            if section is not None
                            else {}
                        ),
                        **({"within_row": row} if row is not None else {}),
                    }
                )
                counts["expectation_checks"] += 1
                counts["expectations_met"] += expectation_met
                category = check["category"]
                category_counts.setdefault(category, Counter())
                category_counts[category]["total"] += 1
                category_counts[category]["expectations_met"] += expectation_met
            expectations_met = all(rule["expectation_met"] for rule in rules)
            counts["findings"] += 1
            counts[f"assessment:{check['assessment']}"] += 1
            check_reports.append(
                {
                    "id": check["id"],
                    "assessment": check["assessment"],
                    "rationale": check["rationale"],
                    "source_evidence": [
                        {"id": item_id, "file": evidence_paths[item_id]}
                        for item_id in check["source_evidence"]
                    ],
                    "publication_checks": rules,
                    "expectations_met": expectations_met,
                }
            )
        reports.append({"id": case["id"], "source_revision": revision, "checks": check_reports})
    return {
        "mode": "quality",
        "dataset_version": data["version"],
        "source_revisions": sorted(revisions),
        "cases": len(reports),
        "findings": counts["findings"],
        "assessments": {
            assessment: counts[f"assessment:{assessment}"]
            for assessment in ("explicitly_preserved", "partial", "missing")
        },
        "expectation_checks": counts["expectation_checks"],
        "expectations_met": counts["expectations_met"],
        "categories": {
            category: {
                "expectations_met": values["expectations_met"],
                "total": values["total"],
            }
            for category, values in sorted(category_counts.items())
        },
        "results": reports,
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
    mode.add_argument("--quality", type=Path, help="Pinned source/publication evidence dataset")
    parser.add_argument("--revision", default="HEAD", help="Starting revision for history mode")
    parser.add_argument("--limit", type=int, default=15, help="Maximum historical cases")
    parser.add_argument(
        "--compare-topics", action="store_true", help="Compare current and proposed topic merges"
    )
    parser.add_argument("--source-repo", type=Path, help="Git repository for pinned quality evidence")
    parser.add_argument("--case", help="Run one quality case")
    args = parser.parse_args()
    if args.quality is not None and args.source_repo is None:
        parser.error("--quality requires --source-repo")
    if args.quality is None and args.case is not None:
        parser.error("--case requires --quality")
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if args.compare_topics and args.history is None:
        parser.error("--compare-topics requires --history")

    try:
        start = perf_counter()
        if args.quality is not None:
            data = load_quality(args.quality)
            report = _quality_result(data, args.source_repo, args.case)
            print(json.dumps(report, sort_keys=True))
            return 0

        from local_bge import load_encoder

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
                        **_result(cases, args.history, compare_topics=args.compare_topics),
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
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
