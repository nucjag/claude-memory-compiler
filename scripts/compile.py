"""
Compile daily conversation logs into structured knowledge articles.

This is the "LLM compiler" - it reads daily logs (source code) and produces
organized knowledge articles (the executable).

Usage:
    uv run python compile.py                    # compile new/changed logs only
    uv run python compile.py --all              # force recompile everything
    uv run python compile.py --file daily/2026-04-01.md  # compile a specific log
    uv run python compile.py --dry-run          # show what would be compiled
"""

from __future__ import annotations

# Recursion prevention: set before any Claude session can start
import os

os.environ.setdefault("CLAUDE_INVOKED_BY", "memory_compiler")

import argparse
import asyncio
import hashlib
import re
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

import retrieval
from config import (
    AGENTS_FILE,
    CONCEPTS_DIR,
    CONNECTIONS_DIR,
    DAILY_DIR,
    KNOWLEDGE_DIR,
    PROJECT_DIR,
    STATE_FILE,
    now_iso,
)
from llm_client import run_compile_with_fallback
from migrate_index import migrate_index
from topics import split_topics
from transcript import write_json
from utils import (
    build_grounding_corpus,
    changed_articles,
    enforce_backlinks,
    file_hash,
    find_ungrounded_identifiers,
    index_write_lock,
    list_all_knowledge_articles,
    list_raw_files,
    load_compiled_daily,
    load_state,
    read_log_text,
    read_wiki_index,
    save_compiled_daily,
    snapshot_knowledge,
)
from wiki_index import rebuild_index

# ── Paths for the LLM to use ──────────────────────────────────────────
ROOT_DIR = PROJECT_DIR


def _refresh_index(*, migrate: bool = False) -> bool:
    try:
        if migrate:
            migrate_index(apply=True)
        rebuild_index()
    except (OSError, ValueError) as exc:
        print(f"Error (INDEX_REBUILD_FAILED): {exc}", file=sys.stderr)
        return False
    return True


def _compile_prompt(log_name: str, topic: str, schema: str, header: str) -> str:
    wiki_index = read_wiki_index()
    _, related_context = retrieval.select(topic)
    all_paths = "\n".join(f"- {p}" for p in list_all_knowledge_articles())

    return f"""You are a knowledge compiler. Your job is to read a daily conversation log
and extract knowledge into structured wiki articles.

## Schema (AGENTS.md)

{schema}

## Current Wiki Index

{wiki_index}

## Most Related Existing Articles

An "Excerpt" marker identifies partial text. Entries without that marker contain the full text.
Use excerpts to locate relevant material.
Open the full original with the Read tool before editing or linking any existing article.
Never replace an article based on an excerpt.

{related_context if related_context else "(none selected)"}

## All Existing Article Paths

{all_paths if all_paths else "(No existing articles yet)"}

## Daily Log to Compile

**File:** {log_name}

{topic}

## Your Task

Compile only the daily log fragment above into wiki articles following the schema exactly.
Other topics in the daily log are handled separately. The source remains the original daily file.

### Rules:

1. **Extract key concepts** - Identify as many distinct concepts as the log actually supports
   (often 1-4); do not split or pad topics to reach a number
2. **Reuse articles before creating new ones** - Search existing article titles and aliases
   across knowledge/ for the same concept, even if the wording or filename differs. Update
   the matching article in place. Create a file in `knowledge/concepts/` only for a distinct
   concept; keep one article per concept.
   - Use the exact article format from AGENTS.md (YAML frontmatter + sections)
   - Include `sources:` in frontmatter pointing to the daily log file
   - Use `[[concepts/slug]]` wikilinks to link to related concepts
   - Write in encyclopedia style - neutral and factual
3. **Create connection articles** in `knowledge/connections/` if this log reveals non-obvious
   relationships between 2+ existing concepts
4. **Update existing articles** if this log adds new information to concepts already in the wiki
   - Read the existing article, add the new information, add the source to frontmatter
   - When the log corrects an inaccurate factual statement, rewrite that statement in place -
     never keep the old and the new version side by side
   - Before finishing, run Grep over {KNOWLEDGE_DIR} for the key terms of this log (file names,
     identifiers, error codes, component names) and open every article that matches; update it if
     the log adds to it. Do not rely only on the articles included above
5. **Preserve decision history and evidence**
   - Distinguish reported facts, proposals, explicit decisions, conditional agreement, refusal,
     intention, completed result, and open question. Keep the speaker and chronology clear.
   - An acknowledgment of information is not consent. Record agreement only when the owner clearly
     accepts the proposal and its stated conditions. Preserve explicit refusal and unresolved status.
   - When the owner changes, cancels, or withdraws a decision, state the current decision or status
     and preserve the former decision as history, including their order in time.
   - Include the reason and conditions only when the source states them. Do not invent a reason,
     source, condition, assent, or cancellation. Link to the exact session heading and source file
     when available. If the source is unclear, retain the uncertainty.
   - A corrected inaccurate factual statement is not decision history. Keep previous decisions only
     when the source records an actual change, cancellation, or withdrawal.
   - Keep goals, intentions, and results distinct. Preserve the measured value, time, and source.
     A measurement at another time cannot establish that a goal was met. State when the relevant
     measurement is absent.
6. **Maintain article metadata** - Include a concise one-line YAML `summary` and a YAML
   `index_section` for each article you create or update. Preserve the existing section
   when it still fits. The compiler generates knowledge/index.md from article metadata;
   do not write or edit that file.
7. **Append to knowledge/log.md** - ALWAYS add a timestamped entry, even when the log was already
   compiled and nothing needed changing (then write "no new knowledge" in the entry). Append
   this exact header once, with the pass identifier, after the articles have been saved:
   ```
   {header}
   - Source: daily/{log_name}
   - Articles created: [[concepts/x]], [[concepts/y]]
   - Articles updated: [[concepts/z]] (if any)
   ```
8. **Maintain bidirectional links when practical** - when adding `[[target]]` links, prefer also
   adding reciprocal links in the target article's Related Concepts section

### File paths:
- Write concept articles to: {CONCEPTS_DIR}
- Write connection articles to: {CONNECTIONS_DIR}
- Append log at: {KNOWLEDGE_DIR / 'log.md'}

### Grounding rules (highest priority):
- State only what the daily log supports. Never invent names, environment variables, commands,
  flags, file paths, versions, numbers, dates, timelines or metrics to fill a section.
- If a detail is checkable (env var, command, path, flag) and the project has code, config or
  docs, verify it with Grep/Read before writing it (a few checks at most); otherwise omit it or
  mark it "(not verified: from the log only)".
- For external tools, state only behavior the log or the tool's own docs support.
- Shorter is better than padded: a section may be one bullet or one short paragraph.

### Quality standards:
- Every article must have complete YAML frontmatter
- Link to related existing articles via [[wikilinks]] (at least 2 when related articles exist)
- Prefer reciprocal related-concept links for new cross-article references
- Key Points: up to 5 bullets, only as many as the log supports
- Details: as many paragraphs as needed, no filler
- Related Concepts: the related articles that actually exist
- Sources section should cite the daily log with specific claims extracted
"""

async def compile_daily_log(
    log_path: Path,
    state: dict,
    provider_order: str | None,
    timeout_s: int | None,
    openai_model: str | None,
) -> tuple[float, bool, str | None]:
    """Checkpoint each verified topic and return the hash after all topics finish."""
    if not _refresh_index(migrate=True):
        return 0.0, False, None

    source = log_path.read_bytes()
    source_hash = hashlib.sha256(source).hexdigest()[:16]
    log_content = source.decode("utf-8")
    topics = split_topics(log_content)
    schema = AGENTS_FILE.read_text(encoding="utf-8")
    fingerprints = [hashlib.sha256(topic.encode("utf-8")).hexdigest() for topic in topics]
    pending = state.setdefault("compile_progress", {})
    progress = pending.get(log_path.name, {})
    if not isinstance(progress, dict):
        progress = {}
    completed = _verified_completed_prefix(
        progress, fingerprints, log_path.name, read_log_text()
    )
    pending[log_path.name] = {"topics": fingerprints, "completed": completed}

    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    cost = 0.0
    grounding_corpus = None
    for number, topic in enumerate(topics[len(completed):], start=len(completed) + 1):
        print(f"  Topic {number}/{len(topics)}")
        header = f"## [{now_iso()}] compile | daily/{log_path.name} (topic {number}/{len(topics)}, {uuid4().hex})"
        prompt = _compile_prompt(log_path.name, topic, schema, header)
        before = snapshot_knowledge()
        before_log = read_log_text()
        result = await run_compile_with_fallback(
            prompt=prompt,
            cwd=ROOT_DIR,
            root_dir=ROOT_DIR,
            provider_order=provider_order,
            timeout_s=timeout_s,
            openai_model=openai_model,
        )
        cost += result.cost_usd
        if not result.ok:
            print(f"  Error ({result.error_type}): {result.error}")
            return cost, False, None
        print(f"  Provider: {result.provider}")
        if result.cost_usd > 0:
            print(f"  Cost: ${result.cost_usd:.4f}")

        after_log = read_log_text()
        appended = after_log[len(before_log):]
        at_line_boundary = not before_log or before_log.endswith("\n") or appended.startswith("\n")
        if not after_log.startswith(before_log) or not at_line_boundary or appended.splitlines().count(header) != 1:
            print(f"  Error (COMPILE_INCOMPLETE): log.md has no unique new entry for topic {number}")
            return cost, False, None

        changed = changed_articles(before)
        print(f"  Verified: log entry present, {len(changed)} article(s) created or changed")
        if changed:
            if grounding_corpus is None:
                grounding_corpus = build_grounding_corpus(log_content)
            for article, identifier in find_ungrounded_identifiers(changed, grounding_corpus):
                print(f"  UNGROUNDED: {article}: `{identifier}` is in neither the log nor the project files")

        if not _refresh_index():
            return cost, False, None

        completed.append(
            {
                "header": header,
                "cost_usd": result.cost_usd,
                "provider": result.provider,
            }
        )
        write_json(STATE_FILE, state)

    return cost, True, source_hash


def _verified_completed_prefix(
    progress: dict, fingerprints: list[str], log_name: str, log_text: str
) -> list[dict]:
    previous = progress.get("topics")
    completed = progress.get("completed")
    if (
        not isinstance(previous, list)
        or len(previous) != len(fingerprints)
        or not all(
            isinstance(item, str) and re.fullmatch(r"[0-9a-f]{64}", item)
            for item in previous
        )
        or not isinstance(completed, list)
        or len(completed) > len(fingerprints)
    ):
        return []

    header_pattern = re.compile(
        rf"^## \[.+?\] compile \| daily/{re.escape(log_name)} "
        rf"\(topic (\d+)/(\d+), [0-9a-f]{{32}}\)$"
    )
    lines = log_text.splitlines()
    line_counts = Counter(lines)
    trusted = []
    previous_position = -1
    for index, entry in enumerate(completed):
        if not isinstance(entry, dict):
            break
        header = entry.get("header")
        if (
            not isinstance(header, str)
            or line_counts[header] != 1
        ):
            break
        position = lines.index(header)
        match = header_pattern.fullmatch(header)
        if (
            position <= previous_position
            or match is None
            or match.group(1) != str(index + 1)
            or match.group(2) != str(len(fingerprints))
            or fingerprints[index] != previous[index]
        ):
            break
        trusted.append(entry)
        previous_position = position
    return trusted


def _finish_compile(state: dict, log_name: str, source_hash: str) -> None:
    """Record cost and clear topic checkpoints after the manifest is published."""
    completed = state["compile_progress"][log_name]["completed"]
    total_cost = sum(entry["cost_usd"] for entry in completed)
    state.setdefault("ingested", {})[log_name] = {
        "hash": source_hash,
        "compiled_at": now_iso(),
        "cost_usd": total_cost,
        "provider": completed[-1]["provider"],
    }
    state["total_cost"] = state.get("total_cost", 0.0) + total_cost
    del state["compile_progress"][log_name]
    write_json(STATE_FILE, state)


def main():
    parser = argparse.ArgumentParser(description="Compile daily logs into knowledge articles")
    parser.add_argument("--all", action="store_true", help="Force recompile all logs")
    parser.add_argument("--file", type=str, help="Compile a specific daily log file")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be compiled")
    parser.add_argument("--provider-order", type=str, help="LLM providers order, e.g. codex,local")
    parser.add_argument("--openai-model", type=str, help="OpenAI model for fallback, default gpt-5.4")
    parser.add_argument("--timeout", type=int, help="Per-provider timeout in seconds")
    args = parser.parse_args()
    with nullcontext() if args.dry_run else index_write_lock():
        _run(args)


def _run(args: argparse.Namespace) -> None:
    state = load_state()
    compiled_daily = load_compiled_daily()
    # Determine which files to compile
    if args.file:
        target = Path(args.file)
        if not target.is_absolute():
            target = DAILY_DIR / target.name
        if not target.exists():
            # Try resolving relative to project root
            target = ROOT_DIR / args.file
        if not target.exists():
            print(f"Error: {args.file} not found")
            sys.exit(1)
        to_compile = [target]
    else:
        all_logs = list_raw_files()
        if args.all:
            to_compile = all_logs
        else:
            to_compile = []
            pending = state.get("compile_progress", {})
            for log_path in all_logs:
                rel = log_path.name
                if rel in pending or compiled_daily.get(rel) != file_hash(log_path):
                    to_compile.append(log_path)

    if not to_compile:
        if not args.dry_run:
            if not _refresh_index(migrate=True):
                sys.exit(2)
            save_compiled_daily(compiled_daily)
        print("Nothing to compile - all daily logs are up to date.")
        return

    print(f"{'[DRY RUN] ' if args.dry_run else ''}Files to compile ({len(to_compile)}):")
    for f in to_compile:
        print(f"  - {f.name}")

    if args.dry_run:
        return

    # Compile each file sequentially
    total_cost = 0.0
    failed_files: list[str] = []
    succeeded = 0
    for i, log_path in enumerate(to_compile, 1):
        print(f"\n[{i}/{len(to_compile)}] Compiling {log_path.name}...")
        cost, ok, compiled_hash = asyncio.run(
            compile_daily_log(
                log_path,
                state,
                provider_order=args.provider_order,
                timeout_s=args.timeout,
                openai_model=args.openai_model,
            )
        )
        total_cost += cost
        if not ok or compiled_hash is None:
            failed_files.append(log_path.name)
            print("  Failed.")
        else:
            compiled_daily[log_path.name] = compiled_hash
            save_compiled_daily(compiled_daily)
            _finish_compile(state, log_path.name, compiled_hash)
            succeeded += 1
            print("  Done.")

    if succeeded > 0:
        updated_files = enforce_backlinks()
        print(f"\nBacklink enforcement complete. Updated {updated_files} article(s).")

    articles = list_all_knowledge_articles()
    print(f"\nCompilation complete. Total cost: ${total_cost:.2f}")
    print(f"Knowledge base: {len(articles)} articles")
    if failed_files:
        print(f"Failed files: {', '.join(failed_files)}")
        sys.exit(2)


if __name__ == "__main__":
    main()
