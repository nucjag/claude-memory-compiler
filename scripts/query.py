"""
Answer questions using relevant articles from the knowledge base.

Usage:
    uv run python query.py "How should I handle auth redirects?"
    uv run python query.py "What patterns do I use for API design?" --file-back
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
from contextlib import nullcontext

import retrieval
from config import CLAUDE_MODEL, KNOWLEDGE_DIR, PROJECT_DIR, QA_DIR, now_iso
from llm_client import _provider_order, _run_codex
from migrate_index import migrate_index
from utils import (
    enforce_backlinks,
    index_write_lock,
    list_all_knowledge_articles,
    load_state,
    save_state,
)
from wiki_index import rebuild_index

ROOT_DIR = PROJECT_DIR
logger = logging.getLogger(__name__)


def _codex_timeout() -> int:
    try:
        return max(1, int(os.environ.get("LLM_TIMEOUT_SECONDS", "120")))
    except ValueError:
        return 120


def _read_current_story() -> str:
    context_path = PROJECT_DIR / ".sdd" / "context.md"
    if not context_path.exists():
        return "unknown"
    text = context_path.read_text(encoding="utf-8")
    match = re.search(r"^- current_story:\s*`?([^`\n]+)`?\s*$", text, flags=re.MULTILINE)
    if not match:
        return "unknown"
    story = match.group(1).strip()
    return story if story and story.upper() != "TBD" else "unknown"


def _append_query_marker(selected_count: int, total_count: int) -> None:
    log_path = PROJECT_DIR / ".sdd" / "token-usage.log"
    story = _read_current_story()
    marker = f"WIKI_QUERY story={story} selected={selected_count} total={total_count}\n"

    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(marker)
    except OSError as exc:
        print(
            f"[query] warning: failed to write WIKI_QUERY marker to {log_path}: {exc}",
            file=sys.stderr,
        )


async def run_query(question: str, file_back: bool = False) -> tuple[str, int, int]:
    """Retrieve articles locally and synthesize an answer in a single provider call."""
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        TextBlock,
        query,
    )

    total_articles = len(list_all_knowledge_articles())
    selected_paths, selected_content = retrieval.select(question)
    selected_count = len(selected_paths)
    tools = ["Read", "Glob", "Grep", "Write", "Edit"] if file_back else []

    file_back_instructions = ""
    if file_back and selected_content:
        migrate_index(apply=True)
        rebuild_index()
        timestamp = now_iso()
        file_back_instructions = f"""

## File Back Instructions

File back only a substantive answer supported by the selected articles. If the material
is insufficient or the answer is empty, explain the gap without writing any files.
If filing an answer, do the following:
1. Search existing Q&A article titles and aliases for a matching question; update the
   matching article in place. Only when there is no match, create a Q&A article at {QA_DIR}/
   with a slugified version of the question as the filename.
2. Use the Q&A article format from the schema (YAML frontmatter with title, question,
   consulted articles, filed date). Include a one-line YAML `summary` and an
   `index_section` such as `Q&A`. Preserve an existing section when it still fits.
3. The compiler generates knowledge/index.md from metadata; do not write or edit that file.
4. Append to {KNOWLEDGE_DIR / 'log.md'}:
   ## [{timestamp}] query (filed) | question summary
   - Question: {question}
   - Consulted: [[list of articles read]]
   - Filed to: [[qa/article-name]]
5. For new links in the Q&A article, prefer reciprocal links in Related Concepts where relevant
"""

    prompt = f"""You are a knowledge base query engine. Answer the user's question using
the selected wiki articles below.

## How to Answer

1. Use only selected articles as primary evidence
2. Synthesize a clear answer
3. Cite sources using [[wikilinks]] with paths relative to knowledge/ and no .md suffix
4. Treat an "Excerpt" as partial evidence. If the available text is insufficient, say what's missing

## Selected Articles

{selected_content if selected_content else "(No selected articles)"}

## Question

{question}
{file_back_instructions}"""

    answer = "No relevant articles were found in the knowledge base."
    cost = 0.0
    if selected_content:
        try:
            if _provider_order(None)[0] == "codex":
                result = await asyncio.wait_for(
                    _run_codex(prompt, ROOT_DIR, writable=file_back), timeout=_codex_timeout(),
                )
                if not result.ok:
                    raise RuntimeError(result.error or "Codex query failed")
                answer = result.text
            else:
                answer = ""
                async for message in query(
                    prompt=prompt,
                    options=ClaudeAgentOptions(
                        cwd=str(ROOT_DIR),
                        model=CLAUDE_MODEL,
                        system_prompt={"type": "preset", "preset": "claude_code"},
                        tools=tools,
                        allowed_tools=tools,
                        permission_mode="acceptEdits" if file_back else "default",
                        setting_sources=[],
                        env={"CLAUDE_INVOKED_BY": "memory_compiler"},
                        max_turns=15 if file_back else 1,
                    ),
                ):
                    if isinstance(message, AssistantMessage):
                        for block in message.content:
                            if isinstance(block, TextBlock):
                                answer += block.text
                    elif isinstance(message, ResultMessage):
                        cost = message.total_cost_usd or 0.0
                        if message.is_error:
                            raise RuntimeError(f"Query session ended with {message.subtype}")
            if not answer.strip():
                raise RuntimeError("The query provider returned an empty answer")
        except Exception as exc:
            if file_back:
                raise
            logger.debug("Knowledge base answer generation failed", exc_info=True)
            answer = f"Error querying knowledge base: {exc}"

    if file_back and selected_content:
        rebuild_index()

    # File-back already holds the writer lock in the CLI.
    with nullcontext() if file_back else index_write_lock():
        state = load_state()
        state["query_count"] = state.get("query_count", 0) + 1
        state["total_cost"] = state.get("total_cost", 0.0) + cost
        state["last_query_selection"] = {
            "selected_articles": selected_count,
            "total_articles": total_articles,
            "question": question,
        }
        save_state(state)
        _append_query_marker(selected_count, total_articles)

    return answer, selected_count, total_articles


def main():
    parser = argparse.ArgumentParser(description="Query the personal knowledge base")
    parser.add_argument("question", help="The question to ask")
    parser.add_argument(
        "--file-back",
        action="store_true",
        help="File the answer back into the knowledge base as a Q&A article",
    )
    args = parser.parse_args()
    with index_write_lock() if args.file_back else nullcontext():
        _run(args)


def _run(args: argparse.Namespace) -> None:
    print(f"Question: {args.question}")
    print(f"File back: {'yes' if args.file_back else 'no'}")
    print("-" * 60)

    answer, selected_count, total_articles = asyncio.run(
        run_query(args.question, file_back=args.file_back)
    )
    print(f"Selected articles: {selected_count}/{total_articles} article(s)")
    print("-" * 60)
    print(answer)

    if args.file_back and selected_count:
        updated_files = enforce_backlinks()
        print(f"Backlink enforcement: updated {updated_files} article(s)")
        print("\n" + "-" * 60)
        qa_count = len(list(QA_DIR.glob("*.md"))) if QA_DIR.exists() else 0
        print(f"Q&A articles: {qa_count}")


if __name__ == "__main__":
    main()
