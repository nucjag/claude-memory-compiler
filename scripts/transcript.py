"""Read Claude and Codex JSONL transcripts incrementally, preserving message boundaries."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO

logger = logging.getLogger(__name__)
MAX_CONTEXT_CHARS = 30_000
CODEX_SERVICE_PREFIXES = (
    "<environment_context>",
    "# AGENTS.md instructions",
    "<user_instructions>",
)


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Let a second hook wait for the first, then re-read its committed position."""
    with path.open("a+b") as lock:
        if sys.platform == "win32":
            import errno
            import msvcrt
            import time

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno != errno.EACCES:
                        raise
                    time.sleep(0.1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        # Closing the handle releases the OS lock even after an exception.
        yield


def _message(entry: dict) -> tuple[str, str] | None:
    codex = entry.get("type") == "response_item"
    if codex:
        msg = entry.get("payload")
        if not isinstance(msg, dict) or msg.get("type") != "message":
            return None
        if msg.get("role") == "assistant" and msg.get("phase") == "commentary":
            return None
    else:
        msg = entry.get("message", entry)
    if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
        return None
    content = msg.get("content")
    if isinstance(content, list):
        kinds = ("input_text", "output_text") if codex else ("text",)
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in kinds:
                block = block.get("text")
            if isinstance(block, str):
                parts.append(block)
        content = "\n".join(parts)
    if not isinstance(content, str) or not content.strip():
        return None
    if codex and msg["role"] == "user" and content.lstrip().startswith(CODEX_SERVICE_PREFIXES):
        return None
    return f"**{msg['role'].title()}:** ", content.strip()


def _anchor(source: BinaryIO, offset: int) -> str:
    """Detect a truncated or replaced transcript without hashing its entire history."""
    saved = source.tell()
    start = max(0, offset - 256)
    source.seek(start)
    digest = sha256(source.read(offset - start)).hexdigest()
    source.seek(saved)
    return digest


def _resume(source: BinaryIO, cursor: Path) -> int:
    """Seek to the first unprocessed line and return the character offset within it."""
    if cursor.exists():
        state = json.loads(cursor.read_text(encoding="utf-8"))
        offset = state["offset"]
        if offset <= os.fstat(source.fileno()).st_size and state["anchor"] == _anchor(
            source, offset
        ):
            source.seek(offset)
            if not state["chars"]:
                return 0
            line = source.readline()
            source.seek(offset)
            if sha256(line).hexdigest() == state["line_hash"]:
                return state["chars"]
        logger.warning("Transcript changed, restarting from the beginning")
        source.seek(0)
    return 0


def cursor_state(source: BinaryIO, offset: int, chars: int) -> dict[str, int | str]:
    state = {"offset": offset, "chars": chars, "anchor": _anchor(source, offset)}
    if chars:
        saved = source.tell()
        source.seek(offset)
        state["line_hash"] = sha256(source.readline()).hexdigest()
        source.seek(saved)
    return state


def write_json(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def chunks(source: BinaryIO, cursor: Path) -> Iterator[tuple[str, int, int]]:
    """Yield context, next byte position, and character position within an oversized turn."""
    chars = _resume(source, cursor)
    context = ""
    while True:
        start = source.tell()
        line = source.readline()
        if not line:
            break
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not line.endswith(b"\n"):
                # The writer may still be appending the last JSON record.
                break
            logger.warning("Skipping malformed JSONL at byte %d", start)
            continue
        message = _message(entry) if isinstance(entry, dict) else None
        if not message:
            continue
        label, text = message
        room = MAX_CONTEXT_CHARS - len(label)
        if context and len(context) + 2 + len(text) > room:
            yield context, start, 0
            context = ""
        while len(text) - chars > room:
            end = chars + room
            yield label + text[chars:end], start, end
            chars = end
        context += ("\n\n" if context else "") + label + text[chars:]
        chars = 0
    # An empty chunk lets the caller checkpoint ignored records without invoking the LLM.
    yield context, start, 0
