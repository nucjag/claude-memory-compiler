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
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from _hashlib import HASH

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


def _resume(source: BinaryIO, cursor: Path) -> tuple[HASH, int, bytes]:
    """Validate the saved prefix and return its running hash and any partial message."""
    source.seek(0)
    if not cursor.exists():
        return sha256(), 0, b""

    state = json.loads(cursor.read_text(encoding="utf-8"))
    offset = state["offset"]
    prefix_hash = state.get("prefix_hash")
    if prefix_hash is None:
        if offset > 256:
            logger.info("Legacy cursor covers only the last 256 bytes, restarting the transcript")
            return sha256(), 0, b""
        # For shorter prefixes the old anchor already covered all processed bytes.
        prefix_hash = state["anchor"]

    if 0 <= offset <= os.fstat(source.fileno()).st_size:
        digest = sha256()
        remaining = offset
        while remaining:
            block = source.read(min(remaining, 1024 * 1024))
            if not block:
                break
            digest.update(block)
            remaining -= len(block)

        if not remaining and digest.hexdigest() == prefix_hash:
            chars = state["chars"]
            if not chars:
                return digest, 0, b""
            line = source.readline()
            if sha256(line).hexdigest() == state["line_hash"]:
                return digest, chars, line

    logger.warning("Transcript changed, restarting from the beginning")
    source.seek(0)
    return sha256(), 0, b""


def write_json(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def chunks(source: BinaryIO, cursor: Path) -> Iterator[tuple[str, dict[str, int | str]]]:
    """Yield context and its checkpoint, hashing new records as they are read."""
    digest, chars, resumed_line = _resume(source, cursor)
    context = ""
    while True:
        start = source.tell() - len(resumed_line)
        line = resumed_line or source.readline()
        resumed_line = b""
        if not line:
            break
        try:
            entry = json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            if not line.endswith(b"\n"):
                # The writer may still be appending the last JSON record.
                break
            logger.warning("Skipping malformed JSONL at byte %d", start)
            entry = None
        message = _message(entry) if isinstance(entry, dict) else None
        if not message:
            digest.update(line)
            continue
        label, text = message
        room = MAX_CONTEXT_CHARS - len(label)
        if context and len(context) + 2 + len(text) > room:
            yield context, {"offset": start, "chars": 0, "prefix_hash": digest.hexdigest()}
            context = ""
        if len(text) - chars > room:
            position = {
                "offset": start,
                "prefix_hash": digest.hexdigest(),
                "line_hash": sha256(line).hexdigest(),
            }
            while len(text) - chars > room:
                end = chars + room
                yield label + text[chars:end], {**position, "chars": end}
                chars = end
        context += ("\n\n" if context else "") + label + text[chars:]
        chars = 0
        digest.update(line)
    # An empty chunk lets the caller checkpoint ignored records without invoking the LLM.
    yield context, {"offset": start, "chars": 0, "prefix_hash": digest.hexdigest()}
