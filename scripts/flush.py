"""Save transcript knowledge or a prepared Markdown entry to the daily log.

Usage:
    uv run python flush.py --append-daily < summary.md
    uv run python flush.py --transcript <transcript.jsonl> <session_id>
    uv run python flush.py <context_file.md> <session_id>
"""

from __future__ import annotations

# Recursion prevention: set this BEFORE any imports that might trigger Claude
import os

os.environ["CLAUDE_INVOKED_BY"] = "memory_flush"

import asyncio
import json
import logging
import re
import shutil
import stat
import sys
import time
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from transcript import chunks, file_lock, write_json

PROJECT_DIR = Path(
    os.environ.get("CLAUDE_PROJECT_ROOT", Path(__file__).resolve().parents[4])
).resolve()
DEFAULT_ROOT = PROJECT_DIR / ".wiki"
root_env = os.environ.get("CLAUDE_WIKI_ROOT", "")
if root_env:
    root_candidate = Path(root_env).expanduser()
    if not root_candidate.is_absolute():
        root_candidate = PROJECT_DIR / root_candidate
    ROOT = root_candidate.resolve()
else:
    ROOT = DEFAULT_ROOT.resolve()
COMPILER_DIR = Path(__file__).resolve().parent.parent
TIMEZONE = os.environ.get("CLAUDE_WIKI_TIMEZONE", "Europe/Moscow")
DAILY_DIR = ROOT / "daily"
SCRIPTS_DIR = COMPILER_DIR / "scripts"
STATE_DIR = ROOT / ".runtime"
STATE_DIR.mkdir(parents=True, exist_ok=True)
STATE_FILE = STATE_DIR / "last-flush.json"
CURSOR_DIR = STATE_DIR / "flush-cursors"
DAILY_PENDING_FILE = STATE_DIR / "daily-pending.json"
LOG_FILE = STATE_DIR / "flush.log"

# Set up file-based logging so we can verify the background process ran.
# The parent process sends stdout/stderr to DEVNULL (to avoid the inherited
# file handle bug on Windows), so this is our only observability channel.
logger = logging.getLogger(__name__)
logging.basicConfig(
    filename=str(LOG_FILE),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def load_flush_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def save_flush_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def _recover_daily_append() -> bool:
    """Finish a previous append before allowing any writer to reuse its file offset."""
    if not DAILY_PENDING_FILE.exists():
        return False

    pending = json.loads(DAILY_PENDING_FILE.read_text(encoding="utf-8"))
    daily_name = pending["daily"]
    cursor_name = pending["cursor"]
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\.md", daily_name) or not re.fullmatch(
        r"[0-9a-f]{64}\.json", cursor_name
    ):
        raise ValueError("Invalid daily append recovery paths")

    offset = pending["offset"]
    length = pending["length"]
    if offset < 0 or length <= 0:
        raise ValueError("Invalid daily append recovery byte range")
    replacement = pending.get("replacement")
    entry = b""
    try:
        with (DAILY_DIR / daily_name).open("rb") as stream:
            current = os.fstat(stream.fileno())
            if replacement is None or replacement == [current.st_dev, current.st_ino]:
                stream.seek(offset)
                entry = stream.read(length)
    except FileNotFoundError:
        pass
    appended = len(entry) == length and sha256(entry).hexdigest() == pending["hash"]
    if appended:
        write_json(CURSOR_DIR / cursor_name, pending["position"])
    elif replacement is None and entry:
        raise ValueError(
            f"Unverified older flush append in {daily_name} at byte {offset}; "
            "inspect the daily log and repair the interrupted write before retrying"
        )
    DAILY_PENDING_FILE.unlink()
    return appended


def _daily_version(path: Path) -> tuple[int, int, int, int, int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_dev, info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns, info.st_ctime_ns


def append_to_daily_log(
    content: str,
    section: str = "Session",
    cursor_update: tuple[Path, dict[str, int | str]] | None = None,
) -> Path:
    """Append content to today's daily log while holding the daily lock."""
    today = datetime.now(ZoneInfo(TIMEZONE))
    date = today.strftime("%Y-%m-%d")
    log_path = DAILY_DIR / f"{date}.md"
    entry = f"### {section} ({today:%H:%M})\n\n{content}\n\n"

    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    original = _daily_version(log_path)
    offset = original[2] if original is not None else 0
    if offset == 0:
        entry = f"# Daily Log: {date}\n\n## Sessions\n\n## Memory Maintenance\n\n{entry}"
    data = entry.replace("\n", os.linesep).encode("utf-8")

    temporary = log_path.with_name(f".{log_path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("xb") as output:
            temporary.chmod(stat.S_IMODE(original[3]) if original is not None else 0o600)
            if original is not None:
                with log_path.open("rb") as source:
                    shutil.copyfileobj(source, output)
            output.write(data)
        if cursor_update is not None:
            cursor, position = cursor_update
            staged = temporary.stat()
            write_json(
                DAILY_PENDING_FILE,
                {
                    "daily": log_path.name,
                    "offset": offset,
                    "length": len(data),
                    "hash": sha256(data).hexdigest(),
                    "cursor": cursor.name,
                    "position": position,
                    "replacement": [staged.st_dev, staged.st_ino],
                },
            )
        if _daily_version(log_path) != original:
            raise OSError(f"Daily log changed during flush: {log_path}")
        temporary.replace(log_path)
    finally:
        temporary.unlink(missing_ok=True)
    return log_path


async def run_flush(context: str) -> str:
    """Extract important knowledge using the selected LLM provider."""

    prompt = f"""Review the conversation context below and respond with a concise summary
of important items that should be preserved in the daily log.
Do NOT use any tools — just return plain text.
Record only what was actually said or done in the context. Never add names, commands,
variables, numbers or details that are not in it.

Format your response as a structured daily log entry with these sections:

**Context:** [One line about what the user was working on]

**Key Exchanges:**
- [Important Q&A or discussions]

**Decisions Made:**
- [Any decisions with rationale]

**Lessons Learned:**
- [Gotchas, patterns, or insights discovered]

**Action Items:**
- [Follow-ups or TODOs mentioned]

Skip anything that is:
- Routine tool calls or file reads
- Content that's trivial or obvious
- Trivial back-and-forth or clarification exchanges
- Claude Code system messages (about unavailable skills, commands, etc.)

Only include sections that have actual content. If nothing is worth saving,
respond with exactly: FLUSH_OK

## Conversation Context

{context}"""

    from llm_client import run_text_with_fallback

    try:
        result = await run_text_with_fallback(
            prompt=prompt,
            cwd=PROJECT_DIR,
            provider_order=None,
            timeout_s=None,
            openai_model=None,
            max_turns=2,
        )
        if result.ok:
            return result.text
        return f"FLUSH_ERROR: {result.error_type}: {result.error}"
    except Exception as e:
        logger.exception("LLM error")
        return f"FLUSH_ERROR: {type(e).__name__}: {e}"


COMPILE_AFTER_HOUR = 18  # 6 PM local time
# Off by default: the project decides when to compile (SDD runs compile.py once per Story in /wrap-up).
# Flush runs on SessionEnd and on PreCompact, including Claude Code's idle auto-compaction, so an
# automatic compile here spends tokens outside that decision. CLAUDE_WIKI_AUTO_COMPILE=1 restores it.
AUTO_COMPILE = os.environ.get("CLAUDE_WIKI_AUTO_COMPILE", "") == "1"


def maybe_trigger_compilation() -> None:
    """If enabled, past the compile hour and today's log hasn't been compiled, run compile.py."""
    import subprocess as _sp

    if not AUTO_COMPILE:
        return
    now = datetime.now(ZoneInfo(TIMEZONE))
    if now.hour < COMPILE_AFTER_HOUR:
        return

    # Check if today's log has already been compiled
    today_log = f"{now.strftime('%Y-%m-%d')}.md"
    compile_state_file = STATE_DIR / "state.json"
    if compile_state_file.exists():
        try:
            compile_state = json.loads(compile_state_file.read_text(encoding="utf-8"))
            ingested = compile_state.get("ingested", {})
            if today_log in ingested:
                # Already compiled today - check if the log has changed since
                log_path = DAILY_DIR / today_log
                if log_path.exists():
                    current_hash = sha256(log_path.read_bytes()).hexdigest()[:16]
                    if ingested[today_log].get("hash") == current_hash:
                        return  # log unchanged since last compile
        except (json.JSONDecodeError, OSError):
            pass

    compile_script = COMPILER_DIR / "scripts" / "compile.py"
    if not compile_script.exists():
        return

    logger.info("End-of-day compilation triggered (after %d:00)", COMPILE_AFTER_HOUR)

    cmd = ["uv", "run", "--directory", str(COMPILER_DIR), "python", str(compile_script)]

    kwargs: dict = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = _sp.CREATE_NEW_PROCESS_GROUP | _sp.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True

    try:
        with (STATE_DIR / "compile.log").open("a") as log_handle:
            _sp.Popen(cmd, stdout=log_handle, stderr=_sp.STDOUT, cwd=str(PROJECT_DIR), **kwargs)
    except OSError as e:
        logger.error("Failed to spawn compile.py: %s", e)


def _save_context(
    context: str,
    session_id: str,
    cursor_update: tuple[Path, dict[str, int | str]] | None = None,
) -> bool:
    logger.info("Flushing session %s: %d chars", session_id, len(context))
    response = asyncio.run(run_flush(context)).strip()
    if not response or response.startswith("FLUSH_ERROR"):
        logger.error("Flush failed for session %s: %s", session_id, response or "empty response")
        return False

    if response == "FLUSH_OK":
        entry, section = "FLUSH_OK - Nothing worth saving from this session", "Memory Flush"
    else:
        entry, section = response, "Session"

    # The pending append and its cursor belong to the same daily lock.
    with file_lock(STATE_DIR / "daily.lock"):
        _recover_daily_append()
        append_to_daily_log(entry, section, cursor_update)
        if cursor_update is not None:
            cursor, position = cursor_update
            write_json(cursor, position)
            DAILY_PENDING_FILE.unlink()
    logger.info("Result: saved to daily log (%d chars)", len(response))
    return True


def flush_transcript(path: Path, session_id: str) -> bool:
    """Commit each chunk independently. Failed chunks remain available in the JSONL."""
    CURSOR_DIR.mkdir(parents=True, exist_ok=True)
    cursor = CURSOR_DIR / (sha256(session_id.encode()).hexdigest() + ".json")
    with file_lock(cursor.with_suffix(".lock")), path.open("rb") as source:
        with file_lock(STATE_DIR / "daily.lock"):
            saved = _recover_daily_append()
        for context, position in chunks(source, cursor):
            if context:
                if not _save_context(context, session_id, (cursor, position)):
                    return False
                saved = True
            else:
                write_json(cursor, position)
    if saved:
        logger.info("Flush complete for session %s", session_id)
        maybe_trigger_compilation()
    return True


def main():
    if sys.argv[1:2] == ["--append-daily"]:
        if len(sys.argv) != 2:
            sys.exit("Usage: flush.py --append-daily < summary.md")
        try:
            content = sys.stdin.buffer.read().decode("utf-8").replace("\r\n", "\n").rstrip("\n")
            if not content.strip():
                sys.exit("Daily append requires nonempty Markdown on stdin")
            with file_lock(STATE_DIR / "daily.lock"):
                _recover_daily_append()
                path = append_to_daily_log(content, "Wrap-up")
        except Exception as exc:
            logger.exception("Daily append failed")
            sys.exit(f"Daily append failed: {exc}")
        sys.stdout.buffer.write(f"{path}\n".encode())
        return

    if sys.argv[1:2] == ["--transcript"]:
        if len(sys.argv) != 4:
            sys.exit("Usage: flush.py --transcript <transcript.jsonl> <session_id>")
        try:
            if not flush_transcript(Path(sys.argv[2]), sys.argv[3]):
                sys.exit(1)
        except Exception:
            logger.exception("Transcript flush failed for session %s", sys.argv[3])
            sys.exit(1)
        return

    if len(sys.argv) < 3:
        logger.error("Usage: %s <context_file.md> <session_id>", sys.argv[0])
        sys.exit(1)

    context_file = Path(sys.argv[1])
    session_id = sys.argv[2]

    logger.info("flush.py started for session %s, context: %s", session_id, context_file)

    if not context_file.exists():
        logger.error("Context file not found: %s", context_file)
        return

    # Deduplication: skip if same session was flushed within 60 seconds
    state = load_flush_state()
    if state.get("session_id") == session_id and time.time() - state.get("timestamp", 0) < 60:
        logger.info("Skipping duplicate flush for session %s", session_id)
        context_file.unlink(missing_ok=True)
        return

    # Read pre-extracted context
    context = context_file.read_text(encoding="utf-8").strip()
    if not context:
        logger.info("Context file is empty, skipping")
        context_file.unlink(missing_ok=True)
        return

    if not _save_context(context, session_id):
        # Preserve the source so a failed provider call can be retried.
        return

    # Update dedup state
    save_flush_state({"session_id": session_id, "timestamp": time.time()})

    # Clean up context file
    context_file.unlink(missing_ok=True)

    # End-of-day auto-compilation: if it's past the compile hour and today's
    # log hasn't been compiled yet, trigger compile.py in the background.
    maybe_trigger_compilation()

    logger.info("Flush complete for session %s", session_id)


if __name__ == "__main__":
    main()
