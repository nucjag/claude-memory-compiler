"""Launch incremental transcript extraction without waiting for the LLM."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

# Recursion guard: if we were spawned by flush.py (which calls Agent SDK,
# which runs Claude Code, which would fire this hook again), exit immediately.
if os.environ.get("CLAUDE_INVOKED_BY"):
    sys.exit(0)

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
STATE_DIR = ROOT / ".runtime"
STATE_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
logging.basicConfig(
    filename=str(STATE_DIR / "flush.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [hook] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def main(event: str) -> None:
    # Read hook input from stdin
    # Claude Code on Windows may pass paths with unescaped backslashes
    try:
        raw_input = sys.stdin.read()
        try:
            hook_input: dict = json.loads(raw_input)
        except json.JSONDecodeError:
            fixed_input = re.sub(r'(?<!\\)\\(?!["\\])', r"\\\\", raw_input)
            hook_input = json.loads(fixed_input)
    except (json.JSONDecodeError, ValueError, EOFError) as e:
        logger.error("Failed to parse stdin: %s", e)
        return

    session_id = hook_input.get("session_id")
    transcript_path_str = hook_input.get("transcript_path", "")

    logger.info("%s fired: session=%s", event, session_id)

    if not transcript_path_str or not isinstance(transcript_path_str, str):
        logger.info("SKIP: no transcript path")
        return

    transcript_path = Path(transcript_path_str).resolve()
    if not transcript_path.is_file():
        logger.info("SKIP: transcript missing: %s", transcript_path_str)
        return

    if not isinstance(session_id, str) or not session_id:
        session_id = str(transcript_path)

    # Spawn flush.py as a background process
    flush_script = COMPILER_DIR / "scripts" / "flush.py"

    cmd = [
        "uv",
        "run",
        "--directory",
        str(COMPILER_DIR),
        "python",
        str(flush_script),
        "--transcript",
        str(transcript_path),
        session_id,
    ]

    # On Windows, use CREATE_NO_WINDOW to avoid flash console window.
    # Do NOT use DETACHED_PROCESS — it breaks the Agent SDK's subprocess I/O.
    creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

    try:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            start_new_session=sys.platform != "win32",
            env={
                **os.environ,
                "CLAUDE_PROJECT_ROOT": str(PROJECT_DIR),
                "CLAUDE_WIKI_ROOT": str(ROOT),
            },
            cwd=str(PROJECT_DIR),
        )
        logger.info("Spawned flush.py for session %s", session_id)
    except OSError as e:
        logger.error("Failed to spawn flush.py: %s", e)
