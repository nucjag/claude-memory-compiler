"""Exercise the real transcript reader, checkpoints and daily writer without an LLM."""

import importlib.util
import io
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def flush(tmp_path, monkeypatch):
    monkeypatch.setenv("CLAUDE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CLAUDE_WIKI_ROOT", str(tmp_path))
    monkeypatch.setenv("CLAUDE_WIKI_AUTO_COMPILE", "0")
    monkeypatch.setenv("CLAUDE_INVOKED_BY", "")
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("flush", ROOT / "scripts/flush.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "flush", module)
    spec.loader.exec_module(module)
    module.calls = []

    async def record(text):
        module.calls.append(text)
        return f"Summary {len(module.calls)}"

    module.run_flush = record
    return module


def codex(role, text, phase=None):
    kind = "input_text" if role == "user" else "output_text"
    return {
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": role,
            "phase": phase,
            "content": [{"type": kind, "text": text}],
        },
    }


def append(path, *events):
    with path.open("a", encoding="utf-8") as stream:
        for event in events:
            print(json.dumps(event, ensure_ascii=False), file=stream)


def test_resume_beyond_30_messages_and_filter_codex(flush, tmp_path):
    path = tmp_path / "rollout.jsonl"
    questions = [f"вопрос-{i:03d}!" for i in range(80)]
    append(
        path,
        codex("user", "# AGENTS.md instructions for example"),
        codex("assistant", "progress", "commentary"),
        *(codex("user", q) for q in questions),
        codex("assistant", "decision", "final_answer"),
    )
    flush.flush_transcript(path, "one")
    flush.flush_transcript(path, "one")
    append(path, codex("user", "follow-up"))
    flush.flush_transcript(path, "one")
    first, second = flush.calls
    assert all(first.count(q) == 1 for q in questions)
    assert "decision" in first and "progress" not in first and "AGENTS.md" not in first
    assert "follow-up" in second and "вопрос-" not in second and "decision" not in second


@pytest.mark.parametrize("failure", ["FLUSH_ERROR: offline", ""])
def test_retry_inside_one_oversized_message(flush, tmp_path, failure):
    path = tmp_path / "long.jsonl"
    text = "Ж" * 40_000 + "文" * 30_000
    append(path, codex("user", text))

    async def fail_second(context):
        flush.calls.append(context)
        return failure if len(flush.calls) == 2 else "saved chunk"

    flush.run_flush = fail_second
    assert not flush.flush_transcript(path, "long")
    assert len(flush.calls) == 2
    append(path, codex("assistant", "done", "final_answer"))
    flush.flush_transcript(path, "long")
    flush.flush_transcript(path, "long")
    assert all(0 < len(chunk) <= 30_000 for chunk in flush.calls)
    assert all(chunk.startswith("**User:**") for chunk in flush.calls[:3])
    saved = "".join(flush.calls[:1] + flush.calls[2:])
    assert "".join(ch for ch in saved if ch in "Ж文") == text
    assert saved.count("done") == 1
    daily = "".join(p.read_text() for p in (tmp_path / "daily").glob("*.md"))
    assert daily.count("saved chunk") == len(flush.calls) - 1


def test_claude_blocks_and_partial_jsonl(flush, tmp_path):
    path = tmp_path / "claude.jsonl"
    append(
        path,
        {
            "message": {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "answer"},
                    {"type": "tool_use", "text": "ignore"},
                ],
            }
        },
    )
    raw = (
        json.dumps({"message": {"role": "user", "content": "позже"}}, ensure_ascii=False).encode()
        + b"\n"
    )
    with path.open("ab") as stream:
        stream.write(raw[:-5])
    flush.flush_transcript(path, "claude")
    with path.open("ab") as stream:
        stream.write(raw[-5:])
    flush.flush_transcript(path, "claude")
    first, second = flush.calls
    assert "answer" in first and "ignore" not in first
    assert "позже" in second and "answer" not in second


def test_overlapping_hooks_and_independent_sessions(flush, tmp_path):
    path = tmp_path / "one.jsonl"
    append(path, codex("user", "first"))
    start = Barrier(2)

    def worker():
        start.wait(timeout=5)
        flush.flush_transcript(path, "one")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: worker(), range(2)))
    other = tmp_path / "two.jsonl"
    append(other, codex("user", "other"))
    flush.flush_transcript(other, "two")
    flush.flush_transcript(path, "one")
    assert len(flush.calls) == 2
    assert "first" in flush.calls[0] and "other" in flush.calls[1]


@pytest.mark.parametrize("hook", ["session-end", "pre-compact"])
def test_hook_dispatch(tmp_path, monkeypatch, hook):
    import runpy

    monkeypatch.delenv("CLAUDE_INVOKED_BY", raising=False)
    monkeypatch.setenv("CLAUDE_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("CLAUDE_WIKI_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(ROOT / "hooks"))
    path = tmp_path / "session.jsonl"
    append(path, codex("user", "one decision"))
    payload = {"transcript_path": str(path), "session_id": "abc"}
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
    commands = []
    monkeypatch.setattr(subprocess, "Popen", lambda command, **kw: commands.append(command))
    runpy.run_path(str(ROOT / "hooks" / f"{hook}.py"), run_name="__main__")
    assert len(commands) == 1
    assert commands[0][-3:] == ["--transcript", str(path), "abc"]


def test_daily_write_failure_leaves_chunk_pending(flush, tmp_path, monkeypatch):
    path = tmp_path / "session.jsonl"
    append(path, codex("user", "retry this"))

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(flush, "append_to_daily_log", disk_full)
        with pytest.raises(OSError, match="disk full"):
            flush.flush_transcript(path, "session")
    flush.flush_transcript(path, "session")
    flush.flush_transcript(path, "session")
    assert len(flush.calls) == 2 and flush.calls[0] == flush.calls[1]


def test_flush_ok_and_replaced_transcript(flush, tmp_path):
    path = tmp_path / "session.jsonl"

    async def nothing_to_save(context):
        flush.calls.append(context)
        return "FLUSH_OK"

    flush.run_flush = nothing_to_save
    append(path, codex("user", "hello"))
    flush.flush_transcript(path, "session")
    flush.flush_transcript(path, "session")
    path.write_text("", encoding="utf-8")
    append(path, codex("user", "replacement"))
    flush.flush_transcript(path, "session")
    assert len(flush.calls) == 2 and "replacement" in flush.calls[1]


def test_resume_after_append_before_checkpoint(flush, tmp_path, monkeypatch):
    path = tmp_path / "resume.jsonl"
    append(path, codex("user", "original"))
    write = flush.append_to_daily_log

    def interrupt(*args, **kwargs):
        write(*args, **kwargs)
        raise OSError("interrupted after daily write")

    with monkeypatch.context() as patch:
        patch.setattr(flush, "append_to_daily_log", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            flush.flush_transcript(path, "resume")

    other = tmp_path / "other.jsonl"
    append(other, codex("user", "another session"))
    flush.flush_transcript(other, "other")
    append(path, codex("user", "new question"))
    flush.flush_transcript(path, "resume")
    flush.flush_transcript(path, "resume")
    assert len(flush.calls) == 3
    assert "new question" in flush.calls[-1] and "original" not in flush.calls[-1]
    daily = "".join(p.read_text() for p in (tmp_path / "daily").glob("*.md"))
    assert daily.count("Summary ") == 3


def test_failed_append_then_identical_summary_from_another_session(flush, tmp_path, monkeypatch):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    append(first, codex("user", "one"))
    append(second, codex("user", "two"))

    async def trivial(context):
        return "FLUSH_OK"

    flush.run_flush = trivial
    original_open = Path.open

    def fail_append(path, mode="r", *args, **kwargs):
        if path.suffix == ".md" and "a" in mode:
            raise OSError("write blocked")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_append)
        with pytest.raises(OSError, match="write blocked"):
            flush.flush_transcript(first, "one")

    flush.flush_transcript(second, "two")
    flush.flush_transcript(first, "one")
    daily = "".join(p.read_text() for p in (tmp_path / "daily").glob("*.md"))
    assert daily.count("FLUSH_OK") == 2
