"""Exercise the real transcript reader, checkpoints and daily writer without an LLM."""

import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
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
    replace = Path.replace

    def fail_replace(source, target):
        if target.parent == flush.DAILY_DIR:
            raise OSError("replace blocked")
        return replace(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="replace blocked"):
            flush.flush_transcript(first, "one")
    assert flush.DAILY_PENDING_FILE.exists()

    flush.flush_transcript(second, "two")
    flush.flush_transcript(first, "one")
    daily = "".join(p.read_text() for p in (tmp_path / "daily").glob("*.md"))
    assert daily.count("FLUSH_OK") == 2


def test_partial_utf8_daily_write_leaves_original_intact(flush, tmp_path, monkeypatch):
    path = tmp_path / "session.jsonl"
    append(path, codex("user", "previous message"))
    assert flush.flush_transcript(path, "session")
    daily = next(flush.DAILY_DIR.glob("*.md"))
    original = daily.read_bytes()
    daily.chmod(0o640)
    mode = stat.S_IMODE(daily.stat().st_mode)
    append(path, codex("user", "new message"))

    async def summarize(context):
        flush.calls.append(context)
        return "Журнал"

    flush.run_flush = summarize
    open_path = Path.open

    def interrupted_open(file, mode="r", *args, **kwargs):
        stream = open_path(file, mode, *args, **kwargs)
        if file.parent == flush.DAILY_DIR and mode == "xb":
            write = stream.write

            def interrupted_write(data):
                if b"\xd0\x96" in data:
                    write(data[: data.index(b"\xd0\x96") + 1])
                    raise OSError("interrupted within a UTF-8 character")
                return write(data)

            stream.write = interrupted_write
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupted_open)
        with pytest.raises(OSError, match="interrupted within"):
            flush.flush_transcript(path, "session")
    assert daily.read_bytes() == original
    assert original.decode("utf-8")
    assert list(flush.DAILY_DIR.iterdir()) == [daily]

    assert flush.flush_transcript(path, "session")
    assert flush.flush_transcript(path, "session")
    assert daily.read_text(encoding="utf-8").count("Журнал") == 1
    assert stat.S_IMODE(daily.stat().st_mode) == mode
    assert flush.calls[1:] == ["**User:** new message"] * 2


def test_daily_flush_preserves_concurrent_external_append(flush, tmp_path, monkeypatch):
    path = tmp_path / "session.jsonl"
    append(path, codex("user", "first message"))
    assert flush.flush_transcript(path, "session")
    daily = next(flush.DAILY_DIR.glob("*.md"))
    original = daily.read_bytes()
    external = f"## External addition{os.linesep}".encode()
    append(path, codex("user", "new message"))
    write_json = flush.write_json

    def add_external_entry(target, state):
        write_json(target, state)
        if target == flush.DAILY_PENDING_FILE:
            with daily.open("ab") as stream:
                stream.write(external)

    with monkeypatch.context() as patch:
        patch.setattr(flush, "write_json", add_external_entry)
        with pytest.raises(OSError, match="Daily log changed"):
            flush.flush_transcript(path, "session")
    assert daily.read_bytes() == original + external

    assert flush.flush_transcript(path, "session")
    assert flush.flush_transcript(path, "session")
    assert daily.read_bytes().startswith(original + external)
    assert daily.read_text(encoding="utf-8").count("Summary 3") == 1
    assert flush.calls[1:] == ["**User:** new message"] * 2


def test_older_corrupted_daily_append_requires_manual_repair(flush, tmp_path):
    path = tmp_path / "session.jsonl"
    append(path, codex("user", "first message"))
    assert flush.flush_transcript(path, "session")
    daily = next(flush.DAILY_DIR.glob("*.md"))
    cursor = next(flush.CURSOR_DIR.glob("*.json"))
    original = daily.read_bytes()
    original_position = cursor.read_text(encoding="utf-8")
    append(path, codex("user", "pending message"))
    old_entry = "### Session (13:33)\n\nЖурнал\n\n".encode()
    partial = old_entry[: old_entry.index(b"\xd0\x96") + 1]
    daily.write_bytes(original + partial)
    flush.write_json(
        flush.DAILY_PENDING_FILE,
        {
            "daily": daily.name,
            "offset": len(original),
            "length": len(old_entry),
            "hash": sha256(old_entry).hexdigest(),
            "cursor": cursor.name,
            "position": {"offset": path.stat().st_size, "chars": 0, "anchor": "wrong"},
        },
    )

    with pytest.raises(ValueError, match="repair the interrupted write"):
        flush.flush_transcript(path, "session")
    assert daily.read_bytes() == original + partial
    assert cursor.read_text(encoding="utf-8") == original_position
    assert flush.DAILY_PENDING_FILE.exists()
    assert flush.calls == ["**User:** first message"]

    daily.write_bytes(original)
    assert flush.flush_transcript(path, "session")
    assert flush.flush_transcript(path, "session")
    assert flush.calls[1:] == ["**User:** pending message"]
    assert daily.read_text(encoding="utf-8").count("Summary 2") == 1


def daily_append_command():
    return [sys.executable, str(ROOT / "scripts/flush.py"), "--append-daily"]


def test_append_daily_cli_saves_utf8_markdown(flush, monkeypatch, tmp_path):
    wiki = tmp_path / "Вики проекта"
    monkeypatch.setenv("CLAUDE_WIKI_ROOT", str(wiki))
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    result = subprocess.run(
        daily_append_command(),
        input="**Итоги Story**\r\n\r\n    indented example\r\n".encode(),
        capture_output=True,
        timeout=10,
        check=True,
    )
    daily = Path(result.stdout.decode().strip())
    assert daily.parent == wiki / "daily"
    content = daily.read_text(encoding="utf-8")
    assert content.count("### Wrap-up (") == 1
    assert "**Итоги Story**\n\n    indented example" in content


@pytest.mark.parametrize(
    ("arguments", "data", "message"),
    [
        ([], b" \n\t", b"nonempty Markdown"),
        ([], b"\xff", b"utf-8"),
        (["unexpected"], b"valid Markdown", b"Usage:"),
    ],
)
def test_append_daily_cli_rejects_invalid_input(flush, arguments, data, message):
    result = subprocess.run(
        [*daily_append_command(), *arguments],
        input=data,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert not result.stdout
    assert message in result.stderr
    assert not list(flush.DAILY_DIR.glob("*.md"))


def test_append_daily_cli_recovers_transcript_cursor_before_replace(flush, tmp_path, monkeypatch):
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
    assert flush.DAILY_PENDING_FILE.exists()

    result = subprocess.run(
        daily_append_command(),
        input=b"Durable summary",
        capture_output=True,
        timeout=10,
        check=True,
    )
    assert not flush.DAILY_PENDING_FILE.exists()
    assert flush.flush_transcript(path, "resume")
    assert len(flush.calls) == 1
    daily = Path(result.stdout.decode().strip()).read_text(encoding="utf-8")
    assert daily.count("Durable summary") == 1


def test_append_daily_cli_processes_wait_for_shared_lock(flush, tmp_path):
    inputs = (b"Decision from the first process", b"Decision from the second process")
    with ExitStack() as stack:
        with flush.file_lock(flush.STATE_DIR / "daily.lock"):
            processes = []
            for index, data in enumerate(inputs):
                source = tmp_path / f"summary-{index}.md"
                source.write_bytes(data)
                stdin = stack.enter_context(source.open("rb"))
                processes.append(
                    stack.enter_context(
                        subprocess.Popen(
                            daily_append_command(),
                            stdin=stdin,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                    )
                )
            for process in processes:
                with pytest.raises(subprocess.TimeoutExpired):
                    process.wait(timeout=0.25)
            assert not list(flush.DAILY_DIR.glob("*.md"))
        for process in processes:
            stdout, stderr = process.communicate(timeout=10)
            assert process.returncode == 0, stderr
            assert Path(stdout.decode().strip()).is_file()

    daily = "".join(file.read_text(encoding="utf-8") for file in flush.DAILY_DIR.glob("*.md"))
    assert daily.count("### Wrap-up (") == 2
    assert all(daily.count(data.decode()) == 1 for data in inputs)
