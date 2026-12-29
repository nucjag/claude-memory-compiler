"""Check that a cursor authenticates the complete processed transcript prefix."""

import io
import json
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def transcript(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import transcript

    return transcript


def record(text):
    return (json.dumps({"message": {"role": "user", "content": text}}) + "\n").encode()


def flush_chunks(transcript, path, cursor):
    contexts = []
    with path.open("rb") as source:
        for context, position in transcript.chunks(source, cursor):
            transcript.write_json(cursor, position)
            if context:
                contexts.append(context)
    return contexts


def legacy_cursor(transcript, cursor, prefix):
    transcript.write_json(
        cursor, {"offset": len(prefix), "chars": 0, "anchor": sha256(prefix[-256:]).hexdigest()}
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_rescan_same_size_replacement_with_unchanged_tail(transcript, tmp_path, legacy):
    path = tmp_path / "session.jsonl"
    cursor = tmp_path / "cursor.json"
    tail = record("x" * 300)
    original = record("old decision") + tail
    replacement = record("new decision") + tail
    assert len(original) == len(replacement) and original[-256:] == replacement[-256:]
    path.write_bytes(original)

    assert "old decision" in flush_chunks(transcript, path, cursor)[0]
    if legacy:
        legacy_cursor(transcript, cursor, original)
    path.write_bytes(replacement)

    assert flush_chunks(transcript, path, cursor) == [
        f"**User:** new decision\n\n**User:** {'x' * 300}"
    ]
    with path.open("ab") as out:
        out.write(record("follow-up"))

    assert flush_chunks(transcript, path, cursor) == ["**User:** follow-up"]
    assert flush_chunks(transcript, path, cursor) == []


def test_resume_legacy_cursor_for_a_complete_anchor(transcript, tmp_path):
    path = tmp_path / "session.jsonl"
    cursor = tmp_path / "cursor.json"
    prefix = record("previously saved")
    path.write_bytes(prefix + record("follow-up"))
    legacy_cursor(transcript, cursor, prefix)

    assert flush_chunks(transcript, path, cursor) == ["**User:** follow-up"]
    saved = json.loads(cursor.read_text())
    assert saved["prefix_hash"] == sha256(path.read_bytes()).hexdigest()


def test_resume_validates_prefix_once_across_multiple_chunks(transcript, tmp_path, monkeypatch):
    class CountingReader(io.BufferedReader):
        prefix_bytes_read = 0

        def read(self, size=-1):
            data = super().read(size)
            self.prefix_bytes_read += len(data)
            return data

    path = tmp_path / "session.jsonl"
    cursor = tmp_path / "cursor.json"
    prefix = record("previously saved") * 100
    path.write_bytes(prefix)
    flush_chunks(transcript, path, cursor)

    appended = record("new question " * 10)
    with path.open("ab") as out:
        out.write(appended * 3)
    monkeypatch.setattr(transcript, "MAX_CONTEXT_CHARS", 160)

    with CountingReader(path.open("rb", buffering=0)) as source:
        contexts = []
        for context, position in transcript.chunks(source, cursor):
            contexts.append(context)
            transcript.write_json(cursor, position)
        assert source.prefix_bytes_read == len(prefix)

    assert len(contexts) == 3
    assert json.loads(cursor.read_text())["prefix_hash"] == sha256(path.read_bytes()).hexdigest()
