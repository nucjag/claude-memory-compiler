"""Codex CLI provider keeps compilation on the existing ChatGPT login."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from llm_client import _provider_order, _run_codex


def test_provider_order_selects_codex() -> None:
    assert _provider_order("codex,local") == ["codex", "local"]


def test_codex_exec_uses_cli_and_returns_final_answer(tmp_path: Path) -> None:
    commands = []

    class Process:
        returncode = 0

        async def communicate(self, prompt: bytes):
            assert prompt == b"compile this daily log"
            return b"wiki updated", None

    async def spawn(*command, **kwargs):
        commands.append(command)
        assert command[command.index("-C") + 1] == str(tmp_path)
        return Process()

    with patch("llm_client.shutil.which", return_value="codex"), patch(
        "llm_client.asyncio.create_subprocess_exec", side_effect=spawn
    ):
        result = asyncio.run(_run_codex("compile this daily log", tmp_path, writable=True))

    assert result.ok and result.provider == "codex" and result.text == "wiki updated"
    assert commands[0][:4] == ("codex", "exec", "--ephemeral", "--ignore-user-config")
    assert commands[0][commands[0].index("--sandbox") + 1] == "workspace-write"
    assert "--model" in commands[0]


def test_codex_exec_failure_does_not_report_success(tmp_path: Path) -> None:
    suffix = "authentication failed"
    tail = "🛠" * (1000 - len(suffix)) + suffix

    class Process:
        returncode = 1

        async def communicate(self, prompt: bytes):
            return b"", None

    async def spawn(*command, **kwargs):
        kwargs["stderr"].write(b"discard this earlier output\n" * 4000)
        kwargs["stderr"].write(tail.encode("utf-8"))
        return Process()

    with (
        patch("llm_client.shutil.which", return_value="codex"),
        patch("llm_client.asyncio.create_subprocess_exec", side_effect=spawn),
        pytest.raises(RuntimeError, match="codex exec exited 1") as error,
    ):
        asyncio.run(_run_codex("prompt", tmp_path, writable=False))
    assert str(error.value) == f"codex exec exited 1: {tail}"


def test_codex_exec_handles_burst_on_nonblocking_stderr(tmp_path: Path) -> None:
    binary = tmp_path / "codex"
    binary.write_text(
        f"#!{sys.executable}\n"
        "import os\n"
        "import sys\n"
        "os.set_blocking(2, False)\n"
        "for _ in range(4):\n"
        "    chunk = b'x' * (1024 * 1024)\n"
        "    try:\n"
        "        written = os.write(2, chunk)\n"
        "    except BlockingIOError:\n"
        "        sys.exit(101)\n"
        "    if written != len(chunk):\n"
        "        sys.exit(101)\n"
        "print(sys.stdin.read().strip())\n",
        encoding="utf-8",
    )
    binary.chmod(0o700)

    with patch("llm_client.shutil.which", return_value=str(binary)):
        result = asyncio.run(_run_codex("wiki updated", tmp_path, writable=True))

    assert result.ok and result.text == "wiki updated"


def test_codex_exec_timeout_reaps_process_and_closes_stderr(tmp_path: Path) -> None:
    async def run_until_timeout():
        started = asyncio.Event()

        class Process:
            killed = False
            reaped = False

            def kill(self):
                self.killed = True

            async def communicate(self, prompt=None):
                assert not self.stderr_file.closed
                if prompt is None:
                    assert self.killed
                    self.reaped = True
                    return b"", None
                started.set()
                await asyncio.Future()

        process = Process()

        async def spawn(*command, **kwargs):
            process.stderr_file = kwargs["stderr"]
            return process

        with patch("llm_client.shutil.which", return_value="codex"), patch(
            "llm_client.asyncio.create_subprocess_exec", side_effect=spawn
        ):
            task = asyncio.create_task(_run_codex("prompt", tmp_path, writable=False))
            await started.wait()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(task, timeout=0)

        assert process.reaped
        assert process.stderr_file.closed

    asyncio.run(run_until_timeout())
