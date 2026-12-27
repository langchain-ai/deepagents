"""Tests that stopping a shell command stops everything it started."""

from __future__ import annotations

import asyncio
import io
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from rich.console import Console

from deepagents_code._process import terminate_windows_tree
from deepagents_code.app import DeepAgentsApp
from deepagents_code.client.non_interactive import _run_startup_command

if TYPE_CHECKING:
    from pathlib import Path

# Appends to a file until killed. It gives up by itself after 20 seconds so a
# failing test cannot leave a process behind for long.
_HEARTBEAT_SCRIPT = """\
import sys, time
end = time.monotonic() + 20
while time.monotonic() < end:
    with open(sys.argv[1], "a") as beat:
        beat.write(".")
    time.sleep(0.05)
"""


@pytest.fixture
def beat(tmp_path: Path) -> Path:
    """Return the file the child process keeps writing to while it is alive."""
    return tmp_path / "beat"


@pytest.fixture
def command(tmp_path: Path, beat: Path) -> str:
    """Return a shell command that runs the heartbeat as a child of the shell."""
    script = tmp_path / "heartbeat.py"
    script.write_text(_HEARTBEAT_SCRIPT, encoding="utf-8")
    return f'"{sys.executable}" "{script}" "{beat}"'


def _count_beats(beat: Path) -> int:
    return beat.stat().st_size if beat.exists() else 0


async def _wait_until_started(beat: Path) -> None:
    async with asyncio.timeout(15):
        while not _count_beats(beat):  # noqa: ASYNC110  # another process writes it
            await asyncio.sleep(0.05)


async def _is_still_running(beat: Path) -> bool:
    before = _count_beats(beat)
    await asyncio.sleep(1)
    return _count_beats(beat) > before


async def test_interrupting_shell_command_stops_child(command: str, beat: Path) -> None:
    """Interrupting a `!` command must not leave its child running."""
    app = DeepAgentsApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._handle_shell_command(command)
        await _wait_until_started(beat)

        app.action_interrupt()
        async with asyncio.timeout(15):
            while app._shell_running:
                await pilot.pause(0.05)

        assert not await _is_still_running(beat)


async def test_cancelling_startup_command_stops_child(command: str, beat: Path) -> None:
    """Cancelling `--startup-cmd` must not leave its child running."""
    task = asyncio.create_task(
        _run_startup_command(command, Console(file=io.StringIO()), quiet=True)
    )
    await _wait_until_started(beat)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not await _is_still_running(beat)


async def test_tree_kill_falls_back_to_root_without_taskkill() -> None:
    """The root process is still killed when `taskkill` cannot be found."""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-c", "import time; time.sleep(20)"
    )

    with patch("deepagents_code._process._windows_taskkill_path", return_value=None):
        await terminate_windows_tree(process)

    async with asyncio.timeout(10):
        assert await process.wait() != 0
