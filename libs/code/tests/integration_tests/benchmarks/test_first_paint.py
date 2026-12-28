"""Measure a fresh CLI process up to the welcome banner, without a configured model."""

from __future__ import annotations

import errno
import os
import select
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_benchmark.fixture import BenchmarkFixture


@pytest.mark.benchmark
@pytest.mark.skipif(sys.platform == "win32", reason="Requires a POSIX pseudo-terminal")
def test_first_paint(benchmark: BenchmarkFixture, tmp_path: Path) -> None:
    """Time the first visible workspace path, excluding child shutdown."""
    import pty
    import termios

    workspace = tmp_path / "paint-workspace"
    (workspace / ".git").mkdir(parents=True)
    env = {
        "GIT_CEILING_DIRECTORIES": str(tmp_path),
        "PATH": os.defpath,
        "HOME": str(tmp_path),
        "TERM": "xterm-256color",
        "DEEPAGENTS_HOME": str(tmp_path / ".deepagents"),
        "DEEPAGENTS_CODE_AUTO_UPDATE": "0",
        "DEEPAGENTS_CODE_NO_UPDATE_CHECK": "1",
        "DEEPAGENTS_CODE_ONBOARDING": "0",
        "DEEPAGENTS_CODE_READ_PROJECT_DOTENV": "0",
        "DEEPAGENTS_CODE_SPLASH_SHOW_CWD": "1",
    }
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from deepagents_code import _dep_floor_check as deps\n"
                "if stale := deps._collect_violations():\n"
                "    deps.mute_dep_floor_mismatch(deps._mismatch_fingerprint(stale))"
            ),
        ],
        cwd=workspace,
        env=env,
        check=True,
        timeout=10,
    )
    child: subprocess.Popen[bytes] | None = None
    master = slave = -1

    def setup() -> None:
        nonlocal master, slave
        master, slave = pty.openpty()
        termios.tcsetwinsize(slave, (40, 120))

    def stop() -> None:
        nonlocal child, master, slave
        if child is not None:
            child.kill()
            child.wait(timeout=5)
            child = None
        if master != -1:
            os.close(master)
            os.close(slave)
            master = slave = -1

    def launch() -> None:
        nonlocal child
        child = subprocess.Popen(
            [sys.executable, "-m", "deepagents_code", "--no-mcp"],
            cwd=workspace,
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        output = bytearray()
        while (remaining := deadline - time.monotonic()) > 0:
            if select.select([master], [], [], min(remaining, 0.1))[0]:
                try:
                    output.extend(os.read(master, 65536))
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
                    break
                if b"~/paint-workspace" in output:
                    return
            elif child.poll() is not None:
                break
        pytest.fail(f"No welcome banner (exit={child.poll()}): {output[-500:]!r}")

    try:
        benchmark.pedantic(launch, rounds=5, setup=setup, teardown=stop)
    finally:
        stop()
