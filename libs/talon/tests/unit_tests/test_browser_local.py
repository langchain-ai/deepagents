"""Offline checks for the local Chrome launch."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_talon import browser_local
from deepagents_talon.browser_sessions import (
    BrowserLaunchCleanCancellation,
    BrowserLaunchCleanError,
)

if TYPE_CHECKING:
    from pathlib import Path


async def test_chrome_allows_only_the_canonical_stagehand_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", "1")
    extension = tmp_path / "extension"
    extension.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(extension, target_is_directory=True)
    monkeypatch.setitem(
        sys.modules, "stagehand", SimpleNamespace(Stagehand=None, local_browser=None)
    )
    monkeypatch.setitem(
        sys.modules,
        "stagehand.extension_assets",
        SimpleNamespace(extension_directory=lambda: alias),
    )
    spawn = AsyncMock(return_value=SimpleNamespace(returncode=1))
    monkeypatch.setattr(browser_local.asyncio, "create_subprocess_exec", spawn)
    lease = browser_local.LocalBrowserLease(tmp_path, persistent=True)
    digest = hashlib.sha256(os.fsencode(extension.resolve())).digest()[:16]
    alphabet = "abcdefghijklmnop"
    extension_id = "".join(alphabet[byte >> 4] + alphabet[byte & 15] for byte in digest)

    with pytest.raises(browser_local.LocalBrowserError, match="exited during launch"):
        await lease.start("chrome")
    assert [arg for arg in spawn.await_args.args if arg.startswith("--remote-allow-origins")] == [
        f"--remote-allow-origins=chrome-extension://{extension_id}"
    ]

    spawn.reset_mock()
    extension.rmdir()
    with pytest.raises(FileNotFoundError):
        await lease.start("chrome")
    spawn.assert_not_awaited()


@pytest.mark.parametrize("persistent", [False, True])
async def test_no_launch_without_explicit_host_acknowledgment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, persistent: bool
) -> None:
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", "0")
    spawn = AsyncMock()
    monkeypatch.setattr(browser_local.asyncio, "create_subprocess_exec", spawn)
    lease = browser_local.LocalBrowserLease(tmp_path, persistent=persistent)
    with pytest.raises(browser_local.LocalBrowserError, match="single-user"):
        await lease.start("chrome")
    spawn.assert_not_awaited()


async def test_profile_lock_contention_is_a_clean_start_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "browser-profiles"
    root.mkdir(mode=0o700)
    fcntl = pytest.importorskip("fcntl")

    provider = browser_local.LocalBrowserProvider(tmp_path, executable="chrome")
    monkeypatch.setattr(provider, "available", lambda: True)
    start = AsyncMock()
    monkeypatch.setattr(browser_local.LocalBrowserLease, "start", start)
    with (root / "main.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BrowserLaunchCleanError):
            await provider.start(persistent=True)
        start.assert_not_awaited()
    lease = await provider.start(persistent=True)
    await lease.stop()


@pytest.mark.parametrize("exists", [False, True])
async def test_exec_errors_identifying_the_executable_are_clean_start_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, exists: bool
) -> None:
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", "1")
    executable = tmp_path / "chrome"
    if exists:
        executable.touch(mode=0o600)
    monkeypatch.setitem(
        sys.modules, "stagehand", SimpleNamespace(Stagehand=None, local_browser=None)
    )
    monkeypatch.setattr(browser_local, "_stagehand_origin", lambda: "chrome-extension://canary")
    provider = browser_local.LocalBrowserProvider(tmp_path, executable=str(executable))
    monkeypatch.setattr(provider, "available", lambda: True)

    with pytest.raises(BrowserLaunchCleanError) as caught:
        await provider.start(persistent=False)
    assert isinstance(caught.value.__cause__, PermissionError if exists else FileNotFoundError)
    assert not list((tmp_path / "browser-profiles").iterdir())


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_cancelled_start_only_reports_clean_after_disposing_owned_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cleanup_fails: bool
) -> None:
    provider = browser_local.LocalBrowserProvider(tmp_path, executable="chrome")
    monkeypatch.setattr(provider, "available", lambda: True)
    started = asyncio.Event()

    def terminate() -> None:
        if cleanup_fails:
            raise OSError

    async def wait() -> None:
        process.returncode = -15

    process = SimpleNamespace(returncode=None, terminate=terminate, wait=wait)

    async def start(lease: browser_local.LocalBrowserLease, _executable: str) -> None:
        lease.process = process
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(browser_local.LocalBrowserLease, "start", start)
    launch = asyncio.create_task(provider.start(persistent=False))
    await started.wait()
    launch.cancel()
    with pytest.raises(asyncio.CancelledError) as caught:
        await launch
    assert isinstance(caught.value, BrowserLaunchCleanCancellation) is not cleanup_fails
    assert (process.returncode is None) is cleanup_fails
    assert bool(list((tmp_path / "browser-profiles").iterdir())) is cleanup_fails
