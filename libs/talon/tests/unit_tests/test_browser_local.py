"""Offline checks for the local Chrome launch."""

from __future__ import annotations

import hashlib
import os
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_talon import browser_local

if TYPE_CHECKING:
    from pathlib import Path


async def test_chrome_allows_only_the_canonical_stagehand_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
