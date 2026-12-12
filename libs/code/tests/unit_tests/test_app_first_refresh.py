"""Startup work that must not compete with the initial frame."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

from deepagents_code.app import DeepAgentsApp

if TYPE_CHECKING:
    import pytest


async def test_startup_workers_wait_for_first_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = DeepAgentsApp(server_kwargs={"assistant_id": "agent", "model_name": None})

    def check_prewarm_registered() -> None:
        assert app._prewarm_worker is not None

    prewarm = MagicMock()
    redaction = AsyncMock()
    branch = AsyncMock()
    server = MagicMock(side_effect=check_prewarm_registered)
    # The chat input's `@@` completion warmer reads the stored threads.
    threads = AsyncMock(return_value=[])
    monkeypatch.setattr(app, "_prewarm_deferred_imports", prewarm)
    monkeypatch.setattr(app, "_install_deferred_langsmith_redaction", redaction)
    monkeypatch.setattr(app, "_refresh_git_branch", branch)
    monkeypatch.setattr(app, "_post_paint_init", AsyncMock())
    monkeypatch.setattr(app, "_start_server_worker", server)
    monkeypatch.setattr("deepagents_code.sessions.list_threads", threads)
    mount = DeepAgentsApp.on_mount

    def before_workers() -> None:
        assert app._prewarm_worker is None
        assert app._startup_task is None
        redaction.assert_not_called()
        server.assert_not_called()
        threads.assert_not_called()

    async def mount_with_probe(self: DeepAgentsApp) -> None:
        self.call_after_refresh(before_workers)
        await mount(self)

    monkeypatch.setattr(DeepAgentsApp, "on_mount", mount_with_probe)
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._await_prewarm_imports()
        prewarm.assert_called_once_with()
        server.assert_called_once_with()
        redaction.assert_awaited_once_with()
        branch.assert_awaited_once_with()
        threads.assert_awaited_once()
