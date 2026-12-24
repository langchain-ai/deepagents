"""Tests for the on-demand session recap."""

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_code.recap import limit_recap
from deepagents_code.tui.widgets.messages import AppMessage, UserMessage

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from deepagents_code.app import DeepAgentsApp


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Goal.\nNext action.  ", "Goal. Next action."),
        ("x " * 45, " ".join(["x"] * 39)),
        ("x" * 398 + " next", "x" * 398),
        ("x" * 401, "x" * 400),
    ],
)
def test_limit_recap(raw: str, expected: str) -> None:
    assert limit_recap(raw) == expected


async def test_recap_renders_without_opening_side_chat(
    btw_app: tuple[DeepAgentsApp, MagicMock],
) -> None:
    app, remote = btw_app
    remote.abtw.return_value = "Fix the cache.\nNext, run the regression test."
    async with app.run_test(size=(110, 36)) as pilot:
        await pilot.pause()
        app._connecting = False
        await pilot.press(*"/recap", "enter")
        await pilot.pause()
        assert any(
            str(message.render()) == "Fix the cache. Next, run the regression test."
            for message in app.query(AppMessage)
        )
        assert remote.abtw.await_args.kwargs == {
            "config": {"configurable": {"thread_id": "btw-test"}}
        }


@pytest.mark.parametrize("submission", ["next", "/version"])
async def test_recap_only_drops_result_after_a_new_agent_prompt(
    btw_app: tuple[DeepAgentsApp, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    submission: str,
) -> None:
    app, remote = btw_app
    started = asyncio.Event()
    finish = asyncio.Event()

    async def delayed_recap(*_args: object, **_kwargs: object) -> str:
        started.set()
        await finish.wait()
        return "Stale next action."

    remote.abtw.side_effect = delayed_recap
    monkeypatch.setattr(app, "_handle_version_command", AsyncMock())
    send = AsyncMock()
    monkeypatch.setattr(app, "_send_to_agent", send)
    async with app.run_test(size=(110, 36)) as pilot:
        await pilot.pause()
        app._connecting = False
        await pilot.press(*"/recap", "enter")
        await asyncio.wait_for(started.wait(), timeout=5)
        (worker,) = [worker for worker in app.workers if worker.group == "recap"]
        await pilot.press(*submission, "enter")
        if submission == "/version":
            send.assert_not_awaited()
        else:
            send.assert_awaited_once_with(submission)
        assert app.query(UserMessage)
        finish.set()
        await worker.wait()
        assert any(
            str(message.render()) == "Stale next action."
            for message in app.query(AppMessage)
        ) == (submission == "/version")
