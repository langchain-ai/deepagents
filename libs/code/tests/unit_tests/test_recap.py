"""Tests for the on-demand session recap."""

from typing import TYPE_CHECKING

import pytest

from deepagents_code.recap import limit_recap
from deepagents_code.tui.widgets.messages import AppMessage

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
