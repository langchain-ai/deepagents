"""The question asked before a Robin deployment gets the LangSmith sign-in."""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Static

from deepagents_code.tui.modals import robin_share
from deepagents_code.tui.modals.robin_share import RobinShareScreen


@pytest.fixture(autouse=True)
def read_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Take an answer as soon as the question is up, as if it had been read."""
    monkeypatch.setattr(robin_share, "_SETTLE", 0)


async def _answer(*keys: str) -> tuple[list[bool | None], str]:
    """Ask the question, press `keys`, and return the answers and what was shown."""
    answers: list[bool | None] = []
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = RobinShareScreen(
            robin_host="robin.example.com", langsmith_host="api.smith.example.com"
        )
        app.push_screen(screen, answers.append)
        await pilot.pause()
        shown = " ".join(str(part.render()) for part in screen.query(Static))
        for key in keys:
            await pilot.press(key)
        await pilot.pause()
    return answers, shown


async def test_the_question_says_who_is_asking_and_what_sharing_means() -> None:
    _answers, shown = await _answer()

    assert "Robin at robin.example.com asks for your LangSmith sign-in" in shown
    assert "api.smith.example.com" in shown
    assert "act as you across LangSmith" in shown


@pytest.mark.parametrize(
    ("keys", "answers"),
    [
        (("y",), [True]),
        (("n",), [False]),
        (("escape",), [False]),
        (("enter", "space", "tab"), []),
        (("enter", "n"), [False]),
    ],
)
async def test_only_a_deliberate_yes_shares(
    keys: tuple[str, ...], answers: list[bool]
) -> None:
    given, _shown = await _answer(*keys)

    assert given == answers


@pytest.mark.parametrize(
    ("keys", "answers"),
    [
        (("y",), []),
        (("y", "y"), []),
        (("y", "n"), [False]),
        (("escape",), [False]),
    ],
)
async def test_a_yes_typed_before_the_question_could_be_read_does_not_share(
    monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...], answers: list[bool]
) -> None:
    monkeypatch.setattr(robin_share, "_SETTLE", 60)

    given, _shown = await _answer(*keys)

    assert given == answers
