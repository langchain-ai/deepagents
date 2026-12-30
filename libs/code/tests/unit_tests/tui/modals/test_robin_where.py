"""The question that asks where a person's Robin is."""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Input, Static

from deepagents_code.tui.modals.robin_where import RobinWhereScreen


async def _answer(*typed: str, then: tuple[str, ...] = ()) -> tuple[list[object], str]:
    """Ask, submit each of `typed`, press `then`, and return answers and the error."""
    answers: list[object] = []
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = RobinWhereScreen()
        app.push_screen(screen, answers.append)
        await pilot.pause()
        for text in typed:
            screen.query_one(Input).value = text
            await pilot.press("enter")
            await pilot.pause()
        for key in then:
            await pilot.press(key)
        await pilot.pause()
        error = (
            str(screen.query_one("#robin-where-error", Static).render())
            if screen.is_attached
            else ""
        )
    return answers, error


@pytest.mark.parametrize(
    ("typed", "backend"),
    [
        ("https://robin.example.com", "https://robin.example.com"),
        ("robin.example.com", "https://robin.example.com"),
        (
            " Robin.example.com:443/v1/platform/robin/ ",
            "https://robin.example.com/v1/platform/robin",
        ),
    ],
)
async def test_an_address_is_taken_with_or_without_its_scheme(
    typed: str, backend: str
) -> None:
    answers, _error = await _answer(typed)

    assert answers == [backend]


@pytest.mark.parametrize(
    "typed",
    ["http://robin.example.com", "robin.example.com/path/../robin", "not a url"],
)
async def test_what_is_not_an_address_keeps_the_question_open(typed: str) -> None:
    answers, error = await _answer(typed)

    assert answers == []
    assert "Enter an HTTPS deployment URL" in error


async def test_a_second_try_is_taken() -> None:
    answers, _error = await _answer("nope nope", "robin.example.com")

    assert answers == ["https://robin.example.com"]


async def test_nothing_typed_or_escape_gives_no_address() -> None:
    nothing, error = await _answer("")
    cancelled, _error = await _answer(then=("escape",))

    assert nothing == []
    assert error == ""
    assert cancelled == [None]
