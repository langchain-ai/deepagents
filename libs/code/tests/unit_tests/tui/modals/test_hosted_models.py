"""The list a hosted session shows of the models its service offers."""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import OptionList, Static

from deepagents_code.client.hosted_agent import HostedModel, HostedModelChoice
from deepagents_code.tui.modals.hosted_models import HostedModelsScreen

_MODELS = (
    HostedModel("a:careful", "Careful", ("low", "high"), "high"),
    HostedModel("b:fast", "Fast [bold]one[/bold]", ("low",), "low"),
    HostedModel("c:a-model-with-a-long-name", "Long", ("low", "medium"), "medium"),
)


async def _pick(
    *keys: str, model: str = "b:fast", effort: str = "low"
) -> tuple[list[str | None], list[str], str]:
    """Show the list, press `keys`, and return the choices, the rows and the rest."""
    chosen: list[str | None] = []
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = HostedModelsScreen(
            HostedModelChoice(_MODELS, model, effort), service="Elsewhere"
        )
        app.push_screen(screen, chosen.append)
        await pilot.pause()
        shown = " ".join(str(part.render()) for part in screen.query(Static))
        rows = [str(option.prompt) for option in screen.query_one(OptionList).options]
        for key in keys:
            await pilot.press(key)
        await pilot.pause()
    return chosen, rows, shown


async def test_each_model_is_shown_with_the_name_the_service_gives_it() -> None:
    _chosen, rows, shown = await _pick()

    assert "Elsewhere model" in shown
    assert rows[0].startswith("Careful ")
    assert rows[0].endswith("a:careful")
    # Nothing in a label is read as markup, and the model in effect says so.
    assert rows[1].startswith("Fast [bold]one[/bold] ")
    assert rows[1].endswith("b:fast • current, low")
    # The names line up in a column.
    assert rows[0].index("a:careful") == rows[2].index("c:a-model")


@pytest.mark.parametrize(
    ("keys", "chosen"),
    [
        # The list starts on the model in effect.
        (("enter",), ["b:fast"]),
        (("down", "enter"), ["c:a-model-with-a-long-name"]),
        (("up", "enter"), ["a:careful"]),
        (("tab", "enter"), ["c:a-model-with-a-long-name"]),
        (("shift+tab", "enter"), ["a:careful"]),
        (("escape",), [None]),
    ],
)
async def test_a_model_is_chosen_with_the_keyboard(
    keys: tuple[str, ...], chosen: list[str | None]
) -> None:
    picked, _rows, _shown = await _pick(*keys)

    assert picked == chosen


async def test_a_thread_left_to_the_service_says_so_and_starts_at_the_top() -> None:
    chosen, rows, shown = await _pick("enter", model="", effort="")

    assert "Elsewhere picks the model for this thread until you choose one." in shown
    assert not any("current" in row for row in rows)
    assert chosen == ["a:careful"]


async def test_the_apps_shift_tab_binding_has_an_action_to_call() -> None:
    # The app binds Shift+Tab ahead of every screen and hands it to a screen
    # with `action_move_up`: without one the key does nothing in the real app.
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = HostedModelsScreen(
            HostedModelChoice(_MODELS, "b:fast", "low"), service="Elsewhere"
        )
        app.push_screen(screen)
        await pilot.pause()
        rows = screen.query_one(OptionList)
        await pilot.press("down")
        before = rows.highlighted
        assert before is not None

        screen.action_move_up()

        assert rows.highlighted == before - 1
