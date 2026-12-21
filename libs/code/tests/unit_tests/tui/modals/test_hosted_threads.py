"""The list a hosted session shows of the person's threads in its service."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from textual.app import App
from textual.widgets import OptionList, Static

from deepagents_code.client.hosted_agent import HostedThreadEntry
from deepagents_code.tui.modals.hosted_threads import HostedThreadsScreen

_THREADS = (
    HostedThreadEntry(
        thread="t1",
        title="Fix the flaky test",
        repository="org/repo",
        updated=datetime.now(tz=UTC) - timedelta(hours=2),
        current=True,
    ),
    HostedThreadEntry(
        thread="t2",
        title="Rename [bold]the[/bold] widget " + "at great length " * 6,
        repository="org/other",
        working=True,
    ),
    HostedThreadEntry(thread="t3", title="Write the release notes"),
)


async def _pick(
    *keys: str, threads: tuple[HostedThreadEntry, ...] = _THREADS
) -> tuple[list[str | None], list[str], str]:
    """Show the list, press `keys`, and return the choices, the rows and the rest."""
    chosen: list[str | None] = []
    app: App[None] = App()
    async with app.run_test(size=(110, 30)) as pilot:
        screen = HostedThreadsScreen(threads, service="Elsewhere")
        app.push_screen(screen, chosen.append)
        await pilot.pause()
        shown = " ".join(str(part.render()) for part in screen.query(Static))
        for key in keys:
            await pilot.press(key)
        await pilot.pause()
        rows = [
            str(option.prompt)
            for option_list in screen.query(OptionList)
            for option in option_list.options
        ]
    return chosen, rows, shown


async def test_each_thread_is_shown_with_what_is_known_about_it() -> None:
    _chosen, rows, shown = await _pick()

    assert "Elsewhere threads" in shown
    assert rows[0].startswith("Fix the flaky test ")
    assert "2h ago" in rows[0]
    assert rows[0].endswith("current")
    # A long title is cut, and nothing in it is read as markup.
    assert rows[1].startswith("Rename [bold]the[/bold] widget at great")
    assert "at great length at great length" not in rows[1]
    assert rows[1].endswith("working")
    # The details line up in a column, whatever the title's length.
    assert rows[0].index("org/repo") == rows[1].index("org/other")
    assert rows[2] == "Write the release notes"


@pytest.mark.parametrize(
    ("keys", "chosen"),
    [
        (("enter",), ["t1"]),
        (("down", "enter"), ["t2"]),
        (("tab", "tab", "shift+tab", "enter"), ["t2"]),
        (("down", "down", "up", "up", "enter"), ["t1"]),
        (("escape",), [None]),
        # Typing narrows the list to matching titles and repositories.
        (("r", "e", "l", "e", "a", "s", "e", "enter"), ["t3"]),
        (("o", "t", "h", "e", "r", "enter"), ["t2"]),
        # Enter on a list with nothing left chooses nothing.
        (("z", "z", "z", "enter"), []),
        (("z", "z", "z", "enter", "escape"), [None]),
    ],
)
async def test_the_highlighted_thread_is_the_one_opened(
    keys: tuple[str, ...], chosen: list[str | None]
) -> None:
    given, _rows, _shown = await _pick(*keys)

    assert given == chosen


async def test_typing_leaves_only_the_threads_that_match() -> None:
    _chosen, rows, _shown = await _pick("o", "r", "g", "/")

    assert len(rows) == 2


async def test_a_service_with_no_threads_says_so() -> None:
    chosen, rows, shown = await _pick("down", "enter", "escape", threads=())

    assert rows == []
    assert "Elsewhere lists no threads for you yet." in shown
    assert chosen == [None]


async def test_the_apps_shift_tab_binding_has_an_action_to_call() -> None:
    # The app binds Shift+Tab ahead of every screen and hands it to a screen
    # with `action_move_up`: without one the key does nothing in the real app.
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        screen = HostedThreadsScreen(_THREADS, service="Elsewhere")
        app.push_screen(screen)
        await pilot.pause()
        rows = screen.query_one(OptionList)
        await pilot.press("down")
        before = rows.highlighted
        assert before is not None

        screen.action_move_up()

        assert rows.highlighted == before - 1


async def test_a_title_cut_short_keeps_its_distance_without_unicode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.config import ASCII_GLYPHS

    # Without Unicode the ellipsis is three characters, not one.
    monkeypatch.setattr(
        "deepagents_code.tui.modals.hosted_threads.get_glyphs", lambda: ASCII_GLYPHS
    )

    _chosen, rows, _shown = await _pick()

    assert "...  org/other" in rows[1]
    assert rows[1].index("org/other") == rows[0].index("org/repo")
