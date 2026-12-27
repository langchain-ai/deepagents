"""Tests for the transcript row container."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Static

from deepagents_code.tui.widgets.message_list import MessageList

if TYPE_CHECKING:
    from textual.pilot import Pilot


def _lines(count: int) -> str:
    return "\n".join(f"line {index}" for index in range(count))


class _RowsApp(App[None]):
    """Three transcript rows in a stream layout, the first with a child."""

    CSS = """
    #messages { layout: stream; height: auto; }
    #first { height: auto; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(), MessageList(id="messages"):
            with Vertical(id="first"):
                yield Static(_lines(6), id="first-body")
            yield Static(_lines(2), id="second")
            yield Static(_lines(1), id="third")


async def _settle(pilot: Pilot[None]) -> None:
    """Run every layout pass that the last change asked for."""
    for _ in range(4):
        await pilot.pause()


def _row_spans(app: App[None]) -> list[tuple[int, int]]:
    """Return the top and height of each displayed row, in order."""
    return [
        (row.region.y, row.region.height)
        for row in app.query_one("#messages").children
        if row.display
    ]


class TestMessageList:
    """Rows are placed where their current heights put them."""

    async def test_row_changed_by_its_child_is_placed_again(self) -> None:
        """A row that shrank is not kept at its old height by a later row."""
        app = _RowsApp()
        async with app.run_test(size=(40, 20)) as pilot:
            await _settle(pilot)
            assert _row_spans(app) == [(0, 6), (6, 2), (8, 1)]

            # The child shrinks its row in the same turn as a later row asks
            # for layout, as when reasoning collapses and the reply starts.
            app.query_one("#first-body", Static).update("line 0")
            app.query_one("#third", Static).update(_lines(3))
            await _settle(pilot)

            assert _row_spans(app) == [(0, 1), (1, 2), (3, 3)]
            assert app.query_one("#messages").outer_size.height == 6

    async def test_rows_swapped_in_one_turn_move_the_rows_below(self) -> None:
        """Hiding one row and showing another moves the rows after them."""
        app = _RowsApp()
        async with app.run_test(size=(40, 20)) as pilot:
            first = app.query_one("#first")
            second = app.query_one("#second")
            second.display = False
            await _settle(pilot)
            assert _row_spans(app) == [(0, 6), (6, 1)]

            first.display = False
            second.display = True
            await _settle(pilot)

            assert _row_spans(app) == [(0, 2), (2, 1)]
            assert app.query_one("#messages").outer_size.height == 3

    async def test_append_and_grow_reuse_unchanged_rows(self) -> None:
        """Appending a prompt while the last row grows preserves earlier placements."""
        app = _RowsApp()
        async with app.run_test(size=(40, 20)) as pilot:
            await _settle(pilot)
            messages = app.query_one("#messages", MessageList)
            before = messages.arrange(messages.size).placements
            with app.batch_update():
                app.query_one("#third", Static).update(_lines(4))
                await messages.mount(Static(_lines(2)))
            await _settle(pilot)

            after = messages.arrange(messages.size).placements
            assert after[0] is before[0]
            assert after[1] is before[1]
            assert _row_spans(app) == [(0, 6), (6, 2), (8, 4), (12, 2)]

    async def test_unchanged_rows_keep_their_placements(self) -> None:
        """A growing last row does not make the layout place the rows above."""
        app = _RowsApp()
        async with app.run_test(size=(40, 20)) as pilot:
            await _settle(pilot)
            messages = app.query_one("#messages", MessageList)
            layout = messages.layout
            placed = list(layout._cached_placements)  # ty: ignore[unresolved-attribute]

            app.query_one("#third", Static).update(_lines(4))
            await _settle(pilot)

            kept = layout._cached_placements  # ty: ignore[unresolved-attribute]
            assert kept[0] is placed[0]
            assert kept[1] is placed[1]
            assert _row_spans(app) == [(0, 6), (6, 2), (8, 4)]
