"""Unit tests for the cheap `Static` update helpers."""

from __future__ import annotations

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Static

from deepagents_code.tui.widgets._static_update import update_full_width


class LineApp(App[None]):
    """A full-width line with a fixed line below it."""

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static("Read 1 file", id="line")
            yield Static("below", id="below")


class TestUpdateFullWidth:
    """A full-width line relayouts only when it wraps differently."""

    async def test_same_height_update_repaints_without_layout(
        self, screen_layouts: list[None]
    ) -> None:
        """New text on the same number of rows moves nothing."""
        async with LineApp().run_test(size=(40, 10)) as pilot:
            line = pilot.app.query_one("#line", Static)
            await pilot.pause()
            screen_layouts.clear()

            update_full_width(line, Content("Read 2 files"))
            await pilot.pause()

            assert screen_layouts == []
            assert str(line.render()) == "Read 2 files"

    async def test_taller_text_moves_what_follows(self) -> None:
        """Text that wraps onto another row must push the next widget down."""
        async with LineApp().run_test(size=(20, 10)) as pilot:
            line = pilot.app.query_one("#line", Static)
            below = pilot.app.query_one("#below", Static)
            await pilot.pause()
            assert below.region.y == 1

            update_full_width(line, Content("Read 2 files, ran 3 shell commands"))
            await pilot.pause()

            assert line.size.height == 2
            assert below.region.y == 2

            update_full_width(line, Content("Read 3 files"))
            await pilot.pause()

            assert line.size.height == 1
            assert below.region.y == 1

    async def test_update_before_the_first_layout_is_measured_later(self) -> None:
        """A line with no size yet cannot be compared, so it relayouts."""
        async with LineApp().run_test(size=(20, 10)) as pilot:
            scroll = pilot.app.query_one(VerticalScroll)
            late = Static("x", id="late")
            await scroll.mount(late, before=0)

            update_full_width(late, Content("Read 2 files, ran 3 shell commands"))
            await pilot.pause()

            assert late.size.height == 2
            assert pilot.app.query_one("#line", Static).region.y == 2
