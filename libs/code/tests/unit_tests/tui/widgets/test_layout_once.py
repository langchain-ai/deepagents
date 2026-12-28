"""Tests for laying out a growing transcript widget once per update."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from textual.app import App, ComposeResult
from textual.containers import VerticalScroll
from textual.widget import Widget
from textual.widgets import Static

from deepagents_code.app import _ChatScroll
from deepagents_code.tui.widgets._layout_once import lays_out_once
from deepagents_code.tui.widgets.final_markdown import FinalMarkdown
from deepagents_code.tui.widgets.message_list import MessageList
from deepagents_code.tui.widgets.messages import AssistantMessage

if TYPE_CHECKING:
    import pytest
    from textual.geometry import Size
    from textual.pilot import Pilot

_DECORATED = (FinalMarkdown, AssistantMessage, MessageList, _ChatScroll)
"""Transcript classes that take a new size without a second layout."""


class _LayoutCounter:
    """Counts the layout passes of an app's screen."""

    def __init__(self, app: App[None]) -> None:
        self.passes = 0
        app.screen.screen_layout_refresh_signal.subscribe(
            app, self._count, immediate=True
        )

    def _count(self, _screen: object) -> None:
        self.passes += 1


async def _settle(pilot: Pilot[None]) -> None:
    """Run every layout pass that the last change asked for."""
    for _ in range(4):
        await pilot.pause()


@lays_out_once()
class _Growing(Static):
    """A block of text that takes a new height without a second layout."""


@lays_out_once(unless_resized=True)
class _Viewport(VerticalScroll):
    """A scroll container that keeps the second layout when its box changes."""


def _lines(count: int) -> str:
    return "\n".join(f"line {index}" for index in range(count))


class _GrowApp(App[None]):
    """A decorated block that overflows a decorated scroll container."""

    CSS = """
    #viewport { height: 6; }
    #block { height: auto; }
    """

    def compose(self) -> ComposeResult:
        with _Viewport(id="viewport"):
            yield _Growing(_lines(8), id="block")


class TestLaysOutOnce:
    """The decorator drops the second layout, and only where it is safe."""

    async def test_growth_takes_one_layout_pass(self) -> None:
        """A decorated widget that grows inside a decorated container."""
        app = _GrowApp()
        async with app.run_test(size=(40, 12)) as pilot:
            await _settle(pilot)
            counter = _LayoutCounter(app)
            viewport = app.query_one("#viewport", _Viewport)

            app.query_one("#block", _Growing).update(_lines(10))
            await _settle(pilot)

            assert counter.passes == 1
            assert viewport.virtual_size.height == 10
            assert viewport.max_scroll_y == 4

    async def test_resized_container_keeps_the_second_pass(self) -> None:
        """A container whose own box changed lays out again, as stock does."""
        app = _GrowApp()
        async with app.run_test(size=(40, 12)) as pilot:
            await _settle(pilot)
            counter = _LayoutCounter(app)
            viewport = app.query_one("#viewport", _Viewport)

            viewport.styles.height = 4
            app.query_one("#block", _Growing).update(_lines(10))
            await _settle(pilot)

            assert counter.passes > 1
            assert viewport.outer_size.height == 4
            assert viewport.virtual_size.height == 10
            assert viewport.max_scroll_y == 6

    def test_changed_textual_method_keeps_stock_behavior(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A `_size_updated` with other parameters is left as Textual wrote it."""

        class _Changed(Widget):
            def _size_updated(  # ty: ignore[invalid-method-override]
                self, size: Size, virtual_size: Size, container_size: Size
            ) -> bool:
                return super()._size_updated(size, virtual_size, container_size)

        stock = _Changed._size_updated

        with caplog.at_level(logging.WARNING):
            decorated = lays_out_once()(_Changed)

        assert decorated is _Changed
        assert _Changed._size_updated is stock
        assert "Single layout pass skipped for _Changed" in caplog.text


_PARAGRAPH = "word " * 30
"""A paragraph that wraps onto several lines at the test widths."""


class _TranscriptApp(App[None]):
    """The transcript widgets of the real app, without the rest of it."""

    CSS = """
    #messages { layout: stream; height: auto; }
    """

    def compose(self) -> ComposeResult:
        with _ChatScroll(id="chat"), MessageList(id="messages"):
            yield Static("question", id="question")
            yield AssistantMessage(id="reply")


def _frame(app: App[None]) -> dict[str, Any]:
    """Return what the user sees, and the scroll state behind it."""
    chat = app.query_one("#chat", _ChatScroll)
    return {
        "screen": [strip.text for strip in app.screen._compositor.render_strips()],
        "scroll_y": chat.scroll_y,
        "max_scroll_y": chat.max_scroll_y,
        "virtual_size": chat.virtual_size,
        "scrollbar": chat.show_vertical_scrollbar,
        "anchored": chat.is_anchored,
    }


async def _stream_a_reply() -> tuple[list[dict[str, Any]], list[int]]:
    """Stream a reply through overflow, a scroll up, and a resize.

    Returns:
        The settled frame after each step, and the layout passes of each
            append that only made the reply taller.
    """
    frames: list[dict[str, Any]] = []
    growth_passes: list[int] = []
    app = _TranscriptApp()
    async with app.run_test(size=(60, 14)) as pilot:
        await _settle(pilot)
        chat = app.query_one("#chat", _ChatScroll)
        reply = app.query_one("#reply", AssistantMessage)
        chat.anchor()
        counter = _LayoutCounter(app)

        async def append(index: int) -> None:
            passes, scrollbar = counter.passes, chat.show_vertical_scrollbar
            mounted = bool(reply.query(FinalMarkdown))
            await reply.append_content(f"{index} {_PARAGRAPH}\n\n")
            await reply._flush_pending_append()
            await _settle(pilot)
            frames.append(_frame(app))
            # The first append mounts the markdown widget, and the append that
            # overflows the viewport shows the scrollbar. Both lay out again.
            if mounted and scrollbar == chat.show_vertical_scrollbar:
                growth_passes.append(counter.passes - passes)

        for index in range(8):
            await append(index)
        chat.release_anchor()
        chat.scroll_to(y=2, animate=False)
        await _settle(pilot)
        await append(8)
        chat.anchor()
        await _settle(pilot)
        await append(9)
        await pilot.resize_terminal(44, 10)
        await _settle(pilot)
        frames.append(_frame(app))
        await append(10)
        await reply.stop_stream()
        await _settle(pilot)
        frames.append(_frame(app))
    return frames, growth_passes


class TestStreamingReplyLayout:
    """A streaming reply lays out once per update and looks as it did."""

    async def test_each_update_takes_one_layout_pass(self) -> None:
        """Appended text that changes the reply's height lays out once."""
        frames, growth_passes = await _stream_a_reply()

        assert growth_passes == [1] * len(growth_passes)
        # The reply grew both before and after the transcript overflowed.
        assert not frames[1]["scrollbar"]
        assert frames[-1]["scrollbar"]
        # The append made while scrolled up left the view where the user put it.
        assert frames[8]["scroll_y"] == 2
        assert frames[8]["max_scroll_y"] > 2
        assert frames[-1]["scroll_y"] == frames[-1]["max_scroll_y"]

    async def test_frames_match_stock_textual(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Every settled frame is the one Textual's second layout produced."""
        frames, _ = await _stream_a_reply()

        for widget_class in _DECORATED:
            monkeypatch.delattr(widget_class, "_size_updated")
        stock_frames, stock_passes = await _stream_a_reply()

        assert frames == stock_frames
        # The comparison is against a run that did lay out twice.
        assert all(passes > 1 for passes in stock_passes)
