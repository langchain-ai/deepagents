"""A long transcript scrolls and repaints without rebuilding the screen map.

Textual's compositor keeps a map of where every mounted widget is. Building it
takes time in proportion to the number of mounted widgets, so a long
transcript must not build it on each scroll step or spinner tick. These tests
bind both halves of that: the map is not built, and the screen still shows
what it shows on the stock Textual paths.
"""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest
from textual import events
from textual._compositor import Compositor
from textual.app import App, ComposeResult
from textual.widgets import Static

from deepagents_code import _textual_patches
from deepagents_code.app import DeepAgentsApp, _ChatScroll, _ThreadHistoryPayload
from deepagents_code.tui.widgets.message_store import MessageData, MessageType
from deepagents_code.tui.widgets.messages import (
    AssistantMessage,
    ToolCallMessage,
    ToolGroupSummary,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from textual._compositor import CompositorMap
    from textual.pilot import Pilot
    from textual.strip import Strip


class _MapBuilds:
    """Number of times the compositor built its map of every mounted widget."""

    def __init__(self) -> None:
        self.count = 0


@pytest.fixture
def map_builds(monkeypatch: pytest.MonkeyPatch) -> _MapBuilds:
    """Count the full-map builds of every compositor."""
    builds = _MapBuilds()
    stock = Compositor.full_map.fget
    assert stock is not None

    def counting(self: Compositor) -> CompositorMap:
        if self.root is not None and self._full_map_invalidated:
            builds.count += 1
        return stock(self)

    monkeypatch.setattr(Compositor, "full_map", property(counting))
    return builds


@contextmanager
def _stock_textual() -> Iterator[None]:
    """Run on the scroll and repaint paths that this package does not change."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            Compositor, "update_widgets", _textual_patches._original_update_widgets
        )
        patch.setattr(
            _ChatScroll, "_sync_hidden_scrollbar", lambda _self, _offset: None
        )
        yield


@asynccontextmanager
async def _chat_app(
    size: tuple[int, int] = (100, 30),
) -> AsyncIterator[tuple[DeepAgentsApp, Pilot[None]]]:
    app = DeepAgentsApp(agent=MagicMock())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(app, "_post_paint_init", AsyncMock())
        # The startup tip is picked at random, and a long one wraps on a
        # narrow terminal, which changes the height of the chat.
        patch.setattr("deepagents_code.app.show_startup_tip", lambda: False)
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            # A tool row imports `deepagents` on the UI thread, which can
            # deadlock against the prewarm thread that imports it too.
            await app._await_prewarm_imports()
            yield app, pilot


async def _fill(
    app: DeepAgentsApp, pilot: Pilot[None], *, prompts: int = 0, turns: int
) -> _ChatScroll:
    """Mount a transcript and follow its bottom.

    Args:
        app: The running app.
        pilot: Pilot of the running app.
        prompts: Plain prompt rows to mount first. They are cheap to mount, so
            they make the transcript long.
        turns: Finished turns to mount after them: a prompt, three tool rows
            that fold into one line, and a reply.

    Returns:
        The chat scroll container, at the bottom of the transcript.
    """
    for index in range(prompts):
        await app._mount_message(UserMessage(f"earlier question {index}"))
    for turn in range(turns):
        await app._mount_message(UserMessage(f"question {turn}"))
        for index in range(3):
            path = f"/repo/module_{turn}_{index}.py"
            tool = ToolCallMessage("read_file", {"file_path": path})
            await app._mount_message(tool)
            tool.set_running()
            tool.set_success("\n".join(f"line {line}" for line in range(8)))
        await app._mount_message(AssistantMessage(f"Reply {turn}.\n\n- one\n- two"))
    chat = app.query_one("#chat", _ChatScroll)
    chat.anchor()
    await pilot.pause()
    await pilot.pause()
    return chat


async def _wheel(pilot: Pilot[None], chat: _ChatScroll, *, steps: int) -> None:
    """Scroll `chat` up by `steps` wheel events, as a mouse or trackpad does."""
    for _ in range(steps):
        chat.post_message(
            events.MouseScrollUp(
                widget=chat,
                x=1,
                y=1,
                delta_x=0,
                delta_y=-1,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
            )
        )
        await pilot.pause()


def _chat_strips(app: App[None]) -> list[Strip]:
    """The part of each screen row that the chat covers."""
    region = app.query_one("#chat", _ChatScroll).region
    strips = app.screen._compositor.render_strips()[region.y : region.bottom]
    return [strip.crop(region.x, region.right) for strip in strips]


def _chat_rows(app: App[None]) -> list[str]:
    """Text and style of each chat row."""
    return [repr(list(strip)) for strip in _chat_strips(app)]


def _chat_text(app: App[None]) -> str:
    return "\n".join(strip.text for strip in _chat_strips(app))


async def _settled_chat_rows(app: App[None], pilot: Pilot[None]) -> list[str]:
    """Chat rows once the app has stopped changing them.

    A resize and a thread switch finish over several refreshes, and how many
    depends on how busy the machine is. Rows that hold still for a few frames
    are the ones a user ends up looking at.

    Returns:
        The rows after three consecutive frames without a change.
    """
    rows = _chat_rows(app)
    unchanged = 0
    while unchanged < 3:  # frames, as the docstring says
        await pilot.pause(0.05)
        latest = _chat_rows(app)
        unchanged = unchanged + 1 if latest == rows else 0
        rows = latest
    return rows


_OTHER_THREAD = _ThreadHistoryPayload(
    messages=[
        MessageData(type=MessageType.USER, content="other question", id="msg-other"),
        MessageData(
            type=MessageType.ASSISTANT, content="other answer", id="asst-other"
        ),
    ],
    context_tokens=0,
    model_spec="",
)


async def _scroll_resize_switch(
    builds: _MapBuilds,
) -> tuple[int, dict[str, list[str]]]:
    """Scroll a long transcript, resize the terminal, then switch threads.

    Returns:
        The map builds that scrolling cost, and the chat rows after each step.
    """
    seen: dict[str, list[str]] = {}
    async with _chat_app() as (app, pilot):
        chat = await _fill(app, pilot, prompts=250, turns=4)
        builds.count = 0
        await _wheel(pilot, chat, steps=20)
        scroll_builds = builds.count
        assert chat.scroll_y < chat.max_scroll_y
        seen["scrolled"] = _chat_rows(app)

        await pilot.resize_terminal(80, 24)
        seen["resized"] = await _settled_chat_rows(app, pilot)

        await app._clear_messages()
        await app._load_thread_history(
            thread_id="other", preloaded_payload=_OTHER_THREAD
        )
        seen["switched"] = await _settled_chat_rows(app, pilot)
        assert "other answer" in _chat_text(app)
    return scroll_builds, seen


async def test_wheel_scroll_builds_no_map_and_matches_stock_screen(
    map_builds: _MapBuilds,
) -> None:
    """Scrolling 250 rows builds no map, and resize and thread switch still paint."""
    builds, rows = await _scroll_resize_switch(map_builds)
    with _stock_textual():
        stock_builds, stock_rows = await _scroll_resize_switch(map_builds)

    assert builds == 0
    # Stock Textual builds the map on nearly every step, which shows that the
    # count is live.
    assert stock_builds >= 10
    assert rows == stock_rows


async def _update_folded_tool_row(builds: _MapBuilds) -> tuple[int, list[str]]:
    """Finish a tool call while its row is folded, then unfold the row.

    Returns:
        The map builds that the update cost, and the chat rows once the row
        and its output are unfolded. A map that the update left stale counts
        as a build, because the next geometry lookup pays for it.
    """
    async with _chat_app() as (app, pilot):
        await _fill(app, pilot, turns=6)
        await app._mount_message(UserMessage("go"))
        tool = ToolCallMessage("read_file", {"file_path": "/repo/live.py"})
        await app._mount_message(tool)
        tool.set_running()
        app._sync_tool_message_state(tool)
        group = app._active_tool_group
        assert group is not None
        assert not tool.display
        compositor = app.screen._compositor
        # The group's own line appears a moment after the tool starts. A line
        # that the map does not hold yet may rightly cost a build.
        while group not in compositor.visible_widgets:
            await pilot.pause(0.05)
        assert compositor.full_map
        assert not compositor._full_map_invalidated
        builds.count = 0

        tool.set_success("\n".join(f"fresh line {line}" for line in range(4)))
        app._sync_tool_message_state(tool)
        await pilot.pause()
        cost = builds.count + int(compositor._full_map_invalidated)

        group.toggle()
        tool.toggle_output()
        rows = await _settled_chat_rows(app, pilot)
        assert "fresh line 3" in _chat_text(app)
        return cost, rows


async def test_folded_tool_row_update_builds_no_map_and_shows_when_unfolded(
    map_builds: _MapBuilds, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Children of a folded tool row change unseen, then paint their new content."""
    monkeypatch.setattr(ToolGroupSummary, "_PROGRESS_REVEAL_DELAY_SECONDS", 0.0)
    builds, rows = await _update_folded_tool_row(map_builds)
    with _stock_textual():
        stock_builds, stock_rows = await _update_folded_tool_row(map_builds)

    assert builds == 0
    assert stock_builds > 0
    assert rows == stock_rows


async def test_spinner_out_of_view_builds_no_map_and_shows_status_when_scrolled_back(
    map_builds: _MapBuilds,
) -> None:
    """A spinner the user scrolled away from keeps ticking without a map build."""
    async with _chat_app() as (app, pilot):
        chat = await _fill(app, pilot, turns=12)
        await app._mount_message(UserMessage("go"))
        await app._set_spinner("Thinking")
        await pilot.pause()
        spinner = app._loading_widget
        assert spinner is not None
        await _wheel(pilot, chat, steps=15)
        assert spinner not in app.screen._compositor.visible_widgets
        # The first repaint after a scroll needs the map once, to find where
        # the spinner went.
        spinner._update_animation()
        await pilot.pause()
        map_builds.count = 0

        for _ in range(5):
            spinner._update_animation()
            await pilot.pause()
        await app._set_spinner("Compacting")
        await pilot.pause()

        assert map_builds.count == 0
        assert "Compacting" not in _chat_text(app)
        chat.scroll_end(animate=False)
        await pilot.pause()
        await pilot.pause()
        assert "Compacting" in _chat_text(app)


class _ScrollbarApp(App[None]):
    """A `_ChatScroll` that starts with a visible scrollbar."""

    CSS = """
    #chat {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }
    """

    def compose(self) -> ComposeResult:
        with _ChatScroll(id="chat"):
            for index in range(200):
                yield Static(f"row {index}")


async def _scrollbar_columns() -> dict[str, list[str]]:
    """Scroll with the scrollbar shown, then hidden, then shown again.

    Returns:
        The scrollbar column at the first offset and after it is shown again.
    """
    app = _ScrollbarApp()
    columns: dict[str, list[str]] = {}
    async with app.run_test(size=(40, 20)) as pilot:
        chat = app.query_one("#chat", _ChatScroll)

        async def scroll_to(offset: int) -> None:
            chat.scroll_to(y=offset, animate=False)
            await pilot.pause()
            await pilot.pause()

        def column() -> list[str]:
            strips = app.screen._compositor.render_strips()
            return [repr(list(strip.crop(39, 40))) for strip in strips]

        await scroll_to(20)
        columns["shown"] = column()
        chat.styles.scrollbar_size_vertical = 0
        await scroll_to(150)
        chat.styles.scrollbar_size_vertical = 1
        await pilot.pause()
        await pilot.pause()
        columns["shown again"] = column()
    return columns


async def test_scrollbar_turned_on_shows_offset_scrolled_to_while_hidden() -> None:
    """A scrollbar with a width paints as on stock Textual, also after a hide."""
    patched = await _scrollbar_columns()
    with _stock_textual():
        stock = await _scrollbar_columns()

    assert patched == stock
    assert patched["shown again"] != patched["shown"]
