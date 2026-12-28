"""Focused TUI tests for transcript virtualization scroll hydration.

These bind the behavior that history hydration is driven by real changes to the
chat's vertical scroll offset (`_ChatScroll.watch_scroll_y` -> the
`_ChatScroll.Scrolled` message -> `DeepAgentsApp.on_chat_scrolled`), rather than
the scrollbar `ScrollUp`/`ScrollDown` messages the feature originally relied on.
See `_ChatScroll.Scrolled` for why those scrollbar messages never reached the app
for wheel/trackpad/keyboard scrolling, so hydration never ran for the common case
of scrolling with a trackpad.
"""

from __future__ import annotations

import asyncio
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Literal

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import Static

from deepagents_code.app import (
    _MESSAGE_BOTTOM_SPACER_ID,
    _MESSAGE_TOP_SPACER_ID,
    DeepAgentsApp,
    _ChatScroll,
    _ThreadHistoryPayload,
)
from deepagents_code.tui.widgets.message_store import (
    DEFAULT_HEIGHT_HINT,
    MessageData,
    MessageType,
)
from deepagents_code.tui.widgets.messages import AssistantMessage, UserMessage

if TYPE_CHECKING:
    from textual.dom import DOMNode
    from textual.pilot import Pilot


class _ScrollProbeApp(App[None]):
    """Minimal app that counts `_ChatScroll.Scrolled` notifications."""

    CSS = """
    #chat {
        height: 6;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self.scroll_notifications = 0

    def compose(self) -> ComposeResult:
        """Compose an overflowing transcript inside a `_ChatScroll`."""
        with _ChatScroll(id="chat"):
            yield Static("\n".join(f"line {index}" for index in range(60)))

    def on_chat_scrolled(self, _event: _ChatScroll.Scrolled) -> None:
        self.scroll_notifications += 1


class TestChatScrollNotifies:
    """`_ChatScroll` must announce every scroll offset change to the app."""

    async def test_wheel_scroll_notifies_app(self) -> None:
        """Wheel/trackpad scrolling (MouseScroll events) reaches `on_chat_scrolled`."""
        app = _ScrollProbeApp()
        async with app.run_test(size=(40, 6)) as pilot:
            chat = app.query_one("#chat", _ChatScroll)
            chat.scroll_end(animate=False)
            await pilot.pause()
            assert chat.max_scroll_y > 0
            app.scroll_notifications = 0

            # A trackpad/wheel scroll is delivered as a MouseScrollUp event,
            # never as a scrollbar ScrollUp message.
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
            await pilot.pause()

            assert chat.scroll_y < chat.max_scroll_y
            assert app.scroll_notifications > 0

    async def test_keyboard_scroll_notifies_app(self) -> None:
        """Keyboard scrolling (key-binding scroll actions) reaches the app."""
        app = _ScrollProbeApp()
        async with app.run_test(size=(40, 6)) as pilot:
            chat = app.query_one("#chat", _ChatScroll)
            chat.focus()
            await pilot.pause()
            assert chat.max_scroll_y > 0
            app.scroll_notifications = 0

            # `pagedown` routes through a key binding -> `action_page_down` ->
            # `scroll_y`, never through a scrollbar `ScrollDown` message.
            await pilot.press("pagedown")
            await pilot.pause()

            assert chat.scroll_y > 0
            assert app.scroll_notifications > 0

    async def test_scrollbar_track_scroll_notifies_app(self) -> None:
        """Scrollbar-track paging also flows through the scroll-offset watcher."""
        app = _ScrollProbeApp()
        async with app.run_test(size=(40, 6)) as pilot:
            chat = app.query_one("#chat", _ChatScroll)
            await pilot.pause()
            app.scroll_notifications = 0

            scrollbar = chat._vertical_scrollbar
            assert scrollbar is not None
            scrollbar.action_scroll_down()
            await pilot.pause()
            await pilot.pause()

            assert app.scroll_notifications > 0

    async def test_unchanged_offset_does_not_notify(self) -> None:
        """Re-setting the same offset must not churn the app with notifications."""
        app = _ScrollProbeApp()
        async with app.run_test(size=(40, 6)) as pilot:
            chat = app.query_one("#chat", _ChatScroll)
            await pilot.pause()
            app.scroll_notifications = 0

            # Assigning the same value: Textual's reactive dedups this before the
            # watcher even runs, so no notification regardless of our guard.
            chat.scroll_y = chat.scroll_y
            await pilot.pause()
            assert app.scroll_notifications == 0

            # Invoke the watcher directly with equal offsets to bind the
            # `old_value != new_value` guard itself (not just Textual's dedup):
            # deleting the guard would make this post a `Scrolled` message.
            chat.watch_scroll_y(5.0, 5.0)
            await pilot.pause()
            assert app.scroll_notifications == 0


async def _mount_user_messages(app: DeepAgentsApp, count: int) -> None:
    """Mount `count` `UserMessage` rows through the real mount path."""
    for index in range(count):
        await app._mount_message(UserMessage(f"m{index}", id=f"m{index}"))


class TestScrollDrivenHydration:
    """Scrolling into a spacer must hydrate the adjacent archived history."""

    async def test_scroll_up_hydrates_archived_history(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scrolling up toward the top spacer remounts older messages."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 10)) as pilot:
            await pilot.pause()
            await _mount_user_messages(app, 20)
            await pilot.pause()

            # Shrink the window and prune the oldest rows so history is archived
            # above the mounted tail (the state after a long transcript grows).
            monkeypatch.setattr(app._message_store, "WINDOW_SIZE", 3)
            monkeypatch.setattr(app._message_store, "HYDRATE_BUFFER", 2)
            monkeypatch.setattr(app, "_check_hydration_below_needed", lambda: None)
            await app._prune_messages("above")
            await pilot.pause()

            start_before, _end_before = app._message_store.get_visible_range()
            assert app._message_store.has_messages_above
            assert start_before > 0

            # The oldest row (`m0`) is archived, so no widget for it is mounted.
            # The DOM stays bounded at `WINDOW_SIZE`, so hydration swaps rows
            # rather than growing the count — assert the boundary row itself is
            # (re)mounted, which binds the store counters to real widgets.
            messages = app.query_one("#messages", Container)
            assert not messages.query("#m0")

            chat = app.query_one("#chat", _ChatScroll)
            chat.scroll_end(animate=False)
            await pilot.pause()
            chat.scroll_to(y=0, animate=False)

            async def wait_for_head_hydration() -> None:
                while app._message_store.has_messages_above:
                    await pilot.pause()
                    chat.scroll_to(y=0, animate=False)

            await asyncio.wait_for(wait_for_head_hydration(), timeout=5)
            await pilot.pause()

            start_after, _end_after = app._message_store.get_visible_range()
            assert start_after == 0
            assert messages.query("#m0")

    async def test_scroll_down_hydrates_tail_below(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Scrolling down toward the bottom spacer remounts newer messages."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 10)) as pilot:
            await pilot.pause()
            await _mount_user_messages(app, 20)
            await pilot.pause()

            # Archive the newest rows below the window (the state after the user
            # has scrolled up and older history was mounted in their place).
            monkeypatch.setattr(app._message_store, "WINDOW_SIZE", 3)
            monkeypatch.setattr(app._message_store, "HYDRATE_BUFFER", 2)
            monkeypatch.setattr(app, "_check_hydration_needed", lambda: None)
            messages = app.query_one("#messages", Container)
            await app._prune_messages("below", messages)
            await pilot.pause()

            _start_before, _end_before = app._message_store.get_visible_range()
            assert app._message_store.has_messages_below
            # The newest row is archived below the window, so it is not mounted.
            last_id = f"#m{app._message_store.total_count - 1}"
            assert not messages.query(last_id)

            chat = app.query_one("#chat", _ChatScroll)
            chat.scroll_to(y=0, animate=False)
            await pilot.pause()
            chat.scroll_end(animate=False)

            async def wait_for_tail_hydration() -> None:
                while app._message_store.has_messages_below:
                    chat.scroll_to(y=0, animate=False)
                    await pilot.pause()
                    chat.scroll_end(animate=False)
                    await pilot.pause()

            await asyncio.wait_for(wait_for_tail_hydration(), timeout=5)
            await pilot.pause()

            assert not app._message_store.has_messages_below
            _start_after, end_after = app._message_store.get_visible_range()
            assert end_after == app._message_store.total_count
            # Bind the store counter to a real widget: the tail row is mounted.
            assert messages.query(last_id)


class TestSpacerGeometry:
    """Spacers must hold the scroll height of the history they stand in for."""

    @pytest.mark.parametrize(
        ("direction", "spacer_id"),
        [("above", _MESSAGE_TOP_SPACER_ID), ("below", _MESSAGE_BOTTOM_SPACER_ID)],
    )
    async def test_spacer_occupies_archived_rows(
        self,
        monkeypatch: pytest.MonkeyPatch,
        direction: Literal["above", "below"],
        spacer_id: str,
    ) -> None:
        """A pruned edge keeps its estimated rows in the scrollable layout.

        `#messages` uses `layout: stream`, which ignores inline heights. A
        spacer that collapses to one row lets the view reach its scroll end
        while history is still archived past it, so hydration in that
        direction stalls before the transcript edge.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 10)) as pilot:
            await pilot.pause()
            await _mount_user_messages(app, 20)
            await pilot.pause()

            store = app._message_store
            monkeypatch.setattr(store, "WINDOW_SIZE", 3)
            monkeypatch.setattr(app, "_check_hydration_needed", lambda: None)
            monkeypatch.setattr(app, "_check_hydration_below_needed", lambda: None)
            messages = app.query_one("#messages", Container)
            await app._prune_messages(direction, messages)
            await pilot.pause()

            start, end = store.get_visible_range()
            archived_rows = (
                store.range_height(0, start)
                if direction == "above"
                else store.range_height(end, store.total_count)
            )
            assert archived_rows > 1
            spacer = messages.query_one(f"#{spacer_id}")
            assert spacer.region.height == archived_rows
            chat = app.query_one("#chat", _ChatScroll)
            assert chat.max_scroll_y >= archived_rows


def _spacer_ids(messages: Container) -> list[str | None]:
    """Return the IDs of the spacer rows in `messages`, in DOM order."""
    spacers = {_MESSAGE_TOP_SPACER_ID, _MESSAGE_BOTTOM_SPACER_ID}
    return [child.id for child in messages.children if child.id in spacers]


class TestSpacerLookup:
    """Each mount checks for the spacers, so the check must stay cheap and right."""

    async def test_mount_does_not_walk_mounted_transcript(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Mounting a row never visits the rows that are already mounted.

        The spacer check runs for every new row. A walk over the mounted
        transcript there makes each row of a long thread slower to mount than
        the row before it.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _mount_user_messages(app, 20)
            messages = app.query_one("#messages", Container)
            walk_children = messages.walk_children
            walked: list[int] = []

            def counting_walk(*args: Any, **kwargs: Any) -> list[DOMNode]:
                nodes = walk_children(*args, **kwargs)
                walked.append(len(nodes))
                return nodes

            monkeypatch.setattr(messages, "walk_children", counting_walk)
            await app._mount_message(UserMessage("new", id="new"))

            assert walked == []
            assert _spacer_ids(messages) == [
                _MESSAGE_TOP_SPACER_ID,
                _MESSAGE_BOTTOM_SPACER_ID,
            ]

    async def test_spacers_exist_once_across_clear_and_thread_switch(self) -> None:
        """A clear or a thread switch leaves one top and one bottom spacer.

        Both empty `#messages`, so the next mount must see that the spacers are
        gone and mount them again. A repeated check must not mount a second
        pair.
        """
        expected = [_MESSAGE_TOP_SPACER_ID, _MESSAGE_BOTTOM_SPACER_ID]
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            await _mount_user_messages(app, 3)
            await app._ensure_transcript_spacers(messages)
            assert _spacer_ids(messages) == expected

            await app._clear_messages()
            await app._mount_message(UserMessage("after clear", id="after-clear"))
            assert _spacer_ids(messages) == expected

            await app._clear_messages()
            payload = _ThreadHistoryPayload(
                [
                    MessageData(type=MessageType.USER, content="old", id=f"old-{n}")
                    for n in range(3)
                ],
                0,
                "",
            )
            await app._load_thread_history(
                thread_id="switched", preloaded_payload=payload
            )
            await app._mount_message(UserMessage("live", id="live"))
            assert _spacer_ids(messages) == expected
            assert messages.children[0].id == _MESSAGE_TOP_SPACER_ID
            live = messages.query_one("#live", UserMessage)
            bottom = messages.query_one(f"#{_MESSAGE_BOTTOM_SPACER_ID}")
            assert messages.children.index(live) < messages.children.index(bottom)


def _freeze_window(app: DeepAgentsApp, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop scheduled pruning and hydration, so only the test moves the window."""
    monkeypatch.setattr(app, "_schedule_transcript_prune", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_check_hydration_needed", lambda: None)
    monkeypatch.setattr(app, "_check_hydration_below_needed", lambda: None)


async def _mount_streamed_replies(
    app: DeepAgentsApp, pilot: Pilot[None], count: int
) -> None:
    """Mount `count` replies that get their text after the mount, as a stream does.

    Each reply is measured while it is still empty, then grows to a different
    height.
    """
    for index in range(count):
        reply = AssistantMessage("", id=f"a{index}")
        await app._mount_message(reply)
        await pilot.pause()
        text = "\n\n".join(f"line {n}" for n in range(index + 2))
        await reply.append_content(text)
        await reply.stop_stream()
        app._sync_message_content(f"a{index}", text)
        await pilot.pause()


class TestSpacerTracksRenderedRows:
    """A spacer must take the rows of the history it stands in for, no more."""

    async def test_row_without_layout_is_not_measured(self) -> None:
        """A row is estimated at its own rendered rows, or not measured yet.

        The height measurement runs after a refresh. While a repaint is held,
        that is before the new row has a place in the layout. Its top edge
        then reads as row 0, and a height taken from there is every row above
        the spinner.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            # During a turn, the spinner is laid out below each new row.
            await app._set_spinner("Thinking")
            await pilot.pause()
            for index in range(5):
                with app.batch_update():
                    await app._mount_message(UserMessage(f"m{index}", id=f"m{index}"))
                    await pilot.pause()
                await pilot.pause()

            messages = app.query_one("#messages", Container)
            first, second = (messages.query_one(f"#m{n}") for n in (0, 1))
            row_rows = second.virtual_region.y - first.virtual_region.y
            store = app._message_store
            estimated = {store.range_height(n, n + 1) for n in range(5)}
            assert estimated <= {row_rows, DEFAULT_HEIGHT_HINT}

    async def test_rows_measured_before_layout_do_not_inflate_spacer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each archived row adds its own rows to the spacer, not the rows above.

        The height measurement runs after a refresh. While a repaint is held,
        that is before the new row has a place in the layout. A row measured
        from row 0 would take every row above the spinner, the spacer included,
        so each prune would make the next measurement larger.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            store = app._message_store
            monkeypatch.setattr(store, "WINDOW_SIZE", 3)
            _freeze_window(app, monkeypatch)
            # During a turn, the spinner is laid out below each new row.
            await app._set_spinner("Thinking")
            await pilot.pause()

            for index in range(10):
                with app.batch_update():
                    await app._mount_message(UserMessage(f"m{index}", id=f"m{index}"))
                    await pilot.pause()
                await pilot.pause()
                await app._prune_messages("above")
                await pilot.pause()

            start, end = store.get_visible_range()
            assert (start, end) == (7, 10)
            messages = app.query_one("#messages", Container)
            newest, previous = (messages.query_one(f"#m{n}") for n in (9, 8))
            row_rows = newest.virtual_region.y - previous.virtual_region.y
            spacer = messages.query_one(f"#{_MESSAGE_TOP_SPACER_ID}")
            assert spacer.region.height == start * row_rows

    @pytest.mark.parametrize("direction", ["above", "below"])
    async def test_prune_keeps_scroll_height_of_rows_that_grew(
        self,
        monkeypatch: pytest.MonkeyPatch,
        direction: Literal["above", "below"],
    ) -> None:
        """A row that grew after its mount is archived at its final height.

        Otherwise the spacer takes fewer rows than the prune removes, and the
        rows that stay mounted move under the reader.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _mount_streamed_replies(app, pilot, 6)
            chat = app.query_one("#chat", _ChatScroll)
            scroll_height = chat.virtual_size.height

            monkeypatch.setattr(app._message_store, "WINDOW_SIZE", 2)
            _freeze_window(app, monkeypatch)
            assert await app._prune_messages(direction) == 4
            await pilot.pause()

            assert chat.virtual_size.height == scroll_height

    async def test_prune_stores_rendered_height_of_rows_that_stay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each row that stays mounted is estimated at its own rendered rows.

        Hydration below reads those estimates as the row where the bottom
        spacer starts. An estimate that is too small remounts the rows below
        while the reader is still far from them.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _mount_streamed_replies(app, pilot, 6)
            store = app._message_store
            monkeypatch.setattr(store, "WINDOW_SIZE", 2)
            _freeze_window(app, monkeypatch)
            await app._prune_messages("below")
            await pilot.pause()

            start, end = store.get_visible_range()
            messages = app.query_one("#messages", Container)
            edges = [messages.query_one(f"#a{n}") for n in range(start, end)]
            edges.append(messages.query_one(f"#{_MESSAGE_BOTTOM_SPACER_ID}"))
            tops = [edge.virtual_region.y for edge in edges]
            rendered = [below - top for top, below in pairwise(tops)]
            estimated = [store.range_height(n, n + 1) for n in range(start, end)]
            assert estimated == rendered

    async def test_hydration_keeps_scroll_height(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows that return from the spacer take the rows that it gives up."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await _mount_streamed_replies(app, pilot, 6)
            chat = app.query_one("#chat", _ChatScroll)
            scroll_height = chat.virtual_size.height

            store = app._message_store
            monkeypatch.setattr(store, "WINDOW_SIZE", 2)
            monkeypatch.setattr(store, "HYDRATE_BUFFER", 2)
            _freeze_window(app, monkeypatch)
            await app._prune_messages("above")
            await pilot.pause()
            assert await app._hydrate_messages("above") == 2
            await pilot.pause()

            assert store.get_visible_range() == (2, 6)
            assert chat.virtual_size.height == scroll_height
