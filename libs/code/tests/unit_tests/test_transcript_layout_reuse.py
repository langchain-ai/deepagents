"""Tests for how the transcript is laid out while a reply streams.

`#messages` uses Textual's `layout: stream`, which keeps the placements of the
rows that did not change. The stream layout patch in `_textual_patches` is what
lets that happen for a reply, whose text grows two levels below the row. These
tests bind both halves of the bargain: the rows above a growing reply are not
measured again, and a row that does change in the same refresh still ends up
where a full layout would put it.

If these tests fail after a Textual upgrade, first check whether the patch
still applies (it logs a warning when it does not).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from textual.containers import Container
from textual.geometry import Region, Size
from textual.layouts.stream import StreamLayout

from deepagents_code.app import (
    _MESSAGE_TOP_SPACER_ID,
    DeepAgentsApp,
    _TranscriptSpacer,
)
from deepagents_code.tui.widgets.messages import (
    AppMessage,
    AssistantMessage,
    ReasoningMessage,
    ToolCallMessage,
    ToolGroupSummary,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from textual.pilot import Pilot
    from textual.widget import Widget

    _Change = Callable[["_Transcript"], Awaitable[None] | None]

_LONG_PROMPT = "\n".join(f"prompt line {index} " + "word " * 60 for index in range(40))
"""A prompt long enough for the transcript to collapse it."""

_LONG_OUTPUT = "\n".join(f"output line {index}" for index in range(30))


class _Transcript:
    """A mounted transcript with one row of each kind above a streaming reply."""

    def __init__(self, app: DeepAgentsApp, pilot: Pilot[None]) -> None:
        self.app = app
        self.pilot = pilot
        self.messages = app.query_one("#messages", Container)
        self.prompt = UserMessage(_LONG_PROMPT)
        self.reasoning = ReasoningMessage("thinking\n" * 6)
        self.finished_tool = ToolCallMessage("execute", {"command": "make test"})
        self.pending_tool = ToolCallMessage("execute", {"command": "make lint"})
        self.answer = AssistantMessage(
            "An **earlier** answer.\n\n```python\nprint('code')\n```\n"
        )
        self.note = AppMessage("A note between two turns.")
        self.reply = AssistantMessage()

    async def mount(self) -> None:
        """Mount every row, then start the reply."""
        for row in (
            UserMessage("first question"),
            self.prompt,
            self.reasoning,
            self.finished_tool,
            self.pending_tool,
            self.answer,
            self.note,
            UserMessage("second question"),
            self.reply,
        ):
            await self.app._mount_message(row)
        self.finished_tool.set_success(_LONG_OUTPUT)
        # The two tool rows mount folded behind one summary row.
        self.tool_group = self.messages.query_one(ToolGroupSummary)
        self.tool_group.toggle()
        await self.stream("The reply starts here.\n\n")

    @property
    def rows(self) -> list[Widget]:
        """The rows that the layout arranges, top to bottom."""
        return list(self.messages.displayed_children)

    async def stream(self, text: str) -> None:
        """Write one flush of streamed text into the reply, then settle."""
        await self.reply.append_content(text)
        await self.reply._flush_pending_append()
        await self.settle()

    async def apply(self, change: _Change) -> None:
        """Make one change to a row above the reply, without settling."""
        pending = change(self)
        if pending is not None:
            await pending

    async def settle(self) -> None:
        """Let every pending layout request reach the screen."""
        for _ in range(4):
            await self.pilot.pause()

    def regions(self) -> dict[Widget, Region]:
        """Where each row is now, relative to the transcript."""
        return {row: row.virtual_region for row in self.rows}

    def full_layout(self) -> dict[Widget, Region]:
        """Where a stream layout that reuses nothing puts each row."""
        width = self.messages.size.width
        placements = StreamLayout().arrange(self.messages, self.rows, Size(width, 0))
        return {placement.widget: placement.region for placement in placements}


def _expand_tool_output(transcript: _Transcript) -> None:
    transcript.finished_tool.toggle_output()


def _collapse_reasoning(transcript: _Transcript) -> None:
    transcript.reasoning.toggle_expanded()


def _deliver_tool_output(transcript: _Transcript) -> None:
    transcript.pending_tool.set_success("ok\n" * 4)


def _expand_prompt(transcript: _Transcript) -> None:
    transcript.prompt.toggle_expanded()


def _fold_tool_group(transcript: _Transcript) -> None:
    transcript.tool_group.toggle()


def _resize_top_spacer(transcript: _Transcript) -> None:
    spacer = transcript.messages.query_one(
        f"#{_MESSAGE_TOP_SPACER_ID}", _TranscriptSpacer
    )
    spacer.set_rows(7)


async def _remove_row(transcript: _Transcript) -> None:
    await transcript.prompt.remove()


async def _replace_row(transcript: _Transcript) -> None:
    # A taller row enters the layout above the row that leaves it.
    replacement = AppMessage("A replacement\nthat is taller\nthan the note.")
    await transcript.messages.mount(replacement, before=transcript.answer)
    await transcript.note.remove()


async def _narrow_terminal(transcript: _Transcript) -> None:
    await transcript.pilot.resize_terminal(48, 30)


_CHANGES: dict[str, _Change] = {
    "tool-output-expands": _expand_tool_output,
    "reasoning-collapses": _collapse_reasoning,
    "tool-output-arrives": _deliver_tool_output,
    "prompt-expands": _expand_prompt,
    "tool-group-folds": _fold_tool_group,
    "top-spacer-resizes": _resize_top_spacer,
    "row-is-removed": _remove_row,
    "row-is-replaced": _replace_row,
    "terminal-narrows": _narrow_terminal,
}
"""Ways a row above the reply changes height or leaves the layout."""


class TestStreamingReplyLayout:
    """A streaming reply must not cost a layout of the whole transcript."""

    async def test_rows_above_the_reply_are_not_measured_again(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = DeepAgentsApp()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            transcript = _Transcript(app, pilot)
            await transcript.mount()
            # A tool that waits for its output animates the summary row of its
            # group, and that row is then right to ask for layout.
            transcript.pending_tool.set_success("ok")
            await transcript.settle()
            reply_height = transcript.reply.region.height
            measured: list[Widget] = []

            def record(row: Widget) -> None:
                measure = row.get_content_height

                def get_content_height(
                    container: Size, viewport: Size, width: int
                ) -> int:
                    measured.append(row)
                    return measure(container, viewport, width)

                monkeypatch.setattr(row, "get_content_height", get_content_height)

            above = transcript.rows[: transcript.rows.index(transcript.reply)]
            assert len(above) >= 8
            for row in above:
                record(row)

            for index in range(6):
                await transcript.stream(f"Paragraph {index} of the reply.\n\n")

            assert transcript.reply.region.height > reply_height
            assert measured == []
            assert transcript.regions() == transcript.full_layout()

    @pytest.mark.parametrize("change", _CHANGES.values(), ids=_CHANGES.keys())
    @pytest.mark.parametrize("change_first", [True, False], ids=["before", "after"])
    async def test_row_that_changes_during_a_flush_is_laid_out_again(
        self, change: _Change, change_first: bool
    ) -> None:
        """Every row ends up where a layout that reuses nothing would put it.

        The change and the streamed text land in the same refresh, in either
        order, so the layout sees both a row that changed and a growing reply.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            transcript = _Transcript(app, pilot)
            await transcript.mount()
            assert transcript.regions() == transcript.full_layout()
            before = transcript.regions()

            if change_first:
                await transcript.apply(change)
            await transcript.reply.append_content("More of the reply.\n\n")
            await transcript.reply._flush_pending_append()
            if not change_first:
                await transcript.apply(change)
            await transcript.settle()

            after = transcript.regions()
            above_reply = {
                row: region
                for row, region in after.items()
                if row is not transcript.reply
            }
            assert above_reply.items() - before.items(), "the change moved no row"
            assert after == transcript.full_layout()

            await transcript.stream("The last paragraph of the reply.\n\n")
            assert transcript.regions() == transcript.full_layout()
