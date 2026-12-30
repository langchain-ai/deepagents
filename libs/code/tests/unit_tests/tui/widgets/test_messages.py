"""Unit tests for message widgets markup safety."""

import asyncio
import logging
from pathlib import Path
from time import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest
from deepagents.backends.utils import (
    MAX_LINE_LENGTH,
    _format_source_block,
    format_content_with_line_numbers,
)
from rich.style import Style
from textual.app import App, ComposeResult
from textual.content import Content
from textual.widgets import Markdown, Static

import deepagents_code
from deepagents_code import _textual_patches, theme
from deepagents_code._ask_user_types import ASK_USER_ANSWERED_SUMMARY
from deepagents_code.formatting import format_duration
from deepagents_code.tool_display import (
    EXECUTE_HEADER_MAX_LENGTH,
    JS_EVAL_HEADER_MAX_LENGTH,
)
from deepagents_code.tui.widgets.final_markdown import FinalMarkdown
from deepagents_code.tui.widgets.message_store import MessageData, MessageType
from deepagents_code.tui.widgets.messages import (
    _TOOL_ROW_ACTION_CLASS,
    AppMessage,
    AssistantMessage,
    DiffMessage,
    ErrorMessage,
    LazyToolGroupSummary,
    QueuedUserMessage,
    ReasoningMessage,
    RubricResultMessage,
    SkillMessage,
    SummarizationMessage,
    ToolCallMessage,
    UserMessage,
    _MutedRichMarkdown,
    _strip_frontmatter,
    _strip_prompt_prefix,
    _strip_success_exit_line,
)

if TYPE_CHECKING:
    from textual.pilot import Pilot

# Content that previously caused MarkupError crashes
MARKUP_INJECTION_CASES = [
    "[foo] bar [baz]",
    "}, [/* deps */]);",
    "array[0] = value[1]",
    "[bold]not markup[/bold]",
    "[/dim]",
    "const x = arr[i];",
    "[unclosed bracket",
    "nested [[brackets]]",
]


class TestLazyToolGroupExpansion:
    """Large lazy groups yield to UI work and clean up interrupted expansion."""

    @pytest.mark.parametrize("interruption", [None, "failure", "cancel"])
    async def test_batched_expansion(self, interruption: str | None) -> None:
        rows = [
            MessageData(type=MessageType.TOOL, content="", tool_name="read_file")
            for _ in range(32)
        ]
        built: list[Static] = []
        progress: list[int] = []

        def build(data: MessageData) -> tuple[Static, None]:
            if len(built) == 16:
                if interruption == "failure":
                    msg = "detail failed"
                    raise ValueError(msg)
                if interruption == "cancel":
                    raise asyncio.CancelledError
            widget = Static(data.id, id=data.id)
            built.append(widget)
            return widget, None

        group = LazyToolGroupSummary(rows, detail_builder=build)
        app = App()
        async with app.run_test() as pilot:
            await app.mount(group)

            async def observe() -> None:
                while not group._expanded:
                    progress.append(len(built))
                    await asyncio.sleep(0)

            observer = asyncio.create_task(observe())
            try:
                if interruption == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await group._set_expanded(True)
                else:
                    await group._set_expanded(True)
            finally:
                observer.cancel()
                await asyncio.gather(observer, return_exceptions=True)

            assert any(0 < count < len(rows) for count in progress)
            assert not group._transitioning
            assert group._details is not None
            if interruption is not None:
                assert not group._expanded
                assert not group._details.children
                assert not group._detail_widgets
            else:
                assert [widget.id for widget in group._details.children] == [
                    data.id for data in rows
                ]
                await group._set_expanded(False)
                await pilot.pause()
                assert not group._details.children
                await group._set_expanded(True)
                assert len(group._details.children) == len(rows)


class TestUserMessageMarkupSafety:
    """Test UserMessage handles content with brackets safely."""

    @pytest.mark.parametrize("content", MARKUP_INJECTION_CASES)
    def test_user_message_no_markup_error(self, content: str) -> None:
        """UserMessage should not raise MarkupError on bracket content."""
        msg = UserMessage(content)
        assert msg._content == content


class TestErrorMessageMarkupSafety:
    """Test ErrorMessage handles content with brackets safely."""

    @pytest.mark.parametrize("content", MARKUP_INJECTION_CASES)
    def test_error_message_no_markup_error(self, content: str) -> None:
        """ErrorMessage should not raise MarkupError on bracket content."""
        # Instantiation should not raise - this is the key test
        ErrorMessage(content)


class TestAppMessageMarkupSafety:
    """Test AppMessage handles content with brackets safely."""

    @pytest.mark.parametrize("content", MARKUP_INJECTION_CASES)
    def test_app_message_no_markup_error(self, content: str) -> None:
        """AppMessage should not raise MarkupError on bracket content."""
        # Instantiation should not raise - this is the key test
        AppMessage(content)

    def test_app_message_markdown_renders_selectable_content(self) -> None:
        """`markdown=True` should render selectable `Content`, not a `RichVisual`.

        Textual text-selection only works over `Content`/`Text` visuals, so
        markdown must resolve to `Content` for its text to be copyable.
        """
        msg = AppMessage("### heading", markdown=True)
        rendered = msg.render()
        assert isinstance(rendered, Content)
        assert "heading" in rendered.plain


class TestMutedRichMarkdown:
    """Tests for the muted markdown theme wrapper."""

    _DOC = (
        "### Installed optional dependencies\n"
        "\n"
        "| Extra | Package | Version |\n"
        "| --- | --- | --- |\n"
        "| anthropic | langchain-anthropic | 1.4.1 |\n"
    )

    @staticmethod
    def _render(renderable: object, *, width: int = 80, color: bool = True) -> str:
        import io

        from rich.console import Console

        console = Console(
            file=io.StringIO(),
            force_terminal=color,
            color_system="truecolor" if color else None,
            width=width,
            legacy_windows=False,
        )
        console.print(renderable)
        return console.file.getvalue()  # ty: ignore

    def test_render_failure_falls_back_to_plain_source(self) -> None:
        """A crash inside Rich markdown rendering must not escape.

        If the themed render path raises, the wrapper should emit the raw
        source so the chat view stays up; the full stream would otherwise
        tear down when Textual asks the widget for content.
        """
        wrapped = _MutedRichMarkdown("# heading\n\nbody")
        # Force the inner Markdown renderable to raise when consumed.
        wrapped._markdown = MagicMock()
        wrapped._markdown.__rich_console__ = MagicMock(side_effect=RuntimeError("boom"))

        rendered = self._render(wrapped)
        assert "body" in rendered


class TestAssistantMessageMarkdownRendering:
    """Tests for assistant markdown render lifecycle."""


class _AssistantMessageApp(App[None]):
    """Minimal app that mounts an AssistantMessage for runtime tests."""

    def compose(self) -> ComposeResult:
        widget = AssistantMessage()
        widget.id = "assistant"
        yield widget


class TestAssistantMessagePointer:
    """Tests for pointer shapes over assistant-message content."""

    @staticmethod
    def _move_event(
        *, link: str | None = None, meta: dict | None = None
    ) -> SimpleNamespace:
        """Build a minimal mouse-move-like event exposing the hovered style.

        A namespace is enough because the handlers only read `event.style.link`
        and `event.style.meta`. It cannot validate the hitbox itself, though: it
        hard-codes the same `offset` key the implementation reads, so the
        `test_real_hover_*` cases below are what actually pin that behavior.
        """
        return SimpleNamespace(style=SimpleNamespace(link=link, meta=meta or {}))

    async def test_hovering_blank_space_sets_default_pointer(self) -> None:
        """A cell without rendered text uses the default pointer."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)

            msg.on_mouse_move(self._move_event())  # ty: ignore

            assert msg.styles.pointer == "default"

    async def test_real_hover_limits_text_pointer_to_rendered_cells(self) -> None:
        """Real mouse routing distinguishes message text from trailing blank space."""
        async with _AssistantMessageApp().run_test(size=(80, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await msg.set_content("hello")
            await msg.write_initial_content()
            await pilot.pause()

            assert msg.styles.pointer == "default"

            await pilot.hover("#assistant-content", offset=(0, 0))
            assert msg.styles.pointer == "text"

            # The boundary itself: `hello` ends at column 4, so column 5 is the
            # first cell an off-by-one in the hitbox would still claim as text.
            await pilot.hover("#assistant-content", offset=(4, 0))
            assert msg.styles.pointer == "text"

            await pilot.hover("#assistant-content", offset=(5, 0))
            assert msg.styles.pointer == "default"

    async def test_real_hover_over_markdown_link_sets_pointer_cursor(self) -> None:
        """A rendered markdown link really resolves to the hand pointer.

        The fake-event cases above assert that `@click` meta means "link",
        which is an assumption about what Textual's `Markdown` attaches rather
        than a fact about rendered output. This drives the real span, so a
        change in Markdown's link metadata cannot pass silently.
        """
        async with _AssistantMessageApp().run_test(size=(80, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await msg.set_content("see [docs](https://example.com) now")
            await msg.write_initial_content()
            await pilot.pause()

            # Renders as `see docs now`, putting the link on columns 4-7.
            await pilot.hover("#assistant-content", offset=(1, 0))
            assert msg.styles.pointer == "text"

            await pilot.hover("#assistant-content", offset=(4, 0))
            assert msg.styles.pointer == "pointer"

            # Back onto plain text without leaving the widget: `on_leave` never
            # fires here, so only the handler's non-link branch can clear the
            # hand cursor.
            await pilot.hover("#assistant-content", offset=(9, 0))
            assert msg.styles.pointer == "text"

    async def test_real_hover_over_multi_block_content(self) -> None:
        """Blank inter-block rows read as blank space; fenced code reads as text."""
        async with _AssistantMessageApp().run_test(size=(60, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await msg.set_content("para one\n\n```python\nx = 1\n```\n")
            await msg.write_initial_content()
            await pilot.pause()

            await pilot.hover("#assistant-content", offset=(0, 0))
            assert msg.styles.pointer == "text"

            # The margin row separating the paragraph from the fence.
            await pilot.hover("#assistant-content", offset=(0, 1))
            assert msg.styles.pointer == "default"

            # Fenced code renders through `MarkdownFence` rather than the prose
            # path, and sits two columns inside its block.
            await pilot.hover("#assistant-content", offset=(2, 3))
            assert msg.styles.pointer == "text"

            await pilot.hover("#assistant-content", offset=(0, 3))
            assert msg.styles.pointer == "default"


class TestAssistantMessageStreamCoalescing:
    """Tests for the throttled streaming flush that keeps input responsive."""

    async def test_first_append_flushes_immediately(self) -> None:
        """The first fragment renders immediately while later text is buffered."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock()
            msg._stream = stream

            await msg.append_content("hello ")
            stream.write.assert_awaited_once_with("hello ")

            await msg.append_content("world")

            assert stream.write.await_count == 1
            assert msg._content == "hello world"
            assert msg._pending_append == "world"
            assert msg._flush_timer is not None

    async def test_timer_flushes_later_text(self) -> None:
        """The throttled timer coalesces fragments after the immediate first write."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock()
            msg._stream = stream

            await msg.append_content("foo")
            await msg.append_content("bar")
            await asyncio.sleep(msg._STREAM_FLUSH_INTERVAL * 2)
            await pilot.pause()

            assert stream.write.await_args_list[:2] == [call("foo"), call("bar")]
            assert msg._pending_append == ""

    async def test_stop_stream_flushes_and_cancels_timer(self) -> None:
        """Stopping the stream drains buffered text and clears the timer."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock()
            stream.stop = AsyncMock()
            msg._stream = stream

            await msg.append_content("partial")
            await msg.stop_stream()

            stream.write.assert_awaited_once_with("partial")
            stream.stop.assert_awaited_once_with()
            assert msg._flush_timer is None
            assert msg._pending_append == ""

    async def test_stop_stream_renders_all_text_without_waiting_for_timer(
        self,
    ) -> None:
        """A long flush delay never holds back or drops the end of a message."""
        with patch.object(AssistantMessage, "_STREAM_FLUSH_INTERVAL", 60.0):
            async with _AssistantMessageApp().run_test() as pilot:
                msg = pilot.app.query_one("#assistant", AssistantMessage)
                chunks = ["- one\n", "- two\n", "- three\n\n", "```py\nx = 1\n```\n"]

                for chunk in chunks:
                    await msg.append_content(chunk)
                await asyncio.wait_for(msg.stop_stream(), timeout=5)

                assert msg.query_one(FinalMarkdown).source == "".join(chunks)
                assert not msg.query(Markdown)
                assert msg._flush_timer is None

    async def test_set_content_drains_and_cancels_active_timer(self) -> None:
        """`set_content` cancels a live flush timer and drops the buffer."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock()
            stream.stop = AsyncMock()
            msg._stream = stream

            await msg.append_content("buffered")
            assert msg._flush_timer is not None

            await msg.set_content("replacement")
            # Give a stale timer the chance to fire if it was not cancelled.
            await asyncio.sleep(msg._STREAM_FLUSH_INTERVAL * 2)
            await pilot.pause()

            assert msg._flush_timer is None
            assert msg._pending_append == ""
            # The initial fragment rendered immediately and must not bleed into
            # the replacement render again.
            stream.write.assert_awaited_once_with("buffered")
            assert msg.query_one(FinalMarkdown).source == "replacement"

    async def test_flush_drains_successive_batches(self) -> None:
        """Each flush writes the latest batch; an empty buffer is a no-op."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock()
            msg._stream = stream

            await msg.append_content("first")
            await msg._flush_pending_append()
            stream.write.assert_awaited_once_with("first")

            # Idle tick with nothing buffered must not write again.
            await msg._flush_pending_append()
            assert stream.write.await_count == 1

            await msg.append_content("second")
            await msg._flush_pending_append()
            assert stream.write.await_count == 2
            stream.write.assert_awaited_with("second")

    async def test_append_empty_text_is_noop(self) -> None:
        """Empty tokens neither buffer text nor arm the flush timer."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)

            await msg.append_content("")

            assert msg._flush_timer is None
            assert msg._pending_append == ""
            assert msg._content == ""

    async def test_flush_restores_buffer_when_write_fails(self) -> None:
        """A failed write keeps the buffer for retry and never escapes the timer."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            stream = MagicMock()
            stream.write = AsyncMock(side_effect=RuntimeError("render boom"))
            msg._stream = stream

            await msg.append_content("kept")
            # Must not raise: an escaping exception here would crash the app
            # via the Textual timer's exception handler.
            await msg._flush_pending_append()

            assert stream.write.await_count == 2
            stream.write.assert_awaited_with("kept")
            assert msg._pending_append == "kept"

            # Text arriving after the failure queues behind the retried fragment.
            await msg.append_content(" more")
            assert msg._pending_append == "kept more"


async def _stream_chunks(
    pilot: Pilot[None], msg: AssistantMessage, chunks: list[str]
) -> None:
    """Stream `chunks` so each one lands as its own `FinalMarkdown.append`.

    The pause after each flush lets the screen lay out and paint that state.
    """
    for chunk in chunks:
        await msg.append_content(chunk)
        await msg._flush_pending_append()
        await pilot.pause()


_FINISH_SOURCES = [
    "Intro paragraph that wraps across the narrow message width.\n\n- a\n- b\n",
    "## Heading\n\n1. one\n   - nested\n2. two\n\n> quoted text\n\n---\n\nend",
    "```python\nx = 1  # a trailing comment long enough to fold in the fence\n```",
    "| a | b |\n|---|---|\n| 1 | a cell that wraps across lines |\n",
]


def _final(msg: AssistantMessage) -> FinalMarkdown:
    return msg.query_one("#assistant-content", FinalMarkdown)


class TestAssistantMessageStreamFinalize:
    """Tests for how `stop_stream` finishes the reply in the widget it streamed into."""

    @pytest.mark.parametrize("source", _FINISH_SOURCES)
    async def test_finish_keeps_height(self, source: str) -> None:
        """The finished reply is as tall as the streamed one, so nothing jumps."""
        async with _AssistantMessageApp().run_test(size=(40, 60)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(pilot, msg, [source])
            await pilot.pause()
            streamed = msg.outer_size.height

            await msg.stop_stream()
            await pilot.pause()

            assert not msg.query(Markdown)
            assert _final(msg).source == source
            assert msg.outer_size.height == streamed

    async def test_split_list_is_rebuilt(self) -> None:
        """A list split at a flush boundary renders as one list when finished."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            # A flush that ends on the bare "2" parses it as a paragraph that
            # closes the list, so ". second" then starts a second list.
            await _stream_chunks(
                pilot, msg, ["1. first\n\n   more first\n\n2", ". second\n"]
            )
            await msg.stop_stream()
            await pilot.pause()

            assert _final(msg).selectable_text == "1. first\nmore first\n2. second"

    @pytest.mark.parametrize("link", ["[docs][ref]", "[ref][]", "[ref]"])
    async def test_reference_link_resolves_after_streaming(self, link: str) -> None:
        """Later definitions resolve links in already completed paragraphs."""
        async with _AssistantMessageApp().run_test(size=(80, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(
                pilot,
                msg,
                [f"{link}\n\nAnother paragraph.\n\n", "[ref]: https://example.com\n"],
            )
            await msg.stop_stream()
            await pilot.pause()

            with patch(
                "deepagents_code.tui.widgets.final_markdown._widget.open_checked_url_async",
                new_callable=AsyncMock,
            ) as open_url:
                await pilot.click(_final(msg), offset=(0, 0))
                await pilot.pause()

            open_url.assert_awaited_once()
            awaited = open_url.await_args
            assert awaited is not None
            assert awaited.args[0] == "https://example.com"

    async def test_streamed_table_link_opens(self) -> None:
        """A link in a table row streamed after the header opens when clicked."""
        async with _AssistantMessageApp().run_test(size=(80, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(
                pilot,
                msg,
                ["| a | b |\n|---|---|\n| 1 | 2 |\n", "| 3 | [x](https://e.com) |\n"],
            )
            await msg.stop_stream()
            await pilot.pause()
            lines = _final(msg).selectable_text.splitlines()
            y = next(index for index, line in enumerate(lines) if " x " in line)

            with patch(
                "deepagents_code.tui.widgets.final_markdown._widget.open_checked_url_async",
                new_callable=AsyncMock,
            ) as open_url:
                await pilot.click(_final(msg), offset=(lines[y].index(" x ") + 1, y))
                await pilot.pause()

            open_url.assert_awaited_once()
            awaited = open_url.await_args
            assert awaited is not None
            assert awaited.args[0] == "https://e.com"

    async def test_text_after_finish_streams_again(self) -> None:
        """Text appended to a finished reply restreams, then finishes again."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(pilot, msg, ["first part. "])
            await msg.stop_stream()
            await pilot.pause()

            await _stream_chunks(pilot, msg, ["second part."])
            assert MessageData.from_widget(msg).is_streaming
            assert _final(msg).selectable_text == "first part. second part."

            await msg.stop_stream()
            await pilot.pause()
            assert not MessageData.from_widget(msg).is_streaming
            assert _final(msg).source == "first part. second part."

    async def test_text_after_a_failed_last_flush_shows_once(self) -> None:
        """Text that the last flush could not write is not shown twice later."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await msg.append_content("alpha ")
            await msg.append_content("beta ")  # stays in the buffer until a flush
            with patch.object(
                FinalMarkdown, "append", side_effect=RuntimeError("render boom")
            ):
                await msg.stop_stream()
            await pilot.pause()
            # The finished reply shows "beta" from the whole source.
            assert _final(msg).selectable_text == "alpha beta"

            await msg.append_content("gamma")
            await pilot.pause()

            assert _final(msg).selectable_text == "alpha beta gamma"

    async def test_text_before_mount_shows_once(self) -> None:
        """Text that arrived before the message was mounted is not shown twice."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = AssistantMessage()
            await msg.append_content("alpha ")
            await msg.stop_stream()
            await pilot.app.mount(msg)
            await pilot.pause()
            assert _final(msg).selectable_text == "alpha"

            await msg.append_content("beta")
            await pilot.pause()

            assert _final(msg).selectable_text == "alpha beta"

    async def test_selection_survives_the_end_of_the_stream(self) -> None:
        """Text selected in a streaming reply stays selected when it finishes."""
        async with _AssistantMessageApp().run_test(size=(60, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(pilot, msg, ["alpha beta\n\n", "gamma"])
            await pilot.mouse_down(_final(msg), offset=(6, 0))
            await pilot.hover(_final(msg), offset=(10, 0))
            await pilot.mouse_up(_final(msg), offset=(10, 0))
            await pilot.pause()
            assert pilot.app.screen.get_selected_text() == "beta"

            await _stream_chunks(pilot, msg, [" delta\n\n", "epsilon"])
            assert pilot.app.screen.get_selected_text() == "beta"

            await msg.stop_stream()
            await pilot.pause()
            assert pilot.app.screen.get_selected_text() == "beta"

    async def test_link_opens_while_the_reply_streams(self) -> None:
        """A link in a reply that still streams opens when clicked."""
        async with _AssistantMessageApp().run_test(size=(80, 24)) as pilot:
            msg = pilot.app.query_one("#assistant", AssistantMessage)
            await _stream_chunks(
                pilot, msg, ["see [docs](https://example.com) now\n\n", "more"]
            )

            with patch(
                "deepagents_code.tui.widgets.final_markdown._widget.open_checked_url_async",
                new_callable=AsyncMock,
            ) as open_url:
                await pilot.click(_final(msg), offset=(4, 0))
                await pilot.pause()

            open_url.assert_awaited_once()
            awaited = open_url.await_args
            assert awaited is not None
            assert awaited.args[0] == "https://example.com"

    async def test_initial_content_composes_final_widget(self) -> None:
        """Complete content, as on thread resume, never mounts a `Markdown`."""
        async with _AssistantMessageApp().run_test() as pilot:
            msg = AssistantMessage("**done**")
            await pilot.app.mount(msg)
            await msg.write_initial_content()
            await msg.set_content("**done**")
            await pilot.pause()

            assert not msg.query(Markdown)
            assert _final(msg).source == "**done**"


class TestSummarizationMessage:
    """Tests for summarization notification widget."""


class TestToolCallMessageMarkupSafety:
    """Test ToolCallMessage handles output with brackets safely."""

    @pytest.mark.parametrize("output", MARKUP_INJECTION_CASES)
    def test_tool_output_no_markup_error(self, output: str) -> None:
        """ToolCallMessage should not raise MarkupError on bracket output."""
        msg = ToolCallMessage("test_tool", {"arg": "value"})
        msg._output = output
        assert msg._output == output

    def test_tool_call_with_bracket_args(self) -> None:
        """ToolCallMessage should handle args containing brackets."""
        args = {"code": "arr[0] = val[1]", "file": "test.py"}
        msg = ToolCallMessage("write_file", args)
        assert msg._args == args

    def test_tool_header_escapes_markup_in_label(self) -> None:
        """Task description widget should safely render bracket content."""
        msg = ToolCallMessage(
            "task",
            {"description": "Search for closing tag [/dim] mismatches"},
        )

        # Header shows subagent type; description is a separate dim widget.
        widgets = list(msg.compose())
        # Second widget is the task description line (Static with dim style).
        # Content.styled() produces a Content object stored on the Static.
        content = widgets[1]._Static__content  # ty: ignore
        assert "[/dim]" in content.plain

    def test_tool_args_line_escapes_markup_values(self) -> None:
        """Inline args line should escape bracket content in argument values."""
        msg = ToolCallMessage(
            "custom_tool",
            {"pattern": "[foo]", "note": "raw [/dim] text"},
        )

        widgets = list(msg.compose())
        args_widget = widgets[1]
        content = args_widget._Static__content  # ty: ignore
        assert isinstance(content, Content)
        assert "[foo]" in content.plain
        assert "[/dim]" in content.plain


class TestDiffMessageCredentialRedaction:
    """`DiffMessage` must not render the contents of credential files."""

    @staticmethod
    def _texts(widget: DiffMessage) -> list[str]:
        texts: list[str] = []
        for child in widget.compose():
            rendered = child.render()
            texts.append(
                rendered.plain if isinstance(rendered, Content) else str(rendered)
            )
        return texts

    def test_env_file_diff_is_hidden(self) -> None:
        diff = "@@ -1 +1 @@\n-API_KEY=old\n+API_KEY=supersecret"
        message = DiffMessage(
            diff,
            file_path=".env",
            before="API_KEY=old",
            after="API_KEY=supersecret",
        )
        texts = self._texts(message)
        assert any("may contain credentials" in text for text in texts)
        assert all("supersecret" not in text for text in texts)
        assert (message._before, message._after) == ("", "")

    def test_regular_file_diff_is_rendered(self) -> None:
        diff = "@@ -1 +1 @@\n-print('a')\n+print('b')"
        texts = self._texts(DiffMessage(diff, file_path="main.py"))
        assert all("may contain credentials" not in text for text in texts)
        assert any("print('b')" in text for text in texts)

    def test_app_config_can_hide_file_line_numbers(self) -> None:
        """The app-level preference removes gutters from file-relative diffs."""
        diff = "@@ -10 +12 @@\n-old\n+new"
        texts = self._texts(DiffMessage(diff, file_path="main.py", show_numbers=False))
        assert "- old" in texts
        assert "+ new" in texts
        assert not any(text.lstrip().startswith(("10", "12")) for text in texts)

    def test_empty_file_path_renders_diff(self) -> None:
        """An unknown (empty) path renders normally rather than falsely hiding.

        Callers always populate `file_path`, so a blank path means "unknown",
        not "credential"; it must not surface the redaction notice.
        """
        diff = "@@ -1 +1 @@\n-print('a')\n+print('b')"
        texts = self._texts(DiffMessage(diff, file_path=""))
        assert all("may contain credentials" not in text for text in texts)
        assert any("print('b')" in text for text in texts)

    def test_redaction_and_an_unknown_change_are_both_reported(self) -> None:
        """Redaction drops the body; the caveat still says it was never known.

        The two say different things. Redaction alone reads as "the change is
        known and deliberately withheld", which is a stronger claim than the
        truth when the pre-image could not be read at all. The caveat names the
        tool and the failure and quotes no file content, so it is safe to show
        beside the redaction notice — while the contents themselves must still
        be dropped rather than merely left unrendered.
        """
        diff = "@@ -1 +1 @@\n-API_KEY=old\n+API_KEY=supersecret"
        message = DiffMessage(
            diff,
            file_path=".env",
            tool_name="edit_file",
            before="API_KEY=old",
            after="API_KEY=supersecret",
            outcome="untrusted_before",
        )
        texts = self._texts(message)
        assert any("may contain credentials" in text for text in texts)
        assert any("prior contents could not be read" in text for text in texts)
        assert all("supersecret" not in text for text in texts)
        assert all("API_KEY=old" not in text for text in texts)
        assert (message._before, message._after) == ("", "")


class TestDiffMessageNoChanges:
    @staticmethod
    def _texts(widget: DiffMessage) -> list[str]:
        texts: list[str] = []
        for child in widget.compose():
            rendered = child.render()
            texts.append(
                rendered.plain if isinstance(rendered, Content) else str(rendered)
            )
        return texts

    def test_truncated_body_without_stats_says_counts_are_unavailable(self) -> None:
        """A number known to be short is worse than no number.

        Recounting a clipped body silently undercounts — an 800-row clip of a
        900-line change would render `+799`, indistinguishable from correct. With
        no authoritative counts to fall back on, say they are unavailable:
        rendering nothing is indistinguishable from a widget that forgot them.
        """
        diff = "--- a/m.py\n+++ b/m.py\n@@ -1,1 +1,1 @@\n-old\n+new\n..."
        texts = self._texts(DiffMessage(diff, "m.py", tool_name="edit_file"))
        assert texts[0] == "Edited m.py  change counts unavailable"

    def test_unreadable_before_content_does_not_claim_no_changes(self) -> None:
        """Without the pre-edit content, "no changes" would be a false claim."""
        texts = self._texts(
            DiffMessage(
                "", "main.py", tool_name="edit_file", outcome="untrusted_before"
            )
        )
        assert texts[0] == "Edited main.py"
        assert "prior contents could not be read" in texts[1]

    def test_unreadable_before_content_suppresses_the_whole_diff(self) -> None:
        """A diff against a lost pre-image reads as a whole-file insertion.

        Reporting `+2` would present a two-line edit as a rewrite — but so does
        rendering `+one` and `+two` as added rows, and far more loudly. The
        caveat has to replace the body, not just the counts, or the widget keeps
        making the same false claim in the element that dominates it.
        """
        diff = "--- a/main.py\n+++ b/main.py\n@@ -0,0 +1,2 @@\n+one\n+two"
        texts = self._texts(
            DiffMessage(
                diff, "main.py", tool_name="edit_file", outcome="untrusted_before"
            )
        )
        assert texts[0] == "Edited main.py"
        assert "prior contents could not be read" in texts[1]
        assert not any("one" in text or "two" in text for text in texts[1:])
        assert not any("+2" in text for text in texts)


class TestToolCallMessageDuration:
    """Tests for the post-run duration shown on long-running tool calls.

    The "Took <duration>" string itself is covered by `TestFormatDuration`;
    these tests assert only state: that a timed run captures its elapsed
    duration, and that the captured value survives rehydration.
    """

    async def test_execute_captures_elapsed_duration(self) -> None:
        """A timed `execute` run stores its elapsed time on success."""
        app = _tool_msg_app("execute", {"command": "sleep 1"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_running()
            app.msg.set_success("done")
            await pilot.pause()

            assert app.msg._duration is not None
            assert app.msg._duration > 0

    async def test_task_captures_elapsed_duration(self) -> None:
        """A timed `task` run stores its elapsed time on success."""
        app = _tool_msg_app("task", {"description": "investigate the bug"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_running()
            app.msg.set_success("done")
            await pilot.pause()

            assert app.msg._duration is not None
            assert app.msg._duration > 0

    async def test_task_took_duration_survives_rehydration(self) -> None:
        """A virtualized task row restores its completed duration."""
        app = _tool_msg_app("task", {"description": "investigate the bug"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_running()
            app.msg.set_success("done")
            data = MessageData.from_widget(app.msg)
            assert data.tool_duration is not None

        restored = data.to_widget()
        assert isinstance(restored, ToolCallMessage)
        rehydrated_app = _tool_msg_app("task")
        rehydrated_app.msg = restored
        async with rehydrated_app.run_test() as pilot:
            await pilot.pause()

            assert restored._duration == data.tool_duration
            assert restored._status == "success"


class TestToolCallMessageTerminalStateGuards:
    """A rejected/skipped row must not flip to success/error on a resumed turn."""

    async def test_set_success_noop_on_rejected_row(self) -> None:
        """A resumed synthetic success ToolMessage keeps a rejected row rejected.

        After a reasoned reject the turn can resume and stream a synthetic
        ToolMessage for the rejected tool; `set_success` must be ignored so the
        row keeps its terminal rejected state instead of flipping.
        """
        app = _tool_msg_app("execute", {"command": "rm -rf /"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_rejected()
            assert app.msg._status == "rejected"
            app.msg.set_success("done")
            await pilot.pause()
            assert app.msg._status == "rejected"
            assert app.msg.is_success is False

    async def test_set_error_noop_on_rejected_row(self) -> None:
        """A resumed synthetic error ToolMessage keeps a rejected row rejected."""
        app = _tool_msg_app("execute", {"command": "rm -rf /"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_rejected()
            app.msg.set_error("boom")
            await pilot.pause()
            assert app.msg._status == "rejected"

    async def test_set_success_noop_on_skipped_row(self) -> None:
        """A skipped row (sibling rejection) stays skipped, not flipped to success.

        The guard names both `rejected` and `skipped`; a tool skipped because a
        sibling was rejected can still receive a synthetic success ToolMessage on
        the resumed turn, which must be ignored.
        """
        app = _tool_msg_app("execute", {"command": "ls"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_skipped()
            assert app.msg._status == "skipped"
            app.msg.set_success("done")
            await pilot.pause()
            assert app.msg._status == "skipped"
            assert app.msg.is_success is False


class TestToolCallMessageDeferredSuccess:
    """A row awaiting a richer result must survive the teardown sweeps.

    An answered `ask_user` stays tracked so its streamed `ToolMessage` can settle
    it with the full transcript. Every teardown sweep terminates tracked rows as
    failures, so without `defer_success` an answered question renders as rejected
    or as an agent error.
    """

    async def test_cleared_deferred_success_lets_a_real_error_land(self) -> None:
        """The authoritative result wins, including when it is an error.

        The `ToolMessage` path clears the deferral before settling the row, so a
        genuine tool failure (a mismatched answer count, whose transcript is all
        `(error: ...)` placeholders) still renders as an error.
        """
        app = _tool_msg_app("ask_user", {"questions": [{"question": "Name?"}]})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.defer_success(ASK_USER_ANSWERED_SUMMARY)
            app.msg.clear_deferred_success()
            app.msg.set_error("Q: Name?\nA: (error: count mismatch)")
            await pilot.pause()

            assert app.msg._status == "error"
            assert app.msg.deferred_success_output is None


class TestToolCallMessageStatusTint:
    """The row tints itself green/red/amber to match its terminal outcome."""


class TestToolCallMessageArgs:
    """The public `args` accessor must not expose internal widget state."""

    def test_args_returns_shallow_copy(self) -> None:
        """Rebinding top-level keys of the returned dict must not affect `_args`.

        Hook payloads are built directly from `tool_msg.args`, so the copy is a
        load-bearing safety contract: a consumer that reassigns its payload's
        top-level keys must not corrupt the widget's stored arguments by
        reference. The copy is shallow — nested mutable values are shared (see
        `test_args_nested_values_are_shared`) — which is sufficient because the
        only consumer serializes the payload rather than deep-mutating it.
        """
        msg = ToolCallMessage("write_file", {"file_path": "a.py", "content": "x"})
        returned = msg.args
        returned["file_path"] = "hacked.py"
        returned["injected"] = True
        assert msg.args == {"file_path": "a.py", "content": "x"}
        assert msg._args == {"file_path": "a.py", "content": "x"}


class TestToolCallMessageTodos:
    """Tests for `write_todos` output formatting."""

    def test_todo_preview_truncates_long_content(self) -> None:
        """Collapsed todo preview should keep the compact character limit."""
        long = "Implement " + "very detailed authentication flow " * 4
        msg = ToolCallMessage("write_todos")

        result = msg._format_todos_output(
            repr([{"content": long, "status": "in_progress"}]),
            is_preview=True,
        )

        assert result.content.plain.endswith("...")
        assert long not in result.content.plain
        assert result.truncation == "full todo text"

    async def test_todo_collapsed_short_output_uses_preview_formatting(self) -> None:
        """Collapsed todos should truncate even when raw output fits generically."""
        from textual.app import App, ComposeResult

        long = "Implement " + "very detailed authentication flow " * 3
        assert len(long) > 70
        output = repr([{"content": long, "status": "pending"}])
        assert len(output) < ToolCallMessage._PREVIEW_CHARS

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("write_todos")

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg._preview_widget is not None
            assert app.msg._hint_widget is not None
            content = app.msg._preview_widget._Static__content  # ty: ignore
            assert isinstance(content, Content)
            assert "..." in content.plain
            assert long not in content.plain
            assert app.msg._hint_widget.display is True

    def test_todo_expanded_shows_full_wrapped_content(self) -> None:
        """Expanded todo output should wrap long content without truncating."""
        long = (
            "Implement the new authentication flow using OAuth2 with PKCE for "
            "the CLI login command and preserve readable todo output"
        )
        msg = ToolCallMessage("write_todos")

        result = msg._format_todos_output(
            repr([{"content": long, "status": "in_progress"}]),
            is_preview=False,
        )
        plain = result.content.plain

        # Continuation lines hang-indent to the width of the status label, which
        # starts flush at the gutter (the formatter emits no leading pad).
        from deepagents_code.config import get_glyphs

        indent = "\n" + " " * len(f"{get_glyphs().circle_filled} active ")
        assert "..." not in plain
        assert long.replace(" ", "") == plain.split("active ", 1)[1].replace(
            indent,
            "",
        ).replace(" ", "")
        assert indent in plain


class _ToolMsgApp(App[None]):
    """Single-`ToolCallMessage` Textual app for pilot-driven tests."""

    def __init__(self, tool_name: str, args: dict | None = None) -> None:
        super().__init__()
        self.msg = ToolCallMessage(tool_name, args)

    def compose(self) -> ComposeResult:
        yield self.msg


class _AsciiToolMsgApp(_ToolMsgApp):
    """Tool-message app that loads the app-level ASCII overrides."""

    CSS_PATH = Path(deepagents_code.__file__).resolve().parent / "app.tcss"


def _tool_msg_app(tool_name: str, args: dict | None = None) -> _ToolMsgApp:
    """Build a single-`ToolCallMessage` Textual app for pilot-driven tests.

    Args:
        tool_name: Tool name the message represents.
        args: Optional tool-call arguments.

    Returns:
        An unmounted `App` exposing the message as `app.msg`.
    """
    return _ToolMsgApp(tool_name, args)


class TestSkillReadMessage:
    """Skill reads retain normal tool output and lifecycle behavior."""

    @pytest.mark.parametrize("error", [False, True])
    async def test_skill_read_output_and_round_trip(self, error: bool) -> None:
        app = _tool_msg_app("read_file", {"file_path": "/skills/[review]/SKILL.md"})
        output = "Permission denied" if error else "# Review\nCheck the changes."
        async with app.run_test() as pilot:
            assert app.msg.has_class("-skill-read")
            header = app.msg.query_one("#tool-header", Static).render()
            assert isinstance(header, Content)
            assert (
                "read_file(/skills/[review]/SKILL.md) [skill: [review]]" in header.plain
            )
            if error:
                app.msg.set_error(output)
            else:
                app.msg.set_success(output)
                await pilot.pause()
                assert app.msg._full_row is not None
                assert not app.msg._full_row.display
                await pilot.click("#tool-header")
            await pilot.pause()
            assert app.msg.has_class("-status-error" if error else "-status-success")
            assert app.msg._full_row is not None
            assert app.msg._full_row.display
            rendered = app.msg.query_one("#output-full", Static).render()
            assert isinstance(rendered, Content)
            assert output in rendered.plain
            data = MessageData.from_widget(app.msg)

        restored = data.to_widget()
        assert isinstance(restored, ToolCallMessage)
        assert restored.has_class("-skill-read")
        restored._restore_deferred_state()
        assert restored._expanded
        assert restored._output == output
        assert restored._status == ("error" if error else "success")


class TestToolCallMessageAppearance:
    """Tool rows align their prefix and hover affordance with real actions."""

    async def test_short_execute_output_has_no_actionable_hover(self) -> None:
        """Fully visible shell output must not advertise a dead row action."""
        app = _tool_msg_app("execute", {"command": "echo hi"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("hi")
            await pilot.pause()

            assert app.msg.has_row_action is False
            assert not app.msg.has_class("-row-actionable")
            event = MagicMock()
            app.msg.on_click(event)
            event.stop.assert_not_called()
            assert app.msg._expanded is False

    async def test_expandable_execute_output_has_actionable_hover(self) -> None:
        """Truncated shell output opts the row into hover and click expansion."""
        output = "\n".join(f"line {index}" for index in range(10))
        app = _tool_msg_app("execute", {"command": "printf lots"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg.has_row_action is True
            assert app.msg.has_class("-row-actionable")
            event = MagicMock()
            app.msg.on_click(event)
            event.stop.assert_called_once()
            assert app.msg._expanded is True

    async def test_emptied_output_drops_the_actionable_hover(self) -> None:
        """Losing the output must release the hover border, not just the click.

        `_update_output_display` bails out early when `_output` is empty, so the
        row would otherwise keep the class its expandable output added and
        advertise a click that `on_click` now refuses.
        """
        output = "\n".join(f"line {index}" for index in range(30))
        app = _tool_msg_app("read_file", {"file_path": "example.py"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()
            assert app.msg.has_class("-row-actionable")

            app.msg.set_error("")
            await pilot.pause()

            assert app.msg.has_row_action is False
            assert not app.msg.has_class("-row-actionable")
            event = MagicMock()
            app.msg.on_click(event)
            event.stop.assert_not_called()

    async def test_long_execute_command_is_actionable_without_expandable_output(
        self,
    ) -> None:
        """A truncated command carries the row action even when output is short.

        Guards the `has_expandable_args` term of `has_row_action`: dropping it
        leaves this row unclickable, because `on_click` returns before reaching
        its args fallthrough.
        """
        command = "echo " + "x" * (EXECUTE_HEADER_MAX_LENGTH + 20)
        app = _tool_msg_app("execute", {"command": command})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("hi")
            await pilot.pause()

            assert app.msg.has_expandable_output is False
            assert app.msg.has_row_action is True
            assert app.msg.has_class(_TOOL_ROW_ACTION_CLASS)
            event = MagicMock()
            app.msg.on_click(event)
            event.stop.assert_called_once()
            assert app.msg._args_expanded is True

    async def test_multiline_js_eval_is_actionable_without_expandable_output(
        self,
    ) -> None:
        """A short `js_eval` result still leaves its code block clickable."""
        app = _tool_msg_app("js_eval", {"code": "const a = 1;\nreturn a;"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("1")
            await pilot.pause()

            assert app.msg.has_expandable_output is False
            assert app.msg.has_row_action is True
            assert app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_long_task_description_is_actionable_without_other_expansions(
        self,
    ) -> None:
        """A truncated `task` description alone earns the row action.

        Guards the `has_expandable_task_desc` term: without it this row loses
        both its hover border and its click.
        """
        app = _tool_msg_app("task", {"description": "d" * 300})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("done")
            await pilot.pause()

            assert app.msg.has_expandable_output is False
            assert app.msg.has_expandable_args is False
            assert app.msg.has_row_action is True
            assert app.msg.has_class(_TOOL_ROW_ACTION_CLASS)
            event = MagicMock()
            app.msg.on_click(event)
            event.stop.assert_called_once()
            assert app.msg._task_desc_expanded is True

    async def test_short_task_description_is_not_actionable(self) -> None:
        """A `task` row with nothing truncated advertises no row action."""
        app = _tool_msg_app("task", {"description": "short"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("done")
            await pilot.pause()

            assert app.msg.has_row_action is False
            assert not app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_pending_row_is_actionable_before_output_arrives(self) -> None:
        """A long command is clickable while the tool is still running.

        Covers the `on_mount` sync, the only path that classes a row whose
        output has never been set.
        """
        command = "echo " + "x" * (EXECUTE_HEADER_MAX_LENGTH + 20)
        app = _tool_msg_app("execute", {"command": command})
        async with app.run_test() as pilot:
            await pilot.pause()

            assert app.msg.has_row_action is True
            assert app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_pending_short_row_is_not_actionable(self) -> None:
        """A pending row with nothing to reveal stays inert."""
        app = _tool_msg_app("execute", {"command": "echo hi"})
        async with app.run_test() as pilot:
            await pilot.pause()

            assert app.msg.has_row_action is False
            assert not app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_short_read_file_output_is_actionable(self) -> None:
        """Collapse-by-default output is actionable regardless of its size.

        The counter-example to "short output means no action": `read_file`
        hides its whole body because the header already names the path, so a
        five-character result still expands. Covers the
        `_COLLAPSE_OUTPUT_BY_DEFAULT` return in `_update_output_display`, which
        exits before the shared sync at the end.
        """
        app = _tool_msg_app("read_file", {"file_path": "example.py"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("x = 1")
            await pilot.pause()

            assert app.msg.has_row_action is True
            assert app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    @pytest.mark.parametrize(
        ("tool_name", "output"),
        [("grep", "No matches found"), ("glob", "No files found")],
    )
    async def test_empty_search_result_is_not_actionable(
        self, tool_name: str, output: str
    ) -> None:
        """A terminal no-result message renders inline, so nothing can expand."""
        app = _tool_msg_app(tool_name, {"pattern": "zzz"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg.has_row_action is False
            assert not app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_short_error_row_is_force_expanded_without_row_action(self) -> None:
        """A force-expanded short error offers no collapse to advertise."""
        app = _tool_msg_app("execute", {"command": "echo hi"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_error("boom")
            await pilot.pause()

            assert app.msg._expanded is True
            assert app.msg.has_row_action is False
            assert not app.msg.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_row_action_class_survives_rehydration(self) -> None:
        """A row rebuilt from stored data re-derives its action from its args.

        The hydrated path never calls `set_success`, so the class comes solely
        from the `on_mount` sync after `_restore_deferred_state`. Also pins that
        the store keeps `tool_args`: without them the row loses its action.
        """
        command = "echo " + "x" * (EXECUTE_HEADER_MAX_LENGTH + 20)
        source = _tool_msg_app("execute", {"command": command})
        async with source.run_test() as pilot:
            await pilot.pause()
            source.msg.set_success("hi")
            await pilot.pause()
            data = MessageData.from_widget(source.msg)

        assert data is not None
        restored = data.to_widget()
        assert isinstance(restored, ToolCallMessage)

        class _RestoredApp(App[None]):
            def compose(self) -> ComposeResult:
                yield restored

        async with _RestoredApp().run_test() as pilot:
            await pilot.pause()

            assert restored.has_row_action is True
            assert restored.has_class(_TOOL_ROW_ACTION_CLASS)

    async def test_ascii_hover_requires_actionable_row(self) -> None:
        """ASCII borders brighten only when clicking the row has an effect."""
        app = _AsciiToolMsgApp("execute", {"command": "echo hi"})
        async with app.run_test() as pilot:
            app.msg.set_success("hi")
            app.msg.add_class("-ascii")
            await pilot.pause()
            default_border = app.msg.styles.border_left

            await pilot.hover(app.msg)

            assert app.msg.mouse_hover
            assert app.msg.styles.border_left == default_border

        output = "\n".join(f"line {index}" for index in range(10))
        app = _AsciiToolMsgApp("execute", {"command": "printf lots"})
        async with app.run_test() as pilot:
            app.msg.set_success(output)
            app.msg.add_class("-ascii")
            await pilot.pause()
            default_border = app.msg.styles.border_left

            await pilot.hover(app.msg)

            assert app.msg.mouse_hover
            assert app.msg.styles.border_left != default_border


class TestToolCallMessageOutputGutter:
    """The output glyph lives in a fixed gutter so wrapped lines stay aligned."""

    async def test_glyph_in_gutter_not_baked_into_content(self) -> None:
        """The output marker renders in its own gutter column, not in content.

        Regression: when a single long output line soft-wraps, the wrapped
        remainder must not fall under the glyph. Keeping the glyph in a fixed
        gutter (instead of baked into the first content line) lets the content
        widget own a single hanging indent for every wrapped line.
        """
        from deepagents_code.config import get_glyphs

        # Two logical lines; the first is long enough to soft-wrap in a terminal.
        output = (
            "[stderr] fatal: ambiguous argument 'main..branch': unknown revision "
            "or path not in the working tree.\n[stderr] Use '--' to separate paths."
        )

        app = _tool_msg_app("execute", {"command": "git diff main..branch"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            glyph = get_glyphs().output_prefix
            assert app.msg._preview_widget is not None
            content = app.msg._preview_widget._Static__content  # ty: ignore

            # Content is bare: no glyph, and no hand-rolled hanging indent on
            # any logical line (alignment is owned by the gutter layout).
            assert glyph not in content.plain
            assert all(not line.startswith(" ") for line in content.plain.split("\n"))

            # The glyph renders exactly once, in the gutter beside the content.
            assert app.msg._preview_row is not None
            assert app.msg._preview_row.display is True
            gutters = app.msg._preview_row.query(".tool-output-gutter")
            assert len(gutters) == 1
            gutter_content = gutters.first()._Static__content  # ty: ignore
            assert gutter_content == glyph

    async def test_collapsed_preview_preserves_uniform_leading_indent(self) -> None:
        """Collapsed preview keeps line 0's indent so indented rows align.

        Regression: the preview branch pre-stripped the output, lstripping the
        first line only while continuation lines kept their indent. Uniformly
        indented output (e.g. `git branch -r`, which prefixes every branch with
        two spaces) then rendered with line 0 flush and the rest indented. The
        formatter must preserve the shared leading indent across all rows.
        """
        # Mirror `git branch -r`: every row indented by two spaces, > preview
        # line budget so the collapsed preview is shown.
        output = "\n".join(f"  origin/branch-{i}" for i in range(8))

        app = _tool_msg_app("execute", {"command": "git branch -r"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg._preview_widget is not None
            assert app.msg._expanded is False
            content = app.msg._preview_widget._Static__content  # ty: ignore

            preview_lines = content.plain.split("\n")
            # Every visible row — including the first — keeps git's two-space
            # indent, so they share a left edge beside the glyph gutter.
            assert preview_lines
            assert all(line.startswith("  origin/") for line in preview_lines)


class TestToolCallMessageSearchOutput:
    """Tests for grep/glob result formatting in `_format_search_output`."""

    def test_glob_list_output_has_no_hardcoded_indent(self) -> None:
        """Glob (list) results must not carry a hardcoded leading indent.

        Alignment is owned by the output gutter layout; the formatter emits
        bare paths so results aren't double-indented under the output marker.
        """
        msg = ToolCallMessage("glob", {"pattern": "**/*.py"})
        result = msg._format_search_output(
            "['/tmp/zzz_a.py', '/tmp/zzz_b.py']", is_preview=False
        )
        lines = result.content.plain.split("\n")
        assert lines
        assert all(not line.startswith(" ") for line in lines)

    def test_grep_line_output_has_no_hardcoded_indent(self) -> None:
        """Grep (line-based) results must not carry a hardcoded leading indent.

        This is a distinct branch from the glob list path: `ast.literal_eval`
        fails for grep output, so it falls through to line-based formatting.
        """
        msg = ToolCallMessage("grep", {"pattern": "x"})
        result = msg._format_search_output(
            "file.py:1:match one\nfile.py:2:match two", is_preview=False
        )
        assert result.content.plain.split("\n") == [
            "file.py:1:match one",
            "file.py:2:match two",
        ]

    def test_grep_preview_truncates_long_single_line(self) -> None:
        """Grep previews should cap long single-line output by characters."""
        msg = ToolCallMessage("grep", {"pattern": "x"})
        output = "file.py:1:" + "x" * ToolCallMessage._PREVIEW_CHARS

        result = msg._format_search_output(output, is_preview=True)

        # The visible slice is exactly the leading char budget of the input,
        # not just any string of the right length.
        assert result.content.plain == output[: ToolCallMessage._PREVIEW_CHARS]
        assert len(result.content.plain) == ToolCallMessage._PREVIEW_CHARS
        assert result.truncation is not None
        assert result.truncation.endswith("more chars")

    def test_grep_preview_truncates_long_multiline_by_chars(self) -> None:
        """Grep previews should cap long multi-line output by characters."""
        msg = ToolCallMessage("grep", {"pattern": "x"})
        # Two wide lines, each under the budget but together over it, so both
        # become rows (no hidden line) and the second is char-sliced — forcing
        # the char hint over the line hint. Width derives from the budget.
        char_run = ToolCallMessage._PREVIEW_CHARS // 2
        lines = [f"file.py:{index}:" + "x" * char_run for index in range(2)]

        result = msg._format_search_output("\n".join(lines), is_preview=True)

        assert len(result.content.plain) == ToolCallMessage._PREVIEW_CHARS
        assert result.truncation is not None
        assert result.truncation.endswith("more chars")

    def test_glob_preview_truncates_long_paths_by_chars(self) -> None:
        """Glob previews cap wide path lists by characters with a file hint."""
        msg = ToolCallMessage("glob", {"pattern": "**/*.py"})
        # Two paths that each fit under the budget but together overflow it, so
        # both become rows (no hidden line) and the second is char-sliced —
        # forcing the char hint rather than the file-count hint.
        long_path = "/tmp/" + "z" * (ToolCallMessage._PREVIEW_CHARS // 2) + ".py"
        output = repr([long_path, long_path])

        result = msg._format_search_output(output, is_preview=True)

        assert len(result.content.plain) == ToolCallMessage._PREVIEW_CHARS
        assert result.truncation is not None
        assert result.truncation.endswith("more chars")

    def test_grep_preview_truncates_by_line_count(self) -> None:
        """Grep previews over the line cap report hidden lines, not chars."""
        msg = ToolCallMessage("grep", {"pattern": "x"})
        output = "\n".join(f"file.py:{index}:hit" for index in range(8))

        result = msg._format_search_output(output, is_preview=True)

        # 8 short lines, preview cap is 5 → 3 hidden, counted as lines.
        assert result.truncation == "3 more lines"

    def test_glob_preview_truncates_by_file_count(self) -> None:
        """Glob previews over the line cap report hidden files, not lines."""
        msg = ToolCallMessage("glob", {"pattern": "**/*.py"})
        paths = [f"/tmp/result_{index}.py" for index in range(8)]

        result = msg._format_search_output(repr(paths), is_preview=True)

        # The "files" unit is what distinguishes the glob path from grep.
        assert result.truncation == "3 more files"

    def test_grep_preview_prefers_line_count_when_both_caps_hit(self) -> None:
        """When both caps trip, the hidden-line count wins over chars."""
        msg = ToolCallMessage("grep", {"pattern": "x"})
        output = "\n".join(f"file.py:{index}:" + "y" * 100 for index in range(10))

        result = msg._format_search_output(output, is_preview=True)

        assert result.truncation is not None
        assert result.truncation.endswith("more lines")

    def test_search_full_output_is_untruncated(self) -> None:
        """Non-preview formatting returns every row with no truncation hint."""
        msg = ToolCallMessage("grep", {"pattern": "x"})
        lines = [f"file.py:{index}:" + "z" * 200 for index in range(10)]

        result = msg._format_search_output("\n".join(lines), is_preview=False)

        assert result.truncation is None
        assert result.content.plain.split("\n") == lines


class TestToolCallMessageLsOutput:
    """Tests for `ls` directory-listing formatting in `_format_ls_output`."""


class TestToolCallMessageEditFileOutput:
    """edit_file hides its success result line but still surfaces errors."""

    def test_edit_file_success_full_renders_original_output(self) -> None:
        """A successful edit's full output remains recoverable."""
        msg = ToolCallMessage("edit_file", {"file_path": "/tmp/f.py"})
        msg._status = "success"
        output = "Successfully replaced 1 instance(s) of the string in '/tmp/f.py'"

        result = msg._format_edit_file_output(output, is_preview=False)

        assert result.content.plain == output
        assert result.truncation is None


class TestToolCallMessageSuccessStatus:
    """A successful call with no output shows a "Success!" status marker."""


class TestToolCallMessageExpandHint:
    """Tests for the preview/expand hint on collapsed tool output."""

    async def test_multiline_error_force_expanded_offers_collapse(self) -> None:
        """A long force-expanded error should still offer a collapse affordance.

        The positive counterpart to the short-error case: a multi-line error
        exceeds the line threshold and the formatter truncates it, so a smaller
        collapsed form exists and the collapse hint must appear.
        """
        error = "\n".join(f"line {index} of the traceback" for index in range(10))
        assert error.count("\n") + 1 > ToolCallMessage._PREVIEW_LINES

        app = _tool_msg_app("glob", {"pattern": "**/*.py"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_error(error)
            await pilot.pause()

            assert app.msg._expanded is True
            assert app.msg._has_expandable_output() is True
            assert app.msg._hint_widget is not None
            assert app.msg._hint_widget.display is True
            hint = app.msg._hint_widget._Static__content  # ty: ignore
            assert "collapse" in hint.plain

            app.msg.toggle_output()
            await pilot.pause()

            assert app.msg._expanded is False
            assert app.msg._hint_widget.display is True
            collapsed = app.msg._hint_widget._Static__content
            assert "expand" in collapsed.plain

    async def test_short_non_todo_output_renders_full_without_hint(self) -> None:
        """Short non-todo output uses non-preview formatting and shows no hint.

        Guards the merged collapsed branch: `is_preview` must stay `False` for
        a non-`write_todos` tool below the size threshold, so the full content
        is shown rather than a truncated preview.
        """
        # Five lines: under `_PREVIEW_LINES` (6) but over the shell formatter's
        # own four-line preview cap, so a stray `is_preview=True` would truncate.
        output = "\n".join(f"line {index}" for index in range(5))
        assert output.count("\n") + 1 < ToolCallMessage._PREVIEW_LINES

        app = _tool_msg_app("execute", {"command": "echo hi"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg._expanded is False
            assert app.msg._has_expandable_output() is False
            assert app.msg._preview_widget is not None
            assert app.msg._hint_widget is not None
            assert app.msg._hint_widget.display is False
            preview = app.msg._preview_widget._Static__content  # ty: ignore
            assert "line 0" in preview.plain
            assert "line 4" in preview.plain

    async def test_read_file_click_toggles_output(self) -> None:
        """Clicking a collapsed `read_file` expands it via `has_expandable_output`.

        The public `has_expandable_output` property drives the click / Ctrl+O
        routing in `on_click`; `read_file` must report as expandable there so a
        click reveals the content instead of falling through to the args block.
        """
        output = "\n".join(f"line {index}" for index in range(3))

        app = _tool_msg_app("read_file", {"path": "/tmp/x"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(output)
            await pilot.pause()

            assert app.msg.has_expandable_output is True
            assert app.msg._expanded is False

            event = MagicMock()
            app.msg.on_click(event)
            await pilot.pause()
            event.stop.assert_called_once()
            assert app.msg._expanded is True

    async def test_expanded_read_file_shows_call_arguments(self) -> None:
        """Expanded file output includes the exact range the tool read."""
        args = {"file_path": "/tmp/x.py", "offset": 40, "limit": 20}
        app = _tool_msg_app("read_file", args)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("41  value = 1")
            await pilot.pause()

            assert app.msg._full_row is not None
            assert app.msg._full_row.display is False

            app.msg.toggle_output()
            await pilot.pause()

            assert app.msg._full_widget is not None
            full = app.msg._full_widget._Static__content  # ty: ignore
            assert full.plain == (
                'Arguments\n  {\n    "file_path": "/tmp/x.py",\n'
                '    "offset": 40,\n    "limit": 20\n  }\n\n41  value = 1'
            )

    async def test_short_read_file_error_force_expanded_has_no_collapse_hint(
        self,
    ) -> None:
        """Short `read_file` errors stay visible and non-collapsible."""
        error = "Permission denied"

        app = _tool_msg_app("read_file", {"path": "/etc/passwd"})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_error(error)
            await pilot.pause()

            assert app.msg._expanded is True
            assert app.msg._hint_widget is not None
            assert app.msg._hint_widget.display is False
            assert app.msg._has_expandable_output() is False
            assert app.msg._full_row is not None
            assert app.msg._full_row.display is True
            assert app.msg._full_widget is not None
            full = app.msg._full_widget._Static__content  # ty: ignore
            assert error in full.plain

            app.msg.toggle_output()
            await pilot.pause()

            assert app.msg._expanded is True
            assert app.msg._hint_widget.display is False
            assert app.msg._full_row.display is True


class TestToolCallMessageAskUserOutput:
    """`ask_user` rows summarize the answer and expand to the full transcript."""

    _TRANSCRIPT = "Q: What is your name?\nA: Alice\n\nQ: Favorite color?\nA: blue"
    _ARGS: ClassVar[dict[str, list[dict[str, str]]]] = {
        "questions": [
            {"question": "What is your name?", "type": "text"},
            {"question": "Favorite color?", "type": "text"},
        ]
    }

    def test_expanded_keeps_an_undecodable_multi_select_answer_verbatim(self) -> None:
        """A cancelled prompt has placeholders, not JSON, in every slot."""
        args = {
            "questions": [
                {"question": "Where?", "type": "multi_select", "choices": []},
            ]
        }
        transcript = "Q: Where?\nA: (cancelled)"
        msg = ToolCallMessage("ask_user", args)

        result = msg._format_ask_user_output(transcript, is_preview=False)

        assert result.content.plain == transcript

    async def test_fallback_summary_suppression_survives_rehydration(self) -> None:
        """A rebuilt fallback row still advertises no expansion.

        The suppression is derived from the recorded output, not from
        `_deferred_success_settled`, precisely because that flag is not persisted by
        `MessageStore`. Virtualization alone re-creates the widget — scrolling a
        settled row out of the viewport and back is enough — so a flag-based check
        would resurrect the dead affordance mid-session: a "… 2 answers" hint over a
        body that is only `"User answered"`.
        """
        app = _tool_msg_app("ask_user", self._ARGS)
        async with app.run_test() as pilot:
            await pilot.pause()
            # A fresh widget carrying only what the store round-trips: status and
            # output. No deferred state at all.
            app.msg.set_success(ASK_USER_ANSWERED_SUMMARY)
            await pilot.pause()

            assert app.msg._deferred_success_settled is False
            assert app.msg.has_expandable_output is False
            assert app.msg._hint_widget is not None
            assert app.msg._hint_widget.display is False

    def test_set_success_keeps_a_command_trailer_in_an_answer(self) -> None:
        """`ask_user` output is user-authored, so no trailer stripping.

        `_strip_success_exit_line` would otherwise eat an answer that happens to end
        in a command-success trailer. The sibling `execute` case is covered by
        `test_set_success_strips_trailer`.
        """
        answer = "Q: Paste the output\nA: [Command succeeded with exit code 0]"
        msg = ToolCallMessage("ask_user", self._ARGS)

        msg.set_success(answer)

        assert msg._output == answer

    async def test_unusable_question_args_fall_back_and_warn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Malformed `questions` degrades to generic formatting, loudly and once.

        The collapsed row then shows the transcript rather than a summary — the
        opposite of the design — so it must not pass in silence. `_args` is
        unvalidated on the streamed and persisted paths, so this is reachable.
        """
        app = _tool_msg_app("ask_user", {"questions": "not-a-list"})
        async with app.run_test() as pilot:
            await pilot.pause()
            with caplog.at_level(logging.WARNING):
                app.msg._format_ask_user_output(self._TRANSCRIPT, is_preview=True)
                app.msg._format_ask_user_output(self._TRANSCRIPT, is_preview=True)

        warnings = [
            record
            for record in caplog.records
            if "no usable `questions` args" in record.message
        ]
        assert len(warnings) == 1

    async def test_fallback_summary_does_not_advertise_expansion(self) -> None:
        """A row without an authoritative transcript has nothing to expand."""
        app = _tool_msg_app("ask_user", self._ARGS)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.defer_success(ASK_USER_ANSWERED_SUMMARY)
            app.msg.settle_deferred_success()
            await pilot.pause()

            preview = app.msg._preview_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert preview.plain == ASK_USER_ANSWERED_SUMMARY
            assert app.msg.has_expandable_output is False
            assert app.msg._hint_widget is not None
            assert app.msg._hint_widget.display is False

    def test_literal_cancelled_answer_still_says_answered(self) -> None:
        """Free-form answer text must not be interpreted as control state."""
        msg = ToolCallMessage("ask_user", {"questions": [{"question": "Name?"}]})

        result = msg._format_ask_user_output(
            "Q: Name?\nA: (cancelled)", is_preview=True
        )

        assert result.content.plain == "User answered"
        assert result.truncation == "1 answer"

    async def test_short_transcript_collapses_and_expands(self) -> None:
        """End to end: a short answer still hides behind the summary line."""
        app = _tool_msg_app("ask_user", self._ARGS)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(self._TRANSCRIPT)
            await pilot.pause()

            assert app.msg._preview_widget is not None
            assert app.msg._preview_row is not None
            assert app.msg._hint_widget is not None
            assert app.msg._preview_row.display is True
            preview = app.msg._preview_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert preview.plain == "User answered"
            assert app.msg.has_expandable_output is True
            hint = app.msg._hint_widget._Static__content  # ty: ignore[unresolved-attribute]
            # `has_expandable_args` is unconditionally true for `ask_user`, so
            # Ctrl+O is routed to the questions block and the hint must advertise
            # the click that actually reveals the answers.
            assert hint.plain.endswith("2 answers — click to expand")

            app.msg.toggle_output()
            await pilot.pause()

            assert app.msg._full_row is not None
            assert app.msg._full_row.display is True
            full = app.msg._full_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert "A: Alice" in full.plain
            assert "A: blue" in full.plain

    async def test_clicking_body_reveals_answers_and_header_reveals_questions(
        self,
    ) -> None:
        """Clicking is the only route to the answers, so pin both click targets.

        `toggle_output` is reachable from a body click; the header toggles the
        arguments block instead. A regression in that routing would leave the
        answers unreachable by any input while the direct-call tests still pass.
        """
        app = _tool_msg_app("ask_user", self._ARGS)
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success(self._TRANSCRIPT)
            await pilot.pause()

            await pilot.click(app.msg._preview_widget)
            await pilot.pause()
            assert app.msg._expanded is True
            assert app.msg._args_expanded is False
            full = app.msg._full_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert "A: Alice" in full.plain

            # Collapsing clicks the full-output widget: expanding hid the preview.
            await pilot.click(app.msg._full_widget)
            await pilot.pause()
            assert app.msg._expanded is False

            await pilot.click(app.msg._header_widget)
            await pilot.pause()
            assert app.msg._args_expanded is True
            assert app.msg._expanded is False

    async def test_literal_cancelled_answer_stays_expandable(self) -> None:
        """A literal `(cancelled)` answer remains an ordinary visible answer."""
        app = _tool_msg_app("ask_user", {"questions": [{"question": "Name?"}]})
        async with app.run_test() as pilot:
            await pilot.pause()
            app.msg.set_success("Q: Name?\nA: (cancelled)")
            await pilot.pause()

            preview = app.msg._preview_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert preview.plain == "User answered"
            assert app.msg.has_expandable_output is True

            app.msg.toggle_output()
            await pilot.pause()

            full = app.msg._full_widget._Static__content  # ty: ignore[unresolved-attribute]
            assert full.plain == "Q: Name?\nA: (cancelled)"


class TestToolCallMessageEmptyResult:
    """Empty file-op results render nothing instead of an empty box."""


class TestToolCallMessageExpandableArgs:
    """Tests for the `ask_user` expandable-arguments toggle."""

    async def test_js_eval_click_toggles_code_when_result_unexpandable(self) -> None:
        """After a short `js_eval` result, clicking must toggle the code block.

        Regression: once eval returned, `_output` was set and `on_click`
        unconditionally routed to `toggle_output`. A short, unexpandable result
        made that a no-op, so the collapsible code block could never open.
        """
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage(
                    "js_eval",
                    {"code": "const x = 1;\nx + 1"},  # multi-line -> expandable
                )

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            # Eval returns a short, unexpandable result.
            msg.set_success("<result>2</result>")
            await pilot.pause()
            assert msg.has_output is True
            assert msg.has_expandable_output is False
            assert msg.has_expandable_args is True

            event = MagicMock()
            msg.on_click(event)
            await pilot.pause()
            event.stop.assert_called_once()
            # Falls through to the code block instead of no-op output toggle.
            assert msg._args_expanded is True


class TestToolCallMessageTaskDescription:
    """Tests for the expandable, truncated `task` description line."""

    def test_description_at_limit_not_expandable(self) -> None:
        """The threshold is strict `>`: a description of exactly the limit fits.

        Guards against a `>`-to-`>=` regression (or an off-by-one in the slice)
        that every `MAX + 1` test would still pass.
        """
        for length in (
            ToolCallMessage._TASK_DESC_MAX_LENGTH,
            ToolCallMessage._TASK_DESC_MAX_LENGTH - 1,
        ):
            msg = ToolCallMessage("task", {"description": "x" * length})
            assert msg.has_expandable_task_desc is False


class TestToolCallMessageExecuteCommandExpand:
    """Tests for the collapsible full-command block on `execute` tool calls."""

    def test_long_command_is_expandable(self) -> None:
        """A command too long for the header offers a collapsible block."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH
        msg = ToolCallMessage("execute", {"command": long_cmd})
        assert msg.has_expandable_args is True

    def test_short_command_not_expandable(self) -> None:
        """A command that fits in the header has nothing to expand."""
        short_cmd = "x" * (EXECUTE_HEADER_MAX_LENGTH - 1)
        msg = ToolCallMessage("execute", {"command": short_cmd})
        assert msg.has_expandable_args is False

    def test_missing_command_not_expandable(self) -> None:
        """An execute call without a command string is not expandable."""
        assert ToolCallMessage("execute", {}).has_expandable_args is False

    def test_command_detail_is_plain_and_left_aligned(self) -> None:
        """The command is plain `Content`, left-aligned, with blank padding."""
        command = "cd /tmp && \\\n  make build\nmake test"
        msg = ToolCallMessage("execute", {"command": command})
        detail = msg._format_command_detail()

        assert isinstance(detail, Content)
        assert not detail.spans
        assert detail.plain.split("\n") == [
            "",
            "cd /tmp && \\",
            "  make build",
            "make test",
            "",
        ]

    def test_command_detail_marks_hidden_unicode(self) -> None:
        """Hidden controls in the expanded command render as visible markers."""
        msg = ToolCallMessage("execute", {"command": "echo safe\n#\u202e hidden"})
        detail = msg._format_command_detail()

        assert "\u202e" not in detail.plain
        assert "<U+202E RIGHT-TO-LEFT OVERRIDE>" in detail.plain

    async def test_click_on_header_toggles_command(self) -> None:
        """Clicking the command header expands the collapsible command block."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("execute", {"command": long_cmd})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            # Long stdout makes the output expandable too, so a generic click
            # would prefer output; a header click must still reach the command.
            msg.set_success("\n".join(str(i) for i in range(50)))
            await pilot.pause()
            assert msg.has_expandable_output is True

            event = MagicMock()
            event.widget = msg._header_widget
            msg.on_click(event)
            await pilot.pause()
            event.stop.assert_called_once()
            assert msg._args_expanded is True
            assert msg._expanded is False

    async def test_generic_click_still_prefers_output(self) -> None:
        """A click outside the header region toggles output, not the command."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("execute", {"command": long_cmd})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            msg.set_success("\n".join(str(i) for i in range(50)))
            await pilot.pause()
            assert msg.has_expandable_output is True

            event = MagicMock()  # mock widget is outside the args region
            msg.on_click(event)
            await pilot.pause()
            assert msg._expanded is True
            assert msg._args_expanded is False

    @staticmethod
    def _harness(msg: ToolCallMessage) -> App[None]:
        """Build a minimal single-widget app hosting `msg`."""

        class _Harness(App[None]):
            def compose(self) -> ComposeResult:
                yield msg

        return _Harness()

    async def test_click_targets_args_region_walks_parents(self) -> None:
        """A click on a descendant of the header still routes to the command.

        A real Textual click reports the rendered-text node *inside* the
        `Static`, not the `Static` itself, so the region check must walk up the
        `.parent` chain rather than compare identities directly.
        """
        msg = ToolCallMessage("execute", {"command": "echo hi"})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            # Direct hit, one hop, and two hops all resolve to the header.
            one_hop = SimpleNamespace(parent=msg._header_widget)
            two_hops = SimpleNamespace(parent=one_hop)
            assert msg._click_targets_args_region(msg._header_widget) is True
            assert msg._click_targets_args_region(one_hop) is True
            assert msg._click_targets_args_region(two_hops) is True
            # A detached node and `self` never match.
            assert msg._click_targets_args_region(SimpleNamespace(parent=None)) is False
            assert msg._click_targets_args_region(msg) is False

    async def test_click_on_args_hint_toggles_command(self) -> None:
        """Clicking the args-hint line expands the command, not the output."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH
        msg = ToolCallMessage("execute", {"command": long_cmd})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.set_success("\n".join(str(i) for i in range(50)))
            await pilot.pause()
            assert msg.has_expandable_output is True

            event = MagicMock()
            event.widget = msg._args_hint_widget
            msg.on_click(event)
            await pilot.pause()
            assert msg._args_expanded is True
            assert msg._expanded is False

    async def test_click_on_expanded_command_collapses(self) -> None:
        """Clicking the expanded command block collapses it again."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH
        msg = ToolCallMessage("execute", {"command": long_cmd})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.toggle_args()
            await pilot.pause()
            assert msg._args_expanded is True

            event = MagicMock()
            event.widget = msg._args_widget
            msg.on_click(event)
            await pilot.pause()
            assert msg._args_expanded is False

    async def test_expanded_command_uses_command_noun_and_detail(self) -> None:
        """Expanding wires the `command` noun and `_format_command_detail`."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH
        msg = ToolCallMessage("execute", {"command": long_cmd})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.toggle_args()
            await pilot.pause()

            hint = msg._args_hint_widget._Static__content  # ty: ignore
            body = msg._args_widget._Static__content  # ty: ignore
            assert "hide command" in hint.plain
            assert body.plain == msg._format_command_detail().plain

    async def test_output_hint_omits_ctrl_o_when_command_expandable(self) -> None:
        """With an expandable command, Ctrl+O owns it, so the output hint drops it."""
        long_cmd = "echo " + "x" * EXECUTE_HEADER_MAX_LENGTH
        msg = ToolCallMessage("execute", {"command": long_cmd})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.set_success("\n".join(str(i) for i in range(50)))
            await pilot.pause()
            assert msg.has_expandable_args is True

            hint = msg._hint_widget._Static__content  # ty: ignore
            assert "click to expand" in hint.plain
            assert "Ctrl+O" not in hint.plain

    async def test_output_hint_keeps_ctrl_o_without_expandable_command(self) -> None:
        """A short command leaves Ctrl+O on the output, so the hint keeps it."""
        msg = ToolCallMessage("execute", {"command": "echo hi"})
        app = self._harness(msg)
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.set_success("\n".join(str(i) for i in range(50)))
            await pilot.pause()
            assert msg.has_expandable_args is False

            hint = msg._hint_widget._Static__content  # ty: ignore
            assert "Ctrl+O" in hint.plain


class TestToolCallMessageShellCommand:
    """Test ToolCallMessage shows full shell command for errors.

    When a shell command fails, users need to see the full command to debug.
    The header is truncated for display, but the full command should be
    included in the error output for visibility.
    """

    def test_shell_error_command_prefix(self) -> None:
        """Error output should have shell prompt prefix."""
        cmd = "echo hello"
        msg = ToolCallMessage("execute", {"command": cmd})
        msg.set_error("Permission denied")

        # Output should have shell prompt prefix
        assert msg._output.startswith("$ ")
        assert cmd in msg._output

    def test_non_shell_error_unchanged(self) -> None:
        """Non-shell tools should not have command prepended."""
        msg = ToolCallMessage("read_file", {"path": "/etc/passwd"})
        error = "Permission denied"
        msg.set_error(error)

        assert msg._output == error
        assert not msg._output.startswith("$ ")

    def test_format_shell_output_preview_truncates_long_single_line(self) -> None:
        """Preview should char-truncate single-line output past the budget."""
        msg = ToolCallMessage("execute", {"command": "gh api graphql"})
        # One huge JSON-like line, well past _PREVIEW_CHARS (400).
        output = "x" * 5000
        result = msg._format_shell_output(output, is_preview=True)

        assert result.truncation is not None
        assert "more chars" in result.truncation
        assert len(result.content.plain) <= msg._PREVIEW_CHARS

    def test_format_shell_output_preview_short_no_truncation(self) -> None:
        """Short shell output should not report any truncation in preview."""
        msg = ToolCallMessage("execute", {"command": "echo hi"})
        output = "$ echo hi\nhi"
        result = msg._format_shell_output(output, is_preview=True)

        assert result.truncation is None
        assert result.content.plain == output

    def test_format_shell_output_preview_cumulative_chars_exceed_budget(self) -> None:
        """Many small lines whose total exceeds the budget should char-truncate.

        Char budget is hit, but some lines weren't even attempted — hidden line
        count is the more useful signal than hidden char count.
        """
        msg = ToolCallMessage("execute", {"command": "noisy"})
        # 4 lines of 200 chars => 800 + 3 separators, well past 400.
        output = "\n".join("x" * 200 for _ in range(4))
        result = msg._format_shell_output(output, is_preview=True)

        assert result.truncation is not None
        assert "more lines" in result.truncation
        # Rendered content stays under budget.
        assert len(result.content.plain) <= msg._PREVIEW_CHARS

    def test_format_shell_output_preview_preserves_dim_when_first_line_clipped(
        self,
    ) -> None:
        """Char-clipping line 0 must keep the `$ ` prefix dim styling."""
        msg = ToolCallMessage("execute", {"command": "echo"})
        output = "$ " + ("x" * 5000)
        result = msg._format_shell_output(output, is_preview=True)

        first_line = result.content.split("\n")[0]
        assert first_line.plain.startswith("$ ")
        assert "dim" in first_line.markup

    def test_format_shell_output_full_never_truncates(self) -> None:
        """`is_preview=False` must render full output regardless of size."""
        msg = ToolCallMessage("execute", {"command": "big"})
        output = "x" * 5000
        result = msg._format_shell_output(output, is_preview=False)

        assert result.truncation is None
        assert result.content.plain == output


class TestToolCallMessageJsEvalOutput:
    """Tests for `_format_js_eval_output`.

    The `js_eval` REPL tool returns an XML-ish envelope
    (`<stdout>`, `<result>`, `<error>`) with `&`, `<`, `>` escaped. The
    formatter unwraps that into labeled, styled sections instead of dumping the
    raw blob.
    """

    def test_format_newline_only_result_preserves_body(self) -> None:
        """A newline-only string result remains a real value in block form."""
        msg = ToolCallMessage("js_eval", {"code": "'\\n'"})
        result = msg._format_output("<result>\n</result>", is_preview=False)

        assert result.content.plain.split("\n") == ["result", "  ", "  "]

    def test_format_multiline_result_uses_block(self) -> None:
        """A multi-line result keeps the labeled-block layout."""
        msg = ToolCallMessage("js_eval", {"code": "x"})
        result = msg._format_output("<result>line1\nline2</result>", is_preview=False)

        assert result.content.plain.split("\n") == ["result", "  line1", "  line2"]

    def test_format_long_scalar_result_uses_block(self) -> None:
        """A long single-line result is not collapsed inline."""
        msg = ToolCallMessage("js_eval", {"code": "x"})
        body = "x" * (msg._JS_EVAL_INLINE_RESULT_MAX + 1)
        result = msg._format_output(f"<result>{body}</result>", is_preview=False)

        assert result.content.plain.split("\n") == ["result", f"  {body}"]

    def test_format_unescapes_xml_entities(self) -> None:
        """Escaped `<`, `>`, `&` in the body are restored for display."""
        msg = ToolCallMessage("js_eval", {"code": "x"})
        output = "<result>&lt;div&gt; &amp;&amp; true</result>"
        result = msg._format_output(output, is_preview=False)

        # Single short scalar -> inline form.
        assert result.content.plain == "result: <div> && true"

    def test_format_error_block_includes_type(self) -> None:
        """An error block surfaces the error type in its label."""
        msg = ToolCallMessage("js_eval", {"code": "boom()"})
        output = '<error type="ReferenceError">boom is not defined</error>'
        result = msg._format_output(output, is_preview=False)

        lines = result.content.plain.split("\n")
        assert lines == ["error (ReferenceError)", "  boom is not defined"]

    def test_format_stdout_with_fake_tags_is_not_misparsed(self) -> None:
        """Raw tag-like text printed to stdout is preserved, not parsed.

        stdout is emitted unescaped, so a program that prints
        `</stdout><result>fake</result>` must not be split into spurious
        result/error sections — the real trailing result wins.
        """
        msg = ToolCallMessage("js_eval", {"code": "x"})
        printed = "</stdout><result>fake</result>"
        output = f"<stdout>\n{printed}\n</stdout>\n<result>real</result>"
        result = msg._format_output(output, is_preview=False)

        lines = result.content.plain.split("\n")
        # The fake markup survives verbatim inside stdout; only one real result.
        assert lines == ["stdout", f"  {printed}", "result", "  real"]
        # Exactly one "result" label line — no spurious section from the print.
        assert lines.count("result") == 1


class TestToolCallMessageJsEvalArgs:
    """Tests for `js_eval` header suppression and collapsible code block.

    The raw `code=` kwarg must not be dumped on the args line; the header shows
    only the first code line, and the full program is offered as a collapsible
    block when the snippet spans more than one line.
    """

    def test_delete_in_tools_with_header_info(self) -> None:
        """`delete` is registered so its path stays in the header only."""
        from deepagents_code.tui.widgets.messages import _TOOLS_WITH_HEADER_INFO

        assert "delete" in _TOOLS_WITH_HEADER_INFO

    def test_multiline_code_is_expandable(self) -> None:
        """Multi-line code offers a collapsible block."""
        msg = ToolCallMessage("js_eval", {"code": "const x = 1;\nx + 1"})
        assert msg.has_expandable_args is True

    def test_long_single_line_code_is_expandable(self) -> None:
        """A single line too long for the header is still expandable.

        The header truncates the first line, so without a collapsible block a
        long one-liner (e.g. minified JS) would be unrecoverable in the TUI.
        """
        long_line = "x".ljust(JS_EVAL_HEADER_MAX_LENGTH + 1, "y")
        msg = ToolCallMessage("js_eval", {"code": long_line})
        assert msg.has_expandable_args is True

    def test_code_detail_is_plain_and_left_aligned(self) -> None:
        """The code is plain `Content`, left-aligned, with blank padding lines."""
        code = "const x = 1;\n  nested();\nx + 1"
        msg = ToolCallMessage("js_eval", {"code": code})
        detail = msg._format_code_detail()

        from textual.content import Content

        assert isinstance(detail, Content)
        # Blank padding lines top and bottom; code's own indentation is
        # preserved and no extra indent is injected.
        assert detail.plain.split("\n") == [
            "",
            "const x = 1;",
            "  nested();",
            "x + 1",
            "",
        ]


class TestToolCallMessageFileOutput:
    """Tests for `_format_file_output` char-budget handling.

    Files with very long lines (minified HTML/JS/CSS) used to overflow the
    preview because only line count was capped. Preview now caps both, and
    prefers line counts over char counts in the truncation hint when both
    were hit.
    """

    def test_format_file_output_preview_truncates_long_single_line(self) -> None:
        """A single huge line must be char-clipped under the preview budget.

        Single-line input: no lines hidden, so the hint reports remaining chars.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/big.html"})
        output = "x" * 5000
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation == f"{5000 - msg._PREVIEW_CHARS} more chars"
        assert len(result.content.plain) <= msg._PREVIEW_CHARS

    def test_format_file_output_preview_cumulative_chars_exceed_budget(self) -> None:
        """Within the 4-line cap, total chars past budget prefers `more lines`.

        Some lines weren't even attempted — line count is more useful than
        char count when the line cap also kicked in.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/big.html"})
        # 4 x 200-char lines: line 0 fits (200), line 1 clips (199), lines 2-3
        # are never attempted, so 2 lines are hidden.
        output = "\n".join("x" * 200 for _ in range(4))
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation == "2 more lines"
        assert len(result.content.plain) <= msg._PREVIEW_CHARS

    def test_format_file_output_preview_line_truncation_when_under_char_budget(
        self,
    ) -> None:
        """Many short lines should report `more lines` truncation."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "\n".join(f"line {i}" for i in range(20))
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation == "16 more lines"

    def test_format_file_output_preview_short_no_truncation(self) -> None:
        """Short file content should render fully with no truncation hint."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "hello\nworld"
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation is None
        assert result.content.plain == output

    def test_format_file_output_full_never_truncates(self) -> None:
        """`is_preview=False` must render full output regardless of size."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/big.html"})
        output = "x" * 5000
        result = msg._format_file_output(output, is_preview=False)

        assert result.truncation is None
        assert result.content.plain == output

    def test_format_file_output_preview_exact_budget_boundary(self) -> None:
        """A single line that exactly fills the budget should not truncate."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "x" * msg._PREVIEW_CHARS
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation is None
        assert result.content.plain == output

    def test_format_file_output_preview_trailing_newline_at_budget(self) -> None:
        r"""Trailing newline at exact budget shouldn't produce a phantom hint.

        File content fits in the budget exactly; the trailing `\n` is a
        text-file convention, not real hidden content.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "x" * msg._PREVIEW_CHARS + "\n"
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation is None

    def test_format_file_output_preview_trailing_newline_short_file(self) -> None:
        r"""Short file ending in `\n` should not report a phantom extra line."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "hello\nworld\n"
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation is None
        assert result.content.plain == "hello\nworld"

    def test_format_file_output_preview_empty_output(self) -> None:
        """Empty output should produce empty content with no truncation hint."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/empty"})
        result = msg._format_file_output("", is_preview=True)

        assert result.truncation is None
        assert result.content.plain == ""

    def test_format_file_output_preview_exactly_four_short_lines(self) -> None:
        """Exactly 4 short lines should render fully with no truncation."""
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "\n".join(f"line {i}" for i in range(4))
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation is None
        assert result.content.plain == output

    def test_format_file_output_preview_budget_hit_on_separator(self) -> None:
        """Separator-cost path must trigger truncation when line 0 fills budget.

        When line 0 exactly fills the budget, the next line's separator
        triggers the `remaining <= 0` branch (distinct from the
        `len(line) > remaining` branch). Line count should be reported since
        lines were hidden.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "x" * msg._PREVIEW_CHARS + "\nsecond\nthird"
        result = msg._format_file_output(output, is_preview=True)

        assert result.truncation == "2 more lines"

    def test_format_output_compacts_legacy_cat_n_gutter(self) -> None:
        r"""Legacy `cat -n` gutters are tightened, all rows aligned to one column.

        deepagents versions predating #4561 emitted `f"{line_num:6d}\t{line}"` —
        a 6-wide right-justified number plus a tab — which renders far from the
        line numbers and (when the first row's padding was stripped) misaligned.
        Such output may still surface from cached or persisted transcripts. The
        TUI recomputes a compact gutter: numbers right-justified to the widest
        number present, two spaces, then the original source indentation.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        # cat -n style: 6-wide right-justified number + tab + source line.
        output = '     1\t"""doc"""\n     2\t\n     3\t    indented'
        result = msg._format_output(output, is_preview=False)

        # No tab, no 6-wide pad: `{num}  ` gutter, then the original source
        # indentation (the 4 spaces on line 3) preserved verbatim.
        assert result.content.plain == '1  """doc"""\n2  \n3      indented'

    def test_format_output_leaves_current_two_space_gutter_intact(self) -> None:
        r"""The current SDK gutter is already compact, so compaction is a no-op.

        `read_file` now emits `f"{marker:>width}  {line}"` — a right-justified
        marker, two spaces, then source. Re-justifying to the widest marker
        reproduces the same string, and crucially a tab-indented source line
        keeps its leading tab (the two-space separator, not the source tab, is
        consumed). Regression guard: the old tab-splitting gutter dropped that
        indentation, re-introducing the ambiguity this format fixes.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        # Two-digit max marker => width 2; line 2 is tab-indented source.
        output = " 9  def build_config():\n10  \treturn {}"
        result = msg._format_output(output, is_preview=False)

        assert result.content.plain == " 9  def build_config():\n10  \treturn {}"

    def test_compact_line_gutter_right_justifies_to_widest_number(self) -> None:
        r"""Multi-digit line numbers set a uniform, right-justified gutter."""
        # Lines 9 and 10: single- vs double-digit numbers must align right.
        output = "     9\tnine\n    10\tten"
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == " 9  nine\n10  ten"

    def test_compact_line_gutter_handles_continuation_markers(self) -> None:
        r"""`N.M` wrapped-line markers are gutters and drive the column width.

        Long lines are chunked by the SDK with decimal continuation markers
        (`f"{line_num}.{chunk_idx}"`). The marker's width (e.g. `1.1` = 3)
        must set the right-justified column like any other line number.
        """
        output = "     1\tfirst\n   1.1\twrapped"
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == "  1  first\n1.1  wrapped"

    def test_compact_line_gutter_preserves_source_tabs_legacy(self) -> None:
        r"""Only the gutter tab is consumed; a legacy row's source tab stays put.

        Tab-indented source means a tab immediately after the gutter tab. The
        gutter regex consumes only the separator, so the source tab survives.
        """
        output = "     1\t\tdef foo():"
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == "1  \tdef foo():"

    def test_compact_line_gutter_preserves_source_tabs_current(self) -> None:
        r"""A current-format row's leading source tab (and a blank row) survive.

        The current gutter separator is two spaces, so a tab-indented source
        line reads as `"N  \tsource"`. Only the two spaces are consumed; the
        source tab must remain. This is the regression guard for the tab-
        splitting gutter that used to drop it. A blank source line (`"N  "` —
        marker, separator, empty source) round-trips unchanged too; the
        `_compact_line_gutter` return preserves its trailing separator (the
        display path may later strip trailing space, but the compactor does not).
        """
        output = "1  def foo():\n2  \treturn 1\n3  "
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == "1  def foo():\n2  \treturn 1\n3  "

    def test_compact_line_gutter_parses_real_producer_output(self) -> None:
        r"""Round-trip guard against producer/consumer separator drift.

        Feeds real `format_content_with_line_numbers` output (the authoritative
        producer, in the deepagents package) through the TUI parser. If the
        producer separator ever changes without this parser following, the exact
        assertion fails in CI instead of the gutter silently failing to compact
        (or, on a widened separator, leaking a phantom space into every source
        line). Line 2 is tab-indented source — the ambiguity this format fixes.
        """
        output = format_content_with_line_numbers(
            ["def f():", "\treturn 1"], start_line=1
        )
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == "1  def f():\n2  \treturn 1"

    def test_compact_line_gutter_round_trips_continuation_and_padding(self) -> None:
        r"""Real-producer round-trip exercising continuation + multi-digit padding.

        The base round-trip test feeds short, unpadded lines. This one forces a
        wrapped line (an `N.M` continuation marker) and a two-digit line number,
        so the continuation marker drives the column width and the shorter
        markers get leading-space padding — all through the real producer, not a
        hand-built string. Line 3 is tab-indented source, which must survive.
        Extends drift protection to the continuation and padding paths, not just
        the base separator.
        """
        long_line = "x" * (MAX_LINE_LENGTH + 5)  # forces an `N.1` continuation
        output = format_content_with_line_numbers(
            ["short", long_line, "\treturn 1"], start_line=9
        )
        compacted = ToolCallMessage._compact_line_gutter(output)

        lines = compacted.split("\n")
        assert lines[0] == "   9  short"  # width 4, driven by the "10.1" marker
        assert lines[2].startswith("10.1  ")
        assert lines[-1] == "  11  \treturn 1"  # tab-indented source survives

    def test_compact_line_gutter_preserves_double_spaced_source(self) -> None:
        r"""Only the first separator is consumed; the rest of the source is verbatim.

        A source line whose own text starts with digits and two spaces
        (`"42  meaning"`) must survive intact: the regex captures the leading
        gutter marker and emits everything after the first two-space separator
        untouched, including the embedded double space. Guards the `(.*)` capture
        against a future separator group that might reprocess or collapse
        interior spacing (e.g. widening `(?:  |\t)` to `\s+`).
        """
        # width 2 (max marker "10"); row 5's source begins with digits + 2 spaces.
        output = "5  42  meaning\n10  ok"
        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == " 5  42  meaning\n10  ok"

    def test_read_status_header_renders_as_gutter(self) -> None:
        r"""The header is dropped and the gutter counts from the range it states.

        Line numbers live in the header rather than on each row, so the display
        gutter has to start from the header's first line, not from 1.
        """
        output = (
            "@@ lines 100-101 of 500 | next offset 101 @@\n    def foo():\n\treturn 1"
        )

        compacted = ToolCallMessage._compact_line_gutter(output)

        # Width 3 from "101"; source indentation (spaces and tab) untouched.
        assert compacted == "100      def foo():\n101  \treturn 1"

    def test_read_status_header_numbers_every_following_line(self) -> None:
        """Rows that mimic a header or a notice are content, and are numbered.

        Source is returned verbatim, so a file can contain either shape. Only
        line 1 is the harness's, which is what keeps such rows from reading as
        protocol text.
        """
        output = (
            "@@ lines 1-3 of 3 @@\n"
            "@@ lines 9-9 of 9 @@\n"
            "[Read 2 lines (lines 1-2 of 9 total).]\n"
            "after"
        )

        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == (
            "1  @@ lines 9-9 of 9 @@\n"
            "2  [Read 2 lines (lines 1-2 of 9 total).]\n"
            "3  after"
        )

    def test_read_status_header_ignores_trailing_fields_when_numbering(self) -> None:
        """Truncation fields describe the read; they do not shift the gutter."""
        output = "@@ lines 1-1 of 1 | truncated mid-line | 40 of 9000 chars @@\nxxxx"

        assert ToolCallMessage._compact_line_gutter(output) == "1  xxxx"

    def test_read_status_header_single_line_window(self) -> None:
        """A one-line window needs no padding."""
        output = "@@ lines 7-7 of 12 | next offset 7 @@\nonly"

        assert ToolCallMessage._compact_line_gutter(output) == "7  only"

    def test_read_status_header_blank_rows_keep_their_gutter(self) -> None:
        """Blank source rows still get a numbered row."""
        output = "@@ lines 1-4 of 5 | next offset 4 @@\na\nb\n\n"

        assert ToolCallMessage._compact_line_gutter(output) == "1  a\n2  b\n3  \n4  "

    def test_read_status_header_parses_real_producer_output(self) -> None:
        r"""Round-trip guard against producer/consumer header drift.

        Builds a header with the deepagents helpers that produce it and feeds it
        through the TUI parser. If the header shape changes without this parser
        following, the exact assertion fails in CI instead of the header
        silently leaking into the displayed source.
        """
        from deepagents.backends.protocol import ReadResult
        from deepagents.middleware.filesystem import _assemble_read, _window_fields

        read_result = ReadResult(
            total_lines=40, start_line=9, end_line=10, next_offset=10
        )
        output = _assemble_read(
            _format_source_block(["def f():", "\treturn 1"]),
            _window_fields(read_result),
            [],
        )

        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == " 9  def f():\n10  \treturn 1"

    def test_read_status_header_malformed_falls_back(self) -> None:
        """A near-miss header is not a header and takes the gutter path."""
        output = "@@ lines abc @@\n1  one"

        assert ToolCallMessage._compact_line_gutter(output) == "@@ lines abc @@\n1  one"

    def test_legacy_gutter_containing_a_header_line_still_compacts(self) -> None:
        r"""Gutter output whose source mentions a header still gets compacted.

        Dispatching on the substring alone would hand this to the header
        renderer, which rejects it, and the gutter would then render unchanged.
        """
        output = "     9\tnine\n    10\t@@ lines 1-2 of 5 @@"

        compacted = ToolCallMessage._compact_line_gutter(output)

        assert compacted == " 9  nine\n10  @@ lines 1-2 of 5 @@"

    def test_read_status_header_ignored_deep_in_source(self) -> None:
        """A header-shaped line past the notice window is source, not a header.

        `read_file` places at most two explanation lines above the header, so a
        match further down belongs to the file and must not be treated as the
        start of the content region.
        """
        output = "alpha\nbeta\ngamma\ndelta\n@@ lines 1-2 of 5 @@\nepsilon"

        assert ToolCallMessage._compact_line_gutter(output) == output

    def test_compact_line_gutter_passes_through_non_numbered(self) -> None:
        """Output without a gutter is returned unchanged."""
        output = "plain text\nno line numbers here"
        assert ToolCallMessage._compact_line_gutter(output) == output

    def test_compact_line_gutter_rejects_malformed_number_heads(self) -> None:
        r"""Heads that aren't a bare `N`/`N.M` are treated as source, not gutter.

        Guards against corrupting data whose first column merely resembles a
        number (leading/trailing dot, multiple dots) — in both the legacy tab
        and current two-space forms, since a malformed head fails the marker
        pattern before the separator alternation is ever reached.
        """
        # Leading dot, trailing dot, and multi-dot heads must all pass through,
        # whichever separator follows. All lines are non-gutter, so nothing
        # matches and the whole output is returned verbatim.
        output = (
            "   .5\tweird\n   5.\talso\n 1.2.3\tnope\n"
            ".5  two-space\n5.  two-space\n1.2.3  two-space"
        )
        assert ToolCallMessage._compact_line_gutter(output) == output

    def test_compact_line_gutter_preview_truncates_with_compacted_gutters(
        self,
    ) -> None:
        """Compaction runs before truncation: previews show compact gutters.

        The char budget and `more lines` hint operate on the already-compacted
        string, so a long cat -n file previews with tight gutters and a
        line-count hint.
        """
        msg = ToolCallMessage("read_file", {"path": "/tmp/a.py"})
        output = "\n".join(f"{i:6d}\tline {i}" for i in range(1, 21))
        result = msg._format_file_output(output, is_preview=True)

        rendered = result.content.plain.split("\n")
        assert rendered[0] == " 1  line 1"  # width 2 (max line number is 20)
        assert result.truncation == "16 more lines"

    def test_compact_line_gutter_empty_output(self) -> None:
        """Empty output has no gutter lines and is returned unchanged."""
        assert ToolCallMessage._compact_line_gutter("") == ""


class TestToolCallMessageAwaitingApproval:
    """Tests for `set_awaiting_approval` / `clear_awaiting_approval`."""


class TestToolCallMessageRunningSpinner:
    """Tests for `set_running` / `pause_running` spinner state."""

    async def test_set_running_shows_status_widget(self) -> None:
        """`set_running` should reveal the status row and start the timer."""
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("grep", {"pattern": "foo"})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            assert msg._status_widget is not None
            # Pending tools hide the status row until they run.
            assert msg._status_widget.display is False

            msg.set_running()
            await pilot.pause()
            assert msg._status == "running"
            assert msg._status_widget.display is True
            assert msg._animation_timer is not None

    async def test_running_timer_hidden_before_threshold(self) -> None:
        """The elapsed counter stays hidden until the threshold elapses."""
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("grep", {"pattern": "foo"})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            assert msg._status_widget is not None

            msg.set_running()
            await pilot.pause()

            threshold = msg._RUNNING_TIMER_THRESHOLD_SECS

            # `_update_running_animation` recomputes `int(time() - _start_time)`,
            # so each offset below lands on a whole second with >0.99s of slack
            # (the truncated sub-second delta between the two `time()` reads
            # would need a full-second stall to flip) — the assertions are
            # deterministic, not timing-dependent.

            # Just under the threshold: status ends at "Running..." with no
            # trailing elapsed counter. We assert on the suffix rather than
            # exact equality or an `"(" in ...` search because the leading
            # spinner frame may itself contain parens on ASCII terminals.
            msg._start_time = time() - (threshold - 1)
            msg._update_running_animation()
            await pilot.pause()
            assert str(msg._status_widget.render()).endswith("Running...")

            # Exactly at the threshold: the elapsed counter appears.
            msg._start_time = time() - threshold
            msg._update_running_animation()
            await pilot.pause()
            assert str(msg._status_widget.render()).endswith(
                f"Running... ({format_duration(threshold)})"
            )

            # Well past the threshold: the counter keeps updating (guards
            # against a `>=`-to-`==` regression that would show the timer only
            # on the exact threshold second and then hide it again).
            beyond = threshold + 5
            msg._start_time = time() - beyond
            msg._update_running_animation()
            await pilot.pause()
            assert str(msg._status_widget.render()).endswith(
                f"Running... ({format_duration(beyond)})"
            )

    async def test_pause_running_hides_status_and_stops_timer(self) -> None:
        """`pause_running` should revert a running tool to its pending look."""
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("grep", {"pattern": "foo"})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            msg.set_running()
            await pilot.pause()

            msg.pause_running()
            await pilot.pause()
            assert msg._status == "pending"
            assert msg._start_time is None
            assert msg._animation_timer is None
            assert msg._status_widget is not None
            assert msg._status_widget.display is False

    async def test_pause_running_no_op_when_not_running(self) -> None:
        """Pausing a pending tool should leave its status untouched."""
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("grep", {"pattern": "foo"})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            assert msg._status == "pending"
            msg.pause_running()
            await pilot.pause()
            assert msg._status == "pending"
            assert msg._status_widget is not None
            assert msg._status_widget.display is False

    async def test_set_running_resumes_after_pause(self) -> None:
        """A paused tool should be resumable via `set_running` (HITL approve)."""
        from textual.app import App, ComposeResult

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("write_file", {"file_path": "a.txt"})

            def compose(self) -> ComposeResult:
                yield self.msg

        app = _Harness()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg = app.msg
            msg.set_running()
            await pilot.pause()
            msg.pause_running()
            await pilot.pause()
            assert msg._status == "pending"

            msg.set_running()
            await pilot.pause()
            assert msg._status == "running"
            assert msg._start_time is not None
            assert msg._animation_timer is not None
            assert msg._status_widget is not None
            assert msg._status_widget.display is True


class TestToolCallMessageRejectReason:
    """Tests for surfacing a user-supplied HITL reject reason."""

    async def test_reason_with_markup_brackets_renders_safely(self) -> None:
        """User-controlled reasons must round-trip through Rich markup unscathed.

        `from_markup` with `$reason` substitution should escape any literal
        bracket sequences so the reason line never throws a MarkupError.
        """
        from textual.app import App, ComposeResult

        hostile = "[bold red]boom[/bold red] [/dim] $x"

        class _Harness(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.msg = ToolCallMessage("execute", {"command": "echo hi"})

            def compose(self) -> ComposeResult:
                yield self.msg

        async with _Harness().run_test() as pilot:
            await pilot.pause()
            app = pilot.app
            assert isinstance(app, _Harness)
            msg = app.msg
            msg.set_rejected(reason=hostile)
            await pilot.pause()
            assert msg._reject_reason == hostile
            assert msg._reject_reason_widget is not None
            assert msg._reject_reason_widget.display is True
            rendered = str(msg._reject_reason_widget.render())
            assert "boom" in rendered
            assert "$x" in rendered


class TestUserMessageHighlighting:
    """Test UserMessage highlighting of `@mentions` and `/commands`."""


def _render_content(widget: UserMessage | QueuedUserMessage) -> Content:
    """Extract the `Content` object from a message widget's render method."""
    result = widget.render()
    assert isinstance(result, Content)
    return result


class TestUserMessageModeRendering:
    """Test `UserMessage` renders mode-specific prefix indicators and colors.

    Without an active Textual app, `get_theme_colors` falls back to
    `DARK_COLORS`, so assertions check for hex values from that palette.
    """


class TestModeColorsDrift:
    """Ensure `_mode_color` handles every mode in `MODE_PREFIXES`."""


class TestQueuedUserMessageModeRendering:
    """Test `QueuedUserMessage` renders mode-specific prefix indicators (dimmed)."""

    @pytest.mark.parametrize("trigger", ["", "!", "!!", "/"])
    @pytest.mark.parametrize("width", [24, 80])
    async def test_long_token_wraps_beside_prompt(
        self, trigger: str, width: int
    ) -> None:
        body = "https://example.com/" + "a" * 140 + " trailing text\nnext line"
        widget = QueuedUserMessage(trigger + body)
        app = App()
        async with app.run_test(size=(width, 24)) as pilot:
            await app.mount(widget)
            await pilot.pause()
            from textual.style import Style as TStyle
            from textual.visual import RenderOptions

            rendered = _render_content(widget)
            options = RenderOptions(lambda _: TStyle.null(), {})
            lines = [
                strip.text
                for strip in rendered.render_strips(
                    widget.content_size.width, None, TStyle.null(), options
                )
            ]
            prefix = widget._prefix_and_body()[0][0]
            assert lines[0].startswith(prefix + "https://")
            assert all(line.startswith("  ") for line in lines[1:])
            assert "".join("".join(line[2:].split()) for line in lines) == "".join(
                body.split()
            )
            assert widget.content_size.height == len(lines)


class TestStripPromptPrefix:
    """Unit tests for `_strip_prompt_prefix` selection trimming."""

    def test_passes_through_none(self) -> None:
        """A `None` result (no extractable text) stays `None`."""
        from textual.selection import SELECT_ALL

        assert _strip_prompt_prefix(None, SELECT_ALL) is None

    def test_select_all_drops_prefix(self) -> None:
        """Select-all (`Selection(None, None)`) trims the two-column prefix."""
        from textual.selection import SELECT_ALL

        assert _strip_prompt_prefix(("> hello", "\n"), SELECT_ALL) == (
            "hello",
            "\n",
        )

    def test_selection_from_row_zero_drops_prefix(self) -> None:
        """A row-0 selection starting at column 0 trims the prefix."""
        from textual.geometry import Offset
        from textual.selection import Selection

        selection = Selection(Offset(0, 0), Offset(7, 0))
        assert _strip_prompt_prefix(("> hello", "\n"), selection) == ("hello", "\n")

    def test_partial_prefix_selection_trims_remaining_glyph(self) -> None:
        """Starting inside the prefix trims only the still-included columns."""
        from textual.geometry import Offset
        from textual.selection import Selection

        selection = Selection(Offset(1, 0), Offset(7, 0))
        assert _strip_prompt_prefix((" hello", "\n"), selection) == ("hello", "\n")

    def test_selection_starting_in_body_is_untouched(self) -> None:
        """A selection beginning past the prefix keeps the body verbatim."""
        from textual.geometry import Offset
        from textual.selection import Selection

        selection = Selection(Offset(4, 0), Offset(7, 0))
        assert _strip_prompt_prefix(("llo", "\n"), selection) == ("llo", "\n")

    def test_selection_starting_below_row_zero_is_untouched(self) -> None:
        """Selections that begin on later rows carry no prefix to strip."""
        from textual.geometry import Offset
        from textual.selection import Selection

        selection = Selection(Offset(0, 1), Offset(5, 1))
        assert _strip_prompt_prefix(("world", "\n"), selection) == ("world", "\n")


class _SelectionApp(App[None]):
    """Mount user-message widgets so `get_selection` has an active app."""

    def compose(self) -> ComposeResult:
        yield UserMessage("hello world", id="user")
        yield UserMessage("first line\nsecond line\n\nnext paragraph", id="prose-user")
        yield UserMessage("!ls", id="shell-user")
        yield UserMessage("!printf first\nprintf second", id="multiline-shell")
        yield QueuedUserMessage("hi there", id="queued")
        yield QueuedUserMessage("!pwd", id="shell-queued")


class TestUserMessageGetSelection:
    """Triple-click / select-all should copy the body, not the prefix glyph."""

    async def test_user_message_select_all_excludes_prefix(self) -> None:
        from textual.selection import SELECT_ALL

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#user", UserMessage)
            result = widget.get_selection(SELECT_ALL)
            assert result is not None
            assert result[0] == "hello world"

    async def test_queued_message_select_all_excludes_prefix(self) -> None:
        from textual.selection import SELECT_ALL

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#queued", QueuedUserMessage)
            result = widget.get_selection(SELECT_ALL)
            assert result is not None
            assert result[0] == "hi there"

    async def test_body_selection_preserved(self) -> None:
        from textual.geometry import Offset
        from textual.selection import Selection

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#user", UserMessage)
            selection = Selection(Offset(8, 0), Offset(13, 0))
            result = widget.get_selection(selection)
            assert result is not None
            assert result[0] == "world"

    async def test_user_message_select_all_starts_after_prompt_prefix(self) -> None:
        from textual.geometry import Offset
        from textual.selection import Selection

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#user", UserMessage)
            widget.text_select_all()
            assert pilot.app.screen.selections[widget] == Selection(Offset(2, 0), None)

    async def test_triple_click_copies_only_one_user_paragraph(self) -> None:
        async with _SelectionApp().run_test() as pilot:
            await pilot.triple_click("#prose-user", offset=(4, 2))
            assert pilot.app.screen.get_selected_text() == "first line\nsecond line"

    @pytest.mark.parametrize("state", ["collapsed", "expanded", "queued"])
    async def test_triple_click_copies_long_paragraph_without_display_hints(
        self, state: str
    ) -> None:
        paragraph = "begin " + "some text " * 1100 + "end"
        prompt = f"Separate paragraph.\n\n{paragraph}"
        widget = QueuedUserMessage(prompt) if state == "queued" else UserMessage(prompt)
        app = App[None]()
        async with app.run_test(size=(120, 115)) as pilot:
            await app.mount(widget)
            if state == "expanded" and isinstance(widget, UserMessage):
                widget.toggle_expanded()
            await pilot.pause()
            y = widget.content_region.y - widget.region.y
            await pilot.triple_click(widget, offset=(8, y + 2))
            assert app.screen.get_selected_text() == paragraph

            if state != "expanded":
                bottom = widget.content_region.bottom - widget.region.y - 1
                await pilot.triple_click(widget, offset=(4, bottom))
                assert app.screen.get_selected_text() == paragraph

    async def test_triple_click_copies_whole_shell_command_without_prompt(self) -> None:
        async with _SelectionApp().run_test() as pilot:
            await pilot.triple_click("#multiline-shell", offset=(4, 2))
            assert pilot.app.screen.get_selected_text() == "printf first\nprintf second"

    async def test_shell_user_select_all_starts_after_prompt_prefix(self) -> None:
        from textual.geometry import Offset
        from textual.selection import Selection

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#shell-user", UserMessage)
            widget.text_select_all()
            assert pilot.app.screen.selections[widget] == Selection(Offset(2, 0), None)
            result = widget.get_selection(pilot.app.screen.selections[widget])
            assert result is not None
            assert result[0] == "ls"

    async def test_queued_message_select_all_starts_after_prompt_prefix(self) -> None:
        from textual.geometry import Offset
        from textual.selection import Selection

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#queued", QueuedUserMessage)
            widget.text_select_all()
            assert pilot.app.screen.selections[widget] == Selection(Offset(2, 0), None)

    async def test_shell_queued_select_all_starts_after_prompt_prefix(self) -> None:
        from textual.geometry import Offset
        from textual.selection import Selection

        async with _SelectionApp().run_test() as pilot:
            widget = pilot.app.query_one("#shell-queued", QueuedUserMessage)
            widget.text_select_all()
            assert pilot.app.screen.selections[widget] == Selection(Offset(2, 0), None)
            result = widget.get_selection(pilot.app.screen.selections[widget])
            assert result is not None
            assert result[0] == "pwd"


class _MarkdownAppMessageApp(App[None]):
    """Mount a markdown `AppMessage` so selection has an active app + layout."""

    _MARKDOWN = (
        "### Core dependencies\n"
        "\n"
        "| Package | Version |\n"
        "| --- | --- |\n"
        "| langchain | 1.2.3 |\n"
        "| langgraph | not installed |\n"
    )

    def compose(self) -> ComposeResult:
        yield AppMessage(self._MARKDOWN, markdown=True, id="md")


class TestAppMessageMarkdownSelectable:
    """Markdown `AppMessage` output must be selectable and copyable.

    Regression guard: rendering markdown as a raw Rich renderable produces a
    `RichVisual`, which Textual cannot select or copy. The text must resolve to
    `Content` so `/version` tables and incognito shell output stay copyable.
    """

    async def test_markdown_renders_content_visual(self) -> None:
        from textual.content import Content

        async with _MarkdownAppMessageApp().run_test(size=(80, 24)) as pilot:
            widget = pilot.app.query_one("#md", AppMessage)
            assert isinstance(widget._render(), Content)

    async def test_markdown_select_all_copies_table_text(self) -> None:
        from textual.selection import SELECT_ALL

        async with _MarkdownAppMessageApp().run_test(size=(80, 24)) as pilot:
            widget = pilot.app.query_one("#md", AppMessage)
            result = widget.get_selection(SELECT_ALL)
            assert result is not None
            selected = result[0]
            assert "Core dependencies" in selected
            assert "langchain" in selected
            assert "not installed" in selected

    async def test_markdown_selection_has_no_trailing_padding(self) -> None:
        from textual.selection import SELECT_ALL

        async with _MarkdownAppMessageApp().run_test(size=(80, 24)) as pilot:
            widget = pilot.app.query_one("#md", AppMessage)
            result = widget.get_selection(SELECT_ALL)
            assert result is not None
            assert not any(line != line.rstrip() for line in result[0].splitlines())

    async def test_markdown_reflows_on_resize(self) -> None:
        """Shrinking the terminal re-lays-out markdown to the new width.

        Guards the width-keyed cache invalidation (`_markdown_cache[0] != width`):
        a regression that dropped the width key would keep serving the stale,
        wider `Content`.
        """
        markdown = "This is a fairly long paragraph of prose " * 6
        app = _MarkdownAppMessageApp()
        app._MARKDOWN = markdown
        async with app.run_test(size=(80, 24)) as pilot:
            widget = pilot.app.query_one("#md", AppMessage)
            wide = widget.render()
            wide_cache = widget._markdown_cache
            assert wide_cache is not None
            wide_key = wide_cache[0]

            await pilot.resize_terminal(40, 24)
            await pilot.pause()
            narrow = widget.render()
            narrow_cache = widget._markdown_cache
            assert narrow_cache is not None
            narrow_key = narrow_cache[0]

            assert narrow is not wide
            assert narrow_key < wide_key
            wide_max = max(len(line) for line in wide.plain.splitlines())
            narrow_max = max(len(line) for line in narrow.plain.splitlines())
            assert narrow_max < wide_max
            assert narrow_max <= narrow_key

    async def test_markdown_content_has_style_spans(self) -> None:
        """Styled markdown keeps its spans so emphasis survives to selection."""
        async with _MarkdownAppMessageApp().run_test(size=(80, 24)) as pilot:
            widget = pilot.app.query_one("#md", AppMessage)
            assert widget.render().spans


class TestMarkdownToContent:
    """Direct unit tests for `_markdown_to_content` edge cases."""

    def test_empty_markdown_yields_empty_content(self) -> None:
        from deepagents_code.tui.widgets.messages import _markdown_to_content

        assert not _markdown_to_content("", 40).plain

    def test_whitespace_only_markdown_yields_empty_content(self) -> None:
        from deepagents_code.tui.widgets.messages import _markdown_to_content

        assert not _markdown_to_content("   \n   \n", 40).plain

    def test_trailing_blank_lines_are_trimmed(self) -> None:
        from deepagents_code.tui.widgets.messages import _markdown_to_content

        content = _markdown_to_content("# Title\n\n\n", 40)
        assert "Title" in content.plain
        # Block-level trim: no empty trailing lines left in the joined content.
        assert content.plain == content.plain.rstrip("\n ")

    def test_style_conversion_failure_keeps_text(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A failing style conversion drops the span but keeps text, warns once."""
        import logging

        from textual.style import Style

        from deepagents_code.tui.widgets import messages as messages_module
        from deepagents_code.tui.widgets.messages import _markdown_to_content

        def _boom(_style: object) -> Style:
            msg = "unconvertible"
            raise ValueError(msg)

        monkeypatch.setattr(Style, "from_rich_style", staticmethod(_boom))
        monkeypatch.setattr(
            messages_module, "_markdown_style_conversion_warned", [False]
        )

        with caplog.at_level(logging.WARNING, logger=messages_module.__name__):
            content = _markdown_to_content("### heading", 40)

        assert "heading" in content.plain
        assert not content.spans
        assert any(record.levelno == logging.WARNING for record in caplog.records)


class TestAppMessageAutoLinksDisabled:
    """Tests that `auto_links` is disabled to prevent hover flicker."""


_WEBBROWSER_OPEN = "deepagents_code.tui.widgets._links.webbrowser.open"


class TestAppMessageOnClickOpensLink:
    """Tests for `AppMessage.on_click` opening style-embedded hyperlinks."""

    def test_click_with_browser_error_is_graceful(self) -> None:
        """Browser failure should not crash the widget."""
        msg = AppMessage("test")
        event = MagicMock()
        event.style = Style(link="https://example.com")

        with patch(_WEBBROWSER_OPEN, side_effect=OSError("no display")):
            msg.on_click(event)  # should not raise

        event.stop.assert_not_called()

    def test_click_on_suspicious_url_is_blocked(self) -> None:
        """Suspicious Unicode URL should not be opened."""
        msg = AppMessage("test")
        event = MagicMock()
        event.style = Style(link="https://аpple.com")

        with patch(_WEBBROWSER_OPEN) as mock_open:
            msg.on_click(event)

        mock_open.assert_not_called()
        event.stop.assert_not_called()


class _AppMessageApp(App[None]):
    """Minimal app that mounts an `AppMessage` for runtime pointer tests."""

    def compose(self) -> ComposeResult:
        yield AppMessage("Resumed thread: tid-1", id="app-msg")


class TestAppMessagePointer:
    """Tests for pointer shapes over app-message content."""

    @staticmethod
    def _move_event(
        *, link: str | None = None, meta: dict | None = None
    ) -> SimpleNamespace:
        """Build a minimal mouse-move-like event exposing the hovered style."""
        return SimpleNamespace(style=SimpleNamespace(link=link, meta=meta or {}))

    async def test_hovering_link_sets_pointer_cursor(self) -> None:
        """An OSC 8 `Style(link=...)` span switches the pointer to pointer."""
        async with _AppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)

            msg.on_mouse_move(self._move_event(link="https://example.com"))  # ty: ignore

            assert msg.styles.pointer == "pointer"

    async def test_hovering_text_sets_text_pointer(self) -> None:
        """A cell carrying Textual's selection offset uses the text pointer."""
        async with _AppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)

            msg.on_mouse_move(self._move_event(meta={"offset": (0, 0)}))  # ty: ignore

            assert msg.styles.pointer == "text"

    async def test_hovering_blank_space_sets_default_pointer(self) -> None:
        """A cell without rendered text uses the default pointer."""
        async with _AppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)

            msg.on_mouse_move(self._move_event())  # ty: ignore

            assert msg.styles.pointer == "default"

    async def test_leave_resets_pointer(self) -> None:
        """Leaving the message resets the pointer after a link hover."""
        async with _AppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)
            msg.on_mouse_move(self._move_event(link="https://example.com"))  # ty: ignore

            msg.on_leave()

            assert msg.styles.pointer == "default"

    async def test_link_then_text_resets_pointer_without_leaving(self) -> None:
        """Moving off a link onto plain text resets the pointer without leaving.

        `on_leave` cannot cover this: the mouse stays inside the widget, so only
        the handler's non-link branch clears the inline `pointer` set by the
        previous move. Without it the hand cursor sticks over non-link text.
        """
        async with _AppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)
            msg.on_mouse_move(self._move_event(link="https://example.com"))  # ty: ignore
            assert msg.styles.pointer == "pointer"

            msg.on_mouse_move(self._move_event(meta={"offset": (0, 0)}))  # ty: ignore

            assert msg.styles.pointer == "text"


class _LinkedAppMessageApp(App[None]):
    """Mounts an `AppMessage` whose thread ID is a real OSC 8 link span."""

    PREFIX = "Resumed thread: "
    URL = "https://smith.langchain.com/o/org/projects/p/proj/t/tid-123"

    def compose(self) -> ComposeResult:
        from textual.content import Content
        from textual.style import Style as TStyle

        note = TStyle(dim=True, italic=True)
        yield AppMessage(
            Content.assemble(
                (self.PREFIX, note),
                ("tid-123", TStyle(dim=True, italic=True, link=self.URL)),
            ),
            id="app-msg",
        )


class TestAppMessagePointerEventDelivery:
    """Pins that Textual actually delivers hover events to `AppMessage`.

    Every other pointer test in this repo calls `on_mouse_move` directly with a
    stand-in event, which cannot catch Textual routing `MouseMove` elsewhere or
    leaving `event.style` unpopulated at the hovered offset. This drives a real
    `pilot.hover` instead, so the delivery assumption the whole family of
    pointer handlers shares is verified in one place.
    """

    async def test_hover_over_real_link_span_toggles_pointer(self) -> None:
        """Hovering a real link span sets the pointer and moving off resets it."""
        async with _LinkedAppMessageApp().run_test() as pilot:
            msg = pilot.app.query_one("#app-msg", AppMessage)
            # `AppMessage` pads by 1 column, so content offset N sits at N + 1.
            link_x = len(_LinkedAppMessageApp.PREFIX) + 1
            prefix_x = 1

            await pilot.hover("#app-msg", offset=(prefix_x, 0))
            assert msg.styles.pointer == "text"

            await pilot.hover("#app-msg", offset=(link_x, 0))
            assert msg.styles.pointer == "pointer"

            await pilot.hover("#app-msg", offset=(prefix_x, 0))
            assert msg.styles.pointer == "text"

            # Past the end of the rendered line the widget is blank, so the
            # I-beam must not follow the mouse across the rest of the row.
            blank_x = len(_LinkedAppMessageApp.PREFIX) + len("tid-123") + 2
            await pilot.hover("#app-msg", offset=(blank_x, 0))
            assert msg.styles.pointer == "default"


def _pointer_probe_app(widget: Static) -> App[None]:
    """Wrap a message widget in a bare app so its hover shapes can be probed.

    Args:
        widget: The message widget to mount, which is given the id `msg`.

    Returns:
        An app mounting only that widget.
    """
    widget.id = "msg"

    class _ProbeApp(App[None]):
        def compose(self) -> ComposeResult:
            yield widget

    return _ProbeApp()


class TestMessageWidgetsDropTextPointerOverBlankSpace:
    """Every message widget resolves its pointer per cell, not per widget.

    These widgets used to declare `pointer: text` in CSS, which Textual applies
    across a widget's whole rectangle — so a short line showed an I-beam over
    the empty remainder of its row. One real hover on either side of the text
    covers each widget; the offsets account for the differing border and
    padding declared in each widget's own `DEFAULT_CSS`.
    """

    @pytest.mark.parametrize(
        ("widget", "text_offset", "blank_offset"),
        [
            # `UserMessage` pads vertically, so its body sits on row 1.
            pytest.param(UserMessage("hi"), (2, 1), (10, 1), id="user"),
            pytest.param(QueuedUserMessage("hi"), (2, 0), (10, 0), id="queued"),
            # `ErrorMessage` pads vertically, so its body sits on row 1.
            pytest.param(ErrorMessage("hi"), (2, 1), (15, 1), id="error"),
            pytest.param(
                DiffMessage("--- a\n+++ b\n+hi\n", "f.py"),
                (2, 0),
                (16, 0),
                id="diff",
            ),
            pytest.param(AppMessage("hi"), (1, 0), (10, 0), id="app"),
            pytest.param(
                SummarizationMessage("hi"), (2, 0), (10, 0), id="summarization"
            ),
        ],
    )
    async def test_text_pointer_stops_at_end_of_rendered_text(
        self,
        widget: Static,
        text_offset: tuple[int, int],
        blank_offset: tuple[int, int],
    ) -> None:
        """Rendered cells get the I-beam; the blank rest of the row does not."""
        async with _pointer_probe_app(widget).run_test(size=(40, 24)) as pilot:
            msg = pilot.app.query_one("#msg", Static)

            await pilot.hover("#msg", offset=text_offset)
            assert msg.styles.pointer == "text"

            await pilot.hover("#msg", offset=blank_offset)
            assert msg.styles.pointer == "default"


class TestMountMessageIdSync:
    """Tests for widget id sync in `_mount_message`."""


class TestGenericPreviewTruncation:
    """Tests for generic MCP tool preview truncation fallback."""

    def _make_msg(self, tool_name: str = "mcp_custom_tool") -> ToolCallMessage:
        """Create a ToolCallMessage with the given tool name."""
        return ToolCallMessage(tool_name, {})


class TestStripFrontmatter:
    """Test _strip_frontmatter helper."""


class TestSkillMessageAppearance:
    """Skill invocation rows align their slash marker with the transcript edge."""


class TestSkillMessageMarkupSafety:
    """Test SkillMessage handles content with brackets safely."""

    @pytest.mark.parametrize("content", MARKUP_INJECTION_CASES)
    def test_skill_message_no_markup_error(self, content: str) -> None:
        """SkillMessage should not raise on bracket content."""
        msg = SkillMessage(
            skill_name="test",
            description=content,
            body=content,
            args=content,
        )
        # Construction should not raise; compose() needs a running app
        # (Markdown widget) so we verify fields instead.
        assert msg._description == content
        assert msg._args == content


class TestSkillMessageSetInstructions:
    """A live row shows instructions that stream in after it mounts."""

    async def test_mounted_row_shows_description_and_body(self) -> None:
        class _App(App[None]):
            def compose(self) -> ComposeResult:
                yield SkillMessage(skill_name="review", args="this patch")

        async with _App().run_test() as pilot:
            msg = pilot.app.query_one(SkillMessage)
            msg.set_instructions("Review code", "Check the tests.")
            await pilot.pause()

            [description] = msg.query(".skill-description")
            assert "Review code" in str(cast("Static", description).render())
            assert msg._expanded is True


class TestStripSuccessExitLine:
    """Test _strip_success_exit_line helper."""


class TestUserMessageAppearance:
    """User prompts remain visually distinct from transcript output."""


class TestUserMessageCancelled:
    """`set_cancelled` dims a prompt whose turn was interrupted."""

    async def test_set_cancelled_adds_dim_class(self) -> None:
        """`set_cancelled` adds the `-cancelled` class that dims the prompt."""

        class _Harness(App[None]):
            def compose(self) -> ComposeResult:
                yield UserMessage("hello")

        app = _Harness()
        async with app.run_test() as pilot:
            msg = app.query_one(UserMessage)
            assert not msg.has_class("-cancelled")
            msg.set_cancelled()
            await pilot.pause()
            assert msg.has_class("-cancelled")


def _calls(*names: str) -> list[tuple[str, dict]]:
    """Build argument-less calls, where every call counts for itself.

    With no argument naming a target, nothing can be judged a repeat, so these
    exercise phrasing and category aggregation without target collapsing. See
    `TestSummaryTargetCounting` for the target-aware behavior.
    """
    return [(name, {}) for name in names]


class TestSummarizeToolGroup:
    """Tests for the tool-group summary phrasing."""


class TestSummaryTargetCounting:
    """The lead noun counts distinct targets, not calls."""

    @pytest.mark.parametrize(
        ("calls", "expected"),
        [
            # The bug this guards: one file read twice is one file.
            (
                [
                    ("read_file", {"file_path": "a.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 1 file",
            ),
            # Distinct paths are distinct work.
            (
                [
                    ("read_file", {"file_path": "a.py"}),
                    ("read_file", {"file_path": "b.py"}),
                ],
                "Read 2 files",
            ),
            # Lexically equal paths collapse; `normpath` needs no filesystem.
            (
                [
                    ("read_file", {"file_path": "./a.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 1 file",
            ),
            (
                [
                    ("read_file", {"file_path": "d//a.py"}),
                    ("read_file", {"file_path": "d/a.py"}),
                ],
                "Read 1 file",
            ),
            # The middleware anchors relative paths at the virtual root.
            (
                [
                    ("read_file", {"file_path": "a.py"}),
                    ("read_file", {"file_path": "/a.py"}),
                ],
                "Read 1 file",
            ),
            # Different canonical paths remain distinct.
            (
                [
                    ("read_file", {"file_path": "a.py"}),
                    ("read_file", {"file_path": "/repo/a.py"}),
                ],
                "Read 2 files",
            ),
            # Same path, different category: reading then editing is two acts.
            (
                [
                    ("read_file", {"file_path": "a.py"}),
                    ("edit_file", {"file_path": "a.py"}),
                ],
                "Read 1 file, edited 1 file",
            ),
            # `path` is accepted as a fallback spelling, mirroring the tolerance
            # `_filtered_args` already shows for either key.
            (
                [("read_file", {"path": "a.py"}), ("read_file", {"file_path": "a.py"})],
                "Read 1 file",
            ),
            # `file_path` wins when a call carries both spellings.
            (
                [
                    ("read_file", {"file_path": "a.py", "path": "b.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 1 file",
            ),
            # The fallback keeps scanning past a `file_path` that is present but
            # unusable, which is the backend shape the fallback list exists for.
            # Stopping at the first key that appears would silently disable it.
            (
                [
                    ("read_file", {"file_path": "", "path": "a.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 1 file",
            ),
            (
                [
                    ("read_file", {"file_path": None, "path": "a.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 1 file",
            ),
            # A trailing slash is not a distinct file. This is a collapse, the
            # direction that must never be wrong, so it is pinned explicitly.
            (
                [
                    ("read_file", {"file_path": "d/a.py/"}),
                    ("read_file", {"file_path": "d/a.py"}),
                ],
                "Read 1 file",
            ),
            (
                [
                    ("read_file", {"file_path": "d/./a.py"}),
                    ("read_file", {"file_path": "d/a.py"}),
                ],
                "Read 1 file",
            ),
            # URLs collapse on exact match.
            (
                [
                    ("fetch_url", {"url": "http://x/y"}),
                    ("fetch_url", {"url": "http://x/y"}),
                ],
                "Fetched 1 URL (2 calls)",
            ),
            # A URL is compared exactly, never with path rules: a server can
            # answer each of these differently, so collapsing would undercount.
            (
                [
                    ("fetch_url", {"url": "http://x/a//b"}),
                    ("fetch_url", {"url": "http://x/a/b"}),
                ],
                "Fetched 2 URLs",
            ),
            (
                [
                    ("fetch_url", {"url": "http://x/a/"}),
                    ("fetch_url", {"url": "http://x/a"}),
                ],
                "Fetched 2 URLs",
            ),
            (
                [
                    ("fetch_url", {"url": "http://x/a/../b"}),
                    ("fetch_url", {"url": "http://x/b"}),
                ],
                "Fetched 2 URLs",
            ),
            # Attempt-counting categories never collapse: two runs of one
            # command are genuinely two runs.
            (
                [("execute", {"command": "ls"}), ("execute", {"command": "ls"})],
                "Ran 2 shell commands",
            ),
            (
                [("grep", {"pattern": "x"}), ("grep", {"pattern": "x"})],
                "Searched for 2 patterns",
            ),
            # A listing is a snapshot, not a durable object: a group spans a
            # whole step, so an intervening write can make the second listing of
            # one directory show something different.
            (
                [("ls", {"path": "/repo"}), ("ls", {"path": "/repo"})],
                "Listed 2 directories",
            ),
            # `web_search` phrases its own repeats, so it never collapses either.
            (
                [("web_search", {"query": "x"}), ("web_search", {"query": "x"})],
                "Searched the web 2 times",
            ),
            # A `..` segment disables normalization: resolving it lexically would
            # merge `d/../a.py` with `a.py`, which differ when `d` is a symlink.
            (
                [
                    ("read_file", {"file_path": "d/../a.py"}),
                    ("read_file", {"file_path": "a.py"}),
                ],
                "Read 2 files",
            ),
            # Every mutating category reports repeats, deletes included: a group
            # spans a step, so delete/write/delete is two real deletions.
            (
                [
                    ("delete", {"file_path": "a.py"}),
                    ("write_file", {"file_path": "a.py"}),
                    ("delete", {"file_path": "a.py"}),
                ],
                "Deleted 1 file (2 deletions), wrote 1 file",
            ),
            # Unidentifiable targets fail open: counting each merely restores the
            # old count, while collapsing would invent a repeat.
            ([("read_file", {}), ("read_file", {})], "Read 2 files"),
            (
                [("read_file", {"file_path": ""}), ("read_file", {"file_path": None})],
                "Read 2 files",
            ),
            # Empty is rejected before normalizing, which would turn it into "."
            # and collapse two unknown paths into one.
            (
                [("read_file", {"file_path": ""}), ("read_file", {"file_path": ""})],
                "Read 2 files",
            ),
            (
                [("read_file", {"file_path": ""}), ("read_file", {"file_path": "."})],
                "Read 2 files",
            ),
            # The middleware accepts backslashes as path separators.
            (
                [
                    ("read_file", {"file_path": "a\\b"}),
                    ("read_file", {"file_path": "a/b"}),
                ],
                "Read 1 file",
            ),
            (
                [("read_file", {"file_path": 42}), ("read_file", {"file_path": 42})],
                "Read 2 files",
            ),
        ],
    )
    def test_distinct_target_counting(
        self, calls: list[tuple[str, dict]], expected: str
    ) -> None:
        """Repeat targets collapse; distinct and unidentifiable ones do not."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        assert summarize_tool_group(calls) == expected

    def test_repeat_detection_is_scoped_per_category(self) -> None:
        """One category's targets never mask another's.

        The tally shares a single `seen` set, so identities must be namespaced by
        category. Without that, `b.py` is already seen from the read when the
        second edit arrives, and the edits collapse to "edited 1 file".
        """
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [
            ("read_file", {"file_path": "a.py"}),
            ("read_file", {"file_path": "b.py"}),
            ("edit_file", {"file_path": "b.py"}),
            ("edit_file", {"file_path": "a.py"}),
        ]
        assert summarize_tool_group(calls) == "Read 2 files, edited 2 files"

    @pytest.mark.parametrize(
        "path",
        [
            "a.py",
            "/a.py",
            r"a\b",
            "a/b",
            "d//a.py",
            "./a.py",
            "d/a.py/",
            "d/./a.py",
            "/repo/a.py",
            "//a/b",
            ".",
        ],
    )
    def test_path_normalization_matches_filesystem_middleware(self, path: str) -> None:
        r"""Summary identities use the canonical paths executed by file tools.

        Compared against `validate_path` itself rather than against hand-written
        expectations: the identity only has to be *the middleware's* canonical
        form, so pinning the two together is what catches drift. Two spellings
        the middleware resolves to one file must tally as one file, and only the
        middleware decides which spellings those are.
        """
        from deepagents.backends.utils import validate_path

        from deepagents_code.tui.widgets.messages import _normalize_path_target

        assert _normalize_path_target(path) == validate_path(path)

    @pytest.mark.parametrize(
        "path",
        [
            "d/../a.py",
            "~",
            "~/a.py",
            "C:/a.py",
            r"C:\a.py",
        ],
    )
    def test_paths_the_middleware_rejects_are_left_alone(self, path: str) -> None:
        """A path the middleware refuses is never canonicalized.

        Normalizing one would fold a call that could not have run into a valid
        target's tally. Each is returned verbatim precisely because there is no
        canonical form to agree with. The middleware rejects more than traversal
        — `~` and drive prefixes too — so every rejected form is covered here,
        not just the `..` case.
        """
        from deepagents.backends.utils import validate_path

        from deepagents_code.tui.widgets.messages import _normalize_path_target

        with pytest.raises(ValueError):  # noqa: PT011
            validate_path(path)
        assert _normalize_path_target(path) == path

    def test_rejected_path_does_not_collapse_into_its_valid_twin(self) -> None:
        """`~` and `/~` are two different reads, so the group must say two.

        Canonicalizing the rejected spelling would make both identities `/~` and
        undercount the group — the one error this summary must never make.
        """
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [
            ("read_file", {"file_path": "~"}),
            ("read_file", {"file_path": "/~"}),
        ]
        assert summarize_tool_group(calls) == "Read 2 files"

    def test_repeat_nouns_require_a_target_arg(self) -> None:
        """A repeat noun is dead unless its category also names a target.

        `calls` can only exceed `targets` for a category that has a target, so a
        noun added without one would silently never render.
        """
        from deepagents_code.tui.widgets.messages import (
            _REPEAT_COUNT_NOUNS,
            _TOOL_SUMMARY_TARGET_ARGS,
        )

        assert _REPEAT_COUNT_NOUNS.keys() <= _TOOL_SUMMARY_TARGET_ARGS.keys()

    def test_path_compared_categories_all_name_a_target(self) -> None:
        """Path normalization is unreachable for a category with no target arg."""
        from deepagents_code.tui.widgets.messages import (
            _PATH_TARGET_CATEGORIES,
            _TOOL_SUMMARY_TARGET_ARGS,
        )

        assert _TOOL_SUMMARY_TARGET_ARGS.keys() >= _PATH_TARGET_CATEGORIES

    def test_category_order_follows_first_call(self) -> None:
        """Collapsing a repeat does not disturb first-appearance ordering."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [
            ("execute", {"command": "ls"}),
            ("read_file", {"file_path": "a.py"}),
            ("read_file", {"file_path": "a.py"}),
        ]
        assert summarize_tool_group(calls) == "Ran 1 shell command, read 1 file"

    def test_repeated_read_reports_one_file_in_both_tenses(self) -> None:
        """The user-visible payoff: neither tense claims two files."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [
            ("read_file", {"file_path": "a.py"}),
            ("read_file", {"file_path": "a.py"}),
        ]
        assert summarize_tool_group(calls, tense="past") == "Read 1 file"
        assert summarize_tool_group(calls, tense="present") == "Reading 1 file"


class TestRepeatOperationCounts:
    """Mutations report repeat work on a target; reads collapse silently."""

    @pytest.mark.parametrize(
        ("calls", "expected"),
        [
            # A mutation is an event with its own diff, so three edits of one
            # file must not read as a single edit.
            (
                [("edit_file", {"file_path": "a.py"})] * 3,
                "Edited 1 file (3 edits)",
            ),
            # Both numbers survive when files and edits disagree.
            (
                [
                    ("edit_file", {"file_path": "a.py"}),
                    ("edit_file", {"file_path": "a.py"}),
                    ("edit_file", {"file_path": "b.py"}),
                ],
                "Edited 2 files (3 edits)",
            ),
            # No repeats, no parenthetical.
            (
                [
                    ("edit_file", {"file_path": "a.py"}),
                    ("edit_file", {"file_path": "b.py"}),
                ],
                "Edited 2 files",
            ),
            ([("edit_file", {"file_path": "a.py"})], "Edited 1 file"),
            (
                [("write_file", {"file_path": "a.py"})] * 2,
                "Wrote 1 file (2 writes)",
            ),
            # Reads repeat for pagination, where the count is noise.
            ([("read_file", {"file_path": "a.py"})] * 3, "Read 1 file"),
            # A repeated fetch of one URL is a deliberate re-request, so the
            # call count stays visible.
            ([("fetch_url", {"url": "http://x"})] * 2, "Fetched 1 URL (2 calls)"),
        ],
    )
    def test_repeat_counts(self, calls: list[tuple[str, dict]], expected: str) -> None:
        """Only mutating categories append the operation count."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        assert summarize_tool_group(calls) == expected

    def test_present_tense_keeps_the_parenthetical(self) -> None:
        """An in-flight burst of edits reports both numbers too."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [("edit_file", {"file_path": "a.py"})] * 2
        assert (
            summarize_tool_group(calls, tense="present") == "Editing 1 file (2 edits)"
        )

    def test_parenthetical_lowercases_in_trailing_position(self) -> None:
        """The segment still joins correctly when it is not the lead."""
        from deepagents_code.tui.widgets.messages import summarize_tool_group

        calls = [
            ("execute", {"command": "ls"}),
            ("edit_file", {"file_path": "a.py"}),
            ("edit_file", {"file_path": "a.py"}),
        ]
        assert (
            summarize_tool_group(calls)
            == "Ran 1 shell command, edited 1 file (2 edits)"
        )


class _ToolGroupApp(App[None]):
    """Minimal app mounting two completed tools plus a group summary."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        t1 = ToolCallMessage("read_file", {"file_path": "a.py"})
        t1.id = "t1"
        t2 = ToolCallMessage("execute", {"command": "ls"})
        t2.id = "t2"
        summary = ToolGroupSummary(tools=[t1, t2], collapsible=[t1, t2])
        summary.id = "summary"
        yield summary
        yield t1
        yield t2


class TestToolGroupSummary:
    """Runtime collapse/expand behavior for the group summary widget."""

    async def test_repeated_read_of_one_file_counts_once(self) -> None:
        """A file read twice renders as one file, not two."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        class _RepeatReadApp(App[None]):
            def compose(self) -> ComposeResult:
                t1 = ToolCallMessage("read_file", {"file_path": "a.py"})
                t1.id = "t1"
                t2 = ToolCallMessage("read_file", {"file_path": "a.py"})
                t2.id = "t2"
                summary = ToolGroupSummary(tools=[t1, t2], collapsible=[t1, t2])
                summary.id = "summary"
                yield summary
                yield t1
                yield t2

        async with _RepeatReadApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Read 1 file" in rendered.plain
            assert "2 files" not in rendered.plain


class TestSummarizeToolGroupPresentTense:
    """Present-tense phrasing used while a step's tools are still running."""


class TestSummarizeLiveToolGroup:
    """Mixed past/present phrasing for an in-flight step's tool calls."""

    def test_completed_and_pending_mixed_tense(self) -> None:
        """Finished calls read past tense; still-running calls read present."""
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        assert (
            summarize_live_tool_group(_calls("execute", "execute"), _calls("task"))
            == "Ran 2 shell commands, running 1 agent"
        )

    def test_only_pending_is_present_tense(self) -> None:
        """With nothing finished yet the line is purely present tense."""
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        assert (
            summarize_live_tool_group([], _calls("read_file", "read_file"))
            == "Reading 2 files"
        )

    def test_only_completed_is_past_tense(self) -> None:
        """With nothing left running the line is purely past tense."""
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        assert summarize_live_tool_group(_calls("execute"), []) == "Ran 1 shell command"

    def test_empty_returns_blank(self) -> None:
        """No members at all yields an empty string, not a fallback phrase."""
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        assert summarize_live_tool_group([], []) == ""

    def test_one_target_across_the_split_counts_in_both_halves(self) -> None:
        """A file whose second read is still running stays visible as reading.

        The two halves are tallied independently on purpose: collapsing across
        the split would drop the file from the present-tense half and the line
        would stop reporting the step as reading at all.
        """
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        one_read = [("read_file", {"file_path": "a.py"})]
        assert (
            summarize_live_tool_group(one_read, one_read)
            == "Read 1 file, reading 1 file"
        )

    def test_repeats_within_a_half_still_collapse(self) -> None:
        """Independent tallies do not disable collapsing inside either half."""
        from deepagents_code.tui.widgets.messages import summarize_live_tool_group

        two_edits = [("edit_file", {"file_path": "a.py"})] * 2
        assert (
            summarize_live_tool_group(two_edits, two_edits)
            == "Edited 1 file (2 edits), editing 1 file (2 edits)"
        )


class _LiveToolGroupApp(App[None]):
    """Minimal app with an empty live group and two tools to add to it."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        summary = ToolGroupSummary(live=True)
        summary.id = "summary"
        t1 = ToolCallMessage("execute", {"command": "ls"})
        t1.id = "t1"
        t2 = ToolCallMessage("read_file", {"file_path": "a.py"})
        t2.id = "t2"
        yield summary
        yield t1
        yield t2


class _LiveToolGroupSameCategoryApp(App[None]):
    """Live group with two tools of the same category (both shell commands)."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        summary = ToolGroupSummary(live=True)
        summary.id = "summary"
        t1 = ToolCallMessage("execute", {"command": "ls"})
        t1.id = "t1"
        t2 = ToolCallMessage("execute", {"command": "pwd"})
        t2.id = "t2"
        yield summary
        yield t1
        yield t2


class _LiveToolGroupOnePathApp(App[None]):
    """Live group whose two reads name the same file."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        summary = ToolGroupSummary(live=True)
        summary.id = "summary"
        t1 = ToolCallMessage("read_file", {"file_path": "a.py"})
        t1.id = "t1"
        t2 = ToolCallMessage("read_file", {"file_path": "a.py"})
        t2.id = "t2"
        yield summary
        yield t1
        yield t2


class _LiveToolGroupTwoEditsApp(App[None]):
    """Live group whose two edits name the same file."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        summary = ToolGroupSummary(live=True)
        summary.id = "summary"
        t1 = ToolCallMessage("edit_file", {"file_path": "a.py"})
        t1.id = "t1"
        t2 = ToolCallMessage("edit_file", {"file_path": "a.py"})
        t2.id = "t2"
        yield summary
        yield t1
        yield t2


class TestToolGroupProgressDelay:
    @pytest.mark.parametrize("tool_name", ["grep", "glob", "web_search", "read_file"])
    async def test_progress_waits_but_completed_work_appears_immediately(
        self, monkeypatch: pytest.MonkeyPatch, tool_name: str
    ) -> None:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        clock = MagicMock(return_value=100.0)
        monkeypatch.setattr("deepagents_code.tui.widgets.messages.monotonic", clock)
        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            fast = ToolCallMessage(tool_name, {"pattern": "fast"})
            slow = ToolCallMessage(tool_name, {"pattern": "slow"})
            await pilot.app.mount(fast, slow)
            summary.add_member(fast)
            summary.add_member(slow)
            assert not summary.display

            fast.set_success("done")
            clock.return_value = 101.9
            summary._tick()
            assert summary.display
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "ing " not in rendered.plain
            completed_text = rendered.plain

            clock.return_value = 102.0
            summary._tick()
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "ing " in rendered.plain
            assert completed_text[2:] in rendered.plain

            slow.set_success("done")
            summary.close()
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "ing " not in rendered.plain

    async def test_fast_group_never_shows_progress(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        monkeypatch.setattr(
            "deepagents_code.tui.widgets.messages.monotonic", lambda: 100.0
        )
        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            tool = pilot.app.query_one("#t1", ToolCallMessage)
            summary.add_member(tool)
            assert not summary.display
            tool.set_success("done")
            summary.close()
            assert summary.display
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Ran 1 shell command" in rendered.plain
            assert "Running" not in rendered.plain


class TestLiveToolGroupSummary:
    """Eager/live group: collapsed from the start, running -> ran transition."""

    @pytest.fixture(autouse=True)
    def immediate_progress(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            "deepagents_code.tui.widgets.messages.ToolGroupSummary._PROGRESS_REVEAL_DELAY_SECONDS",
            0.0,
        )

    async def test_live_line_reads_targets_not_just_names(self) -> None:
        """The live path collapses repeats, and re-renders when one finishes.

        Without args reaching the live render path both reads would count as two
        files; without the target in the cache key the line would keep the stale
        text once the first read finished.
        """
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupOnePathApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            first = pilot.app.query_one("#t1", ToolCallMessage)

            summary.add_member(first)
            summary.add_member(pilot.app.query_one("#t2", ToolCallMessage))
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Reading 1 file" in rendered.plain
            assert "2 files" not in rendered.plain

            # One read finishes: the line must rebuild, counting the file in both
            # halves so the step still reads as reading.
            first.set_success("done")
            summary._render_line()
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Read 1 file, reading 1 file" in rendered.plain

    async def test_live_line_keeps_completed_in_past_tense(self) -> None:
        """Finished tools stay on the live line in past tense while others run."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            done = pilot.app.query_one("#t1", ToolCallMessage)  # execute
            running = pilot.app.query_one("#t2", ToolCallMessage)  # read_file

            summary.add_member(done)
            summary.add_member(running)
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Running 1 shell command, reading 1 file" in rendered.plain

            # The shell command finishes but the read is still in flight: the
            # completed command flips to past tense yet stays visible so the
            # work already done in the step isn't lost.
            done.set_success("done")
            summary._render_line()
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Ran 1 shell command, reading 1 file" in rendered.plain

    async def test_live_line_decrements_same_category_count(self) -> None:
        """One of two shell commands finishing splits the line by tense."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupSameCategoryApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            done = pilot.app.query_one("#t1", ToolCallMessage)
            running = pilot.app.query_one("#t2", ToolCallMessage)

            summary.add_member(done)
            summary.add_member(running)
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Running 2 shell commands" in rendered.plain

            # One command finishes; the surviving pending tuple shrinks from
            # ("execute", "execute") to ("execute",), which must invalidate the
            # cached line even though the category (and membership) is unchanged.
            # The finished command is now reported in the past tense.
            done.set_success("done")
            summary._render_line()
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Ran 1 shell command, running 1 shell command" in rendered.plain
            assert "2 shell commands" not in rendered.plain

    async def test_pending_member_is_revealed_for_approval(self) -> None:
        """Only unfinished calls leave the collapsed group before approval."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            completed = pilot.app.query_one("#t1", ToolCallMessage)
            pending = pilot.app.query_one("#t2", ToolCallMessage)

            summary.add_member(completed)
            summary.add_member(pending)
            completed.set_success("done")
            summary.reveal_pending()
            await pilot.pause()

            assert completed.display is False
            assert completed.has_class("-grouped")
            assert pending.display is True
            assert not pending.has_class("-grouped")
            assert summary._tools == [completed]
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Ran 1 shell command" in rendered.plain

    async def test_suppressed_pending_member_stays_hidden(self) -> None:
        """A command mirrored in the approval menu is detached without duplication."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            pending = pilot.app.query_one("#t1", ToolCallMessage)

            summary.add_member(pending)
            pending.set_awaiting_approval()
            summary.reveal_pending()
            await pilot.pause()

            assert pending.display is False
            assert not pending.has_class("-grouped")
            assert not summary.is_attached

            pending.clear_awaiting_approval()
            assert pending.display is True

    async def test_evicting_a_failed_edit_shrinks_the_repeat_count(self) -> None:
        """An edit that errored is not counted among the edits that landed.

        The repeat parenthetical asserts work reached the tree, so it has to
        shrink with the group: two edits of one file where one fails must close
        as "Edited 1 file", never "Edited 1 file (2 edits)".

        Both edits are settled and rendered first so the past-tense line is
        cached as "(2 edits)" before the failure arrives — a late terminal
        result is exactly the case `close` exists for. That ordering is what
        makes the cache reset in `_evict_unfoldable` load-bearing rather than
        defensive, so the assertion fails if the reset is dropped.
        """
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupTwoEditsApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            t1 = pilot.app.query_one("#t1", ToolCallMessage)
            t2 = pilot.app.query_one("#t2", ToolCallMessage)

            summary.add_member(t1)
            summary.add_member(t2)
            t1.set_success("ok")
            t2.set_success("ok")
            summary._render_line()
            cached = summary.render()
            assert isinstance(cached, Content)
            assert "(2 edits)" in cached.plain

            t1.set_error("boom")
            summary.close()
            await pilot.pause()

            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Edited 1 file" in rendered.plain
            assert "2 edits" not in rendered.plain

    async def test_close_waits_for_pending_member_terminal_status(self) -> None:
        """A stream boundary must not report a still-pending tool as having run."""
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            shell = pilot.app.query_one("#t1", ToolCallMessage)
            read = pilot.app.query_one("#t2", ToolCallMessage)

            summary.add_member(shell)
            summary.add_member(read)
            summary.close()

            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Running 1 shell command, reading 1 file" in rendered.plain
            assert summary._finalized is False

            shell.set_error("authorization classifier unavailable")
            read.set_success("ok")
            summary._tick()
            await pilot.pause()

            assert summary._finalized is True
            assert shell.display is True
            assert not shell.has_class("-grouped")
            assert read.display is False
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Read 1 file" in rendered.plain
            assert "shell command" not in rendered.plain

    async def test_skipped_member_is_evicted_and_uncounted_on_close(self) -> None:
        """A skipped tool stays visible and is left out of the summary count.

        Regression: `skipped` once fell through `is_success`/`is_failed`/
        `is_pending`, so a skipped tool stayed folded and inflated the count
        (e.g. "Ran 1 shell command" for a command that never executed).
        """
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        async with _LiveToolGroupApp().run_test() as pilot:
            summary = pilot.app.query_one("#summary", ToolGroupSummary)
            t1 = pilot.app.query_one("#t1", ToolCallMessage)  # execute
            t2 = pilot.app.query_one("#t2", ToolCallMessage)  # read_file

            summary.add_member(t1)
            summary.add_member(t2)
            t1.set_skipped()
            t2.set_success("ok")
            summary.close()
            await pilot.pause()

            # The skipped tool is un-folded and no longer part of the group.
            assert t1.display is True
            assert not t1.has_class("-grouped")
            assert t2.display is False
            rendered = summary.render()
            assert isinstance(rendered, Content)
            assert "Read 1 file" in rendered.plain
            # The skipped execute must not be summarized as if it had run.
            assert "shell command" not in rendered.plain


class TestUserMessageTruncation:
    """Test head+tail truncation of very long user messages at render time."""

    def test_will_truncate_boundary(self) -> None:
        """`will_truncate` is false at the threshold and true above it."""
        assert UserMessage.will_truncate("C" * 10_000) is False
        assert UserMessage.will_truncate("C" * 10_001) is True

    def test_collapsed_render_includes_expand_hint(self) -> None:
        """Collapsed long messages show a clickable expand affordance."""
        content = _render_content(UserMessage("A" * 12_000))
        plain = content.plain
        assert plain.startswith("> ")
        assert "show full message" in plain
        assert "click or Ctrl+O" in plain
        # Head and tail are both preserved verbatim around the elision.
        assert plain[2:].startswith("A" * 2500)
        assert plain.endswith("A" * 2500)
        # ...and nothing beyond them is shown.
        assert plain.count("A") == 5000

        # Click meta is on the affordance span only
        def _has_toggle_click(style: object) -> bool:
            meta = getattr(style, "meta", None)
            return isinstance(meta, dict) and meta.get("@click") == "toggle_expand"

        assert any(_has_toggle_click(span.style) for span in content.spans)

    def test_collapsed_hint_action_exists_on_widget(self) -> None:
        """The `@click` meta names a real action method.

        Guards the rename path: the meta is a string, so renaming
        `action_toggle_expand` would otherwise leave the click silently dead.
        """
        msg = UserMessage("A" * 12_000)
        content = _render_content(msg)
        actions: set[str] = set()
        for span in content.spans:
            style = span.style
            if isinstance(style, str):
                continue
            if "@click" in style.meta:
                actions.add(style.meta["@click"])
        assert actions
        for action in actions:
            assert callable(getattr(msg, f"action_{action}", None))

    def test_collapsed_hint_reports_characters_for_single_line_body(self) -> None:
        """A single-line paste reports hidden characters, never "+0 lines"."""
        plain = _render_content(UserMessage("x" * 12_000)).plain
        assert "+0 lines" not in plain
        assert "+7,000 characters" in plain

    def test_collapsed_hint_reports_lines_for_multiline_body(self) -> None:
        """A body with hidden newlines reports the line count."""
        text = "H" * 6000 + "\n" * 50 + "T" * 6000
        plain = _render_content(UserMessage(text)).plain
        assert "+50 lines" in plain
        assert "characters" not in plain

    async def test_click_on_hint_expands_message(self) -> None:
        """Clicking the affordance row actually toggles expansion."""
        from textual.geometry import Offset

        msg = UserMessage("A" * 12_000)

        class _TestApp(App[None]):
            def compose(self) -> ComposeResult:
                yield msg

        app = _TestApp()
        # Wide and tall enough that the 2500-char head, the affordance, and the
        # tail all fit on screen — `pilot.click` refuses off-screen targets.
        async with app.run_test(size=(200, 50)) as pilot:
            await pilot.pause()
            # Locate the affordance in the wrapped content rather than computing
            # it from the body length, which depends on terminal width. Pilot
            # offsets include the widget's padding, while render_line rows do not.
            hint_row = next(
                y
                for y in range(msg.size.height)
                if "show full message" in msg.render_line(y).text
            )
            click_row = hint_row + msg.styles.padding.top
            await pilot.click(UserMessage, offset=Offset(4, click_row))
            await pilot.pause()
            assert msg._expanded is True

    async def test_expand_hint_is_not_styled_as_a_link(self) -> None:
        """The affordance stays dim italic despite carrying `@click` meta.

        Textual adds `link_style` to any span whose meta has `@click`, which by
        default underlines it, drops `dim`, and turns it bold on an accent block
        when hovered. `UserMessage.DEFAULT_CSS` neutralizes that; without those
        rules the hint stops matching every other hint in this module.
        """
        msg = UserMessage("A" * 12_000)

        class _TestApp(App[None]):
            def compose(self) -> ComposeResult:
                yield msg

        app = _TestApp()
        async with app.run_test(size=(200, 50)) as pilot:
            await pilot.pause()
            row = next(
                y
                for y in range(msg.size.height)
                if "show full message" in msg.render_line(y).text
            )
            styles = [
                seg.style
                for seg in msg.render_line(row)
                if "show full message" in seg.text and seg.style is not None
            ]
            assert styles
            for style in styles:
                assert style.dim is True
                assert style.italic is True
                assert not style.underline
                assert not style.bold

    def test_expanded_render_includes_full_body_and_collapse_hint(self) -> None:
        """Toggling expansion shows the full body plus a collapse hint."""
        msg = UserMessage("B" * 12_000)
        msg.toggle_expanded()
        content = _render_content(msg)
        plain = content.plain
        assert "B" * 12_000 in plain
        assert "click or Ctrl+O to collapse" in plain
        assert "show full message" not in plain

    def test_toggle_round_trips_back_to_collapsed(self) -> None:
        """Expanding then collapsing restores the original collapsed render."""
        msg = UserMessage("A" * 12_000)
        collapsed = _render_content(msg).plain
        msg.toggle_expanded()
        msg.toggle_expanded()
        assert msg._expanded is False
        assert _render_content(msg).plain == collapsed

    async def test_selection_on_expanded_message_excludes_hint(self) -> None:
        """Select-all on an expanded message copies the body without the hint."""
        from textual.geometry import Offset
        from textual.selection import Selection

        big = "X" * 12_000
        msg = UserMessage(big)

        class _TestApp(App[None]):
            def compose(self) -> ComposeResult:
                yield msg

        app = _TestApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            msg.toggle_expanded()
            await pilot.pause()
            result = msg.get_selection(Selection(Offset(2, 0), None))
            assert result is not None
            text, _ending = result
            assert text == big
            assert "Ctrl+O" not in text

    def test_toggle_is_noop_for_short_messages(self) -> None:
        """Short messages are not expandable."""
        msg = UserMessage("short")
        assert msg.has_expandable_body is False
        msg.toggle_expanded()
        assert msg._expanded is False

    def test_has_expandable_body_accounts_for_mode_prefix(self) -> None:
        """The threshold applies to the body, after any mode trigger is stripped."""
        # With detection on, the leading "/" is a prefix glyph, not body text,
        # so the body lands exactly on the threshold and stays inline.
        assert UserMessage("/" + "x" * 10_000).has_expandable_body is False
        assert UserMessage("/" + "x" * 10_001).has_expandable_body is True
        # With detection off the slash is literal body text and counts.
        assert (
            UserMessage("/" + "x" * 10_000, detect_mode=False).has_expandable_body
            is True
        )


class _ReasoningApp(App[None]):
    def compose(self) -> ComposeResult:
        yield ReasoningMessage(id="reasoning")


async def test_reasoning_message_renders_streamed_markdown() -> None:
    app = _ReasoningApp()

    async with app.run_test() as pilot:
        message = app.query_one("#reasoning", ReasoningMessage)
        body = message.query_one("#reasoning-body", FinalMarkdown)
        await message.append_content("### Checklist\n\n- **Required**")
        await pilot.pause()
        assert body.display is True
        assert "Checklist" in body.selectable_text
        assert "**Required**" not in body.selectable_text
        assert "Required" in body.selectable_text

        await message.append_content("\n- Run `--dry-run` [bold]first[/bold]")
        await message.stop_stream()
        await pilot.pause()
        assert body.display is False

        await pilot.click("#reasoning-hint")
        await pilot.pause()
        assert body.display is True
        assert "Run --dry-run [bold]first[/bold]" in body.selectable_text
        assert "`--dry-run`" not in body.selectable_text


async def test_reasoning_keeps_tag_like_text_during_and_after_streaming() -> None:
    app = _ReasoningApp()
    source = "Use **Vec<String>**.\n\n<example>\nKeep this text.\n</example>"

    async with app.run_test() as pilot:
        message = app.query_one("#reasoning", ReasoningMessage)
        body = message.query_one("#reasoning-body", FinalMarkdown)
        await message.append_content(source)
        await pilot.pause()
        for text in ("Use Vec<String>.", "<example> Keep this text. </example>"):
            assert text in body.selectable_text

        await message.stop_stream()
        await pilot.pause()
        await pilot.click("#reasoning-hint")
        await pilot.pause()
        for text in ("Use Vec<String>.", "<example> Keep this text. </example>"):
            assert text in body.selectable_text


class _RecordingReasoningApp(App[None]):
    """Records `ExpansionChanged` messages posted by mounted reasoning rows."""

    def __init__(self, *, deferred_expanded: bool = True, content: str = "t") -> None:
        super().__init__()
        self.expansions: list[bool] = []
        self._deferred = deferred_expanded
        self._initial = content

    def compose(self) -> ComposeResult:
        widget = ReasoningMessage(self._initial, id="reasoning-events")
        widget._deferred_expanded = self._deferred
        yield widget

    def on_reasoning_message_expansion_changed(
        self,
        event: ReasoningMessage.ExpansionChanged,
    ) -> None:
        self.expansions.append(event.expanded)


@pytest.mark.parametrize("deferred_expanded", [True, False])
async def test_reasoning_mount_publishes_no_expansion_event(
    deferred_expanded: bool,
) -> None:
    """Mounting must not echo state the store already holds.

    The reactive's initialization watcher and the deferred restore both assign
    `_expanded`. Without seeding `_published_expanded` they publish anyway, so
    every restored row costs a redundant store write and a height re-measure.
    """
    app = _RecordingReasoningApp(deferred_expanded=deferred_expanded)

    async with app.run_test() as pilot:
        await pilot.pause()
        message = app.query_one("#reasoning-events", ReasoningMessage)
        assert message._expanded is deferred_expanded
        assert app.expansions == []

        message.toggle_expanded()
        await pilot.pause()

        assert app.expansions == [not deferred_expanded]


async def test_empty_reasoning_hides_its_hint_and_refuses_to_toggle() -> None:
    """A contentless row must not claim the expand affordance.

    It can reach the transcript when a stream dies before its first delta, and
    an unguarded row would advertise a toggle over nothing and swallow Ctrl+O
    for every older row behind it.
    """
    app = _RecordingReasoningApp(content="")

    async with app.run_test() as pilot:
        await pilot.pause()
        message = app.query_one("#reasoning-events", ReasoningMessage)
        assert message.has_content is False
        assert message.query_one("#reasoning-hint", Static).display is False

        message.toggle_expanded()
        await pilot.pause()

        assert message._expanded is True
        assert app.expansions == []

        await message.append_content("now there is text")
        await pilot.pause()

        assert message.has_content is True
        assert message.query_one("#reasoning-hint", Static).display is True


class _RubricResultApp(App[None]):
    """Minimal app mounting a rubric result."""

    def compose(self) -> ComposeResult:
        yield RubricResultMessage(
            "Acceptance criteria not yet satisfied",
            "Explanation\n" + "complete detail " * 200,
            id="rubric-result",
        )


class _DeferredExpandedRubricApp(App[None]):
    """Mounts a rubric result whose expansion was restored from virtualization."""

    def compose(self) -> ComposeResult:
        widget = RubricResultMessage(
            "Acceptance criteria not yet satisfied",
            "Explanation\ndetail",
            id="rubric-deferred",
        )
        widget._deferred_expanded = True
        yield widget


class _RecordingRubricApp(App[None]):
    """Records `ExpansionChanged` messages posted by a mounted rubric result."""

    def __init__(self) -> None:
        super().__init__()
        self.expansions: list[bool] = []

    def compose(self) -> ComposeResult:
        yield RubricResultMessage(
            "Acceptance criteria not yet satisfied",
            "Explanation\ndetail",
            id="rubric-events",
        )

    def on_rubric_result_message_expansion_changed(
        self,
        event: RubricResultMessage.ExpansionChanged,
    ) -> None:
        self.expansions.append(event.expanded)


class TestRubricResultMessage:
    """Grader details stay complete, collapsed, and scrollable."""


class _CaveatGroupApp(App[None]):
    """Live group holding two groupable write rows."""

    def compose(self) -> ComposeResult:
        from deepagents_code.tui.widgets.messages import ToolGroupSummary

        summary = ToolGroupSummary(live=True)
        summary.id = "summary"
        t1 = ToolCallMessage("write_file", {"file_path": "a.py"})
        t1.id = "t1"
        t2 = ToolCallMessage("write_file", {"file_path": "b.py"})
        t2.id = "t2"
        yield summary
        yield t1
        yield t2


class TestCaveatedRowsLeaveTheGroup:
    """A caveat is carried in the row, so folding the row hides the caveat.

    `write_file` and `delete` are groupable, and the collapsed summary is built
    from tool names and arguments, never from tool output. Without eviction,
    deleting a 5,000-line file whose contents could not be read renders as
    `▸ Wrote 1 file` — indistinguishable from the successful case.
    """

    async def test_a_caveat_survives_its_own_setter(self) -> None:
        """`set_success_with_caveat` delegates to `set_success`, which now clears.

        Ordering regression guard: clearing after the flag is set would make the
        pairing unsettable at all, silently disabling every caveat.
        """
        async with _CaveatGroupApp().run_test() as pilot:
            tool = pilot.app.query_one("#t1", ToolCallMessage)

            applied = tool.set_success_with_caveat("could not be shown", "Wrote file")

            assert applied is True
            assert tool.has_display_caveat is True
            assert tool._output.startswith("could not be shown")
