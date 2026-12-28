"""Unit tests for ChatInput widget and completion popup."""

from __future__ import annotations

import asyncio
import html
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from unittest.mock import AsyncMock, patch

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Static, TextArea
from textual.widgets.text_area import Selection

from deepagents_code._env_vars import DISABLE_MOUSE_CONTROLS
from deepagents_code.command_registry import ALWAYS_IMMEDIATE, HIDDEN_COMMANDS
from deepagents_code.input import MediaTracker
from deepagents_code.media_utils import create_multimodal_content
from deepagents_code.tui.widgets import (
    _paste_textarea as paste_textarea_module,
    autocomplete as autocomplete_module,
    chat_input as chat_input_module,
)
from deepagents_code.tui.widgets.chat_input import (
    _CHAT_INPUT_MANUAL_MAX_HEIGHT,
    _CHAT_INPUT_RESERVED_SCREEN_ROWS,
    ChatInput,
    ChatInputResizeHandle,
    ChatTextArea,
    CompletionOption,
    CompletionPopup,
)

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from textual.geometry import Region
    from textual.pilot import Pilot
    from textual.strip import Strip

    from deepagents_code.config_manifest import CursorStyle
    from deepagents_code.sessions import ThreadInfo


class TestCompletionOption:
    """Test CompletionOption widget."""

    def test_clicked_message_contains_index(self) -> None:
        """Clicked message should contain the option index."""
        message = CompletionOption.Clicked(index=2)
        assert message.index == 2


class TestCompletionPopup:
    """Test CompletionPopup widget."""

    def test_option_clicked_message_contains_index(self) -> None:
        """OptionClicked message should contain the clicked index."""
        message = CompletionPopup.OptionClicked(index=3)
        assert message.index == 3


class TestCompletionPopupIntegration:
    """Integration tests for CompletionPopup with Textual."""

    async def test_update_suggestions_shows_popup(self) -> None:
        """update_suggestions should show the popup when given suggestions."""

        class TestApp(App[None]):
            def compose(self) -> ComposeResult:
                yield CompletionPopup(id="popup")

        app = TestApp()
        async with app.run_test() as pilot:
            popup = app.query_one("#popup", CompletionPopup)

            # Initially hidden
            assert popup.styles.display == "none"

            # Update with suggestions
            popup.update_suggestions(
                [("/help", "Show help"), ("/clear", "Clear chat")],
                selected_index=0,
            )
            await pilot.pause()

            # Should be visible
            assert popup.styles.display == "block"

    async def test_empty_suggestions_hides_popup(self) -> None:
        """Empty suggestions should hide the popup."""

        class TestApp(App[None]):
            def compose(self) -> ComposeResult:
                yield CompletionPopup(id="popup")

        app = TestApp()
        async with app.run_test() as pilot:
            popup = app.query_one("#popup", CompletionPopup)

            # Show popup first
            popup.update_suggestions(
                [("/help", "Show help")],
                selected_index=0,
            )
            await pilot.pause()
            assert popup.styles.display == "block"

            # Hide with empty suggestions
            popup.update_suggestions([], selected_index=0)
            await pilot.pause()

            assert popup.styles.display == "none"


class TestCompletionOptionClick:
    """Test click handling on CompletionOption."""

    async def test_click_on_option_posts_message(self) -> None:
        """Clicking on an option should post a Clicked message."""

        class TestApp(App[None]):
            def __init__(self) -> None:
                super().__init__()
                self.clicked_indices: list[int] = []

            def compose(self) -> ComposeResult:
                with Container():
                    yield CompletionOption(
                        label="/help",
                        description="Show help",
                        index=0,
                        id="opt0",
                    )
                    yield CompletionOption(
                        label="/clear",
                        description="Clear chat",
                        index=1,
                        id="opt1",
                    )

            def on_completion_option_clicked(
                self, event: CompletionOption.Clicked
            ) -> None:
                self.clicked_indices.append(event.index)

        app = TestApp()
        async with app.run_test() as pilot:
            # Click on first option
            opt0 = app.query_one("#opt0", CompletionOption)
            await pilot.click(opt0)

            assert 0 in app.clicked_indices

            # Click on second option
            opt1 = app.query_one("#opt1", CompletionOption)
            await pilot.click(opt1)

            assert 1 in app.clicked_indices


class _ChatInputTestApp(App[None]):
    """Minimal app that hosts a ChatInput for testing."""

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input")


class _ChatInputResizeTestApp(App[None]):
    """App that positions the chat input at the bottom for drag tests."""

    CSS = """
    Screen {
        layout: vertical;
    }

    #spacer {
        height: 1fr;
    }
    """

    def compose(self) -> ComposeResult:
        yield Static(id="spacer")
        yield ChatInput(id="chat-input")


class _DispatchError(RuntimeError):
    """Stand-in for a burst dispatch that raises (media decode, notify, ...)."""


class _RecordingApp(App[None]):
    """App that records ChatInput.Submitted events for assertion."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted: list[ChatInput.Submitted] = []

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input")

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        self.submitted.append(event)


async def _noop() -> None:
    pass


class _RefreshController:
    def __init__(self) -> None:
        self.cwd_values: list[Path] = []
        self.force_values: list[bool] = []

    def set_cwd(self, cwd: Path) -> None:
        self.cwd_values.append(cwd)

    def warm_cache(self, *, force: bool = False) -> Coroutine[object, object, None]:
        self.force_values.append(force)
        return _noop()


_RESIZE_SCREEN_HEIGHT = 24
"""Terminal height the resize tests run at, so expectations can be derived."""

_EXPANDED_HEIGHT = min(
    _CHAT_INPUT_MANUAL_MAX_HEIGHT,
    _RESIZE_SCREEN_HEIGHT - _CHAT_INPUT_RESERVED_SCREEN_ROWS,
)
"""Composer height a fully expanded drag reaches at `_RESIZE_SCREEN_HEIGHT`."""


class TestChatInputResize:
    """Tests for resizing the chat input from its top border."""

    async def test_unmount_mid_drag_releases_mouse_capture(self) -> None:
        """Tearing the input down during a drag does not strand the capture.

        A leaked capture would leave the whole app deaf to mouse input.
        """
        app = _ChatInputResizeTestApp()
        async with app.run_test(size=(80, _RESIZE_SCREEN_HEIGHT)) as pilot:
            chat_input = app.query_one(ChatInput)
            handle = app.query_one(ChatInputResizeHandle)
            await pilot.pause()

            await pilot.mouse_down(handle, offset=(5, 0))
            assert app.mouse_captured is handle

            await chat_input.remove()
            await pilot.pause()

            assert app.mouse_captured is None


class TestChatInputScrollbar:
    """Regression tests for the chat input's vertical scrollbar behavior.

    `ChatTextArea` is `height: auto; max-height: 8; overflow-y: auto`. The base
    `TextArea` grows its `virtual_size` height the moment a row is inserted, a
    frame before this auto-height widget's container reflows to match. Left to
    the base `_refresh_scrollbars`, that one-frame mismatch makes a short draft
    look like it overflows and flashes the vertical scrollbar on, then off. The
    `ChatTextArea._refresh_scrollbars` override corrects the comparison height
    so the bar appears only on genuine overflow.
    """

    async def test_overflowing_paste_scrolls_to_cursor(self) -> None:
        """A paste taller than the composer leaves its end visible."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            text_area = app.query_one(ChatTextArea)
            owner = text_area._chat_input_owner
            assert owner is not None
            owner._collapse_pastes = False
            text_area.focus()
            await pilot.pause()

            pasted = "word " * 200
            app.post_message(events.Paste(pasted))
            await pilot.pause()

            assert text_area.cursor_location == (0, len(pasted))
            assert text_area.scroll_y == text_area.max_scroll_y


class TestChatTextAreaKeybindings:
    """Regression tests for terminal key aliases in the chat input."""


class TestDiscardText:
    """Tests for the undoable draft clear behind esc+esc and the `[ X ]` button."""


class TestInputActionButtons:
    """Tests for the `[ X ]` clear and `[ COPY ]` buttons in the chat input."""

    async def test_buttons_render_labels(self) -> None:
        """The action button labels render as text, not Rich markup tags."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            chat_input = app.query_one(ChatInput)
            text_area = chat_input.input_widget
            assert text_area is not None
            # Buttons only appear once a draft exists.
            text_area.insert("draft")
            await pilot.pause()
            rendered = html.unescape(app.export_screenshot()).replace("\xa0", " ")

        assert "[ X ]" in rendered
        assert "[ COPY ]" in rendered

    async def test_mouse_opt_out_keeps_keyboard_editing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Hide mouse controls without disabling normal keyboard input."""
        monkeypatch.setenv(DISABLE_MOUSE_CONTROLS, "1")
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            await pilot.press("d", "r", "a", "f", "t")
            chat_input = app.query_one(ChatInput)
            assert chat_input.value == "draft"
            assert not chat_input.query(ChatInputResizeHandle)
            assert not chat_input.query("#clear-button, #copy-button")


class _ImagePasteApp(App[None]):
    """App that wires a shared tracker into ChatInput for paste tests."""

    def __init__(self) -> None:
        super().__init__()
        self.tracker = MediaTracker()

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input", image_tracker=self.tracker)


class _ImagePasteRecordingApp(App[None]):
    """App that records submitted values while using image tracker wiring."""

    def __init__(self) -> None:
        super().__init__()
        self.tracker = MediaTracker()
        self.submitted: list[ChatInput.Submitted] = []

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input", image_tracker=self.tracker)

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        self.submitted.append(event)


@pytest.mark.parametrize(
    "command", [*sorted(ALWAYS_IMMEDIATE | HIDDEN_COMMANDS), "/RESTART"]
)
async def test_submission_pause_allows_recovery_commands(command: str) -> None:
    """Recovery commands must reach the app through the Enter-key path."""
    app = _RecordingApp()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatInput)
        chat.submission_block_reason = "Wait for the handoff to finish."
        # A trailing space submits the exact name, including hidden commands
        # and aliases, without accepting a fuzzy autocomplete suggestion.
        chat.set_value_at_end(f"{command} ")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()

        assert len(app.submitted) == 1
        assert app.submitted[0].value == command
        assert app.submitted[0].mode == "command"
        assert chat.value == ""
        assert chat.submission_block_reason is not None


@pytest.mark.parametrize(
    "draft",
    ["keep working", "/help ", "/restart later", "/quitter ", "!quit", "!!quit"],
)
async def test_submission_pause_blocks_ordinary_input(draft: str) -> None:
    """Normal messages, other commands, and shell input remain editable."""
    app = _RecordingApp()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatInput)
        chat.submission_block_reason = "Wait for the handoff to finish."
        chat.set_value_at_end(draft)
        await pilot.pause()
        original = chat.value
        await pilot.press("enter")
        await pilot.pause()

        assert not app.submitted
        assert chat.value == original


async def test_submission_pause_preserves_pastes_and_images(tmp_path: Path) -> None:
    """Blocked Enter must keep attachment payloads usable on a later send."""
    from PIL import Image

    image_path = tmp_path / "draft.png"
    Image.new("RGB", (4, 4), color="yellow").save(image_path)
    pasted_text = "p" * 900
    app = _ImagePasteRecordingApp()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatInput)
        chat.handle_external_paste(str(image_path))
        chat.handle_external_paste(pasted_text)
        await pilot.pause()
        draft = chat.value
        assert "[image 1]" in draft
        assert "[Pasted text #1]" in draft
        chat.submission_block_reason = "Wait for the handoff to finish."
        await pilot.press("enter")
        await pilot.pause()
        assert not app.submitted
        assert chat.value == draft
        assert len(app.tracker.get_images()) == 1
        chat.submission_block_reason = None
        await pilot.press("enter")
        await pilot.pause()
        assert len(app.submitted) == 1
        assert app.submitted[0].value == f"[image 1] {pasted_text}"
        assert len(app.tracker.get_images()) == 1


async def _pause_for_strip(pilot: Pilot[None]) -> None:
    """Wait two frames so the prefix-strip text-change event propagates."""
    await pilot.pause()
    await pilot.pause()


class TestPromptIndicator:
    """Test that the prompt indicator reflects the current input mode."""

    async def test_incognito_shell_to_shell_clears_incognito_styling(self) -> None:
        """Transitioning out of incognito must clear the incognito styling.

        Regression guard: a future change forgetting to drop the incognito
        title or CSS class would leave stale styling on the input.
        """
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat_input = app.query_one(ChatInput)

            input_box = chat_input.query_one("#input-box")
            await pilot.press("!", "!")
            await pilot.pause()
            assert input_box.border_title == "incognito"
            assert chat_input.has_class("mode-shell-incognito")
            assert "incognito" in app.export_screenshot()

            chat_input.mode = "shell"
            await pilot.pause()
            assert input_box.border_title is None
            assert not chat_input.has_class("mode-shell-incognito")
            assert chat_input.has_class("mode-shell")
            assert "incognito" not in app.export_screenshot()


class TestShellSyntaxHighlighting:
    """Shell command modes should render native shell styles in the chat input."""

    async def test_highlight_failure_never_shows_stale_text(self) -> None:
        """A failed highlight must fall back to the document, not a stale draft.

        The rendered text has to match the buffer that Enter would submit. If
        the cache marker were committed before `highlight()` ran, a failure
        would leave the marker on the new text and the cached lines on the old,
        so every later call would take the cache-hit path and render the
        previous draft indefinitely.
        """
        from unittest.mock import patch

        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat_input = app.query_one(ChatInput)
            text_area = app.query_one(ChatTextArea)
            text_area.text = "echo first"
            chat_input.mode = "shell"
            await pilot.pause()
            assert text_area.get_line(0).plain == "echo first"

            text_area.text = "echo second"
            with patch(
                "textual.highlight.highlight",
                side_effect=RuntimeError("lexer exploded"),
            ):
                line = text_area.get_line(0)

            assert line.plain == "echo second"
            # Degradation persists rather than re-raising every frame, and the
            # text stays correct once the patch is lifted.
            assert text_area.get_line(0).plain == "echo second"

    @pytest.mark.parametrize("row", [0, 1])
    async def test_cursor_line_keeps_shell_highlight_colors(self, row: int) -> None:
        """Rendered strip on the cursor line should keep token colors.

        Regression test: `TextArea._render_line` stylizes the whole cursor line
        with `cursor_line_style`, which carries the widget text color. Without
        the foreground strip in `ChatTextArea._render_line`, that paints over
        the syntax spans and every rendered token collapses to one color. The
        other tests in this class only assert on `get_line()`, which runs
        before the cursor-line style is applied.
        """
        app = _CursorLineTestApp()
        async with app.run_test() as pilot:
            chat_input = app.query_one(ChatInput)
            text_area = app.query_one(ChatTextArea)
            command = 'FOO="bar" echo "$FOO"'
            text_area.text = "echo first\n" * row + command
            chat_input.mode = "shell"
            await pilot.pause()

            # Put the cursor on the line being rendered, but at end-of-line.
            # The block cursor inverts the cell it sits on, which contributes a
            # second color on its own - enough to satisfy the assertion below
            # even with the token colors flattened. Parking it past the last
            # character puts it on trailing padding, which the `.strip()`
            # filter drops, so only real token colors are counted.
            text_area.move_cursor((row, len(command)))
            await pilot.pause()
            strip = text_area.render_line(row)
            colors = {
                segment.style.color.triplet
                for segment in strip
                if segment.text.strip() and segment.style and segment.style.color
            }
            # Distinct syntax colors must survive to the rendered strip, not
            # flatten to the single cursor-line text color.
            assert len(colors) > 1


class _CursorLineTestApp(_ChatInputTestApp):
    CSS_PATH = Path(chat_input_module.__file__).parents[2] / "app.tcss"

    def get_theme_variable_defaults(self) -> dict[str, str]:
        from deepagents_code import theme

        return theme.get_css_variable_defaults(colors=theme.get_theme_colors(self))


@pytest.mark.parametrize("theme", ["textual-dark", "textual-light"])
async def test_cursor_line_highlight_follows_multiline_editing(theme: str) -> None:
    app = _CursorLineTestApp()
    app.theme = theme
    async with app.run_test() as pilot:
        area = app.query_one(ChatTextArea)
        area.text = "first\nsecond\nthird"
        area.focus()
        await pilot.pause()

        def background(row: int) -> object:
            style = list(area.render_line(row))[-1].style
            assert style is not None
            return style.bgcolor

        normal = background(1)
        assert background(0) != normal
        await pilot.press("down")
        assert area.cursor_location[0] == 1
        assert background(0) == normal
        assert background(1) != normal
        await pilot.press("down")
        assert background(1) == normal
        assert background(2) != normal
        app.set_focus(None)
        await pilot.pause()
        assert background(2) == normal
        area.focus()
        await pilot.pause()
        assert background(2) != normal
        await pilot.press("up", "up")
        assert background(0) != normal
        assert background(1) == normal
        area.text = ""
        await pilot.press("a", "ctrl+j", "b")
        assert background(1) != normal
        area.text = "single line"
        await pilot.pause()
        assert background(0) == normal
        area.text = "single line\n"
        await pilot.pause()
        assert area.cursor_location == (0, 0)
        assert background(0) != normal
        area.text = "single line"
        await pilot.pause()
        assert background(0) == normal


@pytest.mark.parametrize("cursor_style", ["underline", "block"])
@pytest.mark.parametrize("location", [(0, 3), (1, 3), (1, 6), (2, 0)])
async def test_cursor_preserves_line_highlight_when_blinking(
    cursor_style: CursorStyle, location: tuple[int, int]
) -> None:
    """Blinking preserves the tint on text, end-of-line, and empty rows."""
    app = _CursorLineTestApp()
    async with app.run_test() as pilot:
        chat = app.query_one(ChatInput)
        area = app.query_one(ChatTextArea)
        area.text = "first\nsecond\n"
        chat.set_cursor_style(style=cursor_style)
        area.focus()
        area.move_cursor(location)
        await pilot.pause()

        row, column = location
        for visible in (False, True, False):
            area._pause_blink(visible=visible)
            await pilot.pause()
            strip = area.render_line(row)
            cursor = next(iter(strip.crop(column, column + 1))).style
            line = list(strip)[-1].style
            assert cursor is not None
            assert line is not None
            if cursor_style == "block" and visible:
                assert cursor.bgcolor != line.bgcolor
            else:
                assert cursor.bgcolor == line.bgcolor
            assert bool(cursor.underline) == (cursor_style == "underline" and visible)


class TestHistoryNavigationFlag:
    """Test that _skip_history_change_events resets when history is exhausted."""


class TestSetValueAtEnd:
    """Tests for programmatically setting input text at the end cursor position."""


class TestInsertAtCursor:
    """Tests for undoable prompt insertion without submission."""


class TestRefocusClickSuppression:
    """Clicks that re-focus the terminal window should not move the cursor."""

    async def test_refocus_click_does_not_move_cursor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A click within the refocus window only restores focus."""
        # Widen the window so the test never depends on how fast the event loop
        # delivers the click after the refocus stamp (avoids wall-clock flake).
        monkeypatch.setattr(
            chat_input_module, "_REFOCUS_CLICK_SUPPRESS_WINDOW_SECONDS", 60.0
        )
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            text_area = chat._text_area
            assert text_area is not None

            text_area.insert("hello world")
            text_area.move_cursor((0, 0))
            await pilot.pause()
            assert text_area.cursor_location == (0, 0)

            chat._notify_app_blur()
            chat._notify_app_focus()
            await pilot.click(ChatTextArea, offset=(6, 0))
            await pilot.pause()

            assert text_area.cursor_location == (0, 0)


class TestHistoryBoundaryNavigation:
    """Test that history navigation only triggers at input boundaries."""

    async def test_up_at_end_of_single_line_snaps_cursor_first(self) -> None:
        """Up at end of single-line typed input snaps cursor to start, no history."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Entry must contain "hello" — substring-filtered history.
            chat._history._entries.append("say hello world")

            chat._text_area.insert("hello")
            await pilot.pause()
            assert chat._text_area.cursor_location == (0, 5)

            # First up moves the cursor to (0, 0) — there is no row above.
            await pilot.press("up")
            await pilot.pause()
            assert chat._text_area.text == "hello"
            assert chat._text_area.cursor_location == (0, 0)

            # Second up has no further cursor movement available, so history.
            await pilot.press("up")
            await pilot.pause()
            assert chat._text_area.text == "say hello world"


class TestCompletionPopupClickBubbling:
    """Test that clicks on options bubble up through the popup."""


class TestThreadCompletionIntegration:
    """Tests for `@@` completion inside the mounted chat input."""

    @pytest.mark.parametrize(
        ("order", "expected"),
        [((1, 0), 1), ((0,), 0), ((), None)],
        ids=["reordered", "selected_removed", "empty"],
    )
    async def test_background_load_preserves_selected_thread(
        self, order: tuple[int, ...], expected: int | None
    ) -> None:
        threads: list[ThreadInfo] = [
            {
                "thread_id": "11111111-2222-3333-4444-555555555555",
                "agent_name": "coder",
                "updated_at": None,
                "initial_prompt": "Fix the parser",
            },
            {
                "thread_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                "agent_name": "coder",
                "updated_at": None,
                "initial_prompt": "Research caching",
            },
        ]
        loaded = asyncio.Event()

        async def load_threads(*, limit: int) -> list[ThreadInfo]:
            await loaded.wait()
            return [threads[index] for index in order][:limit]

        with (
            patch("deepagents_code.sessions.get_cached_threads", return_value=threads),
            patch("deepagents_code.sessions.list_threads", side_effect=load_threads),
            patch(
                "deepagents_code.sessions.populate_thread_checkpoint_details",
                new=AsyncMock(),
            ),
        ):
            app = _RecordingApp()
            async with app.run_test() as pilot:
                chat = app.query_one(ChatInput)
                assert chat._text_area is not None
                chat._text_area.insert("compare @@")
                await pilot.pause()
                await pilot.press("down")

                loaded.set()
                await chat.workers.wait_for_complete()
                await pilot.pause()
                if expected is None:
                    assert not chat._current_suggestions
                    assert chat._text_area.text == "compare @@"
                else:
                    await pilot.press("enter")
                    assert chat._text_area.text == (
                        f"compare @@(thread:{threads[expected]['thread_id']}) "
                    )
                assert not app.submitted

    @pytest.mark.parametrize(
        "state",
        ["active", "dismissed", "escape", "inactive", "cursor_moved", "changed"],
    )
    async def test_background_load_refreshes_only_active_query(
        self, state: str
    ) -> None:
        threads: list[ThreadInfo] = [
            {
                "thread_id": "11111111-2222-3333-4444-555555555555",
                "agent_name": "coder",
                "updated_at": None,
                "initial_prompt": "Fix the parser",
            }
        ]
        loaded = asyncio.Event()

        async def load_threads(*, limit: int) -> list[ThreadInfo]:
            await loaded.wait()
            return threads[:limit]

        with (
            patch(
                "deepagents_code.sessions.get_cached_threads",
                return_value=threads if state in {"dismissed", "escape"} else [],
            ),
            patch("deepagents_code.sessions.list_threads", side_effect=load_threads),
            patch(
                "deepagents_code.sessions.populate_thread_checkpoint_details",
                new=AsyncMock(),
            ),
        ):
            app = _RecordingApp()
            async with app.run_test() as pilot:
                chat = app.query_one(ChatInput)
                assert chat._text_area is not None
                chat._text_area.insert("compare @@parser")
                await pilot.pause()
                if state == "dismissed":
                    assert chat.dismiss_completion()
                elif state == "escape":
                    await pilot.press("escape")
                elif state == "inactive":
                    chat._text_area.text = "plain text"
                elif state == "cursor_moved":
                    chat._text_area.move_cursor((0, 0))
                elif state == "changed":
                    chat._text_area.insert(" missing")
                await pilot.pause()
                assert not chat._current_suggestions

                loaded.set()
                await chat.workers.wait_for_complete()
                await pilot.pause()
                if state == "active":
                    assert chat._current_suggestions[0][0] == "Fix the parser"
                    await pilot.press("enter")
                    assert chat._text_area.text == (
                        "compare @@(thread:11111111-2222-3333-4444-555555555555) "
                    )
                    assert not app.submitted
                else:
                    assert not chat._current_suggestions

    async def test_thread_completion_click_inserts_durable_token(self) -> None:
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            await chat.workers.wait_for_complete()
            assert chat._text_area is not None
            assert chat._thread_controller is not None
            chat._thread_controller.update_threads(
                [
                    {
                        "thread_id": "11111111-2222-3333-4444-555555555555",
                        "agent_name": "coder",
                        "updated_at": None,
                        "initial_prompt": "Fix the parser",
                    }
                ]
            )
            chat._text_area.insert("compare @@parser")
            await pilot.pause()

            assert chat._current_suggestions[0][0] == "Fix the parser"
            chat.on_completion_popup_option_clicked(
                CompletionPopup.OptionClicked(index=0)
            )
            await pilot.pause()

            assert chat._text_area.text == (
                "compare @@(thread:11111111-2222-3333-4444-555555555555) "
            )


class _DeferredWarmersApp(App[None]):
    """App that starts the completion cache warmers itself, as `dcode` does."""

    def __init__(self, cwd: Path) -> None:
        super().__init__()
        self.input_cwd = cwd

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input", cwd=self.input_cwd, defer_cache_warmers=True)


class TestDeferredCacheWarmers:
    """Tests for a chat input whose owner starts the completion cache warmers."""

    @pytest.fixture
    def listings(self, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
        """Replace the project file listing and record each call."""
        roots: list[Path] = []

        def list_files(root: Path) -> list[str]:
            roots.append(root)
            return ["parser.py"]

        monkeypatch.setattr(
            "deepagents_code.tui.widgets.autocomplete._get_project_files", list_files
        )
        return roots

    @pytest.fixture
    def load_threads(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        """Replace the stored thread read with one thread."""
        thread: ThreadInfo = {
            "thread_id": "11111111-2222-3333-4444-555555555555",
            "agent_name": "coder",
            "updated_at": None,
            "initial_prompt": "Fix the parser",
        }
        load = AsyncMock(return_value=[thread])
        monkeypatch.setattr("deepagents_code.sessions.list_threads", load)
        monkeypatch.setattr(
            "deepagents_code.sessions.populate_thread_checkpoint_details", AsyncMock()
        )
        return load

    @pytest.mark.usefixtures("load_threads")
    async def test_cold_file_query_lists_files_once(
        self, tmp_path: Path, listings: list[Path]
    ) -> None:
        """An `@` query before the warmers start lists the files itself, once."""
        app = _DeferredWarmersApp(tmp_path)
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            text_area = chat.input_widget
            assert text_area is not None
            await pilot.pause()
            await chat.workers.wait_for_complete()
            assert not listings

            text_area.insert("@pars")
            await pilot.pause()
            assert chat._current_suggestions == [("@parser.py", "py")]

            chat.start_cache_warmers()
            await chat.workers.wait_for_complete()
            assert len(listings) == 1

    @pytest.mark.usefixtures("listings")
    async def test_open_thread_query_refreshes_when_warmers_start(
        self, tmp_path: Path, load_threads: AsyncMock
    ) -> None:
        """An `@@` query typed before the warmers start resolves once they run."""
        app = _DeferredWarmersApp(tmp_path)
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            text_area = chat.input_widget
            assert text_area is not None
            text_area.insert("compare @@parser")
            await pilot.pause()
            await chat.workers.wait_for_complete()
            load_threads.assert_not_called()
            assert not chat._current_suggestions

            chat.start_cache_warmers()
            await chat.workers.wait_for_complete()
            await pilot.pause()
            assert chat._current_suggestions[0][0] == "Fix the parser"


class TestDismissCompletion:
    """Test ChatInput.dismiss_completion edge cases."""

    async def test_popup_hide_cancels_pending_rebuild(self) -> None:
        """Hiding the popup clears pending suggestions so a stale rebuild is a no-op."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            popup = app.query_one(CompletionPopup)

            # Schedule a rebuild then immediately hide
            popup.update_suggestions([("/help", "Show help")], selected_index=0)
            popup.hide()

            # Let the queued _rebuild_options run
            await pilot.pause()

            # Popup should remain hidden with no option widgets
            assert popup.styles.display == "none"
            assert popup.query(CompletionOption) is not None  # query exists
            assert len(popup.query(CompletionOption)) == 0


class TestModePrefixStripping:
    """Test that mode-trigger characters are stripped from text input."""

    async def test_handle_mode_prefix_keystroke_switches_without_text_change(
        self,
    ) -> None:
        """A typed mode selector is consumed without inserting the character.

        Regression guard for the `!`-flash: `handle_mode_prefix_keystroke`
        consumes the keystroke and flips the mode directly when needed, so the
        trigger is never inserted (and thus never flashes for a frame before
        stripping).
        """
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            assert chat.handle_mode_prefix_keystroke("!") is True
            await pilot.pause()
            assert chat.mode == "shell"
            assert chat._text_area.text == ""

            # Second bang promotes to incognito, still without inserted text.
            assert chat.handle_mode_prefix_keystroke("!") is True
            await pilot.pause()
            assert chat.mode == "shell_incognito"
            assert chat._text_area.text == ""

            # A third bang in incognito is literal body text — not consumed.
            assert chat.handle_mode_prefix_keystroke("!") is False
            # Non-trigger characters are never consumed.
            assert chat.handle_mode_prefix_keystroke("a") is False

    async def test_mode_stays_on_empty_text(self) -> None:
        """Clearing text after entering shell mode should stay in mode."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Enter shell mode
            chat._text_area.text = "!ls"
            await _pause_for_strip(pilot)
            assert chat.mode == "shell"

            # Clear text — mode should persist (backspace on empty exits)
            chat._text_area.text = ""
            await pilot.pause()
            assert chat.mode == "shell"

    async def test_backspace_on_empty_incognito_exits_to_normal(self) -> None:
        """Backspace cancels incognito mode instead of demoting to shell mode."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            await pilot.press("!")
            await pilot.press("!")
            await _pause_for_strip(pilot)
            assert chat.mode == "shell_incognito"
            assert chat._text_area.text == ""

            await pilot.press("backspace")
            await pilot.pause()
            assert chat.mode == "normal"
            assert chat._text_area.text == ""

    async def test_backspace_at_cursor_zero_with_text_stays_in_mode(self) -> None:
        """Backspace only exits a mode prompt when the input is empty."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Enter command mode and type some text
            chat._text_area.insert("/")
            await _pause_for_strip(pilot)
            assert chat.mode == "command"

            chat._text_area.insert("help")
            await pilot.pause()
            assert chat._text_area.text == "help"

            # Move cursor to position 0 (beginning of field)
            chat._text_area.move_cursor((0, 0))
            await pilot.pause()

            # Backspace at position 0 with text after cursor is a text-editing
            # no-op; it should not cancel the active mode.
            await pilot.press("backspace")
            await pilot.pause()
            assert chat.mode == "command"
            assert chat._text_area.text == "help"

    async def test_third_bang_stays_in_incognito_shell_mode(self) -> None:
        """Typing `!`+`!`+`!` must not demote `shell_incognito` back to `shell`.

        Regression guard for the privacy-sensitive parser path: a stray third
        bang should be treated as command-body content, not as a mode change
        out of incognito.
        """
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            await pilot.press("!")
            await _pause_for_strip(pilot)
            await pilot.press("!")
            await _pause_for_strip(pilot)
            assert chat.mode == "shell_incognito"

            await pilot.press("!")
            await _pause_for_strip(pilot)
            assert chat.mode == "shell_incognito"
            assert chat._text_area.text == "!"

            chat._text_area.insert("ls")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()

            assert len(app.submitted) == 1
            assert app.submitted[0].mode == "shell_incognito"
            assert app.submitted[0].value == "!!!ls"

    async def test_mode_sticky_during_typing(self) -> None:
        """Mode should persist while typing in shell/command mode."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Enter shell mode
            chat._text_area.text = "!echo hello"
            await _pause_for_strip(pilot)
            assert chat.mode == "shell"
            assert chat._text_area.text == "echo hello"

            # Continue typing — mode stays shell
            chat._text_area.text = "echo hello world"
            await pilot.pause()
            assert chat.mode == "shell"


class TestExitModePreservesText:
    """Exiting shell/command mode should preserve typed text."""

    async def test_exit_empty_shell_mode_does_not_restore_prefix(self) -> None:
        """Escape cancels shell mode; it does not turn `!` back into text."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            await pilot.press("!")
            await _pause_for_strip(pilot)
            assert chat.mode == "shell"
            assert chat._text_area.text == ""

            assert chat.exit_mode() is True
            assert chat.mode == "normal"
            assert chat._text_area.text == ""

    async def test_exit_empty_incognito_mode_does_not_restore_prefix(self) -> None:
        """Escape cancels incognito mode; it does not turn `!!` back into text."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            await pilot.press("!")
            await pilot.press("!")
            await _pause_for_strip(pilot)
            assert chat.mode == "shell_incognito"
            assert chat._text_area.text == ""

            assert chat.exit_mode() is True
            assert chat.mode == "normal"
            assert chat._text_area.text == ""

    async def test_exit_shell_mode_keeps_text(self) -> None:
        """Pressing Escape in shell mode should switch to normal but keep text."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Enter shell mode with some text
            chat._text_area.text = "!ls -la"
            await _pause_for_strip(pilot)
            assert chat.mode == "shell"
            assert chat._text_area.text == "ls -la"

            # Exit mode — text should be preserved
            assert chat.exit_mode() is True
            assert chat.mode == "normal"
            assert chat._text_area.text == "ls -la"

    async def test_exit_command_mode_keeps_text(self) -> None:
        """Pressing Escape in command mode should switch to normal but keep text."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat._text_area.insert("/")
            await _pause_for_strip(pilot)
            assert chat.mode == "command"

            chat.dismiss_completion()
            chat._text_area.insert("help")
            await pilot.pause()
            assert chat._text_area.text == "help"

            assert chat.exit_mode() is True
            assert chat.mode == "normal"
            assert chat._text_area.text == "help"


class TestHistoryRecallModeReset:
    """Regression: history recall must not inherit a stale shell/command mode."""


class TestSlashCompletionCursorMapping:
    """Regression: virtual-to-real index translation for slash replacement."""


class TestHistorySlashPrefixRecall:
    """Test that recalling a slash-prefixed history entry enters command mode."""


class TestCompletionIndexToTextIndex:
    """Edge-case tests for _completion_index_to_text_index clamping."""


class TestHistoryRecallSuppressesCompletions:
    """Test that history navigation does not trigger completions."""


class TestDroppedImagePaste:
    """Tests for drag/drop image-path handling via paste events."""

    async def test_backspace_from_line_below_image_keeps_placeholder(
        self, tmp_path
    ) -> None:
        """Backspace on the line below `[image N]` rejoins lines, keeps token.

        Two images dropped on separate lines render as `[image 1]`, a newline,
        and then `[image 2]`, with no trailing space after the first token. The
        newline sits immediately after the first
        token's closing bracket. Backspacing from the start of the second line
        must remove only the line break, not delete `[image 1]` atomically with
        it (the regression this fix addresses for the media code path).
        """
        from PIL import Image

        img1 = tmp_path / "one.png"
        img2 = tmp_path / "two.png"
        Image.new("RGB", (4, 4), color="cyan").save(img1, format="PNG")
        Image.new("RGB", (4, 4), color="magenta").save(img2, format="PNG")

        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(f"{img1}\n{img2}")
            await pilot.pause()
            assert chat._text_area.text == "[image 1]\n[image 2]"

            chat._text_area.move_cursor((1, 0))
            await pilot.pause()

            await pilot.press("backspace")
            await pilot.pause()

            # The line break is removed and both placeholders survive rather
            # than `[image 1]` being deleted atomically with the newline.
            assert chat._text_area.text == "[image 1][image 2]"
            assert len(app.tracker.get_images()) == 2

    async def test_typed_image_placeholder_is_not_atomic(self) -> None:
        """Manually typed `[image N]` (no attachment) edits char-by-char.

        Regression test: placeholder-shaped text the user typed must not be
        treated as an atomic media token, so backspace removes a single
        character instead of deleting the whole `[image 2]`.
        """
        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat._text_area.text = "[image 2]"
            await pilot.pause()
            assert app.tracker.get_images() == []

            chat._text_area.move_cursor((0, len("[image 2]")))
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            assert chat._text_area.text == "[image 2"

    async def test_typed_placeholder_not_atomic_alongside_real_image(
        self, tmp_path
    ) -> None:
        """A typed look-alike is char-editable while a real one stays atomic."""
        img_path = tmp_path / "real.png"
        from PIL import Image

        image = Image.new("RGB", (4, 4), color="green")
        image.save(img_path, format="PNG")

        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(str(img_path))
            await pilot.pause()
            assert chat._text_area.text == "[image 1] "

            # Append a manually typed placeholder-shaped token that is not
            # backed by any attachment.
            chat._text_area.text = "[image 1] [image 2]"
            await pilot.pause()
            assert len(app.tracker.get_images()) == 1

            chat._text_area.move_cursor((0, len("[image 1] [image 2]")))
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            # Only one character of the typed token is removed; the real
            # `[image 1]` placeholder is untouched and still tracked.
            assert chat._text_area.text == "[image 1] [image 2"
            assert len(app.tracker.get_images()) == 1

    async def test_real_image_placeholder_still_atomic_with_typed_lookalike(
        self, tmp_path
    ) -> None:
        """The real `[image 1]` deletes atomically even beside a typed token."""
        img_path = tmp_path / "atomic.png"
        from PIL import Image

        image = Image.new("RGB", (4, 4), color="purple")
        image.save(img_path, format="PNG")

        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(str(img_path))
            await pilot.pause()
            chat._text_area.text = "[image 2] [image 1]"
            await pilot.pause()
            assert len(app.tracker.get_images()) == 1

            # Cursor just after the real trailing `[image 1]` token.
            chat._text_area.move_cursor((0, len("[image 2] [image 1]")))
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            # The whole real placeholder is removed atomically, leaving the
            # typed look-alike intact.
            assert chat._text_area.text == "[image 2] "

    async def test_submit_remaps_span_onto_stripped_value(self, tmp_path) -> None:
        """`_submit_value` re-maps placeholder spans onto the final submitted text.

        Regression: spans captured against the raw draft go stale when submit
        strips leading whitespace (and expands pastes), so the adapter would
        strip the wrong token from the model-facing message. The span must
        follow the transform.
        """
        img_path = tmp_path / "submit.png"
        from PIL import Image

        Image.new("RGB", (4, 4), color="navy").save(img_path, format="PNG")

        app = _ImagePasteRecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(str(img_path))
            await pilot.pause()

            # Leading whitespace shifts every offset when submit strips it.
            chat._text_area.text = "  look [image 1]"
            await pilot.pause()
            img = app.tracker.get_images()[0]
            assert img.placeholder_span == (7, 16)

            chat._submit_value(chat._text_area.text.strip())
            await pilot.pause()

            assert app.submitted[-1].value == "look [image 1]"
            # The span now indexes the submitted value, not the raw draft.
            assert img.placeholder_span == (5, 14)
            content = create_multimodal_content(
                app.submitted[-1].value, app.tracker.get_images()
            )
            assert content[0]["text"] == "look"

    async def test_key_burst_absolute_path_preserves_leading_slash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rapid absolute path recovers the slash consumed by command mode."""
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 1.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_BURST_FLUSH_DELAY_SECONDS", 0.25
        )

        img_path = tmp_path / "absolute-burst.png"
        from PIL import Image

        Image.new("RGB", (3, 3), color="navy").save(img_path, format="PNG")

        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            for char in str(img_path):
                await chat._text_area._on_key(events.Key(char, char))

            assert chat.mode == "normal"
            assert chat._text_area.text == ""

            await pilot.pause(0.35)

            assert chat._text_area.text == "[image 1] "
            assert len(app.tracker.get_images()) == 1

    async def test_submit_non_media_absolute_path_stays_normal(
        self, tmp_path: Path
    ) -> None:
        """An existing absolute path is agent text, not a slash command."""
        csv_path = tmp_path / "Mobile Documents" / "studio results.csv"
        csv_path.parent.mkdir()
        csv_path.write_text("result,score\npass,1\n")
        pasted = str(csv_path).replace(" ", r"\ ")

        app = _ImagePasteRecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat._text_area.text = pasted
            await pilot.pause()

            assert chat.mode == "normal"
            assert chat._text_area.text == pasted

            await pilot.press("enter")
            await pilot.pause()

            assert len(app.submitted) == 1
            assert app.submitted[0].value == pasted
            assert app.submitted[0].mode == "normal"

    async def test_submit_leading_path_handles_unicode_space_variants(
        self, tmp_path
    ) -> None:
        """Submitted leading path should recover Unicode-space filename variants."""
        from PIL import Image

        img_path = tmp_path / "Screenshot 2026-02-26 at 2.02.42\u202fAM.png"
        image = Image.new("RGB", (3, 3), color="green")
        image.save(img_path, format="PNG")

        pasted_with_ascii_space = str(img_path).replace("\u202f", " ")

        app = _ImagePasteRecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat._text_area.text = f"'{pasted_with_ascii_space}' analyze this"
            await pilot.pause()

            await pilot.press("enter")
            await pilot.pause()

            assert len(app.submitted) == 1
            assert app.submitted[0].value == "[image 1] analyze this"
            assert app.submitted[0].mode == "normal"
            assert len(app.tracker.get_images()) == 1

    async def test_sync_resumes_after_submit_skip(self, tmp_path) -> None:
        """Image tracker sync should resume after the post-submit skip event."""
        img_path = tmp_path / "sync_resume.png"
        from PIL import Image

        image = Image.new("RGB", (4, 4), color="yellow")
        image.save(img_path, format="PNG")

        app = _ImagePasteRecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Paste an image and submit
            chat.handle_external_paste(str(img_path))
            await pilot.pause()
            assert chat._text_area.text == "[image 1] "

            await pilot.press("enter")
            await pilot.pause()

            # After submit, the skip counter fires for the clear_text event.
            # Typing new text should now sync normally (tracker is cleared).
            chat._text_area.insert("hello")
            await pilot.pause()

            # The tracker should have synced and cleared images since
            # the new text has no placeholders.
            assert app.tracker.get_images() == []
            assert app.tracker.next_image_id == 1

    async def test_submit_recovers_if_command_mode_already_stripped_path(
        self, tmp_path
    ) -> None:
        """If slash mode stripped a dropped path, submission should recover it."""
        img_path = tmp_path / "recover.png"
        from PIL import Image

        image = Image.new("RGB", (2, 2), color="purple")
        image.save(img_path, format="PNG")

        app = _ImagePasteRecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            # Simulate previously stripped leading slash.
            chat.mode = "command"
            chat._text_area.text = str(img_path).lstrip("/")
            await pilot.pause()

            await pilot.press("enter")
            await pilot.pause()

            assert len(app.submitted) == 1
            assert app.submitted[0].value == "[image 1]"
            assert app.submitted[0].mode == "normal"
            assert len(app.tracker.get_images()) == 1


class TestDroppedVideoPaste:
    """Tests for drag/drop video-path handling via paste events."""

    async def test_typed_video_placeholder_is_not_atomic(self) -> None:
        """Manually typed `[video N]` (no attachment) edits char-by-char.

        Mirrors the image look-alike guard for the video code path, which shares
        `_bound_media_placeholders` but was otherwise only tested for bound
        tokens.
        """
        app = _ImagePasteApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat._text_area.text = "[video 2]"
            await pilot.pause()
            assert app.tracker.get_videos() == []

            chat._text_area.move_cursor((0, len("[video 2]")))
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            assert chat._text_area.text == "[video 2"


class TestPathPayloadDetectionGating:
    """Single-keystroke edits should skip the blocking path-detection helpers.

    `_is_dropped_path_payload` and `_apply_inline_dropped_path_replacement`
    reach `Path.exists()` / `Path.is_file()` via
    `deepagents_code.input.parse_pasted_path_payload`, which are synchronous
    stat syscalls on the event-loop thread. They are only meaningful when a
    text change inserts more than one character (drag-drop / bracketed paste);
    on normal typing they cost real wall-clock time for no possible match.
    """


class TestBackslashEnterNewline:
    """Test that backslash followed quickly by enter inserts a newline.

    Some terminals (e.g. VSCode built-in) send a literal backslash followed
    by enter when the user presses shift+enter.  The widget detects this
    pair and collapses it into a newline.
    """

    async def test_backslash_then_enter_inserts_newline(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rapid backslash + enter should produce a newline, not submit."""
        # Widen the gap so wall-clock timing between pilot.press calls on slow
        # CI runners cannot push the enter past the 150ms default and trip the
        # submit path.
        monkeypatch.setattr(paste_textarea_module, "_BACKSLASH_ENTER_GAP_SECONDS", 60.0)

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            ta.insert("hello")
            await pilot.pause()

            await pilot.press("backslash")
            await pilot.press("enter")
            await pilot.pause()

            assert "\n" in ta.text
            assert "\\" not in ta.text
            assert len(app.submitted) == 0


class TestVSCodeSpaceWorkaround:
    """VS Code 1.110 sends space as CSI u (character=None, is_printable=False).

    Our workaround in _on_key detects this and manually inserts a space.
    See https://github.com/Textualize/textual/issues/6408.
    """


class TestLockKeysDoNotType:
    """Lock keys must never insert text.

    Under the kitty keyboard protocol with associated-text reporting (iTerm2,
    VS Code's xterm.js, etc.), pressing Caps Lock arrives as
    Key(key='caps_lock', character='A'), which would otherwise make TextArea
    insert a stray letter.
    """

    @pytest.mark.parametrize(
        "lock_key",
        [
            "caps_lock",
            "num_lock",
            "scroll_lock",
            # Modifier-prefixed variants: the lock bit can arrive alongside
            # other modifier bits, so the key string is suffixed.
            "ctrl+caps_lock",
            "alt+ctrl+hyper+meta+super+caps_lock",
        ],
    )
    async def test_lock_key_with_associated_text_inserts_nothing(
        self, lock_key: str
    ) -> None:
        """A lock-key event carrying associated text should insert nothing."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            ta.insert("hello")
            await pilot.pause()

            # iTerm2/kitty protocol reports the would-be text as `character`.
            await ta._on_key(events.Key(lock_key, "A"))
            await pilot.pause()

            assert ta.text == "hello"


class TestCtrlUDeleteToLineStart:
    """Test that ctrl+u deletes from cursor to start of line (readline convention)."""


class TestModifiedBackspaceDeleteWordLeft:
    """Test modified Backspace aliases for word deletion."""

    @pytest.mark.parametrize("key", ["ctrl+backspace", "alt+backspace"])
    async def test_modified_backspace_deletes_paste_placeholder_atomically(
        self, key: str
    ) -> None:
        """Modified Backspace should not corrupt a collapsed-paste token."""
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste("p" * 900)
            await pilot.pause()
            assert chat._text_area.text == "[Pasted text #1]"

            await pilot.press(key)
            await pilot.pause()

            assert chat._text_area.text == ""
            assert 1 in chat._pasted_contents

    @pytest.mark.parametrize("key", ["ctrl+backspace", "alt+backspace"])
    async def test_modified_backspace_after_tab_deletes_placeholder_atomically(
        self, key: str
    ) -> None:
        """Modified Backspace preserves token integrity after a tab."""
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste("p" * 900)
            chat._text_area.insert("\t")
            await pilot.pause()
            assert chat._text_area.text == "[Pasted text #1]\t"

            await pilot.press(key)
            await pilot.pause()

            assert chat._text_area.text == ""
            assert 1 in chat._pasted_contents


class _TextAreaTypingApp(App[None]):
    """Minimal app that captures ChatTextArea.Typing and ChatInput.Typing events."""

    def __init__(self) -> None:
        super().__init__()
        self.text_area_typing_count = 0
        self.chat_input_typing_count = 0

    def compose(self) -> ComposeResult:
        yield ChatInput(id="chat-input")

    def on_chat_text_area_typing(
        self,
        event: ChatTextArea.Typing,  # noqa: ARG002
    ) -> None:
        self.text_area_typing_count += 1

    def on_chat_input_typing(
        self,
        event: ChatInput.Typing,  # noqa: ARG002
    ) -> None:
        self.chat_input_typing_count += 1


class TestChatTextAreaTypingEmission:
    """ChatTextArea should emit Typing on printable keys and backspace."""


class TestChatInputTypingBubble:
    """ChatInput.Typing should bubble from ChatTextArea.Typing."""


class TestScrollCursorVisibleDesync:
    """scroll_cursor_visible should not crash on cursor/document desync."""


class TestSetCursorStyle:
    """`ChatInput.set_cursor_style` updates the rendered cursor component."""

    async def test_switches_between_underline_and_block(self) -> None:
        """Underline adds its cursor class and block restores Textual's default."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.set_cursor_style(style="underline")
            await pilot.pause()

            assert chat._text_area.has_class("cursor-underline")
            underline = chat._text_area.get_component_rich_style("text-area--cursor")
            assert underline.underline is True

            chat.set_cursor_style(style="block")
            await pilot.pause()

            assert not chat._text_area.has_class("cursor-underline")
            block = chat._text_area.get_component_rich_style("text-area--cursor")
            assert block.underline is not True


class TestSetCursorBlink:
    """`ChatInput.set_cursor_blink` toggles cursor blink without changing focus."""

    async def test_toggles_reactive(self) -> None:
        """Pause flips `cursor_blink` to False; resume flips it back to True."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None
            assert chat._text_area.cursor_blink is True

            chat.set_cursor_blink(blink=False)
            await pilot.pause()
            assert chat._text_area.cursor_blink is False

            chat.set_cursor_blink(blink=True)
            await pilot.pause()
            assert chat._text_area.cursor_blink is True


class TestPasteBurstEnterSuppression:
    """Multi-line pastes replayed as key events must not submit mid-stream.

    Terminals without bracketed paste deliver a paste as rapid `Char`/`Enter`
    key events. A short run of fast keystrokes arms a suppression window so the
    embedded `enter` events insert newlines instead of submitting.
    """

    async def test_rapid_burst_with_newline_does_not_submit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fast keystroke run stays visible and enter inserts a newline."""
        # Widen the burst gap so wall-clock delays between pilot.press calls on
        # slow CI runners still register as a single rapid burst.
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_ENTER_SUPPRESS_WINDOW_SECONDS", 60.0
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in "hello":
                await pilot.press(char)
            assert ta.text == "hello"
            assert ta._paste_burst_buffer == ""

            await pilot.press("enter")
            await pilot.press("w")
            await pilot.pause(0.15)

            assert len(app.submitted) == 0
            assert "\n" in ta.text


class TestPasteBurstPromotion:
    """Promotion of a visible rapid run into the hidden paste buffer.

    Rapid typing stays in the document until something confirms a paste: an
    embedded newline, a dropped-path shape, or a length no human reaches at
    burst speed. These tests drive the real `_on_key` path, since the chat
    input's key handling interleaves several branches ahead of the burst
    helpers.
    """

    @pytest.mark.parametrize("payload", ["hello world", '"hello world"'])
    async def test_ordinary_rapid_typing_is_never_promoted(
        self, monkeypatch: pytest.MonkeyPatch, payload: str
    ) -> None:
        """A short rapid run, including quoted text, stays fully visible."""
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in payload:
                await pilot.press(char)

            # Asserted before any pause: the flush timer would restore the text
            # and hide the very regression this covers. Typing must be visible
            # *while* typing, not once it stops.
            assert ta.text == payload
            assert ta._paste_burst_buffer == ""

            await pilot.pause(0.15)

            assert ta.text == payload
            assert ta._paste_burst_buffer == ""

    async def test_promotion_falls_back_when_selection_is_active(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A selection at Enter blocks promotion; the newline is inserted plainly.

        Promoting would delete the user's selected range rather than the run.
        """
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_ENTER_SUPPRESS_WINDOW_SECONDS", 60.0
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in "abc":
                await pilot.press(char)
            ta.selection = Selection((0, 0), (0, 3))

            await ta._on_key(events.Key("enter", None))
            await pilot.pause()

            assert ta._paste_burst_buffer == ""
            assert "abc" in ta.text
            assert len(app.submitted) == 0

    async def test_vscode_space_workaround_keeps_run_in_sync(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A CSI-u space is tracked, so a burst containing one still promotes.

        VS Code sends space as a key with no character; the workaround inserts
        it directly and returns before the burst helpers, so it must feed the
        tracker itself or the run text diverges from the document.
        """
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_ENTER_SUPPRESS_WINDOW_SECONDS", 60.0
        )
        # Keep the idle flush out of reach: `pilot.pause()` below waits for the
        # process to go idle, which can take a second or more on a busy runner.
        # A flush firing inside that wait re-inserts the promoted text and
        # empties the buffer, so the test would observe the state after the flush.
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_BURST_FLUSH_DELAY_SECONDS", 60.0
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in "ab":
                await ta._on_key(events.Key(char, char))
            await ta._on_key(events.Key("space", None))
            for char in "cd":
                await ta._on_key(events.Key(char, char))

            assert ta.text == "ab cd"
            assert ta._paste_burst_run_text == "ab cd"

            await ta._on_key(events.Key("enter", None))
            await pilot.pause()

            # Promotion succeeded, so the run moved into the buffer rather than
            # failing verification and falling back to a plain newline.
            assert ta.text == ""
            assert ta._paste_burst_buffer == "ab cd\n"
            assert len(app.submitted) == 0

    async def test_rapid_typing_in_command_mode_stays_visible(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fast typing after a `/` is not mistaken for a dropped path.

        The slash-recovery hook prepends `/` before asking whether the payload
        looks like a path, so a guard phrased as a question about the `/`-prefixed
        candidate is vacuously true for any text. If that is the only guard, every
        rapid run in command mode is hidden and the input silently leaves command
        mode mid-command.
        """
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_BURST_FLUSH_DELAY_SECONDS", 0.25
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in "/git":
                await pilot.press(char)
            for char in "add":
                await pilot.press(char)
            await pilot.pause(0.35)

            assert ta.text == "gitadd"
            assert chat.mode == "command"
            assert ta._paste_burst_buffer == ""

    async def test_rapid_slash_command_with_path_argument_is_not_promoted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A command whose argument is a path keeps its command semantics.

        The payload contains a separator, so a separator-only test would treat
        `read src/main.py` as the tail of an absolute path — injecting a `/` and
        dropping out of command mode. Whitespace before the separator rules it out.
        """
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_BURST_FLUSH_DELAY_SECONDS", 0.25
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            # Driven through `_on_key` rather than `pilot.press` so slash-command
            # completion cannot rewrite the text out from under the assertion.
            for char in "/read src/main.py":
                key = "space" if char == " " else char
                await ta._on_key(events.Key(key, char))
            await pilot.pause(0.35)

            # Still a command, and nothing was hidden or slash-prefixed. (The
            # space itself is swallowed by the open completion popup, so the exact
            # text is not asserted here.)
            assert chat.mode == "command"
            assert ta._paste_burst_buffer == ""
            assert not ta.text.startswith("/")
            assert ta.text.endswith("src/main.py")

    async def test_rapid_absolute_path_that_does_not_exist_keeps_its_slash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A recovered slash survives the insert that follows a failed parse.

        Only an existing path takes the dropped-path branch. Everything else
        falls through to a plain insert at offset 0, which trips mode-prefix
        detection a second time — stripping the recovered slash again and losing
        the character for good.
        """
        monkeypatch.setattr(paste_textarea_module, "PASTE_BURST_CHAR_GAP_SECONDS", 60.0)
        monkeypatch.setattr(
            paste_textarea_module, "PASTE_BURST_FLUSH_DELAY_SECONDS", 0.25
        )
        missing = tmp_path / "no-such-file.txt"

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            ta = chat._text_area
            assert ta is not None

            for char in str(missing):
                await ta._on_key(events.Key(char, char))
            await pilot.pause(0.35)

            assert ta.text == str(missing)
            assert chat.mode == "normal"
            assert chat.value == str(missing)


class TestPasteCollapseHelpers:
    """Unit tests for the paste_collapse module helpers."""


class TestPasteCollapseIntegration:
    """Integration tests for paste collapsing in ChatInput."""

    async def test_backspace_removes_only_targeted_paste_placeholder(self) -> None:
        """Backspace deletes only the placeholder at the cursor, not others."""
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste("A" * 900)
            await pilot.pause()
            chat.handle_external_paste("B" * 900)
            await pilot.pause()
            assert "[Pasted text #1]" in chat._text_area.text
            assert "[Pasted text #2]" in chat._text_area.text

            await pilot.press("backspace")
            await pilot.pause()

            # Exact equality (not a substring check): a non-atomic delete that
            # removed a single char would leave "[Pasted text #2" and still
            # satisfy a `"[Pasted text #2]" not in text` assertion.
            assert chat._text_area.text == "[Pasted text #1]"

    async def test_typed_paste_placeholder_is_not_atomic(self) -> None:
        """A paste placeholder with no backing content edits char-by-char.

        Regression test for the bound-token guard: `[Pasted text #99]` that the
        user typed (or a stale token whose id is absent from `_pasted_contents`)
        must not delete atomically, so backspace removes a single character.
        Without the `id not in pasted_ids` arm this whole token would vanish.
        """
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None
            assert chat._pasted_contents == {}

            chat._text_area.text = "[Pasted text #99]"
            chat._text_area.move_cursor((0, len("[Pasted text #99]")))
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            assert chat._text_area.text == "[Pasted text #99"

    async def test_backspace_removes_multiline_paste_placeholder(self) -> None:
        """Backspace atomically deletes the `+M lines` placeholder variant."""
        multi_line = "\n".join(f"line {i}" for i in range(5))
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(multi_line)
            await pilot.pause()
            # The multi-line form carries a "+M lines" suffix, so its span is
            # longer than the bare "[Pasted text #N]" token.
            assert chat._text_area.text == "[Pasted text #1 +4 lines]"

            await pilot.press("backspace")
            await pilot.pause()

            assert chat._text_area.text == ""
            assert 1 in chat._pasted_contents

    async def test_backspace_from_line_below_placeholder_keeps_it(self) -> None:
        """Backspace on a line below a placeholder rejoins lines, keeps token.

        Regression: a newline immediately after a `[Pasted text #N]` placeholder
        was treated as an auto-inserted trailing separator, so backspacing from
        the start of the next line deleted the whole placeholder instead of just
        removing the line break. The cursor should land at the end of the
        placeholder line with the placeholder intact.
        """
        big_text = "p" * 900
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(big_text)
            await pilot.pause()
            assert chat._text_area.text == "[Pasted text #1]"

            chat._text_area.insert("\n")
            await pilot.pause()
            assert chat._text_area.cursor_location == (1, 0)

            await pilot.press("backspace")
            await pilot.pause()

            assert chat._text_area.text == "[Pasted text #1]"
            assert chat._text_area.cursor_location == (0, len("[Pasted text #1]"))
            assert 1 in chat._pasted_contents

    async def test_orphan_cleanup_skips_empty_text(self) -> None:
        """Setting text to empty must not trigger orphan cleanup."""
        big_text = "G" * 900
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            assert chat._text_area is not None

            chat.handle_external_paste(big_text)
            await pilot.pause()

            chat._text_area.text = ""
            await pilot.pause()

            assert 1 in chat._pasted_contents


class TestPromptSearchPanel:
    """Inline prompt history search (first Ctrl+R tier)."""

    def _seed_history(self, chat: ChatInput, prompts: list[str]) -> None:
        for prompt in prompts:
            chat._history.add(prompt)

    async def test_ctrl_r_replaces_input_with_search(self, tmp_path) -> None:
        from deepagents_code.tui.widgets.prompt_search import (
            PromptSearchInput,
            PromptSearchPanel,
        )

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["first prompt", "second prompt"])
            await pilot.pause()
            assert chat._text_area is not None
            chat._text_area.insert("second")
            await pilot.pause()

            tier = chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()

            assert tier == "inline"
            panel = app.query_one(PromptSearchPanel)
            assert panel.styles.display == "block"
            assert chat._prompt_search_active is True
            assert not chat.query_one(".input-row").display
            assert app.focused is app.query_one(PromptSearchInput)
            assert app.query_one(PromptSearchInput).value == "second"
            assert chat._prompt_search_filtered == ["second prompt"]
            # Seeding the filter does not consume or change the draft.
            assert chat._text_area.text == "second"

    @pytest.mark.parametrize("prompts", [[], ["fix tests"]])
    async def test_footer_tracks_available_actions(
        self, tmp_path: Path, prompts: list[str]
    ) -> None:
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, prompts)
            chat.open_prompt_search()
            await pilot.pause()

            for key, has_matches in (
                ("z", False),
                ("backspace", bool(prompts)),
                ("z", False),
            ):
                await pilot.press(key)
                await pilot.pause()
                hint = str(app.query_one(".prompt-search-hint", Static).content)
                assert ("navigate" in hint) is has_matches
                assert ("Tab/Enter insert" in hint) is has_matches
                assert "Ctrl+R full view" in hint
                assert "Esc cancel" in hint

            await pilot.press("escape")
            assert chat.query_one(".input-row").display

    async def test_option_backspace_deletes_word_left(self, tmp_path) -> None:
        from deepagents_code.tui.widgets.prompt_search import PromptSearchInput

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["alpha beta", "alpha gamma"])
            await pilot.pause()
            assert chat._text_area is not None
            chat._text_area.insert("alpha beta")
            await pilot.pause()

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()
            search = app.query_one(PromptSearchInput)
            assert search.value == "alpha beta"
            assert app.focused is search
            await pilot.press("alt+backspace")
            await pilot.pause()

            assert app.query_one(PromptSearchInput).value == "alpha "
            assert chat._prompt_search_filtered == ["alpha gamma", "alpha beta"]

    async def test_typing_filters_results(self, tmp_path) -> None:
        from deepagents_code.tui.widgets.prompt_search import PromptSearchPanel

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["fix the bug", "add feature", "fix tests"])
            await pilot.pause()

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()

            for char in "fix":
                await pilot.press(char)
            await pilot.pause()
            await pilot.pause()

            # newest-first order, both "fix" prompts retained
            assert chat._prompt_search_filtered == ["fix tests", "fix the bug"]
            panel = app.query_one(PromptSearchPanel)
            assert panel.styles.display == "block"

    async def test_queued_query_edits_keep_latest_text(self, tmp_path) -> None:
        from deepagents_code.tui.widgets.prompt_search import PromptSearchInput

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["fix tests", "first prompt"])
            chat.open_prompt_search()
            await pilot.pause()
            query = app.query_one(PromptSearchInput)

            for value in ("f", "fi", "fix", "fi", "fix tests"):
                query.value = value
            await pilot.pause()

            assert query.value == "fix tests"
            assert chat._prompt_search_filtered == ["fix tests"]
            await pilot.press("enter")
            assert chat.value == "fix tests"
            assert chat.query_one(".input-row").display
            assert app.focused is chat._text_area

    async def test_escape_restores_draft(self, tmp_path) -> None:
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["some prompt"])
            await pilot.pause()
            assert chat._text_area is not None
            chat._text_area.insert("my draft")
            await pilot.pause()

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()
            # Type a query (does not touch the draft)
            await pilot.press("x")
            await pilot.pause()
            assert chat._text_area.text == "my draft"

            await pilot.press("escape")
            await pilot.pause()

            assert chat._prompt_search_active is False
            assert chat._text_area.text == "my draft"
            assert chat.query_one(".input-row").display
            assert app.focused is chat._text_area

    async def test_escape_preserves_concurrently_updated_draft(self, tmp_path) -> None:
        """Cancel should not replace a draft changed outside prompt search."""
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["some prompt"])
            await pilot.pause()
            assert chat._text_area is not None
            chat._text_area.insert("original draft")
            chat.open_prompt_search()
            await pilot.pause()

            chat.value = "external editor result"
            await pilot.press("escape")
            await pilot.pause()

            assert chat._prompt_search_active is False
            assert chat.value == "external editor result"

    async def test_backspace_on_empty_query_cancels(self, tmp_path) -> None:
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["hello"])
            await pilot.pause()
            assert chat._text_area is not None

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()
            await pilot.press("backspace")
            await pilot.pause()

            assert chat._prompt_search_active is False
            assert chat._text_area.text == ""

    async def test_selection_past_first_page_stays_mounted_and_visible(
        self, tmp_path
    ) -> None:
        """Regression: rows beyond the first page must exist to be shown.

        The panel windows the DOM around the selection, so navigating past the
        first page with arrows must keep the selected row mounted and scrolled
        into view rather than pointing at a row that was never rendered.
        """
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, [f"prompt {i}" for i in range(30)])
            await pilot.pause()

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()
            panel = chat._prompt_search
            assert panel is not None

            # Arrow past the first page of 5 rows.
            for _ in range(12):
                await pilot.press("down")
            await pilot.pause()
            await pilot.pause()

            assert chat._prompt_search_index == 12
            mounted = {option.index for option in panel._options}
            assert chat._prompt_search_index in mounted
            selected = [
                o for o in panel._options if o.index == chat._prompt_search_index
            ]
            assert selected[0].is_selected

            # Enter inserts the exact windowed prompt.
            await pilot.press("enter")
            await pilot.pause()
            assert chat._text_area is not None
            assert chat._text_area.text == "prompt 17"  # newest-first: 29-12

    async def test_empty_state_reopens_cleanly_after_each_hide(self, tmp_path) -> None:
        """Empty -> hide cycles must not accumulate orphaned empty rows."""
        from textual.widgets import Static

        from deepagents_code.tui.widgets.prompt_search import PromptSearchOption

        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = tmp_path / "history.jsonl"
            self._seed_history(chat, ["hello world"])
            await pilot.pause()

            for _ in range(3):
                chat.open_prompt_search()
                await pilot.pause()
                await pilot.pause()
                await pilot.press("z")
                await pilot.pause()
                await pilot.pause()
                await pilot.press("escape")
                await pilot.pause()

            panel = chat._prompt_search
            assert panel is not None
            results = panel.query_one("#prompt-search-results")
            empty_rows = [
                child
                for child in results.children
                if isinstance(child, Static)
                and not isinstance(child, PromptSearchOption)
            ]
            # Exactly one: `<= 1` also passes when the row vanishes entirely,
            # which is the other half of the bug this locks in.
            assert len(empty_rows) == 1

    async def test_unreadable_history_is_not_reported_as_empty(
        self, tmp_path: Path
    ) -> None:
        """An unreadable history file must not claim the user has no prompts."""
        from textual.widgets import Static

        from deepagents_code.tui.widgets.prompt_search import PromptSearchOption

        # A directory in place of the file is an OSError on read, the same path
        # permissions and encoding failures take.
        history_file = tmp_path / "history.jsonl"
        history_file.mkdir()
        app = _RecordingApp()
        async with app.run_test() as pilot:
            chat = app.query_one(ChatInput)
            chat._history.history_file = history_file
            # Nothing cached in memory, so the read failure is the only reason
            # the list comes back empty.
            chat._history._entries = []
            await pilot.pause()

            chat.open_prompt_search()
            await pilot.pause()
            await pilot.pause()

            panel = chat._prompt_search
            assert panel is not None
            results = panel.query_one("#prompt-search-results")
            messages = [
                str(child.render())
                for child in results.children
                if isinstance(child, Static)
                and not isinstance(child, PromptSearchOption)
            ]
            assert messages
            assert "Could not read prompt history" in messages[0]
            assert "No prompts yet" not in messages[0]


class _Picture(NamedTuple):
    """What the terminal shows of the chat input."""

    prompt: str | None
    draft: str | None
    popup_height: int
    rows: tuple[tuple[str, str] | None, ...]
    """Text and background of each popup row, or `None` for a row not drawn yet."""


class _Paints:
    """Records what each widget draws, as a stand-in for the terminal.

    A paint redraws only the widgets that changed. The terminal therefore shows
    what each widget drew last, and `frames` holds that picture for each paint.
    """

    def __init__(self, chat: ChatInput, monkeypatch: pytest.MonkeyPatch) -> None:
        self._prompt = chat.query_one("#prompt", Static)
        self._draft = chat.query_one(ChatTextArea)
        self._popup = chat.query_one(CompletionPopup)
        self._drawn: dict[Widget, tuple[str, str]] = {}
        self._frame_layout: tuple[int, tuple[CompletionOption, ...]] | None = None
        self.frames: list[_Picture] = []
        render = Widget.render_lines

        def render_lines(widget: Widget, crop: Region) -> list[Strip]:
            strips = render(widget, crop)
            self._record(widget, strips)
            return strips

        monkeypatch.setattr(Widget, "render_lines", render_lines)

    def _record(self, widget: Widget, strips: list[Strip]) -> None:
        text = "\n".join(strip.text.rstrip() for strip in strips)
        cell = next(iter(strips[0]), None) if strips else None
        style = cell.style if cell is not None else None
        background = style.bgcolor.name if style and style.bgcolor else ""
        self._drawn[widget] = (text, background)
        if self._frame_layout is None:
            # One paint draws all of its widgets in one event-loop callback, so
            # the frame is complete when the next callback runs.
            self._frame_layout = self._layout()
            asyncio.get_running_loop().call_soon(self._end_frame)

    def _layout(self) -> tuple[int, tuple[CompletionOption, ...]]:
        """Return the popup height on screen and the rows the popup holds."""
        return self._popup.region.height, tuple(self._popup.query(CompletionOption))

    def _end_frame(self) -> None:
        layout, self._frame_layout = self._frame_layout, None
        if layout is not None:
            self.frames.append(self._picture(layout))

    def _picture(self, layout: tuple[int, tuple[CompletionOption, ...]]) -> _Picture:
        height, options = layout
        rows = tuple(self._drawn.get(option) for option in options) if height else ()
        return _Picture(self.text(self._prompt), self.text(self._draft), height, rows)

    def text(self, widget: Widget) -> str | None:
        """Return the text `widget` drew last, or `None` if it never drew."""
        drawn = self._drawn.get(widget)
        return None if drawn is None else drawn[0]

    def picture(self) -> _Picture:
        """Return what the terminal shows now."""
        return self._picture(self._layout())

    def take_frames(self) -> list[_Picture]:
        """Return the picture of each paint since the last call."""
        self._end_frame()
        frames, self.frames = self.frames, []
        return frames


async def _watch_paints(
    app: App[None], pilot: Pilot[None], monkeypatch: pytest.MonkeyPatch
) -> _Paints:
    """Record the paints of a settled app, starting from a full repaint.

    Returns:
        The recorder, after each visible widget drew once.
    """
    chat = app.query_one(ChatInput)
    # A blinking cursor paints on its own schedule. Without it, each paint
    # belongs to the key under test.
    chat.set_cursor_blink(blink=False)
    # The timeout ends a hold whose release was lost. A long one keeps it from
    # hiding such a loss: the test then sees a screen that does not repaint.
    monkeypatch.setattr(chat_input_module, "_PAINT_HOLD_TIMEOUT_SECONDS", 60.0)
    await _pause_for_strip(pilot)
    paints = _Paints(chat, monkeypatch)
    app.screen.refresh()
    await _pause_for_strip(pilot)
    return paints


async def _press_and_watch(
    pilot: Pilot[None], paints: _Paints, key: str
) -> tuple[_Picture, list[_Picture], _Picture]:
    """Press `key` and wait for the app to settle.

    Returns:
        The picture before the key, the picture of each paint, and the picture
        after the key.
    """
    before = paints.picture()
    paints.take_frames()
    await pilot.press(key)
    await _pause_for_strip(pilot)
    return before, paints.take_frames(), paints.picture()


def _assert_no_partial_picture(
    key: str, before: _Picture, frames: list[_Picture], after: _Picture
) -> None:
    """Assert that `key` took the terminal from `before` to `after` in one step."""
    assert frames, f"{key!r} painted nothing"
    assert frames[-1] == after, f"{key!r} left a change unpainted"
    partial = [frame for frame in frames if frame not in (before, after)]
    assert not partial, f"{key!r} painted a half-done step: {partial}"


def _highlighted_label(picture: _Picture) -> str:
    """Return the first word of the one popup row with its own background."""
    rows = [row for row in picture.rows if row is not None]
    backgrounds = [background for _, background in rows]
    highlighted = [
        text for text, background in rows if backgrounds.count(background) == 1
    ]
    assert len(highlighted) == 1, f"expected one highlighted row: {rows}"
    return highlighted[0].split()[0]


async def _popup_picture(
    monkeypatch: pytest.MonkeyPatch, *, text: str = "", keys: tuple[str, ...] = ()
) -> _Picture:
    """Insert `text` in a new app, then press `keys`.

    Returns:
        The settled picture.
    """
    app = _ChatInputTestApp()
    with monkeypatch.context() as patcher:
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, patcher)
            if text:
                app.query_one(ChatTextArea).insert(text)
                await _pause_for_strip(pilot)
            for key in keys:
                await pilot.press(key)
            await _pause_for_strip(pilot)
            return paints.picture()


_FILE_MENU_FILES = ["alpha.py", "alto.py", "beta.py", "gamma.py", "omega.py"]
"""Project files for the `@` menu tests. Each typed key changes the matches."""


class _FileMenuApp(App[None]):
    """App whose chat input completes `@` mentions from a given directory."""

    def __init__(self, cwd: Path) -> None:
        super().__init__()
        self._cwd = cwd

    def compose(self) -> ComposeResult:
        yield ChatInput(cwd=self._cwd, id="chat-input")


async def _open_file_menu(
    app: _FileMenuApp, pilot: Pilot[None], monkeypatch: pytest.MonkeyPatch
) -> _Paints:
    """Type `@` once the file index is warm.

    Returns:
        The recorder, with the file menu open.
    """
    await app.query_one(ChatInput).workers.wait_for_complete()
    paints = await _watch_paints(app, pilot, monkeypatch)
    await pilot.press("@")
    await _pause_for_strip(pilot)
    assert paints.picture().rows, "the file menu did not open"
    return paints


class TestCompletionPopupFrames:
    """A key must not paint the new draft above the old completion popup.

    The draft changes at once, but the popup is rebuilt a few message-loop
    passes later. `ChatInput` holds the paint in between, so the terminal goes
    from one finished picture to the next.
    """

    async def test_slash_menu_key_paints_no_partial_picture(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Opening the `/` menu and filtering it shows no half-done step.

        The keys make the popup appear, then give it shorter and longer lists.
        """
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            for key in ("/", "h", "e", "l", "backspace", "backspace", "m", "o"):
                before, frames, after = await _press_and_watch(pilot, paints, key)
                assert after.rows, f"{key!r} closed the menu"
                _assert_no_partial_picture(key, before, frames, after)

    async def test_file_menu_key_paints_no_partial_picture(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Filtering the `@` menu, then closing it, shows no half-done step."""
        monkeypatch.setattr(
            autocomplete_module, "_get_project_files", lambda _root: _FILE_MENU_FILES
        )
        app = _FileMenuApp(tmp_path)
        async with app.run_test() as pilot:
            paints = await _open_file_menu(app, pilot, monkeypatch)
            for key in ("a", "l", "backspace", "backspace", "g", "x"):
                before, frames, after = await _press_and_watch(pilot, paints, key)
                _assert_no_partial_picture(key, before, frames, after)

            assert not after.rows, "no file matches `@gx`, so the menu must close"

    @pytest.mark.parametrize("index", ["large", "cold"])
    async def test_slow_file_search_does_not_delay_the_typed_character(
        self, index: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A key is painted before a file search that can take long.

        The search runs on the event loop. It scores every indexed path, and
        with a cold index it lists the project files first. A hold would make
        the typed character wait for all of that.
        """
        monkeypatch.setattr(
            autocomplete_module, "_get_project_files", lambda _root: _FILE_MENU_FILES
        )
        app = _FileMenuApp(tmp_path)
        async with app.run_test() as pilot:
            paints = await _open_file_menu(app, pilot, monkeypatch)
            controller = app.query_one(ChatInput)._file_controller
            if index == "large":
                limit = len(_FILE_MENU_FILES) - 1
                monkeypatch.setattr(chat_input_module, "_PAINT_HOLD_MAX_FILES", limit)
            else:
                controller.refresh_cache()
            search = controller.on_text_changed
            drafts_on_screen: list[str | None] = []

            def watched_search(text: str, cursor_index: int) -> None:
                drafts_on_screen.append(paints.picture().draft)
                search(text, cursor_index)

            monkeypatch.setattr(controller, "on_text_changed", watched_search)
            await pilot.press("a")
            await _pause_for_strip(pilot)

        assert drafts_on_screen == ["@a"]

    async def test_reused_rows_show_the_same_as_new_rows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows reused across keys match a popup that is built in one step.

        `down` moves the highlight off the first row and the next key puts it
        back. A reused row that kept its old text or highlight would differ.
        """
        typed = await _popup_picture(monkeypatch, keys=("/", "h", "e", "down", "l"))
        inserted = await _popup_picture(monkeypatch, text="/hel")

        assert typed.rows
        assert typed == inserted

    @pytest.mark.parametrize(
        "keys",
        [("/", "h", "e", "down", "l"), ("/", "h", "e", "down", "l", "down")],
        ids=["highlight-reset-by-key", "highlight-moved-again"],
    )
    async def test_tab_applies_the_highlighted_row_after_reuse(
        self, keys: tuple[str, ...], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """After rows are reused, `tab` applies the row that shows the highlight."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            for key in keys:
                await pilot.press(key)
            await _pause_for_strip(pilot)
            label = _highlighted_label(paints.picture())

            await pilot.press("tab")
            await _pause_for_strip(pilot)

            assert app.query_one(ChatTextArea).text.strip() == label


class _PaintProbeApp(App[None]):
    """App with a widget beside the chat input that shows whether paints run."""

    def compose(self) -> ComposeResult:
        yield Static("idle", id="probe")
        yield ChatInput(id="chat-input")


class _ProbeModal(ModalScreen[None]):
    """Modal with one widget that shows whether paints run."""

    def compose(self) -> ComposeResult:
        yield Static("idle", id="modal-probe")


class TestCompletionPaintHoldRelease:
    """The paint hold for the completion popup must always end.

    A hold that stays open stops every paint, which freezes the whole app.
    """

    async def test_lost_release_ends_at_the_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An edit whose change event never arrives is still painted."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            monkeypatch.setattr(chat_input_module, "_PAINT_HOLD_TIMEOUT_SECONDS", 0.01)
            await pilot.press("/")
            await _pause_for_strip(pilot)
            text_area = app.query_one(ChatTextArea)

            # `ChatInput` ends the hold when it handles the change event. With
            # the event blocked, only the timeout is left.
            with text_area.prevent(TextArea.Changed):
                text_area.insert("h")
            await pilot.pause(0.1)

            assert paints.text(text_area) == "h"

    async def test_removed_chat_input_ends_the_hold(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The rest of the app paints after a chat input is removed mid-hold."""
        app = _PaintProbeApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            await pilot.press("/")
            await _pause_for_strip(pilot)
            text_area = app.query_one(ChatTextArea)
            probe = app.query_one("#probe", Static)

            with text_area.prevent(TextArea.Changed):
                text_area.insert("h")
            await app.query_one(ChatInput).remove()
            probe.update("painted")
            await _pause_for_strip(pilot)

            assert paints.text(probe) == "painted"

    async def test_modal_opened_during_a_hold_paints(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A modal that opens right after a menu key still repaints."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            await pilot.press("/")
            await _pause_for_strip(pilot)

            app.query_one(ChatTextArea).insert("h")
            modal = _ProbeModal()
            await app.push_screen(modal)
            await _pause_for_strip(pilot)
            probe = modal.query_one("#modal-probe", Static)
            probe.update("painted")
            await _pause_for_strip(pilot)

            assert paints.text(probe) == "painted"

    async def test_keys_in_one_burst_end_on_the_finished_picture(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two keys that arrive together end on the popup for the full draft."""
        app = _ChatInputTestApp()
        async with app.run_test() as pilot:
            paints = await _watch_paints(app, pilot, monkeypatch)
            for key in ("/", "h", "e"):
                await pilot.press(key)
            await _pause_for_strip(pilot)
            one_by_one = paints.picture()
            for key in ("backspace", "backspace"):
                await pilot.press(key)
            await _pause_for_strip(pilot)

            app.post_message(events.Key("h", "h"))
            app.post_message(events.Key("e", "e"))
            await _pause_for_strip(pilot)

            assert one_by_one.rows
            assert paints.picture() == one_by_one
