"""Tests for modal Vim keybindings across chat input, inline prompts, and app."""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING

from textual.app import App, ComposeResult
from textual.widgets import Static

from deepagents_code.app import (
    DeepAgentsApp,
    _load_vim_mode,
    _save_vim_mode_result,
)
from deepagents_code.tui.widgets._inline_prompt import InlinePromptTextArea
from deepagents_code.tui.widgets._vim import VimMode
from deepagents_code.tui.widgets.chat_input import ChatInput, ChatTextArea
from deepagents_code.tui.widgets.goal_review import GoalReviewTextArea

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class _ChatInputHost(App[None]):
    """Minimal app hosting a single `ChatInput` for Vim keybinding tests."""

    def __init__(self, history_file: Path, *, vim_mode: bool = True) -> None:
        super().__init__()
        self._history_file = history_file
        self.vim_mode = vim_mode
        self.submitted: list[tuple[str, str]] = []

    def compose(self) -> ComposeResult:
        yield ChatInput(
            id="input-area",
            history_file=self._history_file,
            defer_cache_warmers=True,
        )

    def on_chat_input_submitted(self, event: ChatInput.Submitted) -> None:
        self.submitted.append((event.value, event.mode))


class _InlineHost(App[None]):
    """Minimal app hosting an `InlinePromptTextArea` with Vim mode enabled."""

    def __init__(self, *, vim_mode: bool = True) -> None:
        super().__init__()
        self.vim_mode = vim_mode
        self.submitted: list[str] = []

    def compose(self) -> ComposeResult:
        yield InlinePromptTextArea(id="prompt")

    def on_inline_prompt_text_area_submitted(
        self, event: InlinePromptTextArea.Submitted
    ) -> None:
        self.submitted.append(event.value)


class _GoalEditHost(App[None]):
    """Minimal app hosting a `GoalReviewTextArea` to test Escape sequencing."""

    def __init__(self, *, vim_mode: bool = True) -> None:
        super().__init__()
        self.vim_mode = vim_mode
        self.cancelled = False

    def compose(self) -> ComposeResult:
        yield GoalReviewTextArea(id="goal-edit")

    def on_goal_review_text_area_cancel_edit(
        self,
        event: GoalReviewTextArea.CancelEdit,  # noqa: ARG002
    ) -> None:
        self.cancelled = True


class TestVimMotionsAndModes:
    """Verify mode transitions, cursor clamping, motions, and counts."""

    async def test_disabled_by_default_does_not_intercept_keys(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=False)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            assert ta.vim_enabled is False
            assert ta.vim_mode is None
            await pilot.press("h", "i", "escape", "x")
            assert ta.text == "hix"

    async def test_insert_normal_entry_commands_and_css_classes(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            assert ta.vim_mode == VimMode.INSERT
            assert ta.has_class("vim-insert")

            await pilot.press("h", "e", "l", "l", "o", "escape")
            assert ta.vim_mode == VimMode.NORMAL
            assert ta.has_class("vim-normal")
            assert ta.cursor_location == (0, 4)

            # Unrecognized printable keys in Normal mode are swallowed.
            await pilot.press("q", "z")
            assert ta.text == "hello"

            # `A` appends at end of line.
            await pilot.press("A", "!", "escape")
            assert ta.text == "hello!"

            # `I` inserts at first non-blank character.
            ta.text = "  hello"
            ta.move_cursor((0, 6))
            await pilot.press("I", ">", "escape")
            assert ta.text == "  >hello"

            # `o` opens line below, `O` opens line above.
            await pilot.press("o", "b", "e", "l", "o", "w", "escape")
            await pilot.press("O", "m", "i", "d", "escape")
            assert ta.text == "  >hello\nmid\nbelow"

    async def test_word_line_document_find_and_bracket_motions(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            ta.text = "  alpha beta-gamma delta\nsecond (nested [x]) line\nthird"
            await pilot.press("escape")
            ta.move_cursor((0, 0))

            await pilot.press("^")
            assert ta.cursor_location == (0, 2)

            await pilot.press("w")
            assert ta.cursor_location == (0, 8)

            await pilot.press("W")
            assert ta.cursor_location == (0, 19)

            await pilot.press("b")
            assert ta.cursor_location == (0, 13)

            await pilot.press("B")
            assert ta.cursor_location == (0, 8)

            await pilot.press("e")
            assert ta.cursor_location == (0, 11)

            await pilot.press("0")
            assert ta.cursor_location == (0, 0)

            await pilot.press("$")
            assert ta.cursor_location == (0, 23)

            # `G` jumps to last line, `gg` jumps to first line, `2G` to line 2.
            await pilot.press("G")
            assert ta.cursor_location == (2, 0)
            await pilot.press("g", "g")
            assert ta.cursor_location == (0, 2)
            await pilot.press("2", "G")
            assert ta.cursor_location == (1, 0)

            # `%` scans forward on line to `(` and jumps to matching `)`.
            await pilot.press("%")
            assert ta.cursor_location == (1, 18)
            await pilot.press("%")
            assert ta.cursor_location == (1, 7)

            # `f`, `;`, `,`, `t`, `F` character finds.
            ta.move_cursor((0, 0))
            await pilot.press("f", "a")
            assert ta.cursor_location == (0, 2)
            await pilot.press(";")
            assert ta.cursor_location == (0, 6)
            await pilot.press(",")
            assert ta.cursor_location == (0, 2)
            await pilot.press("t", "b")
            assert ta.cursor_location == (0, 7)


class TestVimOperatorsAndEditing:
    """Verify operators, text objects, yank/put, undo/redo, and dot-repeat."""

    async def test_delete_change_yank_put_and_shorthands(self, tmp_path: Path) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            ta.text = "one two three"
            await pilot.press("escape")
            ta.move_cursor((0, 0))

            # `dw` deletes word + trailing space.
            await pilot.press("d", "w")
            assert ta.text == "two three"

            # `cw` changes only the word, preserving trailing space.
            await pilot.press("c", "w", "T", "W", "O", "escape")
            assert ta.text == "TWO three"

            # `cw` on a single-character word changes only that character.
            ta.text = "a b c"
            ta.move_cursor((0, 0))
            await pilot.press("c", "w", "X", "escape")
            assert ta.text == "X b c"

            # `D` deletes to end of line; `p` pastes charwise after cursor.
            ta.text = "hello world"
            ta.move_cursor((0, 5))
            await pilot.press("D")
            assert ta.text == "hello"
            await pilot.press("p")
            assert ta.text == "hello world"

            # `x`, `X`, `r`, `~`.
            ta.text = "abCd"
            ta.move_cursor((0, 1))
            await pilot.press("x")
            assert ta.text == "aCd"
            await pilot.press("r", "Z")
            assert ta.text == "aZd"
            await pilot.press("~")
            assert ta.text == "azd"
            await pilot.press("X")
            assert ta.text == "ad"

    async def test_change_on_blank_line_starts_insert(self, tmp_path: Path) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()
            await pilot.press("escape")

            # Staying in Normal mode would run the typed words as commands.
            for keys in ("C", "cw", "cW", "c$", "c0", "ch", "cl", "ciw", "ciW"):
                for text, row, expected in (
                    ("one\n\ntwo", 1, "one\nadd\ntwo"),
                    ("", 0, "add"),
                ):
                    ta.text = text
                    ta.move_cursor((row, 0))
                    await pilot.press(*keys)
                    assert ta.vim_mode == VimMode.INSERT, (keys, text)
                    await pilot.press("a", "d", "d", "escape")
                    assert ta.text == expected, (keys, text)

            ta.text = ""
            ta.move_cursor((0, 0))
            for obj in ("w", "W"):
                await pilot.press("c", "a", obj)
                assert ta.vim_mode == VimMode.NORMAL
                assert ta.text == ""

            # `.` repeats the change on another blank line.
            ta.text = "\n\nend"
            ta.move_cursor((0, 0))
            await pilot.press("c", "w", "h", "i", "escape", "j", "full_stop")
            assert ta.text == "hi\nhi\nend"

            # Nothing was removed, so the last yank is still there to paste.
            ta.text = "keep\n"
            ta.move_cursor((0, 0))
            await pilot.press("y", "w", "j", "C", "escape", "p")
            assert ta.text == "keep\nkeep"

            # Like Vim, `cb` has nowhere to go at the start and does nothing.
            ta.text = "one"
            ta.move_cursor((0, 0))
            await pilot.press("c", "b")
            assert ta.vim_mode == VimMode.NORMAL
            assert ta.text == "one"

    async def test_linewise_dd_yy_cc_join_and_put(self, tmp_path: Path) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            ta.text = "first\nsecond\nthird"
            await pilot.press("escape")
            ta.move_cursor((1, 0))

            # `dd` deletes linewise; `P` pastes above.
            await pilot.press("d", "d")
            assert ta.text == "first\nthird"
            await pilot.press("P")
            assert ta.text == "first\nsecond\nthird"

            # `yy` + `p` duplicates line below.
            ta.move_cursor((0, 0))
            await pilot.press("y", "y", "p")
            assert ta.text == "first\nfirst\nsecond\nthird"

            # `J` joins lines with a space.
            ta.move_cursor((0, 0))
            await pilot.press("J")
            assert ta.text == "first first\nsecond\nthird"

            # `2dd` deletes two lines.
            await pilot.press("2", "d", "d")
            assert ta.text == "third"

            # `cc` clears line and enters Insert mode.
            await pilot.press("c", "c", "n", "e", "w", "escape")
            assert ta.text == "new"

    async def test_text_objects(self, tmp_path: Path) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()
            await pilot.press("escape")

            # `ciw` inside word.
            ta.text = "foo bar baz"
            ta.move_cursor((0, 5))
            await pilot.press("c", "i", "w", "Q", "U", "X", "escape")
            assert ta.text == "foo QUX baz"

            # `daw` deletes word and surrounding space.
            ta.move_cursor((0, 5))
            await pilot.press("d", "a", "w")
            assert ta.text == "foo baz"

            # `di"` and `da"`.
            ta.text = 'say "hello world" now'
            ta.move_cursor((0, 8))
            await pilot.press("d", "i", '"')
            assert ta.text == 'say "" now'
            await pilot.press("d", "a", '"')
            assert ta.text == "say  now"

            # Nested `ci(` and `da(`.
            ta.text = "fn(a, (b + c))"
            ta.move_cursor((0, 8))
            await pilot.press("c", "i", "(", "1", "escape")
            assert ta.text == "fn(a, (1))"
            await pilot.press("d", "a", "(")
            assert ta.text == "fn(a, )"

    async def test_undo_redo_and_dot_repeat(self, tmp_path: Path) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            ta.text = "alpha beta gamma"
            await pilot.press("escape")
            ta.move_cursor((0, 0))

            await pilot.press("d", "w")
            assert ta.text == "beta gamma"

            # `.` repeats `dw`.
            await pilot.press(".")
            assert ta.text == "gamma"

            # `u` undoes one step at a time, `ctrl+r` redoes.
            await pilot.press("u")
            assert ta.text == "beta gamma"
            await pilot.press("u")
            assert ta.text == "alpha beta gamma"
            await pilot.press("ctrl+r")
            assert ta.text == "beta gamma"

            # `.` repeats insert-mode `cw` edits.
            ta.text = "cat dog bird"
            ta.move_cursor((0, 0))
            await pilot.press("c", "w", "p", "e", "t", "escape")
            assert ta.text == "pet dog bird"
            await pilot.press("w", ".")
            assert ta.text == "pet pet bird"


class TestVimVisualModes:
    """Verify charwise Visual (`v`) and Visual-Line (`V`) selection & ops."""

    async def test_visual_charwise_and_linewise_operations(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            ta.text = "hello world\nsecond line\nthird line"
            await pilot.press("escape")
            ta.move_cursor((0, 0))

            # `ve` selects "hello", `~` toggles case and returns to Normal.
            await pilot.press("v", "e")
            assert ta.vim_mode == VimMode.VISUAL
            assert ta.has_class("vim-visual")
            await pilot.press("~")
            assert ta.vim_mode == VimMode.NORMAL
            assert ta.text.startswith("HELLO world")

            # `v` + text object `iw` + `d` deletes the word.
            ta.move_cursor((0, 7))
            await pilot.press("v", "i", "w", "d")
            assert ta.text.startswith("HELLO \n")

            # `Vj` selects two lines, `d` deletes them linewise.
            ta.move_cursor((0, 0))
            await pilot.press("V", "j")
            assert ta.vim_mode == VimMode.VISUAL_LINE
            await pilot.press("d")
            assert ta.vim_mode == VimMode.NORMAL
            assert ta.text == "third line"


class TestVimPromptIntegration:
    """Verify submit, history navigation, mode prefixes, and inline prompts."""

    async def test_enter_in_normal_mode_submits_and_resets_to_insert(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            await pilot.press("h", "e", "l", "l", "o", "escape")
            assert ta.vim_mode == VimMode.NORMAL

            await pilot.press("enter")
            await pilot.pause()
            assert app.submitted == [("hello", "normal")]
            assert ta.text == ""
            assert ta.vim_mode == VimMode.INSERT

    async def test_k_and_j_navigate_history_in_normal_mode(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            # Submit two prompts to populate history.
            await pilot.press("f", "i", "r", "s", "t", "enter")
            await pilot.pause()
            await pilot.press("s", "e", "c", "o", "n", "d", "enter")
            await pilot.pause()

            # Enter Normal mode and browse history with `k`, `k`, `j`.
            await pilot.press("escape", "k")
            await pilot.pause()
            assert ta.text == "second"
            assert ta.vim_mode == VimMode.NORMAL

            await pilot.press("k")
            await pilot.pause()
            assert ta.text == "first"
            assert ta.vim_mode == VimMode.NORMAL

            await pilot.press("j")
            await pilot.pause()
            assert ta.text == "second"
            assert ta.vim_mode == VimMode.NORMAL

    async def test_normal_mode_does_not_trigger_slash_or_bang_prefix(
        self, tmp_path: Path
    ) -> None:
        app = _ChatInputHost(tmp_path / "history.jsonl", vim_mode=True)
        async with app.run_test() as pilot:
            chat_input = app.query_one(ChatInput)
            ta = app.query_one(ChatTextArea)
            ta.focus()
            await pilot.pause()

            await pilot.press("escape", "/", "!")
            await pilot.pause()
            assert chat_input.mode == "normal"
            assert ta.text == ""

            # In Insert mode, `/` still enters command mode.
            await pilot.press("i", "/")
            await pilot.pause()
            assert chat_input.mode == "command"

    async def test_inline_prompt_and_goal_review_escape_sequencing(self) -> None:
        inline_app = _InlineHost(vim_mode=True)
        async with inline_app.run_test() as pilot:
            ta = inline_app.query_one(InlinePromptTextArea)
            ta.focus()
            await pilot.pause()

            await pilot.press("a", "b", "c", "escape", "x", "enter")
            await pilot.pause()
            assert inline_app.submitted == ["ab"]
            assert ta.vim_mode == VimMode.INSERT

        goal_app = _GoalEditHost(vim_mode=True)
        async with goal_app.run_test() as pilot:
            ta = goal_app.query_one(GoalReviewTextArea)
            ta.focus()
            await pilot.pause()

            # First Escape exits Insert -> Normal without cancelling edit.
            await pilot.press("h", "i", "escape")
            await pilot.pause()
            assert ta.vim_mode == VimMode.NORMAL
            assert goal_app.cancelled is False

            # Second Escape in Normal mode cancels edit.
            await pilot.press("escape")
            await pilot.pause()
            assert goal_app.cancelled is True


class TestVimAppPreferenceAndIntegration:
    """Verify config persistence, `/vim` toggle, status bar, Escape, and Ctrl+R."""

    def test_load_default_config_env_and_save_roundtrip(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = tmp_path / "config.toml"
        monkeypatch.setattr("deepagents_code.model_config.DEFAULT_CONFIG_PATH", config)
        monkeypatch.delenv("DEEPAGENTS_CODE_VIM_MODE", raising=False)

        assert _load_vim_mode() is False

        config.write_text('[ui]\ntheme = "langchain"\n')
        assert _save_vim_mode_result(True).ok is True
        assert _load_vim_mode() is True
        data = tomllib.loads(config.read_text())
        assert data["ui"]["theme"] == "langchain"
        assert data["ui"]["vim_mode"] is True

        # Env var overrides saved config.
        monkeypatch.setenv("DEEPAGENTS_CODE_VIM_MODE", "0")
        assert _load_vim_mode() is False

        # Invalid/empty env var falls back to saved config.
        monkeypatch.setenv("DEEPAGENTS_CODE_VIM_MODE", "maybe")
        assert _load_vim_mode() is True
        monkeypatch.setenv("DEEPAGENTS_CODE_VIM_MODE", "")
        assert _load_vim_mode() is True

        monkeypatch.delenv("DEEPAGENTS_CODE_VIM_MODE", raising=False)
        assert _save_vim_mode_result(False).ok is True
        assert _load_vim_mode() is False

    async def test_vim_slash_command_status_bar_escape_and_ctrl_r(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        config = tmp_path / "config.toml"
        monkeypatch.setattr("deepagents_code.model_config.DEFAULT_CONFIG_PATH", config)
        monkeypatch.delenv("DEEPAGENTS_CODE_VIM_MODE", raising=False)

        app = DeepAgentsApp()
        assert app.vim_mode is False

        async with app.run_test() as pilot:
            await pilot.pause()
            ta = app.query_one("#chat-input", ChatTextArea)
            badge = app.query_one("#vim-mode-indicator", Static)
            assert badge.has_class("hidden")

            # Toggle on via `/vim`.
            await app._handle_command("/vim")
            await pilot.pause()
            assert app.vim_mode is True
            assert ta.vim_mode == VimMode.INSERT
            assert badge.has_class("insert")
            assert str(badge.render()) == "INSERT"

            # Type text and press Escape: transitions to Normal without arming
            # the app's double-Esc clear-input sequence.
            ta.focus()
            await pilot.pause()
            await pilot.press("h", "e", "l", "l", "o", "escape")
            await pilot.pause()
            assert ta.vim_mode == VimMode.NORMAL
            assert app._clear_input_pending is False
            assert badge.has_class("normal")
            assert str(badge.render()) == "NORMAL"

            # Pending operator `d` consumes Escape without triggering interrupt.
            await pilot.press("d", "escape")
            await pilot.pause()
            assert ta.vim_mode == VimMode.NORMAL
            assert app._clear_input_pending is False

            # Delete with `x`, undo with `u`, redo with `ctrl+r` (does not open
            # inline prompt search in Normal mode).
            await pilot.press("x")
            assert ta.text == "hell"
            await pilot.press("u")
            assert ta.text == "hello"
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert ta.text == "hell"
            assert app._inline_prompt_search_active() is False

            # Visual mode updates the status bar badge.
            await pilot.press("v")
            await pilot.pause()
            assert str(badge.render()) == "VISUAL"
            await pilot.press("V")
            await pilot.pause()
            assert str(badge.render()) == "V-LINE"
            await pilot.press("escape")
            await pilot.pause()
            assert str(badge.render()) == "NORMAL"

            # Escape in Normal mode with nothing pending falls through to app
            # interrupt (arms double-Esc clear on non-empty draft).
            await pilot.press("escape")
            await pilot.pause()
            assert app._clear_input_pending is True

            # Toggle off via `/vim`.
            await app._handle_command("/vim")
            await pilot.pause()
            assert app.vim_mode is False
            assert badge.has_class("hidden")
