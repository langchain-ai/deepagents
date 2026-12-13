"""Tests for the Textual keyboard parser monkey-patch.

See `_textual_patches.py` and Textualize/textual#6378.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from textual import events
from textual._xterm_parser import XTermParser
from textual.app import App, ComposeResult
from textual.containers import Container, Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Offset
from textual.layouts.stream import StreamLayout
from textual.widgets import Markdown, Static

from deepagents_code import _textual_patches  # triggers patch
from deepagents_code.app import DeepAgentsApp
from deepagents_code.tui.widgets.diff import _DiffRowStatic
from deepagents_code.tui.widgets.messages import (
    AppMessage,
    AssistantMessage,
    UserMessage,
)

if TYPE_CHECKING:
    from textual.geometry import Region, Size
    from textual.pilot import Pilot
    from textual.widget import Widget


def _keys_for(sequence: str, *, alt: bool) -> list[tuple[str, str | None]]:
    parser = XTermParser.__new__(XTermParser)
    return [
        (event.key, event.character)
        for event in parser._sequence_to_key_events(sequence, alt=alt)
    ]


class SelectableTextApp(App[None]):
    def compose(self) -> ComposeResult:
        yield Static("alpha beta gamma", id="msg")


def test_ascii_mode_replaces_every_textual_border_glyph() -> None:
    code = (
        "import deepagents_code._textual_patches\n"
        "from textual._border import BORDER_CHARS, INVISIBLE_EDGE_TYPES\n"
        "ascii_border = BORDER_CHARS['ascii']\n"
        "assert all(border == ascii_border for name, border in "
        "BORDER_CHARS.items() if name not in {*INVISIBLE_EDGE_TYPES, 'blank'})\n"
        "assert all(not character.strip() for edge in BORDER_CHARS['blank'] "
        "for character in edge)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "DEEPAGENTS_CODE_UI_CHARSET_MODE": "ascii"},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


class SelectableDiffApp(App[None]):
    def compose(self) -> ComposeResult:
        yield _DiffRowStatic(
            Content(" 1 - removed word"), prefix_len=5, id="diff-before"
        )
        yield _DiffRowStatic(Content(" 1 + added word"), prefix_len=5, id="diff-row")


class SelectableMarkdownApp(App[None]):
    def compose(self) -> ComposeResult:
        yield Markdown("alpha **beta** gamma", id="msg")


class SelectableHistoryApp(App[None]):
    def compose(self) -> ComposeResult:
        with Vertical(id="history"):
            yield Static("first message", id="first")
            yield Static("second message", id="second")


class SelectableScrollApp(App[None]):
    CSS = "VerticalScroll { height: 8; }"

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="history"):
            for index in range(1, 31):
                yield Static(f"line{index:02d} content", id=f"row{index}")


async def _send_mouse(
    pilot: Pilot[None], event_type: type[events.MouseEvent], widget_id: str, x: int
) -> None:
    widget = pilot.app.query_one(widget_id)
    offset = widget.content_region.offset + Offset(x, 0)
    await pilot.app.on_event(event_type(None, *offset, 0, 0, 1, False, False, False))
    await pilot.pause()


class TestPatchedWordSelection:
    @pytest.mark.parametrize(
        ("start", "end"),
        [("#diff-before", "#diff-row"), ("#diff-row", "#diff-before")],
    )
    async def test_triple_click_drag_keeps_diff_endpoint_at_source_start(
        self, start: str, end: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SelectableDiffApp, "CLICK_CHAIN_TIME_THRESHOLD", 60)
        app = SelectableDiffApp()
        async with app.run_test() as pilot:
            for _ in range(2):
                await _send_mouse(pilot, events.MouseDown, start, 8)
                await _send_mouse(pilot, events.MouseUp, start, 8)
            await _send_mouse(pilot, events.MouseDown, start, 8)
            await _send_mouse(pilot, events.MouseMove, end, 5)
            await _send_mouse(pilot, events.MouseUp, end, 5)

            assert app.screen.get_selected_text() == "removed word\nadded word"
            for row in app.query(_DiffRowStatic):
                assert app.screen.selections[row].get_span(0) == (5, -1)

    @pytest.mark.parametrize(("start", "end"), [(2, 4), (4, 2)])
    async def test_triple_click_drag_selects_whole_blocks(
        self, start: int, end: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SelectableScrollApp, "CLICK_CHAIN_TIME_THRESHOLD", 60)
        app = SelectableScrollApp()
        async with app.run_test(size=(40, 8)) as pilot:
            for _ in range(2):
                await _send_mouse(pilot, events.MouseDown, f"#row{start}", 8)
                await _send_mouse(pilot, events.MouseUp, f"#row{start}", 8)
            await _send_mouse(pilot, events.MouseDown, f"#row{start}", 8)
            assert app.screen.get_selected_text() == f"line{start:02d} content"

            await _send_mouse(pilot, events.MouseMove, f"#row{end}", 8)
            assert app.screen.get_selected_text() == (
                "line02 content\nline03 content\nline04 content"
            )
            await _send_mouse(pilot, events.MouseMove, "#row3", 8)
            expected = "\n".join(
                f"line{row:02d} content"
                for row in range(min(start, 3), max(start, 3) + 1)
            )
            await _send_mouse(pilot, events.MouseUp, "#row3", 8)
            assert app.screen.get_selected_text() == expected

            await _send_mouse(pilot, events.MouseDown, "#row1", 1)
            await _send_mouse(pilot, events.MouseMove, "#row1", 3)
            await _send_mouse(pilot, events.MouseUp, "#row1", 3)
            assert app.screen.get_selected_text() == "ine"

    async def test_double_click_drag_selects_whole_words(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(SelectableTextApp, "CLICK_CHAIN_TIME_THRESHOLD", 60)
        app = SelectableTextApp()
        async with app.run_test() as pilot:
            await _send_mouse(pilot, events.MouseDown, "#msg", 7)
            await _send_mouse(pilot, events.MouseUp, "#msg", 7)
            await _send_mouse(pilot, events.MouseDown, "#msg", 7)
            await _send_mouse(pilot, events.MouseMove, "#msg", 12)
            await _send_mouse(pilot, events.MouseUp, "#msg", 12)
            assert app.screen.get_selected_text() == "beta gamma"

    async def test_shift_click_extends_drag_selection_from_anchor(self) -> None:
        async with SelectableTextApp().run_test() as pilot:
            await pilot.mouse_down("#msg", offset=(0, 0))
            await pilot.mouse_up("#msg", offset=(4, 0))
            assert pilot.app.screen.get_selected_text() == "alpha"

            await pilot.click("#msg", offset=(11, 0), shift=True)

            assert pilot.app.screen.get_selected_text() == "alpha beta g"

    async def test_shift_click_preserves_backward_drag_anchor(self) -> None:
        async with SelectableTextApp().run_test() as pilot:
            await pilot.mouse_down("#msg", offset=(15, 0))
            await pilot.mouse_up("#msg", offset=(11, 0))
            assert pilot.app.screen.get_selected_text() == "gamma"

            await pilot.click("#msg", offset=(0, 0), shift=True)

            assert pilot.app.screen.get_selected_text() == "alpha beta gamma"

    async def test_shift_click_rejects_detached_markdown_anchor(self) -> None:
        async with SelectableMarkdownApp().run_test() as pilot:
            screen = pilot.app.screen
            document = pilot.app.query_one("#msg", Markdown)
            await pilot.mouse_down("#msg", offset=(15, 0))
            await pilot.mouse_up("#msg", offset=(11, 0))
            select_state = screen._select_state
            assert select_state is not None
            anchor_widget = select_state.start.content_widget
            assert anchor_widget is not None

            await document.update("replacement text")
            assert not anchor_widget.is_attached
            await pilot.click("#msg", offset=(0, 0), shift=True)

            assert screen.get_selected_text() is None

    async def test_shift_click_extends_from_anchor_after_scroll(self) -> None:
        async with SelectableScrollApp().run_test(size=(40, 8)) as pilot:
            await pilot.mouse_down("#row1", offset=(0, 0))
            await pilot.mouse_up("#row2", offset=(6, 0))
            history = pilot.app.query_one("#history", VerticalScroll)
            history.scroll_to(y=10, animate=False)
            await pilot.pause()

            await pilot.click("#row14", offset=(6, 0), shift=True)

            selected = pilot.app.screen.get_selected_text()
            assert selected is not None
            assert selected.startswith("line01 content")
            assert selected.endswith("line14")

    async def test_shift_click_ignores_unmodified_click(self) -> None:
        async with SelectableTextApp().run_test() as pilot:
            await pilot.mouse_down("#msg", offset=(0, 0))
            await pilot.mouse_up("#msg", offset=(4, 0))
            assert pilot.app.screen.get_selected_text() == "alpha"

            await pilot.click("#msg", offset=(11, 0))

            assert pilot.app.screen.get_selected_text() is None

    async def test_shift_click_extends_selection_across_widgets(self) -> None:
        async with SelectableHistoryApp().run_test() as pilot:
            await pilot.mouse_down("#first", offset=(6, 0))
            await pilot.mouse_up("#first", offset=(12, 0))
            assert pilot.app.screen.get_selected_text() == "message"

            await pilot.click("#second", offset=(6, 0), shift=True)

            assert pilot.app.screen.get_selected_text() == "message\nsecond"

    async def test_shift_click_without_selection_remains_unselected(self) -> None:
        async with SelectableTextApp().run_test() as pilot:
            await pilot.click("#msg", offset=(7, 0), shift=True)

            assert pilot.app.screen.get_selected_text() is None


class TestDetachedHitGuard:
    """Coverage of the Textualize/textual#6643 crash guard."""

    async def test_mouse_down_on_detached_widget_does_not_crash(self) -> None:
        """A press on a widget pruned since the last repaint must be ignored.

        `Markdown.update` — which `MarkdownStream` runs on every streaming
        assistant message — detaches its old blocks while the compositor still
        reports them as visible. `_detach` is exactly what Textual calls during
        that prune, so calling it directly pins the race window deterministically
        instead of spinning the event loop until it happens to be observed.
        Without the guard, `Screen._forward_event` raises `AttributeError` on the
        detached widget's `None` parent and takes the whole app down.
        """
        async with SelectableMarkdownApp().run_test() as pilot:
            screen = pilot.app.screen
            document = pilot.app.query_one("#msg", Markdown)
            paragraph = document.query("*").first()
            x = paragraph.region.x + 1
            y = paragraph.region.y
            assert screen._compositor.get_widget_and_offset_at(x, y)[0] is paragraph

            paragraph._detach()
            try:
                assert screen.get_widget_and_offset_at(x, y) == (None, None)
                screen._forward_event(
                    events.MouseDown(None, x, y, 0, 0, 1, False, False, False)
                )

                assert screen._select_state is None
            finally:
                # Textual's own teardown asserts every widget still has a
                # parent, so hand the simulated prune victim back to the DOM.
                paragraph._attach(document)

    async def test_attached_widget_hit_is_still_reported(self) -> None:
        """The guard must only drop detached hits, not live ones."""
        async with SelectableTextApp().run_test() as pilot:
            widget = pilot.app.query_one("#msg", Static)
            offset = widget.content_region.offset + Offset(2, 0)

            hit, hit_offset = pilot.app.screen.get_widget_and_offset_at(*offset)

            assert hit is widget
            assert hit_offset == Offset(2, 0)


def test_missing_shift_selection_internals_does_not_break_import() -> None:
    """Missing private classes must skip only the best-effort Shift patch."""
    code = (
        "import textual.selection\n"
        "del textual.selection.SelectEnd\n"
        "del textual.selection.SelectState\n"
        "import deepagents_code._textual_patches\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


class TestPatchedSequenceToKeyEvents:
    r"""Targeted coverage of the two interventions in the shim."""

    def test_kitty_extended_key_sequence_unchanged(self) -> None:
        r"""Regression guard: kitty `CSI 13;2u` must still decode natively.

        The patch only intercepts single-byte tuple mappings; extended
        key sequences are handled by the unmodified upstream path.
        """
        assert _keys_for("\x1b[13;2u", alt=False) == [("shift+enter", None)]

    def test_fast_path_double_escape_yields_alt_escape(self) -> None:
        r"""Pin the documented semantic: `\x1b\x1b` emits `alt+escape` immediately.

        Upstream Textual waits the full escape-delay before giving up; the
        fast path short-circuits with zero latency. Any refactor that breaks
        this should fail loudly rather than silently reverting the behavior.
        """
        assert _keys_for("\x1b\x1b", alt=False) == [("alt+escape", None)]

    @pytest.mark.parametrize(
        ("sequence", "key"),
        [
            # Plain press, no associated text.
            ("\x1b[57358u", "caps_lock"),
            # Conformant flags-25 form: modifier + associated text.
            ("\x1b[57358;1;65u", "caps_lock"),
            # Lock bit set in the modifier mask.
            ("\x1b[57358;65;65u", "caps_lock"),
            # Other modifier bits set alongside the lock key.
            ("\x1b[57358;64;65u", "caps_lock"),
            # Alternate-key sub-field (iTerm2): `unicode:shifted`.
            ("\x1b[57358:65;1;65u", "caps_lock"),
            # Event-type sub-field on the modifier field.
            ("\x1b[57358;1:1;65u", "caps_lock"),
            # Num Lock and Scroll Lock use the same encoding family.
            ("\x1b[57360;1;65u", "num_lock"),
            ("\x1b[57359;1;65u", "scroll_lock"),
        ],
    )
    def test_kitty_lock_keys_never_carry_text(self, sequence: str, key: str) -> None:
        r"""Lock keys must decode to a single character-less event.

        Under the kitty protocol with associated-text reporting, terminals
        (notably iTerm2) encode Caps Lock with the letter the next key would
        have produced. Without the patch Textual either types that letter or,
        when `:` sub-fields are present, leaks the raw sequence byte by byte.
        The patch collapses every lock-key sequence to a text-free event.
        """
        assert _keys_for(sequence, alt=False) == [(key, None)]

    def test_kitty_subfield_strip_preserves_normal_keys(self) -> None:
        r"""Alternate-key sub-fields on text keys still decode to the key.

        `CSI 97:65;1;65u` is the `a` key with shifted alternate `A`; only the
        primary code point and associated text matter to Textual. This guards
        against the sub-field strip swallowing real characters.
        """
        assert _keys_for("\x1b[97:65;1;65u", alt=False) == [("A", "A")]

    @pytest.mark.parametrize(
        ("sequence", "key"),
        [
            # `~`-terminated sequence (Delete) with an event-type `:` sub-field.
            ("\x1b[3:3~", "delete"),
            # Cursor key (letter terminator) with a `:` sub-field on the
            # modifier field.
            ("\x1b[1;5:1C", "ctrl+right"),
        ],
    )
    def test_kitty_subfield_strip_handles_non_u_terminators(
        self, sequence: str, key: str
    ) -> None:
        r"""Sub-field stripping covers `~` and letter terminators, not just `u`.

        `_KITTY_SUBFIELD_KEY` matches terminators `[u~ABCDEFHPQRS]`, so F-keys,
        arrows, and Insert/Delete carrying `:` sub-fields are normalized rather
        than leaked byte by byte. Every other test ends in `u`; this pins the
        non-`u` paths against a regex regression that would reintroduce the
        very byte-by-byte leak this patch exists to fix.
        """
        assert _keys_for(sequence, alt=False) == [(key, None)]

    @pytest.mark.parametrize(
        "sequence",
        [
            # iTerm2 Caps Lock toggle: bare upper-case code point, no fields.
            "\x1b[65u",
            # With an explicit "no modifiers" field (value 1).
            "\x1b[65;1u",
            # Upper-case letters across the ASCII range.
            "\x1b[90u",
            # Caps-lock bit present in the modifier mask, still no text.
            "\x1b[67;65u",
        ],
    )
    def test_iterm_caps_lock_toggle_inserts_nothing(self, sequence: str) -> None:
        r"""iTerm2's bare upper-case Caps Lock report must not type.

        iTerm2 encodes the Caps Lock toggle as the upper-case letter that
        would be produced next (`CSI 65 u` → 'A') rather than the kitty
        functional code, with no associated-text field. The kitty spec never
        emits an upper-case primary code point for a real press, so the patch
        treats it as the lock toggle and drops the character.
        """
        assert _keys_for(sequence, alt=False) == [("caps_lock", None)]

    @pytest.mark.parametrize(
        ("sequence", "expected"),
        [
            # Lower-case letters are always real text.
            ("\x1b[97u", [("a", "a")]),
            # Shift+A reported as lower-case primary + shift modifier.
            ("\x1b[97;2u", [("shift+a", None)]),
            # Upper-case primary WITH associated text is a real character
            # (e.g. caps-on typing): the text field disambiguates it.
            ("\x1b[65;1;65u", [("A", "A")]),
            ("\x1b[67;65;67u", [("C", "C")]),
            # Upper-case primary with a real modifier (ctrl) and no text is a
            # genuine press — the `_REAL_MODIFIER_MASK` guard must not drop it.
            ("\x1b[65;5u", [("ctrl+A", None)]),
        ],
    )
    def test_iterm_caps_lock_guard_preserves_real_keys(
        self, sequence: str, expected: list[tuple[str, str | None]]
    ) -> None:
        r"""The Caps Lock guard must not swallow genuine key presses.

        Only a bare upper-case primary code point with no real modifiers and
        no associated text is treated as the toggle; everything else decodes
        normally.
        """
        assert _keys_for(sequence, alt=False) == expected


class TestGutterClampWatcher:
    """Diff gutters stay outside selections from every selection-map update."""


class _TranscriptRow(Vertical):
    """Transcript row with a body and a footer, which counts its measurements."""

    DEFAULT_CSS = "_TranscriptRow { height: auto; }"

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text
        self.measured = 0
        """How often the layout asked this row for its height."""

    def compose(self) -> ComposeResult:
        yield Static(self._text, classes="body")
        yield Static("footer", classes="footer")

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        self.measured += 1
        return super().get_content_height(container, viewport, width)


def _shown_layout(messages: Widget) -> tuple[list[tuple[Widget, Region]], int]:
    """Return the rows of `messages` as the screen placed them, and its height."""
    # Read the height first. To find a row that is not on screen, the
    # compositor arranges every widget again, and that can change the height.
    height = messages.size.height
    rows = [(row, row.virtual_region) for row in messages.children if row.display]
    return rows, height


def _stock_layout(messages: Widget) -> tuple[list[tuple[Widget, Region]], int]:
    """Lay out the rows of `messages` with stock Textual, which measures every row.

    A new `StreamLayout` has no cached placement to keep, so the stock method
    measures each row. That is the layout the transcript must always show.

    Returns:
        The region of each row, and the height that the rows need.
    """
    rows = [row for row in messages.children if row.display]
    placements = _textual_patches._original_stream_arrange(
        StreamLayout(), messages, rows, messages.size
    )
    height = max(
        placement.region.bottom + placement.margin.bottom for placement in placements
    )
    return [(placement.widget, placement.region) for placement in placements], height


async def _settle(pilot: Pilot[None]) -> None:
    """Let a change, and the layout passes that follow from it, finish."""
    for _ in range(3):
        await pilot.pause()


async def _settled_rows(
    pilot: Pilot[None], messages: Widget
) -> list[tuple[Widget, Region]]:
    """Let the layout settle, and check the transcript against stock Textual.

    Returns:
        The rows on screen.
    """
    await _settle(pilot)
    rows, height = _shown_layout(messages)
    assert (rows, height) == _stock_layout(messages)
    return rows


async def _mount_transcript(app: DeepAgentsApp, pilot: Pilot[None]) -> Container:
    """Mount prompts and replies through the app's own mount path.

    Returns:
        The `layout: stream` container that holds the transcript rows.
    """
    await pilot.pause()
    for index in range(3):
        await app._mount_message(UserMessage(f"prompt {index}", id=f"prompt{index}"))
        await app._mount_message(AssistantMessage(f"reply {index}", id=f"reply{index}"))
    return app.query_one("#messages", Container)


class TestStreamLayoutRowRecords:
    """The transcript keeps the rows before a change, and shows no stale row.

    Each test runs `DeepAgentsApp` and uses `#messages`, the `layout: stream`
    container of the transcript. A stale cached height there is a visible bug:
    rows overlap, or a gap opens between them. The tests compare the transcript
    with the layout that stock Textual gives when it measures every row.
    """

    async def test_content_changes_keep_stock_placement(self) -> None:
        """A row that grows moves the rows after it, as a full measurement does."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            messages = await _mount_transcript(app, pilot)
            # Long enough to collapse, so that the expand toggle adds lines.
            prompt = UserMessage("word " * 2500, id="long-prompt")
            await app._mount_message(prompt)
            await app._mount_message(AssistantMessage("after", id="after"))
            collapsed = await _settled_rows(pilot, messages)

            prompt.toggle_expanded()
            expanded = await _settled_rows(pilot, messages)
            assert expanded != collapsed

            reply = app.query_one("#reply0", AssistantMessage)
            await reply.set_content("one\n\ntwo\n\nthree")
            rewritten = await _settled_rows(pilot, messages)
            assert rewritten != expanded

            stream = AssistantMessage("", id="stream")
            await app._mount_message(stream)
            await stream.append_content("first paragraph\n\n")
            started = await _settled_rows(pilot, messages)
            await stream.append_content("second paragraph\n\nthird paragraph")
            await stream.stop_stream()
            finished = await _settled_rows(pilot, messages)
            assert finished != started

    async def test_structure_changes_keep_stock_placement(self) -> None:
        """Mounted, removed, and hidden rows leave no stale placement."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            rows = [_TranscriptRow(f"row {index}") for index in range(6)]
            await messages.mount(*rows)
            assert [row for row, _ in await _settled_rows(pilot, messages)] == rows

            await messages.mount(_TranscriptRow("appended"))
            assert len(await _settled_rows(pilot, messages)) == 7
            await messages.mount(_TranscriptRow("inserted"), before=rows[2])
            assert len(await _settled_rows(pilot, messages)) == 8

            await rows[1].remove()
            assert len(await _settled_rows(pilot, messages)) == 7
            rows[3].display = False
            assert len(await _settled_rows(pilot, messages)) == 6
            rows[3].display = True
            assert len(await _settled_rows(pilot, messages)) == 7

    async def test_row_replaced_in_one_turn_moves_the_rows_after_it(self) -> None:
        """Rows after a replaced row move down, although each keeps its index."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            rows = [_TranscriptRow(f"row {index}") for index in range(6)]
            taller = _TranscriptRow("taller\nrow")
            await messages.mount(*rows)
            # `taller` is on screen once before it hides. A row that the screen
            # shows for the first time asks for a second layout pass, and that
            # pass would repair a stale placement.
            await messages.mount(taller, after=rows[3])
            await _settled_rows(pilot, messages)
            taller.display = False
            await _settled_rows(pilot, messages)
            last = rows[5].virtual_region.y

            removal = rows[1].remove()
            await messages.mount(_TranscriptRow("taller\nrow"), before=rows[2])
            await removal
            await _settled_rows(pilot, messages)
            assert rows[5].virtual_region.y == last + 1

            rows[3].display = False
            taller.display = True
            await _settled_rows(pilot, messages)
            assert rows[5].virtual_region.y == last + 2

    async def test_row_changed_on_both_sides_of_a_layout_pass_shows_its_last_height(
        self,
    ) -> None:
        """A row that changes again before its idle turn gets its new height.

        The screen can lay out the transcript after a row asked for a layout
        and before the row's idle turn. Textual does not count a request that
        the row makes in that time.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            messages = await _mount_transcript(app, pilot)
            # Long enough to collapse, so that the expand toggle adds lines.
            first = UserMessage("word " * 2500, id="first-long-prompt")
            second = UserMessage("word " * 2500, id="second-long-prompt")
            await app._mount_message(first)
            await app._mount_message(second)
            collapsed = dict(await _settled_rows(pilot, messages))

            first.toggle_expanded()
            # The screen lays out before the idle turn of `first`. A hidden row
            # changes the row list, so that this pass arranges the rows.
            app.query_one("#reply0").display = False
            app.screen._refresh_layout()
            first.toggle_expanded()
            second.toggle_expanded()
            rows = dict(await _settled_rows(pilot, messages))

            assert rows[first].height == collapsed[first].height
            assert rows[second].height > collapsed[second].height

    async def test_row_mounted_before_a_scroll_refresh_grows_the_transcript(
        self,
    ) -> None:
        """A scroll refresh between a mount and its layout request loses nothing.

        The screen can refresh for a scroll after a row mounts and before the
        transcript asks for the layout pass of that mount. The screen must
        still run that pass, or the transcript keeps its old height.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            rows = [_TranscriptRow(f"row {index}") for index in range(6)]
            await messages.mount(*rows)
            await _settled_rows(pilot, messages)

            # A note has no child widget. The children of a row ask for one
            # more layout pass when they mount, and that would hide a lost one.
            mounting = messages.mount(AppMessage("note"))
            app.screen._refresh_layout(scroll=True)
            await mounting

            assert len(await _settled_rows(pilot, messages)) == 7

    async def test_resize_and_theme_keep_stock_placement(self) -> None:
        """A new terminal size or theme leaves no stale row height."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            messages = await _mount_transcript(app, pilot)
            reply = app.query_one("#reply1", AssistantMessage)
            await reply.set_content(
                "A reply that wraps when the terminal is narrow. " * 3
                + "\n\n```python\nprint('fenced code')\n```"
            )
            wide = await _settled_rows(pilot, messages)

            await pilot.resize_terminal(40, 24)
            narrow = await _settled_rows(pilot, messages)
            assert reply.virtual_region.height > dict(wide)[reply].height

            await pilot.resize_terminal(40, 12)
            assert await _settled_rows(pilot, messages) == narrow

            app.theme = "langchain-light"
            await _settled_rows(pilot, messages)

    async def test_widgets_hidden_in_one_turn_shrink_every_row(self) -> None:
        """Each row shrinks when a widget inside every row hides in one turn.

        A hidden widget asks for a layout with a message that replaces the one
        before it in the screen's queue, so the screen sees only the last
        request. A row must not need its own message to be measured again.
        """
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            rows = [_TranscriptRow(f"row {index}") for index in range(6)]
            await messages.mount(*rows)
            await _settled_rows(pilot, messages)
            assert [row.virtual_region.height for row in rows] == [2] * 6

            for row in rows:
                row.query_one(".footer").display = False
            await _settled_rows(pilot, messages)

            assert [row.virtual_region.height for row in rows] == [1] * 6

    async def test_change_inside_a_row_does_not_measure_rows_before_it(self) -> None:
        """A change in the last row, as a streamed chunk makes, measures only it."""
        app = DeepAgentsApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            messages = app.query_one("#messages", Container)
            rows = [_TranscriptRow(f"row {index}") for index in range(8)]
            await messages.mount(*rows)
            await _settle(pilot)
            measured = [row.measured for row in rows]

            rows[-1].query_one(".body", Static).update("row 7\nsecond line")
            await _settle(pilot)

            assert rows[-1].virtual_region.height == 3
            assert rows[-1].measured > measured[-1]
            assert [row.measured for row in rows[:-1]] == measured[:-1]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        pytest.param(
            "from textual.layouts.vertical import VerticalLayout\n"
            "StreamLayout.arrange = VerticalLayout.arrange\n",
            "does not match the method",
            id="other-source",
        ),
        pytest.param(
            "import functools\n"
            "stock = StreamLayout.arrange\n"
            "StreamLayout.arrange = functools.wraps(stock)(\n"
            "    lambda *args, **kwargs: stock(*args, **kwargs)\n"
            ")\n",
            "does not match the method",
            id="wrapped",
        ),
        pytest.param(
            "from textual.widget import Widget\n"
            "Widget._check_refresh = lambda self: None\n",
            "does not keep the layout counters",
            id="no-layout-counters",
        ),
    ],
)
def test_stream_layout_patch_keeps_stock_arrange_on_changed_textual(
    change: str, reason: str
) -> None:
    """A Textual that the patch was not written for keeps its own stream layout."""
    code = (
        "import logging\n"
        "from textual.layouts.stream import StreamLayout\n"
        f"{change}"
        "shipped = StreamLayout.arrange\n"
        "warnings = []\n"
        "handler = logging.Handler()\n"
        "handler.emit = lambda record: warnings.append(record.getMessage())\n"
        "logging.getLogger('deepagents_code._textual_patches').addHandler(handler)\n"
        "import deepagents_code._textual_patches\n"
        "assert StreamLayout.arrange is shipped, StreamLayout.arrange\n"
        f"assert any({reason!r} in warning for warning in warnings), warnings\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_stream_layout_patch_is_installed_once() -> None:
    """A second run of the module keeps the first wrapper, and logs no warning."""
    code = (
        "import logging\n"
        "from importlib.util import module_from_spec, spec_from_file_location\n"
        "from textual.layouts.stream import StreamLayout\n"
        "import deepagents_code._textual_patches as patches\n"
        "installed = StreamLayout.arrange\n"
        "assert installed is not patches._original_stream_arrange\n"
        "warnings = []\n"
        "handler = logging.Handler(logging.WARNING)\n"
        "handler.emit = lambda record: warnings.append(record.getMessage())\n"
        "logging.getLogger().addHandler(handler)\n"
        "spec = spec_from_file_location('second_run', patches.__file__)\n"
        "spec.loader.exec_module(module_from_spec(spec))\n"
        "assert StreamLayout.arrange is installed, StreamLayout.arrange\n"
        "assert not warnings, warnings\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
