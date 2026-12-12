"""Tests for the Textual keyboard parser monkey-patch.

See `_textual_patches.py` and Textualize/textual#6378.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING, NamedTuple

import pytest
from textual import events
from textual._compositor import Compositor, ReflowResult
from textual._xterm_parser import XTermParser
from textual.app import App, ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Offset, Size
from textual.widgets import Markdown, Static

from deepagents_code import _textual_patches  # triggers patch
from deepagents_code.tui.widgets.diff import _DiffRowStatic

if TYPE_CHECKING:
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


class LayoutEventLog(Static):
    """Static that records the `Show` and `Resize` events it receives."""

    def __init__(self, content: str, widget_id: str) -> None:
        super().__init__(content, id=widget_id)
        self.layout_events: list[str] = []

    def on_show(self) -> None:
        self.layout_events.append("show")

    def on_resize(self) -> None:
        self.layout_events.append("resize")


class LateWidgetApp(App[None]):
    CSS = """
    VerticalScroll { height: 8; }
    #late { display: none; height: 2; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="history"):
            for index in range(1, 31):
                yield Static(f"line{index:02d} content", id=f"row{index}")
        yield LayoutEventLog("late", "late")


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


class ReflowRecord(NamedTuple):
    """Full-map state around one `Compositor.reflow` call."""

    stale_before: bool
    stale_after: bool
    current: bool


def _record_reflows(monkeypatch: pytest.MonkeyPatch) -> list[ReflowRecord]:
    """Record the full-map state around every reflow.

    `current` compares the map that lookups are served with a full arrangement
    made at the same point, which is the map a set stale flag would produce.

    Returns:
        The list that receives one record per reflow.
    """
    records: list[ReflowRecord] = []
    reflow = Compositor.reflow

    def recording_reflow(self: Compositor, parent: Widget, size: Size) -> ReflowResult:
        stale_before = self._full_map_invalidated
        result = reflow(self, parent, size)
        stale_after = self._full_map_invalidated
        fresh, _ = self._arrange_root(parent, size, visible_only=False)
        records.append(ReflowRecord(stale_before, stale_after, self.full_map == fresh))
        return result

    monkeypatch.setattr(Compositor, "reflow", recording_reflow)
    return records


async def _settle(pilot: Pilot[None]) -> None:
    """Let a layout pass run, then let widgets handle what it posted."""
    await pilot.pause()
    await pilot.pause()


class TestReflowFullMap:
    """`Compositor.reflow` leaves a full map that needs no second arrangement."""

    async def test_offscreen_size_change_leaves_current_full_map(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A size change below the fold marks the map stale before the reflow.

        The reflow arranges every widget, so it must leave the flag clear, and
        the map it stored must match a full arrangement made right after it.
        """
        records = _record_reflows(monkeypatch)
        async with SelectableScrollApp().run_test(size=(40, 8)) as pilot:
            await _settle(pilot)
            row = pilot.app.query_one("#row25", Static)
            assert row.region.height == 1
            settled = len(records)

            row.styles.height = 3
            await _settle(pilot)

            assert any(record.stale_before for record in records[settled:])
            assert not any(record.stale_after for record in records)
            assert all(record.current for record in records)
            assert row.region.height == 3

    async def test_widget_shown_after_offscreen_layout_gets_show_and_resize(
        self,
    ) -> None:
        """A widget shown after a layout with off-screen changes is told so.

        If the flag stays set, the lookup that `display = True` makes rebuilds
        the map with the widget already in it. The next reflow then sees no
        change, and Textual posts neither `Show` nor `Resize`.
        """
        app = LateWidgetApp()
        async with app.run_test(size=(40, 12)) as pilot:
            await _settle(pilot)
            app.query_one("#row25", Static).refresh(layout=True)
            await _settle(pilot)
            late = app.query_one("#late", LayoutEventLog)
            assert late.layout_events == []

            late.display = True
            await _settle(pilot)

            assert late.layout_events == ["resize", "show"]

    def test_reflow_that_keeps_old_map_keeps_stale_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only a reflow that stored a new map may clear the stale flag.

        A Textual `reflow` that returns before it rebuilds the map would
        otherwise leave lookups reading stale geometry.
        """
        monkeypatch.setattr(
            _textual_patches,
            "_original_reflow",
            lambda *_: ReflowResult(set(), set(), set()),
        )
        compositor = Compositor()
        assert compositor._full_map_invalidated

        compositor.reflow(Static(), Size(40, 8))

        assert compositor._full_map_invalidated


def _reflow_like_textual(self, parent, size) -> None:
    self._full_map = self._arrange_root(parent, size)


def _reflow_clearing_flag(self, parent, size) -> None:
    self._full_map = self._arrange_root(parent, size)
    self._full_map_invalidated = False


def _reflow_without_rebuild(self, parent, size) -> None:
    self.root, self.size = parent, size


def _reflow_with_extra_parameter(self, parent, size, scroll=False) -> None:
    self._full_map = self._arrange_root(parent, size, scroll)


def _reflow_with_keyword_only(self, parent, size, *, scroll=False) -> None:
    self._full_map = self._arrange_root(parent, size, scroll)


def _reflow_with_var_positional(self, parent, size, *extra: object) -> None:
    self._full_map = self._arrange_root(parent, size, *extra)


def _reflow_with_var_keyword(self, parent, size, **extra: object) -> None:
    self._full_map = self._arrange_root(parent, size, **extra)


def _getter_like_textual(self) -> object:
    if self._full_map_invalidated:
        self._full_map = self._arrange_root(self.root, self.size)
    return self._full_map


def _getter_without_flag(self) -> object:
    return self._full_map


class TestFullMapShapeGuard:
    """The reflow patch applies only to the Textual code it was written for."""

    def test_accepts_expected_shape(self) -> None:
        _textual_patches._require_full_map_shape(
            _reflow_like_textual, _getter_like_textual
        )

    @pytest.mark.parametrize(
        "reflow",
        [
            _reflow_clearing_flag,
            _reflow_without_rebuild,
            _reflow_with_extra_parameter,
            _reflow_with_keyword_only,
            _reflow_with_var_positional,
            _reflow_with_var_keyword,
            None,
        ],
    )
    def test_rejects_changed_reflow(self, reflow: object) -> None:
        """Each case differs from the accepted `reflow` in one way only."""
        with pytest.raises(AttributeError, match="unexpected Compositor shape"):
            _textual_patches._require_full_map_shape(reflow, _getter_like_textual)

    @pytest.mark.parametrize("getter", [_getter_without_flag, None])
    def test_rejects_changed_full_map_getter(self, getter: object) -> None:
        with pytest.raises(AttributeError, match="unexpected Compositor shape"):
            _textual_patches._require_full_map_shape(_reflow_like_textual, getter)


def test_changed_reflow_shape_does_not_break_import() -> None:
    """A Textual whose `reflow` manages the stale flag must stay unpatched."""
    code = (
        "from textual._compositor import Compositor\n"
        "stock = Compositor.reflow\n"
        "def reflow(self, parent, size):\n"
        "    self._full_map_invalidated = False\n"
        "    return stock(self, parent, size)\n"
        "Compositor.reflow = reflow\n"
        "import deepagents_code._textual_patches\n"
        "assert Compositor.reflow is reflow\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
