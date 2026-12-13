"""Tests for the Textual keyboard parser monkey-patch.

See `_textual_patches.py` and Textualize/textual#6378.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import io
import os
import random
import selectors
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from textual import events
from textual._context import active_app
from textual._xterm_parser import XTermParser
from textual.app import App, ComposeResult
from textual.containers import Container, Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Offset
from textual.layouts.stream import StreamLayout
from textual.timer import Timer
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
    from collections.abc import AsyncIterator, Callable, Iterator

    from textual.drivers.linux_driver import LinuxDriver
    from textual.geometry import Region, Size
    from textual.message import Message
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

        `Markdown.update` detaches its old blocks while the compositor still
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


async def _settle() -> None:
    """Let each timer task run on to its next sleep or pause.

    A timer needs one pass of the event loop for that. The extra passes are
    margin, not a wait: no real time is involved.
    """
    for _ in range(3):
        await asyncio.sleep(0)


class _VirtualClock:
    """Clock that a test moves by hand, so each timer tick lands at an exact time.

    `sleep` parks its caller until the test moves time to the deadline. The
    test chooses how the deadline passes: `advance` wakes the sleeper on time,
    and `stall` wakes it late, as a busy event loop does.
    """

    def __init__(self) -> None:
        self.now = 0.0
        self._deadlines: dict[asyncio.Future[None], float] = {}

    def time(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            return
        wake: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._deadlines[wake] = self.now + seconds
        await wake

    async def advance(self, to: float) -> None:
        """Move time to `to`, and wake each sleeper at its deadline on the way."""
        await _settle()
        while self._deadlines and min(self._deadlines.values()) <= to:
            wake = min(self._deadlines, key=self._deadlines.__getitem__)
            self.now = max(self.now, self._deadlines.pop(wake))
            wake.set_result(None)
            await _settle()
        self.now = max(self.now, to)

    async def stall(self, to: float) -> None:
        """Move time to `to` with the event loop busy, so sleepers wake late."""
        await _settle()
        self.now = max(self.now, to)
        await self.advance(to)

    def busy(self, seconds: float) -> None:
        """Spend `seconds` in a callback that blocks the event loop."""
        self.now += seconds


class _TickLog:
    """Timer target that records the ticks it receives."""

    def __init__(self, clock: _VirtualClock) -> None:
        self._clock = clock
        self.ticks: list[tuple[float, int]] = []
        """`(arrival time, tick number)` for each tick."""
        self.due: list[float] = []
        """The time that each tick was scheduled for."""
        self.on_tick: Callable[[], None] | None = None
        """Runs inside each tick, as a timer callback does."""

    def post_message(self, message: Message) -> bool:
        assert isinstance(message, events.Timer)
        self.ticks.append((self._clock.now, message.count))
        self.due.append(message.time)
        if self.on_tick is not None:
            self.on_tick()
        return True

    async def _post_message(self, message: Message) -> bool:
        return self.post_message(message)


class _TimerBench:
    """Runs Textual timers on a `_VirtualClock`, without a running app."""

    def __init__(self) -> None:
        self.clock = _VirtualClock()
        self._app = App[None]()
        self._tasks: list[asyncio.Task[None]] = []

    def start(
        self,
        interval: float,
        *,
        stock: bool = False,
        skip: bool = True,
        pause: bool = False,
    ) -> tuple[Timer, _TickLog]:
        """Start a timer at the current time.

        Args:
            interval: Seconds between ticks.
            stock: Run Textual's own loop instead of the patched one, as the
                reference for behavior that the patch must not change.
            skip: Passed to `Timer`.
            pause: Passed to `Timer`.

        Returns:
            The timer and the log of its ticks.
        """
        log = _TickLog(self.clock)
        timer = Timer(log, interval, skip=skip, pause=pause)
        run = _textual_patches._original_timer_run if stock else Timer._run
        # `Timer._tick` reads the active app, which only a running app sets.
        context = contextvars.copy_context()
        context.run(active_app.set, self._app)
        task = asyncio.get_running_loop().create_task(run(timer), context=context)
        self._tasks.append(task)
        return timer, log

    async def close(self) -> None:
        """Stop the timers, and raise the error of a timer loop that failed."""
        for task in self._tasks:
            task.cancel()
        for outcome in await asyncio.gather(*self._tasks, return_exceptions=True):
            if isinstance(outcome, Exception):
                raise outcome


@pytest.fixture
async def timers(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[_TimerBench]:
    """Timers on a virtual clock that the stock and the patched loop both read."""
    bench = _TimerBench()
    monkeypatch.setattr("textual._time.get_time", bench.clock.time)
    monkeypatch.setattr("textual.timer.sleep", bench.clock.sleep)
    yield bench
    await bench.close()


class TestTimerSkipCorrection:
    """A late Textual timer tick must not cost the timer its next tick.

    Unless a test says otherwise, a timer ticks every second from time 0, so
    tick `n` is due at time `n`. A tick log holds `(arrival time, tick number)`.

    The patch applies only to the `Timer._run` source that it copies. If these
    tests fail after a Textual upgrade, first compare the new loop with the
    copy in `_textual_patches`.
    """

    async def test_late_tick_keeps_the_next_tick(self, timers: _TimerBench) -> None:
        _, log = timers.start(1.0)

        await timers.clock.stall(2.5)
        await timers.clock.advance(5.0)

        # Tick 1 arrives 1.5 s late. Tick 3 is then still in the future; stock
        # Textual drops it and resumes at tick 4.
        assert log.ticks == [(2.5, 1), (3.0, 3), (4.0, 4), (5.0, 5)]

    async def test_overdue_ticks_arrive_as_one_tick(self, timers: _TimerBench) -> None:
        _, log = timers.start(1.0)

        await timers.clock.stall(3.0)
        await timers.clock.advance(5.0)

        # Ticks 1, 2, and 3 are all due at 3.0. They must not arrive as a burst.
        assert log.ticks == [(3.0, 1), (4.0, 4), (5.0, 5)]

    async def test_slow_callback_gets_the_next_tick(self, timers: _TimerBench) -> None:
        _, log = timers.start(1.0)
        log.on_tick = lambda: timers.clock.busy(1.25)

        await timers.clock.advance(6.0)

        # Each callback ends between two ticks, and the timer wakes on the
        # second of them. Stock Textual ticks at 1, 4, and 7.
        assert log.ticks == [(1.0, 1), (3.0, 3), (5.0, 5)]

    async def test_repaint_after_idle_lands_on_the_next_tick(
        self, timers: _TimerBench
    ) -> None:
        """Follow the screen repaint timer, which pauses itself in each tick.

        The screen resumes the timer when a widget changes. The first change
        after an idle period paints at once. The second change is the case
        that the patch exists for: it must paint on the next tick.
        """
        timer, log = timers.start(1.0)
        log.on_tick = timer.pause

        await timers.clock.advance(10.25)
        assert log.ticks == [(1.0, 1)]

        timer.resume()
        await timers.clock.advance(10.5)
        timer.resume()
        await timers.clock.advance(12.0)

        # Stock Textual paints the second change at 12.0.
        assert log.ticks == [(1.0, 1), (10.25, 2), (11.0, 11)]

    async def test_timer_without_skip_matches_stock(self, timers: _TimerBench) -> None:
        _, log = timers.start(1.0, skip=False)
        _, stock = timers.start(1.0, skip=False, stock=True)

        await timers.clock.stall(3.5)
        await timers.clock.advance(5.0)

        # Every tick arrives, the overdue ones in one burst.
        assert log.ticks == [(3.5, 1), (3.5, 2), (3.5, 3), (4.0, 4), (5.0, 5)]
        assert log.ticks == stock.ticks

    async def test_timer_created_paused_matches_stock(
        self, timers: _TimerBench
    ) -> None:
        patched, log = timers.start(1.0, pause=True)
        original, stock = timers.start(1.0, pause=True, stock=True)

        await timers.clock.advance(5.5)
        assert log.ticks == []

        patched.resume()
        original.resume()
        await timers.clock.advance(8.0)

        # The schedule starts at the first resume.
        assert log.ticks == [(6.5, 1), (7.5, 2)]
        assert log.ticks == stock.ticks

    async def test_reset_after_pause_matches_stock(self, timers: _TimerBench) -> None:
        """Follow the cursor blink timer: pause on blur, reset on focus."""
        patched, log = timers.start(1.0)
        original, stock = timers.start(1.0, stock=True)

        await timers.clock.advance(1.0)
        patched.pause()
        original.pause()
        await timers.clock.advance(7.25)
        patched.reset()
        original.reset()
        await timers.clock.advance(9.5)

        # The reset drops the held tick and restarts the schedule.
        assert log.ticks == [(1.0, 1), (8.25, 1), (9.25, 2)]
        assert log.ticks == stock.ticks

    async def test_tick_late_by_one_float_step_does_not_stall_the_timer(
        self, timers: _TimerBench
    ) -> None:
        """Read the clock one float step after a tick comes due.

        The timer starts at 0.4 and ticks every 0.35 s, so tick 3 is due at
        1.4499999999999997. At 1.45 that tick is late, but the elapsed time
        divided by the interval is 2.9999999999999996, which counts only two
        due ticks. The timer must skip tick 3 and go on, as stock Textual does.
        """
        clock = timers.clock
        clock.now = 0.4
        _, log = timers.start(0.35)

        def end_tick_2_one_step_after_tick_3_is_due() -> None:
            if len(log.ticks) == 2:
                clock.now = 1.45

        log.on_tick = end_tick_2_one_step_after_tick_3_is_due
        await clock.advance(2.0)

        assert [number for _, number in log.ticks] == [1, 2, 4]

    @pytest.mark.parametrize("seed", range(4))
    async def test_no_tick_is_early_or_repeated(
        self, timers: _TimerBench, seed: int
    ) -> None:
        """Mix on-time wake-ups, stalls, and slow callbacks at random.

        Every value is a multiple of 1/8, so the float math is exact.
        """
        rng = random.Random(seed)
        clock = timers.clock
        _, log = timers.start(0.25)
        log.on_tick = lambda: clock.busy(rng.choice((0.0, 0.0, 0.125, 0.5, 1.0)))

        for _ in range(60):
            move = rng.choice((clock.advance, clock.stall))
            await move(clock.now + rng.choice((0.125, 0.25, 0.375, 1.0, 2.75)))

        numbers = [number for _, number in log.ticks]
        assert len(numbers) > 20
        assert numbers == sorted(set(numbers))
        assert log.due == [0.25 * number for number in numbers]
        arrivals = [arrival for arrival, _ in log.ticks]
        assert all(
            arrival >= due for arrival, due in zip(arrivals, log.due, strict=True)
        )


@pytest.mark.parametrize(
    "replacement",
    [
        pytest.param("replacement = other_loops.Edited._run", id="edited-loop"),
        pytest.param("replacement = other_loops.wrapped", id="wrapped-loop"),
        pytest.param(
            "os.remove(other_loops.__file__)\nreplacement = other_loops.Same._run",
            id="unreadable-loop",
        ),
    ],
)
def test_timer_patch_leaves_an_unverified_loop_in_place(
    replacement: str, tmp_path: Path
) -> None:
    """The timer patch must replace only a loop that it can match to its copy.

    The edited loop stands for a Textual release that changes `Timer._run`:
    it is the stock source plus one line. The wrapped loop stands for a tool
    that puts its own function around the stock loop. The unreadable loop is
    the stock source in a module whose file is gone, which stands for an
    install that ships no `.py` files.
    """
    loop_source = inspect.getsource(_textual_patches._original_timer_run)
    module = tmp_path / "other_loops.py"
    module.write_text(
        "import functools\n"
        "from textual.timer import Timer\n"
        "stock = Timer._run\n"
        f"class Same:\n{loop_source}"
        f"class Edited:\n{loop_source}        return\n"
        "@functools.wraps(stock)\n"
        "async def wrapped(self):\n"
        "    await stock(self)\n",
        encoding="utf-8",
    )
    code = (
        "import os\n"
        "import sys\n"
        "from textual.timer import Timer\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import other_loops\n"
        f"{replacement}\n"
        "Timer._run = replacement\n"
        "import deepagents_code._textual_patches\n"
        "assert Timer._run is replacement\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


class KeyRecorderApp(App[None]):
    """App that records the keys its driver posts, without running."""

    def __init__(self) -> None:
        super().__init__()
        self.keys: asyncio.Queue[str] = asyncio.Queue()

    def post_message(self, message: Message) -> bool:
        if isinstance(message, events.Key):
            self.keys.put_nowait(message.key)
        return True


def _open_descriptors() -> set[str]:
    return {entry.name for entry in Path("/dev/fd").iterdir()}


@pytest.mark.skipif(sys.platform == "win32", reason="Textual has no `LinuxDriver`")
class TestInputThreadStop:
    """The driver stops its input thread without a `select` timeout."""

    KEY_WAIT = 10
    """Seconds to wait for a key that must arrive."""

    STOCK_STOP = 0.1
    """Seconds that the stock driver needs at least to stop its input thread.

    Its last `select(0.1)` watches nothing, so it always sleeps this long.
    """

    SELECT_LIMIT = 1024
    """First descriptor number that `select` rejects, on Linux and macOS."""

    @pytest.fixture
    async def terminal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> AsyncIterator[tuple[LinuxDriver, KeyRecorderApp, int]]:
        """Yield a real driver on a pty, its app, and the other pty end."""
        import pty

        from textual.drivers.linux_driver import LinuxDriver

        primary, secondary = pty.openpty()
        # The driver reads input from `sys.__stdin__` and renders to
        # `sys.__stderr__`. It also takes the process signal handlers.
        stdin = SimpleNamespace(fileno=lambda: secondary, isatty=lambda: True)
        monkeypatch.setattr(sys, "__stdin__", stdin)
        monkeypatch.setattr(sys, "__stderr__", io.StringIO())
        monkeypatch.setattr(signal, "signal", lambda *_: None)
        app = KeyRecorderApp()
        driver = LinuxDriver(app)
        try:
            yield driver, app, primary
        finally:
            driver.disable_input()
            driver.close()
            os.close(primary)
            os.close(secondary)

    @pytest.fixture
    def descriptors_past_select_limit(self) -> Iterator[None]:
        """Let the process open more files than `select` accepts."""
        import resource

        wanted = self.SELECT_LIMIT + 16
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft >= wanted:
            yield
            return
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
        except OSError, ValueError:
            pytest.skip("the process cannot open more files than `select` accepts")
        try:
            yield
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))

    async def test_quit_and_suspend_do_not_wait_for_a_select_timeout(
        self, terminal: tuple[LinuxDriver, KeyRecorderApp, int]
    ) -> None:
        """Textual restores the terminal only after the input thread stops."""
        driver, app, primary = terminal
        stops = []
        for stop in (
            driver.suspend_application_mode,
            driver.suspend_application_mode,
            driver.stop_application_mode,
        ):
            driver.start_application_mode()
            os.write(primary, b"x")
            await asyncio.wait_for(app.keys.get(), self.KEY_WAIT)
            started = time.perf_counter()
            stop()
            stops.append(time.perf_counter() - started)

        # One fast stop proves the wake-up, because the stock driver has none.
        # The minimum keeps a loaded machine from failing the test.
        assert min(stops) < self.STOCK_STOP / 2

    async def test_input_returns_after_resume_and_stop_leaks_nothing(
        self, terminal: tuple[LinuxDriver, KeyRecorderApp, int]
    ) -> None:
        """Each input thread owns two sockets, which must go away with it."""
        driver, app, primary = terminal
        threads = set(threading.enumerate())
        descriptors = _open_descriptors()

        driver.start_application_mode()
        os.write(primary, b"a")
        assert await asyncio.wait_for(app.keys.get(), self.KEY_WAIT) == "a"
        driver.suspend_application_mode()
        driver.resume_application_mode()
        os.write(primary, b"b")
        assert await asyncio.wait_for(app.keys.get(), self.KEY_WAIT) == "b"
        driver.stop_application_mode()
        driver.close()

        # Garbage from another test can close a descriptor at any time, so
        # check only that nothing new stays behind.
        assert set(threading.enumerate()) <= threads
        assert _open_descriptors() <= descriptors

    def test_wait_without_input_lasts_when_no_stop_is_requested(self) -> None:
        """Only a stop request ends a wait early, so no input loop can spin."""
        from textual.drivers import linux_driver

        wait = 0.05
        selector = linux_driver.selectors.SelectSelector()
        try:
            started = time.perf_counter()
            ready = selector.select(wait)
            waited = time.perf_counter() - started
        finally:
            selector.close()

        assert ready == []
        assert waited >= wait * 0.8

    @pytest.mark.usefixtures("descriptors_past_select_limit")
    def test_input_is_read_past_the_select_descriptor_limit(self) -> None:
        """A process with more than 1024 open files must still read input.

        `select` rejects a descriptor above its set size. Stock Textual gives
        it only stdin, so a wake-up socket with a high number must not reach
        it: the input thread would fail on each pass.
        """
        from textual.drivers import linux_driver

        reader, writer = os.pipe()
        held = [os.dup(reader)]
        try:
            while held[-1] < self.SELECT_LIMIT:
                held.append(os.dup(reader))
            descriptors = _open_descriptors()
            selector = linux_driver.selectors.SelectSelector()
            try:
                selector.register(reader, selectors.EVENT_READ)
                os.write(writer, b"x")
                ready = selector.select(self.KEY_WAIT)
            finally:
                selector.close()

            assert [key.fd for key, _ in ready] == [reader]
            assert _open_descriptors() <= descriptors
        finally:
            for descriptor in (*held, reader, writer):
                os.close(descriptor)


@pytest.mark.skipif(sys.platform == "win32", reason="Textual has no `LinuxDriver`")
def test_unexpected_input_loop_keeps_stock_driver_names() -> None:
    """A driver module with another shape must keep both of its names."""
    code = (
        "import threading, types\n"
        "from textual.drivers import linux_driver\n"
        "other = types.SimpleNamespace()\n"
        "linux_driver.selectors = other\n"
        "import deepagents_code._textual_patches\n"
        "assert linux_driver.selectors is other\n"
        "assert linux_driver.Event is threading.Event\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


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


async def _settle_transcript(pilot: Pilot[None]) -> None:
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
    await _settle_transcript(pilot)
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
            await _settle_transcript(pilot)
            measured = [row.measured for row in rows]

            rows[-1].query_one(".body", Static).update("row 7\nsecond line")
            await _settle_transcript(pilot)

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
    """Reloading keeps the stream-layout wrapper without warning about it."""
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
        "assert not any('stream-layout' in warning for warning in warnings), warnings\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
