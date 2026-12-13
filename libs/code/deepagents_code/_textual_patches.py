r"""Runtime patches over Textual internals, imported for side effect.

This module hosts ten independent best-effort patches over private Textual
APIs. Each guards its own import/assignment and degrades to stock Textual
behavior (logging a warning) if the targeted internals move, so they have
separate lifecycles — do not delete the whole file when only one lands
upstream.

1. Alt-modifier preservation on legacy `ESC + <byte>` sequences. Upstream
    `XTermParser._sequence_to_key_events` drops the `alt` flag on the
    tuple-branch fast path, so VSCode's `sendSequence` shift+enter binding
    (which writes `\x1b\r` to the PTY) arrives as bare `enter` instead of
    `alt+enter`. Tracked in Textualize/textual#6378. Remove this patch and
    the Textual pin comment in `pyproject.toml` when that lands.

2. Kitty lock-key and unsupported sub-field handling. Two related problems
    remain with the pinned Textual parser:

    a. Lock keys (Caps Lock / Num Lock / Scroll Lock) must never produce
        text, but terminals encode them inconsistently. kitty/Ghostty/VS Code
        send the functional key code (`CSI 57358 ... u`) with associated text
        set to the letter the *next* key would have produced. iTerm2 instead
        reports the Caps Lock toggle as a bare upper-case ASCII letter (`CSI
        65 u` → 'A') with no modifier or associated-text field — not a valid
        encoding for a real key press per the kitty spec. Either way the chat
        input would type a stray capital. The patch collapses both forms to a
        single character-less `caps_lock` event, regardless of the modifier,
        associated-text, or event-type sub-fields the terminal includes.

    b. Textual 8.2.8 handles `:`-separated code points in the third,
        associated-text field, but not alternate keys in the first field
        (`unicode:shifted:base`) or an event type in the second field
        (`modifiers:event`). The patch strips only those unsupported sub-fields
        before Textual parses the sequence and preserves every associated-text
        code point.

    Remove when Textual neutralizes lock keys and handles key-code and modifier
    sub-fields natively.

3. Double-click word selection. Stock Textual selects the entire widget on
    a click chain; these patches narrow a double-click (and double-click
    drag) to word boundaries. Holding the third press selects whole blocks
    while dragging across widgets. No upstream issue tracks this yet, so it
    stays until Textual grows native word and block selection.

4. Shift-click selection extension. Stock Textual replaces an existing text
    selection on every mouse press, so Shift+click cannot move the active end
    of a drag-selected range. The patch preserves the original selection anchor
    and applies the click as its new end. No upstream issue tracks this yet.

    Known terminal limitation: this only works when the terminal delivers the
    modified click to the app. Ghostty binds Shift+click to its own selection
    and never forwards the event while mouse reporting is active, so
    Shift+click is a no-op there (users can `keybind = shift+click=unbind` to
    opt out). iTerm2, kitty, and WezTerm forward it with the shift modifier
    bit set, which is what the patch keys on. If Shift+click "does nothing"
    for a user, check terminal delivery first — e.g. run
    `printf '\e[?1003h\e[?1006h'; cat -v` and confirm Shift+click prints a
    `^[[<;...;4M`-style sequence (the `4` is the shift bit) — before digging
    into this patch.

5. Detached-widget hit filtering. The compositor keeps reporting a widget as
    visible for a few event-loop iterations after it leaves the DOM, which
    `Markdown.update` does to the blocks it replaces. `Screen._forward_event`
    starts a text selection from `content_widget.parent`, which is `None` for
    such a widget, so a mouse press landing on freshly replaced markdown
    crashes the app with `AttributeError: 'NoneType' object has no attribute
    'region'`. Tracked in Textualize/textual#6643; remove when that lands.

6. Diff-gutter exclusion from selections. Textual paints the selection
    highlight from the geometry stored in `Screen.selections`, so excluding
    a diff row's decorative gutter (line number, `+`/`-` marker) only in
    `Widget.get_selection` would copy the right text while still highlighting
    the gutter. The patch rewrites each selection whenever that reactive
    changes, shifting any endpoint inside a row's gutter past it via
    `diff.clamp_selection`. No upstream issue tracks per-widget selection
    masking; it stays until Textual grows one.

7. ASCII border rendering. Textual border styles are global character tables,
    while dcode's charset preference is process-wide. In ASCII mode this patch
    makes every border style render with Textual's `ascii` characters, including
    third-party and dynamically mounted widgets, without replacing edge styles
    or their resolved colors. It stays until Textual supports an application-wide
    border character policy.

8. Timer skip correction. A Textual timer skips the ticks that it cannot
    send in time. Stock `Timer._run` then sleeps until the tick after the next
    one, so it also drops a tick that is still in the future. The screen
    repaint timer is paused while nothing is dirty, so the tick that paints
    the first frame after an idle period is late. The frame after it (a
    submitted message, an opened menu, a taller chat input) then paints one
    frame interval later than necessary. The patch swaps in a copy of the loop
    that wakes on the next tick. A copy cannot follow upstream edits, so it
    applies only while the source of `Timer._run` is the one it was copied
    from. Otherwise the stock loop keeps running. Remove the patch when
    Textual corrects the skip count.

9. Prompt input-thread stop. `LinuxDriver.disable_input` sets `exit_event` and
    joins the input thread, and Textual restores the terminal only after that
    join. The thread reads the event only when its `select(0.1)` on stdin times
    out. It then unregisters stdin and calls `select(0.1)` once more, which can
    only sleep. Each quit and each suspend (external editor, `SIGTSTP`)
    therefore keeps the TUI on screen for up to 0.2 s. The patch replaces two
    names in the `linux_driver` module namespace. `selectors` gives the thread
    a selector with a wake-up socket. `Event` makes `exit_event.set()` write to
    that socket, which ends the first `select`. The selector then skips the
    second one. The Windows and inline drivers keep stock behavior, and so does
    a process that cannot open a wake-up socket that `select` accepts. Remove
    when Textual stops its input thread without a timeout.

    The stock wait has a side effect: Textual reads or flushes the keys typed
    during it, so they do not reach the parent shell after a quit. The patch
    removes that side effect with the wait. `run_textual_app` therefore
    flushes terminal input once more after the local server stops. That flush
    does not depend on this patch, so keep it when the patch goes.

10. Row records for `layout: stream`. `StreamLayout.arrange` caches the
    placement of each row. It keeps the rows before the first row for which
    the screen holds a record of a layout request, and measures the rows from
    there on. Stock Textual 8.2.8 fills in that record only for the direct
    parent of the widget that asked, and a request can leave the message queue
    before the screen sees it. A streamed chunk changes a widget inside a
    transcript row, so the record of `#messages` stays empty, and the layout
    measures every mounted row again. The patch gives `StreamLayout.arrange` a
    record that it builds from the layout counters that Textual keeps on each
    widget. It applies only while the source of `StreamLayout.arrange` is the
    one it was written for. Otherwise the stock layout keeps measuring every
    row. Remove the patch when Textual records the changed rows of a stream
    layout itself.

Imported for side effect from `app.py` before any `App()` is created.

Not every Textual-internals workaround lives here: subclasses that shadow a
private base method carry theirs inline. When auditing a Textual bump, grep for
`Textual's private` and `Validated against Textual` alongside this module. Those
two markers are a starting point rather than a complete inventory — a workaround
can always land without one, so treat an unflagged subclass of a Textual widget
as unaudited until you have read it.
"""

from __future__ import annotations

import contextlib
import logging
import re
import selectors
import socket
import sys
import threading
from hashlib import sha256
from inspect import getsource, isawaitable
from typing import TYPE_CHECKING, NamedTuple

from rich.text import Text
from textual import __version__ as _textual_version
from textual.content import Content
from textual.geometry import Offset
from textual.selection import Selection

if TYPE_CHECKING:
    from collections.abc import Awaitable, Iterable
    from types import FunctionType, ModuleType

    from textual.events import Click, Event
    from textual.geometry import Size
    from textual.layout import ArrangeResult, WidgetPlacement
    from textual.layouts.stream import StreamLayout
    from textual.screen import Screen
    from textual.selection import SelectState
    from textual.timer import Timer
    from textual.widget import Widget

logger = logging.getLogger(__name__)

try:
    from textual import _border  # noqa: PLC2701

    from deepagents_code.config import is_ascii_mode
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning("Textual ASCII border patch skipped: %s", exc)
else:
    if is_ascii_mode():
        ascii_border = _border.BORDER_CHARS["ascii"]
        for edge_type in _border.BORDER_CHARS:
            if edge_type not in {*_border.INVISIBLE_EDGE_TYPES, "blank"}:
                _border.BORDER_CHARS[edge_type] = ascii_border
        _border.get_box.cache_clear()

_ESC_PREFIX_LEN = 2
_DOUBLE_CLICK_CHAIN = 2
_TRIPLE_CLICK_CHAIN = 3
_DEEPAGENTS_WORD_SELECT_ACTIVE = "_deepagents_word_select_active"
_DEEPAGENTS_BLOCK_SELECT_ACTIVE = "_deepagents_block_select_active"

try:
    from textual import events
    from textual._ansi_sequences import (  # noqa: PLC2701
        ANSI_SEQUENCES_KEYS,
        IGNORE_SEQUENCE,
    )
    from textual._xterm_parser import XTermParser  # noqa: PLC2701

    _original = XTermParser._sequence_to_key_events
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning("Textual keyboard parser patch skipped: %s", exc)
else:
    # Kitty functional key codes for the lock keys (Caps Lock, Scroll Lock,
    # Num Lock). The kitty protocol assigns these Private Use Area codepoints;
    # they appear as the leading key-code field of a `CSI ... u` sequence.
    _KITTY_LOCK_KEY_CODES = frozenset({"57358", "57359", "57360"})
    _KITTY_LOCK_KEY_NAMES = {
        "57358": "caps_lock",
        "57359": "scroll_lock",
        "57360": "num_lock",
    }

    # Any `CSI <code>[:...][;...] u` sequence. Group 1 is the leading key-code
    # field (before any `:` alternate-key sub-field); `_lock_key_event` checks
    # it against the lock-key set. The match is deliberately broad so the code
    # is extracted regardless of the modifier / associated-text / event-type
    # sub-fields that follow, which iTerm2 and other terminals encode in
    # varying shapes.
    _KITTY_KEY_SEQUENCE = re.compile(r"\x1b\[(\d+)[\d;:]*u")

    # Kitty extended-key sequence carrying `:` sub-fields. Textual 8.2.8
    # handles them in the associated-text field, but not the key-code or
    # modifier fields; normalize only those first two fields below.
    _KITTY_SUBFIELD_KEY = re.compile(r"\x1b\[[\d;:]*:[\d;:]*[u~ABCDEFHPQRS]")

    # iTerm2 reports the Caps Lock toggle as a `CSI u` sequence whose primary
    # key code is the *uppercase* ASCII letter that would be produced next
    # (e.g. `CSI 65 u` → 'A'), with no real modifier bits and no associated
    # text. The kitty spec requires the primary code to be the unshifted
    # (lower-case) code point, so a bare upper-case letter here is iTerm2's
    # Caps Lock artifact rather than a real key press. Group 1 is the code
    # point; group 2 the optional modifier field; group 3 the optional text.
    _KITTY_CSI_U = re.compile(
        r"\x1b\[(\d+)(?::\d+)*(?:;(\d+)[\d:]*)?(?:;(\d+)[\d:]*)?u"
    )
    _ASCII_UPPER_A = 65
    _ASCII_UPPER_Z = 90
    # Modifier mask for the "real" modifiers (shift|alt|ctrl|super|hyper|meta);
    # excludes the caps_lock (64) and num_lock (128) lock bits.
    _REAL_MODIFIER_MASK = 0b111111

    def _spurious_caps_lock(sequence: str) -> bool:
        """Whether `sequence` is iTerm2's bare Caps Lock toggle report.

        Matches a `CSI u` key whose primary code point is an upper-case ASCII
        letter with no real modifiers and no associated-text field — which the
        kitty spec never produces for a genuine key press.

        Returns:
            `True` if `sequence` is the spurious Caps Lock toggle report.
        """
        match = _KITTY_CSI_U.fullmatch(sequence)
        if match is None:
            return False
        code = int(match.group(1))
        if not _ASCII_UPPER_A <= code <= _ASCII_UPPER_Z:
            return False
        modifier_bits = (int(match.group(2)) - 1) if match.group(2) else 0
        has_text = match.group(3) is not None
        return modifier_bits & _REAL_MODIFIER_MASK == 0 and not has_text

    def _strip_kitty_subfields(sequence: str) -> str:
        """Drop unsupported `:` sub-fields from a kitty key sequence.

        Keeps the primary key code and modifier while preserving every
        colon-separated code point in the associated-text field, which
        Textual 8.2.8 handles natively.

        Returns:
            The sequence with only key-code and modifier sub-fields removed.
        """
        body, terminator = sequence[2:-1], sequence[-1]
        fields = body.split(";")
        fields[:2] = [field.split(":", 1)[0] for field in fields[:2]]
        return f"\x1b[{';'.join(fields)}{terminator}"

    def _lock_key_event(sequence: str) -> events.Key | None:
        """Return a text-free lock-key event for a kitty lock-key sequence.

        Lock keys must never produce text. Under the kitty protocol with
        associated-text reporting, terminals (notably iTerm2) encode Caps
        Lock as a `CSI 57358 ... u` sequence whose associated-text field is
        the letter the *next* key would have produced — Textual then either
        types that letter or, when `:` sub-fields are present, leaks the raw
        sequence byte by byte. Collapsing any lock-key sequence to a single
        character-less event stops both failure modes at the source, for
        every widget.

        Returns:
            A `Key` event for the lock key, or `None` if `sequence` is not a
            kitty lock-key sequence.
        """
        match = _KITTY_KEY_SEQUENCE.fullmatch(sequence)
        if match is None or match.group(1) not in _KITTY_LOCK_KEY_CODES:
            return None
        return events.Key(_KITTY_LOCK_KEY_NAMES[match.group(1)], None)

    def _emit_alt(keys: tuple, character: str | None) -> Iterable[events.Key]:
        for key in keys:
            yield events.Key(f"alt+{key.value}", character)

    def _sequence_to_key_events_with_alt(
        self: XTermParser, sequence: str, alt: bool = False
    ) -> Iterable[events.Key]:
        # Lock keys (Caps Lock / Num Lock / Scroll Lock) must never type. Emit
        # a single character-less event regardless of how the terminal encoded
        # the modifiers, associated text, or event-type sub-fields.
        if (lock_event := _lock_key_event(sequence)) is not None:
            yield lock_event
            return
        # iTerm2 reports the Caps Lock toggle as a bare upper-case letter (e.g.
        # `CSI 65 u` → 'A') rather than the kitty `57358` functional code. Drop
        # it so the toggle never types a stray capital into the input.
        if _spurious_caps_lock(sequence):
            yield events.Key("caps_lock", None)
            return
        # Normalize unsupported key-code and modifier sub-fields while leaving
        # Textual 8.2.8's colon-separated associated text intact.
        if _KITTY_SUBFIELD_KEY.fullmatch(sequence):
            sequence = _strip_kitty_subfields(sequence)
        # Fast path: \x1b<byte> on first pass. Short-circuits the ~100 ms
        # escape-delay wait when both bytes arrive together. Semantic side
        # effect: \x1b\x1b dispatches as `alt+escape` with no delay, matching
        # crossterm and Node TTY.
        if not alt and len(sequence) == _ESC_PREFIX_LEN and sequence[0] == "\x1b":
            inner = ANSI_SEQUENCES_KEYS.get(sequence[1])
            if inner is not IGNORE_SEQUENCE and isinstance(inner, tuple):
                yield from _emit_alt(inner, None)
                return
        # Correctness fix (Textualize/textual#6378): preserve `alt` on the
        # reissue path for single-byte tuple mappings.
        if alt:
            keys = ANSI_SEQUENCES_KEYS.get(sequence)
            if keys is not IGNORE_SEQUENCE and isinstance(keys, tuple):
                character = sequence if len(sequence) == 1 else None
                yield from _emit_alt(keys, character)
                return
        yield from _original(self, sequence, alt=alt)

    try:
        XTermParser._sequence_to_key_events = _sequence_to_key_events_with_alt  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning("Textual keyboard parser patch assignment rejected: %s", exc)


def _rendered_text(widget: Widget) -> str | None:
    # A widget that renders a custom visual (such as `FinalMarkdown`) can
    # publish the text its selection offsets index into.
    selectable = getattr(widget, "selectable_text", None)
    if isinstance(selectable, str):
        return selectable
    visual = widget._render()  # match Textual's get_selection path
    if isinstance(visual, (Content, Text)):
        return str(visual)
    return None


def _word_bounds(text: str, offset: Offset) -> tuple[Offset, Offset] | None:
    lines = text.splitlines()
    if not lines:
        return None

    y = min(max(offset.y, 0), len(lines) - 1)
    line = lines[y]
    if not line:
        return None

    x = min(max(offset.x, 0), len(line))
    index = min(x, len(line) - 1)
    if line[index].isspace():
        # A click just past the final character (x == len(line)) lands on the
        # virtual end-of-line position; snap back onto the trailing word so
        # double-clicking after a word still selects it. Genuine whitespace
        # clicks fall through and select nothing.
        if x == len(line) and x > 0 and not line[x - 1].isspace():
            index = x - 1
        else:
            return None

    start = index
    while start > 0 and not line[start - 1].isspace():
        start -= 1

    end = index + 1
    while end < len(line) and not line[end].isspace():
        end += 1

    return Offset(start, y), Offset(end, y)


def _word_selection(widget: Widget, selection: Selection) -> Selection | None:
    if selection.start is None or selection.end is None:
        return None

    text = _rendered_text(widget)
    if text is None:
        return None

    start, end = selection.start, selection.end
    # `Offset.transpose` is (y, x) — Textual's reading-order key. A backward
    # drag leaves end before start in reading order; normalize so the word
    # bounds below extend outward from the correct endpoints.
    if end.transpose < start.transpose:
        start, end = end, start

    start_bounds = _word_bounds(text, start)
    end_bounds = _word_bounds(text, end)
    if start_bounds is None and end_bounds is None:
        return None

    return Selection(
        start_bounds[0] if start_bounds is not None else start,
        end_bounds[1] if end_bounds is not None else end,
    )


def _select_word_at_click(widget: Widget, event: Click) -> bool:
    offset = event.get_content_offset(widget)
    if offset is None:
        return False

    text = _rendered_text(widget)
    if text is None:
        return False

    bounds = _word_bounds(text, offset)
    if bounds is None:
        widget.screen.clear_selection()
        return True

    widget.screen.selections = {widget: Selection(*bounds)}
    return True


try:
    from textual import events as _events
    from textual.screen import Screen as _Screen
    from textual.widget import Widget as _Widget

    _original_forward_event = _Screen._forward_event
    _original_watch_select_state = _Screen._watch__select_state
    _original_widget_on_click = _Widget._on_click
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual word-selection patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:

    def _is_word_select_start(screen: Screen, event: Event) -> bool:
        # Mirrors Textual's own click-chain detection (App._on_mouse_down),
        # reading its private `_click_chain_last_*` bookkeeping to recognize
        # the second press of a double-click before Textual increments the
        # chain count. Re-verify these attribute names on every Textual bump.
        if not isinstance(event, _events.MouseDown) or screen.app.mouse_captured:
            return False

        last_offset = getattr(screen.app, "_click_chain_last_offset", None)
        last_time = getattr(screen.app, "_click_chain_last_time", None)
        if last_offset != event.screen_offset or last_time is None:
            return False

        if event.time - last_time > screen.app.CLICK_CHAIN_TIME_THRESHOLD:
            return False

        select_widget, select_offset = screen.get_widget_and_offset_at(event.x, event.y)
        return (
            select_widget is not None
            and select_widget.allow_select
            and screen.allow_select
            and screen.app.ALLOW_SELECT
            and select_offset is not None
        )

    def _forward_event_with_word_select(self: Screen, event: Event) -> None:
        if isinstance(event, _events.MouseDown):
            chained = _is_word_select_start(self, event)
            block_select = chained and self.app._chained_clicks == _DOUBLE_CLICK_CHAIN
            setattr(self, _DEEPAGENTS_BLOCK_SELECT_ACTIVE, block_select)
            setattr(self, _DEEPAGENTS_WORD_SELECT_ACTIVE, chained and not block_select)
        try:
            _original_forward_event(self, event)
        finally:
            if isinstance(event, _events.MouseUp):
                setattr(self, _DEEPAGENTS_WORD_SELECT_ACTIVE, False)

    async def _watch_select_state_with_word_select(
        self: Screen,
        select_state: SelectState | None,
    ) -> None:
        result = _original_watch_select_state(self, select_state)
        # `_watch__select_state` is synchronous in the pinned Textual; the
        # isawaitable guard tolerates a future release making it a coroutine
        # without forcing a same-day patch update.
        if isawaitable(result):
            await result
        if getattr(self, _DEEPAGENTS_BLOCK_SELECT_ACTIVE, False) and select_state:
            if select_state.end is None:
                widget = select_state.start.content_widget
                if widget is not None:
                    self.selections = {widget: Selection(None, None)}
            return
        if not getattr(self, _DEEPAGENTS_WORD_SELECT_ACTIVE, False):
            return

        selections = dict(self.selections)
        changed = False
        for widget, selection in selections.items():
            word_selection = _word_selection(widget, selection)
            if word_selection is None or word_selection == selection:
                continue
            selections[widget] = word_selection
            changed = True

        if changed:
            self.selections = selections

    async def _on_click_with_word_select(self: Widget, event: Click) -> None:
        if (
            event.widget is self
            and self.allow_select
            and self.screen.allow_select
            and self.app.ALLOW_SELECT
        ):
            if event.chain == _DOUBLE_CLICK_CHAIN and _select_word_at_click(
                self, event
            ):
                await self.broker_event("click", event)
                return
            if event.chain == _TRIPLE_CLICK_CHAIN:
                self.text_select_all()
                await self.broker_event("click", event)
                return

        await _original_widget_on_click(self, event)

    try:
        _Screen._forward_event = _forward_event_with_word_select  # ty: ignore[invalid-assignment]
        _Screen._watch__select_state = _watch_select_state_with_word_select  # ty: ignore[invalid-assignment]
        _Widget._on_click = _on_click_with_word_select  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual word-selection patch assignment rejected (textual %s): %s",
            _textual_version,
            exc,
        )


try:
    from textual import events as _shift_events
    from textual.screen import Screen as _ShiftScreen
    from textual.selection import SelectEnd, SelectStart, SelectState

    _original_forward_event_with_shift = _ShiftScreen._forward_event
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual Shift+click selection patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:

    def _shift_click_anchor(screen: Screen, event: Event) -> SelectState | None:
        # When this returns None the press falls through to stock Textual,
        # which starts a fresh selection — indistinguishable from the event
        # never arriving. Before debugging the branches below, confirm the
        # terminal forwarded a shift-modified click at all (see the module
        # docstring's patch 4 note); terminals like Ghostty consume Shift+click
        # locally, so `event.shift` never becomes True here.
        if (
            not isinstance(event, _shift_events.MouseDown)
            or not event.shift
            or screen.app.mouse_captured
            or not screen.selections
        ):
            return None
        select_state = screen._select_state
        if select_state is None or select_state.end is None:
            return None
        content_widget = select_state.start.content_widget
        if content_widget is not None and not content_widget.is_attached:
            return None
        return select_state if select_state.is_attached_to_dom() else None

    def _rebase_anchor_scroll(anchor_start: SelectStart) -> SelectStart:
        # `SelectStart.pointer_start_offset` adds the scroll travelled since
        # the drag began, which tracks the viewport rather than the anchored
        # text. That is harmless mid-drag, but a Shift+click can arrive many
        # rows after the container scrolled — the transcript auto-scrolls while
        # a message streams — leaving the anchor pointing at whatever text now
        # occupies its old screen row. Fold the drift into the pointer delta
        # and re-base against the current scroll offset, so the anchor stays on
        # its original text.
        container = anchor_start.container
        drift = container.scroll_offset - anchor_start.container_initial_scroll_offset
        return SelectStart(
            container,
            anchor_start.container_pointer_delta - drift,
            anchor_start.container_initial_offset,
            container.scroll_offset,
            content_widget=anchor_start.content_widget,
            content_offset=anchor_start.content_offset,
        )

    def _extend_selection_to_click(
        screen: Screen,
        anchor: SelectState | None,
        event: _shift_events.MouseDown,
    ) -> None:
        click_state = screen._select_state
        if anchor is None or click_state is None:
            return
        click = click_state.start
        # Stock Textual clears the selection when a MouseUp lands on the
        # offset of its MouseDown. Forget the offset so the Shift+click's own
        # MouseUp leaves the extension we install below alone.
        screen._mouse_down_offset = None
        screen._select_state = SelectState(
            event.screen_offset,
            _rebase_anchor_scroll(anchor.start),
            SelectEnd(click.container, click.content_widget, click.content_offset),
        )

    def _forward_event_with_shift_select(self: Screen, event: Event) -> None:
        shift_anchor = _shift_click_anchor(self, event)
        _original_forward_event_with_shift(self, event)
        if isinstance(event, _shift_events.MouseDown):
            _extend_selection_to_click(self, shift_anchor, event)

    try:
        _ShiftScreen._forward_event = _forward_event_with_shift_select  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual Shift+click selection patch assignment rejected (textual %s): %s",
            _textual_version,
            exc,
        )


try:
    from textual.screen import Screen as _HitScreen

    _original_get_widget_and_offset_at = _HitScreen.get_widget_and_offset_at
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual detached-hit patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:

    def _get_widget_and_offset_at_attached(
        self: Screen,
        x: int,
        y: int,
    ) -> tuple[Widget | None, Offset | None]:
        """Ignore compositor hits on widgets that already left the DOM.

        Returns:
            The stock result, or `(None, None)` when the hit widget is
            detached, which sends Textual down its existing "nothing
            selectable here" branch instead of dereferencing a `None` parent.
        """
        widget, offset = _original_get_widget_and_offset_at(self, x, y)
        if (
            widget is not None
            and not isinstance(widget, _HitScreen)
            and (widget.parent is None or not widget.is_attached)
        ):
            return None, None
        return widget, offset

    try:
        _HitScreen.get_widget_and_offset_at = _get_widget_and_offset_at_attached  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual detached-hit patch assignment rejected (textual %s): %s",
            _textual_version,
            exc,
        )


try:
    from textual.screen import Screen as _ClampScreen

    _original_watch_selections_for_clamp = _ClampScreen._watch_selections
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual gutter-selection patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:

    def _watch_selections_with_gutter_clamp(
        self: Screen,
        old_selections: dict[Widget, Selection],
        selections: dict[Widget, Selection],
    ) -> Awaitable[None] | None:
        # Textual stores the new dict before invoking this watcher. Clamp that
        # object synchronously before returning the original watcher's awaitable;
        # assigning `self.selections` here would schedule this watcher again.
        block_select = getattr(self, _DEEPAGENTS_BLOCK_SELECT_ACTIVE, False)
        for widget, selection in list(selections.items()):
            from deepagents_code.tui.widgets.diff import clamp_selection

            # Expand before clamping: a partial endpoint at the first source
            # column would otherwise be dropped as a gutter-only selection.
            clamped = clamp_selection(
                widget, Selection(None, None) if block_select else selection
            )
            if clamped is None:
                del selections[widget]
            elif clamped != selection:
                selections[widget] = clamped

        result = _original_watch_selections_for_clamp(self, old_selections, selections)
        # `_watch_selections` is async in the pinned Textual; the isawaitable
        # guard tolerates a future synchronous implementation.
        return result if isawaitable(result) else None

    try:
        _ClampScreen._watch_selections = _watch_selections_with_gutter_clamp  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual gutter-selection patch assignment rejected (textual %s): %s",
            _textual_version,
            exc,
        )


try:
    from textual import timer as _timer

    _original_timer_run = _timer.Timer._run
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual timer patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:
    # SHA-256 of `inspect.getsource(Timer._run)` in Textual 8.2.8, the loop that
    # `_run_without_skip_overshoot` copies. If Textual changes the loop, compare
    # the new one with the copy before you update the digest.
    _TIMER_RUN_SHA256 = (
        "60c942a84c1a8765932ea4fe897d61a94d0a74dcd249ec0b4a6aad75757ade50"
    )

    def _is_copied_timer_run(run: FunctionType) -> bool:
        """Whether `run` is the exact `Timer._run` that the patch copies.

        A copy cannot follow upstream edits the way a wrapper does. The patch
        therefore replaces only the source it was copied from. Any other loop
        keeps running as shipped, including one that already has the corrected
        skip count and one whose source cannot be read.

        Returns:
            `True` when the source of `run` matches the copied loop.
        """
        if hasattr(run, "__wrapped__"):
            # `getsource` follows `__wrapped__` to the function inside, and a
            # wrapper around the loop is not the loop.
            return False
        try:
            # Pass the function, not its code object. For a code object,
            # `inspect` resolves the file of every loaded module to find the
            # owner, which costs more than 10 ms at startup.
            source = getsource(run)
        except Exception:
            # The guard must not stop the import, whatever `inspect` raises for
            # a loop without source or with source that it cannot parse.
            logger.debug("Cannot read the source of `Timer._run`", exc_info=True)
            return False
        return sha256(source.encode()).hexdigest() == _TIMER_RUN_SHA256

    def _count_after_skip(count: int, elapsed: float, interval: float) -> int:
        """Return the tick count to resume from once late ticks are skipped.

        `Timer._run` sleeps until tick `count + 1`, so the count to resume
        from is the number of the last tick that is already due. The next tick
        is then the first one still in the future. The stock loop adds one to
        that count, which drops a tick that is not late.

        Args:
            count: Number of the last tick that was sent or skipped.
            elapsed: Seconds since the timer started.
            interval: Seconds between ticks.

        Returns:
            The number of the last due tick, but never less than `count + 1`.
            The caller has seen tick `count + 1` come due. Float rounding can
            still put the quotient below it, and a count that does not advance
            would spin the loop.
        """
        return max(count + 1, int(elapsed / interval))

    async def _run_without_skip_overshoot(self: Timer) -> None:
        """Run the timer, and wake on the next tick after a skip.

        Copy of `Timer._run`. The only behavior change is the `count`
        assignment in the skip branch. The clock, the sleep, and the exception
        resolve through `textual.timer` on each use, as in the stock loop.
        """
        count = 0
        repeat = self._repeat
        interval = self._interval
        await self._active.wait()
        start = _timer._time.get_time()

        while repeat is None or count <= repeat:
            next_timer = start + ((count + 1) * interval)
            now = _timer._time.get_time()
            if self._skip and next_timer < now:
                count = _count_after_skip(count, now - start, interval)
                continue
            now = _timer._time.get_time()
            wait_time = max(0, next_timer - now)
            await _timer.sleep(wait_time)
            count += 1
            await self._active.wait()
            if self._reset:
                start = _timer._time.get_time()
                count = 0
                self._reset = False
                continue
            try:
                await self._tick(next_timer=next_timer, count=count)
            except _timer.EventTargetGone:
                break

    if _is_copied_timer_run(_original_timer_run):
        try:
            _timer.Timer._run = _run_without_skip_overshoot
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual timer patch assignment rejected (textual %s): %s",
                _textual_version,
                exc,
            )
    else:
        logger.warning(
            "Textual timer patch skipped (textual %s): `Timer._run` does not "
            "match the loop that the patch copies",
            _textual_version,
        )


# `SelectorKey.data` of the wake-up socket in a `_WakeableSelector`.
_WAKE_UP = object()

# Selectors of the input threads that run now. Only `append`, `remove` and
# `tuple()` touch the list. Each is atomic, so the threads need no lock.
_input_selectors: list[_WakeableSelector] = []


class _WakeableSelector(selectors.SelectSelector):
    """Input-thread selector that a `_WakingEvent` can wake.

    A wake-up ends the `select` call that waits. It also makes the next call
    that watches only the wake-up socket return at once.

    A wake-up is never reported as an event. Textual reads stdin for each
    event that `select` returns, and that read blocks when stdin is empty.

    Construction raises `OSError` or `ValueError` when the process cannot
    provide a wake-up socket that `select` accepts.
    """

    def __init__(self) -> None:
        super().__init__()
        self._woken = False
        self._wake_reader, self._wake_writer = socket.socketpair()
        try:
            self._wake_reader.setblocking(False)
            self._wake_writer.setblocking(False)
            super().register(self._wake_reader, selectors.EVENT_READ, _WAKE_UP)
            # `select` rejects a descriptor above its set size (1024 on Linux
            # and macOS). Fail here, not on each pass of the input loop.
            super().select(0)
        except BaseException:
            self.close()
            raise
        _input_selectors.append(self)

    def wake(self) -> None:
        """Make a `select` call that waits return now."""
        self._woken = True
        # A full buffer means that a wake-up is already pending. A closed
        # socket means that the input thread is gone.
        with contextlib.suppress(OSError):
            self._wake_writer.send(b"\0")

    def select(
        self, timeout: float | None = None
    ) -> list[tuple[selectors.SelectorKey, int]]:
        """Wait for input, a wake-up, or the timeout.

        Returns:
            The ready keys, without the wake-up key.
        """
        if self._woken and len(self.get_map()) == 1:
            # Textual makes its last call after it unregisters stdin, so the
            # stock call can only sleep. Skip one call for each wake-up, so
            # that a loop without stdin cannot spin.
            self._woken = False
            return []
        ready = super().select(timeout)
        if any(key.data is _WAKE_UP for key, _ in ready):
            with contextlib.suppress(OSError):
                self._wake_reader.recv(1024)
        return [(key, mask) for key, mask in ready if key.data is not _WAKE_UP]

    def close(self) -> None:
        """Release the selector and both ends of its wake-up channel."""
        with contextlib.suppress(ValueError):
            _input_selectors.remove(self)
        super().close()
        self._wake_reader.close()
        self._wake_writer.close()


class _WakingEvent(threading.Event):
    """`Event` whose `set` also wakes the input threads out of `select`."""

    def set(self) -> None:
        """Set the flag, then wake each input selector."""
        super().set()
        for selector in tuple(_input_selectors):
            selector.wake()


def _input_selector() -> selectors.BaseSelector:
    """Build the selector for a Textual input thread.

    Returns:
        A wakeable selector. When the process cannot provide its wake-up
            socket, the stock selector, which keeps Textual's own stop wait.
    """
    try:
        return _WakeableSelector()
    except (OSError, ValueError) as exc:
        logger.warning("Textual input thread keeps its stock stop wait: %s", exc)
        return selectors.SelectSelector()


class _DriverSelectors:
    """The `selectors` module as `linux_driver` sees it."""

    SelectSelector = staticmethod(_input_selector)

    def __getattr__(self, name: str) -> object:
        return getattr(selectors, name)


def _require_stock_input_loop(driver: ModuleType) -> None:
    """Check that `driver` has the input loop that the wake-up patch needs.

    The patch works only when the loop builds its selector through the
    `selectors` name of the module, and stops on an `Event` that comes from
    the `Event` name of the module.

    Raises:
        AttributeError: If the module has another shape.
    """
    loop_names = driver.LinuxDriver.run_input_thread.__code__.co_names
    if (
        driver.selectors is not selectors
        or driver.Event is not threading.Event
        or not {"selectors", "SelectSelector", "exit_event"}.issubset(loop_names)
    ):
        msg = "linux_driver does not have the expected input loop"
        raise AttributeError(msg)


# Textual uses `LinuxDriver` on each platform but Windows, where the module
# cannot be imported.
if sys.platform != "win32":
    try:
        from textual.drivers import linux_driver as _linux_driver

        _require_stock_input_loop(_linux_driver)
    except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual input-thread stop patch skipped (textual %s): %s",
            _textual_version,
            exc,
        )
    else:
        try:
            _linux_driver.selectors = _DriverSelectors()  # ty: ignore[invalid-assignment]
            _linux_driver.Event = _WakingEvent  # ty: ignore[invalid-assignment]
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual input-thread stop patch assignment rejected (textual %s): %s",
                _textual_version,
                exc,
            )


try:
    from textual.layouts.stream import StreamLayout as _StreamLayout
    from textual.widget import Widget as _RowWidget

    _original_stream_arrange = _StreamLayout.arrange
    # The methods that keep the counters `_layout_version` reads. Fail here,
    # not in a layout pass, if Textual renames one of them.
    _layout_counter_methods = (
        _RowWidget.refresh,
        _RowWidget._check_refresh,
        _RowWidget.arrange,
    )
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual stream-layout patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:
    # SHA-256 of `inspect.getsource(StreamLayout.arrange)` in Textual 8.2.8.
    # `_arrange_with_row_records` depends on how that method reads the screen's
    # record and its own cached placements. If Textual changes the method,
    # check both before you update the digest.
    _STREAM_ARRANGE_SHA256 = (
        "1477848c41a02041e1c86e63dcce6c6459a7b15fee00ecedb9c644708a679622"
    )
    _DEEPAGENTS_ROW_STATE = "_deepagents_row_state"

    class _LayoutVersions(NamedTuple):
        """The layout versions that one `StreamLayout.arrange` call saw."""

        parent: int | None
        """Version of the widget that owns the rows."""
        rows: list[int | None]
        """Version of each arranged row, in order."""

    def _is_known_stream_arrange(arrange: FunctionType) -> bool:
        """Whether `arrange` is the `StreamLayout.arrange` the patch was written for.

        The wrapper gives the stock method a record and reads its cache. That
        is correct only for the method body it was checked against. Any other
        body keeps running as shipped, including one that Textual has already
        corrected and one whose source cannot be read.

        Returns:
            `True` when the source of `arrange` is the one from Textual 8.2.8.
        """
        if hasattr(arrange, "__wrapped__"):
            # `getsource` follows `__wrapped__` to the function inside, and a
            # wrapper around the method is not the method.
            return False
        try:
            # Pass the function, not its code object. For a code object,
            # `inspect` resolves the file of every loaded module to find the
            # owner, which is slow at startup.
            source = getsource(arrange)
        except Exception:
            # The guard must not stop the import, whatever `inspect` raises for
            # a method without source or with source that it cannot parse.
            logger.debug(
                "Cannot read the source of `StreamLayout.arrange`", exc_info=True
            )
            return False
        return sha256(source.encode()).hexdigest() == _STREAM_ARRANGE_SHA256

    def _keeps_layout_counters() -> bool:
        """Whether Textual counts layout changes where `_layout_version` reads them.

        Returns:
            `True` when `Widget.refresh` and `Widget._check_refresh` count
            layout requests, and `Widget.arrange` keys its cache on the counter
            of the child list.
        """
        refresh, check_refresh, arrange = (
            frozenset(getattr(getattr(method, "__code__", None), "co_names", ()))
            for method in _layout_counter_methods
        )
        requests = {"_layout_required", "_layout_updates"}
        return (
            requests <= refresh
            and requests <= check_refresh
            and {"_nodes", "_updates"} <= arrange
        )

    def _layout_version(widget: Widget) -> int | None:
        """Return a number that changes when the layout of `widget` can change.

        Textual raises `_layout_updates` when the widget asks for a layout, and
        when a widget below it does. It raises the counter of the child list
        on each mount, removal, and `display` change below the widget.

        Returns:
            The sum of both counters. `None` while a request of the widget
            waits for its idle turn: Textual does not count a further request
            until then, so the widget must count as changed.
        """
        if widget._layout_required:
            return None
        return widget._layout_updates + widget._nodes._updates

    def _changed_rows(
        children: list[Widget],
        placements: list[WidgetPlacement],
        seen: list[int | None],
        current: list[int | None],
    ) -> set[Widget]:
        """Return the rows whose cached placement is out of date.

        Args:
            children: The rows to arrange.
            placements: The cached placement of each row from the last call.
            seen: The version of each row at the last call.
            current: The version of each row now.

        Returns:
            Each row with a new version, and every row from the first one that
            is not at its old index.
        """
        rows: set[Widget] = set()
        kept = 0
        for child, placement, before, now in zip(
            children, placements, seen, current, strict=False
        ):
            if placement.widget is not child:
                break
            if before is None or before != now:
                rows.add(child)
            kept += 1
        # A row after a mounted, removed, or hidden one can be at its old index
        # again. The stock loop would keep its placement, and with it a `y`
        # that no longer follows the rows before it.
        rows.update(children[kept:])
        return rows

    def _rows_to_measure(
        layout: StreamLayout,
        parent: Widget,
        children: list[Widget],
        current: _LayoutVersions,
        recorded: set[Widget] | None,
    ) -> set[Widget]:
        """Return the record that tells `layout` which rows changed.

        Args:
            layout: The stream layout of `parent`.
            parent: The widget that owns the rows.
            children: The rows to arrange.
            current: The versions of `parent` and `children` now.
            recorded: The record that the screen holds for `parent`.

        Returns:
            The rows to measure again: every row when nothing shows which ones
            changed. A set that holds only `parent` keeps every cached
            placement. An empty set leaves the screen's record as it is.
        """
        state: tuple[list[WidgetPlacement], _LayoutVersions] | None = getattr(
            layout, _DEEPAGENTS_ROW_STATE, None
        )
        if state is None or state[0] is not layout._cached_placements:
            # The versions are not the ones of the cache that the layout holds.
            return set(children)
        placements, seen = state
        rows = _changed_rows(children, placements, seen.rows, current.rows)
        if rows:
            return rows
        if current.parent is None or current.parent != seen.parent:
            # The parent changed and no row accounts for it.
            return set(children)
        # No row changed. Keep what the screen recorded. Without a record, name
        # a widget that is not a row, so that the layout keeps every placement.
        return set() if recorded else {parent}

    def _arrange_with_row_records(
        self: StreamLayout,
        parent: Widget,
        children: list[Widget],
        size: Size,
        greedy: bool = True,
    ) -> ArrangeResult:
        """Arrange the rows, and keep each row before the first changed one.

        The stock method keeps a cached placement only for a row before the
        first one in the screen's record. This wrapper adds the changed rows to
        that record for the length of the call. The screen's own entries stay
        in it, so the layout still measures each row that the screen recorded.

        Textual calls the method twice in a layout pass: first with no height,
        to size the container, then with that height, to place the rows. The
        second call can keep the placements of the first one, so a row must
        take its height from its content and not from the container.

        Returns:
            The placements from the stock method.
        """
        records = getattr(parent.screen, "_layout_widgets", None) if children else None
        if not isinstance(records, dict):
            return _original_stream_arrange(self, parent, children, size, greedy)
        current = _LayoutVersions(
            _layout_version(parent), [_layout_version(child) for child in children]
        )
        recorded = records.get(parent)
        rows = _rows_to_measure(self, parent, children, current, recorded)
        if rows:
            records[parent] = rows.union(recorded) if recorded else rows
        try:
            placements = _original_stream_arrange(self, parent, children, size, greedy)
        finally:
            # The screen tests this mapping to choose its next layout pass, so
            # it must hold only what the screen wrote.
            if rows and recorded is None:
                records.pop(parent, None)
            elif rows:
                records[parent] = recorded
        # The versions are from before the call. A change that the call itself
        # makes then shows as a new version at the next call.
        setattr(self, _DEEPAGENTS_ROW_STATE, (placements, current))
        return placements

    if getattr(_original_stream_arrange, "__name__", None) == (
        _arrange_with_row_records.__name__
    ):
        # This module ran before in this process, and its wrapper is in place.
        logger.debug("Textual stream-layout patch is already installed")
    elif not _is_known_stream_arrange(_original_stream_arrange):
        logger.warning(
            "Textual stream-layout patch skipped (textual %s): "
            "`StreamLayout.arrange` does not match the method that the patch "
            "was written for",
            _textual_version,
        )
    elif not _keeps_layout_counters():
        logger.warning(
            "Textual stream-layout patch skipped (textual %s): `Widget` does "
            "not keep the layout counters that the patch reads",
            _textual_version,
        )
    else:
        try:
            _StreamLayout.arrange = _arrange_with_row_records  # ty: ignore[invalid-assignment]
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual stream-layout patch assignment rejected (textual %s): %s",
                _textual_version,
                exc,
            )
