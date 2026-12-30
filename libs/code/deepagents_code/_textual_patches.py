r"""Runtime patches over Textual internals, imported for side effect.

This module hosts thirteen independent best-effort patches over private Textual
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
    drag) to word boundaries. Triple-click selects a block and dragging on
    the third press extends by whole blocks. No upstream issue tracks this yet,
    so it stays until Textual grows native word and block selection.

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

10. Stream layout placement reuse. `layout: stream`, which the transcript uses,
    keeps the placements of the children that did not change. It reads the
    changed children of a container from `Screen._layout_widgets`, which
    `Screen._on_layout` fills while it walks the ancestors of the widget that
    asked for layout. Stock Textual tests `widget not in self._layout_widgets`,
    which looks at the keys of that dict, and the previous step of the walk has
    just made `widget` a key. Only the first ancestor is therefore recorded.
    For a reply that streams into `FinalMarkdown` inside `AssistantMessage`,
    the set for the transcript stays empty, and the layout measures every row
    again on each update.

    The patch has two parts. The first is a copy of `Screen._on_layout` that
    records the changed child at each level. The second wraps
    `StreamLayout.arrange`, because a set that is rarely empty exposes two
    cases in which the stock layout reuses a stale placement: a row that
    comes after a row whose position in the child list changed, and a row
    whose `Layout` message has not reached the screen yet. The wrapper drops
    the cached placements from the first row that moved or asked for layout.
    Both parts apply only while the source of both functions is the one they
    were written against. Otherwise the stock code keeps running. Remove the
    patch when Textual records the changed child at every level.

11. Full-map invalidation on repaint. The compositor keeps a map of where
    every mounted widget is. `Compositor.update_widgets` marks that map stale
    whenever a widget that is not on screen asks for a repaint, and the next
    geometry lookup (`Widget.region`, `Widget.size`) then arranges every
    mounted widget again. In a long transcript that takes several
    milliseconds, and it repeats: a spinner that ticks while the user has
    scrolled away from it, or a status line inside a folded tool row, asks for
    a repaint many times a second. A repaint cannot move a widget. The patch
    therefore keeps the map when each such widget is already in it (placed,
    but out of view) or sits in a `display: none` subtree (no layout places
    it). A widget that the map may not know yet still marks it stale. The
    patch wraps the stock method, and applies only while the source of
    `update_widgets` and `full_map` is the one it was validated against.
    Otherwise the stock method keeps running. No upstream issue tracks this
    yet; remove the patch when Textual stops marking the map stale for
    repaints.

12. Layout requests from hidden subtrees. A widget asks for a layout by
    posting `messages.Layout` to its screen, and the screen then arranges the
    whole widget tree again. Textual sends that message even when an ancestor
    of the widget is `display: none`. No layout arranges such a widget, so the
    pass cannot change what is on screen, and its cost grows with the mounted
    transcript. A tool row that is folded into a collapsed group asks for
    several of these passes per tool call. The patch wraps
    `Widget._check_refresh` and prevents only that message while an ancestor
    is hidden. The stock method still runs, so the widget and its ancestors
    drop their cached sizes and arrangements exactly as before. It runs in two
    passes, so that the widget's repaint and style messages are posted outside
    the prevention and do not carry it into their handlers. Revealing the
    ancestor changes its `display` style, and that change requests a layout
    from the ancestor itself. Once nothing above it is hidden either, the
    request reaches the screen, and the pass arranges the subtree from those
    cleared caches. A widget that is hidden itself keeps its requests, because
    hiding it has to close the gap it leaves. The patch applies only while
    `_check_refresh` itself reads the request flags, clears the ancestor
    caches and posts the message. Remove it when Textual skips these requests.

13. Input thread that cannot keep the process alive. `LinuxDriver` starts its
    input thread as a non-daemon thread and stops it only in `disable_input`,
    which the app calls when it shuts down. A process that leaves the event
    loop without that shutdown therefore waits for the thread forever at
    interpreter exit. Once the terminal is gone the thread also spins, because
    each read returns end of file at once: the process stays behind and holds
    a CPU core. The patch replaces the `Thread` name in the `linux_driver`
    module namespace with a subclass that always runs as a daemon thread, so
    interpreter exit does not wait for it. A quit or a suspend still joins the
    thread in `disable_input`. Remove when Textual's input thread cannot
    outlive the main thread.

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
from typing import TYPE_CHECKING

from rich.text import Text
from textual import __version__ as _textual_version
from textual.content import Content
from textual.geometry import Offset
from textual.selection import Selection

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from types import FunctionType, ModuleType

    from textual.events import Click, Event
    from textual.geometry import Size
    from textual.layout import ArrangeResult
    from textual.layouts.stream import StreamLayout
    from textual.messages import Layout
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
_DEEPAGENTS_LAYOUT_COUNTS = "_deepagents_layout_counts"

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


def _block_selection(widget: Widget, selection: Selection) -> Selection | None:
    from deepagents_code.tui.widgets.final_markdown import FinalMarkdown
    from deepagents_code.tui.widgets.messages import QueuedUserMessage, UserMessage

    if isinstance(widget, (FinalMarkdown, UserMessage, QueuedUserMessage)):
        return widget.expand_block_selection(selection)
    return None


def _select_block_at_click(widget: Widget, event: Click) -> None:
    hit, offset = widget.screen.get_widget_and_offset_at(*event.screen_offset)
    if hit is widget and offset is not None:
        block = _block_selection(widget, Selection(offset, offset))
        if block is None:
            widget.text_select_all()
        else:
            widget.screen.selections = {widget: block}
    else:
        widget.screen.clear_selection()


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
                offset = select_state.start.content_offset
                if widget is not None and offset is not None:
                    self.selections = {widget: Selection(offset, offset)}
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
                _select_block_at_click(self, event)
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
            expanded = (
                _block_selection(widget, selection) or Selection(None, None)
                if block_select
                else selection
            )
            clamped = clamp_selection(widget, expanded)
            if clamped is None:
                del selections[widget]
            elif clamped is not selection:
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


def _has_source(function: FunctionType, digest: str) -> bool:
    """Whether `function` is the exact source that a patch was written for.

    Returns:
        `True` when the SHA-256 of the source of `function` is `digest`.
            `False` for any other source, for a wrapper, and for a function
            whose source cannot be read.
    """
    if hasattr(function, "__wrapped__"):
        # `getsource` follows `__wrapped__` to the function inside, and a
        # wrapper around a function is not that function.
        return False
    try:
        # Pass the function, not its code object. For a code object,
        # `inspect` resolves the file of every loaded module to find the
        # owner, which costs more than 10 ms at startup.
        source = getsource(function)
    except Exception:
        # The guard must not stop the import, whatever `inspect` raises for
        # a function without source or with source that it cannot parse.
        logger.debug("Cannot read the source of %r", function, exc_info=True)
        return False
    return sha256(source.encode()).hexdigest() == digest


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
        return _has_source(run, _TIMER_RUN_SHA256)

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


def _require_layout_request_count(widget: type[Widget]) -> None:
    """Check that a widget counts the layout requests of its subtree.

    The stream layout patch reads `Widget._layout_updates` to find the rows
    that changed. That works only while `refresh` counts a request of the
    widget itself and `_check_refresh` counts one for each ancestor.

    Raises:
        AttributeError: If either method no longer touches the counter.
    """
    for method in (widget.refresh, widget._check_refresh):
        if "_layout_updates" not in method.__code__.co_names:
            msg = f"`Widget.{method.__name__}` does not count layout requests"
            raise AttributeError(msg)


try:
    from textual.layouts import stream as _stream
    from textual.screen import Screen as _LayoutScreen
    from textual.widget import Widget as _LayoutWidget

    _original_on_layout = _LayoutScreen._on_layout
    _original_stream_arrange = _stream.StreamLayout.arrange
    _require_layout_request_count(_LayoutWidget)
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual stream layout patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:
    # SHA-256 of `inspect.getsource` of the two functions in Textual 8.2.8.
    # `_on_layout_recording_every_level` copies the first, and both parts rely
    # on how the second reads `Screen._layout_widgets` and its cached
    # placements. If Textual changes either function, compare the new source
    # with the patch before you update a digest.
    _ON_LAYOUT_SHA256 = (
        "55209a37fad6f883be69ba32281e3fd7b36ba7f661c4bc619f6a7435ca2e6799"
    )
    _STREAM_ARRANGE_SHA256 = (
        "1477848c41a02041e1c86e63dcce6c6459a7b15fee00ecedb9c644708a679622"
    )

    async def _on_layout_recording_every_level(  # noqa: RUF029  # stock handler is a coroutine
        self: Screen, message: Layout
    ) -> None:
        """Record the child that changed for each ancestor of the requester.

        Copy of `Screen._on_layout`. The only behavior change is the
        membership test: the stock handler looks for `widget` in the keys of
        `_layout_widgets`, and this one looks in the set of the ancestor.
        """
        message.stop()
        message.prevent_default()

        layout_required = False
        widget = message.widget
        for ancestor in message.widget.ancestors:
            if not isinstance(ancestor, _LayoutWidget):
                break
            changed = self._layout_widgets.setdefault(ancestor, set())
            if widget not in changed:
                changed.add(widget)
                layout_required = True
            if not ancestor.styles.auto_dimensions:
                break
            widget = ancestor

        if layout_required and not self._layout_required:
            self._layout_required = True
            self.check_idle()

    def _drop_changed_placements(layout: StreamLayout, children: list[Widget]) -> None:
        """Keep the cached placements only up to the first row that changed.

        `StreamLayout.arrange` pairs each child with the cached placement at
        the same index, and trusts `Screen._layout_widgets` to name the rows
        that changed. That is not enough in two cases:

        - A pair that does not match is measured again, but a later pair that
            matches is reused with its old offset. That offset is wrong when
            a row of another height took the place of a row before it.
        - A row that has asked for layout is not in `_layout_widgets` until
            the screen receives its `Layout` message. A refresh that another
            row started can run first.

        A widget counts its layout requests, and those of its descendants,
        in `_layout_updates`, which Textual also uses as a cache key for the
        box model. A row whose count differs from the count at the last
        arrangement is a row that changed.
        """
        cached = layout._cached_placements
        if cached is None:
            return
        counts: list[int] = getattr(layout, _DEEPAGENTS_LAYOUT_COUNTS, [])
        unchanged = 0
        for child, placement, count in zip(children, cached, counts, strict=False):
            if child is not placement.widget or child._layout_updates != count:
                break
            unchanged += 1
        if unchanged < len(cached):
            layout._cached_placements = cached[:unchanged]

    def _arrange_reusing_unchanged_rows(
        self: StreamLayout,
        parent: Widget,
        children: list[Widget],
        size: Size,
        greedy: bool = True,  # Textual's signature
    ) -> ArrangeResult:
        """Arrange a stream layout, and reuse placements only for unchanged rows.

        Returns:
            The placements from the stock `StreamLayout.arrange`.
        """
        _drop_changed_placements(self, children)
        # Read the counts first: a row that asks for layout while it is
        # measured must count as changed the next time.
        counts = [child._layout_updates for child in children]
        placements = _original_stream_arrange(self, parent, children, size, greedy)
        setattr(self, _DEEPAGENTS_LAYOUT_COUNTS, counts)
        return placements

    if _has_source(_original_on_layout, _ON_LAYOUT_SHA256) and _has_source(
        _original_stream_arrange, _STREAM_ARRANGE_SHA256
    ):
        try:
            # The wrapper first: alone it only measures more rows, while the
            # handler alone would leave the two stale cases above.
            _stream.StreamLayout.arrange = _arrange_reusing_unchanged_rows
            _LayoutScreen._on_layout = _on_layout_recording_every_level
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual stream layout patch assignment rejected (textual %s): %s",
                _textual_version,
                exc,
            )
    else:
        logger.warning(
            "Textual stream layout patch skipped (textual %s): `Screen._on_layout` "
            "or `StreamLayout.arrange` does not match the source that the patch "
            "was written for",
            _textual_version,
        )


try:
    from textual._compositor import Compositor as _MapCompositor  # noqa: PLC2701

    _original_update_widgets = _MapCompositor.update_widgets
    _original_full_map = _MapCompositor.full_map.fget
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual compositor-map patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:
    # SHA-256 of the source of `Compositor.update_widgets` followed by that of
    # the `Compositor.full_map` getter in Textual 8.2.8. Together they define
    # when `_full_map` is current, which `_update_widgets_keeping_full_map`
    # relies on. If Textual changes either, check that a clear
    # `_full_map_invalidated` still means `_full_map` holds every placed widget
    # before you update the digest.
    _COMPOSITOR_MAP_SHA256 = (
        "b710034b21a2bbcffd3759fa23feb23377a72b3cffe93ddf2d7ec8be517c4223"
    )

    def _is_validated_map_code(
        update_widgets: Callable[..., object], full_map: Callable[..., object] | None
    ) -> bool:
        """Whether the two compositor functions are the ones the patch was written for.

        The wrapper reads private compositor state, so it replaces only the
        code it was validated against. Any other code keeps running as
        shipped, including code whose source cannot be read.

        Args:
            update_widgets: The `Compositor.update_widgets` to check.
            full_map: The getter of `Compositor.full_map` to check.

        Returns:
            `True` when the joined source of both matches the digest.
        """
        if full_map is None:
            return False
        try:
            source = getsource(update_widgets) + getsource(full_map)
        except Exception:
            # The guard must not stop the import, whatever `inspect` raises.
            logger.debug("Cannot read the compositor source", exc_info=True)
            return False
        return sha256(source.encode()).hexdigest() == _COMPOSITOR_MAP_SHA256

    def _left_out_of_layout(widget: Widget) -> bool:
        """Whether no layout can place `widget`, so the full map cannot hold it.

        A layout arranges only the children whose `display` is on, and the
        compositor reaches a widget only through its arranged ancestors. A
        widget's own `display` counts only when its parent's layout places it:
        a scrollbar is placed by the widget that owns it, whatever its own
        `display` says.

        Returns:
            `True` when `widget` or one of its ancestors is not displayed.
        """
        parent = widget.parent
        if not widget.display and parent is not None and widget in parent.children:
            return True
        while parent is not None:
            if not parent.display:
                return True
            parent = parent.parent
        return False

    def _update_widgets_keeping_full_map(
        self: _MapCompositor, widgets: set[Widget]
    ) -> None:
        """Update `widgets` without marking a current full map stale for a repaint.

        The stock method marks the full map stale when any of `widgets` is not
        on screen. This wrapper first drops the ones that cannot change the
        map: a widget the map already holds, and a widget no layout can place.
        The stock method skips both anyway when it collects dirty regions, so
        only the stale mark differs. A dropped widget keeps its repaint
        regions and paints its latest content once it comes into view.
        """
        if not self._full_map_invalidated:
            visible = self.visible_widgets
            placed = self._full_map
            widgets = {
                widget
                for widget in widgets
                if widget in visible
                or not (widget in placed or _left_out_of_layout(widget))
            }
        _original_update_widgets(self, widgets)

    if _is_validated_map_code(_original_update_widgets, _original_full_map):
        try:
            _MapCompositor.update_widgets = _update_widgets_keeping_full_map  # ty: ignore[invalid-assignment]
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual compositor-map patch assignment rejected (textual %s): %s",
                _textual_version,
                exc,
            )
    else:
        logger.warning(
            "Textual compositor-map patch skipped (textual %s): the compositor "
            "does not match the code that the patch was validated against",
            _textual_version,
        )


def _require_stock_check_refresh(check_refresh: FunctionType) -> None:
    """Check that `check_refresh` requests a layout the way the patch assumes.

    The hidden-layout patch drops the `Layout` message that the method posts.
    That is safe only while the method itself reads the layout flag and clears
    the ancestor arrangement caches before it posts. If Textual moves the cache
    clearing into the message handler, a dropped message would leave stale
    caches behind. The patch also sets the request flags aside between its two
    passes, so the method has to be the one that reads them.

    Raises:
        AttributeError: If the method has another shape.
    """
    names = check_refresh.__code__.co_names
    expected = {
        "_refresh_styles_required",
        "_scroll_required",
        "_repaint_required",
        "_layout_required",
        "_clear_arrangement_cache",
        "Layout",
    }
    if not expected.issubset(names):
        msg = "Widget._check_refresh does not post the expected layout request"
        raise AttributeError(msg)


try:
    from textual.messages import Layout as _LayoutRequest
    from textual.widget import Widget as _LayoutWidget

    _original_check_refresh = _LayoutWidget._check_refresh
    _require_stock_check_refresh(_original_check_refresh)
except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
    logger.warning(
        "Textual hidden-layout patch skipped (textual %s): %s",
        _textual_version,
        exc,
    )
else:

    def _has_hidden_ancestor(widget: Widget) -> bool:
        """Whether an ancestor of `widget` is `display: none`.

        The widget's own `display` is not consulted. A widget that hides itself
        must still request the layout that closes the gap it leaves.

        Returns:
            `True` when no layout pass can arrange `widget`.
        """
        node = widget._parent
        while isinstance(node, _LayoutWidget):
            if not node.display:
                return True
            node = node._parent
        return False

    def _check_refresh_without_hidden_layout(self: Widget) -> None:
        """Run the stock refresh check, minus a layout request nobody can see.

        `prevent` drops the `Layout` message, and `_check_refresh` is the one
        place in Textual that posts it. Any other message posted inside the
        block would carry the prevention into its own handler, though, so the
        check runs twice. The first pass has the layout request set aside, and
        the scroll request with it, because stock handles that one differently
        next to a layout. The style and repaint messages go out as usual. The
        second pass has only those two requests left. Stock clears the caches,
        drops the scroll request the way it does next to any layout, and posts
        nothing but the prevented message.
        """
        if not (self._layout_required and _has_hidden_ancestor(self)):
            _original_check_refresh(self)
            return
        scroll_required = self._scroll_required
        self._layout_required = self._scroll_required = False
        try:
            _original_check_refresh(self)
        finally:
            self._layout_required = True
            self._scroll_required = scroll_required
        with self.prevent(_LayoutRequest):
            _original_check_refresh(self)

    try:
        _LayoutWidget._check_refresh = _check_refresh_without_hidden_layout  # ty: ignore[invalid-assignment]
    except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual hidden-layout patch assignment rejected (textual %s): %s",
            _textual_version,
            exc,
        )


class _DaemonThread(threading.Thread):
    """`Thread` that always runs as a daemon thread."""

    def start(self) -> None:
        """Mark the thread as a daemon thread, then start it."""
        self.daemon = True
        super().start()


def _require_stock_input_thread(driver: ModuleType) -> None:
    """Check that `driver` starts its input thread the way the patch needs.

    The patch works only when the driver builds the thread through the
    `Thread` name of the module.

    Raises:
        AttributeError: If the module has another shape.
    """
    start_names = driver.LinuxDriver.start_application_mode.__code__.co_names
    if driver.Thread is not threading.Thread or "Thread" not in start_names:
        msg = "linux_driver does not start the expected input thread"
        raise AttributeError(msg)


if sys.platform != "win32":
    try:
        from textual.drivers import linux_driver as _input_thread_driver

        _require_stock_input_thread(_input_thread_driver)
    except (ImportError, AttributeError) as exc:  # pragma: no cover - defensive
        logger.warning(
            "Textual daemon input-thread patch skipped (textual %s): %s",
            _textual_version,
            exc,
        )
    else:
        try:
            _input_thread_driver.Thread = _DaemonThread  # ty: ignore[invalid-assignment]
        except (AttributeError, TypeError) as exc:  # pragma: no cover - defensive
            logger.warning(
                "Textual daemon input-thread patch assignment rejected "
                "(textual %s): %s",
                _textual_version,
                exc,
            )
