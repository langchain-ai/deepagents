"""Modal Vim editing engine for multi-line Textual `TextArea` prompts.

Provides Normal, Insert, Visual, and Visual-Line modes shared across the primary
chat input (`ChatTextArea`) and inline prompts (`InlinePromptTextArea`).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from textual.widgets.text_area import Selection

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual import events
    from textual.widgets import TextArea

Location = tuple[int, int]

_WORD_SPACE = 0
_WORD_KEYWORD = 1
_WORD_PUNCT = 2

_OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}", "<": ">"}
_CLOSE_TO_OPEN: dict[str, str] = {v: k for k, v in _OPEN_TO_CLOSE.items()}
_MATCH_PAIRS: dict[str, str] = {
    "(": ")",
    ")": "(",
    "[": "]",
    "]": "[",
    "{": "}",
    "}": "{",
}
_OBJECT_DELIMS: dict[str, tuple[str, str]] = {
    "(": ("(", ")"),
    ")": ("(", ")"),
    "b": ("(", ")"),
    "[": ("[", "]"),
    "]": ("[", "]"),
    "{": ("{", "}"),
    "}": ("{", "}"),
    "B": ("{", "}"),
    "<": ("<", ">"),
    ">": ("<", ">"),
}
_QUOTE_CHARS: frozenset[str] = frozenset({'"', "'", "`"})
_MAX_COUNT = 10_000


class VimMode(StrEnum):
    """Active editing mode when Vim keybindings are enabled."""

    INSERT = "insert"
    NORMAL = "normal"
    VISUAL = "visual"
    VISUAL_LINE = "visual_line"


class VimKeyOutcome(StrEnum):
    """How the host `TextArea` should proceed after Vim processes a key."""

    CONSUMED = "consumed"
    IGNORED = "ignored"
    SUBMIT = "submit"
    HISTORY_PREV = "history_prev"
    HISTORY_NEXT = "history_next"


@dataclass
class _MotionResult:
    """Target location and range semantics produced by a Vim motion."""

    target: Location
    inclusive: bool = False
    linewise: bool = False


@dataclass
class _RecordedChange:
    """Replayable representation of the last mutating command for `.` repeat."""

    kind: str
    count: int = 1
    operator: str | None = None
    motion: str | None = None
    motion_arg: str | None = None
    text_obj_around: bool = False
    text_obj: str | None = None
    char_arg: str | None = None
    inserted: str = ""
    enter_cmd: str | None = None


@dataclass
class _InsertRecording:
    """Tracks edits typed during an Insert session so `.` can replay them."""

    change: _RecordedChange
    buffer: list[str]


def _char_class(ch: str, *, big_word: bool) -> int:
    """Classify a character into whitespace, keyword, or punctuation.

    Returns:
        Integer word class for Vim word-boundary detection.
    """
    if ch.isspace():
        return _WORD_SPACE
    if big_word or ch.isalnum() or ch == "_":
        return _WORD_KEYWORD
    return _WORD_PUNCT


def _clamp_normal(lines: list[str], loc: Location) -> Location:
    """Clamp `(row, col)` to a valid Normal-mode cursor position.

    Returns:
        Clamped `(row, col)` lying on a character or at column 0 of an empty line.
    """
    if not lines:
        return (0, 0)
    row = max(0, min(loc[0], len(lines) - 1))
    line = lines[row]
    col = 0 if not line else max(0, min(loc[1], len(line) - 1))
    return (row, col)


def _clamp_insert(lines: list[str], loc: Location) -> Location:
    """Clamp `(row, col)` to a valid Insert-mode cursor position.

    Returns:
        Clamped `(row, col)` allowing one position past the last character.
    """
    if not lines:
        return (0, 0)
    row = max(0, min(loc[0], len(lines) - 1))
    col = max(0, min(loc[1], len(lines[row])))
    return (row, col)


def _first_non_blank(line: str) -> int:
    """Return the index of the first non-whitespace character, or `0` if blank."""
    for idx, ch in enumerate(line):
        if not ch.isspace():
            return idx
    return 0


def _step_forward(lines: list[str], loc: Location) -> Location | None:
    """Advance one character forward across lines.

    Returns:
        Next `(row, col)` location, or `None` at end of document.
    """
    row, col = loc
    if col + 1 < len(lines[row]):
        return (row, col + 1)
    if row + 1 < len(lines):
        return (row + 1, 0)
    return None


def _step_backward(lines: list[str], loc: Location) -> Location | None:
    """Move one character backward across lines.

    Returns:
        Previous `(row, col)` location, or `None` at start of document.
    """
    row, col = loc
    if col > 0:
        return (row, col - 1)
    if row > 0:
        prev_line = lines[row - 1]
        return (row - 1, max(0, len(prev_line) - 1))
    return None


def _word_forward_once(
    lines: list[str], loc: Location, *, big_word: bool
) -> tuple[Location, bool]:
    """Move forward by one word/WORD.

    Returns:
        `(location, reached_eol_past_end)` where `reached_eol_past_end` is `True`
        when the motion hit end-of-document (used by operators to delete through
        the final character).
    """
    row, col = loc
    line = lines[row]
    if not line:
        return ((row + 1, 0), False) if row + 1 < len(lines) else ((row, 0), True)

    start_cls = _char_class(line[col], big_word=big_word)
    if start_cls != _WORD_SPACE:
        while (
            col < len(line) and _char_class(line[col], big_word=big_word) == start_cls
        ):
            col += 1

    while True:
        while col < len(lines[row]) and lines[row][col].isspace():
            col += 1
        if col < len(lines[row]):
            return (row, col), False
        if row + 1 >= len(lines):
            return (row, len(lines[row])), True
        row += 1
        col = 0
        if not lines[row]:
            return (row, 0), False


def _word_forward_for_operator(
    lines: list[str],
    loc: Location,
    count: int,
    *,
    big_word: bool,
    for_change: bool,
) -> _MotionResult:
    """Compute `w`/`W` target for operator-pending mode (`dw`, `cw`, etc.).

    In Vim, `cw` on a non-whitespace character behaves like `ce` (does not
    consume trailing whitespace, and on a single-character word changes only
    that character), and `dw` stays on the current line when the last word on
    that line is reached.

    Returns:
        Motion result suitable for operator range calculation.
    """
    row, col = loc
    line = lines[row]
    if for_change and line and col < len(line) and not line[col].isspace():
        cur_cls = _char_class(line[col], big_word=big_word)
        at_word_end = (
            col + 1 >= len(line)
            or _char_class(line[col + 1], big_word=big_word) != cur_cls
        )
        if at_word_end:
            if count == 1:
                return _MotionResult((row, col), inclusive=True)
            return _word_end(lines, loc, count - 1, big_word=big_word)
        return _word_end(lines, loc, count, big_word=big_word)

    cur = loc
    for step in range(count):
        prev_row = cur[0]
        nxt, eof = _word_forward_once(lines, cur, big_word=big_word)
        if eof:
            cur = nxt
            break
        if nxt[0] > prev_row and step == count - 1:
            # Stop at end of current line rather than swallowing the newline.
            return _MotionResult((prev_row, len(lines[prev_row])), inclusive=False)
        cur = nxt

    return _MotionResult(cur, inclusive=False)


def _word_forward(
    lines: list[str], loc: Location, count: int, *, big_word: bool
) -> _MotionResult:
    """Move forward `count` words (`w` / `W`).

    Returns:
        Motion result for Normal/Visual cursor movement.
    """
    cur = loc
    for _ in range(count):
        nxt, eof = _word_forward_once(lines, cur, big_word=big_word)
        if eof:
            return _MotionResult(_clamp_normal(lines, nxt))
        cur = nxt
    return _MotionResult(_clamp_normal(lines, cur))


def _word_backward_once(lines: list[str], loc: Location, *, big_word: bool) -> Location:
    """Move backward by one word/WORD.

    Returns:
        New `(row, col)` location.
    """
    row, col = loc
    while True:
        if col > 0:
            col -= 1
        elif row > 0:
            row -= 1
            if not lines[row]:
                return (row, 0)
            col = len(lines[row]) - 1
        else:
            return (0, 0)
        if not lines[row][col].isspace():
            break

    target_cls = _char_class(lines[row][col], big_word=big_word)
    while col > 0 and _char_class(lines[row][col - 1], big_word=big_word) == target_cls:
        col -= 1
    return (row, col)


def _word_backward(
    lines: list[str], loc: Location, count: int, *, big_word: bool
) -> _MotionResult:
    """Move backward `count` words (`b` / `B`).

    Returns:
        Exclusive motion result pointing to the target word start.
    """
    cur = loc
    for _ in range(count):
        cur = _word_backward_once(lines, cur, big_word=big_word)
    return _MotionResult(cur, inclusive=False)


def _word_end_once(lines: list[str], loc: Location, *, big_word: bool) -> Location:
    """Move to the end of the current or next word/WORD.

    Returns:
        Inclusive `(row, col)` of the word's last character.
    """
    row, col = loc
    while True:
        if col + 1 < len(lines[row]):
            col += 1
        elif row + 1 < len(lines):
            row += 1
            col = 0
            if not lines[row]:
                continue
        else:
            return _clamp_normal(lines, (row, len(lines[row])))
        if col < len(lines[row]) and not lines[row][col].isspace():
            break

    target_cls = _char_class(lines[row][col], big_word=big_word)
    while (
        col + 1 < len(lines[row])
        and _char_class(lines[row][col + 1], big_word=big_word) == target_cls
    ):
        col += 1
    return (row, col)


def _word_end(
    lines: list[str], loc: Location, count: int, *, big_word: bool
) -> _MotionResult:
    """Move to the end of the `count`-th word (`e` / `E`).

    Returns:
        Inclusive motion result pointing to the word's final character.
    """
    cur = loc
    for _ in range(count):
        cur = _word_end_once(lines, cur, big_word=big_word)
    return _MotionResult(cur, inclusive=True)


def _find_char(
    lines: list[str], loc: Location, kind: str, char: str, count: int
) -> _MotionResult | None:
    """Search for `char` on the current line (`f`, `F`, `t`, `T`).

    Returns:
        Motion result if found, or `None` when no `count`-th match exists.
    """
    row, col = loc
    line = lines[row]
    forward = kind in {"f", "t"}
    till = kind in {"t", "T"}

    pos = col
    for _ in range(count):
        if forward:
            idx = line.find(char, pos + 1)
            if idx == -1:
                return None
            pos = idx
        else:
            idx = line.rfind(char, 0, pos)
            if idx == -1:
                return None
            pos = idx

    target_col = pos - 1 if (forward and till) else pos + 1 if till else pos
    if target_col == col and till:
        return None
    return _MotionResult((row, target_col), inclusive=forward)


def _match_bracket(lines: list[str], loc: Location) -> _MotionResult | None:
    """Find the matching bracket for `%` across lines.

    If the cursor is not on a bracket, searches forward on the current line
    for the first bracket, matching standard Vim `%` behavior.

    Returns:
        Inclusive motion result at the matching bracket, or `None` if unmatched.
    """
    row, col = loc
    line = lines[row]
    if not line:
        return None

    start_col = col
    if line[start_col] not in _MATCH_PAIRS:
        found = next(
            (i for i in range(col, len(line)) if line[i] in _MATCH_PAIRS),
            None,
        )
        if found is None:
            return None
        start_col = found

    ch = line[start_col]
    partner = _MATCH_PAIRS[ch]
    forward = ch in _OPEN_TO_CLOSE
    depth = 0
    cur: Location | None = (row, start_col)

    while cur is not None:
        r, c = cur
        if c < len(lines[r]):
            cur_ch = lines[r][c]
            if cur_ch == ch:
                depth += 1
            elif cur_ch == partner:
                depth -= 1
                if depth == 0:
                    return _MotionResult((r, c), inclusive=True)
        cur = _step_forward(lines, cur) if forward else _step_backward(lines, cur)

    return None


def _word_text_object(
    lines: list[str], loc: Location, *, around: bool, big_word: bool
) -> tuple[Location, Location] | None:
    """Compute half-open `(start, end)` span for `iw`/`aw`/`iW`/`aW`.

    Returns:
        Half-open span on the current line, or `None` on an empty line.
    """
    row, col = loc
    line = lines[row]
    if not line:
        return None
    col = min(col, len(line) - 1)
    cls = _char_class(line[col], big_word=big_word)

    start = col
    while start > 0 and _char_class(line[start - 1], big_word=big_word) == cls:
        start -= 1
    end = col + 1
    while end < len(line) and _char_class(line[end], big_word=big_word) == cls:
        end += 1

    if around:
        if cls == _WORD_SPACE:
            if end < len(line):
                nxt_cls = _char_class(line[end], big_word=big_word)
                while (
                    end < len(line)
                    and _char_class(line[end], big_word=big_word) == nxt_cls
                ):
                    end += 1
        elif end < len(line) and line[end].isspace():
            while end < len(line) and line[end].isspace():
                end += 1
        elif start > 0 and line[start - 1].isspace():
            while start > 0 and line[start - 1].isspace():
                start -= 1

    return (row, start), (row, end)


def _quote_text_object(
    lines: list[str], loc: Location, quote: str, *, around: bool
) -> tuple[Location, Location] | None:
    """Compute half-open `(start, end)` span for quote text objects on current line.

    Returns:
        Half-open span inside or including the enclosing/next quote pair, or `None`.
    """
    row, col = loc
    line = lines[row]
    positions = [i for i, ch in enumerate(line) if ch == quote]
    if len(positions) < 2:  # noqa: PLR2004  # Pair requires open and close quote
        return None

    pair: tuple[int, int] | None = None
    for i in range(0, len(positions) - 1, 2):
        left, right = positions[i], positions[i + 1]
        if left <= col <= right:
            pair = (left, right)
            break
        if left > col and pair is None:
            pair = (left, right)
            break

    if pair is None:
        return None
    left, right = pair
    if around:
        return (row, left), (row, right + 1)
    return (row, left + 1), (row, right)


def _delim_text_object(
    lines: list[str], loc: Location, open_ch: str, close_ch: str, *, around: bool
) -> tuple[Location, Location] | None:
    """Compute half-open `(start, end)` span for nested bracket text objects.

    Returns:
        Half-open span for the innermost enclosing pair, or `None` if unmatched.
    """
    open_loc = _find_enclosing_open(lines, loc, open_ch, close_ch)
    if open_loc is None:
        return None
    close_loc = _find_matching_close(lines, open_loc, open_ch, close_ch)
    if close_loc is None:
        return None

    if around:
        return open_loc, (close_loc[0], close_loc[1] + 1)

    inner_start = _step_forward(lines, open_loc)
    if inner_start is None:
        return None
    return inner_start, close_loc


def _find_enclosing_open(
    lines: list[str], loc: Location, open_ch: str, close_ch: str
) -> Location | None:
    """Walk backward from `loc` to find the enclosing `open_ch`.

    Returns:
        Location of the enclosing opening delimiter, or `None` if unmatched.
    """
    row, col = loc
    if lines[row] and col < len(lines[row]) and lines[row][col] == open_ch:
        return (row, col)

    depth = 0
    cur = _step_backward(lines, loc)
    while cur is not None:
        r, c = cur
        if c < len(lines[r]):
            ch = lines[r][c]
            if ch == close_ch:
                depth += 1
            elif ch == open_ch:
                if depth == 0:
                    return (r, c)
                depth -= 1
        cur = _step_backward(lines, cur)
    return None


def _find_matching_close(
    lines: list[str], open_loc: Location, open_ch: str, close_ch: str
) -> Location | None:
    """Walk forward from `open_loc` to find its matching `close_ch`.

    Returns:
        Location of the matching closing delimiter, or `None` if unmatched.
    """
    depth = 1
    cur = _step_forward(lines, open_loc)
    while cur is not None:
        r, c = cur
        if c < len(lines[r]):
            ch = lines[r][c]
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return (r, c)
        cur = _step_forward(lines, cur)
    return None


def _text_object_range(
    lines: list[str], loc: Location, *, around: bool, obj: str
) -> tuple[Location, Location] | None:
    """Resolve a Vim text object (`iw`, `aw`, `i"`, `a(`, etc.) to a half-open span.

    Returns:
        `(start, end)` half-open span, or `None` when the object is invalid or
        unmatched.
    """
    if obj in {"w", "W"}:
        return _word_text_object(lines, loc, around=around, big_word=obj == "W")
    if obj in _QUOTE_CHARS:
        return _quote_text_object(lines, loc, obj, around=around)
    if obj in _OBJECT_DELIMS:
        open_ch, close_ch = _OBJECT_DELIMS[obj]
        return _delim_text_object(lines, loc, open_ch, close_ch, around=around)
    return None


def _order_span(a: Location, b: Location) -> tuple[Location, Location]:
    """Return `(start, end)` ordered lexicographically."""
    return (a, b) if a <= b else (b, a)


def _linewise_delete_span(
    lines: list[str], start_row: int, end_row: int
) -> tuple[Location, Location, str, Location]:
    """Compute deletion span, yanked text, and resulting cursor for linewise ops.

    Returns:
        `(del_start, del_end, yanked_lines, next_cursor)` for rows
        `[start_row, end_row]` inclusive.
    """
    last_row = len(lines) - 1
    end_row = min(end_row, last_row)
    yanked = "\n".join(lines[start_row : end_row + 1])

    if start_row == 0 and end_row == last_row:
        return (0, 0), (last_row, len(lines[last_row])), yanked, (0, 0)
    if end_row < last_row:
        next_col = _first_non_blank(lines[end_row + 1])
        return (start_row, 0), (end_row + 1, 0), yanked, (start_row, next_col)
    # Deleting tail lines: remove the preceding newline too.
    prev_row = start_row - 1
    next_col = _first_non_blank(lines[prev_row])
    return (
        (prev_row, len(lines[prev_row])),
        (end_row, len(lines[end_row])),
        yanked,
        (prev_row, next_col),
    )


class VimController:
    """Modal Vim state machine attached to a Textual `TextArea`.

    Manages Normal, Insert, Visual, and Visual-Line modes, numeric counts,
    operator-pending sequences, text objects, unnamed register yank/put,
    undo/redo boundaries, and `.` dot-repeat.
    """

    def __init__(
        self,
        text_area: TextArea,
        *,
        on_mode_change: Callable[[VimMode | None], None] | None = None,
    ) -> None:
        """Bind the controller to a `TextArea` widget.

        Args:
            text_area: Target Textual `TextArea`.
            on_mode_change: Optional callback invoked whenever Vim mode changes
                (receives `None` when Vim mode is disabled).
        """
        self._text_area = text_area
        self._on_mode_change = on_mode_change
        self._enabled = False
        self._mode = VimMode.INSERT
        self._count_buf = ""
        self._operator: str | None = None
        self._op_count_buf = ""
        self._pending: str | None = None
        self._last_find: tuple[str, str] | None = None
        self._register = ""
        self._register_linewise = False
        self._visual_anchor: Location = (0, 0)
        self._visual_cursor: Location = (0, 0)
        self._last_change: _RecordedChange | None = None
        self._insert_recording: _InsertRecording | None = None
        self._replaying = False

    @property
    def enabled(self) -> bool:
        """Whether Vim keybindings are currently active."""
        return self._enabled

    @property
    def mode(self) -> VimMode:
        """Current Vim editing mode."""
        return self._mode

    @property
    def has_pending_state(self) -> bool:
        """Whether an operator, count, or multi-key prefix is awaiting input."""
        return bool(
            self._count_buf or self._operator or self._op_count_buf or self._pending
        )

    def wants_escape(self) -> bool:
        """Return whether the next Escape press belongs to Vim rather than the app."""
        if not self._enabled:
            return False
        return self._mode != VimMode.NORMAL or self.has_pending_state

    def wants_ctrl_r(self) -> bool:
        """Return whether `Ctrl+R` should perform Vim redo instead of prompt search."""
        return self._enabled and self._mode == VimMode.NORMAL

    def set_enabled(self, *, enabled: bool) -> None:
        """Enable or disable Vim keybindings and notify listeners."""
        if self._enabled == enabled:
            return
        self._enabled = enabled
        self._clear_pending()
        self._insert_recording = None
        self._mode = VimMode.INSERT
        if not enabled:
            self._text_area.selection = Selection.cursor(
                self._text_area.cursor_location
            )
        self._emit_mode_change()

    def reset_to_insert(self) -> None:
        """Reset to Insert mode (e.g. after submitting a prompt)."""
        self._clear_pending()
        self._insert_recording = None
        if self._mode != VimMode.INSERT:
            self._mode = VimMode.INSERT
            if self._enabled:
                self._emit_mode_change()

    def on_external_text_loaded(self) -> None:
        """Reconcile Vim state after history or external code replaces text."""
        self._clear_pending()
        if not self._enabled:
            return
        if self._mode in {VimMode.VISUAL, VimMode.VISUAL_LINE}:
            self._set_mode(VimMode.NORMAL)
        if self._mode == VimMode.NORMAL:
            lines = self._lines()
            clamped = _clamp_normal(lines, self._text_area.cursor_location)
            self._text_area.move_cursor(clamped)

    def record_insert_key(self, event: events.Key) -> None:
        """Capture a keystroke typed during an Insert session for `.` repeat."""
        if not self._enabled or self._mode != VimMode.INSERT:
            return
        rec = self._insert_recording
        if rec is None:
            return
        if event.is_printable and event.character is not None:
            rec.buffer.append(event.character)
        elif event.key == "backspace" and rec.buffer:
            rec.buffer.pop()
        elif event.key in {"shift+enter", "alt+enter", "ctrl+enter", "ctrl+j"}:
            rec.buffer.append("\n")

    def handle_key(self, event: events.Key) -> VimKeyOutcome:
        """Process a Textual key event through the Vim state machine.

        Args:
            event: Incoming Textual key event.

        Returns:
            Outcome instructing the host `TextArea` whether to consume, pass
            through, submit, or navigate history.
        """
        if not self._enabled:
            return VimKeyOutcome.IGNORED
        if self._mode == VimMode.INSERT:
            return self._handle_insert_key(event)
        if self._mode in {VimMode.VISUAL, VimMode.VISUAL_LINE}:
            return self._handle_visual_key(event)
        return self._handle_normal_key(event)

    def _lines(self) -> list[str]:
        """Return document lines as a list of strings."""
        return self._text_area.text.split("\n")

    def _emit_mode_change(self) -> None:
        if self._on_mode_change is not None:
            self._on_mode_change(self._mode if self._enabled else None)

    def _set_mode(self, mode: VimMode) -> None:
        if self._mode != mode:
            self._mode = mode
            self._emit_mode_change()

    def _clear_pending(self) -> None:
        self._count_buf = ""
        self._operator = None
        self._op_count_buf = ""
        self._pending = None

    def _effective_count(self) -> int:
        c1 = int(self._count_buf) if self._count_buf else 1
        c2 = int(self._op_count_buf) if self._op_count_buf else 1
        return min(c1 * c2, _MAX_COUNT)

    def _has_explicit_count(self) -> bool:
        return bool(self._count_buf or self._op_count_buf)

    def _checkpoint(self) -> None:
        self._text_area.history.checkpoint()

    def _enter_insert(
        self,
        loc: Location,
        *,
        record: _RecordedChange | None = None,
    ) -> None:
        """Transition into Insert mode at `loc` and begin recording for `.`."""
        self._clear_pending()
        self._checkpoint()
        self._text_area.selection = Selection.cursor(_clamp_insert(self._lines(), loc))
        if not self._replaying and record is not None:
            self._insert_recording = _InsertRecording(change=record, buffer=[])
        self._set_mode(VimMode.INSERT)

    def _exit_insert_to_normal(self) -> None:
        """Transition from Insert mode back to Normal mode."""
        if self._insert_recording is not None and not self._replaying:
            self._insert_recording.change.inserted = "".join(
                self._insert_recording.buffer
            )
            self._last_change = self._insert_recording.change
            self._insert_recording = None
        self._checkpoint()
        row, col = self._text_area.cursor_location
        target = _clamp_normal(self._lines(), (row, max(0, col - 1)))
        self._text_area.selection = Selection.cursor(target)
        self._set_mode(VimMode.NORMAL)

    def _handle_insert_key(self, event: events.Key) -> VimKeyOutcome:
        if event.key == "escape":
            self._exit_insert_to_normal()
            return VimKeyOutcome.CONSUMED
        return VimKeyOutcome.IGNORED

    @staticmethod
    def _key_sym(event: events.Key) -> str:
        """Normalize a key event to its printable character or canonical key name.

        Returns:
            Printable character when available, otherwise `event.key`.
        """
        if event.is_printable and event.character is not None:
            return event.character
        return event.key

    def _handle_normal_key(self, event: events.Key) -> VimKeyOutcome:
        key = event.key
        sym = self._key_sym(event)

        if key == "escape":
            if self.has_pending_state:
                self._clear_pending()
                return VimKeyOutcome.CONSUMED
            return VimKeyOutcome.IGNORED

        if key == "enter":
            self._clear_pending()
            return VimKeyOutcome.SUBMIT

        if key in {"shift+enter", "alt+enter", "ctrl+enter", "ctrl+j"}:
            self._clear_pending()
            return VimKeyOutcome.IGNORED

        if key == "ctrl+r":
            self._clear_pending()
            self._text_area.redo()
            self._text_area.move_cursor(
                _clamp_normal(self._lines(), self._text_area.cursor_location)
            )
            return VimKeyOutcome.CONSUMED

        # Non-printable control/app keys (ctrl+c, ctrl+d, ctrl+g, tab, etc.)
        # pass through unless handled below.
        if not event.is_printable and key not in {
            "left",
            "right",
            "up",
            "down",
            "home",
            "end",
            "backspace",
            "delete",
            "space",
        }:
            self._clear_pending()
            return VimKeyOutcome.IGNORED

        if self._pending is not None:
            return self._handle_pending_key(sym, event)

        # Numeric count prefix (`1`-`9`, or `0` when continuing a count).
        if sym.isdigit() and (sym != "0" or self._count_buf or self._op_count_buf):
            if self._operator is None:
                if len(self._count_buf) < 4:  # noqa: PLR2004  # Bound count digits
                    self._count_buf += sym
            elif len(self._op_count_buf) < 4:  # noqa: PLR2004  # Bound count digits
                self._op_count_buf += sym
            return VimKeyOutcome.CONSUMED

        # Doubled linewise operators: `dd`, `cc`, `yy`.
        if self._operator is not None and sym == self._operator:
            op = self._operator
            count = self._effective_count()
            self._clear_pending()
            self._apply_linewise_operator(op, count)
            return VimKeyOutcome.CONSUMED

        # Text-object prefix (`i`/`a`) while an operator is pending.
        if self._operator is not None and sym in {"i", "a"}:
            self._pending = sym
            return VimKeyOutcome.CONSUMED

        # Start an operator (`d`, `c`, `y`).
        if self._operator is None and sym in {"d", "c", "y"}:
            self._operator = sym
            return VimKeyOutcome.CONSUMED

        # Multi-key motion/edit prefixes.
        if sym in {"g", "f", "F", "t", "T"}:
            self._pending = sym
            return VimKeyOutcome.CONSUMED

        if self._operator is None and sym == "r":
            self._pending = "r"
            return VimKeyOutcome.CONSUMED

        # Check motions (apply operator if one is pending, else move cursor).
        motion_outcome = self._dispatch_motion(sym)
        if motion_outcome is not None:
            return motion_outcome

        # Operator pending but received a non-motion key: cancel cleanly.
        if self._operator is not None:
            self._clear_pending()
            return VimKeyOutcome.CONSUMED

        return self._dispatch_normal_command(sym)

    def _handle_pending_key(self, sym: str, event: events.Key) -> VimKeyOutcome:
        pending = self._pending
        self._pending = None

        if pending == "g":
            if sym == "g":
                return self._finish_motion("gg")
            self._clear_pending()
            return VimKeyOutcome.CONSUMED

        if pending in {"f", "F", "t", "T"}:
            if event.is_printable and event.character is not None:
                self._last_find = (pending, event.character)
                return self._finish_motion(pending, arg=event.character)
            self._clear_pending()
            return VimKeyOutcome.CONSUMED

        if pending == "r":
            if event.is_printable and event.character is not None:
                count = self._effective_count()
                self._clear_pending()
                self._replace_chars(event.character, count)
            else:
                self._clear_pending()
            return VimKeyOutcome.CONSUMED

        if pending in {"i", "a"}:
            op = self._operator
            around = pending == "a"
            self._clear_pending()
            if op is not None and event.is_printable and event.character is not None:
                self._apply_text_object_operator(op, around=around, obj=event.character)
            return VimKeyOutcome.CONSUMED

        self._clear_pending()
        return VimKeyOutcome.CONSUMED

    def _dispatch_motion(self, sym: str) -> VimKeyOutcome | None:
        """Handle Normal-mode motion keys.

        Returns:
            Outcome when `sym` is a motion key, or `None` otherwise.
        """
        motion_map: dict[str, str] = {
            "h": "h",
            "left": "h",
            "backspace": "h",
            "l": "l",
            "right": "l",
            " ": "l",
            "space": "l",
            "j": "j",
            "down": "j",
            "k": "k",
            "up": "k",
            "w": "w",
            "W": "W",
            "b": "b",
            "B": "B",
            "e": "e",
            "E": "E",
            "0": "0",
            "home": "0",
            "^": "^",
            "$": "$",
            "end": "$",
            "G": "G",
            ";": ";",
            ",": ",",
            "%": "%",
        }
        motion = motion_map.get(sym)
        if motion is None:
            return None
        return self._finish_motion(motion)

    def _finish_motion(self, motion: str, *, arg: str | None = None) -> VimKeyOutcome:
        lines = self._lines()
        loc = _clamp_normal(lines, self._text_area.cursor_location)
        count = self._effective_count()
        has_count = self._has_explicit_count()
        op = self._operator

        # Plain `k` at first row / plain `j` at last row triggers history nav.
        if op is None and not has_count:
            if motion == "k" and loc[0] == 0:
                self._clear_pending()
                return VimKeyOutcome.HISTORY_PREV
            if motion == "j" and loc[0] == len(lines) - 1:
                self._clear_pending()
                return VimKeyOutcome.HISTORY_NEXT

        result = self._compute_motion(
            lines,
            loc,
            motion,
            count,
            has_count=has_count,
            arg=arg,
            operator=op,
        )
        self._clear_pending()
        if result is None:
            return VimKeyOutcome.CONSUMED

        if op is not None:
            self._apply_motion_operator(
                op, loc, result, motion=motion, arg=arg, count=count
            )
        else:
            self._text_area.move_cursor(_clamp_normal(lines, result.target))
        return VimKeyOutcome.CONSUMED

    def _compute_motion(
        self,
        lines: list[str],
        loc: Location,
        motion: str,
        count: int,
        *,
        has_count: bool,
        arg: str | None = None,
        operator: str | None = None,
    ) -> _MotionResult | None:
        row, col = loc
        line = lines[row]

        if motion == "h":
            return _MotionResult((row, max(0, col - count)), inclusive=False)
        if motion == "l":
            limit = len(line) if operator is not None else max(0, len(line) - 1)
            return _MotionResult(
                (row, min(limit, col + count)),
                inclusive=False,
            )
        if motion == "j":
            new_row = min(len(lines) - 1, row + count)
            new_col = min(col, max(0, len(lines[new_row]) - 1))
            return _MotionResult((new_row, new_col), linewise=True)
        if motion == "k":
            new_row = max(0, row - count)
            new_col = min(col, max(0, len(lines[new_row]) - 1))
            return _MotionResult((new_row, new_col), linewise=True)
        if motion in {"w", "W"}:
            big = motion == "W"
            if operator is not None:
                return _word_forward_for_operator(
                    lines, loc, count, big_word=big, for_change=operator == "c"
                )
            return _word_forward(lines, loc, count, big_word=big)
        if motion in {"b", "B"}:
            return _word_backward(lines, loc, count, big_word=motion == "B")
        if motion in {"e", "E"}:
            return _word_end(lines, loc, count, big_word=motion == "E")
        if motion == "0":
            return _MotionResult((row, 0), inclusive=False)
        if motion == "^":
            return _MotionResult((row, _first_non_blank(line)), inclusive=False)
        if motion == "$":
            end_col = len(line) if operator is not None else max(0, len(line) - 1)
            return _MotionResult((row, end_col), inclusive=operator is None)
        if motion == "gg":
            target_row = min(len(lines) - 1, max(0, count - 1)) if has_count else 0
            return _MotionResult(
                (target_row, _first_non_blank(lines[target_row])),
                linewise=True,
            )
        if motion == "G":
            target_row = (
                min(len(lines) - 1, max(0, count - 1)) if has_count else len(lines) - 1
            )
            return _MotionResult(
                (target_row, _first_non_blank(lines[target_row])),
                linewise=True,
            )
        if motion in {"f", "F", "t", "T"} and arg is not None:
            return _find_char(lines, loc, motion, arg, count)
        if motion in {";", ","} and self._last_find is not None:
            kind, ch = self._last_find
            if motion == ",":
                kind = kind.swapcase()
            return _find_char(lines, loc, kind, ch, count)
        if motion == "%":
            return _match_bracket(lines, loc)
        return None

    def _dispatch_normal_command(self, sym: str) -> VimKeyOutcome:
        """Execute a non-motion, non-operator Normal-mode command.

        Returns:
            `VimKeyOutcome.CONSUMED` so printable keys never leak into text.
        """
        count = self._effective_count()
        self._clear_pending()
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]

        if sym == "i":
            self._enter_insert(
                (row, col), record=_RecordedChange(kind="insert", enter_cmd="i")
            )
        elif sym == "I":
            self._enter_insert(
                (row, _first_non_blank(line)),
                record=_RecordedChange(kind="insert", enter_cmd="I"),
            )
        elif sym == "a":
            target_col = min(col + 1, len(line)) if line else 0
            self._enter_insert(
                (row, target_col),
                record=_RecordedChange(kind="insert", enter_cmd="a"),
            )
        elif sym == "A":
            self._enter_insert(
                (row, len(line)),
                record=_RecordedChange(kind="insert", enter_cmd="A"),
            )
        elif sym == "o":
            self._open_line_below()
        elif sym == "O":
            self._open_line_above()
        elif sym == "x":
            self._delete_chars(count, backward=False)
        elif sym == "X":
            self._delete_chars(count, backward=True)
        elif sym == "D":
            self._apply_motion_operator(
                "d",
                (row, col),
                _MotionResult((row, len(line)), inclusive=False),
                motion="$",
                count=1,
            )
        elif sym == "C":
            self._apply_motion_operator(
                "c",
                (row, col),
                _MotionResult((row, len(line)), inclusive=False),
                motion="$",
                count=1,
            )
        elif sym == "Y":
            self._apply_linewise_operator("y", count)
        elif sym == "s":
            self._substitute_chars(count)
        elif sym == "S":
            self._apply_linewise_operator("c", count)
        elif sym == "~":
            self._toggle_case_normal(count)
        elif sym == "J":
            self._join_lines(count)
        elif sym == "p":
            self._put(count, after=True)
        elif sym == "P":
            self._put(count, after=False)
        elif sym == "u":
            self._text_area.undo()
            self._text_area.move_cursor(
                _clamp_normal(self._lines(), self._text_area.cursor_location)
            )
        elif sym == ".":
            self._repeat_last_change(count if count > 1 else None)
        elif sym == "v":
            self._enter_visual(VimMode.VISUAL, (row, col))
        elif sym == "V":
            self._enter_visual(VimMode.VISUAL_LINE, (row, col))

        # Consume all other printable keys so Normal mode never types raw chars.
        return VimKeyOutcome.CONSUMED

    def _apply_motion_operator(
        self,
        op: str,
        start: Location,
        result: _MotionResult,
        *,
        motion: str,
        arg: str | None = None,
        count: int = 1,
    ) -> None:
        lines = self._lines()
        if result.linewise:
            lo_row = min(start[0], result.target[0])
            hi_row = max(start[0], result.target[0])
            self._apply_line_range_operator(op, lo_row, hi_row)
            if op != "y" and not self._replaying:
                change = _RecordedChange(
                    kind="op_motion",
                    count=count,
                    operator=op,
                    motion=motion,
                    motion_arg=arg,
                )
                if op == "c":
                    self._insert_recording = _InsertRecording(change=change, buffer=[])
                else:
                    self._last_change = change
            return

        lo, hi = _order_span(start, result.target)
        if result.inclusive and hi[1] < len(lines[hi[0]]):
            hi = (hi[0], hi[1] + 1)
        record = _RecordedChange(
            kind="op_motion",
            count=count,
            operator=op,
            motion=motion,
            motion_arg=arg,
        )
        if lo == hi:
            # A change with nothing to remove still starts Insert mode, except
            # `cb` at the start of the text, where the motion itself fails.
            if op == "c" and motion not in {"b", "B"}:
                self._enter_insert(lo, record=record)
            return

        self._apply_char_range_operator(op, lo, hi, record=record)

    def _apply_text_object_operator(self, op: str, *, around: bool, obj: str) -> None:
        lines = self._lines()
        loc = _clamp_normal(lines, self._text_area.cursor_location)
        span = _text_object_range(lines, loc, around=around, obj=obj)
        record = _RecordedChange(
            kind="op_text_obj",
            operator=op,
            text_obj_around=around,
            text_obj=obj,
        )
        if span is None:
            # A blank line has no word to remove, but `ciw` still starts typing.
            if op == "c" and not around and obj in {"w", "W"}:
                self._enter_insert(loc, record=record)
            return
        self._apply_char_range_operator(op, span[0], span[1], record=record)

    def _apply_char_range_operator(
        self,
        op: str,
        start: Location,
        end: Location,
        *,
        record: _RecordedChange | None = None,
    ) -> None:
        text = self._text_area.get_text_range(start, end)
        self._register = text
        self._register_linewise = False

        if op == "y":
            self._text_area.move_cursor(_clamp_normal(self._lines(), start))
            return

        self._checkpoint()
        self._text_area.replace("", start, end)
        if op == "c":
            self._enter_insert(start, record=record)
        else:
            self._checkpoint()
            self._text_area.move_cursor(_clamp_normal(self._lines(), start))
            if not self._replaying and record is not None:
                self._last_change = record

    def _apply_linewise_operator(self, op: str, count: int) -> None:
        row = self._text_area.cursor_location[0]
        self._apply_line_range_operator(op, row, row + count - 1)
        if op != "y" and not self._replaying:
            change = _RecordedChange(kind="op_line", count=count, operator=op)
            if op == "c":
                self._insert_recording = _InsertRecording(change=change, buffer=[])
            else:
                self._last_change = change

    def _apply_line_range_operator(self, op: str, start_row: int, end_row: int) -> None:
        lines = self._lines()
        end_row = min(end_row, len(lines) - 1)
        yanked = "\n".join(lines[start_row : end_row + 1])
        self._register = yanked
        self._register_linewise = True

        if op == "y":
            return

        self._checkpoint()
        if op == "c":
            # Preserve leading indentation of the first line when clearing.
            indent_len = _first_non_blank(lines[start_row])
            indent = lines[start_row][:indent_len] if lines[start_row].strip() else ""
            self._text_area.replace(
                indent,
                (start_row, 0),
                (end_row, len(lines[end_row])),
            )
            self._enter_insert((start_row, len(indent)))
            return

        del_start, del_end, _, next_cursor = _linewise_delete_span(
            lines, start_row, end_row
        )
        self._text_area.replace("", del_start, del_end)
        self._checkpoint()
        self._text_area.move_cursor(_clamp_normal(self._lines(), next_cursor))

    def _open_line_below(self) -> None:
        lines = self._lines()
        row = self._text_area.cursor_location[0]
        eol = (row, len(lines[row]))
        self._checkpoint()
        self._text_area.replace("\n", eol, eol)
        self._enter_insert(
            (row + 1, 0),
            record=_RecordedChange(kind="insert", enter_cmd="o"),
        )

    def _open_line_above(self) -> None:
        row = self._text_area.cursor_location[0]
        sol = (row, 0)
        self._checkpoint()
        self._text_area.replace("\n", sol, sol)
        self._enter_insert(
            (row, 0),
            record=_RecordedChange(kind="insert", enter_cmd="O"),
        )

    def _delete_chars(self, count: int, *, backward: bool) -> None:
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]
        if not line:
            return
        if backward:
            if col == 0:
                return
            start = (row, max(0, col - count))
            end = (row, col)
            kind = "X"
        else:
            start = (row, col)
            end = (row, min(len(line), col + count))
            kind = "x"
        self._apply_char_range_operator(
            "d",
            start,
            end,
            record=_RecordedChange(kind=kind, count=count),
        )

    def _substitute_chars(self, count: int) -> None:
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]
        end_col = min(len(line), col + count)
        self._apply_char_range_operator(
            "c",
            (row, col),
            (row, end_col),
            record=_RecordedChange(kind="s", count=count),
        )

    def _replace_chars(self, char: str, count: int) -> None:
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]
        if not line or col + count > len(line):
            return
        self._checkpoint()
        self._text_area.replace(char * count, (row, col), (row, col + count))
        self._checkpoint()
        self._text_area.move_cursor((row, col + count - 1))
        if not self._replaying:
            self._last_change = _RecordedChange(kind="r", count=count, char_arg=char)

    def _toggle_case_normal(self, count: int) -> None:
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]
        if not line:
            return
        end_col = min(len(line), col + count)
        swapped = line[col:end_col].swapcase()
        self._checkpoint()
        self._text_area.replace(swapped, (row, col), (row, end_col))
        self._checkpoint()
        self._text_area.move_cursor(_clamp_normal(self._lines(), (row, end_col)))
        if not self._replaying:
            self._last_change = _RecordedChange(kind="~", count=count)

    def _join_lines(self, count: int) -> None:
        lines = self._lines()
        row = self._text_area.cursor_location[0]
        joins = max(1, count - 1) if count > 1 else 1
        end_row = min(len(lines) - 1, row + joins)
        if end_row <= row:
            return

        joined = lines[row]
        cursor_col = len(joined)
        for next_row in range(row + 1, end_row + 1):
            stripped = lines[next_row].lstrip()
            if stripped:
                sep = "" if (not joined or joined.endswith(" ")) else " "
                cursor_col = len(joined)
                joined = f"{joined}{sep}{stripped}"
        self._checkpoint()
        self._text_area.replace(joined, (row, 0), (end_row, len(lines[end_row])))
        self._checkpoint()
        self._text_area.move_cursor(_clamp_normal(self._lines(), (row, cursor_col)))
        if not self._replaying:
            self._last_change = _RecordedChange(kind="J", count=count)

    def _put(self, count: int, *, after: bool) -> None:
        if not self._register:
            return
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        self._checkpoint()

        if self._register_linewise:
            payload = "\n".join([self._register] * count)
            if after:
                eol = (row, len(lines[row]))
                self._text_area.replace(f"\n{payload}", eol, eol)
                target_row = row + 1
            else:
                sol = (row, 0)
                self._text_area.replace(f"{payload}\n", sol, sol)
                target_row = row
            self._checkpoint()
            new_lines = self._lines()
            self._text_area.move_cursor(
                (target_row, _first_non_blank(new_lines[target_row]))
            )
        else:
            payload = self._register * count
            insert_col = (
                min(col + 1, len(lines[row])) if (after and lines[row]) else col
            )
            insert_loc = (row, insert_col)
            result = self._text_area.replace(payload, insert_loc, insert_loc)
            self._checkpoint()
            end_row, end_col = result.end_location
            self._text_area.move_cursor(
                _clamp_normal(self._lines(), (end_row, max(0, end_col - 1)))
            )

        if not self._replaying:
            self._last_change = _RecordedChange(kind="p" if after else "P", count=count)

    def _repeat_last_change(self, count_override: int | None) -> None:
        change = self._last_change
        if change is None:
            return
        count = count_override if count_override is not None else change.count
        self._replaying = True
        try:
            self._replay_change(change, count)
        finally:
            self._replaying = False

    def _replay_change(self, change: _RecordedChange, count: int) -> None:
        if change.kind == "x":
            self._delete_chars(count, backward=False)
        elif change.kind == "X":
            self._delete_chars(count, backward=True)
        elif change.kind == "r" and change.char_arg is not None:
            self._replace_chars(change.char_arg, count)
        elif change.kind == "~":
            self._toggle_case_normal(count)
        elif change.kind == "J":
            self._join_lines(count)
        elif change.kind == "p":
            self._put(count, after=True)
        elif change.kind == "P":
            self._put(count, after=False)
        elif change.kind == "s":
            self._substitute_chars(count)
            self._replay_inserted_text(change.inserted)
        elif change.kind == "insert":
            self._replay_insert_entry(change.enter_cmd or "i")
            self._replay_inserted_text(change.inserted)
        elif change.kind == "op_line" and change.operator is not None:
            self._apply_linewise_operator(change.operator, count)
            if change.operator == "c":
                self._replay_inserted_text(change.inserted)
        elif (
            change.kind == "op_motion"
            and change.operator is not None
            and change.motion is not None
        ):
            lines = self._lines()
            loc = _clamp_normal(lines, self._text_area.cursor_location)
            res = self._compute_motion(
                lines,
                loc,
                change.motion,
                count,
                has_count=count > 1,
                arg=change.motion_arg,
                operator=change.operator,
            )
            if res is not None:
                self._apply_motion_operator(
                    change.operator,
                    loc,
                    res,
                    motion=change.motion,
                    arg=change.motion_arg,
                    count=count,
                )
                if change.operator == "c":
                    self._replay_inserted_text(change.inserted)
        elif (
            change.kind == "op_text_obj"
            and change.operator is not None
            and change.text_obj is not None
        ):
            self._apply_text_object_operator(
                change.operator,
                around=change.text_obj_around,
                obj=change.text_obj,
            )
            if change.operator == "c":
                self._replay_inserted_text(change.inserted)

    def _replay_insert_entry(self, enter_cmd: str) -> None:
        lines = self._lines()
        row, col = _clamp_normal(lines, self._text_area.cursor_location)
        line = lines[row]
        if enter_cmd == "I":
            self._enter_insert((row, _first_non_blank(line)))
        elif enter_cmd == "a":
            self._enter_insert((row, min(col + 1, len(line)) if line else 0))
        elif enter_cmd == "A":
            self._enter_insert((row, len(line)))
        elif enter_cmd == "o":
            self._open_line_below()
        elif enter_cmd == "O":
            self._open_line_above()
        else:
            self._enter_insert((row, col))

    def _replay_inserted_text(self, text: str) -> None:
        if text:
            loc = self._text_area.cursor_location
            self._text_area.replace(text, loc, loc)
        self._exit_insert_to_normal()

    # ------------------------------------------------------------------
    # Visual / Visual-Line mode
    # ------------------------------------------------------------------

    def _enter_visual(self, mode: VimMode, loc: Location) -> None:
        self._clear_pending()
        self._visual_anchor = loc
        self._visual_cursor = loc
        self._set_mode(mode)
        self._sync_visual_selection()

    def _exit_visual_to_normal(self) -> None:
        self._clear_pending()
        target = _clamp_normal(self._lines(), self._visual_cursor)
        self._text_area.selection = Selection.cursor(target)
        self._set_mode(VimMode.NORMAL)

    def _visual_bounds(self) -> tuple[Location, Location]:
        """Compute half-open `(start, end)` bounds for the active visual selection.

        Returns:
            Ordered half-open `(start, end)` locations matching Vim's inclusive
            visual highlight.
        """
        lines = self._lines()
        anchor = _clamp_normal(lines, self._visual_anchor)
        cursor = _clamp_normal(lines, self._visual_cursor)
        if self._mode == VimMode.VISUAL_LINE:
            lo_row = min(anchor[0], cursor[0])
            hi_row = max(anchor[0], cursor[0])
            return (lo_row, 0), (hi_row, len(lines[hi_row]))
        lo, hi = _order_span(anchor, cursor)
        end_col = min(hi[1] + 1, len(lines[hi[0]]))
        return lo, (hi[0], end_col)

    def _sync_visual_selection(self) -> None:
        lines = self._lines()
        anchor = _clamp_normal(lines, self._visual_anchor)
        cursor = _clamp_normal(lines, self._visual_cursor)
        if self._mode == VimMode.VISUAL_LINE:
            lo_row = min(anchor[0], cursor[0])
            hi_row = max(anchor[0], cursor[0])
            if cursor >= anchor:
                self._text_area.selection = Selection(
                    (lo_row, 0), (hi_row, len(lines[hi_row]))
                )
            else:
                self._text_area.selection = Selection(
                    (hi_row, len(lines[hi_row])), (lo_row, 0)
                )
            return

        if cursor >= anchor:
            end_col = min(cursor[1] + 1, len(lines[cursor[0]]))
            self._text_area.selection = Selection(anchor, (cursor[0], end_col))
        else:
            anchor_end = min(anchor[1] + 1, len(lines[anchor[0]]))
            self._text_area.selection = Selection((anchor[0], anchor_end), cursor)

    def _handle_visual_key(self, event: events.Key) -> VimKeyOutcome:
        key = event.key
        sym = self._key_sym(event)

        if key == "escape":
            if self.has_pending_state:
                self._clear_pending()
                return VimKeyOutcome.CONSUMED
            self._exit_visual_to_normal()
            return VimKeyOutcome.CONSUMED

        if not event.is_printable and key not in {
            "left",
            "right",
            "up",
            "down",
            "home",
            "end",
            "backspace",
            "space",
        }:
            return VimKeyOutcome.IGNORED

        if self._pending is not None:
            return self._handle_visual_pending(sym, event)

        if sym.isdigit() and (sym != "0" or self._count_buf):
            if len(self._count_buf) < 4:  # noqa: PLR2004  # Bound count digits
                self._count_buf += sym
            return VimKeyOutcome.CONSUMED

        if sym == "v":
            if self._mode == VimMode.VISUAL:
                self._exit_visual_to_normal()
            else:
                self._set_mode(VimMode.VISUAL)
                self._sync_visual_selection()
            return VimKeyOutcome.CONSUMED

        if sym == "V":
            if self._mode == VimMode.VISUAL_LINE:
                self._exit_visual_to_normal()
            else:
                self._set_mode(VimMode.VISUAL_LINE)
                self._sync_visual_selection()
            return VimKeyOutcome.CONSUMED

        if sym == "o":
            self._visual_anchor, self._visual_cursor = (
                self._visual_cursor,
                self._visual_anchor,
            )
            self._sync_visual_selection()
            return VimKeyOutcome.CONSUMED

        if sym in {"g", "f", "F", "t", "T", "i", "a"}:
            self._pending = sym
            return VimKeyOutcome.CONSUMED

        if sym in {"d", "x", "c", "s", "y", "~"}:
            self._apply_visual_operator(sym)
            return VimKeyOutcome.CONSUMED

        # Visual motions.
        motion_map: dict[str, str] = {
            "h": "h",
            "left": "h",
            "backspace": "h",
            "l": "l",
            "right": "l",
            " ": "l",
            "space": "l",
            "j": "j",
            "down": "j",
            "k": "k",
            "up": "k",
            "w": "w",
            "W": "W",
            "b": "b",
            "B": "B",
            "e": "e",
            "E": "E",
            "0": "0",
            "home": "0",
            "^": "^",
            "$": "$",
            "end": "$",
            "G": "G",
            ";": ";",
            ",": ",",
            "%": "%",
        }
        if motion := motion_map.get(sym):
            self._move_visual_cursor(motion)
        else:
            self._clear_pending()
        return VimKeyOutcome.CONSUMED

    def _handle_visual_pending(self, sym: str, event: events.Key) -> VimKeyOutcome:
        pending = self._pending
        self._pending = None
        if pending == "g" and sym == "g":
            self._move_visual_cursor("gg")
        elif pending in {"f", "F", "t", "T"} and event.is_printable and event.character:
            self._last_find = (pending, event.character)
            self._move_visual_cursor(pending, arg=event.character)
        elif pending in {"i", "a"} and event.is_printable and event.character:
            lines = self._lines()
            span = _text_object_range(
                lines,
                _clamp_normal(lines, self._visual_cursor),
                around=pending == "a",
                obj=event.character,
            )
            self._clear_pending()
            if span is not None:
                self._visual_anchor = span[0]
                end_row, end_col = span[1]
                self._visual_cursor = _clamp_normal(
                    lines, (end_row, max(0, end_col - 1))
                )
                self._sync_visual_selection()
        else:
            self._clear_pending()
        return VimKeyOutcome.CONSUMED

    def _move_visual_cursor(self, motion: str, *, arg: str | None = None) -> None:
        lines = self._lines()
        count = self._effective_count()
        has_count = self._has_explicit_count()
        self._clear_pending()
        result = self._compute_motion(
            lines,
            _clamp_normal(lines, self._visual_cursor),
            motion,
            count,
            has_count=has_count,
            arg=arg,
        )
        if result is not None:
            self._visual_cursor = _clamp_normal(lines, result.target)
            self._sync_visual_selection()

    def _apply_visual_operator(self, sym: str) -> None:
        is_linewise = self._mode == VimMode.VISUAL_LINE
        start, end = self._visual_bounds()
        self._clear_pending()

        if sym == "~":
            text = self._text_area.get_text_range(start, end)
            self._checkpoint()
            self._text_area.replace(text.swapcase(), start, end)
            self._checkpoint()
            self._text_area.selection = Selection.cursor(
                _clamp_normal(self._lines(), start)
            )
            self._set_mode(VimMode.NORMAL)
            return

        op = "d" if sym in {"d", "x"} else "c" if sym in {"c", "s"} else "y"
        if is_linewise:
            self._apply_line_range_operator(op, start[0], end[0])
            if op != "c":
                self._text_area.selection = Selection.cursor(
                    _clamp_normal(self._lines(), self._text_area.cursor_location)
                )
                self._set_mode(VimMode.NORMAL)
            return

        self._apply_char_range_operator(op, start, end)
        if op != "c":
            self._text_area.selection = Selection.cursor(
                _clamp_normal(self._lines(), start)
            )
            self._set_mode(VimMode.NORMAL)
