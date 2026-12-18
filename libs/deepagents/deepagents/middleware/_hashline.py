"""Hash-anchored line edits for the `edit_file` tool.

`read_file` tags every line it shows, and `edit_file` addresses lines by those
tags instead of asking the model to reproduce the old text. The tags double as
a staleness check: an edit whose tags no longer match the file is rejected
before anything is written.

Two anchoring schemes are supported, following the two generations of the
hashline format in oh-my-pi (https://github.com/can1357/oh-my-pi):

- `hashline`: each line carries a two-letter hash of its own content
  (`12#QX:text`), so only edits whose target lines changed are rejected.
- `hashline_file`: lines carry bare numbers (`12:text`) and the read carries
  one four-hex tag for the whole file, so any change to the file rejects the
  edit until the model reads it again.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from collections.abc import Sequence

EditFormat = Literal["replace", "hashline", "hashline_file"]
"""How `read_file` renders lines and how `edit_file` addresses them."""

HashlineFormat = Literal["hashline", "hashline_file"]

_HASH_ALPHABET = "ZPMQVRWSNKTXJBYH"
_CONTEXT_LINES = 2
_MAX_SNIPPET_LINES = 40
_MIN_ECHO_LENGTH = 2
_LINE_PREFIX = {
    "hashline": re.compile(rf"^(\d+)#([{_HASH_ALPHABET}]{{2}}):"),
    "hashline_file": re.compile(r"^(\d+):"),
}
_ANCHOR = {
    "hashline": re.compile(rf"^(\d+)#([{_HASH_ALPHABET}]{{2}})(?::.*)?$", re.DOTALL),
    "hashline_file": re.compile(r"^(\d+)(?::.*)?$", re.DOTALL),
}


class HashlineError(ValueError):
    """An edit that cannot be applied; the message is shown to the model."""


class HashlineEdit(BaseModel):
    """One operation in a hashline `edit_file` call."""

    op: Literal["replace", "append", "prepend"] = Field(
        description="`replace` swaps lines `pos`..`end` for `lines`; `append` inserts after `pos`; `prepend` inserts before `pos`."
    )
    pos: str | None = Field(
        default=None,
        description="Anchor of the target line, copied from read_file. Omit only for `append` (end of file) or `prepend` (start of file).",
    )
    end: str | None = Field(
        default=None,
        description="Anchor of the last line of a `replace` range (inclusive). Omit to replace only `pos`.",
    )
    lines: list[str] = Field(
        description="New lines, without anchors. An empty list with `replace` deletes the lines.",
    )


@dataclass(frozen=True)
class _Splice:
    """Replace original lines `[start, stop)` (0-indexed) with `lines`."""

    start: int
    stop: int
    lines: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AppliedEdit:
    """The edited file content plus what to show the model about it."""

    content: str
    summary: str


def line_hash(number: int, line: str) -> str:
    """Hash a line's content, ignoring whitespace, into two letters.

    Lines with no letters or digits (`}`, blank lines) are salted with their
    line number so that the many identical ones in a file get distinct tags.
    """
    text = "".join(line.split())
    salt = "" if any(c.isalnum() for c in text) else str(number)
    digest = hashlib.blake2b(f"{salt}\0{text}".encode(), digest_size=1).digest()[0]
    return _HASH_ALPHABET[digest >> 4] + _HASH_ALPHABET[digest & 0x0F]


def file_tag(content: str) -> str:
    """Hash a whole file into the four-hex tag used by `hashline_file`."""
    return hashlib.blake2b(content.replace("\r\n", "\n").encode(), digest_size=2).hexdigest().upper()


def render_line(fmt: HashlineFormat, number: int, line: str) -> str:
    """Render one source line with its anchor prefix."""
    if fmt == "hashline":
        return f"{number}#{line_hash(number, line)}:{line}"
    return f"{number}:{line}"


def render_lines(fmt: HashlineFormat, rows: Sequence[str], start: int) -> list[str]:
    """Render consecutive source lines starting at line number `start`."""
    return [render_line(fmt, start + i, row) for i, row in enumerate(rows)]


def apply_edits(fmt: HashlineFormat, content: str, edits: Sequence[HashlineEdit], tag: str | None = None) -> AppliedEdit:
    """Apply hashline edits to a file's content.

    Every anchor refers to the file as last read, not as modified by earlier
    edits in the same call.

    Args:
        fmt: The anchoring scheme the edits were written against.
        content: The file's current content.
        edits: The operations to apply.
        tag: The whole-file tag the edits were written against; required for
            `hashline_file`.

    Returns:
        The new content and a summary with fresh anchors around each change.

    Raises:
        HashlineError: If the edits are malformed, overlap, or are stale.
    """
    if fmt == "hashline_file" and (tag or "").strip().upper() != file_tag(content):
        msg = "Error: the tag is stale; the file changed since that read. Read the file again and retry with the new tag and line numbers."
        raise HashlineError(msg)
    lines = content.split("\n")
    trailing_newline = content.endswith("\n")
    if trailing_newline:
        lines.pop()
    crlf = "\r\n" in content
    splices = _check_overlaps(sorted((_to_splice(fmt, edit, lines, crlf=crlf) for edit in edits), key=lambda s: (s.start, s.stop)))
    new_lines: list[str] = []
    changed: list[tuple[int, int]] = []
    cursor = 0
    for splice in splices:
        new_lines.extend(lines[cursor : splice.start])
        changed.append((len(new_lines), len(new_lines) + len(splice.lines)))
        new_lines.extend(splice.lines)
        cursor = splice.stop
    new_lines.extend(lines[cursor:])
    new_content = "\n".join(new_lines) + ("\n" if trailing_newline and new_lines else "")
    notes = [note for splice in splices for note in splice.notes]
    return AppliedEdit(content=new_content, summary="\n".join([*notes, _summarize(fmt, new_content, new_lines, changed)]))


def _to_splice(fmt: HashlineFormat, edit: HashlineEdit, lines: list[str], *, crlf: bool) -> _Splice:
    body = tuple(f"{line}\r" if crlf else line for line in _strip_anchor_prefixes(fmt, edit.lines))
    if edit.op == "replace":
        return _replace_splice(fmt, edit, lines, body)
    if edit.end is not None:
        msg = f"Error: `end` is only valid with `replace`, not `{edit.op}`."
        raise HashlineError(msg)
    if not body:
        msg = f"Error: `{edit.op}` needs at least one line to insert."
        raise HashlineError(msg)
    after = edit.op == "append"
    index = (len(lines) if after else 0) if edit.pos is None else _resolve(fmt, edit.pos, lines) + after
    return _Splice(index, index, body)


def _replace_splice(fmt: HashlineFormat, edit: HashlineEdit, lines: list[str], body: tuple[str, ...]) -> _Splice:
    if edit.pos is None:
        msg = "Error: `replace` needs `pos`."
        raise HashlineError(msg)
    start = _resolve(fmt, edit.pos, lines)
    if edit.end is None:
        splice = _Splice(start, start + 1, body)
    else:
        stop = _resolve(fmt, edit.end, lines)
        if stop < start:
            msg = f"Error: `end` ({edit.end}) comes before `pos` ({edit.pos})."
            raise HashlineError(msg)
        splice = _trim_echoed_boundaries(_Splice(start, stop + 1, body), lines)
    if list(splice.lines) == lines[splice.start : splice.stop]:
        rows = "\n".join(render_lines(fmt, lines[splice.start : min(splice.stop, splice.start + _CONTEXT_LINES * 2 + 1)], splice.start + 1))
        msg = (
            f"Error: the `replace` at {edit.pos.strip()} changes nothing; the file already reads:\n{rows}\n"
            "You may be targeting the wrong line. Find the line that still needs the change and retry."
        )
        raise HashlineError(msg)
    return splice


def _trim_echoed_boundaries(splice: _Splice, lines: list[str]) -> _Splice:
    """Drop a range's first or last new line when it repeats the kept line next to the range.

    Models often end a range one line early and then retype the line after it
    (typically a closing brace), which would leave that line duplicated. Only a
    boundary line that differs from the range's own edge line is dropped, so a
    range that already ends on the repeated line is left alone.
    """
    body = list(splice.lines)
    notes: list[str] = []
    if body and splice.stop < len(lines) and _echoes(body[-1], lines[splice.stop]) and lines[splice.stop - 1].rstrip() != body[-1].rstrip():
        notes.append(f"Dropped the last new line {body.pop().strip()!r}: it repeated line {splice.stop + 1}, which the range does not cover.")
    if body and splice.start > 0 and _echoes(body[0], lines[splice.start - 1]) and lines[splice.start].rstrip() != body[0].rstrip():
        notes.append(f"Dropped the first new line {body.pop(0).strip()!r}: it repeated line {splice.start}, which the range does not cover.")
    return _Splice(splice.start, splice.stop, tuple(body), tuple(notes))


def _echoes(new: str, kept: str) -> bool:
    """Whether `new` repeats `kept` and is distinctive enough to be an echo rather than a coincidence."""
    text = new.rstrip()
    if not text or text != kept.rstrip():
        return False
    return len(text.strip()) >= _MIN_ECHO_LENGTH or text.strip() in {"}", ")"}


def _resolve(fmt: HashlineFormat, anchor: str, lines: list[str]) -> int:
    """Parse an anchor and check it against the file; return its 0-based index."""
    match = _ANCHOR[fmt].match(anchor.strip())
    if match is None:
        expected = "`LINE#HASH` (e.g. `12#QX`)" if fmt == "hashline" else "a line number (e.g. `12`)"
        msg = f"Error: invalid anchor {anchor!r}; expected {expected} copied from read_file."
        raise HashlineError(msg)
    number = int(match.group(1))
    if not 1 <= number <= len(lines):
        msg = f"Error: line {number} does not exist; the file has {len(lines)} lines."
        raise HashlineError(msg)
    if fmt == "hashline" and match.group(2) != line_hash(number, lines[number - 1]):
        start = max(number - 1 - _CONTEXT_LINES, 0)
        rows = render_lines(fmt, lines[start : number + _CONTEXT_LINES], start + 1)
        marked = [(">>> " if start + i + 1 == number else "    ") + row for i, row in enumerate(rows)]
        msg = "\n".join([f"Error: anchor {anchor.strip()} no longer matches; line {number} changed. Current lines (>>> marks it):", *marked])
        raise HashlineError(msg)
    return number - 1


def _check_overlaps(splices: list[_Splice]) -> list[_Splice]:
    for before, after in pairwise(splices):
        if after.start < before.stop:
            msg = f"Error: edits overlap around line {after.start + 1}. Combine them into one `replace`."
            raise HashlineError(msg)
    return splices


def _strip_anchor_prefixes(fmt: HashlineFormat, lines: list[str]) -> list[str]:
    """Drop anchors the model copied into new lines, when every line carries one."""
    matches = [_LINE_PREFIX[fmt].match(line) for line in lines]
    if not lines or any(m is None for m in matches):
        return lines
    numbers = [int(m.group(1)) for m in matches if m is not None]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        return lines
    return [line[m.end() :] for line, m in zip(lines, matches, strict=True) if m is not None]


def _summarize(fmt: HashlineFormat, content: str, lines: list[str], changed: list[tuple[int, int]]) -> str:
    """Show each changed region with fresh anchors so the model can keep editing."""
    header = f"Edit applied. New tag {file_tag(content)}." if fmt == "hashline_file" else "Edit applied."
    rows: list[str] = []
    last = -1
    for start, stop in changed:
        lo = max(start - _CONTEXT_LINES, last + 1)
        hi = min(stop + _CONTEXT_LINES, len(lines))
        if lo > last + 1 and rows:
            rows.append("...")
        rows.extend(render_lines(fmt, lines[lo:hi], lo + 1))
        last = max(last, hi - 1)
    if len(rows) > _MAX_SNIPPET_LINES:
        rows = [*rows[:_MAX_SNIPPET_LINES], "... (re-read the file for more)"]
    return "\n".join([f"{header} Updated lines:", *rows]) if rows else f"{header} The file is now empty."
