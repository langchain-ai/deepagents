"""Renderers turning a unified diff into one `Static` per row.

Rows carry a line-number gutter, a `+`/`-` marker, syntax highlighting lifted
from whole-file lexer state, and word-level emphasis on the spans that actually
changed between a paired removed/added line.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from fnmatch import fnmatchcase
from functools import cached_property, lru_cache
from itertools import accumulate, groupby, pairwise
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

from pygments.lexers import get_all_lexers
from pygments.plugin import find_plugin_lexers
from rich.cells import get_character_cell_size
from rich.segment import Segment
from rich.style import Style as RichStyle
from textual.content import Content, divide_line
from textual.expand_tabs import get_tab_widths
from textual.geometry import Offset
from textual.highlight import highlight
from textual.selection import Selection
from textual.strip import Strip
from textual.widgets import Static

from deepagents_code import theme
from deepagents_code.config import get_glyphs
from deepagents_code.diff_utils import (
    HUNK_RE,
    DiffStats,
    file_header_indexes,
    is_truncation_marker,
    split_diff_lines,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult
    from textual.css.styles import RulesMap
    from textual.style import Style
    from textual.visual import RenderOptions
    from textual.widget import Widget

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+|\s+|.")
"""Splits a line into word / whitespace / single-character tokens.

Total over any string, so `"".join(findall(s)) == s` and token offsets index
back into the original line.
"""

_SIMILARITY_FLOOR = 0.4
"""Minimum word-level similarity before a removed/added pair gets emphasis.

Below this the two lines are treated as unrelated rewrites, where emphasising
"changed" spans would just tint the whole line and add noise.
"""

_MAX_EMPHASIS_LEN = 400
"""Longest line eligible for word emphasis.

`SequenceMatcher` is quadratic in token count, and `_TOKEN_RE` degenerates to
one token per character on punctuation-dense lines — so minified JS or
single-line JSON would stall the compose path. Longer lines render unemphasised.
"""

_TAB_SIZE = 8

_MAX_WRAPPED_OFFSET_CHARS = 20_000
"""Largest expanded row body eligible for the custom wrapping path.

That path retains one Python integer per rendered character and slices the list
during layout and rendering. Beyond this bound, normal Textual wrapping avoids
unbounded synchronous allocation at the cost of no repeated continuation gutter.
"""

MAX_HIGHLIGHT_CHARS = 100_000
"""Largest source prefix worth lexing for syntax highlighting.

Above this the side is skipped and its rows render as plain text.

The prefix has to start at line 1 — the lexer needs the preceding source to know
whether the changed lines sit inside a string or comment — so its size is set by
how far into the file the edit is, not by how much of it is rendered. That makes
this constant the bound on two separate costs.

Lexing runs synchronously in `compose`. Measured 2026-07 on an M-series Mac,
CPython 3.12: roughly 0.72 ms per 1,000 characters, so ~70 ms per side at this
limit, plus a one-off ~150 ms the first time Pygments has to guess the lexer
from the content (see `_language_from_name`). Both sides are lexed back to back,
so the steady-state worst case is ~140 ms of blocked message pump, and ~290 ms
for the diff that pays for that guess. Re-measure before trusting these; they
set the limit but nothing enforces them.

The prefix is also retained per message by `MessageData` so a rehydrated diff can
re-highlight, at up to this many characters per side. Raising it slows the diff
mount and grows the transcript's memory in step, and the transcript has no cap.
"""

_Range = tuple[int, int]
_DiffRowKind = Literal["context", "added", "removed"]
_RowKind = Literal["context", "added", "removed", "separator", "truncated", "note"]


@dataclass(frozen=True, kw_only=True)
class _RowStyle:
    """How one kind of source row renders.

    Keyword-only because all four fields are `str`: positional construction
    lets `marker_style` and `emphasis` swap into a wrong-but-plausible render
    that nothing would flag. Same hazard `DiffStats` is `kw_only` to rule out,
    and the reason this is a dataclass rather than a `NamedTuple` — it is only
    ever read by attribute, so nothing needs the tuple behavior.

    Attributes:
        gutter: Style for the line-number column.
        marker: The `+`/`-`/space shown between gutter and text.
        marker_style: Style for `marker`.
        emphasis: Style laid over the spans that changed, empty when the kind
            takes no emphasis.
    """

    gutter: str
    marker: str
    marker_style: str
    emphasis: str


# A changed row's color builds up in three tiers of the same hue, each darker
# than the last: the row background from `.diff-line-added`/`.diff-line-removed`
# in `app.tcss` (10%), the gutter (20%), and the words that actually changed
# (30%, applied per-span in `_compose_diff_content`). Keep them ordered that way
# — equal tiers flatten the row and lose the distinction.
#
# Keyed over `_DiffRowKind`. Decoration kinds live only in the wider `_RowKind`
# and are handled by the early `continue`s in `_compose_diff_content`, which is
# what narrows `row.kind` to a valid key. One map rather than three so a kind
# cannot be added to some of them and missed in the rest.
_ROW_STYLES: dict[_DiffRowKind, _RowStyle] = {
    "added": _RowStyle(
        gutter="$text-success 80% on $success 20%",
        marker="+",
        marker_style="$text-success",
        emphasis="on $success 30%",
    ),
    "removed": _RowStyle(
        gutter="$text-error 80% on $error 20%",
        marker="-",
        marker_style="$text-error",
        emphasis="on $error 30%",
    ),
    "context": _RowStyle(
        gutter="$foreground 30% on $foreground 3%",
        marker=" ",
        marker_style="",
        emphasis="",
    ),
}

# A `dict` literal is not checked for exhaustiveness — neither mypy nor ty flags
# a missing key, and `_ROW_STYLES[row.kind]` type-checks fine while raising
# `KeyError` at render time. Check it at import so a new numbered row kind fails
# loudly on startup instead of on whichever diff first happens to contain one.
# A raise rather than an `assert`, which `-O` strips and ruff bans.
if _missing_row_styles := set(get_args(_DiffRowKind)) - _ROW_STYLES.keys():
    _msg = f"_ROW_STYLES is missing entries for {sorted(_missing_row_styles)}"
    raise RuntimeError(_msg)


# Which row kinds are read from which side's source, keyed by `_Row.number`.
#
# Follows the numbering in `_Row.number`: only removed rows are numbered in the
# old file. Named once because `highlight_source_prefixes` sizes each prefix and
# `_highlighted_rows` reads from it, and a row kind sized against one side but
# read from the other loses its highlighting with nothing to explain why.
#
# A comment rather than a docstring under `_AFTER_KINDS`, which would attribute
# the shared rule to that name alone and leave `_BEFORE_KINDS` reading as
# undocumented.
_BEFORE_KINDS: tuple[_DiffRowKind, ...] = ("removed",)
_AFTER_KINDS: tuple[_DiffRowKind, ...] = ("added", "context")


class _Row(NamedTuple):
    """One rendered line of a diff.

    Attributes:
        kind: What the row represents. `context`/`added`/`removed` are numbered
            source lines; `separator`/`truncated`/`note` are decorations.
        text: The line with its diff marker stripped. Empty for `separator` and
            `truncated`.
        number: Line number in the file the user can still open — the *new* file
            for `added` and `context`, the *old* file for `removed`, which is
            the only kind that no longer exists in the new one. Numbering
            context from the old file instead would make every row after an
            insertion disagree with the file on disk, and repeat numbers the
            added rows had just used. `None` for decoration rows, which have no
            line to name.
    """

    kind: _RowKind
    text: str
    number: int | None


# `_DiffRowContent` below re-implements the slice of Textual's own text
# wrapping that `Content.render_strips` performs, so that a wrapped diff row
# can repeat its line-number gutter on every visual line. That makes it a
# dependency on Textual internals, in the same spirit as `_textual_patches.py`
# and covered by the same `textual>=8.2.8,<9.0.0` pin in `pyproject.toml`:
#
#   - `textual.content.divide_line` is not in `textual.content.__all__`;
#     Textual re-exports it from Rich's private `rich._wrap`.
#   - The offset metadata written here has to match what
#     `Compositor.get_widget_and_offset_at` expects, which is a per-segment
#     base offset plus the character index *within* that segment.
#   - `Content._wrap_and_format` also honours the `text_align`,
#     `text_overflow`, `text_wrap` and `line_pad` CSS rules. Nothing in
#     `app.tcss` or any `DEFAULT_CSS` sets those on `.diff-line-*`, so the
#     override ignores them — but setting one on a diff row later would
#     silently do nothing. Its `\n` splitting is unreachable for a different
#     reason: a `_Row.text` is one diff line and never contains a newline.
#   - It also rstrips every wrapped line but the last, and that one *is*
#     reachable. The override deliberately keeps those trailing spaces: they
#     are real source text, and rstripping turns the cells they occupy into
#     padding, which carries no selection style — so a drag across a wrap
#     point would show an unhighlighted gap at every fold.
#
# Remove all of this if Textual grows a first-class "repeat a gutter on
# wrapped lines" hook.


def _expand_tabs(content: Content, tab_size: int = _TAB_SIZE) -> Content:
    """Expand tabs using terminal-cell positions, even without style spans.

    Args:
        content: Text to expand.
        tab_size: Number of terminal cells between tab stops.

    Returns:
        Content with tabs replaced by the cell-aware number of spaces.
    """
    if "\t" not in content.plain:
        return content
    if content.spans:
        return content.expand_tabs(tab_size)
    plain = "".join(
        part + " " * expansion
        for part, expansion in get_tab_widths(content.plain, tab_size)
    )
    return Content(plain)


def _expanded_offsets(plain: str, base: int, tab_size: int = _TAB_SIZE) -> list[int]:
    """Map each tab-expanded character position back to a logical offset.

    Selections are extracted from a widget's *raw* content (`Content.plain`,
    tabs intact) but rendering expands tabs first, so the two coordinate
    spaces diverge by `tab_size - 1` cells per tab. Rendering against the
    expanded text while reporting expanded indexes as selection offsets makes
    a wrapped tab-indented row copy the wrong characters, and run off the end
    of the string entirely on its last lines.

    Only the custom wrapping path uses this. A row that falls back to Textual
    (see `_DiffRowContent._wraps`) still reports Textual's own expanded
    offsets, so a tab-indented `show_numbers=False` row keeps that bug.

    Args:
        plain: The raw (unexpanded) text.
        base: Logical offset of `plain`'s first character in the whole row.
        tab_size: Cell width of a tab, matching `Content.render_strips`.

    Returns:
        One logical offset per character of the tab-expanded `plain`. Every
        space a tab expanded into maps back onto that single tab.
    """
    offsets: list[int] = []
    raw = base
    for part, expansion in get_tab_widths(plain, tab_size):
        offsets.extend(range(raw, raw + len(part)))
        raw += len(part)
        if expansion:
            offsets.extend([raw] * expansion)
            raw += 1
    return offsets


def _rebase(strip: Strip, offsets: Sequence[int]) -> Strip:
    """Return `strip` with `offsets` as its per-character selection metadata.

    `Strip.apply_offsets` cannot be used here for two reasons, both of which
    come from `Compositor.get_widget_and_offset_at` resolving a click as the
    segment's offset *plus the character index within that segment*:

    - It advances one offset per character, so it cannot express the tab
      expansions and synthetic gutters that map several rendered cells back
      onto a single logical character.
    - It stamps a whole segment at once, so a run of repeated offsets has to
      be split into one segment per character to survive that inner walk.

    Args:
        strip: The rendered strip to annotate.
        offsets: Logical offset for each character of `strip`'s text. Shorter
            than the strip only for trailing padding, which continues from the
            last known offset.

    Returns:
        An equivalent strip whose segments are cut at every discontinuity in
        `offsets`, so each segment's characters really are consecutive.
    """
    limit = len(offsets)
    last = offsets[-1] if limit else 0

    def offset_at(index: int) -> int:
        return offsets[index] if index < limit else last + 1 + index - limit

    segments: list[Segment] = []
    index = 0
    for segment in strip:
        text = segment.text
        position = 0
        while position < len(text):
            offset = offset_at(index + position)
            run = 1
            while (
                position + run < len(text)
                and offset_at(index + position + run) == offset + run
            ):
                run += 1
            offset_style = RichStyle.from_meta({"offset": (offset, 0)})
            segments.append(
                Segment(
                    text[position : position + run],
                    segment.style + offset_style if segment.style else offset_style,
                    segment.control,
                )
            )
            position += run
        index += len(text)
    return Strip(segments, strip.cell_count)


class _WrappedLine(NamedTuple):
    """One visual line of a wrapped row's source text.

    Attributes:
        content: The line's tab-expanded text.
        offsets: Logical offset of each character of `content` in the row's
            raw content, as produced by `_expanded_offsets`. Never empty, so
            `offsets[0]` always names somewhere in the row for a synthetic
            gutter to point at — see `_DiffRowContent._wrapped`.
    """

    content: Content
    offsets: list[int]


class _DiffRowContent(Content):
    """Diff content whose wrapped lines repeat a decorative gutter.

    A row that outgrows its width wraps to a second visual line that would
    otherwise start at column 0, leaving the line-number column ragged and the
    continuation indistinguishable from a new row. This repeats a dimmed
    ellipsis in that column instead. The gutter is synthetic: it is absent
    from the logical content, so it never reaches a copy — the same contract
    `_DiffRowStatic` maintains for the real gutter.
    """

    def __init__(
        self, content: Content, prefix_len: int, continuation: Content | None
    ) -> None:
        """Initialize the row content.

        Args:
            content: The row's full content, gutter included.
            prefix_len: Cell width of the leading gutter. Continuation lines
                re-pad to this width, so it is also the width of
                `continuation`.
            continuation: The synthetic gutter to repeat on wrapped lines, or
                `None` to leave wrapping entirely to Textual. Unnumbered rows
                pass `None`: they have no line-number column to preserve.
        """
        super().__init__(content.plain, list(content.spans), content.cell_length)
        self.prefix_len = prefix_len
        self.continuation = continuation

    # Base `Content` methods always construct a literal `Content`, never
    # `type(self)`, so none of the slicing below re-enters this constructor.

    @cached_property
    def _body(self) -> Content:
        """The row's source text, gutter stripped and tabs expanded.

        Tab stops are measured from the body's first cell, not the row's, so a
        tab-indented line indents the same however wide the gutter is.
        Textual's own path expands the whole row and shifts the indent with the
        line-number width instead, so the two disagree on tab-indented rows —
        including within one diff, whose narrow rows take the fallback.
        """
        return _expand_tabs(self[self.prefix_len :])

    @cached_property
    def _body_offsets(self) -> list[int]:
        """Logical offset of each character of `_body`."""
        return _expanded_offsets(self[self.prefix_len :].plain, self.prefix_len)

    @cached_property
    def _widest_body_cell(self) -> int:
        """Cell width of the body's widest individual character."""
        return max(map(get_character_cell_size, self._body.plain), default=1)

    def _wraps(self, width: int) -> bool:
        """Whether this row should render through the gutter-repeating path.

        Args:
            width: Cell width to render at.

        Returns:
            `False` when the row must fall back to Textual's own rendering.
        """
        if self.continuation is None or width <= self.prefix_len:
            return False
        body_chars = len(self) - self.prefix_len
        tabs = self.plain.count("\t", self.prefix_len)
        if body_chars + (_TAB_SIZE - 1) * tabs > _MAX_WRAPPED_OFFSET_CHARS:
            return False
        # A body column narrower than the widest character cannot fit a single
        # cell of it, and `divide_line` would hand back chunks wider than the
        # target that render as blank. Let Textual's own folding handle that.
        return width - self.prefix_len >= self._widest_body_cell

    def _wrapped(self, width: int) -> list[_WrappedLine]:
        """Divide the row's source text into visual lines.

        Args:
            width: Total cell width available to the row, gutter included.

        Returns:
            One `_WrappedLine` per visual line, always at least one, each with
            a non-empty `offsets`.
        """
        body = self._body
        body_width = width - self.prefix_len
        cuts = (
            divide_line(body.plain, body_width) if body.cell_length > body_width else []
        )
        offsets = self._body_offsets

        def line_offsets(start: int, length: int) -> list[int]:
            """Offsets for the `length` characters of `body` from `start`.

            An empty body — a bare `+`, `-` or blank context row — is the one
            line that hits the fallback, and it renders no cells, so the
            offset goes unread. A zero-length *continuation* would read it,
            but needs `divide_line` to cut at the end of its input, which it
            does not.

            Args:
                start: Index into `body` of the line's first character.
                length: Number of characters on the line.

            Returns:
                One offset per character, and never empty: `render_strips`
                reads `offsets[0]` to place a continuation's synthetic gutter,
                and skipping offsetless lines there rather than here would
                leave `get_height` one line ahead of the strips it must match.
            """
            return offsets[start : start + length] or [
                offsets[start] if start < len(offsets) else len(self)
            ]

        return [
            _WrappedLine(line, line_offsets(start, len(line)))
            for line, start in zip(body.divide(cuts), [0, *cuts], strict=True)
        ]

    def _line_strip(
        self,
        line: _WrappedLine,
        gutter: Content,
        gutter_offsets: Sequence[int],
        width: int,
        style: Style,
        options: RenderOptions,
    ) -> Strip:
        """Render one visual line as its gutter followed by its source text.

        Textual's own selection handling is bypassed: it measures a span
        against the content it is given, and here the gutter and the source
        are two separate `Content`s rendered at different widths, so its spans
        would land in the wrong coordinate space. The selection style is
        applied by hand against `line.offsets` instead. Do not "simplify" this
        back into `options`.

        Args:
            line: The source text for this visual line.
            gutter: The content to render in the leading `prefix_len` cells.
            gutter_offsets: Logical offset for each cell of `gutter`.
            width: Total cell width available to the row.
            style: Base style to render on top of.
            options: Render options for the whole row.

        Returns:
            The visual line as a single strip.
        """
        content = line.content
        selection = options.selection
        if selection is not None and options.selection_style is not None:
            span = selection.get_span(0)
            if span is not None:
                start, end = span
                end = len(self) if end == -1 else end
                local_start = _local_index(line.offsets, start)
                local_end = _local_index(line.offsets, end)
                if local_start < local_end:
                    content = content.stylize(
                        options.selection_style, local_start, local_end
                    )
        plain_options = replace(options, selection=None)
        body_strip = _rebase(
            content.render_strips(width - self.prefix_len, 1, style, plain_options)[0],
            line.offsets,
        )
        gutter_strip = _rebase(
            gutter.render_strips(self.prefix_len, 1, style, plain_options)[0],
            gutter_offsets,
        )
        return Strip.join([gutter_strip, body_strip])

    def render_strips(
        self, width: int, height: int | None, style: Style, options: RenderOptions
    ) -> list[Strip]:
        """Render wrapped lines with a synthetic continuation gutter.

        Args:
            width: Cell width to render at.
            height: Maximum number of visual lines, or `None` for all of them.
            style: Base style to render on top of.
            options: Render options for the whole row.

        Returns:
            One strip per visual line, truncated to `height` when given.
            Rows that opt out of the gutter-repeating path (see `_wraps`) fall
            back to Textual's own rendering.
        """
        continuation = self.continuation
        if continuation is None or not self._wraps(width):
            return super().render_strips(width, height, style, options)
        lines = self._wrapped(width)
        prefix = self[: self.prefix_len]
        strips = [
            self._line_strip(
                lines[0], prefix, range(self.prefix_len), width, style, options
            ),
            *(
                self._line_strip(
                    line,
                    continuation,
                    [line.offsets[0]] * self.prefix_len,
                    width,
                    style,
                    options,
                )
                for line in lines[1:]
            ),
        ]
        return strips if height is None else strips[:height]

    def get_height(self, rules: RulesMap, width: int) -> int:
        """Return the number of visual lines this row occupies.

        Args:
            rules: The widget's resolved CSS rules. Only consulted on the
                fallback path; see `_wraps`.
            width: Cell width to measure at.

        Returns:
            The line count, which must match `render_strips`: `Static` is
            `height: auto`, so under-reporting silently clips the last lines.
        """
        if not self._wraps(width):
            return super().get_height(rules, width)
        return len(self._wrapped(width))


def _local_index(offsets: Sequence[int], target: int) -> int:
    """Return where a logical `target` offset falls within `offsets`.

    Args:
        offsets: Logical offsets of one visual line's characters, ascending.
        target: A logical offset in the whole row.

    Returns:
        The index of the first character at or past `target`, or the line's
        length when `target` is past its end.
    """
    return next(
        (index for index, offset in enumerate(offsets) if offset >= target),
        len(offsets),
    )


class _DiffRowStatic(Static):
    """A numbered diff row whose gutter is excluded from text selections.

    The gutter (line number, `+`/`-` marker, and the spaces around them) is
    decorative: a copy taken from a diff should hold the source text, so a
    paste into an editor does not need the numbers stripped back out. The
    exclusion is applied to the stored `Selection` itself — see
    `clamp_selection` — because Textual paints the selection highlight from
    that same geometry, and a `get_selection` override would leave the gutter
    visually selected while absent from the copy.
    """

    def __init__(self, content: Content, prefix_len: int, **kwargs: Any) -> None:
        """Initialize the row.

        Args:
            content: The row's full content, gutter included.
            prefix_len: Cell width of the leading gutter (number, marker, and
                their separating spaces).
            **kwargs: Forwarded to `Static`.
        """
        super().__init__(content, **kwargs)
        self.selection_prefix = prefix_len

    selection_prefix: int
    """Cells at the row's left edge a selection must not cover."""


def clamp_selection(widget: Widget, selection: Selection) -> Selection | None:
    """Return `selection` shifted past a diff row's gutter, if one is set.

    Every form a selection can take over a single-line row covers the gutter
    unless its start is moved past it:

    - `Selection(None, None)` — the row sits mid-selection. Textual extracts
      the row's full text, so the start must move to the gutter's end even
      though no endpoint lands here.
    - `Selection(None, end)` — entered from above; same move, plus an `end`
      still inside the gutter means nothing selectable is covered, reported
      as `None` so the row drops out of the screen's selection map.
    - `Selection(start, None)` / `Selection(start, end)` — pull any endpoint
      inside the gutter forward to its end; a range that then collapses
      (wholly gutter) is `None`.

    Endpoints arrive as offsets into the row's logical content, not as visual
    screen coordinates, because every strip carries its own offset metadata.
    A wrapped row's continuations therefore need no rule of their own: their
    offsets — including the ones their synthetic gutter maps to — all land at
    or past `prefix_len`, so the gutter tests below cannot fire on them.

    Args:
        widget: The row the selection applies to. Anything that is not a
            `_DiffRowStatic` is returned unchanged.
        selection: The geometry Textual computed for this row.

    Returns:
        The clamped selection, the original selection, or `None` when the
        covered range lies entirely in the gutter and the row should drop out
        of the screen's selection map.
    """
    if not isinstance(widget, _DiffRowStatic):
        return selection
    prefix = widget.selection_prefix
    start, end = selection.start, selection.end
    if start is None:
        if end is not None and end.y == 0 and end.x <= prefix:
            return None
        start = Offset(prefix, 0)
    elif start.y == 0 and start.x < prefix:
        start = Offset(prefix, start.y)
    if end is not None and end.y == 0 and end.x <= prefix:
        end = Offset(prefix, end.y)
    if end is not None and end.transpose <= start.transpose:
        return None
    return Selection(start, end)


def compose_diff_lines(
    diff: str,
    max_lines: int | None = 100,
    *,
    path: str = "",
    before: str = "",
    after: str = "",
    show_numbers: bool = True,
) -> ComposeResult:
    """Yield syntax-highlighted widgets for a unified diff.

    Args:
        diff: Unified diff string.
        max_lines: Maximum number of *rendered rows* to show (None for
            unlimited). Rows are not diff lines: file and hunk headers are
            dropped and hunk separators added, so this does not correspond to a
            line count in `diff`. Rows are dropped from the end; emphasis is
            computed after the drop, so splitting a removed/added run costs the
            whole run its word emphasis, not just the clipped half.
        path: Path of the diffed file, used to pick a syntax highlighter.
        before: Source aligned to the diff's *old* line numbers. May be a
            truncated prefix or empty; rows whose text does not match the lexed
            source are left unhighlighted (logged once per side at warning).
        after: Source aligned to the diff's *new* line numbers, same contract.
            Context rows are read from here, not from `before` — see
            `_Row.number`.
        show_numbers: Whether to render the line-number gutter. Pass `False`
            when the diff's line numbers are not the file's — e.g. a diff of
            edit fragments, whose hunks always start at 1.

    Yields:
        One `Static` per rendered row, plus a trailing count when rows were
        dropped to fit `max_lines`. An empty `diff` yields a single "no changes"
        row; both callers already handle that case in their own output, so this
        is a defensive fallback rather than the live path.
    """
    if not diff:
        yield Static(Content.styled("No changes detected", "dim"))
    else:
        yield from _compose_diff_content(
            diff, max_lines, path, before, after, show_numbers=show_numbers
        )


def format_diff_stats(stats: DiffStats) -> Content:
    """Format addition/deletion counts as styled `+N -M` content.

    Takes the pair as a `DiffStats` rather than two ints so the counts cannot be
    transposed on the way to the places the user reads them — the `DiffMessage`
    header and the approval prompt's `File:` header.

    Args:
        stats: Line counts for the change.

    Returns:
        Styled content, empty when both counts are zero.
    """
    colors = theme.get_theme_colors()
    parts: list[str | tuple[str, str] | Content] = []
    if stats.additions:
        parts.append((f"+{stats.additions}", colors.success))
    if stats.deletions:
        if parts:
            parts.append(" ")
        parts.append((f"-{stats.deletions}", colors.error))
    return Content.assemble(*parts) if parts else Content("")


def highlight_source_prefixes(diff: str, before: str, after: str) -> tuple[str, str]:
    """Keep the bounded source prefixes needed to highlight a diff.

    Idempotent, and rehydration depends on it: `DiffMessage.__init__` calls this
    on whatever it is handed, which is the full file from the live path but an
    already-trimmed prefix from `MessageData`. Re-trimming a prefix must return it
    unchanged, so any future trimming rule has to stay keyed on the diff's line
    numbers rather than on a count relative to the input, and has to survive the
    split/join round trip — see the trailing-newline case in
    `_highlight_source_prefix`. `test_trimming_a_prefix_again_returns_it_unchanged`
    pins this.

    Args:
        diff: Unified diff string.
        before: Content before the change — the whole file, or a prefix this
            function previously returned.
        after: Content after the change, same contract.

    Returns:
        Before and after prefixes, with oversized sides omitted.
    """
    rows = _parse_rows(split_diff_lines(diff))
    before_line = _max_number(rows, _BEFORE_KINDS)
    after_line = _max_number(rows, _AFTER_KINDS)
    return (
        _highlight_source_prefix(before, before_line),
        _highlight_source_prefix(after, after_line),
    )


def _max_number(rows: list[_Row], kinds: tuple[_DiffRowKind, ...]) -> int:
    """Return the highest line number among rows of `kinds`, or 0 for none."""
    return max((row.number or 0 for row in rows if row.kind in kinds), default=0)


def _highlight_source_prefix(source: str, line: int) -> str:
    """Return the highlightable prefix ending at `line`."""
    if not source or line <= 0:
        return ""
    # Never split more than the limit itself. An edit near the end of a large
    # file asks for a prefix that is going to be rejected anyway, and splitting
    # the whole source first would allocate a near-full copy of the file per
    # side, per compose, only to throw it away. One char past the limit is
    # enough to tell "fits" from "does not".
    oversized = len(source) > MAX_HIGHLIGHT_CHARS
    lines = (source[: MAX_HIGHLIGHT_CHARS + 1] if oversized else source).splitlines()
    # With a truncated head, `line` is only reached within the limit when a
    # further line follows it — otherwise the last entry is a partial line and
    # the real prefix runs past the limit.
    if oversized and len(lines) <= line:
        return ""
    kept = lines[:line]
    prefix = "\n".join(kept)
    if kept and not kept[-1]:
        # Re-splitting drops a trailing empty line, because a terminating
        # newline yields no final entry — so without this the next trim would
        # see one line fewer and return a shorter prefix. Joining with `"\n"`
        # rather than keeping the original terminators is deliberate: it
        # normalizes `\r`, U+2028 and the rest that `splitlines()` breaks on but
        # `Content.split("\n")` does not, keeping row numbers aligned to the
        # lexed output.
        prefix += "\n"
    return prefix if len(prefix) <= MAX_HIGHLIGHT_CHARS else ""


def _compose_diff_content(
    diff: str,
    max_lines: int | None,
    path: str,
    before: str,
    after: str,
    *,
    show_numbers: bool = True,
) -> ComposeResult:
    """Yield styled widgets for a non-empty diff."""
    glyphs = get_glyphs()
    rows = _parse_rows(split_diff_lines(diff))
    total = len(rows)
    if max_lines is not None:
        rows = rows[:max_lines]
    hidden = total - len(rows)
    emphasis = _emphasis_by_row(rows)
    highlighted = _highlighted_rows(rows, path, before, after)
    width = max(2, len(str(max((row.number or 0 for row in rows), default=0))))

    for index, row in enumerate(rows):
        if row.kind == "separator":
            yield Static(
                Content.styled(glyphs.hunk_break, "bold $text-primary"),
                classes="diff-hunk-break",
            )
            continue
        if row.kind == "truncated":
            yield Static(Content.styled("... diff truncated", "dim"))
            continue
        if row.kind == "note":
            yield Static(Content.from_markup("[dim]$text[/dim]", text=row.text))
            continue
        body = highlighted.get(index) or Content(row.text)
        style = _ROW_STYLES[row.kind]
        if style.emphasis:
            for start, end in emphasis.get(index, []):
                body = body.stylize(style.emphasis, start, end)
        parts: list[Content | str | tuple[str, str]] = []
        numbered = show_numbers and row.number is not None
        if numbered:
            parts += [(f"{row.number:>{width}}", style.gutter), " "]
        parts += [(style.marker, style.marker_style), " ", body]
        # The selectable prefix is everything before the source text: the
        # padded number and a space, plus the marker and a space.
        prefix_len = (width + 1 if numbered else 0) + 2
        content = Content.assemble(*parts)
        continuation = None
        if numbered:
            continuation = Content.assemble(
                (f"{glyphs.line_continuation:>{width}}", style.gutter),
                " " * 3,
            )
        yield _DiffRowStatic(
            _DiffRowContent(content, prefix_len, continuation),
            prefix_len,
            classes=f"diff-line-{row.kind}" if row.kind != "context" else "",
        )
    if hidden:
        yield Static(Content.styled(f"\n... ({hidden} more lines)", "dim"))


def _highlighted_rows(
    rows: list[_Row], path: str, before: str, after: str
) -> dict[int, Content]:
    """Return a `{row index: highlighted content}` map.

    Each side is lexed from the start of the supplied source through the last
    referenced line so multi-line constructs (docstrings, block comments) resolve
    correctly rather than reopening at the hunk boundary. Rows outside the
    prefix, or whose text has drifted from the source, are omitted and render as
    plain text.

    That holds only as far as the caller's source really is file-aligned. The
    approval prompt's main path now passes full before/after contents, but its
    fallback still passes edit fragments: the lexer starts mid-file and treats
    the fragment as if it began at line 1. The drift check below does not catch
    this — the fragment's diff is generated *from* those same strings, so the
    row text matches and every row is highlighted. A fragment cut from inside a
    docstring or block comment is therefore colored as code, and nothing
    detects it. Cosmetic, and confined to the approval prompt's fallback.

    Assumes a single-file diff, as `before`/`after` are one file's contents: rows
    are matched to source by line number, which restarts per file in a multi-file
    diff and would collide.
    """
    if not path:
        return {}
    highlighted: dict[int, Content] = {}
    for kinds, code in ((_BEFORE_KINDS, before), (_AFTER_KINDS, after)):
        wanted = {
            row.number: i
            for i, row in enumerate(rows)
            if row.kind in kinds and row.number is not None
        }
        if not wanted or not code:
            continue
        head = _highlight_source_prefix(code, max(wanted))
        if not head:
            continue
        lines = _highlight_lines(head, path)
        if lines is None:
            continue
        drifted = 0
        for number, index in wanted.items():
            line = lines[number - 1] if 0 < number <= len(lines) else None
            if line is None:
                continue
            if line.plain != rows[index].text:
                drifted += 1
                continue
            highlighted[index] = line
        if drifted:
            # The source no longer matches the diff it came with — a stale
            # rehydration, or `before`/`after` belonging to another file.
            # Rendering plain is right, but it also hides a real misalignment,
            # so leave a trace. Once per side at warning rather than per row at
            # debug: a whole drifted side reports thousands of rows, and debug
            # sits below both the default level and the in-app console's ring
            # buffer, so the trace was invisible where it mattered.
            logger.warning(
                "Highlight source drifted from diff at %s (%s): %d of %d rows",
                path,
                "/".join(kinds),
                drifted,
                len(wanted),
            )
    return highlighted


_ALIAS_FILENAME_PATTERNS: tuple[str, ...] = (
    "*.css",
    "*.fhtml",
    "*.htm",
    "*.html",
    "*.inc",
    "*.incl",
    "*.js",
    "*.las",
    "*.lasso",
    "*.lasso[89]",
    "*.php",
    "*.php[345]",
    "*.tpl",
    "*.vm",
    "*.xhtml",
    "*.xml",
)
"""Every `alias_filenames` pattern of the Pygments lexers.

Pygments offers a file to each lexer whose alias pattern matches the name, in
addition to the lexers that claim the name, and then picks one from the content.
Only the lexer classes hold these patterns, and reading them imports every lexer
module. The set is therefore copied here, and `_language_from_name` leaves a
matching name to the content guess.

The set is the same in Pygments 2.19.2 through 2.21.0.
`test_alias_patterns_match_the_installed_pygments` fails when the locked
Pygments has a different set.
"""


@lru_cache(maxsize=256)
def _language_from_name(path: str) -> str | None:
    """Return the highlight language when the file name of `path` decides it.

    Without a language, `highlight` asks Pygments to guess one from the name and
    the content. The first guess of a process imports every lexer module, which
    blocks the message pump (`MAX_HIGHLIGHT_CHARS` gives the cost). When exactly
    one lexer claims the name, the guess returns that lexer and does not read the
    content. Pygments' static lexer list gives the same language, so `highlight`
    then imports only that lexer.

    Cached per path because `_highlight_lines_cached` holds only two diffs, and
    each miss would scan the lexer list again.

    Args:
        path: Path of the diffed file.

    Returns:
        The language, or `None` when the content must decide: several lexers
        claim the name, none does, or a plugin lexer is installed.
    """
    # Pygments matches the base name, case-sensitively on every platform.
    name = os.path.basename(path)  # noqa: PTH119  # the split that Pygments uses
    if any(fnmatchcase(name, pattern) for pattern in _ALIAS_FILENAME_PATTERNS):
        return None
    # `guess_language` names a lexer by its first alias, else by its name.
    languages = [
        aliases[0] if aliases else lexer
        for lexer, aliases, patterns, _mimetypes in get_all_lexers(plugins=False)
        if any(fnmatchcase(name, pattern) for pattern in patterns)
    ]
    # A plugin lexer can claim any name, so the guess must consult it. This check
    # is last because Pygments before 2.20 reads all package metadata each time.
    if len(languages) != 1 or any(True for _ in find_plugin_lexers()):
        return None
    return languages[0]


@lru_cache(maxsize=4)
def _highlight_lines_cached(code: str, path: str) -> tuple[Content, ...] | None:
    """Return highlighted source lines, or `None` if lexing fails.

    Cached because scrolling rebuilds a `DiffMessage` from `MessageData` on every
    pass, and each mount would otherwise re-lex both sides. Two entries per diff,
    so `maxsize=4` holds the last two diffs — the scrolling case it exists for.

    Sized small on purpose. `MAX_HIGHLIGHT_CHARS` bounds the *input*, not what is
    retained: an entry is one `Content` per line, each carrying a span list, and
    measures several times its source. Nothing clears this cache, so its cost is
    held for the process lifetime — size it against measured entries, not against
    the character limit.

    *Expected* failures are cached too: a file whose lexer cannot parse it will
    not parse on the next scroll either, and retrying would pay the cost to fail
    again. Unexpected ones deliberately propagate to `_highlight_lines`, which
    handles them outside the cache — memoizing a genuine bug would log it once
    per `(code, path)` and then hide it for the rest of the process.
    """
    try:
        language = _language_from_name(path)
        return tuple(
            highlight(code, language=language, path=path, tab_size=0).split("\n")
        )
    except (ValueError, LookupError) as e:
        # No usable lexer. Not reachable through an unknown extension —
        # `highlight` guesses a lexer rather than raising, so `m.unknownext`
        # and a bare `noext` both return styled output. This covers a lexer
        # that fails on the content itself, and any future `highlight` that
        # stops guessing; debug rather than warning because degrading to plain
        # text is a complete, if plainer, render.
        logger.debug("No usable lexer for %s: %s", path, e)
        return None


def _highlight_lines(code: str, path: str) -> tuple[Content, ...] | None:
    """Return highlighted source lines, or `None` if highlighting fails.

    Wraps the cache rather than living inside it so an unexpected failure stays
    visible on every attempt. `lru_cache` does not memoize raised exceptions, so
    letting them escape `_highlight_lines_cached` is what keeps the retry.

    Returns:
        One `Content` per line, or `None` when the source could not be lexed.
    """
    try:
        return _highlight_lines_cached(code, path)
    except Exception:
        # Anything not caught inside is a bug here or a Textual API change, not
        # a missing lexer. Highlighting is cosmetic, so still degrade to plain
        # text, but say so at a level that will actually be seen.
        logger.warning(
            "Syntax highlighting failed unexpectedly for %s", path, exc_info=True
        )
        return None


def _parse_rows(lines: list[str]) -> list[_Row]:
    """Return renderable rows parsed from unified-diff lines."""
    rows: list[_Row] = []
    header_indexes = file_header_indexes(lines)
    old = new = 0
    seen_hunk = False
    for index, line in enumerate(lines):
        if index in header_indexes:
            continue
        if match := HUNK_RE.match(line):
            old, new = int(match.group(1)), int(match.group(3))
            if seen_hunk:
                rows.append(_Row("separator", "", None))
            seen_hunk = True
        elif line.startswith("-"):
            rows.append(_Row("removed", line[1:], old))
            old += 1
        elif line.startswith("+"):
            rows.append(_Row("added", line[1:], new))
            new += 1
        elif line.startswith(" "):
            # Numbered from `new`, not `old` — see `_Row.number`. Both walkers
            # still advance: `old` is what the *next* removed row is numbered
            # from.
            rows.append(_Row("context", line[1:], new))
            old += 1
            new += 1
        elif is_truncation_marker(line):
            # Checked after the marker prefixes above, so a context or added
            # line whose own text is `...` stays a source row. Reordering these
            # branches would render it as "diff truncated".
            rows.append(_Row("truncated", "", None))
        else:
            rows.append(_Row("note", line, None))
    return rows


def _emphasis_by_row(rows: list[_Row]) -> dict[int, list[_Range]]:
    """Return changed ranges for equal-length removed/added runs.

    A removed run is paired with the added run that immediately follows it, row
    by row in order, and only when the two are the same length — with no
    one-to-one correspondence there is nothing to diff a row against. Any other
    row kind between them (including a `note`, which is what a "no newline at
    end of file" marker parses to) breaks the adjacency and leaves the pair
    unemphasised.
    """
    runs = [
        (kind, [index for index, _ in group])
        for kind, group in groupby(enumerate(rows), key=lambda pair: pair[1].kind)
    ]
    ranges: dict[int, list[_Range]] = {}
    for (kind, old_indexes), (next_kind, new_indexes) in pairwise(runs):
        if (
            kind != "removed"
            or next_kind != "added"
            or len(old_indexes) != len(new_indexes)
        ):
            continue
        for old_index, new_index in zip(old_indexes, new_indexes, strict=True):
            old, new = _emphasis_ranges(rows[old_index].text, rows[new_index].text)
            if old:
                ranges[old_index] = old
            if new:
                ranges[new_index] = new
    return ranges


def _is_related(old_tokens: list[str], new_tokens: list[str]) -> bool:
    """Return whether two lines are similar enough for word emphasis."""
    old_words = [token for token in old_tokens if token.strip()]
    new_words = [token for token in new_tokens if token.strip()]
    if not old_words or not new_words:
        return False
    matcher = SequenceMatcher(a=old_words, b=new_words, autojunk=False)
    # `quick_ratio` is a cheap upper bound on `ratio`, so a failure there rules
    # the pair out without running the full match.
    return (
        matcher.quick_ratio() >= _SIMILARITY_FLOOR
        and matcher.ratio() >= _SIMILARITY_FLOOR
    )


def _merge_whitespace_gaps(text: str, ranges: list[_Range]) -> list[_Range]:
    """Return ranges with whitespace-only gaps between adjacent spans merged."""
    merged: list[_Range] = []
    for start, end in ranges:
        if merged and not text[merged[-1][1] : start].strip():
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _emphasis_ranges(old: str, new: str) -> tuple[list[_Range], list[_Range]]:
    """Return changed ranges within a related removed/added pair."""
    if not old or not new or max(len(old), len(new)) > _MAX_EMPHASIS_LEN:
        return [], []
    old_tokens = _TOKEN_RE.findall(old)
    new_tokens = _TOKEN_RE.findall(new)
    if not _is_related(old_tokens, new_tokens):
        return [], []
    matcher = SequenceMatcher(a=old_tokens, b=new_tokens, autojunk=False)
    old_offsets = [0, *accumulate(len(token) for token in old_tokens)]
    new_offsets = [0, *accumulate(len(token) for token in new_tokens)]
    old_ranges: list[_Range] = []
    new_ranges: list[_Range] = []
    has_shared_word = False
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            if any(token.strip() for token in old_tokens[i1:i2]):
                has_shared_word = True
            continue
        if i2 > i1:
            old_ranges.append((old_offsets[i1], old_offsets[i2]))
        if j2 > j1:
            new_ranges.append((new_offsets[j1], new_offsets[j2]))
    if not has_shared_word:
        return [], []
    return (
        _merge_whitespace_gaps(old, old_ranges),
        _merge_whitespace_gaps(new, new_ranges),
    )
