"""Draw the rows of a reply as strips."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.segment import Segment
from textual.strip import Strip
from textual.style import Style
from textual.visual import Visual

from deepagents_code.tui.widgets.final_markdown._rows import pad

if TYPE_CHECKING:
    from collections.abc import Callable

    from rich.style import Style as RichStyle
    from textual.content import Content
    from textual.css.styles import RulesMap
    from textual.visual import RenderOptions
    from textual.widget import Widget

    from deepagents_code.tui.widgets.final_markdown._rows import Row


class MarkdownVisual(Visual):
    """A `Visual` that lays out the reply for whatever width it is given.

    Textual measures the height at a new width before it resizes the widget,
    so measuring here, rather than in `render`, never reports the height of a
    stale width.
    """

    def __init__(
        self, widget: Widget, rows_for: Callable[[int], list[Row]], first: int = 0
    ) -> None:
        """Create the visual.

        Args:
            widget: The widget that shows the reply.
            rows_for: Returns the reply's rows at a width.
            first: Index of the first row that `render_strips` renders.
        """
        self._widget = widget
        self._rows_for = rows_for
        self._first = first

    def get_optimal_width(self, rules: RulesMap, container_width: int) -> int:  # noqa: ARG002, PLR6301  # Visual protocol
        """Fill the container, like a `Markdown` block.

        Returns:
            The container width.
        """
        return container_width

    def get_height(self, rules: RulesMap, width: int) -> int:  # noqa: ARG002  # Visual protocol
        """Measure the reply at `width`.

        Returns:
            The number of rows the reply takes at `width`.
        """
        return len(self._rows_for(width))

    def render_strips(
        self, width: int, height: int | None, style: Style, options: RenderOptions
    ) -> list[Strip]:
        """Render up to `height` rows laid out at `width`, from the first row on.

        Returns:
            One strip per row.
        """
        rows = self._rows_for(width)
        first = self._first
        last = len(rows) if height is None else min(first + height, len(rows))
        link_style = self._widget.link_style
        return [
            _strip(rows[y], y, width, style, options, link_style)
            for y in range(first, last)
        ]


def _strip(
    row: Row,
    y: int,
    width: int,
    style: Style,
    options: RenderOptions,
    link_style: RichStyle,
) -> Strip:
    """Render one row, tagging selectable text with its selection offset.

    Links take `link_style` here. Textual styles links after it renders a
    visual, but not while a selection is dragged, and only a private flag
    tells which. Styling them here gives one strip for both states, so a
    strip that `RowStrips` keeps cannot go stale.

    Returns:
        The row's strip, filled to `width`.
    """
    selection, selection_style = options.selection, options.selection_style
    span = selection.get_span(y) if selection is not None else None
    segments: list[Segment] = []
    x = 0
    for part, selectable in pad(row, width):
        if selectable is None:
            segments.append(_fill_segment(part, style, options))
            continue
        content = part
        if selectable and span is not None and selection_style is not None:
            start, end = span
            end = x + len(part.plain) if end == -1 else end
            content = part.stylize(selection_style, max(start - x, 0), max(end - x, 0))
        for text, text_style in content.render(
            style, end="", parse_style=options.get_style
        ):
            combined = style + text_style
            if selectable:
                rich_style = combined.rich_style_with_offset(x, y)
                x += len(text)
            else:
                rich_style = combined.rich_style
            if "@click" in combined.meta:
                rich_style += link_style
            segments.append(Segment(text, rich_style))
    return Strip(segments).crop(0, width)


def _fill_segment(fill: Content, style: Style, options: RenderOptions) -> Segment:
    """Render blank fill with only the backgrounds of its styles.

    A block's background spans the full width in Textual, but its text style
    (an underlined heading, say) applies only to its text.

    Returns:
        A segment of spaces.
    """
    for span in fill.spans:
        background = options.get_style(span.style).background
        if background is not None:
            style += Style(background=background)
    return Segment(fill.plain, style.rich_style)


class RowStrips:
    """Draws the rows of a reply one at a time, and keeps their strips.

    `Widget.render_line` draws every row of a widget when any row is dirty,
    and Textual drops its own line cache when a widget changes height. A
    streaming reply does both on most appends. This draws only the rows that
    Textual asks for, and keeps the strip of each row for as long as the row
    object, the width, and the base style stay the same.
    """

    def __init__(self, widget: Widget, rows_for: Callable[[int], list[Row]]) -> None:
        """Create the strips of a widget.

        Args:
            widget: The widget that shows the reply.
            rows_for: Returns the reply's rows at a width.
        """
        self._widget = widget
        self._rows_for = rows_for
        self._strips: dict[int, tuple[Row, Strip]] = {}
        """Strip of each drawn row by index, with the row it was drawn from."""
        self._key: tuple[int, Style] | None = None
        """Width and base style that the kept strips were drawn with."""

    def clear(self) -> None:
        """Drop the kept strips, for a change to the styles they were drawn with."""
        self._strips.clear()

    def line(self, y: int) -> Strip:
        """Draw row `y`, or return the strip it was last drawn with.

        Returns:
            The row's strip, as wide as the widget.
        """
        widget = self._widget
        width = widget.size.width
        style = widget.visual_style
        rows = self._rows_for(width)
        if y >= len(rows):
            return Strip.blank(width, style.rich_style)
        if (width, style) != self._key:
            self._key = (width, style)
            self._strips.clear()
        row = rows[y]
        selection = widget.text_selection
        # A row outside the selection draws the same with or without it.
        keep = selection is None or selection.get_span(y) is None
        kept = self._strips.get(y) if keep else None
        if kept is not None and kept[0] is row:
            return kept[1]
        visual = MarkdownVisual(widget, self._rows_for, y)
        strip = Visual.to_strips(widget, visual, width, 1, style)[0]
        if keep:
            self._strips[y] = (row, strip)
        return strip
