"""The `FinalMarkdown` widget."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from textual.dom import DOMNode
from textual.geometry import Offset, Region
from textual.selection import Selection
from textual.widget import Widget

from deepagents_code.tui.widgets._layout_once import lays_out_once
from deepagents_code.tui.widgets._links import (
    open_checked_url_async,
    update_link_tooltip,
)
from deepagents_code.tui.widgets.final_markdown._layout import Theme, layout
from deepagents_code.tui.widgets.final_markdown._parse import parse
from deepagents_code.tui.widgets.final_markdown._stream import (
    StreamLayout,
    StreamSource,
    keep_same_rows,
)
from deepagents_code.tui.widgets.final_markdown._visual import (
    MarkdownVisual,
    RowStrips,
)

if TYPE_CHECKING:
    from rich.style import Style
    from textual.css.styles import RenderStyles
    from textual.geometry import Size
    from textual.strip import Strip
    from textual.visual import Visual

    from deepagents_code.tui.widgets.final_markdown._parse import Node
    from deepagents_code.tui.widgets.final_markdown._rows import Row

_LAYOUT_CACHE_SIZE = 4
"""Widths kept in the layout cache."""


class _MarkdownComponent(DOMNode):
    """Match a component selector as a child of the reply without mounting it."""

    def __init__(self, reply: FinalMarkdown, name: str) -> None:
        super().__init__(classes=name)
        self.reply = reply

    @property
    def css_path_nodes(self) -> list[DOMNode]:
        """The reply's CSS ancestors followed by this component."""
        return [*self.reply.css_path_nodes, self]


@lays_out_once()
class FinalMarkdown(Widget):
    """A markdown reply drawn as one widget, while it streams and after.

    Looks like Textual's `Markdown` (validated against Textual 8.2.8) but
    holds no child widgets. Long fence lines fold instead of scrolling.

    `append` adds streamed text. `update` sets the whole source, which also
    ends a stream.
    """

    _MARKDOWN_COMPONENTS: ClassVar[set[str]] = {
        "em",
        "strong",
        "s",
        "code_inline",
        "markdown--h1",
        "markdown--h2",
        "markdown--h3",
        "markdown--h4",
        "markdown--h5",
        "markdown--h6",
        "markdown--hr",
        "markdown--bullet",
        "markdown--table-header",
        "markdown--table-keyline",
    }
    """Inline classes match `MarkdownBlock`; block classes mirror block CSS."""

    DEFAULT_CSS = """
    FinalMarkdown {
        width: 1fr;
        height: auto;
        color: $foreground;
        &:dark > .code_inline {
            background: $warning 10%;
            color: $text-warning 95%;
        }
        &:light > .code_inline {
            background: $error 5%;
            color: $text-error 95%;
        }
        &:ansi > .code_inline { background: ansi_default; }
        & > .em { text-style: italic; }
        & > .strong { text-style: bold; }
        & > .s { text-style: strike; }
        & > .markdown--h1 {
            color: $markdown-h1-color;
            background: $markdown-h1-background;
            text-style: $markdown-h1-text-style;
        }
        & > .markdown--h2 {
            color: $markdown-h2-color;
            background: $markdown-h2-background;
            text-style: $markdown-h2-text-style;
        }
        & > .markdown--h3 {
            color: $markdown-h3-color;
            background: $markdown-h3-background;
            text-style: $markdown-h3-text-style;
        }
        & > .markdown--h4 {
            color: $markdown-h4-color;
            background: $markdown-h4-background;
            text-style: $markdown-h4-text-style;
        }
        & > .markdown--h5 {
            color: $markdown-h5-color;
            background: $markdown-h5-background;
            text-style: $markdown-h5-text-style;
        }
        & > .markdown--h6 {
            color: $markdown-h6-color;
            background: $markdown-h6-background;
            text-style: $markdown-h6-text-style;
        }
        & > .markdown--hr { color: $secondary; }
        & > .markdown--bullet { color: $text-primary; }
        &:light > .markdown--bullet { color: $text-secondary; }
        & > .markdown--table-header { color: $primary; }
        & > .markdown--table-keyline { color: $foreground 20%; }
    }
    """

    def __init__(
        self,
        source: str = "",
        *,
        id: str | None = None,  # noqa: A002  # Textual widget convention
        classes: str | None = None,
        literal_html: bool = False,
    ) -> None:
        """Create the widget.

        Args:
            source: Markdown source of the finished reply.
            id: The widget id.
            classes: Space-separated CSS classes.
            literal_html: Show tag-like text instead of dropping raw HTML.
        """
        super().__init__(id=id, classes=classes)
        self._source = source
        self._literal_html = literal_html
        self._blocks_cache: list[Node] | None = None
        self._layouts: dict[int, list[Row] | int] = {}
        """Rows or, after a palette change, just their height, by width."""
        self._md_theme: Theme | None = None
        self._stream: StreamSource | None = None
        self._stream_layouts: dict[int, StreamLayout] = {}
        self._strips = RowStrips(self, self.rows_for)
        self._used_component_styles = False

    @property
    def source(self) -> str:
        """The markdown source."""
        return self._source

    def update(self, source: str) -> None:
        """Replace the markdown source, which also ends a stream.

        The whole source is parsed again. Rows that come out the same are
        not drawn again, so the end of a stream repaints only what the full
        parse corrects.

        Args:
            source: New markdown source.
        """
        if source == self._source and self._stream is None:
            return
        width = self.size.width
        old = self._rows_on_screen(width)
        self._source = source
        self._reset()
        if old is None:
            self.refresh(layout=True)
            return
        rows = self.rows_for(width)
        self._refresh_rows(len(old), len(rows), keep_same_rows(old, rows))

    def append(self, text: str) -> None:
        """Add streamed text to the end of the source.

        Only the last top-level block is parsed and laid out again, and only
        the rows that changed are drawn again. Call `update` with the whole
        source when the stream ends.

        If the append raises, the source stays as it was, so the caller can
        append the same text again.

        Args:
            text: Markdown text that continues the source.
        """
        if not text:
            return
        try:
            self._append(text)
        except Exception:
            # The stream may hold half of the change. Drop it, so the rows
            # come from the source again, which did not change.
            self._reset()
            self.refresh(layout=True)
            raise

    def _append(self, text: str) -> None:
        """Parse and lay out `text` in the stream, then take its source."""
        stream = self._stream
        if stream is None:
            text = self._source + text
            self._reset()
            stream = self._stream = StreamSource(literal_html=self._literal_html)
        stream.append(text)
        entry = self._stream_layouts.get(self.size.width)
        if entry is None:
            self.refresh(layout=True)
        else:
            before = len(entry.rows)
            rows = entry.update(stream)
            self._refresh_rows(before, len(rows), entry.first_changed)
        self._source = stream.text

    def _reset(self) -> None:
        """Drop what was parsed and laid out from the source."""
        self._stream = None
        self._stream_layouts.clear()
        self._blocks_cache = None
        self._layouts.clear()

    def _rows_on_screen(self, width: int) -> list[Row] | None:
        """Return the rows laid out at `width`, or `None` if there are none."""
        if self._stream is None:
            rows = self._layouts.get(width)
            return rows if isinstance(rows, list) else None
        entry = self._stream_layouts.get(width)
        return None if entry is None else entry.rows

    def _refresh_rows(self, before: int, after: int, first: int) -> None:
        """Repaint the rows from `first` on, with a layout if the height changed.

        Args:
            before: Number of rows before the change.
            after: Number of rows now.
            first: Index of the first row that changed.
        """
        if before != after:
            self.refresh(layout=True)
        elif first < after:
            self.refresh(Region(0, first, self.size.width, after - first))

    def render(self) -> Visual:
        """Return a visual that lays out rows at the width it renders at.

        Returns:
            The reply's visual.
        """
        return MarkdownVisual(self, self.rows_for)

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Measure unchanged geometry without rebuilding stale themed rows.

        Args:
            container: Size of the parent widget.
            viewport: Size of the viewport.
            width: Available width in cells.

        Returns:
            The number of rows the reply takes at `width`.
        """
        cached = self._layouts.get(width)
        if width and isinstance(cached, int):
            return cached
        return super().get_content_height(container, viewport, width)

    def rows_for(self, width: int) -> list[Row]:
        """Return the reply's rows at `width`, cached per width.

        Args:
            width: Width in cells.

        Returns:
            The laid-out rows.
        """
        if self._stream is not None:
            entry = self._stream_layouts.get(width)
            if entry is None:
                if len(self._stream_layouts) >= _LAYOUT_CACHE_SIZE:
                    self._stream_layouts.clear()
                entry = StreamLayout(width, self._current_theme())
                self._stream_layouts[width] = entry
            return entry.update(self._stream)
        rows = self._layouts.get(width)
        if not isinstance(rows, list):
            if self._blocks_cache is None:
                self._blocks_cache = parse(
                    self._source, literal_html=self._literal_html
                )
            if rows is None and len(self._layouts) >= _LAYOUT_CACHE_SIZE:
                self._layouts.clear()
            rows = layout(self._blocks_cache, max(width, 1), self._current_theme())
            self._layouts[width] = rows
        return rows

    def render_line(self, y: int) -> Strip:
        """Draw one row, so a tall reply costs only the rows on screen.

        Args:
            y: Row index.

        Returns:
            The row's strip, `size.width` cells wide.
        """
        return self._strips.line(y)

    def _current_theme(self) -> Theme:
        if self._md_theme is None:
            # Read borders at render time: ASCII mode patches this table.
            from textual._border import BORDER_CHARS  # noqa: PLC2701

            self._md_theme = Theme(
                ansi=self.app.native_ansi_color,
                dark=self.app.current_theme.dark,
                quote_bar=BORDER_CHARS["outer"][1][0],
                rule=BORDER_CHARS["solid"][2][1],
            )
        return self._md_theme

    def get_component_styles(self, *names: str) -> RenderStyles:
        """Resolve Markdown styles only when a row uses them.

        Textual normally applies every `COMPONENT_CLASSES` selector to every
        reply on each theme change. `get_visual_style` caches the result of
        this lookup until the next style update.

        Args:
            names: Component classes in order of precedence.

        Returns:
            The combined styles for the requested components.
        """
        styles = super().get_component_styles()
        for name in names:
            if name in self._MARKDOWN_COMPONENTS:
                component = _MarkdownComponent(self, name)
                self.app.stylesheet.apply(component)
                self._used_component_styles = True
                resolved = component.styles
            else:
                resolved = super().get_component_styles(name)
            styles.base.merge(resolved.base)
            styles.inline.merge(resolved.inline)
        return styles

    def notify_style_update(self) -> None:
        """Invalidate strips and keep heights when the theme only changes colors."""
        super().notify_style_update()
        self._strips.clear()
        # A component color can change even if the reply's foreground didn't.
        if self._used_component_styles:
            self._used_component_styles = False
            self.refresh()
        if self._md_theme is None or not self.is_attached:
            return
        app = self.app
        current = (app.native_ansi_color, app.current_theme.dark)
        if (self._md_theme.ansi, self._md_theme.dark) == current:
            return
        if self._md_theme.ansi != current[0] or self._stream is not None:
            self._md_theme = None
            self._layouts.clear()
            self._stream_layouts.clear()
            self.refresh(layout=True)
        else:
            # ANSI changes fence padding and margins; light/dark alone only
            # changes colors. Rebuild these rows only when they are needed.
            self._md_theme = replace(self._md_theme, dark=current[1])
            self._layouts = {
                width: len(rows) if isinstance(rows, list) else rows
                for width, rows in self._layouts.items()
            }
            self.refresh()

    @property
    def selectable_text(self) -> str:
        """Text that selection offsets index into, one line per row."""
        return "\n".join(row.text for row in self.rows_for(self.size.width))

    def expand_block_selection(self, selection: Selection) -> Selection:
        """Snap the range to the surrounding paragraphs or fenced blocks.

        Returns:
            A range covering the full blocks at both endpoints.
        """
        rows = self.rows_for(self.size.width)
        if not rows:
            return selection
        start, end = selection
        if start is not None:
            first = min(start.y, len(rows) - 1)
            while first > 0 and rows[first].continues_block:
                first -= 1
            start = Offset(0, first)
        if end is not None:
            last = min(end.y, len(rows) - 1)
            while last + 1 < len(rows) and rows[last + 1].continues_block:
                last += 1
            end = Offset(len(rows[last].text), last)
        return Selection(start, end)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Copy the selected text as the reply reads, not as it wraps.

        Soft-wrapped lines rejoin with a space, folded code lines with
        nothing. Indents, padding, and repeated blank lines drop out.

        Args:
            selection: The selected range.

        Returns:
            The copied text and the separator after it.
        """
        pieces: list[str] = []
        blank = True
        rows = self.rows_for(self.size.width)
        for y, row in enumerate(rows):
            span = selection.get_span(y)
            if span is None or row.joiner is None:
                continue
            if row.margin:
                if not blank:
                    pieces.append("\n")
                blank = True
                continue
            start, end = span
            text = row.text[start : None if end == -1 else end]
            next_joiner = rows[y + 1].joiner if y + 1 < len(rows) else None
            if next_joiner is None or next_joiner:
                text = text.rstrip()
            pieces.append((row.joiner if pieces else "") + text)
            blank = False
        return "".join(pieces).rstrip("\n"), "\n"

    def watch_hover_style(
        self, previous_hover_style: Style, hover_style: Style
    ) -> None:
        """Preview the destination of the link under the pointer."""
        super().watch_hover_style(previous_hover_style, hover_style)
        update_link_tooltip(self, hover_style)

    async def action_link(self, href: str) -> None:
        """Open a clicked link with the shared URL safety check.

        Args:
            href: The original link target, with URL encoding preserved.
        """
        await open_checked_url_async(href, app=self.app, notify_on_success=True)
