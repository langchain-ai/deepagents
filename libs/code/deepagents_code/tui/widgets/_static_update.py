"""Cheap `Static` updates for animation and streaming hot paths."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from textual.content import Content
from textual.widgets import Static

if TYPE_CHECKING:
    from textual.geometry import Size
    from textual.visual import VisualType


def update_in_place(widget: Static, content: str | Content) -> None:
    """Update a `Static`, and relayout only when the content width changes.

    `Static.update` relayouts the whole screen by default. That reflows every
    mounted transcript widget, so a 10 Hz spinner gets slower as the
    transcript grows. A spinner tick swaps one glyph at the same cell width,
    so a repaint is sufficient. A width change (for example, the elapsed time
    grows from `(59s)` to `(1m 0s)`) still relayouts, so `width: auto`
    widgets resize and wrapped lines reflow.

    Args:
        widget: Widget to update.
        content: New content. Plain strings are compared as unstyled text.
    """
    current = widget.content
    old = Content(current) if isinstance(current, str) else current
    if not isinstance(old, Content):
        widget.update(content)
        return
    new = Content(content) if isinstance(content, str) else content
    if new.is_same(old):
        return
    widget.update(content, layout=new.cell_length != old.cell_length)


class MeasuredStatic(Static):
    """A `Static` whose `update` relayouts only when the content height changes.

    Streamed text grows on every flush, but most flushes extend the last
    wrapped line and leave the height as it is. `Static.update` relayouts the
    whole screen each time. A repaint is sufficient when the height is the
    same.

    Textual keeps the sizes that it measured for a widget until the widget
    asks for a layout. So `update` skips the layout only when each of those
    sizes stays correct for the new content:

    - Textual measured the content at one width only, and the new content has
      the same height at that width. After a terminal resize Textual can also
      keep a size for the old width, and a skipped layout leaves it stale.
    - Textual did not ask for the content width, which changes with the text.

    In all other cases, which include an unknown size before the first layout,
    `update` asks for the layout as `Static.update` does.

    A skipped layout does not correct other widgets. `layout: stream` can
    leave a stale height on a row, and the layout that `Static.update` asks
    for corrects it. The owner of such a row must check the row after each
    update.
    """

    def __init__(self, content: VisualType = "", **kwargs: Any) -> None:
        """Initialize the widget.

        Args:
            content: Initial content.
            **kwargs: Keyword arguments for `Static`.
        """
        super().__init__(content, **kwargs)
        self._forget_measurements()

    def _forget_measurements(self) -> None:
        """Drop the record, as Textual drops its sizes on a layout request."""
        # Width -> (container, viewport, height) of each measurement that
        # Textual can still keep.
        self._measured: dict[int, tuple[Size, Size, int]] = {}
        # Whether Textual also measured the width of the content.
        self._width_measured = False

    @override
    def get_content_width(self, container: Size, viewport: Size) -> int:
        """Return the content width, and record that the layout uses it."""
        self._width_measured = True
        return super().get_content_width(container, viewport)

    @override
    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Return the content height, and record the measurement."""
        height = super().get_content_height(container, viewport, width)
        self._measured[width] = (container, viewport, height)
        return height

    @override
    def update(self, content: VisualType = "", *, layout: bool = True) -> None:
        """Update the content, and relayout only when its height changes.

        Args:
            content: New content.
            layout: Set to `False` to repaint only, without a height check.
        """
        super().update(content, layout=False)
        if layout and not self._keeps_height():
            self._forget_measurements()
            self.refresh(layout=True)

    def _keeps_height(self) -> bool:
        """Return whether the sizes that Textual keeps fit the new content."""
        if self._width_measured or len(self._measured) != 1:
            return False
        ((width, (container, viewport, height)),) = self._measured.items()
        # The measurement of Textual itself, which this class does not record.
        return super().get_content_height(container, viewport, width) == height
