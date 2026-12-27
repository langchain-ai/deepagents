"""The container that holds the transcript rows."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from textual.containers import Container

from deepagents_code.tui.widgets._layout_once import lays_out_once

if TYPE_CHECKING:
    from textual.geometry import Size
    from textual.layout import DockArrangeResult, Layout
    from textual.widget import Widget

type _RowMark = tuple[Widget, int | None]
"""A displayed row and its layout-request count when it was last placed."""


@lays_out_once()
class MessageList(Container):
    """The `#messages` container, laid out with `layout: stream`.

    It grows with every update of a streaming reply, so it takes each new
    height without asking for a second layout (see `lays_out_once`).

    `layout: stream` keeps the placements of the rows above the first row that
    asked for layout. It reads the rows that asked from Textual's private
    `Screen._layout_widgets`, which can miss a row:

    - A request from inside a row records the row as a key of that mapping,
        but not as a changed row of this container.
    - A request reaches the screen as a message. A layout pass that runs
        before the message arrives does not know the row changed.
    - A row that was added, removed, shown, or hidden asks for nothing on
        behalf of the rows below it, which now sit at another offset.

    The layout then keeps the placement of the missed row, which stays at its
    old height or offset. The second layout that Textual ran after each size
    change usually replaced such a frame, because its requests name no row of
    this container and the layout then places every row. This container no
    longer asks for that pass, so `pre_layout` makes the layout place every
    row whenever it cannot show that the kept placements are current.

    Validated against Textual 8.2.8.
    """

    _placed: list[_RowMark] | None = None
    """Rows that the last arrangement placed, in order."""

    @override
    def arrange(self, size: Size, optimal: bool = False) -> DockArrangeResult:
        """Reuse the row placements computed to measure the transcript.

        `StreamLayout.get_content_height` arranges the rows at height zero.
        The compositor then asks for the same rows at the measured height.
        Transcript rows wrap to the width and grow with their content, so the
        height doesn't change their placement. Use the same cache key for both.

        Args:
            size: Available space for the rows.
            optimal: Whether to avoid expanding fractional units.

        Returns:
            The positions and sizes of the transcript rows.
        """
        if self.layout.name == "stream":
            size = size.with_height(0)
        return super().arrange(size, optimal=optimal)

    @override
    def pre_layout(self, layout: Layout) -> None:
        """Lay out every row unless the kept row placements are current.

        Emptying the recorded set of changed rows makes the layout place every
        row, as it does when no row of this container is recorded. Without the
        private mapping the method changes nothing.

        Args:
            layout: The layout about to arrange the rows.
        """
        super().pre_layout(layout)
        rows: list[_RowMark] = [
            (row, getattr(row, "_layout_updates", None))
            for row in self._nodes
            if row.display
        ]
        pending = getattr(self.screen, "_layout_widgets", None)
        changed = pending.get(self) if isinstance(pending, dict) else None
        if changed and not _placements_current(rows, self._placed, changed):
            changed.clear()
        self._placed = rows


def _placements_current(
    rows: list[_RowMark], placed: list[_RowMark] | None, changed: set[Widget]
) -> bool:
    """Whether the layout may keep the placements of rows it was not asked about.

    Args:
        rows: The displayed rows now, each with its layout-request count.
        placed: The same for the last arrangement.
        changed: Rows that the screen recorded as asking for layout.

    Returns:
        `True` when the previously placed rows still form a prefix and every
            old row outside `changed` has asked for no layout since it was placed.
    """
    if placed is None or len(rows) < len(placed):
        return False
    # Rows appended after the last placement cannot move the rows above them.
    for (row, count), (old_row, old_count) in zip(rows, placed, strict=False):
        if row is not old_row:
            return False
        if row not in changed and (count is None or count != old_count):
            return False
    return True
