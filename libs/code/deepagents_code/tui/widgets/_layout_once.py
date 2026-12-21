"""Lay out a growing transcript widget once per update.

After a layout pass, Textual reports each widget's new geometry through its
private `Widget._size_updated`. That method assigns the `virtual_size`
reactive, which is declared `layout=True`. A widget whose size changed in the
pass therefore asks for another layout from inside the first one. The second
pass moves nothing, but it lays out and repaints the same widgets again.

A streaming reply grows about ten times a second, so each update cost two
layouts and two repaints of the transcript. `lays_out_once` makes a widget
class take the new geometry the way Textual's own scroll path does
(`layout=False`): every size is stored and the scrollbars are updated, but no
second layout is requested.

The second pass matters only when the first one read a size that it was about
to replace. In the transcript that is the scroll container, whose height
places the bottom anchor. `unless_resized=True` keeps the second pass for an
update that changes the widget's own box.

Validated against Textual 8.2.8. A `virtual_size` stored this way does not
call watchers, so do not decorate a widget whose `virtual_size` is watched.
"""

from __future__ import annotations

import logging
from inspect import signature
from typing import TYPE_CHECKING

from textual import __version__ as _textual_version
from textual.widget import Widget

if TYPE_CHECKING:
    from collections.abc import Callable

    from textual.geometry import Size

logger = logging.getLogger(__name__)

_SIZE_UPDATED_PARAMETERS = ("self", "size", "virtual_size", "container_size", "layout")
"""Parameters of `Widget._size_updated` in the Textual this was validated on."""


def _accepts_layout_flag(widget_class: type[Widget]) -> bool:
    """Whether `widget_class` reports geometry through the validated method.

    Args:
        widget_class: Class whose `_size_updated` would be wrapped.

    Returns:
        `True` when the method takes the parameters the wrapper passes.
    """
    try:
        parameters = tuple(signature(widget_class._size_updated).parameters)
    except AttributeError, TypeError, ValueError:
        return False
    return parameters == _SIZE_UPDATED_PARAMETERS


def lays_out_once[WidgetT: Widget](
    *, unless_resized: bool = False
) -> Callable[[type[WidgetT]], type[WidgetT]]:
    """Stop a widget class from requesting a second layout when it grows.

    Deliberately shadows Textual's private `Widget._size_updated`. The class
    is returned unchanged, with stock behavior, when that method no longer has
    the validated parameters.

    Args:
        unless_resized: Keep the second layout when the update changes the
            widget's own size or content box. Set it for a scroll container,
            whose first pass anchors its content against the old height.

    Returns:
        A class decorator.
    """

    def decorate(widget_class: type[WidgetT]) -> type[WidgetT]:
        if not _accepts_layout_flag(widget_class):
            logger.warning(
                "Single layout pass skipped for %s (textual %s): "
                "`Widget._size_updated` does not have the expected parameters",
                widget_class.__name__,
                _textual_version,
            )
            return widget_class
        stock = widget_class._size_updated

        def _size_updated(
            self: WidgetT,
            size: Size,
            virtual_size: Size,
            container_size: Size,
            layout: bool = True,
        ) -> bool:
            resized = size != self.outer_size or container_size != self.container_size
            return stock(
                self,
                size,
                virtual_size,
                container_size,
                layout=layout and unless_resized and resized,
            )

        widget_class._size_updated = _size_updated  # ty: ignore[invalid-assignment]
        return widget_class

    return decorate
