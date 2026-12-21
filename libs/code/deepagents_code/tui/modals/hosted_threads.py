"""Pick one of the person's threads in a hosting service, such as Robin.

The threads saved on this machine have their own selector. A hosted agent's
threads live in its service, which lists them, so this one only shows that list
and reports the choice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option

from deepagents_code import theme
from deepagents_code.config import get_glyphs, is_ascii_mode
from deepagents_code.tui.key_hints import modal_navigation_hint

if TYPE_CHECKING:
    from collections.abc import Sequence

    from textual.app import ComposeResult

    from deepagents_code.client.hosted_agent import HostedThreadEntry

_TITLE_WIDTH = 40
"""Width of the title column. A longer title is cut to it."""

_AROUND_THE_LIST = 12
"""Rows the modal spends on its border, title, filter and key hints."""

_FEWEST_ROWS = 3
"""Rows the list keeps however short the terminal is."""


class HostedThreadsScreen(ModalScreen[str | None]):
    """List a hosting service's threads and let the person pick one.

    Dismissal value: the chosen thread's ID as the service knows it, or `None`
    when the person closed the list.
    """

    CSS_PATH = "hosted_threads.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("down", "move(1)", "Next", show=False, priority=True),
        Binding("up", "move(-1)", "Previous", show=False, priority=True),
        Binding("tab", "move(1)", "Next", show=False, priority=True),
        Binding("shift+tab", "move(-1)", "Previous", show=False, priority=True),
    ]
    """Typing goes to the filter, so the keys that move the list are bound here."""

    def __init__(self, entries: Sequence[HostedThreadEntry], *, service: str) -> None:
        """Initialize the list.

        Args:
            entries: The service's threads, in the order to show them.
            service: Name of the service, shown in the title.
        """
        super().__init__()
        self._entries = tuple(entries)
        self._service = service

    def compose(self) -> ComposeResult:
        """Compose the modal.

        Yields:
            Title, then the filter and the threads, or a note that there are
                none, and key hints.
        """
        glyphs = get_glyphs()
        with Vertical():
            yield Static(f"{self._service} threads", classes="hosted-threads-title")
            if self._entries:
                yield Input(placeholder="Filter threads", id="hosted-threads-filter")
                yield OptionList(*self._options(""), id="hosted-threads-options")
                hint = (
                    f"{modal_navigation_hint(glyphs)} {glyphs.bullet} Enter open "
                    f"{glyphs.bullet} Esc cancel"
                )
            else:
                yield Static(
                    f"{self._service} lists no threads for you yet.",
                    classes="hosted-threads-empty",
                )
                hint = f"{glyphs.bullet} Esc close"
            yield Static(hint, classes="hosted-threads-help")

    def on_mount(self) -> None:
        """Start on the first thread, and apply the ASCII border when needed."""
        if is_ascii_mode():
            colors = theme.get_theme_colors(self)
            self.query_one(Vertical).styles.border = ("ascii", colors.primary)
        if self._entries:
            self.query_one(OptionList).highlighted = 0
            self.query_one(Input).focus()

    def on_resize(self) -> None:
        """Keep the list inside the modal, which a short terminal makes short."""
        if self._entries:
            room = self.size.height * 8 // 10 - _AROUND_THE_LIST
            self.query_one(OptionList).styles.max_height = max(_FEWEST_ROWS, room)

    def _options(self, query: str) -> list[Option]:
        """Build the rows for the threads a filter leaves.

        Args:
            query: What the person typed in the filter.

        Returns:
            One option per matching thread, named by its ID.
        """
        wanted = query.casefold().split()
        return [
            Option(_row(entry), id=entry.thread)
            for entry in self._entries
            if all(
                word in f"{entry.title} {entry.repository}".casefold()
                for word in wanted
            )
        ]

    def on_input_changed(self, event: Input.Changed) -> None:
        """Show only the threads that match what was typed."""
        threads = self.query_one(OptionList)
        threads.clear_options()
        threads.add_options(self._options(event.value))
        threads.highlighted = 0 if threads.option_count else None

    def on_input_submitted(self) -> None:
        """Open the highlighted thread."""
        threads = self.query_one(OptionList)
        if threads.highlighted is not None:
            self.dismiss(threads.get_option_at_index(threads.highlighted).id)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Open the thread that was clicked."""
        self.dismiss(event.option.id)

    def action_move(self, rows: int) -> None:
        """Move the highlight, staying in the filter."""
        if not self._entries:
            return
        threads = self.query_one(OptionList)
        if rows > 0:
            threads.action_cursor_down()
        else:
            threads.action_cursor_up()

    def action_move_up(self) -> None:
        """Move the highlight up, for the app's own Shift+Tab binding.

        The app binds Shift+Tab ahead of every screen, and hands it to a
        screen that has this action.
        """
        self.action_move(-1)

    def action_cancel(self) -> None:
        """Close without choosing."""
        self.dismiss(None)


def _row(entry: HostedThreadEntry) -> Content:
    """Render a thread as its title followed by what else is known about it.

    Args:
        entry: A thread of the service.

    Returns:
        One line. The title comes from the service, so nothing in it is read
            as markup.
    """
    from deepagents_code.sessions import format_relative_timestamp

    glyphs = get_glyphs()
    title = entry.title
    if len(title) > _TITLE_WIDTH:
        # The ellipsis is three characters wide without Unicode.
        title = title[: _TITLE_WIDTH - len(glyphs.ellipsis)].rstrip() + glyphs.ellipsis
    details = [
        entry.repository,
        format_relative_timestamp(entry.updated.isoformat()) if entry.updated else "",
        "working" if entry.working else "",
        "current" if entry.current else "",
    ]
    shown = f" {glyphs.bullet} ".join(detail for detail in details if detail)
    if not shown:
        return Content.styled(title, "bold" if entry.current else "")
    # Padding every title to one width lines the details up in a column.
    gap = " " * (_TITLE_WIDTH - len(title) + 2)
    return Content.assemble(
        (title, "bold" if entry.current else ""), gap, (shown, "dim")
    )
