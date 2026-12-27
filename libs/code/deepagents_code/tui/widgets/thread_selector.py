"""Interactive thread selector screen for `/threads` command."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, cast

from rich.cells import cell_len
from rich.text import Text
from textual.binding import Binding, BindingType
from textual.color import Color as TColor
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.fuzzy import Matcher
from textual.message import Message
from textual.screen import ModalScreen
from textual.style import Style as TStyle
from textual.widgets import Checkbox, Input, Select, Static

# Specialize focused Select overlay key handling; no public re-export available.
from textual.widgets._select import (  # noqa: PLC2701
    NoSelection,
    Option,
    SelectCurrent,
    SelectOverlay,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from textual.app import ComposeResult
    from textual.events import Click, Key, MouseMove
    from textual.worker import Worker

    from deepagents_code.sessions import ThreadInfo

from deepagents_code import theme
from deepagents_code.config import (
    build_langsmith_thread_url,
    get_glyphs,
    is_ascii_mode,
)
from deepagents_code.tui.widgets._links import open_style_link

logger = logging.getLogger(__name__)

_URL_FETCH_TIMEOUT = 2.0
"""Seconds to wait for LangSmith thread-URL resolution before giving up."""

_LOAD_MORE_DETAILS_TIMEOUT = 5.0
"""Seconds a "Load more" batch waits for row details before it renders.

Rendering first would show "Loading" cells that fill in a moment later, which
reads as a flicker. A slower load renders anyway and fills in afterwards.
"""

_column_widths_cache: (
    tuple[
        tuple[tuple[str, str | None, str | None], ...],
        frozenset[str],  # visible column keys
        bool,  # relative_time
        dict[str, int | None],  # computed widths
    ]
    | None
) = None
"""Module-level cache so repeated `/threads` opens skip column-width computation
when the inputs (thread data + config) haven't changed."""

_COL_TID = 10
_COL_AGENT = 12
_COL_MSGS = 8
_COL_BRANCH = 16
_COL_TIMESTAMP = None
_MAX_SEARCH_TEXT_LEN = 200
_COL_PROMPT = None
_AUTO_WIDTH_COLUMNS = {"agent_name", "created_at", "updated_at", "cwd"}
_COLUMN_ORDER = (
    "thread_id",
    "thread_name",
    "agent_name",
    "messages",
    "created_at",
    "updated_at",
    "git_branch",
    "cwd",
    "initial_prompt",
)
_COLUMN_WIDTHS: dict[str, int | None] = {
    "thread_id": _COL_TID,
    "thread_name": None,
    "agent_name": _COL_AGENT,
    "messages": _COL_MSGS,
    "created_at": _COL_TIMESTAMP,
    "updated_at": _COL_TIMESTAMP,
    "git_branch": _COL_BRANCH,
    "cwd": None,
    "initial_prompt": _COL_PROMPT,
}
_COLUMN_LABELS = {
    "thread_id": "Thread ID",
    "thread_name": "Name",
    "agent_name": "Agent",
    "messages": "# msg",
    "created_at": "Created",
    "updated_at": "Updated",
    "git_branch": "Branch",
    "cwd": "Location",
    "initial_prompt": "Prompt",
}
_COLUMN_TOGGLE_LABELS = {
    "thread_id": "Thread ID",
    "thread_name": "Name",
    "agent_name": "Agent Name",
    "messages": "# Messages",
    "created_at": "Created At",
    "updated_at": "Updated At",
    "git_branch": "Git Branch",
    "cwd": "Working Directory",
    "initial_prompt": "Initial Prompt",
}
# Reserved for future right-aligned columns (e.g., message counts).
_RIGHT_ALIGNED_COLUMNS: set[str] = set()
_SWITCH_ID_PREFIX = "thread-column-"
_RELATIVE_TIME_SWITCH_ID = "thread-relative-time"
_SCOPE_SELECT_ID = "thread-scope-select"
_SCOPE_VALUE_CWD = "cwd"
_SCOPE_VALUE_ALL = "all"
_SORT_SELECT_ID = "thread-sort-select"
_SORT_VALUE_CREATED = "created_at"
_SORT_VALUE_UPDATED = "updated_at"
_AGENT_SELECT_ID = "thread-agent-select"
_AGENT_VALUE_ALL = "__all__"
_AGENT_VALUE_LOADING = "__loading__"
# Label shown in the agent dropdown while the disk load is still pending and no
# agent names are known yet. The options list is derived from visible threads
# (plus the configured `/agents` list), so before the load completes it would
# otherwise show only the "All agents" sentinel; "Loading..." signals that more
# options may appear. Uses a distinct transient value so the final "All agents"
# label refreshes when the completed load swaps in the real sentinel. Matches
# the "Loading threads..." empty-state copy.
_AGENT_LABEL_LOADING = "Loading..."
# Display label and filter key for threads with no stored `agent_name`. Shared
# between the Agent column renderer, the agent dropdown options, and the filter
# predicate so all three read identically. The parentheses distinguish the
# synthetic "missing agent" bucket from an agent literally named "unknown".
_UNKNOWN_AGENT_LABEL = "(unknown)"
_OPTION_SELECT_IDS = (_SCOPE_SELECT_ID, _SORT_SELECT_ID, _AGENT_SELECT_ID)
_CONTROLS_SCROLL_ID = "thread-controls-scroll"
_CONTROLS_OVERFLOW_ID = "thread-controls-overflow"
_CELL_PADDING_RIGHT = 1


class _Sentinel:
    """Type for module-level singleton sentinels."""


_CWD_DEFAULT = _Sentinel()
"""Sentinel for the default `filter_cwd` constructor arg.

Distinguishes "caller did not specify" (use the current working directory) from
an explicit `None` (start with no cwd filter)."""


@dataclass(frozen=True, slots=True)
class _WindowSnapshot:
    """Picker state that `_apply_window` replaces, kept to undo a failed render."""

    threads: list[ThreadInfo]
    filtered_threads: list[ThreadInfo]
    selected_index: int
    has_more: bool
    loaded_limit: int
    disk_load_complete: bool


def _error_detail(exc: Exception) -> str:
    """Return an exception's message, or its type name when the message is empty."""
    return str(exc) or type(exc).__name__


def _safe_cwd_string() -> str | None:
    """Return `str(Path.cwd())` or `None` if the working directory is unreadable.

    `Path.cwd()` raises `OSError` (typically `FileNotFoundError`) when the
    process's working directory has been deleted or is otherwise inaccessible.
    Treating that as "no cwd filter" matches the storage convention used by
    `build_run_metadata` and lets the picker degrade to "All directories"
    instead of crashing the Textual event loop.
    """
    try:
        return str(Path.cwd())
    except OSError:
        logger.warning(
            "Could not determine working directory for thread picker; "
            "falling back to All directories",
            exc_info=True,
        )
        return None


class ThreadSource:
    """Where the thread selector's rows come from.

    This one reads the threads saved on this machine, which is what the
    selector lists unless it is handed another source. A subclass lists the
    threads kept somewhere else in the same selector, by answering the same
    questions about them and saying which of the selector's controls apply.
    """

    name: str = ""
    """What to call the threads in the title, such as the service that keeps
    them. Empty for the threads saved on this machine."""

    scopes_to_cwd: bool = True
    """Whether the threads can be narrowed to the ones used in a directory."""

    deletes: bool = True
    """Whether a thread can be deleted from the selector."""

    columns: frozenset[str] = frozenset(_COLUMN_ORDER)
    """The columns the source has values for. The others are not offered, and
    neither is the agent filter without `agent_name`."""

    column_labels: Mapping[str, str] = MappingProxyType({})
    """What the source calls a column, where the usual name would mislead."""

    starts_with: frozenset[str] = frozenset()
    """Columns the list opens with whatever is saved, because the source's
    threads are hard to tell apart without them. Hiding one lasts for as long
    as the list is open: the saved choice is about this machine's threads."""

    async def fetch(  # noqa: PLR6301 - a subclass answers from its own state
        self, limit: int, *, sort_by: str, cwd: str | None
    ) -> list[ThreadInfo]:
        """List the newest threads.

        Args:
            limit: The most threads to return.
            sort_by: `"updated"` or `"created"`, newest first.
            cwd: Only threads last used in this directory, when given.

        Returns:
            Up to `limit` threads in that order.
        """
        from deepagents_code.sessions import list_threads

        return await list_threads(
            limit=limit,
            include_message_count=False,
            sort_by=sort_by,
            cwd=cwd,
        )

    def forget_listing(self) -> None:
        """Drop a listing kept from an earlier fetch, so the next one asks anew.

        Called when the person asks for the list again. The threads saved on
        this machine are read on every fetch, so there is nothing to drop.
        """

    def apply_known_details(self, threads: list[ThreadInfo]) -> None:  # noqa: PLR6301 - a subclass answers from its own state
        """Fill in the message counts and first prompts already at hand.

        Args:
            threads: Rows to fill in place, without waiting on anything.
        """
        from deepagents_code.sessions import (
            apply_cached_thread_initial_prompts,
            apply_cached_thread_message_counts,
        )

        apply_cached_thread_message_counts(threads)
        apply_cached_thread_initial_prompts(threads)

    async def load_details(  # noqa: PLR6301 - a subclass answers from its own state
        self, threads: list[ThreadInfo], *, message_counts: bool, initial_prompts: bool
    ) -> None:
        """Look up the message counts and first prompts still missing.

        Args:
            threads: Rows to fill in place.
            message_counts: Whether a shown column needs message counts.
            initial_prompts: Whether a shown column needs first prompts.
        """
        from deepagents_code.sessions import populate_thread_checkpoint_details

        await populate_thread_checkpoint_details(
            threads,
            include_message_count=message_counts,
            include_initial_prompt=initial_prompts,
        )

    async def agent_names(self) -> list[str]:  # noqa: PLR6301 - a subclass answers from its own state
        """Name the agents whose threads can be filtered for.

        Returns:
            The configured agents, including ones with no threads yet.
        """
        from deepagents_code.agent import get_available_agent_names

        return await asyncio.to_thread(get_available_agent_names)

    async def thread_url(self, thread_id: str) -> str | None:  # noqa: PLR6301 - a subclass answers from its own state
        """Find the page that shows a thread, for the title to link to.

        Args:
            thread_id: The thread.

        Returns:
            The page's URL, or `None` when the thread has none.
        """
        return await asyncio.to_thread(build_langsmith_thread_url, thread_id)

    async def delete(self, thread_id: str) -> None:  # noqa: PLR6301 - a subclass answers from its own state
        """Delete a thread for good.

        Args:
            thread_id: The thread.
        """
        from deepagents_code.sessions import delete_thread

        await delete_thread(thread_id)


_FormatFns = tuple[
    "Callable[[str | None], str]",  # format_path
    "Callable[[str | None], str]",  # format_relative_timestamp
    "Callable[[str | None], str]",  # format_timestamp
]
"""Cached `(format_path, format_relative_timestamp, format_timestamp)`.

Resolved once on first use via `_get_format_fns()` to avoid the overhead of
a per-call deferred import inside the hot `_format_column_value` loop.
"""

_format_fns_cache: _FormatFns | None = None
"""Cached format functions, populated on first call to `_get_format_fns()`."""


def _get_format_fns() -> _FormatFns:
    """Return cached `(format_path, format_relative_timestamp, format_timestamp)`."""
    global _format_fns_cache  # noqa: PLW0603
    if _format_fns_cache is not None:
        return _format_fns_cache
    from deepagents_code.sessions import (
        format_path,
        format_relative_timestamp,
        format_timestamp,
    )

    _format_fns_cache = (format_path, format_relative_timestamp, format_timestamp)
    return _format_fns_cache


def _apply_column_width(
    cell: Static, key: str, column_widths: Mapping[str, int | None]
) -> None:
    """Apply an explicit width to a table cell when one is configured.

    Args:
        cell: The cell widget to size.
        key: Column key for the cell.
        column_widths: Effective column widths for the current table state.
    """
    width = column_widths.get(key)
    if width is not None:
        cell.styles.width = width
        if key in _AUTO_WIDTH_COLUMNS:
            cell.styles.min_width = width


def _active_sort_key(sort_by_updated: bool) -> str:
    """Return the active timestamp field used for sorting."""
    return "updated_at" if sort_by_updated else "created_at"


def _visible_column_keys(columns: dict[str, bool]) -> list[str]:
    """Return visible columns in the on-screen order.

    Args:
        columns: Column visibility settings keyed by column name.

    Returns:
        Visible column keys in display order.
    """
    return [key for key in _COLUMN_ORDER if columns.get(key)]


def _collapse_whitespace(value: str) -> str:
    """Normalize a text value onto a single display line.

    Args:
        value: Raw text to display in a single cell.

    Returns:
        The input text collapsed to a single line.
    """
    return " ".join(value.split())


def _truncate_value(value: str, width: int | None) -> str:
    """Trim text to fit a fixed-width column.

    Args:
        value: Raw cell text.
        width: Maximum column width, or `None` for no truncation.

    Returns:
        The possibly truncated display string.
    """
    if width is None:
        return value

    display = _collapse_whitespace(value)
    if len(display) <= width:
        return display

    glyphs = get_glyphs()
    ellipsis = glyphs.ellipsis
    if width <= len(ellipsis):
        return display[:width]
    return display[: width - len(ellipsis)] + ellipsis


def _format_column_value(
    thread: ThreadInfo, key: str, *, relative_time: bool = False
) -> str:
    """Return the display text for one thread column.

    Args:
        thread: Thread metadata for the row.
        key: Column key to format.
        relative_time: Use relative timestamps instead of absolute.

    Returns:
        Formatted display text for the column cell.
    """
    format_path, format_relative_ts, format_ts = _get_format_fns()
    fmt = format_relative_ts if relative_time else format_ts

    value: str
    if key == "thread_id":
        # Strip UUID separators in the compact table preview so truncation
        # never leaves a dangling trailing hyphen in the thread ID column.
        value = thread["thread_id"].replace("-", "")
    elif key == "thread_name":
        value = _collapse_whitespace(thread.get("thread_name") or "")
    elif key == "agent_name":
        value = thread.get("agent_name") or _UNKNOWN_AGENT_LABEL
    elif key == "messages":
        raw_count = thread.get("message_count")
        value = str(raw_count) if raw_count is not None else "Loading"
    elif key == "created_at":
        value = fmt(thread.get("created_at"))
    elif key == "updated_at":
        value = fmt(thread.get("updated_at"))
    elif key == "git_branch":
        value = thread.get("git_branch") or ""
    elif key == "cwd":
        value = format_path(thread.get("cwd"))
    elif key == "initial_prompt":
        value = (
            _collapse_whitespace(thread["initial_prompt"] or "")
            if "initial_prompt" in thread
            else "Loading"
        )
    else:
        value = ""

    return _truncate_value(value, _COLUMN_WIDTHS[key])


def _format_header_label(key: str) -> str:
    """Return the rendered header label for a column."""
    return _truncate_value(_COLUMN_LABELS[key], _COLUMN_WIDTHS[key])


def _header_cell_classes(key: str, *, sort_key: str) -> str:
    """Return CSS classes for a header cell.

    Args:
        key: Column key for the header cell.
        sort_key: Currently active sort column.

    Returns:
        Space-delimited classes for the header cell widget.
    """
    classes = f"thread-cell thread-cell-{key}"
    if key == sort_key:
        classes += " thread-cell-sorted"
    return classes


class ThreadOption(Horizontal):
    """A clickable thread option in the selector."""

    def __init__(
        self,
        thread: ThreadInfo,
        index: int,
        *,
        columns: dict[str, bool],
        column_widths: Mapping[str, int | None],
        selected: bool,
        current: bool,
        relative_time: bool = False,
        cell_text: dict[tuple[str, str], str] | None = None,
        classes: str = "",
    ) -> None:
        """Initialize a thread option row.

        Args:
            thread: Thread metadata for the row.
            index: The index of this option in the filtered list.
            columns: Column visibility settings.
            column_widths: Effective widths for the visible columns.
            selected: Whether the row is highlighted.
            current: Whether the row is the active thread.
            relative_time: Use relative timestamps.
            cell_text: Pre-formatted cell values keyed by `(thread_id, key)`.
            classes: CSS classes for styling.
        """
        super().__init__(classes=classes)
        self.thread = thread
        self.thread_id = thread["thread_id"]
        self.index = index
        self._columns = dict(columns)
        self._column_widths = dict(column_widths)
        self._selected = selected
        self._current = current
        self._relative_time = relative_time
        self._cell_text = cell_text
        # Composed cells and their current text, so filtering can update the
        # row in place instead of remounting it.
        self._cells: dict[str, Static] = {}
        self._texts: dict[str, str] = {}

    class Clicked(Message):
        """Message sent when a thread option is clicked."""

        def __init__(self, thread_id: str, index: int) -> None:
            """Initialize the Clicked message.

            Args:
                thread_id: The thread identifier.
                index: The index of the clicked option.
            """
            super().__init__()
            self.thread_id = thread_id
            self.index = index

    def compose(self) -> ComposeResult:
        """Compose the row cells.

        Yields:
            Static cells for each visible column.
        """
        yield Static(
            self._cursor_text(),
            classes="thread-cell thread-cell-cursor",
            markup=False,
        )
        for key in _visible_column_keys(self._columns):
            text = self._cell_value(key, self._cell_text)
            cell = Static(
                text,
                classes=f"thread-cell thread-cell-{key}",
                expand=key == "initial_prompt",
                markup=False,
            )
            _apply_column_width(cell, key, self._column_widths)
            self._cells[key] = cell
            self._texts[key] = text
            yield cell

    def _cell_value(
        self, key: str, cell_text: Mapping[tuple[str, str], str] | None
    ) -> str:
        """Return the pre-formatted cell text, formatting it when missing."""
        if cell_text is not None and (self.thread_id, key) in cell_text:
            return cell_text[self.thread_id, key]
        return _format_column_value(self.thread, key, relative_time=self._relative_time)

    def update_cells(self, cell_text: Mapping[tuple[str, str], str]) -> None:
        """Update cell text in place, skipping cells whose text is unchanged.

        Args:
            cell_text: Pre-formatted cell values keyed by `(thread_id, key)`.
        """
        for key, cell in self._cells.items():
            text = self._cell_value(key, cell_text)
            if text != self._texts.get(key):
                self._texts[key] = text
                cell.update(text)

    def update_row(
        self,
        thread: ThreadInfo,
        index: int,
        *,
        selected: bool,
        column_widths: Mapping[str, int | None],
        cell_text: Mapping[tuple[str, str], str],
    ) -> None:
        """Update a mounted row for a new filter result without remounting it.

        Args:
            thread: Latest metadata for the row's thread.
            index: The row's new index in the filtered list.
            selected: Whether the row is highlighted.
            column_widths: Effective widths for the visible columns.
            cell_text: Pre-formatted cell values keyed by `(thread_id, key)`.
        """
        self.thread = thread
        self.index = index
        if selected != self._selected:
            self.set_selected(selected)
        if column_widths != self._column_widths:
            self._column_widths = dict(column_widths)
            for key, cell in self._cells.items():
                _apply_column_width(cell, key, self._column_widths)
        self.update_cells(cell_text)

    def _cursor_text(self) -> str:
        """Return the cursor indicator for the row."""
        return get_glyphs().cursor if self._selected else ""

    def set_selected(self, selected: bool) -> None:
        """Update row selection styling without rebuilding the row.

        Args:
            selected: Whether the row should be highlighted.
        """
        self._selected = selected
        if selected:
            self.add_class("thread-option-selected")
        else:
            self.remove_class("thread-option-selected")

        try:
            cursor = self.query_one(".thread-cell-cursor", Static)
        except NoMatches:
            return
        cursor.update(self._cursor_text())

    def on_click(self, event: Click) -> None:
        """Handle click on this option.

        Args:
            event: The click event.
        """
        event.stop()
        self.post_message(self.Clicked(self.thread_id, self.index))


class LoadMoreThreads(Static):
    """Selectable pagination row at the bottom of the thread list."""

    class Requested(Message):
        """Posted when the user activates the row to load the next batch."""

    def set_selected(self, selected: bool) -> None:
        """Match the thread rows' keyboard-selection styling.

        Args:
            selected: Whether the row is highlighted.
        """
        self.set_class(selected, "thread-option-selected")

    def set_loading(self, loading: bool) -> None:
        """Show whether a batch fetch is in flight.

        Args:
            loading: Whether a fetch is running.
        """
        label = "Loading" if loading else "Load more"
        self.update(f"{label}{get_glyphs().ellipsis}")

    def on_click(self, event: Click) -> None:
        """Load another batch when clicked."""
        event.stop()
        self.post_message(self.Requested())


class ThreadControlsScroll(VerticalScroll):
    """Emit scroll changes so the parent can refresh the overflow indicator."""

    class Scrolled(Message):
        """Message sent when the controls pane scroll position changes."""

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Notify the selector so it can update the overflow indicator."""
        super().watch_scroll_y(old_value, new_value)
        if self.is_attached:
            self.post_message(self.Scrolled())


class DeleteThreadConfirmScreen(ModalScreen[bool]):
    """Confirmation modal shown before deleting a thread."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "confirm", "Confirm", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]
    """Key bindings for the delete-confirmation overlay.

    Enter confirms deletion, Esc cancels. Both use `priority=True` so they take
    precedence over bindings on the underlying thread selector.
    """

    CSS = """
    DeleteThreadConfirmScreen {
        align: center middle;
    }

    DeleteThreadConfirmScreen > Vertical {
        width: 50;
        height: auto;
        background: $surface;
        border: solid red;
        padding: 1 2;
    }

    DeleteThreadConfirmScreen .thread-confirm-text {
        text-align: center;
        margin-bottom: 1;
    }

    DeleteThreadConfirmScreen .thread-confirm-help {
        text-align: center;
        color: $text-muted;
        text-style: italic;
    }
    """
    """Styling for the centered confirmation dialog, red border, and help text."""

    def __init__(self, thread_id: str) -> None:
        """Initialize the confirmation modal.

        Args:
            thread_id: Thread ID the user is being asked to delete.
        """
        super().__init__()
        self._delete_thread_id = thread_id

    def compose(self) -> ComposeResult:
        """Compose the confirmation dialog.

        Yields:
            Widgets for the delete confirmation prompt.
        """
        with Vertical(id="delete-confirm"):
            yield Static(
                Content.from_markup(
                    "Delete thread [bold]$tid[/bold]?",
                    tid=self._delete_thread_id,
                ),
                classes="thread-confirm-text",
            )
            yield Static(
                "Enter to confirm, Esc to cancel",
                classes="thread-confirm-help",
            )

    def action_confirm(self) -> None:
        """Confirm deletion."""
        self.dismiss(True)

    def action_cancel(self) -> None:
        """Cancel deletion."""
        self.dismiss(False)


_OPTION_OVERLAY_CONSUMED_KEYS = frozenset(
    {"tab", "shift+tab", "up", "down", "pageup", "pagedown", "home", "end"}
)


class ContainedSelectOverlay(SelectOverlay):
    """Options dropdown overlay that consumes option navigation while focused."""

    def key_tab(self, event: Key) -> None:
        """Move to the next option without leaving the dropdown."""
        event.prevent_default()
        event.stop()
        self.action_cursor_down()

    def key_shift_tab(self, event: Key) -> None:
        """Move to the previous option without leaving the dropdown."""
        event.prevent_default()
        event.stop()
        self.action_cursor_up()

    def check_consume_key(self, key: str, character: str | None = None) -> bool:
        """Report option navigation consumption so ancestor bindings stay hidden.

        Args:
            key: Pressed key identifier.
            character: Printable character for the key, when present.

        Returns:
            `True` when the overlay consumes the key.
        """
        if key in _OPTION_OVERLAY_CONSUMED_KEYS:
            return True
        return super().check_consume_key(key, character)


class ContainedSelect(Select[str]):
    """Options dropdown that keeps focus contained while its menu is open."""

    def action_show_overlay(self) -> None:
        """Show the overlay when it has finished mounting."""
        try:
            select_current = self.query_one(SelectCurrent)
            select_overlay = self.query_one(ContainedSelectOverlay)
        except NoMatches:
            return

        select_current.has_value = True
        self.expanded = True
        if select_overlay.highlighted is None:
            select_overlay.action_first()

    def compose(self) -> ComposeResult:
        """Compose the select with a containment-aware overlay.

        Yields:
            Current value display and dropdown overlay widgets.
        """
        yield SelectCurrent(self.prompt)
        yield ContainedSelectOverlay(type_to_search=self._type_to_search).data_bind(
            compact=Select.compact
        )

    def _setup_options_renderables(self) -> None:
        """Populate the custom overlay when options change.

        Deliberately overrides Textual's private `Select._setup_options_renderables`
        so options land in `ContainedSelectOverlay` instead of the stock overlay;
        verified against Textual 8.2.8. Re-verify on every Textual bump.
        """
        options = [
            Option(Text(self.prompt, style="dim"))
            if value == self.NULL
            else Option(prompt)
            for prompt, value in self._options
        ]

        try:
            option_list = self.query_one(ContainedSelectOverlay)
        except NoMatches:
            if self.is_attached:
                self.call_after_refresh(self._setup_options_renderables)
            return

        option_list.clear_options()
        option_list.add_options(options)

    def _watch_value(self, value: str | NoSelection) -> None:
        """Update the current value while using the custom overlay widget.

        Deliberately overrides Textual's private `Select._watch_value` to drive
        the custom overlay; verified against Textual 8.2.8. Re-verify on every
        Textual bump.
        """
        self._value = value
        try:
            select_current = self.query_one(SelectCurrent)
        except NoMatches:
            return

        if value == self.NULL:
            select_current.update(self.NULL)
        else:
            for index, (prompt, option_value) in enumerate(self._options):
                if option_value == value:
                    with contextlib.suppress(NoMatches):
                        select_overlay = self.query_one(ContainedSelectOverlay)
                        select_overlay.highlighted = index
                    select_current.update(prompt)
                    break
        self.post_message(self.Changed(self, value))

    def key_tab(self, event: Key) -> None:
        """Prevent focus traversal while the dropdown menu is open."""
        if self.expanded:
            event.prevent_default()
            event.stop()

    def key_shift_tab(self, event: Key) -> None:
        """Prevent reverse focus traversal while the dropdown menu is open."""
        if self.expanded:
            event.prevent_default()
            event.stop()

    def check_consume_key(self, key: str, character: str | None) -> bool:
        """Report Tab consumption while expanded so global bindings stay hidden.

        Args:
            key: Pressed key identifier.
            character: Printable character for the key, when present.

        Returns:
            `True` when the open dropdown consumes the key.
        """
        if self.expanded and key in {"tab", "shift+tab"}:
            return True
        return super().check_consume_key(key, character)


class ThreadSelectorScreen(ModalScreen[str | None]):
    """Modal dialog for browsing and resuming threads.

    Displays recent threads with keyboard navigation, fuzzy search,
    configurable columns, and delete support.

    Returns a `thread_id` string on selection, or `None` on cancel.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("up", "move_up", "Up", show=False, priority=True),
        Binding("down", "move_down", "Down", show=False, priority=True),
        Binding("pageup", "page_up", "Page up", show=False, priority=True),
        Binding("pagedown", "page_down", "Page down", show=False, priority=True),
        Binding("enter", "select", "Select", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("ctrl+d", "delete_thread", "Delete", show=False, priority=True),
        Binding("ctrl+c", "copy_thread_id", "Copy ID", show=False, priority=True),
        Binding("ctrl+r", "refresh_threads", "Refresh", show=False, priority=True),
        Binding("tab", "focus_next_filter", "Next filter", show=False, priority=True),
        Binding(
            "shift+tab",
            "focus_previous_filter",
            "Previous filter",
            show=False,
            priority=True,
        ),
    ]
    """Key bindings for thread navigation, selection, deletion, and filter focus.

    Arrows move the cursor, Page Up/Down jump by a visual page, Enter
    selects the highlighted thread, Ctrl+C copies its full ID, Ctrl+D opens the
    delete-confirmation overlay, Ctrl+R lists the threads again as they are
    now, Tab/Shift+Tab rotate focus through the filter
    input, the scope/sort/agent dropdowns, and the relative-timestamp and
    column-visibility checkboxes, and Esc dismisses. All bindings use
    `priority=True` so they take precedence over the embedded filter
    `Input`, `Select`, and checkbox widgets; vim-style `j`/`k` bindings are
    deliberately omitted because they would prevent typing those letters
    into the always-focused filter input.
    """

    CSS = """
    ThreadSelectorScreen {
        align: center middle;
    }

    ThreadSelectorScreen #thread-selector-shell {
        width: 100%;
        max-width: 98%;
        height: 90%;
        background: $surface;
        border: solid $primary;
        padding: 1 2;
    }

    ThreadSelectorScreen .thread-selector-title {
        text-style: bold;
        color: $primary;
        text-align: center;
        margin-bottom: 1;
    }

    ThreadSelectorScreen #thread-filter {
        margin-bottom: 1;
        border: solid $primary-lighten-2;
    }

    ThreadSelectorScreen #thread-filter:focus {
        border: solid $primary;
    }

    ThreadSelectorScreen .thread-selector-body {
        height: 1fr;
    }

    ThreadSelectorScreen .thread-table-pane {
        width: 1fr;
        min-width: 40;
        height: 1fr;
    }

    ThreadSelectorScreen .thread-controls {
        width: 28;
        min-width: 24;
        height: 1fr;
        margin-left: 1;
        padding-left: 1;
        border-left: solid $primary-lighten-2;
    }

    ThreadSelectorScreen .thread-controls-scroll {
        height: 1fr;
        min-height: 1;
        scrollbar-gutter: stable;
    }

    ThreadSelectorScreen .thread-controls-title {
        text-style: bold;
        color: $primary;
        margin-bottom: 1;
    }

    ThreadSelectorScreen .thread-controls-label {
        color: $text-muted;
        margin-top: 0;
    }

    ThreadSelectorScreen .thread-option-select,
    ThreadSelectorScreen .thread-agent-select {
        width: 1fr;
        height: auto;
        margin-bottom: 1;
    }

    ThreadSelectorScreen .thread-column-toggle {
        width: 1fr;
        height: auto;
    }

    ThreadSelectorScreen .thread-controls-overflow {
        height: 1;
        color: $text-muted;
        text-align: center;
    }

    ThreadSelectorScreen .thread-list-header {
        height: 1;
        padding: 0 1;
        color: $text-muted;
        text-style: bold;
        width: 100%;
        overflow-x: hidden;
    }

    ThreadSelectorScreen .thread-list-header .thread-cell-sorted {
        color: $primary;
    }

    ThreadSelectorScreen .thread-list {
        height: 1fr;
        min-height: 5;
        scrollbar-gutter: stable;
        background: $background;
    }

    ThreadSelectorScreen .thread-option {
        height: 1;
        width: 100%;
        padding: 0 1;
        overflow-x: hidden;
    }

    ThreadSelectorScreen .thread-option:hover {
        background: $surface-lighten-1;
    }

    ThreadSelectorScreen .thread-option-selected {
        background: $primary;
        color: $background;
        text-style: bold;
    }

    ThreadSelectorScreen .thread-option-selected:hover {
        background: $primary-lighten-1;
    }

    ThreadSelectorScreen .thread-option-current {
        text-style: italic;
    }

    ThreadSelectorScreen .thread-cell {
        height: 1;
        padding-right: 1;
    }

    ThreadSelectorScreen .thread-cell-cursor {
        width: 2;
        color: $primary;
    }

    ThreadSelectorScreen .thread-cell-thread_id {
        width: 10;
    }

    ThreadSelectorScreen .thread-cell-thread_name {
        width: 1fr;
        min-width: 5;
        max-width: 24;
        overflow-x: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    /* A name that fills its row is followed by other columns, so the header
       keeps the room the list keeps for its scrollbar to stay aligned. */
    ThreadSelectorScreen.-names-fill .thread-cell-thread_name {
        max-width: 100%;
    }

    ThreadSelectorScreen.-names-fill .thread-list-header {
        overflow-y: auto;
        scrollbar-gutter: stable;
    }

    ThreadSelectorScreen .thread-cell-agent_name {
        width: auto;
        overflow-x: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    ThreadSelectorScreen .thread-cell-messages {
        width: 4;
    }

    ThreadSelectorScreen .thread-cell-created_at,
    ThreadSelectorScreen .thread-cell-updated_at {
        width: auto;
    }

    ThreadSelectorScreen .thread-cell-git_branch {
        width: 17;
        overflow-x: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    ThreadSelectorScreen .thread-cell-initial_prompt {
        width: 1fr;
        min-width: 1;
        overflow-x: hidden;
        text-wrap: nowrap;
        text-overflow: ellipsis;
    }

    ThreadSelectorScreen .thread-selector-help {
        height: auto;
        min-height: 2;
        color: $text-muted;
        text-style: italic;
        margin-top: 1;
        text-align: center;
    }

    ThreadSelectorScreen .thread-empty {
        color: $text-muted;
        text-align: center;
        margin-top: 2;
    }

    """
    """Styling for the modal shell, filter input, two-pane body (thread table
    and column controls), per-column widths, and help footer."""

    def __init__(
        self,
        current_thread: str | None = None,
        *,
        thread_limit: int | None = None,
        initial_threads: list[ThreadInfo] | None = None,
        filter_cwd: str | _Sentinel | None = _CWD_DEFAULT,
        initial_query: str = "",
        reference_mode: bool = False,
        validate_selection: Callable[[str], None] | None = None,
        source: ThreadSource | None = None,
    ) -> None:
        """Initialize the `ThreadSelectorScreen`.

        Args:
            current_thread: The currently active thread ID (to highlight).
            thread_limit: Number of rows to load per batch.

                Uses `get_thread_limit()` when `None`.
            initial_threads: Optional preloaded rows to render immediately.
            filter_cwd: Working-directory filter for the picker.

                When the default sentinel, the picker mirrors Claude Code's
                `/resume` and scopes to the current working directory; the
                "Show threads from" select in the Options panel widens the
                view to "all directories". Pass an explicit path to scope to
                that directory, or `None` to start the picker with no cwd
                filter.
            initial_query: Search text carried from the compact picker.
            reference_mode: Whether selection returns a reference instead of
                resuming the selected thread.
            validate_selection: Optional check that raises if selection is blocked.
            source: Where the threads come from. The threads saved on this
                machine when `None`.
        """
        super().__init__()
        self._source = source if source is not None else ThreadSource()
        self._current_thread = current_thread
        if thread_limit is None:
            from deepagents_code.sessions import get_thread_limit

            thread_limit = get_thread_limit()
        self._batch_size = max(1, thread_limit)
        self._loaded_limit = self._batch_size
        self._has_more = False
        self._loading_more = False
        self._reload_worker: Worker[None] | None = None
        self._load_more_row: LoadMoreThreads | None = None
        self._initial_query = initial_query
        self._reference_mode = reference_mode
        self._validate_selection = validate_selection

        from deepagents_code.model_config import load_thread_config

        cfg = load_thread_config()

        if isinstance(filter_cwd, _Sentinel):
            # Honor the persisted scope: "all" starts with no cwd filter,
            # "cwd" scopes to the current working directory.
            self._filter_cwd: str | None = (
                None if cfg.scope == "all" else _safe_cwd_string()
            )
        else:
            self._filter_cwd = filter_cwd
        if not self._source.scopes_to_cwd:
            self._filter_cwd = None
        initial = list(initial_threads) if initial_threads is not None else []
        # The cached `initial_threads` are unfiltered, so apply the active cwd
        # filter here to avoid showing all threads on first paint when we are
        # about to re-query with the filter active.
        if self._filter_cwd is not None:
            initial = [t for t in initial if t.get("cwd") == self._filter_cwd]
        self._threads: list[ThreadInfo] = initial
        self._filtered_threads: list[ThreadInfo] = list(self._threads)
        self._has_initial_threads = initial_threads is not None
        self._disk_load_complete = False
        # Whether a reload the person asked for with Ctrl+R is still running.
        self._refreshing = False
        self._selected_index = 0
        self._option_widgets: list[ThreadOption] = []
        # Every mounted thread row, shown or hidden, keyed by thread ID.
        # Filtering toggles and reorders these rows instead of remounting.
        self._row_pool: dict[str, ThreadOption] = {}
        self._filter_text = initial_query
        self._filter_agent: str | None = None
        # Configured agent names from `~/.deepagents/` (the `/agents` list),
        # loaded off the event loop in `_preload_window_details`. Unioned with
        # thread-derived names so the agent filter mirrors `/agents` even for
        # agents that have not produced any threads yet.
        self._available_agent_names: list[str] = []
        # Options last set on the agent dropdown, to skip no-op refreshes.
        self._agent_options: list[tuple[str, str]] | None = None
        self._confirming_delete = False
        self._render_lock = asyncio.Lock()
        self._filter_input: Input | None = None
        self._filter_controls: list[Input | Checkbox | Select[str]] | None = None
        self._cell_text: dict[tuple[str, str], str] = {}

        # A thread's first prompt has the room a row can spare. A source with
        # no prompts to show leaves a name as all a row says, so it gets it.
        self.set_class("initial_prompt" not in self._source.columns, "-names-fill")
        # What is saved covers every column. A source without values for some
        # shows the rest, and leaves the saved choice for the others alone.
        self._stored_columns = dict(cfg.columns)
        self._columns = {
            key: (shown or key in self._source.starts_with)
            and key in self._source.columns
            for key, shown in cfg.columns.items()
        }
        self._relative_time = cfg.relative_time
        self._sort_by_updated = cfg.sort_order == "updated_at"
        # The sort and scope the shown rows were loaded with. A failed reload
        # rolls the controls back to these.
        self._shown_sort_by_updated = self._sort_by_updated
        self._shown_filter_cwd = self._filter_cwd

        # Cached threads are pre-sorted by updated_at DESC (the only sort
        # order the cache stores).  Skip the O(n log n) re-sort when that
        # matches the user's preference.
        if self._filter_text:
            self._update_filtered_list()
        elif not (self._has_initial_threads and self._sort_by_updated):
            self._apply_sort()
        self._sync_selected_index()
        self._column_widths = self._compute_column_widths()

    @staticmethod
    def _switch_id(column_key: str) -> str:
        """Return the DOM id for a column toggle switch."""
        return f"{_SWITCH_ID_PREFIX}{column_key}"

    @staticmethod
    def _switch_column_key(switch_id: str | None) -> str | None:
        """Extract the column key from a switch id.

        Args:
            switch_id: Widget id for a switch in the control panel.

        Returns:
            The corresponding column key, or `None` for unrelated ids.
        """
        if not switch_id or not switch_id.startswith(_SWITCH_ID_PREFIX):
            return None
        return switch_id.removeprefix(_SWITCH_ID_PREFIX)

    def _opening_index(self) -> int:
        """Return the row the list opens on: the current thread's, else the first."""
        for i, thread in enumerate(self._filtered_threads):
            if thread["thread_id"] == self._current_thread:
                return i
        return 0

    def _sync_selected_index(self) -> None:
        """Select the current thread when it exists in the loaded rows."""
        self._selected_index = self._opening_index()

    def _build_title(self, thread_url: str | None = None) -> str | Content:
        """Build the title, optionally with a clickable thread ID link.

        Args:
            thread_url: LangSmith thread URL. When provided, the thread ID is
                rendered as a clickable hyperlink.

        Returns:
            Plain string or `Content` with an embedded hyperlink.
        """
        if self._reference_mode:
            return "Reference Thread"
        name = self._source.name
        select = f"Select {name} Thread" if name else "Select Thread"
        if not self._current_thread:
            return select
        if thread_url:
            return Content.assemble(
                f"{select} (current: ",
                (
                    self._current_thread,
                    TStyle(
                        foreground=TColor.parse(theme.get_theme_colors(self).primary),
                        link=thread_url,
                    ),
                ),
                ")",
            )
        return f"{select} (current: {self._current_thread})"

    def _header_label(self, key: str) -> str:
        """Return a column's header, as the source of the threads names it.

        Args:
            key: The column.

        Returns:
            The label, cut to the column's width.
        """
        label = self._source.column_labels.get(key)
        if label is None:
            return _format_header_label(key)
        return _truncate_value(label, _COLUMN_WIDTHS[key])

    def _selected_thread_id(self) -> str | None:
        """Return the highlighted thread ID, or `None` off the thread rows."""
        if self._selected_index < len(self._filtered_threads):
            return self._filtered_threads[self._selected_index]["thread_id"]
        return None

    def _select_thread_id(self, thread_id: str | None, fallback: int) -> None:
        """Point the cursor at `thread_id` if listed, else the clamped `fallback`.

        Only sets the index; callers update the row styles.

        Args:
            thread_id: Thread to select.
            fallback: Index to use when the thread is not in the filtered rows.
                Clamped to the last selectable row, so a cursor on "Load more"
                stays there when a batch adds no rows above it.
        """
        last_row = len(self._filtered_threads) - 1 + int(self._has_more)
        self._selected_index = min(fallback, max(0, last_row))
        for index, thread in enumerate(self._filtered_threads):
            if thread["thread_id"] == thread_id:
                self._selected_index = index
                break

    def _load_more_selected(self) -> bool:
        """Return whether the highlighted row is the "Load more" row."""
        return self._has_more and self._selected_index == len(self._filtered_threads)

    def _build_help_text(self) -> str:
        """Build the footer help text for the selector.

        Thread-only hints (copy ID, delete) are hidden while the "Load more"
        row is highlighted, since no thread is highlighted to act on. The
        Space hint shows only while an Options control has focus, since Space
        types into the search input otherwise.

        Returns:
            Footer guidance for the active selector bindings.
        """
        glyphs = get_glyphs()
        option_hint = (
            f" {glyphs.bullet} Space toggle option"
            if isinstance(self.focused, (Checkbox, Select))
            else ""
        )
        delete_hint = f" {glyphs.bullet} Ctrl+D delete" if self._source.deletes else ""
        thread_hints = (
            ""
            if self._load_more_selected()
            else f" {glyphs.bullet} Ctrl+C copy ID{delete_hint}"
        )
        return (
            f"{glyphs.arrow_up}/{glyphs.arrow_down} navigate"
            f" {glyphs.bullet} Enter select"
            f" {glyphs.bullet} Tab/Shift+Tab focus options"
            f"{option_hint}"
            f"{thread_hints}"
            f" {glyphs.bullet} Ctrl+R {'refreshing' if self._refreshing else 'refresh'}"
            f" {glyphs.bullet} Esc cancel"
        )

    def _get_filter_input(self) -> Input:
        """Return the cached search input widget."""
        if self._filter_input is None:
            self._filter_input = self.query_one("#thread-filter", Input)
        return self._filter_input

    def _filter_focus_order(self) -> list[Input | Checkbox | Select[str]]:
        """Return the cached tab order for visible side-panel controls."""
        if self._filter_controls is None:
            filter_input = self._get_filter_input()
            scope_select = self.query_one(f"#{_SCOPE_SELECT_ID}", Select)
            sort_select = self.query_one(f"#{_SORT_SELECT_ID}", Select)
            agent_select = self.query_one(f"#{_AGENT_SELECT_ID}", Select)
            relative_switch = self.query_one(f"#{_RELATIVE_TIME_SWITCH_ID}", Checkbox)
            column_switches: list[Checkbox] = []
            for key in _COLUMN_ORDER:
                column_switches.append(
                    self.query_one(f"#{self._switch_id(key)}", Checkbox)
                )
                if key == "updated_at":
                    column_switches.append(relative_switch)
            self._filter_controls = [
                filter_input,
                scope_select,
                sort_select,
                agent_select,
                *column_switches,
            ]
        return [control for control in self._filter_controls if control.display]

    def _timestamp_columns_visible(self) -> bool:
        """Return whether any timestamp column is visible."""
        return self._columns.get("created_at", False) or self._columns.get(
            "updated_at", False
        )

    def _sync_relative_time_visibility(self) -> None:
        """Show relative-time controls only when a timestamp column is visible."""
        relative_switch = self.query_one(f"#{_RELATIVE_TIME_SWITCH_ID}", Checkbox)
        visible = self._timestamp_columns_visible()
        if visible:
            # Reassert the value before un-hiding so the checkbox's rendered
            # check state and its visibility paint in the same frame; Textual
            # skips refresh of display:none widgets, so without this the first
            # visible frame can show a stale unchecked box.
            relative_switch.value = self._relative_time
        relative_switch.display = visible

    def _collect_agent_options(self) -> list[tuple[str, str]]:
        """Return Select option tuples for the agent dropdown.

        Unions the configured agents (the `/agents` list, loaded into
        `self._available_agent_names`) with the agent names found in the
        currently loaded thread list, then prepends an "All agents" sentinel so
        the caller can always reset to an unfiltered view.

        Including the configured agents keeps the filter in sync with `/agents`
        so an agent that has not produced any threads yet is still selectable;
        including thread-derived names keeps threads from since-deleted agents
        (and the `_UNKNOWN_AGENT_LABEL` sentinel for threads with no agent name)
        filterable.

        While the disk load is still pending and no agent names are known yet,
        returns a single `("Loading...", _AGENT_VALUE_LOADING)` option so the
        dropdown signals that more options are on the way rather than implying
        "All agents" is the only choice.

        Returns:
            List of `(label, value)` pairs; the first entry is always
                `("All agents", _AGENT_VALUE_ALL)` once the load has completed
                (or `("Loading...", _AGENT_VALUE_LOADING)` while it is still
                pending with no known agents).
        """
        names = {t.get("agent_name") or _UNKNOWN_AGENT_LABEL for t in self._threads}
        names.update(self._available_agent_names)
        if not names and not self._disk_load_complete:
            return [(_AGENT_LABEL_LOADING, _AGENT_VALUE_LOADING)]
        ordered = sorted(names, key=str.casefold)
        return [("All agents", _AGENT_VALUE_ALL), *((n, n) for n in ordered)]

    def _refresh_agent_select_options(self) -> bool:
        """Repopulate the agent dropdown after threads are reloaded.

        Preserves the current selection when the chosen agent is still a valid
        option — present in the reloaded threads or the configured `/agents`
        list (see `_collect_agent_options`); falls back to "All agents"
        otherwise.

        Returns:
            `True` when the active agent filter was cleared (selection fell back
                to "All agents"); `False` when the selection was preserved or
                the dropdown is not mounted.
        """
        try:
            agent_select = self.query_one(f"#{_AGENT_SELECT_ID}", Select)
        except NoMatches:
            return False
        options = self._collect_agent_options()
        if options == self._agent_options:
            # Usually true for a "Load more" batch. Resetting the options would
            # post `Select.Changed` twice and can queue an extra list rebuild.
            return False
        self._agent_options = options
        valid_values = {value for _, value in options}
        current = agent_select.value
        # `set_options` resets the value to the first option, posting a
        # transient `Select.Changed(_AGENT_VALUE_ALL)`. When we then restore
        # `current` below, a second `Changed(current)` is posted. Both are
        # queued, so `on_select_changed` runs them after this method returns;
        # the spurious intermediate rebuild they would trigger is harmless
        # because `_schedule_filter_and_rebuild` runs exclusively and the later
        # event's worker supersedes the earlier one before it paints.
        agent_select.set_options(options)
        if current in valid_values:
            agent_select.value = current
            return False
        agent_select.value = _AGENT_VALUE_ALL
        self._filter_agent = None
        return True

    async def _load_available_agent_names(self) -> None:
        """Cache the configured agent names (the `/agents` list) off-thread.

        Runs the filesystem scan in a worker thread so the Textual event loop
        is never blocked on directory I/O. Expected filesystem errors are
        swallowed by `get_available_agent_names`, which returns an empty list
        (logging the cause for unexpected `OSError`s, but staying silent when
        the agents directory simply does not exist yet), so the agent filter
        degrades to thread-derived names only. The caller in
        `_preload_window_details` additionally guards against any unexpected
        error so the picker is never stranded if the scan fails.
        """
        self._available_agent_names = await self._source.agent_names()

    def _get_select(self, select_id: str) -> Select[str]:
        """Return an Options panel dropdown widget by ID."""
        return self.query_one(f"#{select_id}", Select)

    def _expanded_select_id(self) -> str | None:
        """Return the ID for the currently open Options panel dropdown."""
        for select_id in _OPTION_SELECT_IDS:
            try:
                if self._get_select(select_id).expanded:
                    return select_id
            except NoMatches:
                continue
        return None

    def _is_select_expanded(self) -> bool:
        """Return whether an Options panel dropdown menu is currently open."""
        return self._expanded_select_id() is not None

    def _restore_expanded_select_focus(self, select_id: str) -> None:
        """Return focus to an Options panel dropdown after background rendering."""
        try:
            select = self._get_select(select_id)
        except NoMatches:
            return
        select.expanded = True
        with contextlib.suppress(NoMatches):
            select.query_one(ContainedSelectOverlay).focus()
            return
        select.focus()

    def _close_expanded_select(self) -> None:
        """Close the open Options panel dropdown and restore focus."""
        select_id = self._expanded_select_id()
        if select_id is None:
            return
        select = self._get_select(select_id)
        select.expanded = False
        select.focus()

    def _select_expanded_highlight(self) -> None:
        """Select the currently highlighted option in the open dropdown."""
        action_select = getattr(self.focused, "action_select", None)
        if callable(action_select):
            action_select()
            return
        self._close_expanded_select()

    def _open_focused_select(self) -> bool:
        """Open a focused Options panel dropdown.

        Returns:
            `True` when a dropdown was focused and opened.
        """
        try:
            selects = tuple(
                self._get_select(select_id) for select_id in _OPTION_SELECT_IDS
            )
        except NoMatches:
            return False
        for select in selects:
            if self.focused is select:
                select.action_show_overlay()
                return True
        return False

    def compose(self) -> ComposeResult:
        """Compose the screen layout.

        Yields:
            Widgets for the thread selector UI.
        """
        with Vertical(id="thread-selector-shell"):
            yield Static(
                self._build_title(), classes="thread-selector-title", id="thread-title"
            )

            yield Input(
                value=self._initial_query,
                placeholder="Type to search threads...",
                select_on_focus=False,
                id="thread-filter",
            )

            with Horizontal(classes="thread-selector-body"):
                with Vertical(classes="thread-table-pane"):
                    with Horizontal(
                        classes="thread-list-header",
                        id="thread-header",
                    ):
                        yield Static("", classes="thread-cell thread-cell-cursor")
                        sort_key = _active_sort_key(self._sort_by_updated)
                        for key in _visible_column_keys(self._columns):
                            cell = Static(
                                self._header_label(key),
                                classes=_header_cell_classes(key, sort_key=sort_key),
                                expand=key == "initial_prompt",
                                markup=False,
                            )
                            _apply_column_width(cell, key, self._column_widths)
                            yield cell

                    with VerticalScroll(classes="thread-list"):
                        if self._has_initial_threads and self._filtered_threads:
                            self._option_widgets, _ = self._create_option_widgets()
                            self._reset_row_pool()
                            yield from self._option_widgets
                        else:
                            yield self._build_empty_state()

                with Vertical(classes="thread-controls"):
                    yield Static("Options", classes="thread-controls-title")
                    # A control the source has no use for is composed and
                    # hidden, so everything that looks one up still finds it.
                    scoped = self._source.scopes_to_cwd
                    scope_label = Static(
                        "Show threads from:",
                        classes="thread-controls-label",
                        markup=False,
                    )
                    scope_label.display = scoped
                    yield scope_label
                    scope_select = ContainedSelect(
                        [
                            ("Current directory", _SCOPE_VALUE_CWD),
                            ("All directories", _SCOPE_VALUE_ALL),
                        ],
                        value=(
                            _SCOPE_VALUE_CWD
                            if self._filter_cwd is not None
                            else _SCOPE_VALUE_ALL
                        ),
                        allow_blank=False,
                        compact=True,
                        id=_SCOPE_SELECT_ID,
                        classes="thread-option-select",
                    )
                    scope_select.display = scoped
                    yield scope_select
                    yield Static(
                        "Sort threads by:",
                        classes="thread-controls-label",
                        markup=False,
                    )
                    yield ContainedSelect(
                        [
                            ("Created At", _SORT_VALUE_CREATED),
                            ("Updated At", _SORT_VALUE_UPDATED),
                        ],
                        value=(
                            _SORT_VALUE_UPDATED
                            if self._sort_by_updated
                            else _SORT_VALUE_CREATED
                        ),
                        allow_blank=False,
                        compact=True,
                        id=_SORT_SELECT_ID,
                        classes="thread-option-select",
                    )
                    names_agents = "agent_name" in self._source.columns
                    agent_label = Static(
                        "Show agent:",
                        classes="thread-controls-label",
                        markup=False,
                    )
                    agent_label.display = names_agents
                    yield agent_label
                    agent_options = self._collect_agent_options()
                    agent_value = (
                        _AGENT_VALUE_LOADING
                        if agent_options[0][1] == _AGENT_VALUE_LOADING
                        else _AGENT_VALUE_ALL
                    )
                    agent_select = ContainedSelect(
                        agent_options,
                        value=agent_value,
                        allow_blank=False,
                        compact=True,
                        id=_AGENT_SELECT_ID,
                        classes="thread-agent-select",
                    )
                    agent_select.display = names_agents
                    yield agent_select
                    with ThreadControlsScroll(
                        id=_CONTROLS_SCROLL_ID, classes="thread-controls-scroll"
                    ):
                        for key in _COLUMN_ORDER:
                            toggle = Checkbox(
                                self._source.column_labels.get(
                                    key, _COLUMN_TOGGLE_LABELS[key]
                                ),
                                self._columns.get(key, False),
                                id=self._switch_id(key),
                                classes="thread-column-toggle",
                                compact=True,
                            )
                            toggle.display = key in self._source.columns
                            yield toggle
                            if key == "updated_at":
                                relative_switch = Checkbox(
                                    "Relative Timestamps",
                                    self._relative_time,
                                    id=_RELATIVE_TIME_SWITCH_ID,
                                    classes="thread-column-toggle",
                                    compact=True,
                                )
                                relative_switch.display = (
                                    self._timestamp_columns_visible()
                                )
                                yield relative_switch
                    yield Static(
                        get_glyphs().ellipsis,
                        id=_CONTROLS_OVERFLOW_ID,
                        classes="thread-controls-overflow",
                    )

            yield Static(
                self._build_help_text(),
                classes="thread-selector-help",
                id="thread-help",
            )

    async def on_mount(self) -> None:
        """Fetch threads, configure border for ASCII terminals, and build the list."""
        if is_ascii_mode():
            container = self.query_one("#thread-selector-shell", Vertical)
            colors = theme.get_theme_colors(self)
            container.styles.border = ("ascii", colors.success)

        filter_input = self._get_filter_input()
        self._filter_focus_order()
        filter_input.focus()
        self.call_after_refresh(self._update_controls_overflow_hint)

        # Resolve the LangSmith thread URL as soon as the modal mounts. The URL
        # depends on `self._current_thread` (known at construction) plus
        # env/config, but not on the loaded thread list, so the header hyperlink
        # should not wait for the DB load to finish.
        if self._current_thread:
            self._resolve_thread_url()

        if self._has_initial_threads:
            self.call_after_refresh(self._scroll_selected_into_view)
            # Defer by one message cycle so Textual finishes processing
            # mount messages before we start the DB refresh.
            self.call_after_refresh(self._start_thread_load)
        else:
            # _load_threads replaces self._threads and schedules background
            # enrichment (message counts, initial prompts) after load
            # completes.  Launch immediately when there are no cached rows
            # to render.
            self._run_reload()

    def on_resize(self) -> None:
        """Refresh the overflow indicator when the modal is resized."""
        self.call_after_refresh(self._update_controls_overflow_hint)

    def on_thread_controls_scroll_scrolled(
        self, event: ThreadControlsScroll.Scrolled
    ) -> None:
        """Refresh the overflow indicator after the options pane scrolls."""
        event.stop()
        self.call_after_refresh(self._update_controls_overflow_hint)

    def refresh_threads(self) -> None:
        """Reload visible threads after an out-of-band metadata change."""
        self._start_thread_load()

    def action_refresh_threads(self) -> None:
        """List the threads again, as the source has them now.

        The rows stay as they are until the new listing arrives, and stay if it
        fails. The footer says a refresh is running, since a source that asks
        over the network can take a moment.
        """
        if self._confirming_delete:
            return
        self._source.forget_listing()
        self._refreshing = True
        self._update_help_text()
        self._run_reload()

    def _start_thread_load(self) -> None:
        """Launch the thread-load worker after the initial layout pass."""
        if not self.is_attached:
            return
        self._run_reload()

    def _run_reload(self) -> None:
        """Reload every loaded batch, superseding any load in flight."""
        # Cast because Textual's `WorkType` alias admits both a coroutine
        # factory and a plain callable, so the result type infers as a union.
        self._reload_worker = cast(
            "Worker[None]",
            self.run_worker(
                self._load_threads, exclusive=True, group="thread-selector-load"
            ),
        )

    def _reload_pending(self) -> bool:
        """Return whether a reload has been started and has not finished."""
        return self._reload_worker is not None and not self._reload_worker.is_finished

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter threads as user types.

        Args:
            event: The input changed event.
        """
        self._filter_text = event.value
        self._schedule_filter_and_rebuild()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle Enter key when filter input is focused.

        Args:
            event: The input submitted event.
        """
        event.stop()
        self.action_select()

    def on_descendant_focus(self) -> None:
        """Refresh the footer so the Space hint tracks the focused control."""
        self._update_help_text()

    def on_key(self, event: Key) -> None:
        """Return focus to search when letters are typed from other controls.

        Args:
            event: The key event.
        """
        if self._confirming_delete:
            return

        if event.key in {"tab", "shift+tab"} and self._is_select_expanded():
            event.prevent_default()
            event.stop()
            return

        filter_input = self._get_filter_input()
        if filter_input.has_focus:
            return

        character = event.character
        if not character or not character.isalpha():
            return

        filter_input.focus()
        filter_input.insert_text_at_cursor(character)
        self.set_timer(0.01, self._collapse_search_selection)
        event.stop()

    def _collapse_search_selection(self) -> None:
        """Place the search cursor at the end without an active selection."""
        filter_input = self._get_filter_input()
        filter_input.selection = type(filter_input.selection).cursor(
            len(filter_input.value)
        )

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        """Route relative-time and column-visibility checkbox changes.

        Args:
            event: The checkbox change event.
        """
        if event.checkbox.id == _RELATIVE_TIME_SWITCH_ID:
            if self._relative_time == event.value:
                return
            self._relative_time = event.value

            from deepagents_code.model_config import save_thread_relative_time

            self.run_worker(
                asyncio.to_thread(save_thread_relative_time, event.value),
                group="thread-selector-save",
            )
            self._schedule_list_rebuild()
            return

        column_key = self._switch_column_key(event.checkbox.id)
        if column_key is None or column_key not in self._columns:
            return
        if self._columns[column_key] == event.value:
            return

        self._columns[column_key] = event.value
        if column_key in {"created_at", "updated_at"}:
            self._sync_relative_time_visibility()
        self._apply_sort()
        self._sync_selected_index()
        self._update_help_widgets()
        if event.value and column_key in {"messages", "initial_prompt"}:
            self._schedule_checkpoint_enrichment()

        # A column the source opens with is its own choice, not a saved one.
        if column_key not in self._source.starts_with:
            from deepagents_code.model_config import save_thread_columns

            self._stored_columns[column_key] = event.value
            snapshot = dict(self._stored_columns)
            self.run_worker(
                asyncio.to_thread(save_thread_columns, snapshot),
                group="thread-selector-save",
            )
        self._schedule_list_rebuild()

    def _agent_filtered_threads(self) -> list[ThreadInfo]:
        """Return `self._threads` narrowed to the active agent filter.

        Returns:
            All threads when no agent filter is active; otherwise only threads
                whose `agent_name` (or `_UNKNOWN_AGENT_LABEL` for missing
                values) matches `self._filter_agent`.
        """
        if self._filter_agent is None:
            return list(self._threads)
        return [
            t
            for t in self._threads
            if (t.get("agent_name") or _UNKNOWN_AGENT_LABEL) == self._filter_agent
        ]

    def _update_filtered_list(self) -> None:
        """Update filtered threads based on search text using fuzzy matching."""
        base = self._agent_filtered_threads()
        query = self._filter_text.strip()
        if not query:
            self._filtered_threads = base
            self._apply_sort()
            self._sync_selected_index()
            self._column_widths = self._compute_column_widths()
            return

        tokens = query.split()
        try:
            matchers = [Matcher(token, case_sensitive=False) for token in tokens]
            scored: list[tuple[float, ThreadInfo]] = []
            for thread in base:
                search_text = self._get_search_text(thread)
                scores = [matcher.match(search_text) for matcher in matchers]
                if all(score > 0 for score in scores):
                    scored.append((min(scores), thread))
        except Exception:
            logger.warning(
                "Fuzzy matcher failed for query %r, falling back to full list",
                query,
                exc_info=True,
            )
            self._filtered_threads = base
            self._apply_sort()
            self._sync_selected_index()
            self._column_widths = self._compute_column_widths()
            return

        sort_key = _active_sort_key(self._sort_by_updated)
        self._filtered_threads = [
            thread
            for _, thread in sorted(
                scored,
                key=lambda item: (
                    item[0],
                    item[1].get(sort_key) or "",
                    item[1].get("updated_at") or "",
                    item[1]["thread_id"],
                ),
                reverse=True,
            )
        ]
        self._selected_index = 0
        self._column_widths = self._compute_column_widths()

    def _compute_column_widths(self) -> dict[str, int | None]:
        """Return effective widths for the current table state.

        Textual's `width: auto` computes per-widget widths, so this method
        derives shared widths from the visible data instead. Also populates
        `self._cell_text` as a side effect so that `ThreadOption.compose()` can
        reuse the formatted strings.

        Returns:
            Dict mapping column keys to their effective cell widths, with
                `None` for flex columns.
        """
        global _column_widths_cache  # noqa: PLW0603  # Module-level cache requires global statement

        visible_keys = _visible_column_keys(self._columns)
        visible = frozenset(visible_keys)
        fingerprint = tuple(
            (t["thread_id"], t.get("latest_checkpoint_id"), t.get("thread_name"))
            for t in self._filtered_threads
        )

        if _column_widths_cache is not None:
            fp, vis, rel, cached_widths = _column_widths_cache
            if (
                fp == fingerprint
                and vis == visible
                and rel == self._relative_time
                and self._cell_text
            ):
                return dict(cached_widths)

        # Pre-format every visible cell in one pass.
        cell_text: dict[tuple[str, str], str] = {}
        for thread in self._filtered_threads:
            tid = thread["thread_id"]
            for key in visible_keys:
                cell_text[tid, key] = _format_column_value(
                    thread, key, relative_time=self._relative_time
                )
        self._cell_text = cell_text

        # Derive auto-widths from the pre-formatted values.
        widths = dict(_COLUMN_WIDTHS)
        for key in _AUTO_WIDTH_COLUMNS:
            if key not in visible:
                continue
            header_len = cell_len(self._header_label(key))
            max_cell = max(
                (
                    cell_len(cell_text[t["thread_id"], key])
                    for t in self._filtered_threads
                ),
                default=0,
            )
            widths[key] = max(header_len, max_cell) + _CELL_PADDING_RIGHT

        _column_widths_cache = (fingerprint, visible, self._relative_time, widths)
        return widths

    @staticmethod
    def _get_search_text(thread: ThreadInfo) -> str:
        """Build searchable text from thread fields.

        The result is capped at `_MAX_SEARCH_TEXT_LEN` characters so that
        Textual's fuzzy `Matcher` (which uses recursive backtracking) does
        not hit exponential performance on long initial prompts with
        repeated characters.

        Args:
            thread: Thread metadata.

        Returns:
            Concatenated searchable string, truncated to a safe length.
        """
        # Include both the raw cwd and the home-collapsed display form so a
        # user typing either "/Users/chesar/foo" or "~/foo" matches the row.
        format_path, _, _ = _get_format_fns()
        cwd = thread.get("cwd") or ""
        parts = [
            thread.get("thread_name") or "",
            thread["thread_id"],
            thread.get("agent_name") or "",
            thread.get("git_branch") or "",
            cwd,
            format_path(cwd) if cwd else "",
            thread.get("initial_prompt") or "",
        ]
        text = " ".join(parts)
        return text[:_MAX_SEARCH_TEXT_LEN]

    def _schedule_filter_and_rebuild(self) -> None:
        """Queue a filter + rebuild, coalescing rapid keystrokes."""
        self.run_worker(
            self._filter_and_build,
            exclusive=True,
            group="thread-selector-render",
        )

    async def _filter_and_build(self) -> None:
        """Run fuzzy filtering in a thread then rebuild the list."""
        query = self._filter_text.strip()
        threads = self._agent_filtered_threads()
        sort_by_updated = self._sort_by_updated

        filtered = await asyncio.to_thread(
            self._compute_filtered, query, threads, sort_by_updated
        )
        self._filtered_threads = filtered
        if query:
            self._selected_index = 0
        else:
            self._sync_selected_index()
        self._column_widths = self._compute_column_widths()
        if not await self._show_filtered_rows():
            await self._build_list(recompute_widths=False)

    @staticmethod
    def _compute_filtered(
        query: str,
        threads: list[ThreadInfo],
        sort_by_updated: bool,
    ) -> list[ThreadInfo]:
        """Compute filtered thread list off the main thread.

        Args:
            query: Current search query text.
            threads: Agent-pre-filtered thread list snapshot.
            sort_by_updated: Whether to sort by `updated_at`.

        Returns:
            Filtered and sorted thread list.
        """
        sort_key = _active_sort_key(sort_by_updated)

        if not query:
            result = list(threads)
            result.sort(key=lambda t: t.get(sort_key) or "", reverse=True)
            return result

        tokens = query.split()
        try:
            matchers = [Matcher(token, case_sensitive=False) for token in tokens]
            scored: list[tuple[float, ThreadInfo]] = []
            for thread in threads:
                search_text = ThreadSelectorScreen._get_search_text(thread)
                scores = [matcher.match(search_text) for matcher in matchers]
                if all(score > 0 for score in scores):
                    scored.append((min(scores), thread))
        except Exception:
            logger.warning(
                "Fuzzy matcher failed for query %r, falling back to full list",
                query,
                exc_info=True,
            )
            result = list(threads)
            result.sort(key=lambda t: t.get(sort_key) or "", reverse=True)
            return result

        return [
            thread
            for _, thread in sorted(
                scored,
                key=lambda item: (
                    item[0],
                    item[1].get(sort_key) or "",
                    item[1].get("updated_at") or "",
                    item[1]["thread_id"],
                ),
                reverse=True,
            )
        ]

    def _schedule_list_rebuild(self) -> None:
        """Queue a list rebuild, coalescing rapid updates."""
        self.run_worker(
            self._build_list,
            exclusive=True,
            group="thread-selector-render",
        )

    def _pending_checkpoint_fields(self) -> tuple[bool, bool]:
        """Return which visible checkpoint-derived fields still need loading."""
        load_counts = self._columns.get("messages", False) and any(
            "message_count" not in thread for thread in self._threads
        )
        load_prompts = self._columns.get("initial_prompt", False) and any(
            "initial_prompt" not in thread for thread in self._threads
        )
        return load_counts, load_prompts

    async def _populate_visible_checkpoint_details(self) -> tuple[bool, bool]:
        """Load any still-missing checkpoint-derived fields for visible columns.

        Returns:
            Tuple indicating whether message counts and prompts were requested.
        """
        load_counts, load_prompts = self._pending_checkpoint_fields()
        if not load_counts and not load_prompts:
            return False, False

        await self._source.load_details(
            self._threads,
            message_counts=load_counts,
            initial_prompts=load_prompts,
        )
        return load_counts, load_prompts

    def _schedule_checkpoint_enrichment(self) -> None:
        """Schedule one checkpoint-enrichment pass for missing row fields."""
        has_missing_counts, has_missing_prompts = self._pending_checkpoint_fields()
        if not has_missing_counts and not has_missing_prompts:
            return
        self.run_worker(
            self._load_checkpoint_details,
            exclusive=True,
            group="thread-selector-checkpoints",
        )

    @staticmethod
    def _threads_match(old: list[ThreadInfo], new: list[ThreadInfo]) -> bool:
        """Check whether thread IDs, checkpoints, and names match in order.

        Args:
            old: Previous thread list.
            new: Fresh thread list.

        Returns:
            True if both lists have identical thread IDs, checkpoints, and names.
        """
        if len(old) != len(new):
            return False
        for a, b in zip(old, new, strict=True):
            if a["thread_id"] != b["thread_id"]:
                return False
            if a.get("latest_checkpoint_id") != b.get("latest_checkpoint_id"):
                return False
            if a.get("thread_name") != b.get("thread_name"):
                return False
        return True

    async def _fetch_window(self, limit: int) -> list[ThreadInfo]:
        """Fetch one row past `limit` so the caller can tell if more exist.

        Args:
            limit: Number of rows in the loaded window.

        Returns:
            Up to `limit + 1` threads in the active sort order.
        """
        sort_by = "updated" if self._sort_by_updated else "created"
        return await self._source.fetch(
            limit + 1, sort_by=sort_by, cwd=self._filter_cwd
        )

    async def _load_threads(self) -> None:
        """Reload every loaded batch, then kick off background enrichment."""
        try:
            threads = await self._fetch_window(self._loaded_limit)
            await self._apply_window_or_restore(threads, self._loaded_limit)
        except Exception as exc:
            # Any failure (I/O, a malformed row, a render error) must mark the
            # load complete and surface it: otherwise the picker stays stuck on
            # "Loading threads..." or the worker error exits the app.
            # CancelledError is a BaseException and is intentionally not caught
            # here, so a superseding exclusive worker keeps ownership of the flag.
            logger.exception("Failed to load threads for thread selector")
            self._refresh_ended()
            await self._report_load_failure(exc)
            return
        self._refresh_ended()
        self._shown_sort_by_updated = self._sort_by_updated
        self._shown_filter_cwd = self._filter_cwd

    def _refresh_ended(self) -> None:
        """Stop saying a refresh is running once its load has ended.

        A load superseded by a newer one does not get here, so the footer
        keeps saying so until the newer load ends.
        """
        if self._refreshing:
            self._refreshing = False
            self._update_help_text()

    async def _report_load_failure(self, exc: Exception) -> None:
        """Show a failed load; after the first disk load, keep the rows shown.

        Args:
            exc: The error from the fetch.
        """
        if self._disk_load_complete:
            # A sort, scope, or refresh reload: the shown rows are still usable.
            message = f"Could not reload threads: {_error_detail(exc)}"
            if self._revert_to_shown_settings():
                message += ". Kept the previous sort and directory."
            self.notify(message, severity="error", markup=False)
            return
        self._disk_load_complete = True
        await self._show_mount_error(str(exc))

    def _revert_to_shown_settings(self) -> bool:
        """Put the sort and scope controls back to match the shown rows.

        Also saves the restored settings, so the next picker opens with them.

        Returns:
            Whether any setting changed.
        """
        changed = False
        if self._sort_by_updated != self._shown_sort_by_updated:
            self._sort_by_updated = self._shown_sort_by_updated
            sort = _SORT_VALUE_UPDATED if self._sort_by_updated else _SORT_VALUE_CREATED
            self._set_select_quietly(_SORT_SELECT_ID, sort)
            self._persist_sort_order(sort)
            changed = True
        if self._filter_cwd != self._shown_filter_cwd:
            self._filter_cwd = self._shown_filter_cwd
            scope = _SCOPE_VALUE_ALL if self._filter_cwd is None else _SCOPE_VALUE_CWD
            self._set_select_quietly(_SCOPE_SELECT_ID, scope)
            self._persist_scope(scope)
            changed = True
        if changed:
            self._update_help_widgets()
        return changed

    def _set_select_quietly(self, select_id: str, value: str) -> None:
        """Set a dropdown without re-running its change handler.

        Args:
            select_id: ID of the `Select` widget.
            value: Option value to show.
        """
        try:
            select = self._get_select(select_id)
        except NoMatches:
            return
        with self.prevent(Select.Changed):
            select.value = value

    async def _apply_window_or_restore(
        self, threads: list[ThreadInfo], limit: int, *, load_more: bool = False
    ) -> None:
        """Run `_apply_window`, undoing its state changes if it raises.

        Args:
            threads: Rows from `_fetch_window(limit)`.
            limit: Number of rows in the loaded window.
            load_more: Whether this extends the shown rows.
        """
        snapshot = self._snapshot_window()
        try:
            await self._apply_window(threads, limit, load_more=load_more)
        except BaseException:
            # Also undo on cancellation: a superseding load can cancel this
            # worker while it waits for row details, after the rows were
            # replaced but before they render.
            self._restore_window(snapshot)
            raise

    def _snapshot_window(self) -> _WindowSnapshot:
        """Capture the state that `_apply_window` replaces.

        Returns:
            Copies of the rows and the cursor and pagination state.
        """
        return _WindowSnapshot(
            threads=list(self._threads),
            filtered_threads=list(self._filtered_threads),
            selected_index=self._selected_index,
            has_more=self._has_more,
            loaded_limit=self._loaded_limit,
            disk_load_complete=self._disk_load_complete,
        )

    def _restore_window(self, snapshot: _WindowSnapshot) -> None:
        """Undo a window whose render failed so the rows match the state again.

        Args:
            snapshot: State from before the failed `_apply_window`.
        """
        self._threads = snapshot.threads
        self._filtered_threads = snapshot.filtered_threads
        self._selected_index = snapshot.selected_index
        self._has_more = snapshot.has_more
        self._loaded_limit = snapshot.loaded_limit
        self._disk_load_complete = snapshot.disk_load_complete
        if self._disk_load_complete:
            # The render may have removed rows. Before the first disk load,
            # the mount error replaces the list instead.
            self._schedule_list_rebuild()

    async def _apply_window(
        self, threads: list[ThreadInfo], limit: int, *, load_more: bool = False
    ) -> None:
        """Render a fetched window and schedule background enrichment.

        Args:
            threads: Rows from `_fetch_window(limit)`.
            limit: Number of rows in the loaded window.
            load_more: Whether this extends the shown rows. Keeps the
                highlighted row and skips lookups that do not change between
                batches. A reload keeps the highlight too once it has been
                moved off the row the list opens on.
        """
        old_threads = list(self._threads)

        self._loaded_limit = limit
        self._has_more = len(threads) > limit
        self._threads = threads[:limit]
        self._disk_load_complete = True
        self._source.apply_known_details(self._threads)
        await self._preload_window_details(load_more=load_more)
        # Read after the wait above: the shown rows take keys until here, and
        # the filtered rows still describe them. A highlight off the row the
        # list opens on was moved there, so a reload must not take it back.
        selected_id = self._selected_thread_id()
        selected_index = self._selected_index
        moved = selected_index != self._opening_index()
        self._update_filtered_list()
        self._sync_selected_index()
        if self._refresh_agent_select_options():
            self._update_filtered_list()
            self._sync_selected_index()
        if load_more or moved:
            self._select_thread_id(selected_id, selected_index)
        await self._render_window(old_threads)

        self._schedule_checkpoint_enrichment()

        if self._current_thread and not load_more:
            self._resolve_thread_url()

    async def _preload_window_details(self, *, load_more: bool) -> None:
        """Load row details and agent names before a window renders.

        A reload of prefetched rows skips the row details; background
        enrichment fills them in after the render.

        Args:
            load_more: Whether this extends the shown rows. Agent names do not
                change between batches, so a batch skips the scan. A batch
                waits a bounded time for row details so its rows do not
                render with "Loading" cells that fill in a moment later.
        """
        if load_more or not self._has_initial_threads:
            await self._preload_checkpoint_details(bounded=load_more)
        try:
            if not load_more:
                await self._load_available_agent_names()
        except Exception:
            # The configured-agent scan is non-essential: a failure here must
            # not strand the picker by skipping the filter refresh, DOM build,
            # and checkpoint enrichment that follow. `get_available_agent_names`
            # already absorbs expected filesystem errors; this guards anything
            # unexpected that escapes it.
            logger.warning(
                "Could not load configured agent names for thread selector",
                exc_info=True,
            )

    async def _preload_checkpoint_details(self, *, bounded: bool) -> None:
        """Load missing row details before a render; failures only log.

        Args:
            bounded: Whether to stop waiting after
                `_LOAD_MORE_DETAILS_TIMEOUT`. On timeout the rows render as
                they are and background enrichment fills in the rest.
        """
        timeout = _LOAD_MORE_DETAILS_TIMEOUT if bounded else None
        deadline = asyncio.timeout(timeout)
        try:
            async with deadline:
                await self._populate_visible_checkpoint_details()
        except OSError, sqlite3.Error:
            # `TimeoutError` is an `OSError`, so check that it is our deadline.
            if deadline.expired():
                logger.debug(
                    "Timed out preloading checkpoint details for thread selector"
                )
                return
            logger.debug(
                "Could not preload checkpoint details for thread selector",
                exc_info=True,
            )
        except Exception:
            logger.warning(
                "Unexpected error preloading checkpoint details for thread selector",
                exc_info=True,
            )

    async def _render_window(self, old_threads: list[ThreadInfo]) -> None:
        """Update the rows in place when they are unchanged, else rebuild.

        Args:
            old_threads: Rows shown before the fetch.
        """
        # Short-circuit: when the fresh data matches what is already rendered,
        # update widget references and cell labels without tearing down the DOM.
        # Callers pass at most one batch of initial rows, so the first load often
        # matches them and the pagination row is added here, not in a rebuild.
        if not (
            self._has_initial_threads
            and self._option_widgets
            and self._threads_match(old_threads, self._filtered_threads)
        ):
            await self._build_list()
            return
        for widget, thread in zip(
            self._option_widgets, self._filtered_threads, strict=True
        ):
            widget.thread = thread
        self._refresh_cell_labels()
        await self._sync_load_more_row()
        # The cursor may have moved while the rows stayed in place.
        for index, row in enumerate(self._selection_rows()):
            selected = index == self._selected_index
            if row.has_class("thread-option-selected") != selected:
                row.set_selected(selected)

    def _notify_load_more_failed(self, exc: Exception, *, retryable: bool) -> None:
        """Tell the user a "Load more" batch failed; the loaded rows stay.

        Args:
            exc: The error from the batch.
            retryable: Whether the error is an I/O error that a retry can fix.
        """
        detail = _error_detail(exc)
        message = (
            f'Could not load more threads: {detail}. Select "Load more" to retry.'
            if retryable
            else f"Unexpected error loading more threads: {detail}"
        )
        self.notify(message, severity="error", markup=False)

    async def _load_checkpoint_details(self) -> None:
        """Populate checkpoint-derived thread fields in one background pass."""
        if not self._threads:
            return

        try:
            _, load_prompts = await self._populate_visible_checkpoint_details()
        except OSError, sqlite3.Error:
            logger.debug(
                "Could not load checkpoint details for thread selector",
                exc_info=True,
            )
            return
        except Exception:
            logger.warning(
                "Unexpected error loading checkpoint details for thread selector",
                exc_info=True,
            )
            return

        if load_prompts and self._filter_text.strip():
            # Prompts may affect fuzzy match results; rebuild the filtered
            # list but preserve the user's cursor position.
            saved_tid = self._selected_thread_id()
            was_load_more = self._load_more_selected()
            self._update_filtered_list()
            if was_load_more and self._has_more:
                self._selected_index = len(self._filtered_threads)
            elif saved_tid is not None:
                self._select_thread_id(saved_tid, self._selected_index)
            self._schedule_list_rebuild()
        else:
            self._refresh_cell_labels()

    def _refresh_cell_labels(self) -> None:
        """Update visible cell text in-place without rebuilding the DOM."""
        visible_keys = _visible_column_keys(self._columns)

        # Recompute because thread data may have changed since
        # _compute_column_widths populated the cache.
        cell_text: dict[tuple[str, str], str] = {}
        for thread in self._filtered_threads:
            tid = thread["thread_id"]
            for key in visible_keys:
                cell_text[tid, key] = _format_column_value(
                    thread, key, relative_time=self._relative_time
                )
        self._cell_text = cell_text

        for widget in self._option_widgets:
            widget.update_cells(cell_text)

    def _resolve_thread_url(self) -> None:
        """Start exclusive background worker to resolve LangSmith thread URL."""
        self.run_worker(
            self._fetch_thread_url, exclusive=True, group="thread-selector-url"
        )

    async def _fetch_thread_url(self) -> None:
        """Resolve the LangSmith URL and update the title with a clickable link."""
        if not self._current_thread:
            return
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            thread_url = await asyncio.wait_for(
                self._source.thread_url(self._current_thread),
                timeout=_URL_FETCH_TIMEOUT,
            )
        except TimeoutError, OSError:
            logger.debug(
                "Could not resolve LangSmith thread URL for '%s'",
                self._current_thread,
                exc_info=True,
            )
            return
        except Exception:
            logger.debug(
                "Unexpected error resolving LangSmith thread URL for '%s'",
                self._current_thread,
                exc_info=True,
            )
            return
        if loop.time() - started >= _URL_FETCH_TIMEOUT:
            logger.debug(
                "LangSmith thread URL for '%s' resolved after the timeout deadline",
                self._current_thread,
            )
            return
        if thread_url:
            try:
                title_widget = self.query_one("#thread-title", Static)
                title_widget.update(self._build_title(thread_url))
            except NoMatches:
                logger.debug(
                    "Title widget #thread-title not found; "
                    "thread selector may have been dismissed during URL resolution"
                )

    async def _show_mount_error(self, detail: str) -> None:
        """Display an error message inside the thread list and refocus.

        Args:
            detail: Human-readable error detail to show.
        """
        try:
            async with self._render_lock:
                scroll = self.query_one(".thread-list", VerticalScroll)
                await scroll.remove_children()
                # Drop the removed rows so keys cannot act on them.
                self._filtered_threads = []
                self._option_widgets = []
                self._row_pool = {}
                self._load_more_row = None
                self._has_more = False
                await scroll.mount(
                    Static(
                        Content.from_markup(
                            "[red]Failed to load threads: $detail. "
                            "Press Esc to close.[/red]",
                            detail=detail,
                        ),
                        classes="thread-empty",
                    )
                )
        except Exception:
            logger.warning(
                "Could not display error message in thread selector UI",
                exc_info=True,
            )
        self.focus()

    def _build_empty_state(self) -> Static:
        """Build the empty-list placeholder.

        Shows "Loading threads..." while the disk load is still pending so the
        picker never claims "No threads found" before the query completes.

        Returns:
            The placeholder `Static` widget to mount in the thread list.
        """
        if not self._disk_load_complete:
            return Static(
                Content.styled("Loading threads...", "dim"),
                classes="thread-empty",
                id="thread-loading",
            )
        # Older threads are not loaded yet, so a match may exist past "Load more".
        message = "No matching threads loaded" if self._has_more else "No threads found"
        return Static(
            Content.styled(message, "dim"),
            classes="thread-empty",
        )

    async def _build_list(self, *, recompute_widths: bool = True) -> None:
        """Build the thread option widgets.

        Args:
            recompute_widths: Whether to recalculate shared column widths first.
        """
        expanded_select_id = self._expanded_select_id()
        async with self._render_lock:
            try:
                scroll = self.query_one(".thread-list", VerticalScroll)
            except NoMatches:
                return

            if recompute_widths:
                self._column_widths = self._compute_column_widths()
            with self.app.batch_update():
                self._option_widgets = []
                self._row_pool = {}
                self._load_more_row = None
                await scroll.remove_children()
                self._update_help_widgets()

                self._option_widgets, selected_widget = self._create_option_widgets()
                self._reset_row_pool()
                if self._option_widgets:
                    await scroll.mount(*self._option_widgets)
                else:
                    await scroll.mount(self._build_empty_state())
                if self._has_more:
                    self._load_more_row = self._build_load_more_row()
                    await scroll.mount(self._load_more_row)

        self._after_list_render(
            expanded_select_id, scroll_to_selected=selected_widget is not None
        )

    def _after_list_render(
        self, expanded_select_id: str | None, *, scroll_to_selected: bool
    ) -> None:
        """Restore focus or scroll position after the list changes.

        Args:
            expanded_select_id: Dropdown that was open before the render.
            scroll_to_selected: Whether a thread row holds the selection.
        """
        if expanded_select_id is not None:
            self.call_after_refresh(
                lambda: self._restore_expanded_select_focus(expanded_select_id)
            )
        elif scroll_to_selected:
            self.call_after_refresh(self._scroll_selected_into_view)

    def _reset_row_pool(self) -> None:
        """Make the freshly built thread rows the only reusable rows."""
        self._row_pool = {row.thread_id: row for row in self._option_widgets}

    async def _show_filtered_rows(self) -> bool:
        """Show the filtered threads by reusing the mounted rows.

        Remounting every row costs a few milliseconds per row, which made each
        search keystroke lag. Rows that already exist are toggled and reordered
        in place; only threads without a row are mounted.

        Returns:
            `False` when the list needs a full rebuild instead.
        """
        expanded_select_id = self._expanded_select_id()
        async with self._render_lock:
            try:
                scroll = self.query_one(".thread-list", VerticalScroll)
            except NoMatches:
                return True
            if self._has_more != (self._load_more_row is not None):
                return False
            with self.app.batch_update():
                await self._mount_missing_rows(scroll)
                await self._sync_empty_state(scroll)
                self._place_filtered_rows(scroll)
                self._update_help_widgets()
        self._after_list_render(
            expanded_select_id,
            scroll_to_selected=self._selected_index < len(self._option_widgets),
        )
        return True

    async def _mount_missing_rows(self, scroll: VerticalScroll) -> None:
        """Mount rows for filtered threads that have no row yet.

        Args:
            scroll: The thread list container.
        """
        rows = [
            self._create_option_widget(thread, index)
            for index, thread in enumerate(self._filtered_threads)
            if thread["thread_id"] not in self._row_pool
        ]
        if not rows:
            return
        # Track the rows before awaiting so a cancelled render cannot leave
        # mounted rows that later renders never hide.
        self._row_pool.update((row.thread_id, row) for row in rows)
        await scroll.mount(*rows)

    async def _sync_empty_state(self, scroll: VerticalScroll) -> None:
        """Replace any placeholder, and show one when nothing matches.

        Args:
            scroll: The thread list container.
        """
        stale = scroll.query_children(".thread-empty")
        if stale:
            await stale.remove()
        if not self._filtered_threads:
            await scroll.mount(self._build_empty_state())

    def _place_filtered_rows(self, scroll: VerticalScroll) -> None:
        """Show the filtered rows in order and hide the rest.

        Args:
            scroll: The thread list container.
        """
        shown = [self._row_pool[t["thread_id"]] for t in self._filtered_threads]
        for index, (row, thread) in enumerate(
            zip(shown, self._filtered_threads, strict=True)
        ):
            row.update_row(
                thread,
                index,
                selected=index == self._selected_index,
                column_widths=self._column_widths,
                cell_text=self._cell_text,
            )
        shown_ids = {row.thread_id for row in shown}
        for thread_id, row in self._row_pool.items():
            row.display = thread_id in shown_ids
        self._option_widgets = shown
        if self._load_more_row is not None:
            self._load_more_row.set_selected(self._load_more_selected())
        # Hidden rows and placeholders sort after the shown rows; the stable
        # sort keeps them in place relative to each other.
        rank = {id(row): index for index, row in enumerate(shown)}
        scroll.sort_children(
            key=lambda w: (w is self._load_more_row, rank.get(id(w), len(rank)))
        )

    def _build_load_more_row(self) -> LoadMoreThreads:
        """Build the pagination row, highlighted when it holds the selection.

        Returns:
            The unmounted "Load more" row.
        """
        row = LoadMoreThreads(id="thread-load-more", classes="thread-option")
        row.set_loading(self._loading_more)
        row.set_selected(self._load_more_selected())
        return row

    async def _sync_load_more_row(self) -> None:
        """Mount or remove the pagination row without rebuilding thread rows."""
        if self._has_more == (self._load_more_row is not None):
            return
        async with self._render_lock:
            # A rebuild that held the lock may have synced the row already.
            if self._has_more == (self._load_more_row is not None):
                return
            if self._load_more_row is not None:
                await self._load_more_row.remove()
                self._load_more_row = None
            else:
                try:
                    scroll = self.query_one(".thread-list", VerticalScroll)
                except NoMatches:
                    return
                self._load_more_row = self._build_load_more_row()
                await scroll.mount(self._load_more_row)
        self._update_help_text()

    def _create_option_widgets(self) -> tuple[list[ThreadOption], ThreadOption | None]:
        """Build option widgets from filtered threads without mounting.

        Returns:
            Tuple of all option widgets and the currently selected widget.
        """
        widgets = [
            self._create_option_widget(thread, index)
            for index, thread in enumerate(self._filtered_threads)
        ]
        selected_widget = (
            widgets[self._selected_index]
            if self._selected_index < len(widgets)
            else None
        )
        return widgets, selected_widget

    def _create_option_widget(self, thread: ThreadInfo, index: int) -> ThreadOption:
        """Build one unmounted thread row.

        Args:
            thread: Thread metadata for the row.
            index: The row's index in the filtered list.

        Returns:
            The thread row widget.
        """
        is_current = thread["thread_id"] == self._current_thread
        is_selected = index == self._selected_index

        classes = "thread-option"
        if is_selected:
            classes += " thread-option-selected"
        if is_current:
            classes += " thread-option-current"

        return ThreadOption(
            thread=thread,
            index=index,
            columns=self._columns,
            column_widths=self._column_widths,
            selected=is_selected,
            current=is_current,
            relative_time=self._relative_time,
            cell_text=self._cell_text or None,
            classes=classes,
        )

    def _scroll_selected_into_view(self) -> None:
        """Scroll selected option into view without animation."""
        rows = self._selection_rows()
        if self._selected_index >= len(rows):
            return
        try:
            scroll = self.query_one(".thread-list", VerticalScroll)
        except NoMatches:
            return

        if self._selected_index == 0:
            scroll.scroll_home(animate=False)
        else:
            rows[self._selected_index].scroll_visible(animate=False)

    def _update_help_widgets(self) -> None:
        """Update visible header and help text after state changes."""
        self._schedule_header_rebuild()
        self.call_after_refresh(self._update_controls_overflow_hint)
        self._update_help_text()

    def _update_help_text(self) -> None:
        """Refresh the footer help text for the current selection."""
        try:
            help_widget = self.query_one("#thread-help", Static)
            help_widget.update(self._build_help_text())
        except NoMatches:
            logger.debug("Help widget #thread-help not found during update")

    def _update_controls_overflow_hint(self) -> None:
        """Show an ellipsis when the options pane has hidden rows below."""
        try:
            scroll = self.query_one(f"#{_CONTROLS_SCROLL_ID}", VerticalScroll)
            hint = self.query_one(f"#{_CONTROLS_OVERFLOW_ID}", Static)
        except NoMatches:
            return

        hint.display = scroll.scroll_y < scroll.max_scroll_y

    def _schedule_header_rebuild(self) -> None:
        """Queue a header rebuild to reflect column/sort changes."""
        self.run_worker(
            self._rebuild_header,
            exclusive=True,
            group="thread-selector-header",
        )

    async def _rebuild_header(self) -> None:
        """Replace header cells to match current visible columns."""
        try:
            header = self.query_one("#thread-header", Horizontal)
        except NoMatches:
            return
        sort_key = _active_sort_key(self._sort_by_updated)
        self._column_widths = self._compute_column_widths()
        with self.app.batch_update():
            await header.remove_children()
            cells: list[Static] = [Static("", classes="thread-cell thread-cell-cursor")]
            for key in _visible_column_keys(self._columns):
                cell = Static(
                    self._header_label(key),
                    classes=_header_cell_classes(key, sort_key=sort_key),
                    expand=key == "initial_prompt",
                    markup=False,
                )
                _apply_column_width(cell, key, self._column_widths)
                cells.append(cell)
            await header.mount(*cells)

    def _apply_sort(self) -> None:
        """Sort filtered threads by the active sort key."""
        key = _active_sort_key(self._sort_by_updated)
        self._filtered_threads.sort(
            key=lambda thread: thread.get(key) or "", reverse=True
        )

    def _selection_rows(self) -> list[ThreadOption | LoadMoreThreads]:
        """Return the thread rows followed by the pagination action."""
        rows: list[ThreadOption | LoadMoreThreads] = list(self._option_widgets)
        if self._load_more_row is not None:
            rows.append(self._load_more_row)
        return rows

    def on_load_more_threads_requested(self) -> None:
        """Fetch another batch without dismissing the picker."""
        # A pending reload replaces the window anyway; a batch now would cancel
        # it and leave the shown sort and scope out of date.
        if self._loading_more or not self._has_more or self._reload_pending():
            return
        self.run_worker(
            self._load_more_threads, exclusive=True, group="thread-selector-load"
        )

    def _set_loading_more(self, loading: bool) -> None:
        """Track an in-flight batch and show it on the "Load more" row."""
        self._loading_more = loading
        if self._load_more_row is not None:
            self._load_more_row.set_loading(loading)

    async def _load_more_threads(self) -> None:
        """Expand the loaded window; a failed fetch keeps the rows shown."""
        # Set the flag inside the worker: a worker cancelled before it starts
        # never reaches `finally`, so a flag set by the caller would stick.
        self._set_loading_more(True)
        limit = self._loaded_limit + self._batch_size
        try:
            threads = await self._fetch_window(limit)
            # Inside the `try`: a worker error would otherwise exit the app.
            await self._apply_window_or_restore(threads, limit, load_more=True)
        except (OSError, sqlite3.Error) as exc:
            logger.exception("Failed to load more threads for thread selector")
            self._notify_load_more_failed(exc, retryable=True)
        except Exception as exc:
            logger.exception(
                "Unexpected error loading more threads for thread selector"
            )
            self._notify_load_more_failed(exc, retryable=False)
        finally:
            self._set_loading_more(False)

    def _move_selection(self, delta: int) -> None:
        """Move selection by delta, updating only the affected rows.

        Args:
            delta: Positions to move (negative for up, positive for down).
        """
        rows = self._selection_rows()
        if not rows:
            return

        count = len(rows)
        old_index = self._selected_index
        was_load_more = self._load_more_selected()
        new_index = (old_index + delta) % count
        self._selected_index = new_index

        rows[old_index].set_selected(False)
        rows[new_index].set_selected(True)
        if self._load_more_selected() != was_load_more:
            self._update_help_text()

        if new_index == 0:
            scroll = self.query_one(".thread-list", VerticalScroll)
            scroll.scroll_home(animate=False)
        else:
            # Wrapping jumps the full list, so an animated scroll would sweep
            # through every row; snap instead.
            wrapped = new_index != old_index + delta
            rows[new_index].scroll_visible(animate=not wrapped)

    def action_move_up(self) -> None:
        """Move selection up."""
        if self._confirming_delete:
            return
        self._move_selection(-1)

    def action_move_down(self) -> None:
        """Move selection down."""
        if self._confirming_delete:
            return
        self._move_selection(1)

    def _visible_page_size(self) -> int:
        """Return the number of thread options that fit in one visual page.

        Returns:
            Number of thread options per page, at least 1.
        """
        default_page_size = 10
        try:
            scroll = self.query_one(".thread-list", VerticalScroll)
            height = scroll.size.height
        except NoMatches:
            logger.debug(
                "Thread list widget not found in _visible_page_size; "
                "using default page size %d",
                default_page_size,
            )
            return default_page_size
        if height <= 0:
            return default_page_size
        return max(1, height)

    def action_page_up(self) -> None:
        """Move selection up by one visible page."""
        if self._confirming_delete or not self._selection_rows():
            return
        page = self._visible_page_size()
        target = max(0, self._selected_index - page)
        delta = target - self._selected_index
        if delta != 0:
            self._move_selection(delta)

    def action_page_down(self) -> None:
        """Move selection down by one visible page."""
        count = len(self._selection_rows())
        if self._confirming_delete or not count:
            return
        page = self._visible_page_size()
        target = min(count - 1, self._selected_index + page)
        delta = target - self._selected_index
        if delta != 0:
            self._move_selection(delta)

    def action_select(self) -> None:
        """Confirm the highlighted thread and dismiss the selector."""
        if self._confirming_delete:
            return
        if self._is_select_expanded():
            self._select_expanded_highlight()
            return
        if self._open_focused_select():
            return
        if self._load_more_selected():
            self.on_load_more_threads_requested()
            return
        thread_id = self._selected_thread_id()
        if thread_id is not None:
            self._select_thread(thread_id)

    def _select_thread(self, thread_id: str) -> None:
        if self._validate_selection is not None:
            try:
                self._validate_selection(thread_id)
            except (OSError, RuntimeError) as exc:
                self.notify(str(exc), severity="error", markup=False)
                return
        self.dismiss(thread_id)

    def action_copy_thread_id(self) -> None:
        """Copy the highlighted thread ID without dismissing the selector."""
        thread_id = self._selected_thread_id()
        if self._confirming_delete or thread_id is None:
            return
        from deepagents_code.clipboard import copy_text_with_feedback

        copy_text_with_feedback(
            self.app,
            thread_id,
            failure_noun="selection",
            success_message="Thread ID copied to clipboard",
        )

    def action_focus_next_filter(self) -> None:
        """Move focus through the filter and column-toggle controls."""
        if self._confirming_delete:
            return
        if self._is_select_expanded():
            return
        controls = self._filter_focus_order()
        focused = self.focused
        if focused not in controls:
            controls[0].focus()
            return

        index = controls.index(cast("Input | Checkbox | Select[str]", focused))
        controls[(index + 1) % len(controls)].focus()

    def action_focus_previous_filter(self) -> None:
        """Move focus backward through the filter and column-toggle controls."""
        if self._confirming_delete:
            return
        if self._is_select_expanded():
            return
        controls = self._filter_focus_order()
        focused = self.focused
        if focused not in controls:
            controls[-1].focus()
            return

        index = controls.index(cast("Input | Checkbox | Select[str]", focused))
        controls[(index - 1) % len(controls)].focus()

    def on_select_changed(self, event: Select.Changed) -> None:
        """Handle the scope, sort, and agent `Select` dropdowns in the Options panel.

        The agent branch updates the in-memory `_filter_agent` and re-filters
        the loaded threads without re-querying the database; selecting the
        "All agents" sentinel (`_AGENT_VALUE_ALL`) clears the filter. The scope
        branch mirrors Claude Code's `/resume`: the picker is scoped to the
        current working directory by default, and choosing "All directories"
        widens the view to threads from every cwd (which does re-query).

        Args:
            event: The `Select.Changed` message; `event.select.id` selects the
                branch and `event.value` carries the new selection.
        """
        if event.select.id == _AGENT_SELECT_ID:
            if self._confirming_delete:
                return
            if event.value == _AGENT_VALUE_LOADING:
                return
            new_agent = None if event.value == _AGENT_VALUE_ALL else str(event.value)
            if new_agent == self._filter_agent:
                return
            self._filter_agent = new_agent
            self._schedule_filter_and_rebuild()
            return

        if self._confirming_delete:
            return
        if event.select.id == _SORT_SELECT_ID:
            self._apply_sort_selection(event.value == _SORT_VALUE_UPDATED)
            return
        if event.select.id != _SCOPE_SELECT_ID:
            return

        if event.value == _SCOPE_VALUE_CWD:
            new_cwd = _safe_cwd_string()
            if new_cwd is None:
                # Working directory is gone or unreadable. Tell the user
                # rather than silently re-querying with no filter.
                self.app.notify(
                    "Could not determine the current working directory; "
                    "showing all directories instead.",
                    severity="warning",
                    markup=False,
                )
        else:
            new_cwd = None
        self._persist_scope(
            _SCOPE_VALUE_CWD if event.value == _SCOPE_VALUE_CWD else _SCOPE_VALUE_ALL
        )
        if new_cwd == self._filter_cwd:
            return
        self._filter_cwd = new_cwd
        self._update_help_widgets()
        self._run_reload()

    def _apply_sort_selection(self, sort_by_updated: bool) -> None:
        """Re-sort the picker when the sort dropdown selection changes.

        Args:
            sort_by_updated: Sort by `updated_at` when `True`, else `created_at`.
        """
        if self._sort_by_updated == sort_by_updated:
            return
        self._sort_by_updated = sort_by_updated
        self._update_help_widgets()
        if self._has_more or not self._disk_load_complete or self._reload_pending():
            # The loaded rows are only the top of the old order, or a fetch in
            # the old order is still running. Re-fetch so the window and any
            # later "Load more" use the new order.
            self._start_thread_load()
        else:
            self._apply_sort()
            self._shown_sort_by_updated = sort_by_updated
            self._sync_selected_index()
            self._schedule_list_rebuild()
        self._persist_sort_order(
            _SORT_VALUE_UPDATED if sort_by_updated else _SORT_VALUE_CREATED
        )

    def _persist_scope(self, scope: str) -> None:
        """Save directory-scope preference to config, notifying on failure."""

        async def _save() -> None:
            from deepagents_code.model_config import save_thread_scope

            ok = await asyncio.to_thread(save_thread_scope, scope)
            if not ok:
                self.app.notify("Could not save scope preference", severity="warning")

        self.run_worker(_save(), group="thread-selector-save")

    def _persist_sort_order(self, order: str) -> None:
        """Save sort-order preference to config, notifying on failure."""

        async def _save() -> None:
            from deepagents_code.model_config import save_thread_sort_order

            ok = await asyncio.to_thread(save_thread_sort_order, order)
            if not ok:
                self.app.notify("Could not save sort preference", severity="warning")

        self.run_worker(_save(), group="thread-selector-save")

    def action_delete_thread(self) -> None:
        """Show delete confirmation for the highlighted thread."""
        if self._confirming_delete:
            return
        if not self._filtered_threads:
            # Nothing to delete — fall through to quit, even when a "Load more"
            # row is shown. Using exit() instead of dismiss() is intentional:
            # dismiss() would just close the modal silently, re-swallowing
            # ctrl+d.
            self.app.exit()
            return
        if not self._source.deletes:
            self.app.notify(
                "These threads cannot be deleted from here.", markup=False, timeout=3
            )
            return
        tid = self._selected_thread_id()
        if tid is None:
            return
        self._confirming_delete = True
        self.app.push_screen(
            DeleteThreadConfirmScreen(tid),
            lambda confirmed: self._on_delete_confirmed(tid, confirmed),
        )

    @property
    def is_delete_confirmation_open(self) -> bool:
        """Whether the delete confirmation overlay is visible."""
        return self._confirming_delete

    def _on_delete_confirmed(self, thread_id: str, confirmed: bool | None) -> None:
        """Handle the result from the delete confirmation modal.

        Args:
            thread_id: Thread ID that was targeted.
            confirmed: Whether deletion was confirmed.
        """
        self._confirming_delete = False
        if confirmed:
            self.run_worker(
                self._handle_delete_confirm(thread_id),
                group="thread-delete-execute",
            )
            return
        with contextlib.suppress(NoMatches):
            self._get_filter_input().focus()

    async def _handle_delete_confirm(self, thread_id: str) -> None:
        """Execute thread deletion after confirmation.

        Args:
            thread_id: Thread ID to delete.
        """
        preferred_thread_id: str | None = None
        if self._selected_index + 1 < len(self._filtered_threads):
            preferred_thread_id = self._filtered_threads[self._selected_index + 1][
                "thread_id"
            ]
        elif self._selected_index > 0:
            preferred_thread_id = self._filtered_threads[self._selected_index - 1][
                "thread_id"
            ]

        try:
            await self._source.delete(thread_id)
        except (OSError, sqlite3.Error) as exc:
            logger.warning("Failed to delete thread %s", thread_id, exc_info=True)
            self.app.notify(
                str(exc)
                if isinstance(exc, BlockingIOError)
                else f"Failed to delete thread {thread_id[:8]}",
                severity="error",
                timeout=3,
                markup=False,
            )
            with contextlib.suppress(NoMatches):
                self.query_one("#thread-filter", Input).focus()
            return

        self._threads = [
            thread for thread in self._threads if thread["thread_id"] != thread_id
        ]
        self._update_filtered_list()
        self._select_thread_id(preferred_thread_id, self._selected_index)
        await self._build_list()
        with contextlib.suppress(NoMatches):
            self.query_one("#thread-filter", Input).focus()

    def on_click(self, event: Click) -> None:  # noqa: PLR6301  # Textual event handler
        """Open Rich-style hyperlinks on single click."""
        open_style_link(event)

    def on_mouse_move(self, event: MouseMove) -> None:
        """Show a pointer over Rich-style hyperlinks."""
        self.styles.pointer = "pointer" if event.style.link else "default"

    def on_leave(self) -> None:
        """Reset the pointer shape when the mouse leaves the selector."""
        self.styles.pointer = "default"

    def on_thread_option_clicked(self, event: ThreadOption.Clicked) -> None:
        """Handle click on a thread option.

        Args:
            event: The clicked message with thread ID and index.
        """
        if self._confirming_delete:
            return
        if 0 <= event.index < len(self._filtered_threads):
            self._selected_index = event.index
            self._select_thread(event.thread_id)

    def action_cancel(self) -> None:
        """Cancel the selection."""
        if self._is_select_expanded():
            self._close_expanded_select()
            return
        self.dismiss(None)
