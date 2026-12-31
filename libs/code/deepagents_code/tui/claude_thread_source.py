"""List local Claude Code transcripts in dcode's thread selector."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from itertools import starmap
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, override

from textual.app import App
from textual.theme import Theme

from deepagents_code import theme
from deepagents_code.claude_sessions import ClaudeSession, list_sessions
from deepagents_code.tui.widgets.thread_selector import (
    ThreadSelectorScreen,
    ThreadSource,
    _safe_cwd_string,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepagents_code.sessions import ThreadInfo

logger = logging.getLogger(__name__)

_MIN_PICKER_BATCH = 50


def _same_dir(left: Path, right: str) -> bool:
    if str(left) == right:
        return True
    try:
        return left.resolve() == Path(right).resolve()
    except OSError:
        return False


def _row(session: ClaudeSession, modified_at: float) -> ThreadInfo:
    updated_at = datetime.fromtimestamp(modified_at, UTC).isoformat()
    prompt = "(untitled)" if session.title == session.path.stem else session.title
    return {
        "thread_id": session.path.stem,
        "agent_name": None,
        "created_at": session.created_at or updated_at,
        "updated_at": updated_at,
        "git_branch": session.git_branch,
        "cwd": str(session.cwd),
        "initial_prompt": prompt,
    }


class ClaudeCodeThreads(ThreadSource):
    """Local Claude Code transcripts adapted for `ThreadSelectorScreen`."""

    name = "Claude Code"
    scopes_to_cwd = True
    deletes = False
    columns = frozenset(
        {"thread_id", "created_at", "updated_at", "git_branch", "cwd", "initial_prompt"}
    )
    column_labels = MappingProxyType({"thread_id": "Session ID"})

    def __init__(
        self,
        entries: Sequence[tuple[ClaudeSession, float]],
        *,
        show_cwd: bool = False,
    ) -> None:
        """Initialize the source with pre-scanned transcripts."""
        self.starts_with = frozenset(
            {"initial_prompt", "cwd"} if show_cwd else {"initial_prompt"}
        )
        self._entries: list[tuple[ClaudeSession, float]] = list(entries)
        self._by_id: dict[str, ClaudeSession] = {
            session.path.stem: session for session, _ in self._entries
        }
        self._reload = False

    def rows(
        self, limit: int, *, sort_by: str = "updated", cwd: str | None = None
    ) -> list[ThreadInfo]:
        """Return up to `limit` rows filtered by `cwd` and ordered newest first."""
        filtered = (
            [entry for entry in self._entries if _same_dir(entry[0].cwd, cwd)]
            if cwd is not None
            else self._entries
        )
        items = list(starmap(_row, filtered))
        key = "created_at" if sort_by == "created" else "updated_at"
        items.sort(key=lambda row: row.get(key) or "", reverse=True)
        return items[:limit]

    def session_for(self, session_id: str) -> ClaudeSession | None:
        """Return the `ClaudeSession` for a selected session UUID."""
        return self._by_id.get(session_id)

    @override
    async def fetch(
        self, limit: int, *, sort_by: str, cwd: str | None
    ) -> list[ThreadInfo]:
        """Return local Claude Code sessions, refreshing from disk when requested."""
        if self._reload:
            self._entries = await asyncio.to_thread(list_sessions)
            self._by_id = {session.path.stem: session for session, _ in self._entries}
            self._reload = False
        return self.rows(limit, sort_by=sort_by, cwd=cwd)

    @override
    def forget_listing(self) -> None:
        """Re-scan local transcripts on the next fetch."""
        self._reload = True

    @override
    def apply_known_details(self, threads: list[ThreadInfo]) -> None:
        """Leave rows as built; all metadata is already present."""

    @override
    async def load_details(
        self, threads: list[ThreadInfo], *, message_counts: bool, initial_prompts: bool
    ) -> None:
        """Skip checkpoint enrichment; transcripts already supply prompts."""

    @override
    async def agent_names(self) -> list[str]:
        """Return no agents; all rows come from Claude Code."""
        return []


def _saved_theme_name() -> str:
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.resolver import get_config_resolver

    option = get_option("display.theme")
    if option is None:
        return theme.DEFAULT_THEME
    resolved = get_config_resolver().get(option)
    return resolved.value if isinstance(resolved.value, str) else theme.DEFAULT_THEME


def _apply_dcode_theme(app: App[str | None]) -> None:
    """Register dcode themes and select the user's configured theme."""
    for name, entry in theme.get_registry().items():
        if not entry.custom:
            continue
        c = entry.colors
        try:
            app.register_theme(
                Theme(
                    name=name,
                    primary=c.primary,
                    secondary=c.secondary,
                    accent=c.accent,
                    foreground=c.foreground,
                    background=c.background,
                    surface=c.surface,
                    panel=c.panel,
                    warning=c.warning,
                    error=c.error,
                    success=c.success,
                    dark=entry.dark,
                    variables={"footer-key-foreground": c.primary},
                )
            )
        except Exception:
            logger.warning(
                "Failed to register theme '%s'; skipping", name, exc_info=True
            )
    preferred = _saved_theme_name()
    app.theme = preferred if preferred in app.available_themes else theme.DEFAULT_THEME


class ClaudeSessionPickerApp(App[str | None]):
    """Standalone Textual host for selecting a Claude Code session."""

    def __init__(self, selector: ThreadSelectorScreen) -> None:
        """Initialize the app around a configured `ThreadSelectorScreen`."""
        super().__init__()
        self._selector = selector
        _apply_dcode_theme(self)

    @override
    def get_theme_variable_defaults(self) -> dict[str, str]:
        """Expose dcode's custom CSS theme variables.

        Returns:
            Mapping of CSS variable names to color values.
        """
        defaults = super().get_theme_variable_defaults()
        colors = theme.get_theme_colors(self)
        return {**defaults, **theme.get_css_variable_defaults(colors=colors)}

    def on_mount(self) -> None:
        """Open the selector immediately and exit with its result."""
        self.push_screen(self._selector, self.exit)


def build_picker_app(
    entries: Sequence[tuple[ClaudeSession, float]],
) -> tuple[ClaudeSessionPickerApp, ClaudeCodeThreads]:
    """Construct the standalone picker app and its `ClaudeCodeThreads` source.

    Returns:
        `(app, source)` ready to run interactively or under `app.run_test()`.
    """
    from deepagents_code.model_config import load_thread_config
    from deepagents_code.sessions import get_thread_limit

    cfg = load_thread_config()
    active_cwd = _safe_cwd_string()
    has_cwd_match = bool(
        active_cwd and any(_same_dir(session.cwd, active_cwd) for session, _ in entries)
    )
    filter_cwd = active_cwd if cfg.scope == "cwd" and has_cwd_match else None
    source = ClaudeCodeThreads(entries, show_cwd=filter_cwd is None)
    limit = max(get_thread_limit(), _MIN_PICKER_BATCH)
    sort_by = "updated" if cfg.sort_order == "updated_at" else "created"
    initial = source.rows(limit, sort_by=sort_by, cwd=filter_cwd)
    selector = ThreadSelectorScreen(
        thread_limit=limit,
        initial_threads=initial,
        filter_cwd=filter_cwd,
        source=source,
    )
    return ClaudeSessionPickerApp(selector), source


def pick_claude_session(
    entries: Sequence[tuple[ClaudeSession, float]],
) -> ClaudeSession | None:
    """Open dcode's thread selector for local Claude Code sessions.

    Returns:
        The chosen `ClaudeSession`, or `None` on cancellation.
    """
    app, source = build_picker_app(entries)
    chosen = app.run()
    return source.session_for(chosen) if chosen else None
