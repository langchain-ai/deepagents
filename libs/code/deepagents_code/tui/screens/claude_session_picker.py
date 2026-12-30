"""Keyboard-first picker for importing a Claude Code transcript."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, ClassVar, override

from textual import on
from textual.app import App
from textual.binding import Binding
from textual.content import Content
from textual.widgets import Input, OptionList, Static

from deepagents_code.claude_sessions import ClaudeSession

if TYPE_CHECKING:
    from textual.app import ComposeResult


def _one_line(text: str) -> str:
    return "".join(char for char in " ".join(text.split()) if char.isprintable())


class ClaudeSessionPicker(App[ClaudeSession | None]):
    """Filter local Claude Code transcripts and choose one to import."""

    CSS_PATH = "claude_session_picker.tcss"
    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape,ctrl+c,ctrl+d", "cancel", show=False, priority=True),
        Binding("up", "move(-1)", show=False, priority=True),
        Binding("down", "move(1)", show=False, priority=True),
    ]

    def __init__(self, sessions: list[tuple[ClaudeSession, float]]) -> None:
        """Build the picker from sessions ordered newest first."""
        super().__init__()
        self._sessions = [session for session, _ in sessions]
        self._titles = [
            "Untitled session"
            if session.title == session.path.stem
            else _one_line(session.title)
            for session in self._sessions
        ]
        self._search_keys = [
            f"{title} {session.cwd} {session.path.stem}".casefold()
            for title, session in zip(self._titles, self._sessions, strict=True)
        ]
        self._labels = [
            Content.assemble(
                (
                    datetime.fromtimestamp(modified_at, UTC)
                    .astimezone()
                    .strftime("%Y-%m-%d %H:%M"),
                    "dim",
                ),
                "  ",
                title,
            )
            for title, (_, modified_at) in zip(self._titles, sessions, strict=True)
        ]
        self._matches: list[int] = []

    @override
    def compose(self) -> ComposeResult:
        """Render the picker.

        Yields:
            The filter, results, and selected session details.
        """
        yield Static("Resume Claude Code session", id="title")
        yield Static(
            "Import the conversation into dcode; Claude Code history stays unchanged.",
            id="intro",
        )
        yield Input(placeholder="Search by prompt, folder, or session ID", id="filter")
        yield Static(id="count")
        yield OptionList(id="results")
        yield Static(id="preview")
        yield Static(
            "Up/Down Navigate   Enter Import   Esc Cancel",
            id="keys",
        )

    def on_mount(self) -> None:
        """Show recent sessions and focus the filter immediately."""
        self._filter("")
        self.query_one(Input).focus()

    @on(Input.Changed)
    def _on_filter_changed(self, event: Input.Changed) -> None:
        self._filter(event.value)

    def _filter(self, query: str) -> None:
        terms = query.casefold().split()
        self._matches = [
            i
            for i, key in enumerate(self._search_keys)
            if all(term in key for term in terms)
        ]
        results = self.query_one(OptionList)
        results.set_options(self._labels[i] for i in self._matches)
        results.highlighted = 0 if self._matches else None
        count = len(self._matches)
        self.query_one("#count", Static).update(
            f"{count} of {len(self._sessions)} sessions · newest first"
            if count
            else "No matching sessions"
        )
        self._update_preview()

    @on(OptionList.OptionHighlighted)
    def _update_preview(self) -> None:
        selected = self.query_one(OptionList).highlighted
        preview = self.query_one("#preview", Static)
        if selected is None:
            preview.update("")
            return
        i = self._matches[selected]
        session = self._sessions[i]
        preview.update(
            Content.assemble(
                self._titles[i],
                "\n",
                (_one_line(str(session.cwd)), "dim"),
                "\n",
                (session.path.stem, "dim"),
            )
        )

    @on(Input.Submitted)
    @on(OptionList.OptionSelected)
    def _choose(self) -> None:
        selected = self.query_one(OptionList).highlighted
        if selected is not None:
            self.exit(self._sessions[self._matches[selected]])

    def action_move(self, delta: int) -> None:
        """Move the result highlight even when the filter has focus."""
        results = self.query_one(OptionList)
        if delta < 0:
            results.action_cursor_up()
        else:
            results.action_cursor_down()

    def action_cancel(self) -> None:
        """Exit without selecting a session."""
        self.exit()
