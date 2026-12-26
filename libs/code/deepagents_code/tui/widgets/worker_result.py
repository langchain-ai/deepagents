"""A terminal transcript row for a result received from a Robin worker."""

from __future__ import annotations

from typing import TYPE_CHECKING

from textual.content import Content

from deepagents_code.tui.widgets.messages import AppMessage

if TYPE_CHECKING:
    from deepagents_code.client.robin_workers import WorkerResult


class WorkerResultMessage(AppMessage):
    """Show a worker's status, identity, and result as literal text."""

    DEFAULT_CSS = """
    WorkerResultMessage {
        color: $text;
        text-style: none;
    }
    """

    def __init__(self, result: WorkerResult, *, widget_id: str | None = None) -> None:
        """Initialize a row from the public task completion event."""
        self.result = result
        content = Content.from_markup(
            "[bold]$heading[/bold] [dim]($sender)[/dim]",
            heading=result.heading,
            sender=result.sender,
        )
        if result.content:
            content = Content.assemble(content, "\n", result.content)
        super().__init__(content, id=widget_id)
