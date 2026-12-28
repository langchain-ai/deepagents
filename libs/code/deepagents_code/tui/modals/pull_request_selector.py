"""Choose a pull request to open outside the terminal."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from deepagents_code.client.hosted_agent import HostedPullRequest


class PullRequestSelectorScreen(ModalScreen["HostedPullRequest | None"]):
    """Return the selected PR or `None` on Escape."""

    CSS_PATH = "pull_request_selector.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    def __init__(self, pull_requests: tuple[HostedPullRequest, ...]) -> None:
        """Show the given PRs in order."""
        super().__init__()
        self._pull_requests = pull_requests

    @override
    def compose(self) -> ComposeResult:
        """Build the picker layout.

        Yields:
            The heading, PR choices, and keyboard hints.
        """
        with Vertical():
            yield Static("Open a pull request", classes="pr-picker-title")
            yield OptionList(*(Option(self._label(pr)) for pr in self._pull_requests))
            yield Static(
                "Arrow keys navigate / Enter open / Esc cancel",
                classes="pr-picker-help",
            )

    @staticmethod
    def _label(pr: HostedPullRequest) -> Content:
        title = f"  {pr.title}" if pr.title else ""
        state = f"  ({pr.state})" if pr.state else ""
        return Content.assemble((pr.label, "bold"), title, (state, "dim"))

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Open only the highlighted PR."""
        self.dismiss(self._pull_requests[event.option_index])

    def action_cancel(self) -> None:
        """Close without opening a browser."""
        self.dismiss(None)
