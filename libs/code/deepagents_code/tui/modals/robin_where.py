"""Ask where a person's Robin is, the first time `/robin` is used.

A Robin deployment has its own address, and dcode cannot know it until it is
told once. Nothing here reaches the address: it is only read and checked for
being one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from deepagents_code.client import robin_switch
from deepagents_code.client.robin import RobinError

if TYPE_CHECKING:
    from textual.app import ComposeResult

_NOT_AN_ADDRESS = (
    "That is not a deployment's address. It looks like https://robin.example.com, "
    "with nothing after the host."
)


class RobinWhereScreen(ModalScreen[str | None]):
    """Take the address of a Robin deployment.

    Dismissal value: the deployment's origin, or `None` when the person
    cancelled.
    """

    CSS_PATH = "robin_where.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    @override
    def compose(self) -> ComposeResult:
        """Yield the question, the address field and key hints."""
        with Vertical():
            yield Static("Where is your Robin?", classes="robin-where-heading")
            yield Static(
                "The URL of your Robin deployment. It is asked once, and remembered.",
                classes="robin-where-body",
            )
            yield Input(placeholder="https://robin.example.com", id="robin-where")
            yield Static("Enter continue / Esc cancel", classes="robin-where-help")
            yield Static("", id="robin-where-error", markup=False)

    def on_mount(self) -> None:
        """Focus the address field."""
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Accept only the HTTPS address of a deployment."""
        event.stop()
        if not event.value.strip():
            return
        try:
            origin = robin_switch.named(event.value)
        except RobinError:
            self.query_one("#robin-where-error", Static).update(_NOT_AN_ADDRESS)
            return
        self.dismiss(origin)

    def action_cancel(self) -> None:
        """Dismiss without an address."""
        self.dismiss(None)
