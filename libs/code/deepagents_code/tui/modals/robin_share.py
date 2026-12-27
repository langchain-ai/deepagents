"""Ask before a Robin deployment is given the LangSmith sign-in.

A deployment says which LangSmith it signs people in with before anyone has
signed in. That sign-in works across LangSmith, not only in Robin, so the
person decides which deployments get it. Nothing here sends anything.
"""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING, ClassVar

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.style import Style as TStyle
from textual.widgets import Static

from deepagents_code import theme
from deepagents_code.config import is_ascii_mode

if TYPE_CHECKING:
    from textual.app import ComposeResult

_SETTLE = 0.5
"""Seconds after the question appears during which a yes is not taken.

The question comes up after dcode has reached the deployment, which takes a
moment. A `y` typed in that moment was meant for the chat, not as an answer.
"""


class RobinShareScreen(ModalScreen[bool]):
    """Ask whether a Robin deployment may have the LangSmith sign-in.

    Dismissal value: `True` only when the person said yes. Enter does not
    answer, and neither does a `y` typed before the question could be read, so
    a stray keypress cannot agree.
    """

    CSS_PATH = "robin_share.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("y", "answer(True)", "Share", show=False, priority=True),
        Binding("n", "answer(False)", "Don't share", show=False, priority=True),
        Binding("escape", "answer(False)", "Don't share", show=False, priority=True),
        Binding("ctrl+c", "answer(False)", "Don't share", show=False, priority=True),
    ]

    def __init__(self, *, robin_host: str, langsmith_host: str) -> None:
        """Initialize the question.

        Args:
            robin_host: Deployment asking, including its port and path prefix.
            langsmith_host: Host of the LangSmith whose sign-in it asks for.
        """
        super().__init__()
        self._robin_host = robin_host
        self._langsmith_host = langsmith_host
        self._asked = monotonic()

    def compose(self) -> ComposeResult:
        """Compose the modal.

        Yields:
            Title, who is asking, what sharing means, and key hints.
        """
        bold = TStyle(bold=True)
        # A (text, style) tuple skips markup parsing, so a `[` in a host cannot
        # be read as markup.
        asking = Content.assemble(
            "Robin at ",
            (self._robin_host, bold),
            " asks for your LangSmith sign-in (",
            (self._langsmith_host, bold),
            ").",
        )
        with Vertical():
            yield Static("Share your LangSmith sign-in?", classes="robin-share-title")
            yield Static(asking, classes="robin-share-body")
            yield Static(
                "With it, that deployment can act as you across LangSmith, not "
                "only in Robin. Only share it with a deployment you trust.",
                classes="robin-share-body",
            )
            yield Static("Y share · N or Esc don't share", classes="robin-share-help")

    def on_mount(self) -> None:
        """Note when the question appeared, and apply the ASCII border if needed."""
        self._asked = monotonic()
        if is_ascii_mode():
            colors = theme.get_theme_colors(self)
            self.query_one(Vertical).styles.border = ("ascii", colors.warning)

    def action_answer(self, share: bool) -> None:
        """Close with the person's answer.

        Args:
            share: Whether the deployment may have the sign-in.
        """
        if share and monotonic() - self._asked < _SETTLE:
            return
        self.dismiss(share)
