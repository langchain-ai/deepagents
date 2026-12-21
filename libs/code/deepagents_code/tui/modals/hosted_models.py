"""Pick the model a hosting service, such as Robin, runs a thread with.

dcode's own model selector lists the models this machine can reach. A hosted
agent runs with one its service offers, so this one only shows that list and
reports the choice.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from deepagents_code import theme
from deepagents_code.config import get_glyphs, is_ascii_mode
from deepagents_code.tui.key_hints import modal_navigation_hint

if TYPE_CHECKING:
    from textual.app import ComposeResult

    from deepagents_code.client.hosted_agent import HostedModel, HostedModelChoice

_LABEL_WIDTH = 18
"""Width of the column of model labels. A longer label pushes its row's details."""


class HostedModelsScreen(ModalScreen[str | None]):
    """List the models a hosting service offers and let the person pick one.

    Dismissal value: the chosen model as the service names it, or `None` when
    the person closed the list.
    """

    CSS_PATH = "hosted_models.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("tab", "move(1)", "Next", show=False, priority=True),
        Binding("shift+tab", "move(-1)", "Previous", show=False, priority=True),
    ]

    def __init__(self, choice: HostedModelChoice, *, service: str) -> None:
        """Initialize the list.

        Args:
            choice: The models the service offers and the one in effect.
            service: Name of the service, shown in the title.
        """
        super().__init__()
        self._choice = choice
        self._service = service

    def compose(self) -> ComposeResult:
        """Compose the modal.

        Yields:
            Title, what the thread runs with now when no model is named, the
                models, and key hints.
        """
        glyphs = get_glyphs()
        choice = self._choice
        with Vertical():
            yield Static(f"{self._service} model", classes="hosted-models-title")
            if choice.running() is None:
                yield Static(
                    f"{self._service} picks the model for this thread until you "
                    "choose one.",
                    classes="hosted-models-note",
                )
            yield OptionList(
                *(
                    Option(_row(model, choice), id=model.model)
                    for model in choice.models
                ),
                id="hosted-models-options",
            )
            yield Static(
                f"{modal_navigation_hint(glyphs)} {glyphs.bullet} Enter choose "
                f"{glyphs.bullet} Esc cancel",
                classes="hosted-models-help",
            )

    def on_mount(self) -> None:
        """Start on the model in effect, and apply the ASCII border when needed."""
        if is_ascii_mode():
            colors = theme.get_theme_colors(self)
            self.query_one(Vertical).styles.border = ("ascii", colors.primary)
        models = self.query_one(OptionList)
        running = self._choice.running()
        models.highlighted = self._choice.models.index(running) if running else 0
        models.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Choose the model that was picked."""
        self.dismiss(event.option.id)

    def action_move(self, rows: int) -> None:
        """Move the highlight."""
        models = self.query_one(OptionList)
        if rows > 0:
            models.action_cursor_down()
        else:
            models.action_cursor_up()

    def action_move_up(self) -> None:
        """Move the highlight up, for the app's own Shift+Tab binding.

        The app binds Shift+Tab ahead of every screen, and hands it to a
        screen that has this action.
        """
        self.action_move(-1)

    def action_cancel(self) -> None:
        """Close without choosing."""
        self.dismiss(None)


def _row(model: HostedModel, choice: HostedModelChoice) -> Content:
    """Render a model as its label followed by how the service names it.

    Args:
        model: A model the service offers.
        choice: What the service offers, for the model and effort in effect.

    Returns:
        One line. The names come from the service, so nothing in them is read
            as markup.
    """
    glyphs = get_glyphs()
    current = model.model == choice.model
    details = [model.model]
    if current:
        details.append(f"current, {choice.effort}" if choice.effort else "current")
    gap = " " * max(2, _LABEL_WIDTH - len(model.label))
    return Content.assemble(
        (model.label, "bold" if current else ""),
        gap,
        (f" {glyphs.bullet} ".join(details), "dim"),
    )
