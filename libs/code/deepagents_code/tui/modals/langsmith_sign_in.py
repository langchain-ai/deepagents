"""Browser sign-in to LangSmith, as a modal.

Shows the page to visit and the code to confirm there, then waits for the user
to approve. The sign-in itself (requests and storage) lives in
`deepagents_code.integrations.langsmith_sign_in`; nothing here sees a token.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urlsplit

from textual.binding import Binding, BindingType
from textual.color import Color as TColor
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.style import Style as TStyle
from textual.widgets import Static
from textual.worker import Worker, WorkerCancelled, WorkerFailed, WorkerState

from deepagents_code import theme
from deepagents_code.config import is_ascii_mode
from deepagents_code.integrations import langsmith_sign_in
from deepagents_code.tui.widgets._links import open_style_link

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.events import Click, MouseMove

logger = logging.getLogger(__name__)


def langsmith_host(api_url: str) -> str:
    """Return the host of a LangSmith API URL, for showing to the user."""
    return urlsplit(api_url).netloc or api_url


class _ScreenInteraction(langsmith_sign_in.SignInInteraction):
    """Show the sign-in page and code in the modal instead of on stdout.

    `sign_in` runs in an async worker on the app's event loop, so this lands on
    the thread Textual renders from and can update widgets directly.
    """

    def __init__(self, screen: LangSmithSignInScreen) -> None:
        """Bind the interaction to the modal it drives."""
        self._screen = screen

    async def show_code(self, url: str, code: str, *, opened_in_browser: bool) -> None:
        self._screen.show_code(url, code, opened_in_browser=opened_in_browser)


class LangSmithSignInScreen(ModalScreen[bool]):
    """Sign in to LangSmith through the browser.

    Dismissal value:

    - `True`: the user approved and the session was stored.
    - `False`: the user cancelled, or the sign-in failed.
    """

    CSS_PATH = "langsmith_sign_in.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("ctrl+c", "cancel", "Cancel", show=False, priority=True),
    ]

    def __init__(self, *, api_url: str | None = None) -> None:
        """Initialize the screen; the sign-in starts on mount.

        Args:
            api_url: LangSmith to sign in to. Defaults to the one dcode is
                already pointed at, then to the US cloud.
        """
        super().__init__()
        self._api_url = api_url
        self._worker: Worker[langsmith_sign_in.LangSmithSession] | None = None

    def compose(self) -> ComposeResult:  # noqa: PLR6301  # Textual handler signature
        """Compose the modal.

        Yields:
            Title, status line, code, page link, and key hints.
        """
        with Vertical():
            yield Static("Sign in to LangSmith", classes="langsmith-sign-in-title")
            yield Static(
                "Contacting LangSmith...",
                id="langsmith-sign-in-status",
                classes="langsmith-sign-in-status",
            )
            yield Static(
                "", id="langsmith-sign-in-code", classes="langsmith-sign-in-code"
            )
            yield Static(
                "", id="langsmith-sign-in-url", classes="langsmith-sign-in-url"
            )
            yield Static("Esc cancel", classes="langsmith-sign-in-help")

    def on_mount(self) -> None:
        """Apply the ASCII border when needed and start signing in."""
        if is_ascii_mode():
            colors = theme.get_theme_colors(self)
            self.query_one(Vertical).styles.border = ("ascii", colors.success)
        self._worker = self.run_worker(
            langsmith_sign_in.sign_in(_ScreenInteraction(self), api_url=self._api_url),
            name="langsmith-sign-in",
            exclusive=True,
            thread=False,
            # A failed sign-in is reported in `on_worker_state_changed`; it
            # must not take the app down with it.
            exit_on_error=False,
        )

    def on_click(self, event: Click) -> None:  # noqa: PLR6301 - Textual handler
        """Open the sign-in page when the user clicks its link."""
        open_style_link(event)

    def on_mouse_move(self, event: MouseMove) -> None:
        """Show a pointer over the sign-in link."""
        self.styles.pointer = "pointer" if event.style.link else "default"

    def on_leave(self) -> None:
        """Reset the pointer shape when the mouse leaves the modal."""
        self.styles.pointer = "default"

    def show_code(self, url: str, code: str, *, opened_in_browser: bool) -> None:
        """Show the page to visit and the code to confirm there.

        Args:
            url: Page where the user approves the sign-in.
            code: Code that page shows, so the user can check it matches.
            opened_in_browser: Whether a browser was launched on `url`.
        """
        status = (
            "Your browser is open on LangSmith. Check it shows this code, then approve:"
            if opened_in_browser
            else "Open the link below, check it shows this code, then approve:"
        )
        self.query_one("#langsmith-sign-in-status", Static).update(status)
        # `Content.assemble` with a (text, style) tuple skips markup parsing, so
        # a `[` in the code or URL cannot be read as markup.
        self.query_one("#langsmith-sign-in-code", Static).update(
            Content.assemble((code, TStyle(bold=True)))
        )
        self.query_one("#langsmith-sign-in-url", Static).update(
            Content.assemble((url, self._link_style(url)))
        )

    def _link_style(self, url: str) -> TStyle:
        """Return the style that makes `url` read, and work, as a link."""
        if self.app.theme in {"ansi-dark", "ansi-light"}:
            return TStyle(bold=True, underline=True, link=url)
        colors = theme.get_theme_colors(self)
        return TStyle(foreground=TColor.parse(colors.primary), underline=True, link=url)

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        """Tell the user how the sign-in ended, then close."""
        if event.worker is not self._worker:
            return
        if event.state is WorkerState.SUCCESS:
            session = event.worker.result
            where = f" ({langsmith_host(session.api_url)})" if session else ""
            self.app.notify(f"Signed in to LangSmith{where}.", markup=False)
            self.dismiss(True)
        elif event.state is WorkerState.CANCELLED:
            self.app.notify("Sign-in cancelled.", markup=False)
            self.dismiss(False)
        elif event.state is WorkerState.ERROR:
            self._report_failure(event.worker.error)
            self.dismiss(False)

    def _report_failure(self, error: BaseException | None) -> None:
        """Toast why the sign-in did not finish."""
        if isinstance(error, WorkerCancelled):
            self.app.notify("Sign-in cancelled.", markup=False)
            return
        inner = (
            getattr(error, "error", error) if isinstance(error, WorkerFailed) else error
        )
        if isinstance(inner, langsmith_sign_in.LangSmithSignInError):
            detail = str(inner)
        else:
            # Anything else is a bug or an environment problem; its text is not
            # written for users and is kept for the log.
            logger.warning("LangSmith sign-in failed", exc_info=inner)
            detail = "Something went wrong. Try again."
        self.app.notify(f"Sign-in failed: {detail}", severity="error", markup=False)

    def action_cancel(self) -> None:
        """Stop waiting and close."""
        if self._worker is None:
            self.dismiss(False)
            return
        # Cancelling moves the worker to CANCELLED, which is what dismisses.
        # Dismissing here as well would race a sign-in that just finished.
        self._worker.cancel()
