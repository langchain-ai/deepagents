"""The LangSmith account modal, reachable via `/auth` -> LangSmith.

Shows whether the user is signed in and whether dcode sessions are traced, and
offers the actions that apply. The browser sign-in is `LangSmithSignInScreen`.
"""

from __future__ import annotations

import logging
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Static

from deepagents_code import _sign_in_tracing, theme
from deepagents_code.config import (
    LANGSMITH_EU_ENDPOINT,
    LANGSMITH_US_ENDPOINT,
    apply_stored_langsmith_auth,
    get_glyphs,
    is_ascii_mode,
    is_tracing_disabled,
)
from deepagents_code.integrations import langsmith_sign_in
from deepagents_code.model_config import clear_caches
from deepagents_code.tui.modals.langsmith_sign_in import (
    LangSmithSignInScreen,
    langsmith_host,
)

if TYPE_CHECKING:
    from textual.app import ComposeResult

logger = logging.getLogger(__name__)

_REGIONS = (("US", LANGSMITH_US_ENDPOINT), ("EU", LANGSMITH_EU_ENDPOINT))
"""LangSmith's cloud regions, as offered when choosing where to sign in."""


class LangSmithAccountResult(StrEnum):
    """Why `LangSmithAccountScreen` closed."""

    CHANGED = "changed"
    """The sign-in or the tracing choice changed while the screen was open."""

    API_KEY = "api_key"
    """The user asked to use an API key instead; open the key prompt."""


class LangSmithAccountScreen(ModalScreen["LangSmithAccountResult | None"]):
    """Show the LangSmith sign-in and what dcode does with it.

    Dismissal values:

    - `LangSmithAccountResult.CHANGED`: the sign-in or tracing choice changed.
    - `LangSmithAccountResult.API_KEY`: open the API-key prompt instead.
    - `None`: closed without changes.
    """

    CSS_PATH = "langsmith_account.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "close", "Close", show=False, priority=True),
        Binding("enter", "sign_in", "Sign in", show=False, priority=True),
        Binding("r", "sign_in_again", "Sign in again", show=False, priority=True),
        Binding("s", "sign_out", "Sign out", show=False, priority=True),
        Binding("t", "toggle_tracing", "Tracing", show=False, priority=True),
        Binding("g", "next_region", "Region", show=False, priority=True),
        Binding("k", "api_key", "API key", show=False, priority=True),
    ]

    def __init__(self) -> None:
        """Initialize from the sign-in as it stands now."""
        super().__init__()
        self._session = langsmith_sign_in.get_session()
        self._regions = self._sign_in_targets()
        self._region = 0
        self._changed = False
        self._busy = False

    @staticmethod
    def _sign_in_targets() -> list[tuple[str, str]]:
        """Return the places a sign-in can be for, the current one first.

        The cloud regions are always offered. A LangSmith dcode is already
        pointed at that is neither (self-hosted, say) is offered first.

        Returns:
            `(label, API URL)` pairs.
        """
        current = langsmith_sign_in.default_api_url().rstrip("/")
        targets = list(_REGIONS)
        known = [url for _, url in targets]
        if current in known:
            targets.sort(key=lambda target: target[1] != current)
            return targets
        return [(langsmith_host(current), current), *targets]

    def compose(self) -> ComposeResult:
        """Compose the modal.

        Yields:
            Title, the sign-in line, the tracing line, and key hints.
        """
        with Vertical():
            yield Static("LangSmith", classes="langsmith-account-title")
            yield Static(
                self._account_line(),
                id="langsmith-account-status",
                classes="langsmith-account-line",
            )
            yield Static(
                self._tracing_line(),
                id="langsmith-account-tracing",
                classes="langsmith-account-line",
            )
            yield Static(
                self._help_line(),
                id="langsmith-account-help",
                classes="langsmith-account-help",
            )

    def on_mount(self) -> None:
        """Apply the ASCII border when needed."""
        if is_ascii_mode():
            colors = theme.get_theme_colors(self)
            self.query_one(Vertical).styles.border = ("ascii", colors.success)

    def _account_line(self) -> Content:
        """Return the line saying who is signed in, or where a sign-in would go."""
        if self._session is not None:
            return Content.from_markup(
                "Signed in to [bold]$host[/bold].",
                host=langsmith_host(self._session.api_url),
            )
        label, url = self._regions[self._region]
        return Content.from_markup(
            "Not signed in. Signing in opens your browser on "
            "[bold]$host[/bold] ($label).",
            host=langsmith_host(url),
            label=label,
        )

    def _tracing_line(self) -> Content:
        """Return the line saying whether dcode traces with the sign-in."""
        if self._session is None:
            return Content(
                "Signing in here also turns on tracing: dcode records its "
                "sessions to your LangSmith workspace."
            )
        if not _sign_in_tracing.is_on():
            return Content.from_markup("Tracing: [bold]off[/bold].")
        if is_tracing_disabled():
            return Content.from_markup(
                "Tracing: [bold]paused[/bold] by "
                "[bold]DEEPAGENTS_CODE_LANGSMITH_TRACING=false[/bold]."
            )
        return Content.from_markup(
            "Tracing: [bold]on[/bold]. dcode records its sessions to your "
            "LangSmith workspace."
        )

    def _help_line(self) -> str:
        """Return the hint listing the keys that apply in the current state."""
        bullet = f" {get_glyphs().bullet} "
        if self._session is None:
            keys = ["Enter sign in", "G region", "K API key"]
        else:
            turn = "off" if _sign_in_tracing.is_on() else "on"
            keys = [f"T tracing {turn}", "S sign out", "R sign in again", "K API key"]
        return bullet.join([*keys, "Esc close"])

    def _refresh(self) -> None:
        """Re-read the sign-in and redraw every line."""
        self._session = langsmith_sign_in.get_session()
        self.query_one("#langsmith-account-status", Static).update(self._account_line())
        self.query_one("#langsmith-account-tracing", Static).update(
            self._tracing_line()
        )
        self.query_one("#langsmith-account-help", Static).update(self._help_line())

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:  # noqa: ARG002  # Textual hook signature
        """Offer only the actions that apply to the current state.

        Returns:
            Whether `action` may run now.
        """
        if self._busy:
            return action == "close"
        signed_in = self._session is not None
        if action in {"sign_in", "next_region"}:
            return not signed_in
        if action in {"sign_in_again", "sign_out", "toggle_tracing"}:
            return signed_in
        return True

    def action_next_region(self) -> None:
        """Point the next sign-in at the next place on offer."""
        self._region = (self._region + 1) % len(self._regions)
        self._refresh()

    def action_sign_in(self) -> None:
        """Sign in to the place shown."""
        self._start_sign_in(self._regions[self._region][1])

    def action_sign_in_again(self) -> None:
        """Sign in again to the same LangSmith, to switch account or workspace."""
        if self._session is not None:
            self._start_sign_in(self._session.api_url)

    def _start_sign_in(self, api_url: str) -> None:
        """Run the browser sign-in over this screen."""
        self.app.push_screen(LangSmithSignInScreen(api_url=api_url), self._signed_in)

    def _signed_in(self, done: bool | None) -> None:
        """Turn tracing on for a sign-in made here, then redraw."""
        if done:
            self._changed = True
            self._set_tracing(on=True, announce=False)
        self._refresh()

    def action_toggle_tracing(self) -> None:
        """Turn tracing with the sign-in on or off."""
        self._set_tracing(on=not _sign_in_tracing.is_on(), announce=True)
        self._refresh()

    def _set_tracing(self, *, on: bool, announce: bool) -> None:
        """Record the tracing choice and apply it to this session.

        Args:
            on: Whether dcode should trace with the sign-in.
            announce: Whether to toast the outcome. A sign-in already toasts.
        """
        change = _sign_in_tracing.turn_on if on else _sign_in_tracing.turn_off
        try:
            warnings = change()
        except _sign_in_tracing.StoredApiKeyError:
            self.app.notify(
                "dcode traces with the stored LangSmith API key. Remove the key "
                "first to trace with your sign-in.",
                severity="warning",
            )
            return
        except (RuntimeError, OSError) as exc:
            logger.warning("Could not save the LangSmith tracing choice: %s", exc)
            self.app.notify(
                f"Could not save the tracing choice: {exc}",
                severity="error",
                markup=False,
            )
            return
        for warning in warnings:
            self.app.notify(warning, severity="warning", markup=False)
        self._changed = True
        # Applied either way: turning tracing on sets it up for this session,
        # and after a sign-out this is what stops the session from tracing with
        # no credentials left to send.
        apply_stored_langsmith_auth(replace_project=on)
        clear_caches()
        if announce:
            self._announce_tracing(on=on)

    def _announce_tracing(self, *, on: bool) -> None:
        """Toast the tracing choice that was just saved."""
        message = (
            "LangSmith tracing is on."
            if on
            else "LangSmith tracing is off from the next time dcode starts."
        )
        self.app.notify(message)

    def action_sign_out(self) -> None:
        """Sign out of LangSmith and stop tracing with the sign-in."""
        self._busy = True
        self.run_worker(
            self._sign_out(),
            name="langsmith-sign-out",
            exclusive=True,
            exit_on_error=False,
        )

    async def _sign_out(self) -> None:
        """Worker body for `action_sign_out`."""
        try:
            await langsmith_sign_in.sign_out()
        except langsmith_sign_in.LangSmithSignInError as exc:
            self.app.notify(
                f"Could not sign out: {exc}", severity="error", markup=False
            )
        else:
            self._set_tracing(on=False, announce=False)
            self._changed = True
            self.app.notify("Signed out of LangSmith.")
        finally:
            self._busy = False
            self._refresh()

    def action_api_key(self) -> None:
        """Close and ask for an API key instead."""
        self.dismiss(LangSmithAccountResult.API_KEY)

    def action_close(self) -> None:
        """Close, reporting whether anything changed."""
        self.dismiss(LangSmithAccountResult.CHANGED if self._changed else None)
