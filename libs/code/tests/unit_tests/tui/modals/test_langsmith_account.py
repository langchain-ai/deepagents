"""Tests for the LangSmith sign-in screens under `/auth`."""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING, Any, cast

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.widgets import OptionList, Static

from deepagents_code import auth_store, model_config
from deepagents_code.integrations import langsmith_sign_in
from deepagents_code.integrations.langsmith_sign_in import (
    LangSmithSession,
    LangSmithSignInError,
)
from deepagents_code.tui.modals.langsmith_account import (
    LangSmithAccountResult,
    LangSmithAccountScreen,
)
from deepagents_code.tui.modals.langsmith_sign_in import LangSmithSignInScreen
from deepagents_code.tui.widgets.auth import AuthManagerScreen, AuthPromptScreen

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from textual.pilot import Pilot

_US = "https://api.smith.langchain.com"
_EU = "https://eu.api.smith.langchain.com"
_PAGE = "https://smith.langchain.com/activate?user_code=WXYZ-1234"
_TRACING_VARS = (
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING_V2",
    "DEEPAGENTS_CODE_LANGSMITH_TRACING",
)


@pytest.fixture(autouse=True)
def _own_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give each test its own LangSmith profile and credential store."""
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(tmp_path / "langsmith.json"))
    monkeypatch.delenv("LANGSMITH_PROFILE", raising=False)
    for var in _TRACING_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(
        "deepagents_code.model_config.DEFAULT_STATE_DIR", tmp_path / ".state"
    )
    yield
    model_config.clear_caches()


def _sign_in_profile(api_url: str = _US) -> None:
    """Leave a browser sign-in in the profile file, as LangSmith's tools do."""
    langsmith_sign_in.profile_path().write_text(
        json.dumps(
            {
                "current_profile": "default",
                "profiles": {
                    "default": {
                        "api_url": api_url,
                        "oauth": {"refresh_token": "refresh-secret"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )


class _Browser:
    """Stands in for the browser sign-in; the test decides how it ends."""

    def __init__(self) -> None:
        self.asked: list[str | None] = []
        self.shown = asyncio.Event()
        self.outcome: asyncio.Future[bool] = asyncio.get_running_loop().create_future()

    async def sign_in(
        self,
        interaction: langsmith_sign_in.SignInInteraction | None = None,
        *,
        api_url: str | None = None,
        open_browser: bool = True,  # noqa: ARG002  # matches the real signature
    ) -> LangSmithSession:
        self.asked.append(api_url)
        assert interaction is not None
        await interaction.show_code(_PAGE, "WXYZ-1234", opened_in_browser=True)
        self.shown.set()
        if not await self.outcome:
            msg = "The sign-in was declined."
            raise LangSmithSignInError(msg)
        target = api_url or _US
        _sign_in_profile(target)
        return LangSmithSession("default", target)


@pytest.fixture
async def browser(monkeypatch: pytest.MonkeyPatch) -> _Browser:  # noqa: RUF029  # needs the test's event loop
    """Replace the real browser sign-in and the network sign-out."""
    fake = _Browser()
    monkeypatch.setattr(langsmith_sign_in, "sign_in", fake.sign_in)

    async def _no_network(_profile: dict[str, Any]) -> None:
        """Skip the revoke request; unit tests have no network."""

    monkeypatch.setattr(langsmith_sign_in, "_revoke", _no_network)
    return fake


class _Host(App[None]):
    """Minimal app that hosts the screens and records what they report."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[object] = []
        self.saved: list[str] = []
        self.toasts: list[str] = []

    def compose(self) -> ComposeResult:
        yield Container(id="main")

    def notify(self, message: str, **kwargs: Any) -> None:  # type: ignore[override]
        self.toasts.append(message)
        super().notify(message, **kwargs)

    def on_auth_manager_screen_credential_saved(
        self, event: AuthManagerScreen.CredentialSaved
    ) -> None:
        self.saved.append(event.provider)


def _text(screen: object, selector: str) -> str:
    return str(cast("Any", screen).query_one(selector, Static).render())


async def _settle(pilot: Pilot[None]) -> None:
    for _ in range(4):
        await pilot.pause()


async def _signed_out(pilot: Pilot[None]) -> None:
    """Wait for a sign-out to finish, however long its file work takes.

    Signing out runs in a worker that hands its file work to threads, which a
    fixed number of pauses does not always outlast on a busy machine.
    """
    await pilot.app.workers.wait_for_complete()
    await _settle(pilot)


class TestSignInScreen:
    """The browser sign-in, as the user sees it."""

    async def test_it_shows_the_code_and_a_link_then_closes_on_approval(
        self, browser: _Browser
    ) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithSignInScreen(api_url=_EU), app.results.append)
            await browser.shown.wait()
            await _settle(pilot)

            assert "WXYZ-1234" in _text(app.screen, "#langsmith-sign-in-code")
            assert _PAGE in _text(app.screen, "#langsmith-sign-in-url")
            assert "browser is open" in _text(app.screen, "#langsmith-sign-in-status")

            browser.outcome.set_result(True)
            await _settle(pilot)

        assert browser.asked == [_EU]
        assert app.results == [True]
        assert app.toasts == ["Signed in to LangSmith (eu.api.smith.langchain.com)."]

    async def test_a_browser_that_did_not_open_tells_the_user_to_open_the_link(
        self, browser: _Browser
    ) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            screen = LangSmithSignInScreen()
            app.push_screen(screen)
            await browser.shown.wait()
            screen.show_code(_PAGE, "WXYZ-1234", opened_in_browser=False)
            await _settle(pilot)

            assert "Open the link below" in _text(screen, "#langsmith-sign-in-status")
            browser.outcome.set_result(True)
            await _settle(pilot)

    async def test_escape_cancels_and_stores_nothing(self, browser: _Browser) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithSignInScreen(), app.results.append)
            await browser.shown.wait()
            await pilot.press("escape")
            await _settle(pilot)

        assert app.results == [False]
        assert app.toasts == ["Sign-in cancelled."]
        assert langsmith_sign_in.get_session() is None

    async def test_a_declined_sign_in_says_why(self, browser: _Browser) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithSignInScreen(), app.results.append)
            await browser.shown.wait()
            browser.outcome.set_result(False)
            await _settle(pilot)

        assert app.results == [False]
        assert app.toasts == ["Sign-in failed: The sign-in was declined."]

    async def test_an_unexpected_failure_keeps_its_details_out_of_the_toast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _broken(*_args: object, **_kwargs: object) -> LangSmithSession:  # noqa: RUF029  # stands in for a coroutine
            msg = "token=super-secret"
            raise ValueError(msg)

        monkeypatch.setattr(langsmith_sign_in, "sign_in", _broken)
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithSignInScreen(), app.results.append)
            await _settle(pilot)

        assert app.results == [False]
        assert app.toasts == ["Sign-in failed: Something went wrong. Try again."]


class TestAccountScreen:
    """Signing in, signing out, and choosing whether dcode traces."""

    async def test_signed_out_it_offers_a_sign_in_that_turns_tracing_on(
        self, browser: _Browser
    ) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            assert "Not signed in" in _text(app.screen, "#langsmith-account-status")
            assert "api.smith.langchain.com" in _text(
                app.screen, "#langsmith-account-status"
            )
            assert "Enter sign in" in _text(app.screen, "#langsmith-account-help")

            await pilot.press("enter")
            await browser.shown.wait()
            browser.outcome.set_result(True)
            await _settle(pilot)

            account = app.screen
            assert isinstance(account, LangSmithAccountScreen)
            assert "Signed in to api.smith.langchain.com" in _text(
                account, "#langsmith-account-status"
            )
            assert "Tracing: on" in _text(account, "#langsmith-account-tracing")
            assert "T tracing off" in _text(account, "#langsmith-account-help")
            assert auth_store.uses_sign_in("langsmith")
            assert os.environ["LANGSMITH_TRACING"] == "true"

            await pilot.press("escape")
            await _settle(pilot)

        assert browser.asked == [_US]
        assert app.results == [LangSmithAccountResult.CHANGED]

    async def test_the_region_can_be_changed_before_signing_in(
        self, browser: _Browser
    ) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen())
            await _settle(pilot)
            await pilot.press("g")
            await _settle(pilot)
            assert "eu.api.smith.langchain.com" in _text(
                app.screen, "#langsmith-account-status"
            )

            await pilot.press("enter")
            await browser.shown.wait()
            browser.outcome.set_result(True)
            await _settle(pilot)

        assert browser.asked == [_EU]

    async def test_a_langsmith_dcode_is_already_pointed_at_is_offered_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://langsmith.internal.example")
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen())
            await _settle(pilot)

            assert "langsmith.internal.example" in _text(
                app.screen, "#langsmith-account-status"
            )

    @pytest.mark.usefixtures("browser")
    async def test_a_cancelled_sign_in_changes_nothing(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            await pilot.press("enter")
            await _settle(pilot)
            await pilot.press("escape")
            await _settle(pilot)
            await pilot.press("escape")
            await _settle(pilot)

        assert app.results == [None]
        assert not auth_store.uses_sign_in("langsmith")
        assert "LANGSMITH_TRACING" not in os.environ

    async def test_someone_already_signed_in_is_not_traced_until_they_choose_it(
        self,
    ) -> None:
        _sign_in_profile()
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            assert "Tracing: off" in _text(app.screen, "#langsmith-account-tracing")
            assert "LANGSMITH_TRACING" not in os.environ

            await pilot.press("t")
            await _settle(pilot)

            assert "Tracing: on" in _text(app.screen, "#langsmith-account-tracing")
            assert auth_store.uses_sign_in("langsmith")
            assert os.environ["LANGSMITH_TRACING"] == "true"
            assert app.toasts == ["LangSmith tracing is on."]

            await pilot.press("t")
            await _settle(pilot)

            assert "Tracing: off" in _text(app.screen, "#langsmith-account-tracing")
            assert not auth_store.uses_sign_in("langsmith")
            assert langsmith_sign_in.get_session() is not None

    async def test_a_paused_tracing_choice_says_what_pauses_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _sign_in_profile()
        auth_store.set_sign_in("langsmith")
        monkeypatch.setenv("DEEPAGENTS_CODE_LANGSMITH_TRACING", "false")
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen())
            await _settle(pilot)

            tracing = _text(app.screen, "#langsmith-account-tracing")
            assert "paused" in tracing
            assert "DEEPAGENTS_CODE_LANGSMITH_TRACING=false" in tracing

    @pytest.mark.usefixtures("browser")
    async def test_signing_out_ends_the_session_and_the_tracing_choice(self) -> None:
        _sign_in_profile()
        auth_store.set_sign_in("langsmith")
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            await pilot.press("s")
            await _signed_out(pilot)

            assert "Not signed in" in _text(app.screen, "#langsmith-account-status")
            assert langsmith_sign_in.get_session() is None
            assert not auth_store.uses_sign_in("langsmith")
            assert app.toasts == ["Signed out of LangSmith."]

            await pilot.press("escape")
            await _settle(pilot)

        assert app.results == [LangSmithAccountResult.CHANGED]

    async def test_signing_out_stops_this_session_from_tracing(
        self, browser: _Browser
    ) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            await pilot.press("enter")
            await _settle(pilot)
            browser.outcome.set_result(True)
            await _settle(pilot)
            assert os.environ.get("LANGSMITH_TRACING") == "true"

            await pilot.press("s")
            await _signed_out(pilot)

            # No credentials are left, so tracing must not stay switched on.
            assert langsmith_sign_in.get_session() is None
            assert os.environ.get("LANGSMITH_TRACING") == "false"

    async def test_signing_in_again_goes_to_the_same_langsmith(
        self, browser: _Browser
    ) -> None:
        _sign_in_profile(_EU)
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen())
            await _settle(pilot)
            await pilot.press("r")
            await browser.shown.wait()
            browser.outcome.set_result(True)
            await _settle(pilot)

        assert browser.asked == [_EU]

    async def test_a_stored_api_key_is_never_replaced_or_deleted(self) -> None:
        _sign_in_profile()
        auth_store.set_stored_key("langsmith", "lsv2_kept")
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen())
            await _settle(pilot)
            await pilot.press("t")
            await _settle(pilot)
            await pilot.press("t")
            await _settle(pilot)

        assert auth_store.get_stored_key("langsmith") == "lsv2_kept"
        assert not auth_store.uses_sign_in("langsmith")
        assert all("stored LangSmith API key" in toast for toast in app.toasts)
        assert app.toasts

    async def test_keys_that_do_not_apply_do_nothing(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            for key in ("s", "t", "r"):
                await pilot.press(key)
            await _settle(pilot)

            assert isinstance(app.screen, LangSmithAccountScreen)
            assert app.toasts == []
            assert not auth_store.uses_sign_in("langsmith")

    async def test_k_asks_for_an_api_key_instead(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            app.push_screen(LangSmithAccountScreen(), app.results.append)
            await _settle(pilot)
            await pilot.press("k")
            await _settle(pilot)

        assert app.results == [LangSmithAccountResult.API_KEY]


class TestManagerRow:
    """How the `/auth` list shows LangSmith and what selecting it opens."""

    @staticmethod
    def _row(screen: AuthManagerScreen) -> str:
        options = screen.query_one("#auth-manager-options", OptionList)
        return str(options.get_option("langsmith").prompt)

    @staticmethod
    async def _open(pilot: Pilot[None], app: _Host) -> AuthManagerScreen:
        app.push_screen(AuthManagerScreen(initial_provider="langsmith"))
        await _settle(pilot)
        return cast("AuthManagerScreen", app.screen)

    async def test_signed_out_the_row_offers_a_sign_in(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            manager = await self._open(pilot, app)

            assert "[missing]" in self._row(manager)
            assert "Enter sign in" in _text(manager, "#auth-manager-help")

            await pilot.press("enter")
            await _settle(pilot)

            assert isinstance(app.screen, LangSmithAccountScreen)

    async def test_signed_in_the_row_says_so_and_whether_tracing_is_on(self) -> None:
        _sign_in_profile()
        app = _Host()
        async with app.run_test() as pilot:
            manager = await self._open(pilot, app)

            assert "[signed in, tracing off]" in self._row(manager)
            assert "Enter manage" in _text(manager, "#auth-manager-help")

            await pilot.press("enter")
            await _settle(pilot)
            await pilot.press("t")
            await _settle(pilot)
            await pilot.press("escape")
            await _settle(pilot)

            assert app.screen is manager
            assert "[signed in, tracing on]" in self._row(manager)

        assert app.saved == ["langsmith"]

    async def test_an_api_key_keeps_the_key_prompt(self) -> None:
        _sign_in_profile()
        auth_store.set_stored_key("langsmith", "lsv2_test")
        app = _Host()
        async with app.run_test() as pilot:
            manager = await self._open(pilot, app)

            assert "signed in" not in self._row(manager)

            await pilot.press("enter")
            await _settle(pilot)

            assert isinstance(app.screen, AuthPromptScreen)

    async def test_the_key_prompt_is_one_key_away_from_the_sign_in_screen(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            await self._open(pilot, app)
            await pilot.press("enter")
            await _settle(pilot)
            await pilot.press("k")
            await _settle(pilot)

            assert isinstance(app.screen, AuthPromptScreen)

        assert app.saved == []

    async def test_closing_without_changes_tells_the_app_nothing(self) -> None:
        app = _Host()
        async with app.run_test() as pilot:
            manager = await self._open(pilot, app)
            await pilot.press("enter")
            await _settle(pilot)
            await pilot.press("escape")
            await _settle(pilot)

            assert app.screen is manager

        assert app.saved == []
