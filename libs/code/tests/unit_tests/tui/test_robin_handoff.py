"""Tests for moving the app between this machine and a Robin thread."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from deepagents_code.app import DeepAgentsApp, QueuedMessage
from deepagents_code.tui import robin_handoff
from unit_tests.tui.test_hosted_session import _Hosted, _hosted_app, _run_command

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.fixture(autouse=True)
def _robin_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robin is off until a person turns it on, which the tests here take as done."""
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")


class _HostedFromASession(_Hosted):
    """A hosted thread that was opened from a session on this machine."""

    @property
    def leave_arguments(self) -> tuple[str, ...]:
        return ("-r", "left-behind")


class _RobinSwitch:
    """The checks `/robin` makes before leaving, with what the person answers."""

    origin = "https://robin.example.com"
    issuer = "https://api.smith.example.com"

    def __init__(
        self,
        app: DeepAgentsApp,
        monkeypatch: pytest.MonkeyPatch,
        *,
        needs: object,
        answers: tuple[bool | str | None, ...] = (),
        refusal: str | None = None,
    ) -> None:
        from deepagents_code.client import robin_switch
        from deepagents_code.client.robin import RobinError

        self.app = app
        self.asked: list[object] = []
        self.agreed: list[tuple[str, str]] = []
        self.checked: list[str] = []
        self.threads_checked: list[str | None] = []
        self.said = AsyncMock()
        self.left = MagicMock()
        replies = iter(answers)

        async def ask(screen: object) -> bool | str | None:  # noqa: RUF029 - replaces an async method
            self.asked.append(screen)
            return next(replies)

        def check(origin: str, thread: str | None = None) -> None:
            self.checked.append(origin)
            self.threads_checked.append(thread)
            if refusal is not None:
                raise RobinError(refusal)

        monkeypatch.setattr(robin_switch, "_repository", lambda _cwd: "org/repo")
        monkeypatch.setattr(robin_switch, "needs", lambda _origin: needs)
        monkeypatch.setattr(
            robin_switch, "agree", lambda *pair: self.agreed.append(pair)
        )
        monkeypatch.setattr(robin_switch, "check_access", check)
        monkeypatch.setattr(app, "_push_screen_wait", ask)
        monkeypatch.setattr(app, "_mount_message", self.said)
        monkeypatch.setattr(
            robin_handoff, "_thread_to_return_to", AsyncMock(return_value="t1")
        )
        monkeypatch.setattr(app, "exit", self.left)

    async def run(self, command: str = "/robin https://robin.example.com") -> str:
        """Run the command to its end and return the last thing the app said."""
        await robin_handoff._move_to_robin(self.app, command)
        if not self.said.await_args_list:
            return ""
        return str(self.said.await_args_list[-1].args[0]._content)


class TestMoveBetweenThisMachineAndRobin:
    """`/robin` and `/local` end one session and start the other in its place."""

    async def test_robin_starts_a_thread_on_the_repository_and_remembers_the_way_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs

        app = DeepAgentsApp()
        switch = _RobinSwitch(app, monkeypatch, needs=Needs())

        await switch.run()

        assert app._relaunch == (
            "robin",
            "https://robin.example.com",
            "--repo",
            "org/repo",
            "--return-to",
            "t1",
        )
        switch.left.assert_called_once_with()
        assert switch.asked == []
        assert switch.checked == []

    @pytest.mark.parametrize(
        "response",
        [
            httpx.Response(404),
            httpx.Response(200, text="<html>"),
            httpx.Response(200, json={}),
        ],
    )
    async def test_a_pasted_page_does_not_end_the_local_session(
        self, monkeypatch: pytest.MonkeyPatch, response: httpx.Response
    ) -> None:
        from deepagents_code.client import robin_switch

        app = DeepAgentsApp()
        needs = robin_switch.needs
        switch = _RobinSwitch(app, monkeypatch, needs=None)
        monkeypatch.setattr(robin_switch, "needs", needs)
        client = httpx.Client

        transport = httpx.MockTransport(lambda _request: response)

        def offline(*, base_url: str, **_kwargs: object) -> httpx.Client:
            return client(base_url=base_url, transport=transport)

        monkeypatch.setattr(robin_switch.httpx, "Client", offline)

        said = await switch.run("/robin https://github.com/org/repo")

        assert "did not return Robin deployment information" in said
        assert app._relaunch is None
        switch.left.assert_not_called()

    async def test_a_new_deployment_gets_the_sign_in_only_after_a_yes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs
        from deepagents_code.tui.modals.robin_share import RobinShareScreen

        app = DeepAgentsApp()
        needs = Needs(_RobinSwitch.issuer, agreement=True)
        switch = _RobinSwitch(app, monkeypatch, needs=needs, answers=(False,))

        said = await switch.run()

        assert said == (
            "Robin: your LangSmith sign-in was not shared with robin.example.com."
        )
        assert [type(screen) for screen in switch.asked] == [RobinShareScreen]
        assert switch.agreed == []
        assert switch.checked == []
        assert app._relaunch is None
        switch.left.assert_not_called()

    async def test_agreeing_then_signing_in_leads_to_the_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs
        from deepagents_code.tui.modals.langsmith_sign_in import LangSmithSignInScreen
        from deepagents_code.tui.modals.robin_share import RobinShareScreen

        app = DeepAgentsApp()
        needs = Needs(_RobinSwitch.issuer, agreement=True, sign_in=True)
        switch = _RobinSwitch(app, monkeypatch, needs=needs, answers=(True, True))

        await switch.run()

        assert [type(screen) for screen in switch.asked] == [
            RobinShareScreen,
            LangSmithSignInScreen,
        ]
        assert switch.agreed == [(_RobinSwitch.origin, _RobinSwitch.issuer)]
        assert switch.checked == [_RobinSwitch.origin]
        assert app._relaunch is not None
        switch.left.assert_called_once_with()

    async def test_a_cancelled_sign_in_stays_in_this_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs

        app = DeepAgentsApp()
        needs = Needs(_RobinSwitch.issuer, sign_in=True)
        switch = _RobinSwitch(app, monkeypatch, needs=needs, answers=(False,))

        await switch.run()

        assert switch.checked == []
        assert app._relaunch is None
        switch.left.assert_not_called()

    async def test_an_account_robin_turns_away_is_told_so_without_leaving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs

        app = DeepAgentsApp()
        switch = _RobinSwitch(
            app,
            monkeypatch,
            needs=Needs(_RobinSwitch.issuer),
            refusal="your LangSmith account is not allowed to use this Robin.",
        )

        said = await switch.run()

        assert said == "Robin: your LangSmith account is not allowed to use this Robin."
        assert app._relaunch is None
        switch.left.assert_not_called()

    async def test_a_thread_that_is_not_there_is_found_out_before_leaving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client import robin_session
        from deepagents_code.client.robin_switch import Needs

        thread = "0d8f6f0c-6f0e-4c56-9d2e-0d3d3b9a6c11"
        robin_session.remember_recent(_RobinSwitch.origin)
        app = DeepAgentsApp()
        switch = _RobinSwitch(
            app,
            monkeypatch,
            needs=Needs(_RobinSwitch.issuer),
            refusal=f"Robin at robin.example.com has no thread {thread}.",
        )

        said = await switch.run(f"/robin https://smith.example.com/agents/{thread}")

        assert switch.threads_checked == [thread]
        assert said == f"Robin: Robin at robin.example.com has no thread {thread}."
        assert app._relaunch is None
        switch.left.assert_not_called()

    async def test_a_deployment_has_to_be_named_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs
        from deepagents_code.tui.modals.robin_where import RobinWhereScreen

        app = DeepAgentsApp()
        switch = _RobinSwitch(
            app, monkeypatch, needs=Needs(), answers=("https://robin.example.com",)
        )

        await switch.run("/robin")

        # Asked here, in place of being told to type the command again.
        assert [type(screen) for screen in switch.asked] == [RobinWhereScreen]
        assert app._relaunch == (
            "robin",
            "https://robin.example.com",
            "--repo",
            "org/repo",
            "--return-to",
            "t1",
        )
        switch.left.assert_called_once_with()

    async def test_not_saying_where_robin_is_leaves_the_session_as_it_was(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.client.robin_switch import Needs

        app = DeepAgentsApp()
        switch = _RobinSwitch(app, monkeypatch, needs=Needs(), answers=(None,))

        said = await switch.run("/robin")

        assert said == ""
        assert app._relaunch is None
        switch.left.assert_not_called()

    @pytest.mark.parametrize("during_lookup", [False, True])
    async def test_robin_stays_while_something_typed_meanwhile_waits_to_be_sent(
        self, monkeypatch: pytest.MonkeyPatch, *, during_lookup: bool
    ) -> None:
        """The session that takes this one's place starts with nothing queued."""
        from deepagents_code.client.robin_switch import Needs

        app = DeepAgentsApp()
        switch = _RobinSwitch(app, monkeypatch, needs=Needs())
        waiting = QueuedMessage(text="And then this", mode="normal")

        def find_thread(_app: DeepAgentsApp) -> str:
            app._pending_messages.append(waiting)
            return "t1"

        if during_lookup:
            monkeypatch.setattr(
                robin_handoff,
                "_thread_to_return_to",
                AsyncMock(side_effect=find_thread),
            )
        else:
            app._pending_messages.append(waiting)

        said = await switch.run()

        assert said.startswith("Robin: still here")
        assert app._relaunch is None
        switch.left.assert_not_called()
        assert [waiting.text for waiting in app._pending_messages] == ["And then this"]

    async def test_what_the_service_queued_does_not_keep_the_session_from_leaving(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_HostedFromASession())
        left = MagicMock()
        monkeypatch.setattr(app, "exit", left)
        # The service has what it announced, so nothing of it is lost.
        announced = QueuedMessage(
            text="Asked on the web", mode="normal", origin="external"
        )
        app._pending_messages.append(announced)

        await app._handle_command("/local")

        assert app._relaunch == ("-r", "left-behind")
        left.assert_called_once_with()

    async def test_local_stays_while_something_typed_meanwhile_waits_to_be_sent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_HostedFromASession())
        left = MagicMock()
        monkeypatch.setattr(app, "exit", left)
        app._pending_messages.append(QueuedMessage(text="And then this", mode="normal"))

        said = await _run_command(app, "/local", monkeypatch)

        assert said.startswith("Still here")
        assert app._relaunch is None
        left.assert_not_called()

    async def test_robin_is_neither_offered_nor_started_until_it_is_turned_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DEEPAGENTS_CODE_ROBIN")
        app = DeepAgentsApp()
        left = MagicMock()
        monkeypatch.setattr(app, "exit", left)

        said = await _run_command(app, "/robin", monkeypatch)

        assert "DEEPAGENTS_CODE_ROBIN=1" in said
        assert "/robin" not in [entry.name for entry in app._command_menu()]
        assert app._relaunch is None
        left.assert_not_called()

    def test_robin_is_offered_once_it_is_turned_on(self) -> None:
        offered = [entry.name for entry in DeepAgentsApp()._command_menu()]

        assert "/robin" in offered

    async def test_local_goes_back_to_the_session_left_behind(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_HostedFromASession())
        left = MagicMock()
        monkeypatch.setattr(app, "exit", left)

        await app._handle_command("/local")

        assert app._relaunch == ("-r", "left-behind")
        left.assert_called_once_with()

    @pytest.mark.parametrize(
        ("app", "command", "said"),
        [
            (
                lambda: _hosted_app(_Hosted()),
                "/robin",
                "This is already a Robin thread. /local goes back to this machine.",
            ),
            (DeepAgentsApp, "/local", "This session is already on this machine."),
        ],
    )
    async def test_a_session_already_there_stays_put(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        command: str,
        said: str,
    ) -> None:
        session = app()
        left = MagicMock()
        monkeypatch.setattr(session, "exit", left)

        assert await _run_command(session, command, monkeypatch) == said
        assert session._relaunch is None
        left.assert_not_called()
