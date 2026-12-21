"""Moving a dcode session into a Robin thread, and back."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest

from deepagents_code import app as dcode_app, main as dcode_main
from deepagents_code.client import robin_session, robin_switch
from deepagents_code.client.commands import robin as robin_command
from deepagents_code.client.robin import RobinError
from deepagents_code.client.robin_switch import Needs, Target

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_code.client.robin_agent import RobinAgent

_ORIGIN = "https://robin.example.com"
_API = f"{_ORIGIN}/dashboard/api"
_LANGSMITH = "https://api.smith.example.com"
_THREAD = "0d8f6f0c-6f0e-4c56-9d2e-0d3d3b9a6c11"
_WEEK = 7 * 24 * 60 * 60.0


@pytest.fixture(autouse=True)
def profile_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own LangSmith profile file, and a GitHub checkout."""
    path = tmp_path / "langsmith.json"
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(path))
    monkeypatch.delenv("LANGSMITH_PROFILE", raising=False)
    monkeypatch.setattr(robin_switch, "_repository", lambda _cwd: "org/repo")
    return path


def _signed_in(path: Path, token: str = "tok") -> None:
    path.write_text(
        json.dumps(
            {
                "current_profile": "default",
                "profiles": {
                    "default": {
                        "api_url": _LANGSMITH,
                        "oauth": {
                            "access_token": token,
                            "refresh_token": "refresh",
                            "expires_at": "2999-01-01T00:00:00Z",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )


class _Robin:
    """A deployment reached without a network, recording what it was sent."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        issuer: str | None = _LANGSMITH,
        accepts: str = "tok",
        reachable: bool = True,
    ) -> None:
        self.issuer = issuer
        self.accepts = f"Bearer {accepts}"
        self.reachable = reachable
        self.requests: list[httpx.Request] = []
        self.threads: dict[str, int] = {_THREAD: 200}
        client = httpx.Client

        def offline(**kwargs: object) -> httpx.Client:
            return client(**kwargs, transport=httpx.MockTransport(self._answer))  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(robin_switch.httpx, "Client", offline)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.reachable:
            msg = "no route"
            raise httpx.ConnectError(msg, request=request)
        if request.url.path.endswith("/desktop/environments"):
            named = {"issuer": self.issuer} if self.issuer else None
            return httpx.Response(200, json={"langsmith_sign_in": named})
        if request.headers.get("authorization") != self.accepts:
            return httpx.Response(401, json={})
        if "/threads/" in request.url.path:
            thread = request.url.path.rpartition("/")[2]
            return httpx.Response(self.threads.get(thread, 404), json={})
        return httpx.Response(200, json={})

    @property
    def credentials(self) -> list[str]:
        return [
            request.headers["authorization"]
            for request in self.requests
            if "authorization" in request.headers
        ]


@pytest.mark.parametrize(
    ("typed", "goes_to"),
    [
        ("", Target(_ORIGIN, repo="org/repo")),
        ("  ", Target(_ORIGIN, repo="org/repo")),
        ("other/project", Target(_ORIGIN, repo="other/project")),
        (_THREAD, Target(_ORIGIN, thread=_THREAD)),
        (_THREAD.upper(), Target(_ORIGIN, thread=_THREAD)),
        (f"{_ORIGIN}/threads/{_THREAD}", Target(_ORIGIN, thread=_THREAD)),
        (
            f"https://smith.example.com/o/ws/agents/{_THREAD}",
            Target(_ORIGIN, thread=_THREAD),
        ),
        (
            "https://staging.example.com/",
            Target("https://staging.example.com", repo="org/repo"),
        ),
    ],
)
def test_what_was_typed_after_the_command_says_where_to_go(
    typed: str, goes_to: Target
) -> None:
    robin_session.remember_recent(_ORIGIN)

    assert robin_switch.target(typed, "/work") == goes_to


@pytest.mark.parametrize(
    ("typed", "problem"),
    [
        ("two words", "usage: /robin"),
        ("not-a-thing", "usage: /robin"),
        ("-x/y", "usage: /robin"),
        ("http://robin.example.com", "HTTPS origin"),
        ("https://user@robin.example.com", "HTTPS origin"),
    ],
)
def test_something_that_makes_no_sense_is_refused(typed: str, problem: str) -> None:
    robin_session.remember_recent(_ORIGIN)

    with pytest.raises(RobinError, match=problem):
        robin_switch.target(typed, "/work")


@pytest.mark.parametrize("typed", ["", "other/project", _THREAD])
def test_a_deployment_has_to_be_named_once(typed: str) -> None:
    with pytest.raises(RobinError, match="does not know where your Robin is"):
        robin_switch.target(typed, "/work")

    assert robin_switch.target(_ORIGIN, "/work") == Target(_ORIGIN, repo="org/repo")


def test_a_thread_link_cannot_stand_in_for_the_deployment() -> None:
    # A thread's page is often on the web app's host, not the deployment's.
    link = f"https://smith.example.com/o/ws/agents/{_THREAD}"

    with pytest.raises(RobinError, match="does not say which Robin deployment"):
        robin_switch.target(link, "/work")


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (404, r"Robin at robin\.example\.com has no thread .* another deployment"),
        (403, "does not let you open thread"),
        (500, r"could not look up the thread \(HTTP 500\)"),
    ],
)
def test_a_thread_the_deployment_does_not_have_is_found_out_before_leaving(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path, answer: int, problem: str
) -> None:
    _signed_in(profile_file)
    robin_switch.agree(_ORIGIN, _LANGSMITH)
    deployment = _Robin(monkeypatch)

    robin_switch.check_access(_ORIGIN, _THREAD)

    deployment.threads[_THREAD] = answer
    with pytest.raises(RobinError, match=problem):
        robin_switch.check_access(_ORIGIN, _THREAD)


def test_the_deployment_last_chatted_with_is_kept_beside_everything_else() -> None:
    robin_session.remember(_API, "session", _WEEK)
    robin_session.share_langsmith(_API, _LANGSMITH)

    robin_session.remember_recent(_ORIGIN)
    robin_session.forget(_API)

    assert robin_session.recent() == _ORIGIN
    assert robin_session.shares_langsmith(_API, _LANGSMITH)


@pytest.mark.parametrize(
    ("goes_to", "return_to", "started_with"),
    [
        (Target(_ORIGIN), None, ("robin", _ORIGIN)),
        (
            Target(_ORIGIN, repo="org/repo"),
            "t1",
            ("robin", _ORIGIN, "--repo", "org/repo", "--return-to", "t1"),
        ),
        (
            Target(_ORIGIN, thread=_THREAD),
            None,
            ("robin", _ORIGIN, "--thread", _THREAD),
        ),
    ],
)
def test_the_next_session_is_started_on_the_thread(
    monkeypatch: pytest.MonkeyPatch,
    goes_to: Target,
    return_to: str | None,
    started_with: tuple[str, ...],
) -> None:
    assert robin_switch.arguments(goes_to, return_to=return_to) == started_with
    monkeypatch.setattr(sys, "argv", ["dcode", *started_with])
    parsed = dcode_main.parse_args()
    assert parsed.backend == _ORIGIN
    assert (parsed.thread, parsed.repo) == (goes_to.thread, goes_to.repo)
    assert parsed.return_to == return_to


def test_going_back_reopens_the_session_left_behind() -> None:
    assert robin_switch.leave_arguments("t1") == ("-r", "t1")
    assert robin_switch.leave_arguments(None) == ()


def test_a_deployment_with_its_own_sign_in_needs_nothing_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _Robin(monkeypatch, issuer=None)

    assert robin_switch.needs(_ORIGIN) == Needs()
    robin_switch.check_access(_ORIGIN)

    assert deployment.credentials == []


def test_finding_out_what_is_needed_sends_no_credential(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    deployment = _Robin(monkeypatch)

    assert robin_switch.needs(_ORIGIN) == Needs(
        _LANGSMITH, agreement=True, sign_in=True
    )

    _signed_in(profile_file)
    assert robin_switch.needs(_ORIGIN) == Needs(_LANGSMITH, agreement=True)

    robin_switch.agree(_ORIGIN, _LANGSMITH)
    assert robin_switch.needs(_ORIGIN) == Needs(_LANGSMITH)
    assert deployment.credentials == []


def test_the_sign_in_is_not_sent_to_a_deployment_nobody_agreed_to(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file)
    deployment = _Robin(monkeypatch)

    with pytest.raises(RobinError, match=r"not shared with robin\.example\.com"):
        robin_switch.check_access(_ORIGIN)
    assert deployment.credentials == []

    robin_switch.agree(_ORIGIN, _LANGSMITH)
    robin_switch.check_access(_ORIGIN)
    assert deployment.credentials == ["Bearer tok"]


def test_agreeing_to_one_langsmith_does_not_cover_another(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file)
    robin_switch.agree(_ORIGIN, "https://eu.api.smith.example.com")
    deployment = _Robin(monkeypatch)

    with pytest.raises(RobinError, match="not shared"):
        robin_switch.check_access(_ORIGIN)

    assert deployment.credentials == []


def test_an_account_the_deployment_turns_away_is_reported_before_leaving(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, token="stale")
    robin_switch.agree(_ORIGIN, _LANGSMITH)
    _Robin(monkeypatch, accepts="tok")

    with pytest.raises(RobinError, match="no longer accepts your LangSmith sign-in"):
        robin_switch.check_access(_ORIGIN)


def test_a_deployment_that_cannot_be_reached_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _Robin(monkeypatch, reachable=False)

    with pytest.raises(RobinError, match=r"Could not reach Robin at robin\.example"):
        robin_switch.needs(_ORIGIN)


class _Chat:
    """`dcode robin` with the app and the network replaced."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, *, leaves_for: tuple[str, ...] | None
    ) -> None:
        self.agents: list[RobinAgent] = []
        self.restarted_with: list[tuple[str, ...]] = []
        sync_client, async_client = httpx.Client, httpx.AsyncClient

        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/desktop/environments"):
                return httpx.Response(200, json={"langsmith_sign_in": None})
            return httpx.Response(200, json={})

        async def run_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:  # noqa: RUF029 - replaces an async function
            self.agents.append(agent)
            return SimpleNamespace(thread_id=None, relaunch=leaves_for)

        def restart(*, arguments: tuple[str, ...]) -> None:
            # The real one replaces the process, so it never comes back.
            self.restarted_with.append(arguments)
            raise SystemExit(0)

        def offline(**kwargs: object) -> httpx.Client:
            return sync_client(**kwargs, transport=httpx.MockTransport(answer))  # ty: ignore[invalid-argument-type]

        def offline_async(**kwargs: object) -> httpx.AsyncClient:
            return async_client(**kwargs, transport=httpx.MockTransport(answer))  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(robin_command, "sign_in", lambda _http: ("session", _WEEK))
        monkeypatch.setattr(dcode_app, "run_textual_app", run_app)
        monkeypatch.setattr(dcode_main, "_restart_current_process", restart)
        monkeypatch.setattr(robin_command.httpx, "Client", offline)
        monkeypatch.setattr(robin_command.httpx, "AsyncClient", offline_async)


def test_a_chat_remembers_its_deployment_for_the_next_launch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)

    assert robin_command.run_robin_command(None, thread=None, repo=None) == 1
    assert "pass your Robin deployment's URL once" in capsys.readouterr().err

    assert robin_command.run_robin_command(_ORIGIN, thread=None, repo=None) == 0
    assert robin_command.run_robin_command(None, thread=None, repo=None) == 0

    assert robin_session.recent() == _ORIGIN
    assert len(chat.agents) == 2
    assert chat.restarted_with == []


def test_leaving_a_robin_chat_starts_the_session_it_came_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=("-r", "t1"))

    with pytest.raises(SystemExit):
        robin_command.run_robin_command(
            _ORIGIN, thread=None, repo="org/repo", return_to="t1"
        )

    assert chat.agents[0].leave_arguments == ("-r", "t1")
    assert chat.restarted_with == [("-r", "t1")]


def test_a_robin_chat_can_move_to_another_thread_of_its_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)

    robin_command.run_robin_command(
        _ORIGIN, thread=None, repo="org/repo", return_to="t1"
    )
    agent = chat.agents[0]

    # An existing thread has its own repository. A new one keeps this
    # session's. Either way the next session still knows the way back.
    assert agent.thread_arguments(_THREAD) == (
        "robin",
        _ORIGIN,
        "--thread",
        _THREAD,
        "--return-to",
        "t1",
    )
    assert agent.thread_arguments(None) == (
        "robin",
        _ORIGIN,
        "--repo",
        "org/repo",
        "--return-to",
        "t1",
    )


def test_a_robin_chat_started_on_its_own_goes_back_to_a_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)

    assert robin_command.run_robin_command(_ORIGIN, thread=None, repo=None) == 0

    assert chat.agents[0].leave_arguments == ()
