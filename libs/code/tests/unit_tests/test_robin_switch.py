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
def _robin_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robin is off until a person turns it on, which the tests here take as done."""
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")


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
        (f"smith.example.com/o/ws/agents/{_THREAD}", Target(_ORIGIN, thread=_THREAD)),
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
        ("http://robin.example.com", "HTTPS URL"),
        ("https://user@robin.example.com", "HTTPS URL"),
        ("https://robin.example.com/prefix/../other", "HTTPS URL"),
    ],
)
def test_something_that_makes_no_sense_is_refused(typed: str, problem: str) -> None:
    robin_session.remember_recent(_ORIGIN)

    with pytest.raises(RobinError, match=problem):
        robin_switch.target(typed, "/work")


@pytest.mark.parametrize("typed", ["not-a-thing", "-x/y", "two words"])
def test_nonsense_is_refused_before_asking_where_robin_is(typed: str) -> None:
    with pytest.raises(RobinError, match="usage: /robin") as refused:
        robin_switch.target(typed, "/work")

    # Asking for the address first would end in the same refusal.
    assert not isinstance(refused.value, robin_switch.UnknownDeploymentError)


@pytest.mark.parametrize("typed", ["", "other/project", _THREAD])
def test_a_deployment_has_to_be_named_once(typed: str) -> None:
    with pytest.raises(RobinError, match="does not know where your Robin is"):
        robin_switch.target(typed, "/work")

    assert robin_switch.target(_ORIGIN, "/work") == Target(_ORIGIN, repo="org/repo")


def test_a_deployment_named_when_asked_stands_in_for_one_remembered() -> None:
    with pytest.raises(robin_switch.UnknownDeploymentError):
        robin_switch.target(_THREAD, "/work")

    assert robin_switch.target("", "/work", origin=_ORIGIN) == Target(
        _ORIGIN, repo="org/repo"
    )
    assert robin_switch.target(_THREAD, "/work", origin=_ORIGIN) == Target(
        _ORIGIN, thread=_THREAD
    )


@pytest.mark.parametrize(
    "typed", [_ORIGIN, f" {_ORIGIN}/ ", _ORIGIN.removeprefix("https://")]
)
def test_an_address_is_read_the_way_a_person_types_one(typed: str) -> None:
    assert robin_switch.named(typed) == _ORIGIN


@pytest.mark.parametrize(
    "typed",
    ["http://robin.example.com", "robin.example.com/prefix//robin", "two words", ""],
)
def test_what_is_not_a_deployments_address_is_refused(typed: str) -> None:
    with pytest.raises(RobinError):
        robin_switch.named(typed)


def test_switch_connects_to_a_prefixed_deployment(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    backend = f"{_ORIGIN}/v1/platform/robin"
    typed = "https://Robin.example.com:443/v1/platform/robin/"
    target = robin_switch.target(typed, "/work")
    assert (
        robin_switch.named(typed.removeprefix("https://")) == target.origin == backend
    )
    assert robin_switch.arguments(target, return_to=None) == (
        "robin",
        backend,
        "--repo",
        "org/repo",
    )
    _signed_in(profile_file)
    deployment = _Robin(monkeypatch)
    assert robin_switch.needs(target.origin) == Needs(issuer=_LANGSMITH, agreement=True)
    robin_switch.agree(target.origin, _LANGSMITH)
    robin_switch.check_access(target.origin, _THREAD)

    assert [str(request.url) for request in deployment.requests] == [
        f"{backend}/dashboard/api/{endpoint}"
        for endpoint in ("desktop/environments", "me", f"threads/{_THREAD}")
    ]
    assert {request.headers["Origin"] for request in deployment.requests} == {_ORIGIN}
    assert "authorization" not in deployment.requests[0].headers
    assert deployment.credentials == ["Bearer tok", "Bearer tok"]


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


@pytest.mark.parametrize("not_a_thread", ["--yolo", "-m", "", "t1 --yolo"])
def test_going_back_never_takes_an_option_for_the_thread_to_reopen(
    not_a_thread: str,
) -> None:
    assert robin_switch.leave_arguments(not_a_thread) == ()


_STARTED_WITH = (
    "--sandbox",
    "modal",
    "--sandbox-setup",
    "setup.sh",
    "-S",
    "ls,cat",
    "--mcp-config",
    "mcp.json",
    "--no-mcp",
    "--no-tracing",
    "--trust-project-hooks",
    "--no-interpreter",
    "-e",
    "one.py",
    "-e",
    "two.py",
)
"""Options that say where a session's work runs and what it may use."""

_ASKED_ONCE = ("-r", "t0", "-m", "do it", "-M", "some-model", "-a", "coder", "--yolo")
"""Options that ask for something once, or that a session can change itself."""

_SETUP = (
    "--sandbox=modal",
    "--sandbox-setup=setup.sh",
    "--shell-allow-list=ls,cat",
    "--mcp-config=mcp.json",
    "--no-tracing",
    "--no-mcp",
    "--trust-project-hooks",
    "--no-interpreter",
    "--extension=one.py",
    "--extension=two.py",
)


def test_a_session_comes_back_from_robin_set_up_as_it_was() -> None:
    parser = dcode_main.build_parser()
    started = parser.parse_args([*_STARTED_WITH, *_ASKED_ONCE])

    setup = robin_switch.setup_of(started)
    assert setup == _SETUP

    leaving = robin_switch.carrying(("robin", _ORIGIN, "--return-to", "t1"), setup)
    in_robin = parser.parse_args(list(leaving))
    assert in_robin.return_to == "t1"
    back = robin_switch.leave_arguments(
        in_robin.return_to, robin_switch.carried(in_robin.return_with)
    )
    assert back == ("-r", "t1", *_SETUP)

    reopened = parser.parse_args(list(back))
    for held in ("sandbox", "sandbox_setup", "shell_allow_list", "mcp_config"):
        assert getattr(reopened, held) == getattr(started, held)
    for held in ("no_mcp", "no_tracing", "trust_project_hooks", "interpreter"):
        assert getattr(reopened, held) == getattr(started, held)
    assert reopened.extension == ["one.py", "two.py"]
    # What was asked for once is not asked for again, and the reopened thread
    # keeps the model, agent and approvals it was left with.
    assert reopened.resume_thread == "t1"
    assert reopened.initial_prompt is None
    assert (reopened.model, reopened.agent) == (None, None)
    assert not reopened.yolo


def test_a_session_started_plainly_takes_nothing_along() -> None:
    started = dcode_main.build_parser().parse_args([])
    leaving = ("robin", _ORIGIN)

    assert robin_switch.setup_of(started) == ()
    assert robin_switch.carrying(leaving, ()) == leaving
    assert robin_switch.leave_arguments(None, ("--no-mcp",)) == ("--no-mcp",)


def test_only_a_move_to_robin_takes_the_setup_along() -> None:
    assert robin_switch.carrying(("-r", "t1"), ("--no-mcp",)) == ("-r", "t1")


@pytest.mark.parametrize(
    "slipped_in",
    [
        '["--yolo"]',
        '["--no-mcp", "-m=rm -rf"]',
        '["--no-mcp", 3]',
        '{"--no-mcp": 1}',
        "--no-mcp",
        "",
    ],
)
def test_nothing_but_a_setup_comes_back_from_robin(slipped_in: str) -> None:
    assert robin_switch.carried(slipped_in) == ()
    assert robin_switch.carried(None) == ()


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
    assert [r.url.path for r in deployment.requests[-1:]] == ["/dashboard/api/me"]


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


@pytest.mark.parametrize(
    ("typed", "backend"),
    [
        (_ORIGIN, _ORIGIN),
        ("Robin.example.com:443/v1/platform/robin/ ", f"{_ORIGIN}/v1/platform/robin"),
    ],
)
def test_a_first_launch_at_a_terminal_asks_where_robin_is(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str,
    backend: str,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)
    asked: list[str] = []

    def answer(prompt: str) -> str:
        asked.append(prompt)
        return typed

    monkeypatch.setattr(robin_command, "_at_a_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", answer)

    assert robin_command.run_robin_command(None, thread=None, repo=None) == 0
    # Remembered, so the next launch does not ask.
    assert robin_command.run_robin_command(None, thread=None, repo=None) == 0

    assert asked == ["Robin HTTPS deployment URL (optional path prefix): "]
    assert "does not know where your Robin is yet" in capsys.readouterr().out
    assert robin_session.recent() == backend
    assert len(chat.agents) == 2


@pytest.mark.parametrize("typed", ["", EOFError(), "ftp://robin.example.com"])
def test_a_first_launch_given_no_usable_url_starts_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    typed: str | Exception,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)

    def answer(_prompt: str) -> str:
        if isinstance(typed, Exception):
            raise typed
        return typed

    monkeypatch.setattr(robin_command, "_at_a_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", answer)

    assert robin_command.run_robin_command(None, thread=None, repo=None) == 1

    assert capsys.readouterr().err.startswith("Robin: ")
    assert robin_session.recent() is None
    assert chat.agents == []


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


def test_a_robin_chat_keeps_the_setup_to_go_back_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)
    setup = ("--sandbox=modal", "--no-mcp")

    robin_command.run_robin_command(
        _ORIGIN,
        thread=None,
        repo="org/repo",
        return_to="t1",
        return_with=json.dumps(setup),
    )
    agent = chat.agents[0]

    assert agent.leave_arguments == ("-r", "t1", *setup)


def test_a_robin_chat_started_on_its_own_goes_back_to_a_new_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = _Chat(monkeypatch, leaves_for=None)

    assert robin_command.run_robin_command(_ORIGIN, thread=None, repo=None) == 0

    assert chat.agents[0].leave_arguments == ()
