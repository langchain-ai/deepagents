"""`dcode robin` signing in with the person's LangSmith sign-in."""

from __future__ import annotations

import asyncio
import builtins
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest

from deepagents_code import app as dcode_app
from deepagents_code.client import robin, robin_session
from deepagents_code.client.commands import robin as robin_command
from deepagents_code.integrations import langsmith_bearer, langsmith_sign_in
from deepagents_code.integrations.langsmith_sign_in import (
    LangSmithSession,
    LangSmithSignInError,
)

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_code.client.robin_agent import RobinAgent

_ORIGIN = "https://robin.example.com"
_API = f"{_ORIGIN}/dashboard/api"
_LANGSMITH = "https://api.smith.example.com"
_OTHER_LANGSMITH = "https://eu.api.smith.example.com"
_WEEK = 7 * 24 * 60 * 60.0


@pytest.fixture(autouse=True)
def _robin_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robin is off until a person turns it on, which the tests here take as done."""
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")


@pytest.fixture(autouse=True)
def profile_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own LangSmith profile file."""
    path = tmp_path / "langsmith.json"
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(path))
    monkeypatch.delenv("LANGSMITH_PROFILE", raising=False)
    return path


class _Person:
    """Whoever is at the terminal, and what they were asked."""

    def __init__(self) -> None:
        self.here = True
        self.answer = "y"
        self.asked: list[str] = []

    def reply(self, prompt: str) -> str:
        self.asked.append(prompt)
        return self.answer


@pytest.fixture(autouse=True)
def person(monkeypatch: pytest.MonkeyPatch) -> _Person:
    """Put someone at the terminal who agrees to share their sign-in."""
    someone = _Person()
    monkeypatch.setattr(robin_command, "_at_a_terminal", lambda: someone.here)
    monkeypatch.setattr(builtins, "input", someone.reply)
    return someone


def _signed_in(path: Path, **profiles: tuple[str, str]) -> None:
    """Write profiles signed in through the browser: name -> (LangSmith, token)."""
    path.write_text(
        json.dumps(
            {
                "current_profile": next(iter(profiles)),
                "profiles": {
                    name: {
                        "api_url": api_url,
                        "oauth": {
                            "access_token": token,
                            "refresh_token": f"refresh-{token}",
                            "expires_at": "2999-01-01T00:00:00Z",
                        },
                    }
                    for name, (api_url, token) in profiles.items()
                },
            }
        ),
        encoding="utf-8",
    )


class _Robin:
    """A deployment that trusts one LangSmith, and records how it was reached."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        accepts: str,
        refusal: httpx.Response | None = None,
    ) -> None:
        self.accepts = f"Bearer {accepts}"
        self.refusal = refusal or httpx.Response(401, json={})
        self.requests: list[httpx.Request] = []
        self.robin_sign_ins = 0
        self.langsmith_sign_ins: list[str | None] = []
        self.chats = 0
        self.opened = asyncio.Event()
        self.clients = 0
        sync_client, async_client = httpx.Client, httpx.AsyncClient

        def robin_sign_in(http: httpx.Client) -> tuple[str, float | None]:
            del http
            self.robin_sign_ins += 1
            return "robin-session", _WEEK

        async def run_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:
            if agent.pending_connection is not None:
                self.opened.set()
                await asyncio.wait({agent.pending_connection})
                if agent.pending_connection.exception() is not None:
                    return SimpleNamespace(thread_id=None, relaunch=None)
            self.chats += 1
            # Twice, so a cookie the deployment set would come back if kept.
            await agent._client._http.get("me")
            await agent._client._http.get("me")
            return SimpleNamespace(thread_id=None, relaunch=None)

        def offline(**kwargs: object) -> httpx.Client:
            self.clients += 1
            return sync_client(**kwargs, transport=httpx.MockTransport(self._answer))  # ty: ignore[invalid-argument-type]

        def offline_async(**kwargs: object) -> httpx.AsyncClient:
            self.clients += 1
            return async_client(**kwargs, transport=httpx.MockTransport(self._answer))  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(robin_command, "sign_in", robin_sign_in)
        monkeypatch.setattr(dcode_app, "run_textual_app", run_app)
        monkeypatch.setattr(robin_command.httpx, "Client", offline)
        monkeypatch.setattr(robin_command.httpx, "AsyncClient", offline_async)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        match request.method, request.url.path:
            case "GET", "/dashboard/api/desktop/environments":
                return httpx.Response(
                    200,
                    json={"langsmith_sign_in": {"issuer": _LANGSMITH}},
                    headers={"set-cookie": "osw_session=early; Path=/"},
                )
            case "GET", "/dashboard/api/me":
                if request.headers.get("authorization") != self.accepts:
                    return self.refusal
                # Robin prefers its own cookie; offering one must change nothing.
                return httpx.Response(
                    200, json={}, headers={"set-cookie": "osw_session=sneaky; Path=/"}
                )
            case _:
                pytest.fail(f"Unexpected request: {request.method} {request.url.path}")

    def sign_in_to_langsmith(
        self, monkeypatch: pytest.MonkeyPatch, path: Path, token: str
    ) -> None:
        """Make a LangSmith browser sign-in succeed, leaving `token` behind."""

        async def sign_in(*, api_url: str | None = None) -> LangSmithSession:  # noqa: RUF029 - replaces an async function
            self.langsmith_sign_ins.append(api_url)
            _signed_in(path, default=(api_url or "", token))
            return LangSmithSession(profile="default", api_url=api_url or "")

        monkeypatch.setattr(langsmith_sign_in, "sign_in", sign_in)

    @property
    def chat_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if r.url.path.endswith("/me")][1:]


def _run(*, sign_out: bool = False) -> int:
    return robin_command.run_robin_command(
        _ORIGIN, thread=None, repo=None, sign_out=sign_out
    )


def _credentials_sent(deployment: _Robin) -> list[str]:
    return [
        request.headers["authorization"]
        for request in deployment.requests
        if "authorization" in request.headers
    ]


def test_discovery_access_and_chat_share_one_connection_pool(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")
    assert _run() == 0
    assert deployment.clients == 1
    # The first two requests are discovery and access. Only the chat gets
    # the long read timeout needed for streaming.
    assert [r.extensions["timeout"]["read"] for r in deployment.requests] == [
        15,
        15,
        300,
        300,
    ]


def test_one_interrupt_at_consent_leaves_nothing_shared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment = _Robin(monkeypatch, accepts="tok")

    def interrupt(_prompt: str) -> str:
        # Inside Runner.run the first Ctrl+C only queues cancellation. It
        # cannot interrupt input(), so the person could still answer yes.
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", interrupt)
    assert _run() == 1
    assert not robin_session.shares_langsmith(_API, _LANGSMITH)
    assert _credentials_sent(deployment) == []
    assert deployment.chats == 0


def test_ui_import_overlaps_consent_without_taking_over_the_terminal(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
) -> None:
    import threading

    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")
    importing = threading.Event()
    prompting = threading.Event()

    def load(name: str) -> None:
        assert name == "deepagents_code.app"
        importing.set()
        assert prompting.wait(timeout=5)

    def agree(_prompt: str) -> str:
        assert threading.current_thread() is threading.main_thread()
        prompting.set()
        assert importing.wait(timeout=5)
        assert deployment.chats == 0
        return "y"

    monkeypatch.setattr(robin_command, "import_module", load)
    monkeypatch.setattr(builtins, "input", agree)
    assert _run() == 0
    assert deployment.chats == 1


def test_a_deployment_gets_the_sign_in_only_once_the_person_agrees(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    person: _Person,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")
    person.answer = ""

    assert _run() == 1

    assert _credentials_sent(deployment) == []
    assert deployment.chats == 0
    assert person.asked == [
        "Share your LangSmith sign-in with robin.example.com? [y/N] "
    ]
    output = capsys.readouterr()
    assert "robin.example.com asks for your LangSmith sign-in" in output.out
    assert "api.smith.example.com" in output.out
    assert "was not shared with robin.example.com" in output.err

    person.answer = "y"
    assert _run() == 0
    assert _credentials_sent(deployment)


def test_consent_names_the_specific_path_prefix(person: _Person) -> None:
    person.answer = "y"
    assert robin_command._agrees_to_share(
        "https://api.smith.example.com/v1/platform/robin/dashboard/api", _LANGSMITH
    )
    assert person.asked == [
        (
            "Share your LangSmith sign-in with "
            "api.smith.example.com/v1/platform/robin? [y/N] "
        )
    ]


def test_someone_who_declines_is_not_sent_to_sign_in(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path, person: _Person
) -> None:
    deployment = _Robin(monkeypatch, accepts="new")
    deployment.sign_in_to_langsmith(monkeypatch, profile_file, "new")
    person.answer = "n"

    assert _run() == 1

    assert deployment.langsmith_sign_ins == []
    assert _credentials_sent(deployment) == []


def test_agreeing_is_remembered_for_that_deployment_and_that_langsmith(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path, person: _Person
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    _Robin(monkeypatch, accepts="tok")

    assert _run() == 0
    assert _run() == 0

    assert len(person.asked) == 1
    assert robin_session.shares_langsmith(_API, _LANGSMITH)
    assert not robin_session.shares_langsmith(_API, _OTHER_LANGSMITH)
    assert not robin_session.shares_langsmith(
        "https://other.example.com/dashboard/api", _LANGSMITH
    )


def test_a_deployment_that_names_another_langsmith_is_asked_about_again(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path, person: _Person
) -> None:
    robin_session.share_langsmith(_API, _OTHER_LANGSMITH)
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")
    person.answer = "no"

    assert _run() == 1

    assert len(person.asked) == 1
    assert _credentials_sent(deployment) == []


def test_nothing_is_shared_when_nobody_is_there_to_agree(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    person: _Person,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")
    person.here = False

    assert _run() == 1

    assert person.asked == []
    assert _credentials_sent(deployment) == []
    assert "Run this once in a terminal" in capsys.readouterr().err

    robin_session.share_langsmith(_API, _LANGSMITH)
    assert _run() == 0


def test_a_look_alike_host_is_shown_the_way_it_is_looked_up() -> None:
    cyrillic_o = "\u043e"

    shown = robin.shown_host(f"https://r{cyrillic_o}bin.example.com/dashboard/api")

    assert shown.startswith("xn--")
    assert shown.isascii()


def test_a_cookie_robin_sets_along_the_way_is_never_sent_back(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")

    assert _run() == 0

    # Robin sets one before sign-in and with every answer after it. It would
    # take over from the LangSmith sign-in if any request carried it.
    assert deployment.chats == 1
    assert not [r for r in deployment.requests if "cookie" in r.headers]


def test_someone_signed_in_to_langsmith_is_not_asked_to_sign_in_again(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")

    assert _run() == 0

    assert deployment.chats == 1
    assert deployment.robin_sign_ins == 0
    assert deployment.langsmith_sign_ins == []
    for request in deployment.chat_requests:
        assert request.headers["authorization"] == "Bearer tok"
        assert request.headers["origin"] == _ORIGIN
        assert "cookie" not in request.headers


def test_the_sign_in_is_found_in_a_profile_that_is_not_the_active_one(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(
        profile_file,
        default=(_OTHER_LANGSMITH, "other"),
        work=(f"{_LANGSMITH}/api/v1/", "work-tok"),
    )
    deployment = _Robin(monkeypatch, accepts="work-tok")

    assert _run() == 0

    assert deployment.chats == 1
    assert deployment.langsmith_sign_ins == []
    assert all(
        "other" not in request.headers.get("authorization", "")
        for request in deployment.requests
    )


def test_someone_not_signed_in_signs_in_to_the_langsmith_robin_names(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    deployment = _Robin(monkeypatch, accepts="new")
    deployment.sign_in_to_langsmith(monkeypatch, profile_file, "new")

    assert _run() == 0

    assert deployment.langsmith_sign_ins == [_LANGSMITH]
    assert deployment.robin_sign_ins == 0
    assert deployment.chats == 1
    assert "Robin uses your LangSmith sign-in." in capsys.readouterr().out


def test_a_sign_in_with_another_langsmith_is_not_replaced(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_OTHER_LANGSMITH, "other"))
    before = profile_file.read_text(encoding="utf-8")
    deployment = _Robin(monkeypatch, accepts="anything")
    deployment.sign_in_to_langsmith(monkeypatch, profile_file, "anything")

    assert _run() == 1

    assert deployment.langsmith_sign_ins == []
    assert deployment.chats == 0
    assert profile_file.read_text(encoding="utf-8") == before
    error = capsys.readouterr().err
    assert "api.smith.example.com" in error
    assert "eu.api.smith.example.com" in error
    assert f"auth login --base-url {_LANGSMITH}" in error
    assert "other" not in error.replace("another", "")


def test_the_suggested_login_quotes_the_issuer(profile_file: Path) -> None:
    _signed_in(profile_file, default=(_OTHER_LANGSMITH, "other"))
    issuer = f"{_LANGSMITH}/team&research"

    with pytest.raises(robin.RobinError) as error:
        robin_command.find_langsmith_session(issuer)

    assert str(error.value).endswith(f"auth login --base-url '{issuer}'")


def test_a_langsmith_api_key_is_never_sent_to_robin(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    profile_file.write_text(
        json.dumps(
            {"profiles": {"default": {"api_url": _LANGSMITH, "api_key": "key-1"}}}
        ),
        encoding="utf-8",
    )
    deployment = _Robin(monkeypatch, accepts="key-1")

    assert _run() == 1

    assert deployment.chats == 0
    assert all(
        "key-1" not in value
        for request in deployment.requests
        for value in request.headers.values()
    )
    error = capsys.readouterr().err
    assert "API key" in error
    assert "key-1" not in error


def test_a_sign_in_robin_no_longer_accepts_says_how_to_renew_it(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(
        profile_file,
        default=(_OTHER_LANGSMITH, "other"),
        work=(_LANGSMITH, "revoked"),
    )
    deployment = _Robin(monkeypatch, accepts="something-else")

    assert _run() == 1

    assert deployment.chats == 0
    error = capsys.readouterr().err
    assert "no longer accepts your LangSmith sign-in" in error
    assert f"LANGSMITH_PROFILE=work dcode auth login --base-url {_LANGSMITH}" in error
    assert "revoked" not in error


def test_an_account_robin_does_not_allow_is_told_why(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "outsider"))
    refusal = httpx.Response(
        403, json={"detail": "Your LangSmith workspace is not authorized"}
    )
    deployment = _Robin(monkeypatch, accepts="member", refusal=refusal)

    assert _run() == 1

    assert deployment.chats == 0
    error = capsys.readouterr().err
    assert "not allowed to use this Robin deployment" in error
    assert "Your LangSmith workspace is not authorized" in error


def test_a_session_remembered_from_before_is_dropped(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    robin_session.remember(_API, "old-robin-session", _WEEK)
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    deployment = _Robin(monkeypatch, accepts="tok")

    assert _run() == 0

    assert robin_session.remembered(_API) is None
    assert all("cookie" not in request.headers for request in deployment.requests)


def test_sign_out_points_at_the_langsmith_sign_in(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    before = profile_file.read_text(encoding="utf-8")
    _Robin(monkeypatch, accepts="tok")

    assert _run(sign_out=True) == 0

    assert "dcode auth logout" in capsys.readouterr().out
    assert profile_file.read_text(encoding="utf-8") == before


def test_sign_out_stops_sharing_the_sign_in_with_the_deployment(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    person: _Person,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    _Robin(monkeypatch, accepts="tok")
    assert _run() == 0

    assert _run(sign_out=True) == 0

    assert "Stopped sharing your LangSmith sign-in" in capsys.readouterr().out
    assert not robin_session.shares_langsmith(_API, _LANGSMITH)
    assert _run() == 0
    assert len(person.asked) == 2


def test_the_credential_is_asked_for_again_when_robin_turns_a_request_away() -> None:
    issued = iter(["stale", "renewed"])
    seen: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["authorization"])
        return httpx.Response(200 if seen[-1] == "renewed" else 401)

    auth = robin.SignInAuth(lambda: next(issued))
    with httpx.Client(transport=httpx.MockTransport(answer), auth=auth) as http:
        assert http.get(f"{_API}/me").status_code == 200
        assert http.get(f"{_API}/me").status_code == 200

    assert seen == ["stale", "renewed", "renewed"]


def test_a_sign_in_that_cannot_be_renewed_fails_like_a_dropped_connection() -> None:
    def ended() -> str:
        msg = "The LangSmith sign-in has ended. Sign in again."
        raise LangSmithSignInError(msg)

    def answer(_request: httpx.Request) -> httpx.Response:
        pytest.fail("A request went out with no credential.")

    auth = robin.SignInAuth(ended)
    with (
        httpx.Client(transport=httpx.MockTransport(answer), auth=auth) as http,
        pytest.raises(httpx.HTTPError, match="sign-in has ended"),
    ):
        http.get(f"{_API}/me")


async def test_a_sign_in_lost_while_chatting_fails_like_a_dropped_connection() -> None:
    issued = iter(["tok"])

    def authorization() -> str:
        try:
            return next(issued)
        except StopIteration:
            msg = "Could not renew the LangSmith sign-in. Sign in again."
            raise LangSmithSignInError(msg) from None

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200 if request.url.path.endswith("/me") else 401, request=request
        )

    auth = robin.SignInAuth(authorization)
    transport = httpx.MockTransport(answer)
    async with httpx.AsyncClient(transport=transport, auth=auth) as http:
        assert (await http.get(f"{_API}/me")).status_code == 200
        with pytest.raises(httpx.HTTPError, match="Could not renew") as lost:
            await http.get(f"{_API}/threads")

    assert lost.value.request.url.path.endswith("/threads")


@pytest.mark.parametrize(
    "named",
    [
        None,
        {},
        {"issuer": "http://api.smith.example.com"},
        {"issuer": "https://user@api.smith.example.com"},
        # A space would be tidied away when the host is looked up, leaving the
        # question to the person with no host in it.
        {"issuer": " https://api.smith.example.com"},
        {"issuer": 7},
    ],
)
def test_a_langsmith_robin_names_badly_is_not_trusted(named: object) -> None:
    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"langsmith_sign_in": named})

    with httpx.Client(base_url=_API, transport=httpx.MockTransport(answer)) as http:
        assert robin.langsmith_issuer(http) is None


def test_a_sign_in_moved_to_another_langsmith_is_not_handed_out(
    profile_file: Path,
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    session = LangSmithSession(profile="default", api_url=_LANGSMITH)
    assert langsmith_bearer.authorization(session) == "Bearer tok"

    # The same profile is signed in to another LangSmith while the session,
    # which a service was cleared to receive for the first one, is in use.
    _signed_in(profile_file, default=(_OTHER_LANGSMITH, "other-tok"))

    with pytest.raises(LangSmithSignInError) as refused:
        langsmith_bearer.authorization(session)
    assert "another LangSmith" in str(refused.value)
    assert "other-tok" not in str(refused.value)


@pytest.mark.parametrize(
    "spelled",
    [
        "https://Robin.Example.com",
        "https://robin.example.com:443",
        "https://robin.example.com/",
    ],
)
def test_what_is_remembered_about_a_deployment_does_not_depend_on_its_spelling(
    spelled: str,
) -> None:
    assert robin.dashboard_api(spelled) == _API


def test_only_a_browser_sign_in_is_handed_out(profile_file: Path) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    session = LangSmithSession(profile="default", api_url=_LANGSMITH)

    assert langsmith_bearer.authorization(session) == "Bearer tok"

    profile_file.write_text(
        json.dumps(
            {"profiles": {"default": {"api_url": _LANGSMITH, "api_key": "key-1"}}}
        ),
        encoding="utf-8",
    )
    with pytest.raises(LangSmithSignInError) as refused:
        langsmith_bearer.authorization(session)
    assert "key-1" not in str(refused.value)


@pytest.mark.parametrize("thread", [None, "11111111-1111-4111-8111-111111111111"])
@pytest.mark.parametrize("quit_early", [False, True])
def test_cached_access_does_not_block_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
    profile_file: Path,
    quit_early: bool,
    thread: str | None,
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    robin_session.share_langsmith(_API, _LANGSMITH)
    deployment = _Robin(monkeypatch, accepts="tok")
    checking = asyncio.Event()
    cancelled = asyncio.Event()
    answer = deployment._answer

    async def delayed(request: httpx.Request) -> httpx.Response:
        if not checking.is_set():
            checking.set()
            try:
                await asyncio.wait_for(deployment.opened.wait(), timeout=5)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        return answer(request)

    async def quit_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:
        await asyncio.wait_for(checking.wait(), timeout=5)
        with pytest.raises(httpx.RequestError, match="Still connecting"):
            await agent._client._http.post("threads")
        return SimpleNamespace(thread_id=None, relaunch=None)

    monkeypatch.setattr(deployment, "_answer", delayed)
    if quit_early:
        monkeypatch.setattr(dcode_app, "run_textual_app", quit_app)
    assert robin_command.run_robin_command(_ORIGIN, thread=thread, repo=None) == 0
    assert cancelled.is_set() is quit_early
    assert deployment.chats == (0 if quit_early else 1)
    assert len(deployment.requests) == (0 if quit_early else 3)


def test_repeat_launch_skips_discovery_when_issuer_is_cached(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    robin_session.share_langsmith(_API, _LANGSMITH)
    deployment = _Robin(monkeypatch, accepts="tok")

    assert _run() == 0

    assert deployment.chats == 1
    assert [r.url.path for r in deployment.requests] == [
        "/dashboard/api/me",
        "/dashboard/api/me",
        "/dashboard/api/me",
    ]


def test_repeat_launch_rediscovers_when_deployment_switches_langsmith(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path, person: _Person
) -> None:
    _signed_in(
        profile_file,
        default=(_OTHER_LANGSMITH, "old-tok"),
        work=(_LANGSMITH, "new-tok"),
    )
    robin_session.share_langsmith(_API, _OTHER_LANGSMITH)
    deployment = _Robin(monkeypatch, accepts="new-tok")
    person.answer = "n"

    assert _run() == 1

    assert deployment.chats == 0
    assert len(person.asked) == 1
    assert any(
        r.url.path == "/dashboard/api/desktop/environments" for r in deployment.requests
    )
    assert "Bearer new-tok" not in _credentials_sent(deployment)


def test_unexpired_bearer_reads_profile_without_importing_sdk(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    _signed_in(profile_file, default=(_LANGSMITH, "tok"))
    session = LangSmithSession(profile="default", api_url=_LANGSMITH)
    monkeypatch.setattr(
        langsmith_bearer,
        "_sdk_profiles",
        lambda: pytest.fail("SDK should not load for an unexpired token"),
    )

    assert langsmith_bearer.authorization(session) == "Bearer tok"


def test_expiring_bearer_falls_back_to_sdk_refresh(
    monkeypatch: pytest.MonkeyPatch, profile_file: Path
) -> None:
    profile_file.write_text(
        json.dumps(
            {
                "current_profile": "default",
                "profiles": {
                    "default": {
                        "api_url": _LANGSMITH,
                        "oauth": {
                            "access_token": "old-tok",
                            "refresh_token": "refresh-tok",
                            "expires_at": "2000-01-01T00:00:00Z",
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    session = LangSmithSession(profile="default", api_url=_LANGSMITH)
    called: list[str] = []

    class _FakeProfiles:
        @staticmethod
        def load_profile_client_config(*, profile: str) -> SimpleNamespace:
            called.append(profile)
            return SimpleNamespace(api_url=_LANGSMITH)

        class ProfileAuth:
            def __init__(self, _config: object, *, api_key_header: str) -> None:
                del api_key_header

            @staticmethod
            def get_auth_headers() -> dict[str, str]:
                return {"Authorization": "Bearer refreshed-tok"}

    monkeypatch.setattr(langsmith_bearer, "_sdk_profiles", lambda: _FakeProfiles)

    assert langsmith_bearer.authorization(session) == "Bearer refreshed-tok"
    assert called == ["default"]


async def test_pages_url_reuses_startup_discovery_without_second_request() -> None:
    calls = 0

    def answer(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "langsmith_sign_in": {"issuer": _LANGSMITH},
                "dashboard_link_base_url": "https://smith.example.com/robin",
            },
            request=request,
        )

    transport = httpx.MockTransport(answer)
    async with httpx.AsyncClient(base_url=_API, transport=transport) as http:
        env = await http.get("desktop/environments")
        issuer, pages = robin.environment_from(env)
        assert issuer == _LANGSMITH
        client = robin.RobinClient(http, pages=(pages,))
        assert await client.pages_url() == "https://smith.example.com/robin"

    assert calls == 1
