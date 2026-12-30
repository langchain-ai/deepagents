"""Tests for remembering a Robin sign-in between launches."""

from __future__ import annotations

import json
import stat
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest

from deepagents_code import app as dcode_app
from deepagents_code.client import robin, robin_session
from deepagents_code.client.commands import robin as robin_command

if TYPE_CHECKING:
    from deepagents_code.client.robin_agent import RobinAgent

_ORIGIN = "https://robin.example.com"
_API = f"{_ORIGIN}/dashboard/api"
_WEEK = 7 * 24 * 60 * 60.0


@pytest.fixture(autouse=True)
def _robin_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robin is off until a person turns it on, which the tests here take as done."""
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")


def test_a_session_is_only_offered_to_the_deployment_that_issued_it() -> None:
    robin_session.remember(_API, "issued-here", _WEEK)

    assert robin_session.remembered(_API) == "issued-here"
    assert robin_session.remembered("https://other.example.com/dashboard/api") is None


async def test_a_prefix_separates_sessions_and_trust_on_the_same_host() -> None:
    typed = "https://Robin.example.com:443/v1/platform/robin/"
    backend = f"{_ORIGIN}/v1/platform/robin"
    issuer = "https://api.smith.example.com"
    api = robin.dashboard_api(typed)
    robin_session.remember(_API, "old-session", _WEEK)
    robin_session.remember(api, "new-session", _WEEK)
    robin_session.share_langsmith(api, issuer)
    async with httpx.AsyncClient() as http:
        robin_command._ready(http, robin_command._known_backend(typed))

    assert robin_command._known_backend(None) == backend
    assert robin_session.remembered(_API) == "old-session"
    assert robin_session.remembered(robin.dashboard_api(backend)) == "new-session"
    assert robin_session.shares_langsmith(robin.dashboard_api(backend), issuer)
    assert not robin_session.shares_langsmith(_API, issuer)
    assert not robin_session.shares_langsmith(
        robin.dashboard_api(f"{_ORIGIN}/other"), issuer
    )


def test_an_expired_session_is_not_offered_and_is_dropped_on_the_next_write() -> None:
    robin_session.remember(_API, "about-to-expire", 30)
    robin_session.remember("https://other.example.com/dashboard/api", "live", _WEEK)

    assert robin_session.remembered(_API) is None
    assert "about-to-expire" not in robin_session.path().read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_the_file_is_readable_only_by_its_owner() -> None:
    robin_session.remember(_API, "secret", _WEEK)
    robin_session.remember(_API, "newer-secret", _WEEK)

    assert stat.S_IMODE(robin_session.path().stat().st_mode) == 0o600
    assert [entry.name for entry in robin_session.path().parent.iterdir()] == [
        "robin.json"
    ]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '{"version": 2, "sessions": {}}',
        '{"version": 1, "sessions": 5}',
    ],
)
def test_an_unreadable_file_holds_no_session_and_is_replaced(content: str) -> None:
    robin_session.path().parent.mkdir(parents=True)
    robin_session.path().write_text(content, encoding="utf-8")

    assert robin_session.remembered(_API) is None
    robin_session.remember(_API, "fresh", _WEEK)
    assert robin_session.remembered(_API) == "fresh"


def test_forget_drops_the_session_and_tolerates_having_none() -> None:
    robin_session.forget(_API)
    assert not robin_session.path().exists()

    robin_session.remember(_API, "to-forget", _WEEK)
    robin_session.forget(_API)

    assert robin_session.remembered(_API) is None

    before = robin_session.path().stat()
    robin_session.forget(_API)
    after = robin_session.path().stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_shared_issuer_reads_remembered_agreement() -> None:
    langsmith = "https://api.smith.example.com"
    assert robin_session.shared_issuer(_API) is None
    robin_session.share_langsmith(_API, langsmith)
    assert robin_session.shared_issuer(_API) == langsmith


def test_an_agreement_to_share_outlives_the_sessions_around_it() -> None:
    langsmith = "https://api.smith.example.com"
    robin_session.share_langsmith(_API, langsmith)
    robin_session.remember(_API, "comes-and-goes", _WEEK)
    robin_session.forget(_API)

    assert robin_session.shares_langsmith(_API, langsmith)
    assert not robin_session.shares_langsmith(_API, "https://other.example.com")
    assert stat.S_IMODE(robin_session.path().stat().st_mode) == 0o600

    assert robin_session.stop_sharing_langsmith(_API) is True
    assert robin_session.stop_sharing_langsmith(_API) is False
    assert not robin_session.shares_langsmith(_API, langsmith)


def test_a_damaged_agreement_shares_nothing() -> None:
    robin_session.path().parent.mkdir(parents=True)
    robin_session.path().write_text(
        json.dumps({"version": 1, "sessions": {}, "langsmith": {_API: 7, "x": []}}),
        encoding="utf-8",
    )

    assert not robin_session.shares_langsmith(_API, "7")
    assert robin_session.stop_sharing_langsmith(_API) is False


def test_sign_in_reports_how_long_the_session_lasts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exchange(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(200, json={"session": "s", "expires_in": 604800})

    monkeypatch.setattr(robin, "_browser_code", lambda _api, _challenge: "code")
    with httpx.Client(base_url=_API, transport=httpx.MockTransport(exchange)) as http:
        assert robin.sign_in(http) == ("s", 604800.0)


class _Robin:
    """A deployment that accepts one session, and records what the command did."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, accepts: str) -> None:
        self.accepts = accepts
        self.sign_ins = 0
        self.chatted_with: list[str | None] = []
        self.signed_out: list[str | None] = []
        client, async_client = httpx.Client, httpx.AsyncClient

        def sign_in(http: httpx.Client) -> tuple[str, float | None]:
            del http
            self.sign_ins += 1
            return self.accepts, _WEEK

        async def run_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:  # noqa: RUF029 - replaces an async function
            self.chatted_with.append(agent._client._http.cookies.get("osw_session"))
            return SimpleNamespace(thread_id=None, relaunch=None)

        def offline_client(**kwargs: object) -> httpx.Client:
            return client(**kwargs, transport=httpx.MockTransport(self._answer))  # ty: ignore[invalid-argument-type]

        def offline_async(**kwargs: object) -> httpx.AsyncClient:
            transport = httpx.MockTransport(self._answer)
            return async_client(**kwargs, transport=transport)  # ty: ignore[invalid-argument-type]

        monkeypatch.setattr(robin_command.httpx, "AsyncClient", offline_async)
        monkeypatch.setattr(robin_command, "sign_in", sign_in)
        monkeypatch.setattr(dcode_app, "run_textual_app", run_app)
        monkeypatch.setattr(robin_command.httpx, "Client", offline_client)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        session = request.headers.get("cookie", "").removeprefix("osw_session=")
        assert request.headers["origin"] == _ORIGIN
        match request.method, request.url.path:
            case "GET", "/dashboard/api/desktop/environments":
                # A deployment that names no LangSmith issues its own session.
                return httpx.Response(200, json={"langsmith_sign_in": None})
            case "GET", "/dashboard/api/me":
                return httpx.Response(200 if session == self.accepts else 401, json={})
            case "POST", "/dashboard/api/auth/logout":
                self.signed_out.append(session)
                return httpx.Response(204)
            case _:
                pytest.fail(f"Unexpected request: {request.method} {request.url.path}")


def _run(*, sign_out: bool = False) -> int:
    return robin_command.run_robin_command(
        _ORIGIN, thread=None, repo=None, sign_out=sign_out
    )


def test_one_interrupt_stops_the_browser_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    deployment = _Robin(monkeypatch, accepts="first")

    def interrupt(_http: httpx.Client) -> tuple[str, float | None]:
        with pytest.raises(RuntimeError, match="no running event loop"):
            asyncio.get_running_loop()
        raise KeyboardInterrupt

    monkeypatch.setattr(robin_command, "sign_in", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _run()
    assert robin_session.remembered(_API) is None
    assert deployment.chatted_with == []


def test_a_second_launch_reuses_the_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    deployment = _Robin(monkeypatch, accepts="first")

    assert _run() == 0
    assert _run() == 0

    assert deployment.sign_ins == 1
    assert deployment.chatted_with == ["first", "first"]


def test_a_sign_in_robin_no_longer_accepts_is_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robin_session.remember(_API, "revoked", _WEEK)
    deployment = _Robin(monkeypatch, accepts="fresh")

    assert _run() == 0

    assert deployment.sign_ins == 1
    assert deployment.chatted_with == ["fresh"]
    assert robin_session.remembered(_API) == "fresh"


def test_sign_out_ends_the_session_in_robin_and_forgets_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    robin_session.remember(_API, "current", _WEEK)
    deployment = _Robin(monkeypatch, accepts="current")

    assert _run(sign_out=True) == 0
    assert _run(sign_out=True) == 0

    assert deployment.signed_out == ["current"]
    assert robin_session.remembered(_API) is None
    assert deployment.chatted_with == []
    assert capsys.readouterr().out.splitlines() == [
        "Signed out of Robin.",
        "No Robin sign-in is remembered for this deployment.",
    ]
    assert "current" not in json.dumps(robin_session.path().read_text(encoding="utf-8"))


def test_a_sign_in_that_cannot_be_saved_still_starts_the_chat(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(*_args: object) -> None:
        msg = "read-only file system"
        raise OSError(msg)

    deployment = _Robin(monkeypatch, accepts="unsaved")
    monkeypatch.setattr(robin_session, "remember", refuse)

    assert _run() == 0

    assert deployment.chatted_with == ["unsaved"]
    assert "could not remember this sign-in" in capsys.readouterr().err
