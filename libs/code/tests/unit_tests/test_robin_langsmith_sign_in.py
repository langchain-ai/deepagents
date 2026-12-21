"""`dcode robin` signing in with the person's LangSmith sign-in."""

from __future__ import annotations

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
def profile_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give each test its own LangSmith profile file."""
    path = tmp_path / "langsmith.json"
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(path))
    monkeypatch.delenv("LANGSMITH_PROFILE", raising=False)
    return path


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
        sync_client, async_client = httpx.Client, httpx.AsyncClient

        def robin_sign_in(http: httpx.Client) -> tuple[str, float | None]:
            del http
            self.robin_sign_ins += 1
            return "robin-session", _WEEK

        async def run_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:
            self.chats += 1
            # Twice, so a cookie the deployment set would come back if kept.
            await agent._client._http.get("me")
            await agent._client._http.get("me")
            return SimpleNamespace(thread_id=None)

        def offline(**kwargs: object) -> httpx.Client:
            return sync_client(**kwargs, transport=httpx.MockTransport(self._answer))  # ty: ignore[invalid-argument-type]

        def offline_async(**kwargs: object) -> httpx.AsyncClient:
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
                    200, json={"langsmith_sign_in": {"issuer": _LANGSMITH}}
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


def _run(**options: bool) -> int:
    return robin_command.run_robin_command(_ORIGIN, thread=None, repo=None, **options)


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


@pytest.mark.parametrize(
    "named",
    [
        None,
        {},
        {"issuer": "http://api.smith.example.com"},
        {"issuer": "https://user@api.smith.example.com"},
        {"issuer": 7},
    ],
)
def test_a_langsmith_robin_names_badly_is_not_trusted(named: object) -> None:
    def answer(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"langsmith_sign_in": named})

    with httpx.Client(base_url=_API, transport=httpx.MockTransport(answer)) as http:
        assert robin.langsmith_issuer(http) is None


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
