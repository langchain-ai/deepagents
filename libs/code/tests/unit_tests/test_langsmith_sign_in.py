"""Tests for signing in to LangSmith through the browser."""

from __future__ import annotations

import json
import shutil
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx2
import pytest

from deepagents_code.integrations import langsmith_sign_in
from deepagents_code.integrations.langsmith_sign_in import (
    DEFAULT_API_URL,
    LangSmithSession,
    LangSmithSignInError,
    SignInInteraction,
    get_session,
    profile_path,
    sign_in,
    sign_out,
)

_API = "https://api.langsmith.example"
_PAGE = "https://langsmith.example/activate?user_code=WXYZ-1234"


class _LangSmith:
    """A LangSmith that hands out one sign-in and records what it is sent."""

    def __init__(self, *, api: str = _API, answers: list[dict[str, Any]]) -> None:
        self.api = api
        self.answers = list(answers)
        self.metadata: dict[str, Any] | None = {
            "issuer": api,
            "device_authorization_endpoint": f"{api}/oauth/device/code",
            "token_endpoint": f"{api}/oauth/token",
            "revocation_endpoint": f"{api}/oauth/revoke",
        }
        self.device: dict[str, Any] = {
            "device_code": "device-secret",
            "user_code": "WXYZ-1234",
            "verification_uri": "https://langsmith.example/activate",
            "verification_uri_complete": _PAGE,
            "expires_in": 900,
            "interval": 5,
        }
        self.described_at = f"{api}/.well-known/oauth-authorization-server"
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.revoke_status = 200

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        url = str(request.url)
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        self.requests.append((url, form))
        if "/.well-known/oauth-authorization-server" in url:
            if self.metadata is None or url != self.described_at:
                return httpx2.Response(404)
            return httpx2.Response(200, json=self.metadata)
        if url.endswith("/oauth/device/code"):
            return httpx2.Response(200, json=self.device)
        if url.endswith("/oauth/token"):
            answer = self.answers.pop(0)
            return httpx2.Response(400 if "error" in answer else 200, json=answer)
        if url.endswith("/oauth/revoke"):
            return httpx2.Response(self.revoke_status)
        return httpx2.Response(404)

    def sent_to(self, suffix: str) -> list[dict[str, str]]:
        return [form for url, form in self.requests if url.endswith(suffix)]


class _Shown(SignInInteraction):
    """Records what the user was shown."""

    def __init__(self) -> None:
        self.shown: list[tuple[str, str, bool]] = []

    async def show_code(self, url: str, code: str, *, opened_in_browser: bool) -> None:
        self.shown.append((url, code, opened_in_browser))


_TOKEN = {
    "access_token": "access-secret",
    "refresh_token": "refresh-secret",
    "expires_in": 300,
    "token_type": "Bearer",
}


@pytest.fixture(autouse=True)
def _own_profile_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Give each test its own profile file, never the developer's real one."""
    monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(tmp_path / "langsmith.json"))
    monkeypatch.delenv("LANGSMITH_PROFILE", raising=False)


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Make waiting between polls instant, recording how long each asked for."""
    asked: list[float] = []

    async def _sleep(seconds: float) -> None:  # noqa: RUF029  # stands in for asyncio.sleep
        asked.append(seconds)

    monkeypatch.setattr(langsmith_sign_in.asyncio, "sleep", _sleep)
    return asked


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record pages a browser was asked to open, instead of opening them."""
    pages: list[str] = []

    def _open(url: str) -> bool:
        pages.append(url)
        return True

    monkeypatch.setattr(langsmith_sign_in.webbrowser, "open", _open)
    return pages


def _serve(monkeypatch: pytest.MonkeyPatch, langsmith: _LangSmith) -> None:
    """Route this module's HTTP calls to `langsmith`."""
    real = httpx2.AsyncClient

    def _client(**kwargs: Any) -> httpx2.AsyncClient:
        return real(transport=httpx2.MockTransport(langsmith.handle), **kwargs)

    monkeypatch.setattr(langsmith_sign_in.httpx2, "AsyncClient", _client)


def _stored() -> dict[str, Any]:
    return json.loads(profile_path().read_text(encoding="utf-8"))


def _store(config: dict[str, Any]) -> None:
    profile_path().write_text(json.dumps(config), encoding="utf-8")


@pytest.mark.usefixtures("waits", "opened")
class TestSignIn:
    """Signing in leaves a session the LangSmith SDK and CLI can use."""

    async def test_an_approved_sign_in_is_remembered(
        self, monkeypatch: pytest.MonkeyPatch, opened: list[str]
    ) -> None:
        langsmith = _LangSmith(
            answers=[
                {"error": "authorization_pending"},
                {**_TOKEN, "workspace_id": "ws-1"},
            ]
        )
        _serve(monkeypatch, langsmith)
        shown = _Shown()

        session = await sign_in(shown, api_url=_API)

        assert session == LangSmithSession("default", _API, "ws-1")
        assert shown.shown == [(_PAGE, "WXYZ-1234", True)]
        assert opened == [_PAGE]
        stored = _stored()
        assert stored["current_profile"] == "default"
        profile = stored["profiles"]["default"]
        assert profile["api_url"] == _API
        assert profile["workspace_id"] == "ws-1"
        assert profile["oauth"]["access_token"] == "access-secret"
        assert profile["oauth"]["refresh_token"] == "refresh-secret"
        assert profile["oauth"]["issuer"] == _API
        assert profile["oauth"]["expires_at"].endswith("Z")
        assert get_session() == session

    async def test_the_langsmith_sdk_picks_the_session_up(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.config import has_langsmith_profile_credentials

        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))
        assert has_langsmith_profile_credentials() is False

        await sign_in(_Shown(), api_url=_API)

        assert has_langsmith_profile_credentials() is True

    async def test_the_session_is_asked_for_as_the_client_the_sdk_renews_as(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(answers=[_TOKEN])
        _serve(monkeypatch, langsmith)

        await sign_in(_Shown(), api_url=_API)

        assert langsmith.sent_to("/oauth/device/code") == [
            {"client_id": "langsmith-cli", "resource": _API}
        ]
        assert langsmith.sent_to("/oauth/token") == [
            {
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "client_id": "langsmith-cli",
                "device_code": "device-secret",
                "resource": _API,
            }
        ]

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
    async def test_the_session_is_readable_by_its_owner_only(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv(
            "LANGSMITH_CONFIG_FILE", str(tmp_path / "new" / "config.json")
        )
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        await sign_in(_Shown(), api_url=_API)

        path = profile_path()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert [entry.name for entry in path.parent.iterdir()] == ["config.json"]

    async def test_other_profiles_and_settings_are_kept(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store(
            {
                "current_profile": "work",
                "profiles": {
                    "work": {"api_url": _API, "notes": "keep me"},
                    "other": {"api_key": "someone-elses"},
                },
            }
        )
        langsmith = _LangSmith(answers=[_TOKEN])
        _serve(monkeypatch, langsmith)

        session = await sign_in(_Shown())

        assert session.profile == "work"
        stored = _stored()
        assert stored["current_profile"] == "work"
        assert stored["profiles"]["other"] == {"api_key": "someone-elses"}
        assert stored["profiles"]["work"]["notes"] == "keep me"
        assert stored["profiles"]["work"]["oauth"]["refresh_token"] == "refresh-secret"

    @pytest.mark.parametrize(
        "setting",
        [
            {"api_key": "lsv2_key"},
            {"api_key_env": "MY_LANGSMITH_KEY"},
            {"api_key_cmd": "pass langsmith"},
            {"secret_store": "keychain"},
        ],
    )
    async def test_a_profile_with_its_own_api_key_is_left_alone(
        self,
        monkeypatch: pytest.MonkeyPatch,
        opened: list[str],
        setting: dict[str, str],
    ) -> None:
        """A key in the profile would override the session and be repointed."""
        before = {
            "current_profile": "work",
            "profiles": {"work": {"api_url": "https://eu.example", **setting}},
        }
        _store(before)
        langsmith = _LangSmith(answers=[_TOKEN])
        _serve(monkeypatch, langsmith)

        with pytest.raises(LangSmithSignInError, match=r'profile "work".*API key'):
            await sign_in(_Shown(), api_url=_API)

        assert _stored() == before
        assert langsmith.requests == []
        assert opened == []

    async def test_another_profiles_api_key_does_not_get_in_the_way(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LANGSMITH_PROFILE", "mine")
        _store({"current_profile": "work", "profiles": {"work": {"api_key": "k"}}})
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        session = await sign_in(_Shown(), api_url=_API)

        assert session.profile == "mine"
        assert _stored()["profiles"]["work"] == {"api_key": "k"}

    async def test_the_profile_the_sdk_would_use_gets_the_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("LANGSMITH_PROFILE", "staging")
        _store({"current_profile": "work", "profiles": {"work": {}}})
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        session = await sign_in(_Shown(), api_url=_API)

        assert session.profile == "staging"
        assert "oauth" not in _stored()["profiles"]["work"]
        assert _stored()["current_profile"] == "work"

    async def test_the_us_cloud_is_the_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(api=DEFAULT_API_URL, answers=[_TOKEN])
        _serve(monkeypatch, langsmith)

        session = await sign_in(_Shown())

        assert session.api_url == DEFAULT_API_URL

    async def test_the_endpoint_dcode_is_pointed_at_wins_over_the_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store({"profiles": {"default": {"api_url": "https://old.example"}}})
        monkeypatch.setenv("LANGSMITH_ENDPOINT", f"{_API}/")
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        session = await sign_in(_Shown())

        assert session.api_url == _API

    async def test_a_signed_out_profile_still_says_which_langsmith(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _store({"profiles": {"default": {"api_url": _API}}})
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        session = await sign_in(_Shown())

        assert session.api_url == _API

    async def test_a_browser_that_will_not_open_leaves_the_page_to_the_user(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _no_browser(_url: str) -> bool:
            msg = "no launcher"
            raise OSError(msg)

        monkeypatch.setattr(langsmith_sign_in.webbrowser, "open", _no_browser)
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))
        shown = _Shown()

        await sign_in(shown, api_url=_API)

        assert shown.shown == [(_PAGE, "WXYZ-1234", False)]

    async def test_no_browser_is_opened_when_asked_not_to(
        self, monkeypatch: pytest.MonkeyPatch, opened: list[str]
    ) -> None:
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))
        shown = _Shown()

        await sign_in(shown, api_url=_API, open_browser=False)

        assert opened == []
        assert shown.shown == [(_PAGE, "WXYZ-1234", False)]

    async def test_polling_slows_down_when_langsmith_asks(
        self, monkeypatch: pytest.MonkeyPatch, waits: list[float]
    ) -> None:
        _serve(monkeypatch, _LangSmith(answers=[{"error": "slow_down"}, _TOKEN]))

        await sign_in(_Shown(), api_url=_API)

        assert waits == [5, 10]

    @pytest.mark.parametrize(
        ("error", "said"),
        [
            ("access_denied", "declined"),
            ("expired_token", "expired"),
            ("invalid_client", "invalid_client"),
        ],
    )
    async def test_a_refused_sign_in_says_why_and_stores_nothing(
        self, monkeypatch: pytest.MonkeyPatch, error: str, said: str
    ) -> None:
        _serve(monkeypatch, _LangSmith(answers=[{"error": error}]))

        with pytest.raises(LangSmithSignInError, match=said):
            await sign_in(_Shown(), api_url=_API)

        assert not profile_path().exists()

    async def test_a_code_nobody_approves_expires(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(answers=[{"error": "authorization_pending"}] * 3)
        langsmith.device["expires_in"] = 0.001
        _serve(monkeypatch, langsmith)
        clock = iter(range(0, 10_000, 400))

        class _Loop:
            def time(self) -> float:
                return next(clock)

        monkeypatch.setattr(langsmith_sign_in.asyncio, "get_running_loop", _Loop)

        with pytest.raises(LangSmithSignInError, match="expired"):
            await sign_in(_Shown(), api_url=_API)

    async def test_a_deployment_that_does_not_describe_itself_uses_standard_paths(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(answers=[_TOKEN])
        langsmith.metadata = None
        _serve(monkeypatch, langsmith)

        session = await sign_in(_Shown(), api_url=f"{_API}/api/v1")

        assert session.api_url == f"{_API}/api/v1"
        assert _stored()["profiles"]["default"]["oauth"]["issuer"] == _API
        assert len(langsmith.sent_to(f"{_API}/oauth/token")) == 1

    async def test_a_deployment_under_a_path_is_asked_where_the_standard_says(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The LangSmith SDK renews the session where this finds it signed in."""
        mounted = "https://self-hosted.example/api"
        langsmith = _LangSmith(api=mounted, answers=[_TOKEN])
        langsmith.described_at = (
            "https://self-hosted.example/.well-known/oauth-authorization-server/api"
        )
        _serve(monkeypatch, langsmith)

        await sign_in(_Shown(), api_url=f"{mounted}/v1")

        assert _stored()["profiles"]["default"]["oauth"]["issuer"] == mounted
        assert len(langsmith.sent_to(f"{mounted}/oauth/token")) == 1

    async def test_a_deployment_named_by_its_mount_keeps_it_when_it_says_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mounted = "https://self-hosted.example/api"
        langsmith = _LangSmith(api=mounted, answers=[_TOKEN])
        langsmith.metadata = None
        _serve(monkeypatch, langsmith)

        await sign_in(_Shown(), api_url=mounted)

        assert len(langsmith.sent_to(f"{mounted}/oauth/device/code")) == 1
        assert len(langsmith.sent_to(f"{mounted}/oauth/token")) == 1

    async def test_endpoints_on_another_host_are_not_trusted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(answers=[_TOKEN])
        assert langsmith.metadata is not None
        langsmith.metadata["token_endpoint"] = "https://elsewhere.example/oauth/token"
        _serve(monkeypatch, langsmith)

        await sign_in(_Shown(), api_url=_API)

        assert all(url.startswith(_API) for url, _ in langsmith.requests)

    @pytest.mark.parametrize(
        "api_url",
        [
            "http://api.langsmith.example",
            "https://user:pass@api.langsmith.example",
            "not a url",
            "ftp://api.langsmith.example",
        ],
    )
    async def test_a_token_is_never_sent_somewhere_unsafe(
        self, monkeypatch: pytest.MonkeyPatch, api_url: str
    ) -> None:
        langsmith = _LangSmith(answers=[_TOKEN])
        _serve(monkeypatch, langsmith)

        with pytest.raises(LangSmithSignInError):
            await sign_in(_Shown(), api_url=api_url)

        assert langsmith.requests == []

    async def test_a_deployment_on_this_machine_may_use_plain_http(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        local = "http://localhost:1984"
        _serve(monkeypatch, _LangSmith(api=local, answers=[_TOKEN]))

        session = await sign_in(_Shown(), api_url=local)

        assert session.api_url == local

    async def test_an_approval_page_that_is_not_a_web_page_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, opened: list[str]
    ) -> None:
        langsmith = _LangSmith(answers=[_TOKEN])
        langsmith.device["verification_uri_complete"] = "file:///etc/passwd"
        _serve(monkeypatch, langsmith)

        with pytest.raises(LangSmithSignInError, match="sign in from a terminal"):
            await sign_in(_Shown(), api_url=_API)

        assert opened == []

    async def test_an_unreadable_profile_file_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        profile_path().write_text("{ not json", encoding="utf-8")
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        with pytest.raises(LangSmithSignInError, match="Could not read"):
            await sign_in(_Shown(), api_url=_API)

        assert profile_path().read_text(encoding="utf-8") == "{ not json"

    async def test_the_default_prompt_shows_the_page_and_code_but_no_secret(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _serve(monkeypatch, _LangSmith(answers=[_TOKEN]))

        await sign_in(api_url=_API)

        out = capsys.readouterr().out
        assert _PAGE in out
        assert "WXYZ-1234" in out
        assert "secret" not in out


class TestSession:
    """What counts as being signed in."""

    def test_nobody_is_signed_in_without_a_profile_file(self) -> None:
        assert get_session() is None

    def test_an_api_key_profile_is_not_a_browser_sign_in(self) -> None:
        _store({"profiles": {"default": {"api_key": "key"}}})

        assert get_session() is None

    def test_a_session_reports_where_it_is_for(self) -> None:
        _store(
            {
                "current_profile": "eu",
                "profiles": {
                    "eu": {
                        "api_url": _API,
                        "oauth": {"refresh_token": "refresh-secret"},
                    }
                },
            }
        )

        assert get_session() == LangSmithSession("eu", _API, None)

    def test_an_unreadable_profile_file_means_not_signed_in(self) -> None:
        profile_path().write_text("[]", encoding="utf-8")

        assert get_session() is None

    def test_the_profile_file_can_be_moved(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("LANGSMITH_CONFIG_FILE", str(tmp_path / "elsewhere.json"))

        assert profile_path() == tmp_path / "elsewhere.json"

    def test_the_profile_file_defaults_to_the_langsmith_home(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("LANGSMITH_CONFIG_FILE")
        monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

        assert profile_path() == tmp_path / ".langsmith" / "config.json"


class TestSignOut:
    """Signing out revokes the session and forgets it."""

    @staticmethod
    def _signed_in() -> None:
        _store(
            {
                "current_profile": "default",
                "profiles": {
                    "default": {
                        "api_url": _API,
                        "workspace_id": "ws-1",
                        "oauth": {
                            "access_token": "access-secret",
                            "refresh_token": "refresh-secret",
                        },
                    },
                    "other": {"oauth": {"refresh_token": "other-secret"}},
                },
            }
        )

    async def test_the_session_is_revoked_and_forgotten(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._signed_in()
        langsmith = _LangSmith(answers=[])
        _serve(monkeypatch, langsmith)

        assert await sign_out() is True

        assert langsmith.sent_to("/oauth/revoke") == [{"token": "refresh-secret"}]
        stored = _stored()
        assert stored["profiles"]["default"] == {
            "api_url": _API,
            "workspace_id": "ws-1",
        }
        assert stored["profiles"]["other"] == {
            "oauth": {"refresh_token": "other-secret"}
        }
        assert get_session() is None

    async def test_signing_out_works_when_langsmith_cannot_be_reached(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        self._signed_in()
        langsmith = _LangSmith(answers=[])
        langsmith.revoke_status = 503
        _serve(monkeypatch, langsmith)

        assert await sign_out() is True

        assert get_session() is None
        assert "secret" not in caplog.text

    async def test_signing_out_waits_its_turn_behind_a_renewal(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A renewal writes the whole file back, and would bring the session back."""
        self._signed_in()
        _serve(monkeypatch, _LangSmith(answers=[]))
        monkeypatch.setattr(langsmith_sign_in, "_LOCK_WAIT", 0.05)
        # What a LangSmith SDK leaves beside the file while it renews a session.
        renewing = tmp_path / "langsmith.json.oauth.lock.lock"
        renewing.mkdir()
        started = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        (renewing / "created_at").write_text(f"{started}\nanother-program\n")

        with pytest.raises(LangSmithSignInError, match="another program"):
            await sign_out()

        assert get_session() is not None
        shutil.rmtree(renewing)
        assert await sign_out() is True
        assert get_session() is None
        assert not renewing.exists()

    async def test_signing_out_twice_is_harmless(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        langsmith = _LangSmith(answers=[])
        _serve(monkeypatch, langsmith)

        assert await sign_out() is False

        assert langsmith.requests == []
        assert not profile_path().exists()
