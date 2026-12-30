"""Exercise Robin sign-in and the dashboard API client without a live deployment."""

from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import UUID

import httpx
import pytest

from deepagents_code import app as dcode_app, config
from deepagents_code.client import robin
from deepagents_code.client.commands import robin as robin_command
from deepagents_code.config import _PROJECT_DOTENV_DENIED_ENV_KEYS
from deepagents_code.config_manifest import get_option
from unit_tests.conftest import resolve_option_for_test

if TYPE_CHECKING:
    from deepagents_code.client.robin_agent import RobinAgent

_TEST_THREAD = str(UUID(int=1))
_API = "https://robin.example.com/dashboard/api"
_PREFIX = "/v1/platform/robin"
_PREFIXED = f"https://robin.example.com{_PREFIX}"
_PAGES = "https://smith.example.com/o/workspace/robin"


@pytest.fixture(autouse=True)
def _robin_turned_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Robin is off until a person turns it on, which the tests here take as done."""
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")


@pytest.mark.parametrize("prefix", ["", _PREFIX])
def test_langsmith_handoff_uses_matching_pkce_verifier(
    prefix: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenge = ""
    expected_api = f"https://robin.example.com{prefix}/dashboard/api"

    def browser_code(api: str, browser_challenge: str) -> str:
        nonlocal challenge
        assert api == expected_api
        challenge = browser_challenge
        return "one-time-code"

    def exchange(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"{prefix}/dashboard/api/auth/desktop/exchange"
        assert "cookie" not in request.headers
        body = json.loads(request.content)
        expected = base64.urlsafe_b64encode(
            hashlib.sha256(body["verifier"].encode()).digest()
        )
        assert challenge == expected.decode().rstrip("=")
        assert body["code"] == "one-time-code"
        return httpx.Response(200, json={"session": "robin-test-session"})

    monkeypatch.setattr(robin, "_browser_code", browser_code)
    with httpx.Client(
        base_url=expected_api, transport=httpx.MockTransport(exchange)
    ) as http:
        assert robin.sign_in(http) == ("robin-test-session", None)


@pytest.mark.parametrize(
    "url",
    [
        "http://robin.example.com",
        "https:///paths",
        "https://robin.example.com:65536/paths",
        "https://[missing-bracket/paths",
        " https://robin.example.com/paths",
        "https://robin.example.com/with space",
        "https://robin.example.com/with\tcontrol",
        "https://robin.example.com/paths\x7f",
        "https://robin.example.com/path/./more",
        "https://robin.example.com/path/../more",
        "https://robin.example.com/path//more",
        "https://robin.example.com/path//",
        "https://robin.example.com/path/%2e%2E/more",
        "https://robin.example.com/path/%252e%252e/more",
        "https://robin.example.com/path%2Fmore",
        "https://robin.example.com/path%5Cmore",
        "https://robin.example.com?",
        "https://robin.example.com#",
        "https://attacker@robin.example.com",
        "https://robin.example.com\\@attacker.example",
    ],
)
def test_rejects_unsafe_deployment_urls(url: str) -> None:
    with pytest.raises(robin.RobinError, match="HTTPS URL"):
        robin.dashboard_api(url)


@pytest.mark.parametrize(
    ("url", "api"),
    [
        ("https://ROBIN.example.com:443/", _API),
        (
            "https://ROBIN.example.com:443/v1/platform/robin/",
            f"{_PREFIXED}/dashboard/api",
        ),
        (
            "https://Host:8443/Team/robin-v1",
            "https://host:8443/Team/robin-v1/dashboard/api",
        ),
    ],
)
def test_dashboard_api_canonicalizes_the_deployment(url: str, api: str) -> None:
    assert robin.dashboard_api(url) == api


async def test_sdk_requests_keep_the_dashboard_api_prefix() -> None:
    thread = f"{_PREFIX}/dashboard/api/threads/{_TEST_THREAD}"
    stream = f"{thread}/runs/stream"

    def answer(request: httpx.Request) -> httpx.Response:
        match request.method, request.url.path:
            case "GET", path if path == thread:
                return httpx.Response(200, json={"thread_id": _TEST_THREAD})
            case "GET", path if path == f"{thread}/runs/run-id":
                return httpx.Response(200, json={"status": "success"})
            case "POST", path if path == stream:
                return httpx.Response(
                    200,
                    headers={
                        "Content-Type": "text/event-stream",
                        "Location": f"/threads/{_TEST_THREAD}/runs/run-id/stream",
                    },
                    text='event: values\ndata: {"messages": []}\n\n',
                )
            case _:
                pytest.fail(f"Unexpected SDK request: {request.method} {request.url}")

    async with httpx.AsyncClient(
        base_url=robin.dashboard_api(_PREFIXED), transport=httpx.MockTransport(answer)
    ) as http:
        sdk = robin.RobinClient(http).sdk
        assert (await sdk.threads.get(_TEST_THREAD))["thread_id"] == _TEST_THREAD
        events = [event async for event in sdk.runs.stream(_TEST_THREAD, "agent")]
        assert [(event.event, event.data) for event in events] == [
            ("values", {"messages": []})
        ]


@pytest.mark.parametrize("pages", [None, _PAGES])
async def test_prefixed_deployment_thread_links_use_the_named_pages_if_available(
    pages: str | None,
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"{_PREFIX}/dashboard/api/desktop/environments"
        return httpx.Response(200, json={"dashboard_link_base_url": pages})

    async with httpx.AsyncClient(
        base_url=robin.dashboard_api(_PREFIXED), transport=httpx.MockTransport(answer)
    ) as http:
        assert (
            await robin.RobinClient(http).thread_url(_TEST_THREAD)
            == f"{pages or _PREFIXED}/agents/{_TEST_THREAD}"
        )


async def test_a_new_thread_is_private_and_does_not_start_running() -> None:
    def create(request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/dashboard/api/threads")
        assert json.loads(request.content) == {
            "prompt": "Hello",
            "repo": "org/repo",
            "start": False,
            "visibility": "private",
        }
        return httpx.Response(201, json={"thread_id": _TEST_THREAD})

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(create)
    ) as http:
        client = robin.RobinClient(http)
        assert await client.create_thread("Hello", "org/repo") == _TEST_THREAD


async def test_a_question_is_not_given_as_long_as_a_run_to_answer() -> None:
    """The app's client waits minutes between a run's events, not for a rename."""
    waits: dict[tuple[str, str], object] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/dashboard/api/")
        waits[request.method, path] = request.extensions["timeout"]["read"]
        if (request.method, path) == ("POST", "threads"):
            return httpx.Response(201, json={"thread_id": _TEST_THREAD})
        return httpx.Response(200, json={"items": []})

    async with httpx.AsyncClient(
        base_url=_API,
        transport=httpx.MockTransport(answer),
        timeout=httpx.Timeout(15, read=300),
    ) as http:
        client = robin.RobinClient(http)
        await client.pages_url()
        await client.thread_summary(_TEST_THREAD)
        await client.threads()
        await client.options()
        await client.rename_thread(_TEST_THREAD, "A new name")
        await client.create_thread("Hello", None)

    assert waits == {
        ("GET", "desktop/environments"): 15,
        ("GET", f"threads/{_TEST_THREAD}"): 15,
        ("GET", "threads/page"): 15,
        ("GET", "options"): 15,
        ("PATCH", f"threads/{_TEST_THREAD}"): 15,
        ("POST", "threads"): 15,
    }


def test_the_command_starts_nothing_until_robin_is_turned_on(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DEEPAGENTS_CODE_ROBIN")
    started = MagicMock(return_value=None)
    monkeypatch.setattr(robin_command, "_start", started)

    status = robin_command.run_robin_command(
        "https://robin.example.com/", thread=None, repo=None
    )

    assert status == 1
    started.assert_not_called()
    assert "DEEPAGENTS_CODE_ROBIN=1" in capsys.readouterr().err


def test_signing_out_does_not_need_robin_turned_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What an earlier chat left behind can be forgotten either way."""
    monkeypatch.delenv("DEEPAGENTS_CODE_ROBIN")
    started = MagicMock(return_value=None)
    monkeypatch.setattr(robin_command, "_start", started)

    status = robin_command.run_robin_command(
        "https://robin.example.com/", thread=None, repo=None, sign_out=True
    )

    assert status == 0
    started.assert_called_once()


def test_robin_is_turned_on_in_config_as_well_as_by_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPAGENTS_CODE_ROBIN")
    option = get_option("features.robin")
    assert option is not None

    assert resolve_option_for_test(option, toml_data={})[0] is False
    in_config = {"features": {"robin": True}}
    assert resolve_option_for_test(option, toml_data=in_config)[0] is True
    monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")
    assert resolve_option_for_test(option, toml_data={})[0] is True


def test_robin_turned_on_in_the_global_env_file_is_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`dcode robin` asks before anything else has loaded that file."""
    monkeypatch.delenv("DEEPAGENTS_CODE_ROBIN")
    monkeypatch.setattr(
        config,
        "_ensure_bootstrap",
        lambda: monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1"),
    )

    assert robin_command.robin_enabled() is True


def test_a_checked_out_repository_cannot_turn_robin_on() -> None:
    """A project `.env` is someone else's file."""
    assert "DEEPAGENTS_CODE_ROBIN" in _PROJECT_DOTENV_DENIED_ENV_KEYS


@pytest.mark.parametrize("backend", ["https://robin.example.com/", _PREFIXED])
def test_command_sends_robins_own_origin_on_sign_in_and_chat(
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Robin's CSRF check refuses a write whose `Origin` it does not serve."""
    origins: list[str | None] = []

    def sign_in(http: httpx.Client) -> tuple[str, float | None]:
        origins.append(http.headers.get("origin"))
        return "session", None

    async def run_app(*, agent: RobinAgent, **_options: object) -> SimpleNamespace:  # noqa: RUF029 - replaces an async function
        http = agent._client._http
        origins.append(http.headers.get("origin"))
        assert http.cookies.get("osw_session") == "session"
        return SimpleNamespace(thread_id=None, relaunch=None)

    client, async_client = httpx.Client, httpx.AsyncClient

    def offline_client(**kwargs: object) -> httpx.Client:
        # The deployment names no LangSmith, so it issues its own session.
        transport = httpx.MockTransport(lambda _request: httpx.Response(404))
        return client(**kwargs, transport=transport)  # ty: ignore[invalid-argument-type]

    def offline_async(**kwargs: object) -> httpx.AsyncClient:
        transport = httpx.MockTransport(lambda _request: httpx.Response(404))
        return async_client(**kwargs, transport=transport)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(robin_command.httpx, "AsyncClient", offline_async)
    monkeypatch.setattr(robin_command, "sign_in", sign_in)
    monkeypatch.setattr(dcode_app, "run_textual_app", run_app)
    monkeypatch.setattr(robin_command.httpx, "Client", offline_client)

    status = robin_command.run_robin_command(backend, thread=None, repo=None)

    assert status == 0
    assert origins == ["https://robin.example.com", "https://robin.example.com"]


_HUMAN = (
    '<input-message sender="user:1" surface="web" kind="human">\n'
    "Is 1 &lt; 2 &amp; true?\n"
    '<attachment name="a.txt"/>\n'
    "</input-message>"
)
_PERSON_CONTEXT = (
    '<dynamic-context kind="person" id="user:1">\ndisplay_name: Ada\n</dynamic-context>'
)
_RUN_CONTEXT = (
    '<dynamic-context kind="run" id="environment"><![CDATA[\n'
    "### Working Environment\n"
    "]]></dynamic-context>"
)
_SYSTEM_EVENT = (
    '<input-message sender="system:ci" surface="github" kind="system">\n'
    "CI failed\n"
    "</input-message>"
)


@pytest.mark.parametrize(
    ("saved", "shown"),
    [
        ("Hello", "Hello"),
        (_HUMAN, "Is 1 < 2 & true?"),
        (_PERSON_CONTEXT, None),
        (_RUN_CONTEXT, None),
        (_SYSTEM_EVENT, None),
        ("<input-message is not closed", "<input-message is not closed"),
    ],
)
def test_resume_shows_only_what_the_person_typed(saved: str, shown: str | None) -> None:
    """Robin saves its own notes to the model as human messages beside the person's."""
    assert robin.person_text(saved) == shown


@pytest.mark.parametrize(
    ("answer", "pages"),
    [
        (httpx.Response(200, json={"dashboard_link_base_url": _PAGES + "/"}), _PAGES),
        (httpx.Response(200, json={"dashboard_link_base_url": None}), None),
        (httpx.Response(200, json={"dashboard_link_base_url": "http://a.test"}), None),
        (httpx.Response(200, json=["unexpected"]), None),
        (httpx.Response(200, text="not json"), None),
        (httpx.Response(404), None),
    ],
)
async def test_pages_url_is_what_the_deployment_names_or_nothing(
    answer: httpx.Response, pages: str | None
) -> None:
    """A deployment mounted in LangSmith serves no pages at its API's origin."""
    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(lambda _: answer)
    ) as http:
        assert await robin.RobinClient(http).pages_url() == pages
