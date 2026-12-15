"""Exercise the Robin thin client's HTTP contract without a live deployment."""

import base64
import hashlib
import json
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
import pytest

from deepagents_code.client import robin
from deepagents_code.tui.screens.robin_chat import RobinChat

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_TEST_THREAD = str(UUID(int=1))
_API = "https://robin.example.com/dashboard/api"


def test_langsmith_handoff_uses_matching_pkce_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    challenge = ""

    def browser_code(api: str, browser_challenge: str) -> str:
        nonlocal challenge
        assert api == _API
        challenge = browser_challenge
        return "one-time-code"

    def exchange(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/dashboard/api/auth/desktop/exchange"
        assert "cookie" not in request.headers
        body = json.loads(request.content)
        expected = base64.urlsafe_b64encode(
            hashlib.sha256(body["verifier"].encode()).digest()
        )
        assert challenge == expected.decode().rstrip("=")
        assert body["code"] == "one-time-code"
        return httpx.Response(200, json={"session": "robin-test-session"})

    monkeypatch.setattr(robin, "_browser_code", browser_code)
    with httpx.Client(base_url=_API, transport=httpx.MockTransport(exchange)) as http:
        assert robin.sign_in(http) == "robin-test-session"


@pytest.mark.parametrize(
    "url",
    [
        "http://robin.example.com",
        "https://robin.example.com/paths",
        "https://robin.example.com?",
        "https://robin.example.com#",
        "https://attacker@robin.example.com",
        "https://robin.example.com\\@attacker.example",
    ],
)
def test_requires_a_trusted_https_origin(url: str) -> None:
    with pytest.raises(robin.RobinError, match="HTTPS origin"):
        robin.dashboard_api(url)


def _exchange_chat(request: httpx.Request) -> httpx.Response:
    assert request.headers["cookie"] == "osw_session=robin-test-session"
    match request.method, request.url.path:
        case "POST", "/dashboard/api/threads":
            assert json.loads(request.content) == {
                "prompt": "Hello",
                "repo": "org/repo",
                "start": False,
                "visibility": "private",
            }
            return httpx.Response(201, json={"thread_id": _TEST_THREAD})
        case "POST", path if (
            path == f"/dashboard/api/threads/{_TEST_THREAD}/runs/stream"
        ):
            body = json.loads(request.content)
            assert set(body["stream_mode"]) == {"messages-tuple", "updates"}
            assert "context" not in body
            assert body["input"] == {
                "messages": [{"type": "human", "content": "Hello"}]
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=(
                    'event: messages\ndata: [{"type":"ai","content":"Hi "},{}]\n\n'
                    "event: messages\n"
                    'data: [{"type":"tool","content":"not visible"},{}]\n\n'
                    "event: messages\n"
                    'data: [{"type":"AIMessageChunk","content":'
                    '[{"type":"text","text":"there!"}]},{}]\n\n'
                ),
            )
        case _:
            pytest.fail(f"Unexpected request: {request.method} {request.url.path}")


async def test_creates_and_streams_a_turn_without_binding_a_local_workspace() -> None:
    async with httpx.AsyncClient(
        base_url=_API,
        cookies={"osw_session": "robin-test-session"},
        transport=httpx.MockTransport(_exchange_chat),
    ) as http:
        client = robin.RobinClient(http)
        thread = await client.create_thread("Hello", "org/repo")
        async with client.reply(thread, "Hello") as stream:
            assert [chunk async for chunk in stream] == ["Hi ", "there!"]


async def test_resume_reads_robin_state_and_only_shows_chat_messages() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == f"/dashboard/api/threads/{_TEST_THREAD}/state"
        return httpx.Response(
            200,
            json={
                "values": {
                    "messages": [
                        {"type": "human", "content": "Hello"},
                        {"type": "tool", "content": "internal result"},
                        {"type": "ai", "content": [{"type": "text", "text": "Hi"}]},
                    ]
                }
            },
        )

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(handler)
    ) as http:
        assert await robin.RobinClient(http).history(_TEST_THREAD) == [
            ("human", "Hello"),
            ("ai", "Hi"),
        ]


async def test_interrupt_directs_user_to_robin() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=(
                "event: updates\n"
                'data: {"__interrupt__":[{"value":"Choose a branch"}]}\n\n'
            ),
        )

    async with (
        httpx.AsyncClient(
            base_url=_API, transport=httpx.MockTransport(handler)
        ) as http,
        robin.RobinClient(http).reply(_TEST_THREAD, "Hello") as stream,
    ):
        with pytest.raises(robin.RobinError, match="waiting for input"):
            await anext(stream)


async def test_terminal_chat_shows_streamed_text_and_reenables_input() -> None:
    async with httpx.AsyncClient(
        base_url=_API,
        cookies={"osw_session": "robin-test-session"},
        transport=httpx.MockTransport(_exchange_chat),
    ) as http:
        from textual.widgets import Input, RichLog

        app = RobinChat(
            robin.RobinClient(http), "https://robin.example.com", None, "org/repo"
        )
        async with app.run_test() as pilot:
            await pilot.press("H", "e", "l", "l", "o", "enter")
            await app.workers.wait_for_complete()
            assert not app.query_one(Input).disabled
            transcript = "\n".join(line.text for line in app.query_one(RichLog).lines)
            assert "Robin: Hi there!" in transcript
