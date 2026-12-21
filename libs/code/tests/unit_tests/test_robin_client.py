"""Exercise the Robin thin client's HTTP contract without a live deployment."""

import base64
import hashlib
import json
from typing import TYPE_CHECKING
from uuid import UUID

import httpx
import pytest

from deepagents_code.client import robin
from deepagents_code.client.commands import robin as robin_command
from deepagents_code.tui.screens.robin_chat import RobinChat

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

_TEST_THREAD = str(UUID(int=1))
_API = "https://robin.example.com/dashboard/api"
_PAGES = "https://smith.example.com/o/workspace/robin"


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
        assert robin.sign_in(http) == ("robin-test-session", None)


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
        case "GET", "/dashboard/api/desktop/environments":
            return httpx.Response(200, json={"dashboard_link_base_url": _PAGES})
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
            assert [activity async for activity in stream] == [
                robin.Said(None, "Hi "),
                robin.Said(None, "there!"),
            ]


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
                        {"type": "system", "content": "internal note"},
                        {"type": "ai", "content": [{"type": "text", "text": "Hi"}]},
                    ]
                }
            },
        )

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(handler)
    ) as http:
        assert await robin.RobinClient(http).history(_TEST_THREAD) == [
            robin.Asked("Hello"),
            robin.Said(None, "Hi"),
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
        from textual.widgets import Input, Static

        from deepagents_code.tui.widgets.messages import AssistantMessage

        app = RobinChat(
            robin.RobinClient(http), "https://robin.example.com", None, "org/repo"
        )
        async with app.run_test() as pilot:
            await pilot.press("H", "e", "l", "l", "o", "enter")
            await app.workers.wait_for_complete()
            assert not app.query_one(Input).disabled
            assert app.query_one(AssistantMessage)._content == "Hi there!"
            # The thread link opens the deployment's pages, not its API origin.
            status = str(app.query_one("#status", Static).render())
            assert status == f"{_PAGES}/agents/{_TEST_THREAD}"


def test_command_sends_robins_own_origin_on_sign_in_and_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Robin's CSRF check refuses a write whose `Origin` it does not serve."""
    origins: list[str | None] = []

    def sign_in(http: httpx.Client) -> tuple[str, float | None]:
        origins.append(http.headers.get("origin"))
        return "session", None

    async def run_async(chat: RobinChat) -> None:  # noqa: RUF029 - replaces an async method
        http = chat._client._http
        origins.append(http.headers.get("origin"))
        assert http.cookies.get("osw_session") == "session"

    monkeypatch.setattr(robin_command, "sign_in", sign_in)
    monkeypatch.setattr(RobinChat, "run_async", run_async)

    status = robin_command.run_robin_command(
        "https://robin.example.com/", thread=None, repo=None
    )

    assert status == 0
    assert origins == ["https://robin.example.com", "https://robin.example.com"]


async def test_reply_tells_the_messages_of_a_turn_that_calls_tools_apart() -> None:
    """Text before a tool call must not run into the text after it."""

    def stream(request: httpx.Request) -> httpx.Response:
        del request
        frames = (
            {"type": "AIMessageChunk", "id": "m1", "content": "I'll check."},
            {"type": "tool", "id": "t1", "content": "not visible"},
            {"type": "AIMessageChunk", "id": "m2", "content": "Found "},
            {"type": "AIMessageChunk", "id": "m2", "content": "it."},
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                f"event: messages\ndata: {json.dumps([frame, {}])}\n\n"
                for frame in frames
            ),
        )

    async with (
        httpx.AsyncClient(base_url=_API, transport=httpx.MockTransport(stream)) as http,
        robin.RobinClient(http).reply(_TEST_THREAD, "Hello") as reply,
    ):
        said = [activity async for activity in reply]

    assert said == [
        robin.Said("m1", "I'll check."),
        robin.Said("m2", "Found "),
        robin.Said("m2", "it."),
    ]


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
