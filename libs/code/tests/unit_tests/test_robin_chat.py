"""Tests for what the Robin chat shows of a turn that runs tools."""

from __future__ import annotations

import json

import httpx
import pytest

from deepagents_code.client import robin
from deepagents_code.tui.screens.robin_chat import RobinChat
from deepagents_code.tui.widgets.messages import (
    AssistantMessage,
    ErrorMessage,
    ToolCallMessage,
    UserMessage,
)

_ORIGIN = "https://robin.example.com"
_API = f"{_ORIGIN}/dashboard/api"
_THREAD = "11111111-1111-4111-8111-111111111111"

_PROGRAM = "const one = 1;\none + one"

_CALLS = {
    "type": "ai",
    "id": "m1",
    "content": [{"type": "text", "text": "I'll look."}],
    "tool_calls": [
        {"name": "execute", "args": {"command": "ls"}, "id": "c1", "type": "tool_call"},
        {"name": "eval", "args": {"code": _PROGRAM}, "id": "c2", "type": "tool_call"},
        {"name": "read_file", "args": {"file_path": "a"}, "id": "c3"},
    ],
}
_LISTED = {"type": "tool", "tool_call_id": "c1", "status": "success", "content": "a b"}
_FAILED = {
    "type": "tool",
    "tool_call_id": "c2",
    "status": "error",
    "content": [{"type": "text", "text": "boom"}],
}
_EXPECTED_TOOLS = [
    robin.ToolCalled("c1", "execute", {"command": "ls"}),
    robin.ToolCalled("c2", "eval", {"code": _PROGRAM}),
    robin.ToolCalled("c3", "read_file", {"file_path": "a"}),
    robin.ToolReturned("c1", "a b", failed=False),
    robin.ToolReturned("c2", "boom", failed=True),
]


def _events(*frames: tuple[str, object]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(
            f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in frames
        ),
    )


def _turn(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("/desktop/environments"):
        return httpx.Response(404)
    if path.endswith("/threads"):
        return httpx.Response(201, json={"thread_id": _THREAD})
    if path.endswith("/state"):
        saved = [
            {"type": "human", "content": "Look around"},
            _CALLS,
            _LISTED,
            _FAILED,
            {"type": "ai", "id": "m2", "content": "Done."},
        ]
        return httpx.Response(200, json={"values": {"messages": saved}})
    assert path.endswith("/runs/stream")
    chunk = {"type": "AIMessageChunk", "id": "m1", "content": "I'll look."}
    return _events(
        ("messages", [chunk, {}]),
        # A step that adds no messages, and one whose value is not a mapping.
        ("updates", {"before_agent": None, "todos": {"todos": []}}),
        ("updates", {"model": {"messages": [_CALLS]}}),
        ("updates", {"tools": {"messages": [_LISTED]}}),
        ("updates", {"tools": {"messages": [_FAILED]}}),
        # A step that repeats a call already shown must not show it again.
        ("updates", {"patch": {"messages": [_CALLS]}}),
        ("messages", [{"type": "AIMessageChunk", "id": "m2", "content": "Done."}, {}]),
        ("end", {"status": "success"}),
    )


async def test_reply_reports_tool_calls_and_their_results() -> None:
    async with (
        httpx.AsyncClient(base_url=_API, transport=httpx.MockTransport(_turn)) as http,
        robin.RobinClient(http).reply(_THREAD, "Look around") as reply,
    ):
        activity = [item async for item in reply]

    assert activity == [
        robin.Said("m1", "I'll look."),
        *_EXPECTED_TOOLS,
        *_EXPECTED_TOOLS[:3],
        robin.Said("m2", "Done."),
    ]


async def test_resume_reads_tool_calls_and_their_results() -> None:
    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(_turn)
    ) as http:
        history = await robin.RobinClient(http).history(_THREAD)

    assert history == [
        robin.Asked("Look around"),
        robin.Said("m1", "I'll look."),
        *_EXPECTED_TOOLS,
        robin.Said("m2", "Done."),
    ]


def _rows(app: RobinChat) -> list[tuple[str, str]]:
    """Describe each tool row as the name it shows and the state it is in."""
    return [
        (
            row.tool_name,
            "ok" if row.is_success else "failed" if row.is_failed else "open",
        )
        for row in app.query(ToolCallMessage)
    ]


@pytest.mark.parametrize("resume", [False, True])
async def test_chat_shows_each_message_and_tool_call_in_order(*, resume: bool) -> None:
    """A live turn and the same turn read back from history look the same."""
    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(_turn)
    ) as http:
        thread = _THREAD if resume else None
        app = RobinChat(robin.RobinClient(http), _ORIGIN, thread, None)
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            if not resume:
                await pilot.press("H", "i", "enter")
                await app.workers.wait_for_complete()

            shown = [type(widget) for widget in app.query_one("#transcript").children]
            assert shown == [
                UserMessage,
                AssistantMessage,
                ToolCallMessage,
                ToolCallMessage,
                ToolCallMessage,
                AssistantMessage,
            ]
            said = [message._content for message in app.query(AssistantMessage)]
            assert said == ["I'll look.", "Done."]
            # Robin's `eval` is the interpreter dcode shows as `js_eval`; the call
            # with no result is neither finished nor left running.
            assert _rows(app) == [
                ("execute", "ok"),
                ("js_eval", "failed"),
                ("read_file", "open"),
            ]
            assert app.query(ToolCallMessage).last().is_pending


async def test_chat_shows_a_failed_run_as_an_error_and_takes_the_next_message() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/desktop/environments"):
            return httpx.Response(404)
        if request.url.path.endswith("/threads"):
            return httpx.Response(201, json={"thread_id": _THREAD})
        return _events(
            ("updates", {"model": {"messages": [_CALLS]}}),
            ("end", {"status": "error"}),
        )

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(failing)
    ) as http:
        from textual.widgets import Input

        app = RobinChat(robin.RobinClient(http), _ORIGIN, None, None)
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("H", "i", "enter")
            await app.workers.wait_for_complete()

            assert len(app.query(ErrorMessage)) == 1
            assert all(row.is_pending for row in app.query(ToolCallMessage))
            assert not app.query_one(Input).disabled
            assert not app.query_one("#working").display


async def test_ctrl_o_opens_the_program_of_the_latest_tool_call() -> None:
    """A tool row's hint offers Ctrl+O, so the chat must answer it."""
    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(_turn)
    ) as http:
        app = RobinChat(robin.RobinClient(http), _ORIGIN, _THREAD, None)
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            program = app.query(ToolCallMessage)[1]
            assert program.has_expandable_args
            for row in app.query(ToolCallMessage)[2:]:
                await row.remove()

            await pilot.press("ctrl+o")
            await pilot.pause()

            assert program._args_expanded
