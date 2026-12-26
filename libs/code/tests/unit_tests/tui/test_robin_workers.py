"""Exercise Robin worker rows across the run stream and saved transcript."""

from __future__ import annotations

import json
from html import escape
from typing import Literal
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from textual.app import App, ComposeResult
from textual.content import Content
from textual.widgets import Static

from deepagents_code.app import DeepAgentsApp, TextualSessionState
from deepagents_code.client.robin import RobinClient
from deepagents_code.client.robin_agent import RobinAgent
from deepagents_code.client.robin_workers import WorkerResult
from deepagents_code.tui.textual_adapter import TextualUIAdapter, execute_task_textual
from deepagents_code.tui.widgets.message_store import (
    MessageData,
    MessageType,
    ToolStatus,
)
from deepagents_code.tui.widgets.messages import AssistantMessage, ToolCallMessage
from deepagents_code.tui.widgets.worker_result import WorkerResultMessage

_THREAD, _WORKER, _TASK, _DELIVERY = (str(UUID(int=i)) for i in range(1, 5))
_CONTENT = 'Found [bold]literal[/bold] text & "quotes".'
_START = "start_async_task"


def _completion() -> dict:
    event = {
        "event_id": _DELIVERY,
        "version": 1,
        "task_id": _TASK,
        "sender_thread_id": _WORKER,
        "sender_role": "worker",
        "sender_label": "Check [unit] tests",
        "kind": "completion",
        "status": "success",
        "content": _CONTENT,
    }
    return {
        "role": "user",
        "id": f"event-match:{_DELIVERY}",
        "content": (
            '<input-message sender="system:event-subscription" surface="automation" '
            'kind="system" task_event="not a JSON record">\n'
            "Model-only envelope body\n</input-message>"
        ),
        "additional_kwargs": {
            "lc_source": "system:event-subscription",
            "open_swe_task_event": event,
            "open_swe_provenance": {
                "sender": "system:event-subscription",
                "surface": "automation",
                "kind": "system",
            },
        },
    }


@pytest.mark.parametrize(
    "delivery", ["run-input", "run-input-and-sse", "inbox", "history"]
)
async def test_worker_completion_on_external_replay(delivery: str) -> None:
    completion = _completion()
    saved = {**completion, "type": "human"}
    run = {
        "run_id": "task-run",
        "status": "running",
        "metadata": {"origin": "task"},
        "kwargs": {"input": {"messages": [] if delivery == "inbox" else [completion]}},
    }
    stream_events: list[tuple[str, object]] = [
        ("messages", [{"type": "human", "content": "Robin system note"}, {}]),
    ]
    if delivery == "inbox":
        call = {
            "name": _START,
            "id": "launch",
            "args": json.dumps({"description": "Run unit tests"}),
            "index": 0,
        }
        launch = {"type": "AIMessageChunk", "tool_call_chunks": [call]}
        launch_result = {
            "type": "tool",
            "name": _START,
            "tool_call_id": "launch",
            "content": json.dumps({"worker_thread_id": _WORKER}),
        }
        stream_events += [("messages", [launch, {}]), ("messages", [launch_result, {}])]
    if delivery != "run-input":
        stream_events += [("messages", [saved, {}])] * 2
    stream_events += [
        ("messages", [{"type": "AIMessageChunk", "content": "Acknowledged"}, {}]),
        ("end", {"status": "success"}),
    ]
    stream = "".join(
        f"event: {event}\ndata: {json.dumps(data)}\n\n" for event, data in stream_events
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        if request.url.path.endswith("/runs"):
            return httpx.Response(200, json=[run])
        if request.url.path.endswith("/state"):
            return httpx.Response(
                200, json={"values": {"messages": [saved]}, "next": []}
            )
        assert request.url.path.endswith("/runs/task-run/stream")
        assert request.headers["last-event-id"] == "-1"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=stream
        )

    mount = AsyncMock(return_value=True)
    adapter = TextualUIAdapter(mount, Mock(), AsyncMock(), set_spinner=AsyncMock())
    config = {"configurable": {"thread_id": _THREAD}}
    async with httpx.AsyncClient(
        base_url="https://robin.example.com/dashboard/api",
        transport=httpx.MockTransport(handle),
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD)
        agent.external_events()
        announce = AsyncMock()
        runs = agent._runs
        await agent._account(_THREAD, runs)
        await agent._announce(runs, announce)
        assert announce.await_args is not None
        prompt = announce.await_args.args[0]
        if delivery == "history":
            state = await agent.aget_state(config)
            rows, _ = DeepAgentsApp._prepare_thread_history_messages(
                state.values["messages"], robin=True
            )
            assert [row.type for row in rows] == [MessageType.WORKER_RESULT]
        agent.next_turn_shows(prompt.correlation_id)
        await execute_task_textual(
            user_input=prompt.payload,
            agent=agent,
            assistant_id="assistant",
            session_state=TextualSessionState(thread_id=_THREAD),
            adapter=adapter,
        )

    shown = [call.args[0] for call in mount.await_args_list]
    rows = [widget for widget in shown if isinstance(widget, WorkerResultMessage)]
    if delivery == "history":
        assert not rows
    else:
        [row] = rows
        assert shown.index(row) < next(
            i for i, widget in enumerate(shown) if isinstance(widget, AssistantMessage)
        )
        assert (
            row.render().plain
            == f"Worker result received (Check [unit] tests)\n{_CONTENT}"
        )
        restored = MessageData.from_widget(row).to_widget()
        assert isinstance(restored, WorkerResultMessage)
        assert restored.render().plain == row.render().plain
        if delivery == "inbox":
            [worker_launch] = [
                widget for widget in shown if isinstance(widget, ToolCallMessage)
            ]
            assert worker_launch.worker_launch
            assert worker_launch._status == "success"
            assert shown.index(worker_launch) < shown.index(row)


@pytest.mark.parametrize(
    ("output", "tool_message_status", "status", "label"),
    [
        (
            json.dumps({"worker_thread_id": _WORKER}),
            "success",
            ToolStatus.SUCCESS,
            f"Started (worker {_WORKER})",
        ),
        (
            json.dumps({"success": False, "detail": "Refused"}),
            "success",
            ToolStatus.ERROR,
            "Launch failed",
        ),
        ("API timeout", "error", ToolStatus.ERROR, "Launch failed"),
        ("{}", "success", ToolStatus.SUCCESS, "Launch status unknown"),
        (None, "success", ToolStatus.PENDING, "Launch status unknown"),
    ],
)
async def test_restoring_a_launch_preserves_worker_outcome_and_local_tools(
    output: str | None,
    tool_message_status: Literal["success", "error"],
    status: ToolStatus,
    label: str,
) -> None:
    ai = AIMessage(
        content="",
        tool_calls=[
            {
                "name": _START,
                "id": "launch",
                "args": {"description": "Run unit tests"},
            },
            {"name": "task", "id": "task", "args": {"description": "Local subagent"}},
        ],
    )
    messages: list[AIMessage | ToolMessage] = [ai]
    if output is not None:
        messages.append(
            ToolMessage(
                content=output, tool_call_id="launch", status=tool_message_status
            )
        )
    launch, task = DeepAgentsApp._convert_messages_to_data(messages, robin=True)
    assert launch.tool_worker_launch
    assert launch.tool_status == status
    assert not task.tool_worker_launch
    row = launch.to_widget()
    assert isinstance(row, ToolCallMessage)
    assert row.worker_launch

    class LaunchApp(App[None]):
        def compose(self) -> ComposeResult:
            yield row

    async with LaunchApp().run_test():
        heading = row.query_one("#tool-header", Static).render()
        assert isinstance(heading, Content)
        assert heading.plain == "Worker launch"
        details = row.query_one("#task-desc", Static).render()
        assert isinstance(details, Content)
        assert details.plain == "Run unit tests"
        outcome = row.query_one("#status", Static).render()
        assert isinstance(outcome, Content)
        assert label in outcome.plain
    assert not DeepAgentsApp._convert_messages_to_data(messages)[0].tool_worker_launch


@pytest.mark.parametrize("stamped", [False, True])
def test_legacy_xml_and_unstamped_metadata_do_not_render_worker_rows(
    stamped: bool,
) -> None:
    completion = _completion()
    kwargs = completion["additional_kwargs"]
    event = kwargs["open_swe_task_event"]
    legacy_xml = (
        '<input-message sender="system:event-subscription" surface="automation" '
        f'kind="system" event_match="{_DELIVERY}" '
        f'task_event="{escape(json.dumps(event), quote=True)}">Note</input-message>'
    )
    assert (
        WorkerResult.parse(
            {"open_swe_provenance": kwargs["open_swe_provenance"]}
            if stamped
            else {"open_swe_task_event": event}
        )
        is None
    )
    non_worker = HumanMessage(
        content=legacy_xml,
        additional_kwargs={
            "open_swe_task_event": event,
            "open_swe_provenance": {"kind": "human", "sender": "user:1"},
        },
    )
    [row] = DeepAgentsApp._convert_messages_to_data([non_worker], robin=True)
    assert row.type == MessageType.USER
