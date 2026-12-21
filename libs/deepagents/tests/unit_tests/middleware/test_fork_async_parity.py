"""Local fork parity with a parent's remote async tools."""

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.runtime import Runtime

from deepagents.backends import StateBackend
from deepagents.graph import create_deep_agent
from deepagents.middleware.async_subagents import AsyncSubAgentMiddleware, AsyncSubAgentState
from deepagents.middleware.subagents import SubAgentMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("middleware_kind", ["default", "override"])
async def test_fork_inherits_async_tools_without_parent_tasks(mode: str, middleware_kind: str) -> None:
    """A fork sees the parent's async tool definitions but none of the parent's tasks."""
    calls = [
        {"name": "start_async_task", "args": {"description": "do work", "subagent_type": "remote"}, "id": "start", "type": "tool_call"},
        {"name": "check_async_task", "args": {"task_id": "parent-task"}, "id": "check", "type": "tool_call"},
        {"name": "cancel_async_task", "args": {"task_id": "parent-task"}, "id": "cancel", "type": "tool_call"},
    ]
    captured: dict[str, Any] = {}

    class Record(AgentMiddleware):
        def __init__(self, label: str) -> None:
            self.label = label

        def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
            captured.setdefault(self.label, request.state.get("async_tasks"))
            return handler(request)

        async def awrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]) -> ModelResponse:
            captured.setdefault(self.label, request.state.get("async_tasks"))
            return await handler(request)

    parent = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "task", "args": {"description": "continue", "subagent_type": "worker"}, "id": "worker", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="parent done"),
            ]
        )
    )
    worker = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=calls), AIMessage(content="worker done")]))
    remote = {"name": "remote", "description": "Remote", "graph_id": "remote"}

    class MutateForkTasks(AgentMiddleware):
        def before_agent(self, state: AsyncSubAgentState, runtime: Runtime) -> dict[str, Any]:
            captured["before_worker"] = state.get("async_tasks")
            return {"async_tasks": {"fork-task": {"status": "success"}}}

        async def abefore_agent(self, state: AsyncSubAgentState, runtime: Runtime) -> dict[str, Any]:
            return self.before_agent(state, runtime)

    middleware: list[AgentMiddleware] = [Record("parent")]
    if middleware_kind == "override":
        middleware.insert(0, AsyncSubAgentMiddleware(async_subagents=[remote], system_prompt="Remote guidance"))
    agent = create_deep_agent(
        model=parent,
        middleware=middleware,
        subagents=[
            {"name": "worker", "description": "Continue", "model": worker, "mode": "fork", "middleware": [Record("worker"), MutateForkTasks()]},
            remote,
        ],
        state_schema=AsyncSubAgentState,
    )
    task = {
        "task_id": "parent-task",
        "agent_name": "remote",
        "thread_id": "parent-task",
        "run_id": "run",
        "status": "success",
        "created_at": "then",
        "last_checked_at": "then",
        "last_updated_at": "then",
    }
    inputs = {"messages": [HumanMessage(content="start")], "async_tasks": {"parent-task": task}}
    client = MagicMock()
    with (
        patch("deepagents.middleware.async_subagents.get_sync_client", return_value=client),
        patch("deepagents.middleware.async_subagents.get_client", return_value=client),
    ):
        result = agent.invoke(inputs) if mode == "sync" else await agent.ainvoke(inputs)

    def payload(model: ChatAnthropic | ChatOpenAI, tools: Sequence[BaseTool]) -> str:
        bound = model.bind_tools(tools)
        return json.dumps(model._get_request_payload([HumanMessage(content="test")], **bound.kwargs)["tools"], separators=(",", ":"))

    for model in (ChatAnthropic(model="claude-sonnet-4-6", api_key="test"), ChatOpenAI(model="gpt-4o", api_key="test")):
        assert payload(model, parent.call_history[0]["tools"]) == payload(model, worker.call_history[0]["tools"])
    assert parent.call_history[0]["messages"][0] == worker.call_history[0]["messages"][0]
    assert captured["parent"] == {"parent-task": task}
    assert not captured["before_worker"]
    assert captured["worker"] == {"fork-task": {"status": "success"}}
    assert result["async_tasks"] == {"parent-task": task}
    replies = [m for m in worker.call_history[1]["messages"] if isinstance(m, ToolMessage) and m.tool_call_id in {c["id"] for c in calls}]
    assert len(replies) == len(calls)
    for reply in replies:
        expected = "cannot delegate to another subagent" if reply.tool_call_id == "start" else "belong to the agent that started you"
        assert expected in str(reply.content)
    assert not client.mock_calls


@pytest.mark.parametrize("parent_kind", ["default", "custom", "none"])
def test_deep_agent_rejects_async_middleware_only_the_fork_lists(parent_kind: str) -> None:
    """`create_deep_agent` rejects async middleware that a fork could never use."""
    fork_remote = AsyncSubAgentMiddleware(async_subagents=[{"name": "fork-remote", "description": "Fork remote", "graph_id": "fork-graph"}])
    parent_remote = {"name": "parent-remote", "description": "Parent remote", "graph_id": "parent-graph"}
    spec = {"name": "worker", "description": "Continue", "middleware": [fork_remote]}

    def build(subagent: dict[str, Any]) -> None:
        create_deep_agent(
            model=GenericFakeChatModel(messages=iter([])),
            middleware=[AsyncSubAgentMiddleware(async_subagents=[parent_remote])] if parent_kind == "custom" else [],
            subagents=[subagent, *([parent_remote] if parent_kind == "default" else [])],
        )

    with pytest.raises(ValueError, match="'worker' cannot set its own `AsyncSubAgentMiddleware` under mode='fork'"):
        build({**spec, "mode": "fork"})
    # An isolated subagent may still bring its own.
    build(spec)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("entrypoint", "parent_kind"),
    [("deep_agent", "shared"), ("direct", "default"), ("direct", "custom"), ("direct", "shared"), ("direct", "none")],
)
async def test_fork_cannot_start_tasks_through_async_middleware_it_lists(mode: str, entrypoint: str, parent_kind: str) -> None:
    """Where a fork's spec may list async middleware, its launches are still refused."""
    parent = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": "task", "args": {"description": "continue", "subagent_type": "worker"}, "id": "fork"}]),
                AIMessage(content="parent done"),
            ]
        )
    )
    worker = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "start_async_task", "args": {"description": "do work", "subagent_type": "fork-remote"}, "id": "start"}],
                ),
                AIMessage(content="worker done"),
            ]
        )
    )
    fork_remote = AsyncSubAgentMiddleware(
        async_subagents=[{"name": "fork-remote", "description": "Fork remote", "graph_id": "fork-graph", "url": "http://remote"}]
    )
    spec = {"name": "worker", "description": "Continue", "model": worker, "mode": "fork", "middleware": [fork_remote], "tools": []}
    parent_remote = {"name": "parent-remote", "description": "Parent remote", "graph_id": "parent-graph"}
    parent_middleware: list[AgentMiddleware] = []
    if parent_kind == "custom":
        parent_middleware.append(AsyncSubAgentMiddleware(async_subagents=[parent_remote]))
    elif parent_kind == "shared":
        parent_middleware.append(fork_remote)
    if entrypoint == "deep_agent":
        agent = create_deep_agent(
            model=parent,
            middleware=parent_middleware,
            subagents=[spec],
            state_schema=AsyncSubAgentState,
        )
    else:
        if parent_kind == "default":
            parent_middleware.append(AsyncSubAgentMiddleware(async_subagents=[parent_remote]))
        agent = create_agent(
            model=parent,
            middleware=[SubAgentMiddleware(backend=StateBackend(), subagents=[spec], state_schema=AsyncSubAgentState), *parent_middleware],
            state_schema=AsyncSubAgentState,
        )

    client = MagicMock()
    inputs = {
        "messages": [HumanMessage(content="start")],
        "async_tasks": {
            "parent-task": {
                "task_id": "parent-task",
                "agent_name": "parent-remote",
                "thread_id": "parent-task",
                "run_id": "parent-run",
                "status": "success",
            }
        },
    }
    with (
        patch("deepagents.middleware.async_subagents.get_sync_client", return_value=client),
        patch("deepagents.middleware.async_subagents.get_client", return_value=client),
    ):
        result = agent.invoke(inputs) if mode == "sync" else await agent.ainvoke(inputs)

    replies = {m.tool_call_id: str(m.content) for call in worker.call_history for m in call["messages"] if isinstance(m, ToolMessage)}
    start_tool = next(tool for tool in worker.call_history[0]["tools"] if tool.name == "start_async_task")
    assert "fork-remote" in start_tool.description
    assert "parent-remote" not in start_tool.description
    assert "cannot delegate to another subagent" in replies["start"]
    assert result["async_tasks"] == inputs["async_tasks"]
    assert not client.mock_calls
