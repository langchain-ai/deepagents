"""Unit tests for Worker selection in interactive and planning turns."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from langchain.tools import ToolRuntime
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool
from pydantic import PrivateAttr

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.interfaces import (
    AgentRequest,
)
from deepagents_talon.planner import PlanningContext
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.outputs import ChatResult
    from langchain_core.runnables import Runnable


class RecordingToolModel(FakeMessagesListChatModel):
    """Fake chat model that records messages, tools, and kwargs passed per call."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _seen_tools: list[list[str]] = PrivateAttr(default_factory=list)
    _task_descriptions: list[str] = PrivateAttr(default_factory=list)
    _seen_kwargs: list[dict[str, object]] = PrivateAttr(default_factory=list)

    def bind_tools(
        self, tools: Sequence[object], **kwargs: object
    ) -> Runnable[object, BaseMessage]:
        self._seen_tools.append([getattr(item, "name", str(item)) for item in tools])
        self._task_descriptions.extend(
            item.description for item in tools if isinstance(item, BaseTool) and item.name == "task"
        )
        if kwargs:
            return self.bind(**kwargs)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object = None,
        **kwargs: object,
    ) -> ChatResult:
        self._seen_messages.append(list(messages))
        self._seen_kwargs.append(dict(kwargs))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("planner", [False, True])
async def test_task_explains_connector_only_lookups_and_deltas(
    tmp_path: Path, *, planner: bool
) -> None:
    model = RecordingToolModel(responses=[AIMessage(content="Done")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={}, include_web_tools=False)
    await runtime.start()
    try:
        await runtime.invoke(
            AgentRequest(
                "test",
                "Check thread updates against the baseline",
                planning=PlanningContext(lambda: True, scheduled=planner),
            )
        )
        guidance = " ".join(model._task_descriptions[0].split())
        assert "approved tool or CLI, action, target and limits" in guidance
        assert "full identifiers" in guidance
        assert "thread and run IDs" in guidance
        assert "never display prefixes" in guidance
        assert "read each artifact with its attached tools" in guidance
        assert "inline the smallest permitted excerpt" in guidance
        assert "baseline and current data, or the exact changed identities" in guidance
        assert "only the tools needed" in guidance
        assert "in the background" in model._seen_messages[0][0].text
    finally:
        await runtime.stop()


def _make_task_request(
    tool_obj: BaseTool,
    thread_id: str,
    *,
    description: str,
    goal: str | None = None,
) -> ToolCallRequest:
    args: dict[str, object] = {"description": description, "subagent_type": "worker"}
    if goal is not None:
        args["goal"] = goal
    return ToolCallRequest(
        tool_call={
            "name": "task",
            "id": f"call-{description}",
            "args": args,
            "type": "tool_call",
        },
        tool=tool_obj,
        state={},
        runtime=ToolRuntime(
            state={},
            context=None,
            config={"configurable": {"thread_id": thread_id}},
            stream_writer=lambda _x: None,
            tool_call_id=f"call-{description}",
            store=None,
        ),
    )


async def _unused_handler(_req: ToolCallRequest) -> ToolMessage:
    return ToolMessage("unused", tool_call_id="x")


def _owner_channel(owner_id: str = "U_OWNER", provider: str = "slack") -> RecordingChannel:
    channel = RecordingChannel(provider=provider)
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({owner_id})))
    return channel


@pytest.mark.parametrize("planner", [False, True])
async def test_tool_discovery_searches_only_the_dispatchable_catalog(
    tmp_path: Path, *, planner: bool
) -> None:
    @tool("ReadMe_ListIssues")
    def list_issues() -> str:
        """List open tickets."""
        return "issues"

    list_issues.metadata = {"_deepagents_talon_mcp": True}
    hidden = list_issues.model_copy(
        update={
            "name": "hidden_issues",
            "metadata": {**list_issues.metadata, "_deepagents_talon_skill_only": True},
        }
    )
    model = RecordingToolModel(responses=[])
    runtime = DeepAgentRuntime(
        model=model,
        tools=[list_issues, hidden],
        assistant_dir=tmp_path,
        subagents=[
            {
                "name": "reader",
                "description": "Reads tickets",
                "system_prompt": "",
                "tools": [list_issues],
            },
            {"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)},
        ],
        env={},
    )
    pool = runtime.background
    await runtime.start()
    try:
        graph = runtime._graph
        discover = graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        inventory = await discover.ainvoke({})
        assert all("selectable_tools" not in agent for agent in inventory["agents"])
        result = await discover.ainvoke({"query": "+issues"})
        names = [match["name"] for match in result["selectable_matches"]]
        assert names == ["ReadMe_ListIssues"]
        assert result["worker"] == "worker"
        compound = await discover.ainvoke({"query": "+ReadMe_ListIssues"})
        assert [match["name"] for match in compound["selectable_matches"]] == names
        assert (await discover.ainvoke({"query": "+hidden_issues"}))["selectable_matches"] == []
        reader = await discover.ainvoke({"worker": "reader", "query": "+issues"})
        assert reader["attached_tools"] == names
        assert reader["selectable_matches"] == []
        fixed = await discover.ainvoke({"worker": "fixed", "query": "+issues"})
        assert fixed["selectable_matches"] is None
        reload = await discover.ainvoke({"query": "+reload +subagent +configuration"})
        assert reload["selectable_matches"] == []
        call = {"name": "task", "id": "dispatch", "args": {"description": "List", "tools": names}}
        model.responses.extend(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="Done"),
                AIMessage(content="Done"),
            ]
        )

        await runtime.invoke(
            AgentRequest(
                "parent", "Check issues", planning=PlanningContext(lambda: True, scheduled=planner)
            )
        )
        await asyncio.gather(*(job.worker for job in pool._jobs.values()))
        assert "Done" in str(pool.results("parent"))
        assert ["ReadMe_ListIssues"] in model._seen_tools
    finally:
        await runtime.stop()


@pytest.mark.parametrize("planner", [False, True])
async def test_invalid_worker_requests_never_start_a_task(tmp_path: Path, *, planner: bool) -> None:
    cases = [
        ({"subagent_type": "general-purpose"}, "Unknown worker"),
        ({"tools": ["missing"]}, "Unknown tool"),
        ({"tools": ["current_time", "schedule_wake"]}, "unavailable to workers"),
        ({"tools": ["current_time", "current_time"]}, "Duplicate tool"),
        ({"subagent_type": "fixed", "tools": ["current_time"]}, "local"),
    ]
    calls = [
        {"name": "task", "id": error, "args": {"description": "Check", **args}}
        for args, error in cases
    ]
    model = RecordingToolModel(
        responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="Done")]
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        subagents=[{"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)}],
        env={},
    )
    pool = runtime.background
    await runtime.start()
    try:
        await runtime.invoke(
            AgentRequest(
                "parent", "Check", planning=PlanningContext(lambda: True, scheduled=planner)
            )
        )
        assert not pool.owners()
        messages = {
            m.tool_call_id: m for m in model._seen_messages[-1] if isinstance(m, ToolMessage)
        }
        for _, error in cases:
            assert messages[error].status == "error"
            assert error in messages[error].text
    finally:
        await runtime.stop()
