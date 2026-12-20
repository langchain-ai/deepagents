"""Planner checkpoint recovery across tool reloads."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_planner_handoff import _ScriptedChatModel

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.tools import BaseTool


async def test_cancelled_planner_turn_recovers_after_main_tool_reload(tmp_path: Path) -> None:
    started = asyncio.Event()

    async def blocked_handoff(_message: str) -> str:
        started.set()
        return await asyncio.Future[str]()

    async def reload_tools() -> list[BaseTool]:
        return []

    saver = InMemorySaver()
    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "message_main_agent", "args": {"message": "Update"}, "id": "call-1"}
                ],
            )
        ]
    )
    runtime = DeepAgentRuntime(
        model=model,
        backend=FilesystemBackend(root_dir=tmp_path),
        checkpointer=saver,
        assistant_dir=tmp_path,
        reload_tools=reload_tools,
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    turn = asyncio.create_task(
        runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="Send an update",
                planner_main_agent_handler=blocked_handoff,
            )
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        await runtime.reload_mcp_configuration()
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        await runtime.recover_planner_interrupted("planner:0")

        graph, _ = await runtime._graph_snapshot(planner=True)
        state = await graph.aget_state({"configurable": {"thread_id": "planner:0"}})
        messages = state.values["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[-2], ToolMessage)
        assert messages[-2].tool_call_id == "call-1"
        assert isinstance(messages[-1], HumanMessage)
        assert "Previous operation was cancelled." in messages[-1].content
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await runtime.stop()
