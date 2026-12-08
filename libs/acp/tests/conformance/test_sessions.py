"""Conformance: each session has its own agent and options."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from acp.exceptions import RequestError
from acp.schema import SessionMode, SessionModeState
from langgraph.checkpoint.memory import MemorySaver

from deepagents_acp.server import AgentServerACP, ToolCallDisplay
from tests.conformance.harness import (
    Harness,
    RecordingClient,
    call,
    deep_agent,
    echo,
    reply,
    scripted_model,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from langgraph.graph.state import CompiledStateGraph

    from deepagents_acp.server import AgentSessionContext


async def test_each_session_keeps_its_own_agent() -> None:
    built: list[str] = []

    def build_agent(context: AgentSessionContext) -> CompiledStateGraph:
        built.append(context.cwd)
        return deep_agent(scripted_model("one", "two"))

    harness = Harness.start(build_agent)
    first = await harness.new_session(cwd="/repo/one")
    second = await harness.new_session(cwd="/repo/two")

    for session_id in (first, second, first, second):
        await harness.prompt(session_id, "Hi")

    assert built == ["/repo/one", "/repo/two"]


async def test_set_mode_rejects_a_mode_that_was_not_offered() -> None:
    modes = SessionModeState(
        current_mode_id="ask",
        available_modes=[SessionMode(id="ask", name="Ask"), SessionMode(id="auto", name="Auto")],
    )
    harness = Harness.start(lambda _context: deep_agent(scripted_model()), modes=modes)
    session_id = await harness.new_session()

    with pytest.raises(RequestError):
        await harness.server.set_session_mode(mode_id="yolo", session_id=session_id)


async def test_option_changes_on_a_session_that_is_not_open_are_refused() -> None:
    models = [{"value": "a", "name": "A"}, {"value": "b", "name": "B"}]
    server = Harness.start(lambda _context: deep_agent(scripted_model()), models=models).server

    with pytest.raises(RequestError):
        await server.set_config_option(config_id="model", session_id="missing", value="b")


class _DescribingServer(AgentServerACP):
    def tool_call_display(
        self, context: AgentSessionContext, *, name: str, args: Mapping[str, Any]
    ) -> ToolCallDisplay | None:
        if name != "echo":
            return None
        return ToolCallDisplay(title=f"Echo {args['text']}", meta={"origin": "tests"})


async def test_a_described_tool_call_is_shown_the_same_live_for_approval_and_replayed() -> None:
    checkpointer = MemorySaver()
    model = scripted_model(reply("", call("echo", {"text": "hi"})), reply("Done"))
    first = Harness.start(
        deep_agent(model, tools=[echo], checkpointer=checkpointer, interrupt_on={"echo": True}),
        client=RecordingClient(permission_replies=["approve"]),
        load_sessions=True,
        server_class=_DescribingServer,
    )
    session_id = await first.new_session()
    await first.prompt(session_id, "Echo hi")

    restarted = Harness.start(
        deep_agent(scripted_model(), tools=[echo], checkpointer=checkpointer),
        load_sessions=True,
        server_class=_DescribingServer,
    )
    await restarted.load_session(session_id)

    [request] = first.client.permission_requests
    shown = [
        first.client.tool_call(session_id, "call-echo")[0],
        request.tool_call,
        restarted.client.tool_call(session_id, "call-echo")[0],
    ]
    assert [(tool_call.title, tool_call.field_meta) for tool_call in shown] == [
        ("Echo hi", {"origin": "tests"})
    ] * 3
