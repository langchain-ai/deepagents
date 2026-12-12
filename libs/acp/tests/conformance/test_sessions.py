"""Conformance: each session has its own agent and options."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from acp.exceptions import RequestError
from acp.schema import SessionMode, SessionModeState

from tests.conformance.harness import Harness, deep_agent, scripted_model

if TYPE_CHECKING:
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
