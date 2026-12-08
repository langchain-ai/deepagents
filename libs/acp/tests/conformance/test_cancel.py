"""Conformance: `session/cancel` ends a turn at any await."""

from __future__ import annotations

import asyncio

import pytest
from acp.exceptions import RequestError
from langchain_core.tools import StructuredTool

from tests.conformance.harness import (
    Harness,
    call,
    check_tool_call,
    deep_agent,
    reply,
    scripted_model,
)


async def test_cancel_during_a_blocked_tool_ends_the_turn_and_frees_the_session() -> None:
    started = asyncio.Event()

    async def wait_forever(reason: str) -> str:
        """Block until cancelled."""
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    tool = StructuredTool.from_function(coroutine=wait_forever, name="wait_forever")
    model = scripted_model(
        reply("", call("wait_forever", {"reason": "test"})),
        reply("", call("ls", {"path": "/"})),
        reply("Again"),
    )
    harness = Harness.start(deep_agent(model, tools=[tool]))
    session_id = await harness.new_session()

    turn = asyncio.create_task(harness.prompt(session_id, "Wait"))
    await asyncio.wait_for(started.wait(), timeout=5)
    with pytest.raises(RequestError):
        await harness.prompt(session_id, "Busy?")
    await harness.server.cancel(session_id=session_id)

    assert (await asyncio.wait_for(turn, timeout=2)).stop_reason == "cancelled"
    assert [u.status for u in harness.client.tool_call(session_id, "call-wait_forever")] == [
        "pending"
    ]
    assert (await harness.prompt(session_id, "Again")).stop_reason == "end_turn"
    check_tool_call(harness.client.tool_call(session_id, "call-ls"), "completed")
