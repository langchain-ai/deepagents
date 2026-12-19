"""Conformance: permission requests show the tool call they gate, and resume the right interrupt."""

from __future__ import annotations

from typing import Any

import pytest
from acp.exceptions import RequestError
from deepagents import create_deep_agent
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Interrupt, interrupt

from deepagents_acp.server import AgentServerACP
from tests.conformance.harness import (
    Harness,
    RecordingClient,
    call,
    check_tool_call,
    deep_agent,
    echo,
    reply,
    scripted_model,
)


async def test_permission_links_to_the_streamed_tool_call() -> None:
    model = scripted_model(reply("", call("echo", {"text": "hi"})), reply("Done"))
    client = RecordingClient(permission_replies=["approve"])
    harness = Harness.start(
        deep_agent(model, tools=[echo], interrupt_on={"echo": True}), client=client
    )
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Echo hi")

    [request] = client.permission_requests
    assert request.tool_call.tool_call_id == "call-echo"
    assert {option.kind for option in request.options} == {
        "allow_once",
        "allow_always",
        "reject_once",
        "reject_always",
    }
    check_tool_call(client.tool_call(session_id, "call-echo"), "completed")


async def test_identical_calls_get_unlinked_permission_requests() -> None:
    # Two calls with the same name and args: guessing could show the wrong one.
    first = call("echo", {"text": "hi"}, call_id="call-1")
    second = call("echo", {"text": "hi"}, call_id="call-2")
    model = scripted_model(reply("", first, second), reply("Done"))
    client = RecordingClient(permission_replies=["approve", "approve"])
    harness = Harness.start(
        deep_agent(model, tools=[echo], interrupt_on={"echo": True}), client=client
    )
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Echo twice")

    ids = {request.tool_call.tool_call_id for request in client.permission_requests}
    assert len(ids) == 2
    assert ids.isdisjoint({"call-1", "call-2"})


async def test_reject_always_rejects_later_calls_without_asking() -> None:
    model = scripted_model(
        reply("", call("echo", {"text": "a"}, call_id="call-a")),
        reply("", call("echo", {"text": "b"}, call_id="call-b")),
        reply("Gave up"),
    )
    client = RecordingClient(permission_replies=["reject_always"])
    harness = Harness.start(
        deep_agent(model, tools=[echo], interrupt_on={"echo": True}), client=client
    )
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Echo")

    assert len(client.permission_requests) == 1
    check_tool_call(client.tool_call(session_id, "call-a"), "failed")
    check_tool_call(client.tool_call(session_id, "call-b"), "failed")


async def test_parallel_subagent_interrupts_each_resume_their_own_call() -> None:
    worker_model = scripted_model(
        reply("", call("echo", {"text": "hi"}, call_id="sub-a")),
        reply("", call("echo", {"text": "hi"}, call_id="sub-b")),
        "done",
        "done",
    )
    model = scripted_model(
        reply(
            "",
            call("task", {"description": "a", "subagent_type": "worker"}, call_id="task-a"),
            call("task", {"description": "b", "subagent_type": "worker"}, call_id="task-b"),
        ),
        "Both done",
    )
    worker = {
        "name": "worker",
        "description": "Echoes text.",
        "system_prompt": "Echo the text.",
        "model": worker_model,
        "tools": [echo],
        "interrupt_on": {"echo": True},
    }
    graph = create_deep_agent(model=model, checkpointer=MemorySaver(), subagents=[worker])
    client = RecordingClient(permission_replies=["approve", "reject"])
    harness = Harness.start(graph, client=client)
    session_id = await harness.new_session()

    assert (await harness.prompt(session_id, "Run both")).stop_reason == "end_turn"

    approved, rejected = (request.tool_call.tool_call_id for request in client.permission_requests)
    assert {approved, rejected} == {"sub-a", "sub-b"}
    check_tool_call(client.tool_call(session_id, approved), "completed")
    check_tool_call(client.tool_call(session_id, rejected), "failed")


async def test_an_unsupported_interrupt_error_does_not_echo_its_value() -> None:
    @tool
    def private_prompt() -> str:
        """Interrupt with private data."""
        return str(interrupt({"type": "custom", "detail": "private-value"}))

    model = scripted_model(reply("", call("private_prompt")))
    harness = Harness.start(deep_agent(model, tools=[private_prompt]))
    session_id = await harness.new_session()

    with pytest.raises(RequestError) as excinfo:
        await harness.prompt(session_id, "Go")

    assert excinfo.value.data is None


async def test_identical_calls_in_turn_each_link_their_own_request() -> None:
    model = scripted_model(
        reply("", call("echo", {"text": "hi"}, call_id="first")),
        reply("", call("echo", {"text": "hi"}, call_id="second")),
        "Done",
    )
    client = RecordingClient(permission_replies=["approve", "approve"])
    harness = Harness.start(
        deep_agent(model, tools=[echo], interrupt_on={"echo": True}), client=client
    )
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Echo twice")

    assert [request.tool_call.tool_call_id for request in client.permission_requests] == [
        "first",
        "second",
    ]


async def test_custom_interrupts_resume_through_handle_interrupt() -> None:
    @tool
    def confirm(question: str) -> str:
        """Ask the user a yes/no question."""
        return str(interrupt({"type": "confirm", "question": question}))

    class Server(AgentServerACP):
        async def handle_interrupt(self, session_id: str, pending: Interrupt) -> Any:
            assert pending.value == {"type": "confirm", "question": "Ship it?"}
            return "yes"

    model = scripted_model(reply("", call("confirm", {"question": "Ship it?"})), reply("Shipped"))
    harness = Harness.start(deep_agent(model, tools=[confirm]), server_class=Server)
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Ask")

    _, final = check_tool_call(harness.client.tool_call(session_id, "call-confirm"), "completed")
    assert final.content[0].content.text == "yes"


async def test_consecutive_interrupts_in_one_tool_are_each_answered() -> None:
    @tool
    def survey() -> str:
        """Ask two questions in a row."""
        first = interrupt({"type": "confirm", "question": "First?"})
        second = interrupt({"type": "confirm", "question": "Second?"})
        return f"{first}/{second}"

    asked: list[str] = []

    class Server(AgentServerACP):
        async def handle_interrupt(self, session_id: str, pending: Interrupt) -> Any:
            asked.append(pending.value["question"])
            return pending.value["question"].lower()

    model = scripted_model(reply("", call("survey")), reply("Done"))
    harness = Harness.start(deep_agent(model, tools=[survey]), server_class=Server)
    session_id = await harness.new_session()

    await harness.prompt(session_id, "Ask")

    assert asked == ["First?", "Second?"]
    _, final = check_tool_call(harness.client.tool_call(session_id, "call-survey"), "completed")
    assert final.content[0].content.text == "first?/second?"
