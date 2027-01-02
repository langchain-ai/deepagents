"""Shared helpers for QuickJS CodSpeed benchmark suites."""

from __future__ import annotations

import re
from collections.abc import (
    Iterator,  # noqa: TC003  # pydantic resolves this annotation at runtime
)
from typing import TYPE_CHECKING, Any

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_quickjs import CodeInterpreterMiddleware
from tests._common import FakeChatModel
from tests.unit_tests._slots import drop_slots

if TYPE_CHECKING:
    from typing import Literal

CONSOLE_LOG_CODE = "for (let i = 0; i < 200; i += 1) {  console.log(`line-${i}`);}'ok';"
PTC_ONLY_CODE = (
    "const values = [];"
    "for (let i = 0; i < 100; i += 1) {"
    "  values.push(await tools.echoPayload({value: `value-${i}`}));"
    "}"
    "values.length;"
)
PTC_AND_CONSOLE_CODE = (
    "await (async () => {"
    "  const values = [];"
    "  for (let i = 0; i < 20; i += 1) {"
    "    const value = await tools.echoPayload({value: `value-${i}`});"
    "    values.push(value);"
    "    console.log(value);"
    "  }"
    "  return values.length;"
    "})();"
)
COUNTER_INIT_CODE = "let counter = 0; String(counter);"
COUNTER_NEXT_CODE = 'typeof counter === "number" ? String(counter += 1) : "missing";'
THROUGHPUT_ITERATIONS = 200


@tool("echo_payload")
def echo_payload(value: str) -> str:
    """Echo an input payload for PTC benchmark calls."""
    return value


def tool_call_message(code: str, *, call_id: str = "call_1") -> AIMessage:
    """Build the model message that calls the REPL eval tool."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "eval",
                "args": {"code": code},
                "id": call_id,
                "type": "tool_call",
            },
        ],
    )


def finite_script(code: str, *, repeats: int) -> Iterator[AIMessage]:
    """Build a finite tool-call script for the fake model."""
    messages: list[AIMessage] = []
    for index in range(repeats):
        messages.append(tool_call_message(code, call_id=f"call_{index}"))
        messages.append(AIMessage(content="done"))
    return iter(messages)


def make_agent(
    *,
    code: str,
    middleware: CodeInterpreterMiddleware,
    repeats: int,
) -> Any:
    """Create a deep agent with a scripted fake chat model."""
    messages = finite_script(code, repeats=repeats)
    return create_deep_agent(
        model=FakeChatModel(messages=messages),
        middleware=[middleware],
    )


def invoke_payload() -> dict[str, list[HumanMessage]]:
    """Return the human message payload used by benchmark runs."""
    return {"messages": [HumanMessage(content="run benchmark workload")]}


def eval_tool_message(result: dict[str, Any]) -> ToolMessage:
    """Return the last eval ToolMessage from an agent result payload."""
    messages = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "eval"
    ]
    assert messages, "expected at least one eval ToolMessage"
    return messages[-1]


def assert_eval_succeeded(result: dict[str, Any]) -> None:
    """Assert the REPL eval did not produce a tool error envelope."""
    tool_message = eval_tool_message(result)
    assert "<error" not in tool_message.content, tool_message.content


def counter_script(turn_count: int) -> Iterator[AIMessage]:
    """Script one counter `eval` per turn: declare it, then increment it."""
    for index in range(turn_count):
        code = COUNTER_INIT_CODE if index == 0 else COUNTER_NEXT_CODE
        yield tool_call_message(code, call_id=f"call_{index}")
        yield AIMessage(content="done")


def run_counter_turns(
    *,
    turn_count: int,
    mode: Literal["thread", "turn"],
) -> list[str]:
    """Run `turn_count` agent turns on one checkpointed thread.

    Each turn is its own `invoke`, so the snapshot record each turn writes goes
    through the checkpointer and is replayed on the next turn, as in a deployed
    agent.

    Returns:
        The counter value each turn's `eval` returned.
    """
    middleware = CodeInterpreterMiddleware(mode=mode)
    agent = create_deep_agent(
        model=FakeChatModel(messages=counter_script(turn_count)),
        middleware=[middleware],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "multi-turn-bench-thread"}}
    values: list[str] = []
    try:
        for _ in range(turn_count):
            result = agent.invoke(invoke_payload(), config=config)
            content = eval_tool_message(result).content
            match = re.search(r"<result>(.*)</result>", content, re.DOTALL)
            values.append(match.group(1) if match else content)
    finally:
        drop_slots(middleware)
    return values


def assert_counter_turn_values(
    *,
    values: list[str],
    mode: Literal["thread", "turn"],
) -> None:
    """Assert expected counter values for the configured persistence mode."""
    expected = (
        [str(turn_index) for turn_index in range(len(values))]
        if mode == "thread"
        else ["0", *(["missing"] * max(0, len(values) - 1))]
    )
    assert values == expected, f"expected {expected}, got {values}"
