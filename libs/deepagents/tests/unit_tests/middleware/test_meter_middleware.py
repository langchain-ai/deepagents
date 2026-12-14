"""Tests for `MeterMiddleware`."""

from __future__ import annotations

from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tools import tool

from deepagents.middleware import METER_MESSAGE_SOURCE, MeterMiddleware
from deepagents.middleware.meter import MeterTotals
from tests.unit_tests.chat_model import GenericFakeChatModel


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"result for {query}"


def _tool_turn(call_id: str, input_tokens: int, cached: int) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": "x"}, "id": call_id, "type": "tool_call"}],
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": 50,
            "total_tokens": input_tokens + 50,
            "input_token_details": {"cache_read": cached},
        },
    )


def _run(middleware: MeterMiddleware, replies: list[AIMessage]) -> list[BaseMessage]:
    model = GenericFakeChatModel(messages=iter(replies))
    agent = create_agent(model=model, tools=[lookup], middleware=[middleware])
    return agent.invoke({"messages": [HumanMessage("go")]})["messages"]


def _notes(messages: list[BaseMessage]) -> list[str]:
    return [m.text for m in messages if m.additional_kwargs.get("lc_source") == METER_MESSAGE_SOURCE]


def test_note_follows_each_tool_turn_with_running_totals() -> None:
    replies = [_tool_turn("a", 1000, 0), _tool_turn("b", 1500, 900), AIMessage(content="done")]
    messages = _run(MeterMiddleware(context_window=200_000), replies)

    notes = _notes(messages)
    assert len(notes) == 2
    assert notes[0].startswith("[meter] turn 1 | context 1,050 / 200,000 tokens | total in 1,000 (cached 0) out 50 | ")
    assert notes[1].startswith("[meter] turn 2 | context 1,550 / 200,000 tokens | total in 2,500 (cached 900) out 100 | ")
    assert "min elapsed" in notes[1]
    assert messages[-1].text == "done"


def test_context_window_comes_from_the_model_profile() -> None:
    model = GenericFakeChatModel(messages=iter([_tool_turn("a", 1000, 0), AIMessage(content="done")]))
    model.profile = {"max_input_tokens": 128_000}
    agent = create_agent(model=model, tools=[lookup], middleware=[MeterMiddleware()])
    messages = agent.invoke({"messages": [HumanMessage("go")]})["messages"]

    assert _notes(messages)[0].startswith("[meter] turn 1 | context 1,050 / 128,000 tokens | ")


def test_no_note_when_the_model_answers_without_tools() -> None:
    messages = _run(MeterMiddleware(), [AIMessage(content="done")])
    assert _notes(messages) == []


def test_budget_fields_and_warning() -> None:
    middleware = MeterMiddleware(max_turns=10, warn_at=0.8)
    totals = MeterTotals(started_at=0.0, turns=8, context_tokens=0, input_tokens=0, cached_tokens=0, output_tokens=0)
    assert middleware.status_line(totals).endswith("8 of 10 turns used | budget nearly used")

    totals["turns"] = 7
    assert middleware.status_line(totals).endswith("7 of 10 turns used")


def test_time_budget_is_reported_in_minutes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("deepagents.middleware.meter.time.time", lambda: 600.0)
    totals = MeterTotals(started_at=0.0, turns=1, context_tokens=0, input_tokens=0, cached_tokens=0, output_tokens=0)
    line = MeterMiddleware(max_minutes=30).status_line(totals)
    assert line.endswith("10.0 min elapsed | 10.0 of 30 min used")


def test_totals_restart_with_each_run() -> None:
    model = GenericFakeChatModel(
        messages=iter([_tool_turn("a", 1000, 0), AIMessage(content="one"), _tool_turn("b", 400, 0), AIMessage(content="two")])
    )
    agent = create_agent(model=model, tools=[lookup], middleware=[MeterMiddleware()])
    state: dict[str, Any] = agent.invoke({"messages": [HumanMessage("first")]})
    state["messages"].append(HumanMessage("second"))
    messages = agent.invoke(state)["messages"]

    assert _notes(messages)[-1].startswith("[meter] turn 1 | context 450 tokens | total in 400 ")


@pytest.mark.parametrize(
    "kwargs",
    [{"max_turns": 0}, {"max_minutes": -1}, {"warn_at": 0}, {"warn_at": 1.5}],
)
def test_rejects_bad_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="must be"):
        MeterMiddleware(**kwargs)
