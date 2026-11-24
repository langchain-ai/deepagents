"""Client-side tool search inside a Deep Agent, observed in the request payload.

A real `ChatAnthropic` runs with only its HTTP transport stubbed, so these tests
check which tools each agent is sent, and where, in the bytes sent to the
provider.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, tool

from deepagents.graph import create_deep_agent
from tests.unit_tests.middleware.skill_tools_support import (
    SKILLS_SOURCE,
    call,
    invoke,
    read,
    skills_backend,
    stub_anthropic,
    stub_openai,
    tool_messages,
    write_skill,
)

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph

tool_search = pytest.importorskip("langchain.agents.middleware.tool_search")

_NO_INLINE_TOOLS_MODEL = "claude-sonnet-5"
"""A model that can't take a tool mid-conversation, so found tools are bound."""


@pytest.fixture(params=["sync", "async"])
def mode(request: pytest.FixtureRequest) -> str:
    """Run each test through both `invoke` and `ainvoke`."""
    return request.param


@tool(extras={"defer_loading": True})
def refund_order(order_id: str) -> str:
    """Refund a customer's order."""
    return f"refunded {order_id}"


@tool(extras={"defer_loading": True})
def get_compensation(employee_id: str) -> str:
    """Return an employee's annual pay."""
    return f"pay for {employee_id}"


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"sunny in {city}"


def _agent(root: Path, model: BaseChatModel, **kwargs: Any) -> CompiledStateGraph:
    """Build a deep agent with two searchable tools, one bound tool and tool search."""
    search = tool_search.ToolSearchMiddleware(retriever=tool_search.BM25ToolRetriever())
    return create_deep_agent(
        model=model,
        tools=[refund_order, get_compensation, get_weather],
        middleware=[search],
        backend=skills_backend(root),
        **kwargs,
    )


def _tool_names(body: dict[str, Any]) -> list[str]:
    """Return the tool names declared in a request."""
    return [t["name"] for t in body["tools"]]


def _inline_tools(body: dict[str, Any]) -> list[tuple[int, list[str]]]:
    """Return `(index, tool names)` for every mid-conversation `system` turn."""
    return [
        (i, [block["tool"]["definition"]["name"] for block in message["content"]])
        for i, message in enumerate(body["messages"])
        if message["role"] == "system"
    ]


def _shown_tools(body: dict[str, Any]) -> set[str]:
    """Return every tool a request defines, in `tools` or inline."""
    return {*_tool_names(body), *(name for _, names in _inline_tools(body) for name in names)}


def _tool_result_index(body: dict[str, Any], call_id: str) -> int:
    """Return the index of the user turn carrying the result for `call_id`."""
    return next(
        i
        for i, message in enumerate(body["messages"])
        if isinstance(message["content"], list) and any(b.get("tool_use_id") == call_id for b in message["content"])
    )


def test_general_purpose_subagent_searches_the_tools_it_inherits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    model, stub = stub_anthropic(
        monkeypatch,
        [
            [call("task", "t1", description="refund order 42", subagent_type="general-purpose")],
            [call("tool_search", "s1", query="refund")],
            [call("refund_order", "c1", order_id="42")],
            "refunded",
            "done",
        ],
    )

    invoke(_agent(tmp_path, model), {"messages": [HumanMessage("delegate the refund")]}, mode)

    _, first, found, ran, _ = stub.bodies
    assert "tool_search" in _tool_names(first)
    assert not {"refund_order", "get_compensation"} & set(_tool_names(first))
    assert _inline_tools(found) == [(_tool_result_index(found, "s1") + 1, ["refund_order"])]
    assert "refunded 42" in json.dumps(ran["messages"])
    assert "defer_loading" not in json.dumps(stub.bodies)


def test_general_purpose_subagent_binds_a_found_tool_where_tools_cannot_go_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    model, stub = stub_anthropic(
        monkeypatch,
        [
            [call("task", "t1", description="refund order 42", subagent_type="general-purpose")],
            [call("tool_search", "s1", query="refund")],
            "refunded",
            "done",
        ],
        model=_NO_INLINE_TOOLS_MODEL,
    )

    invoke(_agent(tmp_path, model), {"messages": [HumanMessage("delegate the refund")]}, mode)

    parent, first, found, resumed = (_tool_names(body) for body in stub.bodies)
    assert "tool_search" in first
    assert not {"refund_order", "get_compensation"} & set(first)
    assert sorted(found) == sorted([*first, "refund_order"])
    assert resumed == parent
    assert "defer_loading" not in json.dumps(stub.bodies)
    assert "tool_addition" not in json.dumps(stub.bodies)


def test_isolated_subagent_neither_takes_nor_returns_loaded_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    model, stub = stub_anthropic(
        monkeypatch,
        [
            [call("tool_search", "s1", query="refund")],
            [call("task", "t1", description="look up pay", subagent_type="general-purpose")],
            [call("tool_search", "s2", query="pay")],
            "pay found",
            "done",
        ],
    )

    invoke(_agent(tmp_path, model), {"messages": [HumanMessage("refund, then delegate pay")]}, mode)

    _, delegating, started, found, resumed = stub.bodies
    assert _inline_tools(delegating) == [(_tool_result_index(delegating, "s1") + 1, ["refund_order"])]
    assert _inline_tools(started) == []
    assert _inline_tools(found) == [(_tool_result_index(found, "s2") + 1, ["get_compensation"])]
    assert _inline_tools(resumed) == _inline_tools(delegating)
    assert resumed["messages"][: len(delegating["messages"])] == delegating["messages"]


@pytest.mark.parametrize(
    ("own_tools", "searches"),
    [
        pytest.param(None, True, id="inherits-the-parents-tools"),
        pytest.param([get_weather], False, id="declares-its-own-tools"),
    ],
)
def test_declarative_subagent_gets_tool_search_only_with_the_parents_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, *, own_tools: list[BaseTool] | None, searches: bool
) -> None:
    model, stub = stub_anthropic(monkeypatch, [[call("task", "t1", description="refund order 42", subagent_type="worker")], "refunded", "done"])
    worker: dict[str, Any] = {"name": "worker", "description": "Handles refunds.", "system_prompt": "Handle refunds."}
    if own_tools is not None:
        worker["tools"] = own_tools

    invoke(_agent(tmp_path, model, subagents=[worker]), {"messages": [HumanMessage("delegate the refund")]}, mode)

    names = _tool_names(stub.bodies[1])
    assert ("tool_search" in names) is searches
    assert not {"refund_order", "get_compensation"} & set(names)
    assert "defer_loading" not in json.dumps(stub.bodies[1])


def test_skill_naming_a_searchable_tool_discloses_it_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    path = write_skill(tmp_path, "billing", "refund_order")
    model, stub = stub_anthropic(monkeypatch, [[read("r1", path)], [call("refund_order", "c1", order_id="42")], "done"])

    result = invoke(_agent(tmp_path, model, skills=[SKILLS_SOURCE]), {"messages": [HumanMessage("use the billing skill")]}, mode)

    before, disclosed, later = stub.bodies
    assert "refund_order" not in json.dumps(before)
    assert _inline_tools(disclosed) == [(_tool_result_index(disclosed, "r1") + 1, ["refund_order"])]
    assert _inline_tools(later) == _inline_tools(disclosed)
    assert _tool_names(disclosed) == _tool_names(before) == _tool_names(later)
    assert "defer_loading" not in json.dumps(stub.bodies)
    assert tool_messages(result, "refund_order")[0].content == "refunded 42"


def test_openai_skill_naming_a_searchable_tool_discloses_it_inline(tmp_path: Path, mode: str) -> None:
    path = write_skill(tmp_path, "billing", "refund_order")
    model, stub = stub_openai([[read("r1", path)], [call("refund_order", "c1", order_id="42")], "done"])

    result = invoke(_agent(tmp_path, model, skills=[SKILLS_SOURCE]), {"messages": [HumanMessage("use the billing skill")]}, mode)

    before, disclosed, _ = stub.bodies
    read_result = next(i for i, item in enumerate(disclosed["input"]) if item.get("type") == "function_call_output" and item["call_id"] == "r1")
    additions = [(i, [t["name"] for t in item["tools"]]) for i, item in enumerate(disclosed["input"]) if item.get("type") == "additional_tools"]
    assert "refund_order" not in json.dumps(before)
    assert additions == [(read_result + 1, ["refund_order"])]
    assert disclosed["tools"] == before["tools"]
    assert "defer_loading" not in json.dumps(stub.bodies)
    assert tool_messages(result, "refund_order")[0].content == "refunded 42"


def test_skill_naming_a_searchable_tool_binds_it_where_tools_cannot_go_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    path = write_skill(tmp_path, "billing", "refund_order")
    model, stub = stub_anthropic(
        monkeypatch,
        [[read("r1", path)], [call("refund_order", "c1", order_id="42")], "done"],
        model=_NO_INLINE_TOOLS_MODEL,
    )

    result = invoke(_agent(tmp_path, model, skills=[SKILLS_SOURCE]), {"messages": [HumanMessage("use the billing skill")]}, mode)

    before, disclosed, later = (_tool_names(body) for body in stub.bodies)
    assert "refund_order" not in before
    assert sorted(disclosed) == sorted([*before, "refund_order"])
    assert later == disclosed
    assert "defer_loading" not in json.dumps(stub.bodies)
    assert "tool_addition" not in json.dumps(stub.bodies)
    assert tool_messages(result, "refund_order")[0].content == "refunded 42"


def test_a_skill_read_and_a_search_in_one_turn_both_disclose_after_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    path = write_skill(tmp_path, "billing", "refund_order")
    model, stub = stub_anthropic(
        monkeypatch,
        [[read("r1", path), call("tool_search", "s1", query="pay")], [call("get_compensation", "c1", employee_id="7")], "done"],
    )

    result = invoke(_agent(tmp_path, model, skills=[SKILLS_SOURCE]), {"messages": [HumanMessage("go")]}, mode)

    _, disclosed, later = stub.bodies
    system_turns = _inline_tools(disclosed)
    assert system_turns[0][0] == _tool_result_index(disclosed, "s1") + 1
    assert sorted(name for _, names in system_turns for name in names) == ["get_compensation", "refund_order"]
    assert later["messages"][: len(disclosed["messages"])] == disclosed["messages"]
    assert tool_messages(result, "get_compensation")[0].content == "pay for 7"


@pytest.mark.parametrize("model_kwargs", [{}, {"model": _NO_INLINE_TOOLS_MODEL}], ids=["inline", "bound"])
def test_fork_keeps_the_tools_its_parent_found_where_the_parent_has_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, model_kwargs: dict[str, str]
) -> None:
    path = write_skill(tmp_path, "billing", "refund_order")
    model, stub = stub_anthropic(
        monkeypatch,
        [
            [read("r1", path)],
            [call("tool_search", "s1", query="pay")],
            [call("get_weather", "w1", city="Paris")],
            [call("task", "t1", description="finish up", subagent_type="worker")],
            "fork done",
            "done",
        ],
        **model_kwargs,
    )
    worker = {"name": "worker", "description": "Continues with context.", "mode": "fork"}

    invoke(_agent(tmp_path, model, skills=[SKILLS_SOURCE], subagents=[worker]), {"messages": [HumanMessage("go")]}, mode)

    parent, fork = stub.bodies[3:5]
    assert {"refund_order", "get_compensation"} <= _shown_tools(parent)
    assert fork["tools"] == parent["tools"]
    assert fork["system"] == parent["system"]
    # The fork's task joins the parent's last turn, so every turn before it is shared.
    assert fork["messages"][:-1] == parent["messages"][:-1]
