"""Tests for withdrawing and re-offering a failed MCP server's tools."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_code.mcp_tool_changes import (
    MCPToolChangesMiddleware,
    ToolChange,
    insert_tool_changes,
    plan_tool_changes,
    supports_tool_changes,
)

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig


def _tool(
    name: str, *, stand_in: bool = False, deferred: bool = False
) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda: name,
        name=name,
        description=f"{name} tool",
        metadata={"_deepagents_code_mcp_stand_in": True} if stand_in else {},
        extras={"defer_loading": True} if deferred else None,
    )


def _removal(name: str) -> dict[str, Any]:
    return {"type": "tool_removal", "tool": {"type": "tool_reference", "name": name}}


def _addition(name: str) -> dict[str, Any]:
    return {"type": "tool_addition", "tool": {"type": "tool_reference", "name": name}}


class TestPlanToolChanges:
    def test_withdraws_a_stand_in_after_the_latest_user_turn(self) -> None:
        messages = [HumanMessage("hi", id="h1")]

        changes = plan_tool_changes([], messages, [_tool("db_read", stand_in=True)])

        assert changes == [{"anchor": "h1", "removed": ["db_read"], "added": []}]

    def test_a_recorded_withdrawal_is_not_repeated(self) -> None:
        stored: list[ToolChange] = [
            {"anchor": "h1", "removed": ["db_read"], "added": []}
        ]
        messages = [HumanMessage("hi", id="h1"), AIMessage("ok", id="a1")]

        changes = plan_tool_changes(
            stored,
            [*messages, HumanMessage("again", id="h2")],
            [_tool("db_read", stand_in=True)],
        )

        assert changes == stored

    def test_re_offers_a_withdrawn_tool_once_it_is_live(self) -> None:
        stored: list[ToolChange] = [
            {"anchor": "h1", "removed": ["db_read"], "added": []}
        ]
        messages = [
            HumanMessage("hi", id="h1"),
            AIMessage("ok", id="a1"),
            HumanMessage("again", id="h2"),
        ]

        changes = plan_tool_changes(stored, messages, [_tool("db_read")])

        assert changes == [
            *stored,
            {"anchor": "h2", "removed": [], "added": ["db_read"]},
        ]

    def test_a_deferred_stand_in_is_withdrawn_only_once_seen(self) -> None:
        tools = [_tool("db_read", stand_in=True, deferred=True)]
        unseen = [HumanMessage("hi", id="h1")]
        surfaced = [
            HumanMessage("hi", id="h1"),
            AIMessage(
                [
                    {
                        "type": "tool_search_tool_result",
                        "content": {
                            "type": "tool_search_tool_search_result",
                            "tool_references": [
                                {"type": "tool_reference", "tool_name": "db_read"}
                            ],
                        },
                    }
                ],
                id="a1",
            ),
            HumanMessage("again", id="h2"),
        ]

        assert plan_tool_changes([], unseen, tools) == []
        assert plan_tool_changes([], surfaced, tools) == [
            {"anchor": "h2", "removed": ["db_read"], "added": []}
        ]

    def test_a_called_deferred_stand_in_is_withdrawn(self) -> None:
        messages = [
            HumanMessage("hi", id="h1"),
            AIMessage(
                "", id="a1", tool_calls=[{"name": "db_read", "args": {}, "id": "c1"}]
            ),
            ToolMessage("log in", tool_call_id="c1", id="t1"),
        ]

        changes = plan_tool_changes(
            [], messages, [_tool("db_read", stand_in=True, deferred=True)]
        )

        assert changes == [{"anchor": "t1", "removed": ["db_read"], "added": []}]

    def test_system_messages_from_other_middleware_do_not_block_a_change(
        self,
    ) -> None:
        messages = [HumanMessage("hi", id="h1"), SystemMessage("note", id="s1")]

        changes = plan_tool_changes([], messages, [_tool("db_read", stand_in=True)])

        assert changes == [{"anchor": "h1", "removed": ["db_read"], "added": []}]

    def test_waits_for_a_user_turn_to_place_a_change(self) -> None:
        messages = [HumanMessage("hi", id="h1"), AIMessage("ok", id="a1")]

        assert plan_tool_changes([], messages, [_tool("db_read", stand_in=True)]) == []

    def test_a_change_whose_anchor_was_compacted_is_dropped(self) -> None:
        stored: list[ToolChange] = [
            {"anchor": "gone", "removed": ["db_read"], "added": []}
        ]
        messages = [HumanMessage("summary", id="s1")]

        changes = plan_tool_changes(stored, messages, [_tool("db_read", stand_in=True)])

        assert changes == [{"anchor": "s1", "removed": ["db_read"], "added": []}]

    def test_undeclared_tools_are_dropped_from_recorded_changes(self) -> None:
        """The API rejects a reference to a tool missing from `tools`."""
        stored: list[ToolChange] = [
            {"anchor": "h1", "removed": ["db_read", "db_write"], "added": []}
        ]
        messages = [HumanMessage("hi", id="h1")]

        changes = plan_tool_changes(stored, messages, [_tool("db_read", stand_in=True)])

        assert changes == [{"anchor": "h1", "removed": ["db_read"], "added": []}]

    def test_a_tool_anthropic_drops_from_tools_is_never_named(self) -> None:
        """`bind_tools` drops a root `anyOf` schema, so naming it would be a 400."""
        rejected = StructuredTool(
            name="db_read",
            description="Read",
            args_schema={"anyOf": [{"type": "object"}, {"type": "null"}]},
            func=lambda **_: "",
            metadata={
                "_deepagents_code_mcp": True,
                "_deepagents_code_mcp_stand_in": True,
            },
        )
        stored: list[ToolChange] = [
            {"anchor": "h1", "removed": ["db_read"], "added": []}
        ]
        messages = [HumanMessage("hi", id="h1")]

        assert plan_tool_changes([], messages, [rejected]) == []
        assert plan_tool_changes(stored, messages, [rejected]) == []


def test_insert_places_each_change_after_its_tool_result_batch() -> None:
    messages = [
        HumanMessage("hi", id="h1"),
        AIMessage(
            "",
            id="a1",
            tool_calls=[
                {"name": "x", "args": {}, "id": "c1"},
                {"name": "y", "args": {}, "id": "c2"},
            ],
        ),
        ToolMessage("1", tool_call_id="c1", id="t1"),
        ToolMessage("2", tool_call_id="c2", id="t2"),
        AIMessage("done", id="a2"),
    ]

    result = insert_tool_changes(
        messages, [{"anchor": "t1", "removed": ["db_read"], "added": ["db_write"]}]
    )

    assert [message.type for message in result] == [
        "human",
        "ai",
        "tool",
        "tool",
        "system",
        "ai",
    ]
    assert result[4].content == [_removal("db_read"), _addition("db_write")]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-5-5", True),
        ("claude-opus-5-5", True),
        ("claude-sonnet-5", False),
        ("claude-sonnet-4-6", False),
    ],
)
def test_supports_tool_changes_follows_the_model_profile(
    model: str, expected: bool
) -> None:
    assert supports_tool_changes(ChatAnthropic(model=model, api_key="fake")) is expected


def _anthropic(model: str, payloads: list[dict[str, Any]]) -> ChatAnthropic:
    def handle(request: httpx.Request) -> httpx.Response:
        payloads.append(
            {
                "body": json.loads(request.content),
                "beta": request.headers.get("anthropic-beta", ""),
            }
        )
        return httpx.Response(
            200,
            json={
                "id": f"msg_{len(payloads)}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    return ChatAnthropic(
        model=model,
        api_key="fake",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )


def _system_turns(payload: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]]]]:
    return [
        (index, message["content"])
        for index, message in enumerate(payload["body"]["messages"])
        if message["role"] == "system"
    ]


def test_thread_withdraws_then_re_offers_without_editing_earlier_turns() -> None:
    payloads: list[dict[str, Any]] = []
    model = _anthropic("claude-sonnet-5-5", payloads)
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "tool-changes"}}

    def run(tool: StructuredTool, text: str) -> None:
        graph = create_agent(
            model, [tool], middleware=[MCPToolChangesMiddleware()], checkpointer=saver
        )
        graph.invoke({"messages": [HumanMessage(text)]}, config)

    run(_tool("db_read", stand_in=True), "first")
    run(_tool("db_read", stand_in=True), "second")
    run(_tool("db_read"), "third")

    first, second, third = payloads
    assert [tool["name"] for tool in third["body"]["tools"]] == ["db_read"]
    assert _system_turns(first) == [(1, [_removal("db_read")])]
    assert _system_turns(second) == [(1, [_removal("db_read")])]
    assert _system_turns(third) == [
        (1, [_removal("db_read")]),
        (6, [_addition("db_read")]),
    ]
    assert third["body"]["messages"][:4] == second["body"]["messages"]
    assert "mid-conversation-tool-changes-2026-07-01" in first["beta"]
    state = saver.get_tuple(config)
    assert state is not None
    assert not any(
        isinstance(message, SystemMessage)
        for message in state.checkpoint["channel_values"]["messages"]
    )


def test_unsupported_model_gets_no_tool_changes() -> None:
    payloads: list[dict[str, Any]] = []
    graph = create_agent(
        _anthropic("claude-sonnet-5", payloads),
        [_tool("db_read", stand_in=True)],
        middleware=[MCPToolChangesMiddleware()],
    )

    graph.invoke({"messages": [HumanMessage("hi")]})

    assert _system_turns(payloads[0]) == []
