"""Tests for withdrawing and re-offering a failed MCP server's tools."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_code.mcp_tool_changes import (
    MCPToolChangesMiddleware,
    ToolChange,
    insert_tool_changes,
    missing_tool_definitions,
    plan_tool_changes,
)

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig


def _tool(*, stand_in: bool = True, deferred: bool = False) -> StructuredTool:
    return StructuredTool.from_function(
        func=lambda: "db_read",
        name="db_read",
        description="Read",
        metadata={"_deepagents_code_mcp_stand_in": True} if stand_in else {},
        extras={"defer_loading": True} if deferred else None,
    )


_REFERENCE = {"type": "tool_reference", "name": "db_read"}
_REMOVAL = {"type": "tool_removal", "tool": _REFERENCE}
_ADDITION = {"type": "tool_addition", "tool": _REFERENCE}


class TestPlanToolChanges:
    def test_a_deferred_stand_in_is_withdrawn_only_once_seen(self) -> None:
        tools = [_tool(deferred=True)]
        unseen = [HumanMessage("hi", id="h1")]
        search = {
            "type": "tool_search_tool_result",
            "content": {
                "type": "tool_search_tool_search_result",
                "tool_references": [{"type": "tool_reference", "tool_name": "db_read"}],
            },
        }
        surfaced = [*unseen, AIMessage([search]), HumanMessage("again", id="h2")]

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

        changes = plan_tool_changes([], messages, [_tool(deferred=True)])

        assert changes == [{"anchor": "t1", "removed": ["db_read"], "added": []}]

    def test_waits_for_a_user_turn_to_place_a_change(self) -> None:
        messages = [HumanMessage("hi", id="h1"), AIMessage("ok", id="a1")]

        assert plan_tool_changes([], messages, [_tool()]) == []

    def test_compaction_reanchors_before_trailing_system_messages(self) -> None:
        stored: list[ToolChange] = [
            {"anchor": "gone", "removed": ["db_read"], "added": []}
        ]
        messages = [HumanMessage("summary", id="s1"), SystemMessage("note")]
        changes = plan_tool_changes(stored, messages, [_tool()])
        assert changes == [{"anchor": "s1", "removed": ["db_read"], "added": []}]

    def test_a_tool_anthropic_drops_from_tools_is_never_named(self) -> None:
        """`bind_tools` drops a root `anyOf` schema, so naming it would be a 400."""
        rejected = _tool()
        rejected.args_schema = {"anyOf": [{"type": "object"}, {"type": "null"}]}
        stored: list[ToolChange] = [
            {"anchor": "h1", "removed": ["db_read", "db_write"], "added": []}
        ]
        messages = [HumanMessage("hi", id="h1")]

        assert plan_tool_changes([], messages, [rejected]) == []
        assert plan_tool_changes(stored, messages, [rejected]) == []


def test_insert_places_each_change_after_its_tool_result_batch() -> None:
    messages = [
        ToolMessage("1", tool_call_id="c1", id="t1"),
        ToolMessage("2", tool_call_id="c2", id="t2"),
        AIMessage("done", id="a2"),
    ]

    result = insert_tool_changes(
        messages, [{"anchor": "t1", "removed": ["db_read"], "added": ["db_write"]}]
    )

    assert result[:2] == messages[:2]
    assert result[2].content == [
        _REMOVAL,
        {
            "type": "tool_addition",
            "tool": {"type": "tool_reference", "name": "db_write"},
        },
    ]
    assert result[3:] == messages[2:]


def _anthropic(model: str, payloads: list[httpx.Request]) -> ChatAnthropic:
    def handle(request: httpx.Request) -> httpx.Response:
        payloads.append(request)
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
        for index, message in enumerate(payload["messages"])
        if message["role"] == "system"
    ]


def test_thread_withdraws_then_re_offers_without_editing_earlier_turns() -> None:
    payloads: list[httpx.Request] = []
    model = _anthropic("claude-sonnet-5-5", payloads)
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "tool-changes"}}

    def run(tool: StructuredTool, text: str) -> None:
        graph = create_agent(
            model, [tool], middleware=[MCPToolChangesMiddleware()], checkpointer=saver
        )
        graph.invoke({"messages": [HumanMessage(text)]}, config)

    run(_tool(), "first")
    run(_tool(), "second")
    run(_tool(stand_in=False), "third")

    first, second, third = (json.loads(request.content) for request in payloads)
    assert [tool["name"] for tool in third["tools"]] == ["db_read"]
    assert _system_turns(first) == [(1, [_REMOVAL])]
    assert _system_turns(second) == [(1, [_REMOVAL])]
    assert _system_turns(third) == [(1, [_REMOVAL]), (6, [_ADDITION])]
    assert third["messages"][:4] == second["messages"]
    assert (
        "mid-conversation-tool-changes-2026-07-01"
        in payloads[0].headers["anthropic-beta"]
    )
    state = saver.get_tuple(config)
    assert state is not None
    assert not any(
        isinstance(message, SystemMessage)
        for message in state.checkpoint["channel_values"]["messages"]
    )


def _searched(name: str) -> list[AIMessage | HumanMessage]:
    return [
        HumanMessage("find it", id="h1"),
        AIMessage(
            [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "tool_search_tool_bm25",
                    "input": {"query": name},
                },
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [
                            {"type": "tool_reference", "tool_name": name}
                        ],
                    },
                },
                {"type": "text", "text": "found it"},
            ],
            id="a1",
        ),
    ]


class TestMissingToolDefinitions:
    def test_a_tool_a_loaded_server_stopped_offering_is_declared(self) -> None:
        live = _tool(stand_in=False)
        live.name = "db_write"

        assert missing_tool_definitions(_searched("db_read"), [live]) == [
            {
                "name": "db_read",
                "description": "No longer available. Do not call this tool.",
                "input_schema": {"type": "object"},
                "defer_loading": True,
            }
        ]

    def test_a_tool_still_offered_needs_nothing(self) -> None:
        assert missing_tool_definitions(_searched("db_read"), [_tool()]) == []

    def test_client_side_search_results_count(self) -> None:
        messages = [
            ToolMessage(
                [{"type": "tool_reference", "tool_name": "db_read"}],
                tool_call_id="c1",
            )
        ]

        assert [tool["name"] for tool in missing_tool_definitions(messages, [])] == [
            "db_read"
        ]

    def test_is_not_deferred_when_nothing_else_is_loaded(self) -> None:
        """Anthropic rejects a request whose tools are all deferred."""
        [definition] = missing_tool_definitions(_searched("db_read"), [])

        assert "defer_loading" not in definition


def test_a_tool_dropped_by_a_loaded_server_is_withdrawn_not_a_400() -> None:
    """A healthy server that drops a searched tool leaves a dangling reference."""
    payloads: list[httpx.Request] = []
    live = _tool(stand_in=False)
    live.name = "db_write"
    graph = create_agent(
        _anthropic("claude-sonnet-5-5", payloads),
        [live],
        middleware=[MCPToolChangesMiddleware()],
    )

    graph.invoke({"messages": [*_searched("db_read"), HumanMessage("again")]})

    payload = json.loads(payloads[0].content)
    assert [(tool["name"], tool.get("defer_loading")) for tool in payload["tools"]] == [
        ("db_write", None),
        ("db_read", True),
    ]
    assert _system_turns(payload) == [(3, [_REMOVAL])]


def test_unsupported_model_still_declares_a_dropped_tool() -> None:
    payloads: list[httpx.Request] = []
    graph = create_agent(
        _anthropic("claude-sonnet-5", payloads),
        [_tool(stand_in=False, deferred=False)],
        middleware=[MCPToolChangesMiddleware()],
    )

    graph.invoke({"messages": [*_searched("db_drop"), HumanMessage("again")]})

    payload = json.loads(payloads[0].content)
    assert [tool["name"] for tool in payload["tools"]] == ["db_read", "db_drop"]
    assert _system_turns(payload) == []


def test_unsupported_model_gets_no_tool_changes() -> None:
    payloads: list[httpx.Request] = []
    graph = create_agent(
        _anthropic("claude-sonnet-5", payloads),
        [_tool()],
        middleware=[MCPToolChangesMiddleware()],
    )

    graph.invoke({"messages": [HumanMessage("hi")]})

    assert _system_turns(json.loads(payloads[0].content)) == []
