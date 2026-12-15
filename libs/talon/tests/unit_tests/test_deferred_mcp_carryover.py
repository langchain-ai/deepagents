"""Exercise deferred MCP bindings and the downstream handler boundary in memory."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import pytest
from langchain.agents.middleware.types import ModelRequest, ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core._api import suppress_langchain_beta_warning
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite
from mcp.types import Tool, ToolAnnotations

from deepagents_talon.mcp_middleware import (
    DEFERRED_MCP_TURN,
    MCP_TOOL_METADATA_KEY,
    DeferredMCPMiddleware,
    DeferredMCPTurn,
    _DeferredMCPState,
    _merge_selections,
    deferred_mcp_middleware,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fastmcp import Client

with suppress_langchain_beta_warning():
    from langchain.mcp import as_langchain_tool


class BindingHarness:
    def __init__(self, annotations: dict[str, object] | None) -> None:
        @tool(description="Synthetic catalog entry; its body must not be called.")
        def entry() -> str:
            raise AssertionError

        entry.metadata = {MCP_TOOL_METADATA_KEY: True}
        if annotations is not None:
            entry.metadata["mcp"] = {"tool": {"annotations": annotations}}
        self.entry = entry
        self.middleware = DeferredMCPMiddleware([entry])
        self.state: _DeferredMCPState = {"messages": []}
        self.selection = BinaryOperatorAggregate(dict, _merge_selections)
        self.runtime = Runtime()
        self.invocations: Counter[str] = Counter()

    def apply_selection(self, update: Mapping[str, object]) -> None:
        if "talon_mcp_selection" in update:
            values = [update["talon_mcp_selection"]]
            self.selection.update(cast("Sequence[dict[str, int]]", values))
            self.state["talon_mcp_selection"] = self.selection.get()

    async def enter(self, message_id: str, *, source: str = "user") -> None:
        self.state["messages"] = [
            HumanMessage(
                content="synthetic turn",
                id=message_id,
                additional_kwargs={"talon_history_source": source},
            )
        ]
        update = await self.middleware.abefore_agent(self.state, self.runtime)
        if update:
            turn = update["talon_mcp_operator_turn"]
            message = update["talon_mcp_operator_message"]
            assert isinstance(turn, int)
            assert isinstance(message, str)
            self.state["talon_mcp_operator_turn"] = turn
            self.state["talon_mcp_operator_message"] = message
            self.apply_selection(update)

    def request(self, item: BaseTool) -> ToolCallRequest:
        runtime = ToolRuntime(
            state=dict(self.state),
            context=None,
            config={},
            stream_writer=lambda _: None,
            tool_call_id="synthetic-id",
            store=None,
        )
        return ToolCallRequest(
            tool_call={"name": item.name, "id": "synthetic-id", "args": {}},
            tool=item,
            state=self.state,
            runtime=runtime,
        )

    async def select(self) -> None:
        select = next(item for item in self.middleware.tools if item.name == "select_mcp_tools")
        request = self.request(select)
        result = await select.ainvoke(
            {
                **request.tool_call,
                "type": "tool_call",
                "args": {"names": [self.entry.name], "runtime": request.runtime},
            }
        )
        assert isinstance(result, Command)
        self.apply_selection(result.update)

    async def bind(self) -> bool:
        update = await self.middleware.abefore_model(self.state, self.runtime)
        if update:
            self.apply_selection(update)
        request = ModelRequest(
            model=FakeMessagesListChatModel(responses=[]),
            messages=[],
            tools=[self.entry, *self.middleware.tools],
            state=self.state,
        )
        return self.entry in self.middleware.bind_request(request).tools

    async def invoke(self) -> ToolMessage | Command:
        async def count(request: ToolCallRequest) -> ToolMessage:
            name = request.tool_call["name"]
            self.invocations[name] += 1
            return ToolMessage(content="synthetic result", name=name, tool_call_id="synthetic-id")

        return await self.middleware.awrap_tool_call(self.request(self.entry), count)


@pytest.mark.parametrize(
    "annotations",
    [
        pytest.param({"read_only_hint": False}, id="write"),
        pytest.param(None, id="unknown"),
        pytest.param({"read_only_hint": True, "destructive_hint": True}, id="contradictory"),
        pytest.param({"read_only_hint": True, "destructive_hint": "false"}, id="malformed"),
    ],
)
async def test_non_read_selection_stops_at_new_operator_turn(
    annotations: dict[str, object] | None,
) -> None:
    harness = BindingHarness(annotations)
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("first")
        assert not await harness.bind()
        await harness.select()
        assert await harness.bind()
        await harness.enter("first")
        assert await harness.bind()
        await harness.enter("internal", source="internal")
        assert await harness.bind()
        assert not harness.invocations
        assert isinstance(await harness.invoke(), Command)
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("second")
        visible = await harness.bind()
        result = await harness.invoke()
        assert (visible, harness.invocations[harness.entry.name]) == (False, 1)
        assert isinstance(result, ToolMessage)
        assert result.status == "error"


async def test_eligible_read_carries_until_idle_expiry() -> None:
    harness = BindingHarness({"read_only_hint": True, "destructive_hint": False})
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("first")
        assert not await harness.bind()
        await harness.select()
        assert await harness.bind()
    for message_id in ("second", "third"):
        with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
            await harness.enter(message_id)
            assert await harness.bind()
            assert not harness.invocations
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("fourth")
        assert not await harness.bind()
        result = await harness.invoke()
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert not harness.invocations


@pytest.mark.parametrize("is_read", [False, True])
async def test_legacy_selection_list_at_operator_boundary(*, is_read: bool) -> None:
    harness = BindingHarness({"read_only_hint": is_read})
    harness.apply_selection({"talon_mcp_selection": Overwrite([harness.entry.name])})
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("first")
        assert await harness.bind() is is_read
        await harness.invoke()
        assert harness.invocations[harness.entry.name] == int(is_read)


async def test_explicit_reselection_requires_a_new_model_binding() -> None:
    harness = BindingHarness({"read_only_hint": False})
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("first")
        assert not await harness.bind()
        await harness.select()
        assert await harness.bind()
    requires_approval = harness.middleware.guard_approval(config=True)["when"]
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        await harness.enter("second")
        assert not await harness.bind()
        await harness.select()
        assert not requires_approval(harness.request(harness.entry))
        blocked = await harness.invoke()
        assert isinstance(blocked, ToolMessage)
        assert blocked.status == "error"
        assert not harness.invocations
        assert await harness.bind()
        assert requires_approval(harness.request(harness.entry))
        assert not harness.invocations
        assert isinstance(await harness.invoke(), Command)
        assert harness.invocations[harness.entry.name] == 1


def test_eager_limit_does_not_install_deferred_middleware() -> None:
    harness = BindingHarness({"read_only_hint": False})
    assert deferred_mcp_middleware([harness.entry], enabled=True, eager_tool_limit=1) is None
    assert not harness.invocations


async def _adapter_schema(name: str, *, read: bool = False) -> BaseTool:
    descriptor = Tool(
        name=name,
        input_schema={"type": "object", "properties": {}},
        annotations=ToolAnnotations(read_only_hint=True, destructive_hint=False) if read else None,
    )
    client = cast("Client", SimpleNamespace(server_info=None))
    item = await as_langchain_tool(descriptor, client)
    assert ("mcp" in (item.metadata or {})) is read
    item.metadata = {**(item.metadata or {}), MCP_TOOL_METADATA_KEY: True}
    return item


def _compacted_checkpoint(name: str) -> _DeferredMCPState:
    state: _DeferredMCPState = {
        "messages": [AIMessage(content="Synthetic summary", id="summary")],
        "talon_mcp_operator_message": "original-operator-message",
        "talon_mcp_operator_turn": 1,
        "talon_mcp_selection": {name: 1},
    }
    return _checkpoint(state)


def _checkpoint(state: _DeferredMCPState) -> _DeferredMCPState:
    saver = InMemorySaver()
    checkpoint = empty_checkpoint()
    versions: dict[str, str | float] = dict.fromkeys(state, "1")
    checkpoint["channel_values"] = dict(state)
    checkpoint["channel_versions"] = versions
    config = saver.put(
        {"configurable": {"thread_id": "synthetic", "checkpoint_ns": ""}}, checkpoint, {}, versions
    )
    restored = saver.get(config)
    assert restored is not None
    return cast("_DeferredMCPState", restored["channel_values"])


async def _binding_after_catalog_rebuild(
    state: _DeferredMCPState, tools: list[BaseTool], *, source: str
) -> set[str]:
    middleware = deferred_mcp_middleware(tools, enabled=True)
    msg = HumanMessage(
        content="Synthetic input",
        id=str(uuid4()),
        additional_kwargs={"talon_history_source": source},
    )
    state["messages"] = [*state["messages"], msg]
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        if middleware is None:
            return {item.name for item in tools}
        channel = BinaryOperatorAggregate(dict, _merge_selections)
        channel.update([cast("dict[str, int]", state["talon_mcp_selection"])])
        runtime = Runtime()
        update = await middleware.abefore_agent(state, runtime)
        if update:
            turn = update["talon_mcp_operator_turn"]
            assert isinstance(turn, int)
            state["talon_mcp_operator_turn"] = turn
            message_id = update["talon_mcp_operator_message"]
            assert isinstance(message_id, str)
            state["talon_mcp_operator_message"] = message_id
            _apply_checkpoint_selection(channel, state, update)
        _apply_checkpoint_selection(channel, state, await middleware.abefore_model(state, runtime))
        request = ModelRequest(
            model=FakeMessagesListChatModel(responses=[]),
            messages=state["messages"],
            tools=[*tools],
            state=state,
        )
        return {
            item.name
            for item in middleware.bind_request(request).tools
            if isinstance(item, BaseTool)
        }


def _apply_checkpoint_selection(
    channel: BinaryOperatorAggregate[dict[str, int]],
    state: _DeferredMCPState,
    update: Mapping[str, object] | None,
) -> None:
    if update and "talon_mcp_selection" in update:
        channel.update([cast("dict[str, int]", update["talon_mcp_selection"])])
        state["talon_mcp_selection"] = channel.get()


@pytest.mark.parametrize("read", [False, True])
async def test_adapter_schema_after_catalog_rebuild(*, read: bool) -> None:
    initial = _compacted_checkpoint("target")
    assert "target" in await _binding_after_catalog_rebuild(
        _checkpoint(initial), [await _adapter_schema("target", read=True)], source="internal"
    )
    replacement = await _adapter_schema("target", read=read)
    for source in ("internal", "user"):
        resumed = _checkpoint(initial)
        visible = await _binding_after_catalog_rebuild(resumed, [replacement], source=source)
        assert ("target" in visible) is (read or source == "internal")
        assert resumed["talon_mcp_operator_turn"] == (2 if source == "user" else 1)


@pytest.mark.parametrize("keep_deferred_middleware", [False, True])
async def test_unannotated_schema_remove_and_readd_after_internal_refresh(
    *, keep_deferred_middleware: bool
) -> None:
    state = _compacted_checkpoint("target")
    target = await _adapter_schema("target")
    remaining = [await _adapter_schema("other")] if keep_deferred_middleware else []
    assert "target" in await _binding_after_catalog_rebuild(
        state, [target, *remaining], source="internal"
    )
    assert "target" not in await _binding_after_catalog_rebuild(state, remaining, source="internal")
    rebound = await _binding_after_catalog_rebuild(
        _checkpoint(state), [await _adapter_schema("target"), *remaining], source="internal"
    )
    assert ("target" in rebound) is (not keep_deferred_middleware)
