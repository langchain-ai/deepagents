"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
import json
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, NotRequired

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain.tools import ToolRuntime  # noqa: TC002  # tool schemas inspect injected annotations
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.types import Command, Overwrite
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel
from referencing import Registry
from referencing.exceptions import Unresolvable

from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import AnyMessage, ToolCall
    from langgraph.runtime import Runtime

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_IDLE_OPERATOR_TURNS = 3
_DISPATCH = "call_mcp_tool"
_DISPATCHED = "talon_dispatched_mcp"


def _ordinary_mcp_tools(tools: Iterable[object]) -> list[BaseTool]:
    return [
        item
        for item in tools
        if isinstance(item, BaseTool)
        and (metadata := item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
    ]


def _eligible_for_read_carryover(tool: BaseTool) -> bool:
    annotations = tool.metadata or {}
    for key in ("mcp", "tool", "annotations"):
        annotations = annotations.get(key)
        if not isinstance(annotations, dict):
            return False
    return (
        annotations.get("read_only_hint") is True
        and annotations.get("destructive_hint", False) is False
        and all(
            isinstance(annotations.get(key, False), bool)
            for key in ("idempotent_hint", "open_world_hint")
        )
    )


def deferred_mcp_middleware(
    tools: Iterable[object],
    *,
    enabled: bool,
    eager_tool_limit: int = 0,
) -> DeferredMCPMiddleware | None:
    """Install local discovery only when the eligible catalog exceeds the eager limit."""
    if not enabled:
        return None
    tools = list(tools)
    if len(_ordinary_mcp_tools(tools)) <= eager_tool_limit:
        return None
    return DeferredMCPMiddleware(tools)


def _merge_selections(current: dict[str, int] | list[str], added: dict[str, int]) -> dict[str, int]:
    merged = dict.fromkeys(current, 0) if isinstance(current, list) else current.copy()
    for name, turn in added.items():
        merged[name] = max(merged.get(name, turn), turn)
    return merged


class _DeferredMCPState(AgentState):
    talon_mcp_selection: NotRequired[
        Annotated[dict[str, int] | list[str], PrivateStateAttr, _merge_selections]
    ]
    talon_mcp_operator_turn: NotRequired[Annotated[int, PrivateStateAttr]]
    talon_mcp_operator_message: NotRequired[Annotated[str, PrivateStateAttr]]


@dataclass
class DeferredMCPTurn:
    """Hold the MCP names allowed by the last model request."""

    available: frozenset[str] | None = None


DEFERRED_MCP_TURN: ContextVar[DeferredMCPTurn | None] = ContextVar(
    "talon_deferred_mcp_turn", default=None
)


class DeferredMCPMiddleware(AgentMiddleware[_DeferredMCPState]):
    """Discover and select ordinary MCP tools without binding their schemas upfront."""

    state_schema = _DeferredMCPState

    def __init__(self, tools: Iterable[object]) -> None:
        super().__init__()
        self.catalog: dict[str, list[str]] = {}
        self.names: set[str] = set()
        self._read_carryover: set[str] = set()
        self._entries: dict[str, BaseTool] = {}
        eligible = []
        for item in _ordinary_mcp_tools(tools):
            server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
            self.catalog.setdefault(server, []).append(item.name)
            self.names.add(item.name)
            self._entries[item.name] = item
            if _eligible_for_read_carryover(item):
                self._read_carryover.add(item.name)
            eligible.append((item, server))
        self.tools = (
            [self._list_tool(), self._search_tool(eligible), self._select_tool(), self._call_tool()]
            if eligible
            else []
        )

    def _visible_names(self) -> set[str] | frozenset[str]:
        turn = DEFERRED_MCP_TURN.get()
        return turn.available if turn is not None and turn.available is not None else self.names

    def _list_tool(self) -> BaseTool:
        @tool
        def list_mcp_tools() -> dict[str, list[str]]:
            """List exact MCP tool names by server. Use select_mcp_tools before calling them."""
            visible = self._visible_names()
            return {
                server: matches
                for server, names in self.catalog.items()
                if (matches := [name for name in names if name in visible])
            }

        return list_mcp_tools

    def _search_tool(self, eligible: list[tuple[BaseTool, str]]) -> BaseTool:
        index = MCPKeywordIndex(eligible)

        @tool
        def search_mcp_tools(query: str, limit: int = 5) -> list[dict[str, str]]:
            """Find MCP tools by keyword (+term is required), then use select_mcp_tools."""
            visible = self._visible_names()
            if visible == self.names:
                return index.search(query, limit)
            return MCPKeywordIndex(
                [(item, server) for item, server in eligible if item.name in visible]
            ).search(query, limit)

        return search_mcp_tools

    def _select_tool(self) -> BaseTool:
        @tool
        async def select_mcp_tools(names: list[str], runtime: ToolRuntime) -> Command:
            """Select exact MCP names from search or listing and get their input schemas."""
            visible = self._visible_names()
            chosen = dict.fromkeys(name for name in names if name in visible)
            results = {
                name: self._describe(name) if name in chosen else {"status": "unavailable"}
                for name in dict.fromkeys(names)
            }
            return Command(
                update={
                    "talon_mcp_selection": dict.fromkeys(
                        chosen, runtime.state.get("talon_mcp_operator_turn", 0)
                    ),
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"call_with": _DISPATCH, "tools": results}),
                            tool_call_id=runtime.tool_call_id,
                        )
                    ],
                }
            )

        return select_mcp_tools

    def _describe(self, name: str) -> dict[str, object]:
        entry = self._entries[name]
        return {"description": entry.description, "input_schema": _input_schema(entry)}

    @staticmethod
    def _call_tool() -> BaseTool:
        @tool
        def call_mcp_tool(name: str, arguments: dict[str, object]) -> str:
            """Call a selected MCP tool by exact name.

            Select it with select_mcp_tools first and pass an arguments object
            matching the returned input schema.
            """
            del name, arguments
            return "Select the MCP tool with select_mcp_tools, then call it in a later model step."

        return call_mcp_tool

    async def abefore_agent(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, int | str | Overwrite] | None:
        del runtime
        message = next(
            (item for item in reversed(state["messages"]) if isinstance(item, HumanMessage)), None
        )
        if (
            message is None
            or message.additional_kwargs.get("talon_history_source") != "user"
            or message.id is None
            or message.id == state.get("talon_mcp_operator_message")
        ):
            return None
        turn = state.get("talon_mcp_operator_turn", 0) + 1
        selected = state.get("talon_mcp_selection", {})
        ages = dict.fromkeys(selected, turn) if isinstance(selected, list) else selected
        retained = {
            name: last_used for name, last_used in ages.items() if name in self._read_carryover
        }
        update: dict[str, int | str | Overwrite] = {
            "talon_mcp_operator_turn": turn,
            "talon_mcp_operator_message": message.id,
        }
        if retained != selected:
            update["talon_mcp_selection"] = Overwrite(retained)
        return update

    async def abefore_model(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, Overwrite] | None:
        del runtime
        selected = state.get("talon_mcp_selection", {})
        turn = state.get("talon_mcp_operator_turn", 0)
        ages = dict.fromkeys(selected, turn) if isinstance(selected, list) else selected
        eligible = {
            name: last_used
            for name, last_used in ages.items()
            if name in self.names and turn - last_used < _IDLE_OPERATOR_TURNS
        }
        return {"talon_mcp_selection": Overwrite(eligible)} if eligible != selected else None

    def _dispatch_error(self, call: ToolCall, state: AgentState) -> str | None:
        args = call["args"]
        name, arguments = args.get("name"), args.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return "Provide an exact MCP tool name and an arguments object."
        if not self._can_dispatch(name, state):
            return (
                f"MCP tool {name!r} is not selected or is unavailable. "
                "Use select_mcp_tools to select it again."
            )
        return _argument_error(self._entries[name], arguments)

    def _can_dispatch(self, name: str, state: AgentState) -> bool:
        turn = DEFERRED_MCP_TURN.get()
        return (
            turn is not None
            and turn.available is not None
            and name in turn.available
            and name in state.get("talon_mcp_selection", {})
        )

    async def aafter_model(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, object] | None:
        """Route selected calls under their real names before hooks and approval run."""
        del runtime
        message = next(
            (msg for msg in reversed(state["messages"]) if isinstance(msg, AIMessage)), None
        )
        if message is None or not message.tool_calls:
            return None
        ids = Counter(call.get("id") for call in message.tool_calls)
        routed = {
            call_id: call["args"]["name"]
            for call in message.tool_calls
            if call["name"] == _DISPATCH
            and (call_id := call.get("id"))
            and ids[call_id] == 1
            and self._dispatch_error(call, state) is None
        }
        extras = message.additional_kwargs.copy()
        if not routed and _DISPATCHED not in extras:
            return None
        extras[_DISPATCHED] = routed
        calls = [
            {**call, "name": routed[call_id], "args": call["args"]["arguments"]}
            if (call_id := call.get("id")) in routed
            else call
            for call in message.tool_calls
        ]
        return {
            "messages": [
                message.model_copy(update={"tool_calls": calls, "additional_kwargs": extras})
            ]
        }

    def is_pending(self, name: str, request: ToolCallRequest) -> bool:
        """Reject deferred names that did not come through the selected dispatcher."""
        if name not in self.names:
            return False
        message = next(
            (msg for msg in reversed(request.state["messages"]) if isinstance(msg, AIMessage)), None
        )
        return (
            message is None
            or message.additional_kwargs.get(_DISPATCHED, {}).get(request.tool_call["id"]) != name
            or not self._can_dispatch(name, request.state)
        )

    def guard_approval(self, *, config: bool | InterruptOnConfig) -> InterruptOnConfig:
        """Keep the target's existing approval predicate for routed calls."""
        policy: InterruptOnConfig = (
            config.copy()
            if isinstance(config, dict)
            else {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
        )
        when = policy.get("when")

        def required(request: ToolCallRequest) -> bool:
            return not self.is_pending(request.tool_call["name"], request) and (
                when is None or when(request)
            )

        policy["when"] = required
        return policy

    def bind_request(self, request: ModelRequest, *, record: bool = True) -> ModelRequest:
        """Hide real MCP tool schemas without varying definitions by selection."""
        visible = frozenset(
            item.name
            for item in request.tools
            if isinstance(item, BaseTool) and item.name in self.names
        )
        if record and (turn := DEFERRED_MCP_TURN.get()) is not None:
            turn.available = visible
        tools = [
            item
            for item in request.tools
            if not isinstance(item, BaseTool) or item.name not in visible
        ]
        if not visible:
            tools = [item for item in tools if item not in self.tools]
        return request.override(tools=tools, messages=_restore_dispatch_history(request.messages))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self.bind_request(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        call = request.tool_call
        name = call["name"]
        if name == _DISPATCH:
            error = (
                self._dispatch_error(call, request.state)
                or "Call the selected MCP tool in a new model step, after selection finishes."
            )
        elif self.is_pending(name, request):
            error = f"Select {name} with select_mcp_tools before invoking it via {_DISPATCH}."
        elif name in self.names:
            error = _argument_error(self._entries[name], call["args"])
        else:
            return await handler(request)
        if error:
            return ToolMessage(content=error, name=name, tool_call_id=call["id"], status="error")
        result = await handler(request)
        if not isinstance(result, ToolMessage):
            return result
        return Command(
            update={
                "talon_mcp_selection": {name: request.state.get("talon_mcp_operator_turn", 0)},
                "messages": [result],
            }
        )


def _input_schema(entry: BaseTool) -> dict[str, object]:
    schema = entry.tool_call_schema
    if isinstance(schema, dict):
        return schema
    if issubclass(schema, BaseModel):
        return schema.model_json_schema()
    return schema.schema()


def _argument_error(entry: BaseTool, arguments: dict[str, object]) -> str | None:
    schema = _input_schema(entry)
    try:
        validator = validator_for(schema)(schema, registry=Registry())
        error = next(
            iter(validator.iter_errors(_normalize_mcp_arguments(arguments, entry.args_schema))),
            None,
        )
    except SchemaError, Unresolvable:
        return (
            f"Cannot validate arguments for {entry.name!r}: "
            "the MCP input schema is invalid or has an unresolved reference."
        )
    if error is not None:
        return f"Invalid arguments for {entry.name!r} at {error.json_path}: {error.message}"
    return None


def _restore_dispatch_history(messages: list[AnyMessage]) -> list[AnyMessage]:
    restored = []
    routed = {}
    for original in messages:
        message = original
        if isinstance(message, AIMessage):
            extras = message.additional_kwargs.copy()
            routed = extras.pop(_DISPATCHED, {})
            if routed:
                calls = [
                    {
                        **call,
                        "name": _DISPATCH,
                        "args": {"name": call["name"], "arguments": call["args"]},
                    }
                    if call.get("id") in routed
                    else call
                    for call in message.tool_calls
                ]
                message = message.model_copy(
                    update={"tool_calls": calls, "additional_kwargs": extras}
                )
        elif isinstance(message, ToolMessage) and message.tool_call_id in routed:
            message = message.model_copy(update={"name": _DISPATCH})
        restored.append(message)
    return restored


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    if not request.model.use_responses_api:
        return request
    tools = []
    for item in request.tools:
        if isinstance(item, BaseTool) and (
            item.name == _DISPATCH or (item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        ):
            tools.append(convert_to_openai_tool(item, strict=False))
        else:
            tools.append(item)
    return request.override(tools=tools)


def _decode_text_attachment(block: str | dict[str, object]) -> str | dict[str, object]:
    if (
        not isinstance(block, dict)
        or block.get("type") != "file"
        or block.get("mime_type") != "application/octet-stream"
    ):
        return block
    payload = block.get("base64", block.get("data"))
    if not isinstance(payload, str) or len(payload) > 4 * ((MAX_TEXT_DOCUMENT_BYTES + 2) // 3):
        return block
    try:
        decoded = base64.b64decode(payload, validate=True)
        if len(decoded) > MAX_TEXT_DOCUMENT_BYTES:
            return block
        text = decoded.decode("utf-8")
    except ValueError:
        return block
    if any(char < " " and char not in "\t\r\n" for char in text):
        return block
    return {"type": "text", "text": text}


class TalonMCPMiddleware(AgentMiddleware):
    """Bind MCP schemas and authorize remote tool calls."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    name = "TalonMCPMiddleware"

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(_preserve_mcp_schemas(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_preserve_mcp_schemas(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        tool = request.tool
        if tool is None or not (tool.metadata or {}).get(MCP_TOOL_METADATA_KEY):
            return await handler(request)

        arguments = _normalize_mcp_arguments(
            request.tool_call.get("args") or {},
            tool.args_schema,
        )
        request = request.override(tool_call={**request.tool_call, "args": arguments})
        try:
            result = await _run_authorized(
                request.tool_call["id"],
                lambda: handler(request),
            )
        except MCPError as exc:
            return ToolMessage(
                content=f"MCP protocol error {exc.code}: {exc.message}",
                name=request.tool_call["name"],
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        if isinstance(result.content, list):
            return result.model_copy(
                update={"content": [_decode_text_attachment(block) for block in result.content]}
            )
        return result


def talon_mcp_middleware() -> AgentMiddleware:
    """Preserve MCP schemas and bind authorization state to MCP tool calls."""
    return TalonMCPMiddleware()


__all__ = ["MCP_TOOL_METADATA_KEY", "talon_mcp_middleware"]
