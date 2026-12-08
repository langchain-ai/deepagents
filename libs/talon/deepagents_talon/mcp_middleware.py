"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, NotRequired, cast

from jsonschema.exceptions import SchemaError, ValidationError
from jsonschema.validators import validator_for
from langchain.agents.middleware import HumanInTheLoopMiddleware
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
from langchain_core.utils.function_calling import convert_to_json_schema, convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.types import Command, Overwrite
from mcp.shared.exceptions import MCPError
from referencing import Registry
from referencing.exceptions import Unresolvable

from deepagents_code.hooks.server_middleware import ServerHooksMiddleware
from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable
    from pathlib import Path

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import ToolCall
    from langgraph.runtime import Runtime

    from deepagents_code.hooks.server_middleware import ServerHooksState

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_IDLE_OPERATOR_TURNS = 3
_DISPATCH = "call_mcp_tool"


def _ordinary_mcp_tools(tools: Iterable[object]) -> list[BaseTool]:
    return [
        item
        for item in tools
        if isinstance(item, BaseTool)
        and (metadata := item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
    ]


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
    """Hold the last model binding for one invocation."""

    active: frozenset[str] = frozenset()
    available: dict[str, BaseTool] | None = None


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
        eligible = []
        for item in _ordinary_mcp_tools(tools):
            server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
            self.catalog.setdefault(server, []).append(item.name)
            self.names.add(item.name)
            eligible.append((item, server))
        self.tools = (
            [self._list_tool(), self._search_tool(eligible), self._select_tool(), _dispatcher]
            if eligible
            else []
        )

    def _visible_names(self) -> set[str] | frozenset[str]:
        turn = DEFERRED_MCP_TURN.get()
        return (
            set(turn.available) if turn is not None and turn.available is not None else self.names
        )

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
            """Select exact MCP tool names and get their schemas for call_mcp_tool."""
            selected = runtime.state.get("talon_mcp_selection", {})
            visible = self._visible_names()
            statuses = {
                name: "unavailable"
                if name not in visible
                else "already selected"
                if name in selected
                else "selected"
                for name in dict.fromkeys(names)
            }
            turn = DEFERRED_MCP_TURN.get()
            available = turn.available if turn and turn.available is not None else {}
            results = {
                name: _schema_details(available[name], status=status)
                if status != "unavailable" and name in available
                else status
                for name, status in statuses.items()
            }
            return Command(
                update={
                    "talon_mcp_selection": {
                        name: runtime.state.get("talon_mcp_operator_turn", 0)
                        for name, status in statuses.items()
                        if status != "unavailable"
                    },
                    "messages": [
                        ToolMessage(content=json.dumps(results), tool_call_id=runtime.tool_call_id)
                    ],
                }
            )

        return select_mcp_tools

    async def abefore_agent(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, int | str] | None:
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
        return {
            "talon_mcp_operator_turn": state.get("talon_mcp_operator_turn", 0) + 1,
            "talon_mcp_operator_message": message.id,
        }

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

    def resolve(self, call: ToolCall) -> tuple[BaseTool, ToolCall] | str:
        """Resolve a dispatcher call or reviewer edit against the last model request."""
        if call["name"] == _DISPATCH:
            name = call["args"].get("name")
            args = call["args"].get("arguments")
            if not isinstance(name, str) or not isinstance(args, dict):
                return "Provide an MCP tool name and an arguments object."
            call = {**call, "name": name, "args": args}
        turn = DEFERRED_MCP_TURN.get()
        name = call["name"]
        target = (turn.available or {}).get(name) if turn and name in turn.active else None
        if target is None:
            return f"Select {name} with select_mcp_tools before calling it."
        normalized = _normalize_mcp_arguments(call["args"], target.args_schema)
        if error := _argument_error(target, normalized):
            return error
        return target, {**call, "args": normalized}

    def project(self, state: AgentState) -> tuple[AgentState, dict[int, ToolCall]]:
        """Expose effective MCP calls to policy middleware without changing history."""
        messages = state["messages"]
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(message := messages[index], AIMessage):
                break
        else:
            return state, {}
        originals = {}
        calls = list(message.tool_calls)
        for position, call in enumerate(calls):
            if call["name"] == _DISPATCH:
                resolved = self.resolve(call)
                if not isinstance(resolved, str):
                    originals[position] = call
                    calls[position] = resolved[1]
            elif call["name"] in self.names:
                originals[position] = call
                calls[position] = {**call, "name": _DISPATCH, "args": {}}
        if not originals:
            return state, {}
        projected = message.model_copy(update={"tool_calls": calls})
        return {
            **state,
            "messages": [*messages[:index], projected, *messages[index + 1 :]],
        }, originals

    def _bind(self, request: ModelRequest) -> ModelRequest:
        tools = []
        deferred = {}
        for item in request.tools:
            if isinstance(item, BaseTool) and item.name in self.names:
                deferred[item.name] = item
            else:
                tools.append(item)
        if (turn := DEFERRED_MCP_TURN.get()) is not None:
            turn.available = deferred
            selected = request.state.get("talon_mcp_selection", {})
            turn.active = (
                frozenset(name for name in selected if name in deferred)
                if _dispatcher in tools
                else frozenset()
            )
        if not deferred:
            tools = [item for item in tools if item not in self.tools]
        return request.override(tools=tools)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._bind(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        name = request.tool_call["name"]
        result = await handler(request)
        if name not in self.names or not isinstance(result, ToolMessage):
            return result
        return Command(
            update={
                "talon_mcp_selection": {name: request.state.get("talon_mcp_operator_turn", 0)},
                "messages": [result],
            }
        )


@tool("call_mcp_tool")
def _dispatcher(name: str, arguments: dict[str, object]) -> str:
    """Call a selected MCP tool with its exact name and an arguments object matching its schema."""
    del arguments
    msg = f"MCP dispatcher is unavailable for {name!r}."
    raise RuntimeError(msg)


def _schema_details(target: BaseTool, *, status: str) -> dict[str, object]:
    return {
        "status": status,
        "name": target.name,
        "description": target.description,
        "input_schema": _input_schema(target),
    }


def _input_schema(target: BaseTool) -> dict[str, object]:
    schema = target.tool_call_schema
    return schema if isinstance(schema, dict) else convert_to_json_schema(target)


def _argument_error(target: BaseTool, arguments: dict[str, object]) -> str | None:
    schema = _input_schema(target)
    try:
        validator_for(schema)(schema, registry=Registry()).validate(arguments)
    except SchemaError, Unresolvable:
        return f"Cannot validate the input schema for {target.name}."
    except ValidationError as exc:
        return f"Invalid arguments for {target.name} at {exc.json_path}: {exc.validator}."
    return None


def _restore_calls(messages: list[object], originals: dict[int, ToolCall]) -> None:
    if originals and isinstance(message := messages[0], AIMessage):
        calls = [originals.get(index, call) for index, call in enumerate(message.tool_calls)]
        messages[0] = message.model_copy(update={"tool_calls": calls})


class DeferredMCPApprovalMiddleware(HumanInTheLoopMiddleware):
    """Apply batched approval and execution to the effective deferred MCP call."""

    name = "HumanInTheLoopMiddleware"

    def __init__(
        self, deferred: DeferredMCPMiddleware, *, interrupt_on: dict[str, bool | InterruptOnConfig]
    ) -> None:
        super().__init__(
            interrupt_on={
                name: policy
                for name, policy in interrupt_on.items()
                if name not in {item.name for item in deferred.tools}
            }
        )
        self.deferred = deferred

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, object] | None:
        """Review underlying calls while preserving the model's dispatcher messages."""
        projected, originals = self.deferred.project(state)
        result = super().after_model(projected, runtime)
        if result and (messages := result.get("messages")):
            _restore_calls(messages, originals)
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Route only valid dispatcher calls to the underlying tool and its middleware."""
        call = request.tool_call
        dispatched = call["name"] == _DISPATCH
        if dispatched:
            resolved = self.deferred.resolve(call)
            if isinstance(resolved, str):
                return _dispatch_error(call, resolved)
            target, effective_call = resolved
            request = request.override(tool_call=effective_call, tool=target)
        elif call["name"] in self.deferred.names:
            return _dispatch_error(
                call, "Use select_mcp_tools and call_mcp_tool for deferred tools."
            )
        return await super().awrap_tool_call(request, self._execute(handler, dispatched=dispatched))

    def _execute(
        self,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
        *,
        dispatched: bool,
    ) -> Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]]:
        async def execute(request: ToolCallRequest) -> ToolMessage | Command:
            call = request.tool_call
            if call["name"] in self.deferred.names:
                resolved = self.deferred.resolve(call)
                if isinstance(resolved, str):
                    return _dispatch_error(call, resolved)
                target, effective_call = resolved
                return await handler(request.override(tool_call=effective_call, tool=target))
            if dispatched or call["name"] == _DISPATCH:
                return _dispatch_error(call, "An MCP approval edit must name a selected MCP tool.")
            return await handler(request)

        return execute


def _dispatch_error(call: ToolCall, message: str) -> ToolMessage:
    return ToolMessage(content=message, name=call["name"], tool_call_id=call["id"], status="error")


class DeferredMCPHooksMiddleware(ServerHooksMiddleware):
    """Present deferred MCP calls to the existing hook lifecycle."""

    name = "ServerHooksMiddleware"

    def __init__(
        self,
        deferred: DeferredMCPMiddleware,
        *,
        cwd: Path,
        mcp_tools: list[BaseTool],
        emit_stop: bool = True,
    ) -> None:
        super().__init__(cwd=cwd, mcp_tools=mcp_tools, emit_stop=emit_stop)
        self.deferred = deferred

    def _after_model(self, state: ServerHooksState, runtime: Runtime) -> dict[str, object]:
        projected, originals = self.deferred.project(state)
        result = super()._after_model(cast("ServerHooksState", projected), runtime)
        if messages := result.get("messages"):
            _restore_calls(messages, originals)
        return result

    def _before_model(self, state: ServerHooksState, runtime: Runtime) -> dict[str, object] | None:
        projected, _ = self.deferred.project(state)
        return super()._before_model(cast("ServerHooksState", projected), runtime)


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    if not request.model.use_responses_api and _dispatcher not in request.tools:
        return request
    tools = []
    for item in request.tools:
        preserve = (
            request.model.use_responses_api
            and isinstance(item, BaseTool)
            and (item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        )
        if item is _dispatcher or preserve:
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
