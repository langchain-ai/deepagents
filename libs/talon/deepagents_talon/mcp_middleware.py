"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
import json
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, NotRequired

from jsonschema.exceptions import ValidationError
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
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.types import Command, Overwrite
from mcp.shared.exceptions import MCPError
from referencing import Registry
from referencing.exceptions import Unresolvable

from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.human_in_the_loop import Action
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import AnyMessage, BaseMessage, ToolCall
    from langgraph.runtime import Runtime

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_IDLE_OPERATOR_TURNS = 3
_DISPATCH = "call_mcp_tool"
_DISPATCHED_CALLS = "talon_dispatched_mcp_calls"
_DISPATCH_METADATA_KEY = "_deepagents_talon_mcp_dispatch"
DEFERRED_MCP_INSTRUCTION = (
    "When MCP discovery is available, select exact tool names with select_mcp_tools, "
    "then pass a selected name and its arguments object to call_mcp_tool."
)


def _schema(tool: BaseTool) -> dict[str, object]:
    if isinstance(tool.args_schema, dict):
        return {"name": tool.name, "description": tool.description, "parameters": tool.args_schema}
    return convert_to_openai_tool(tool)["function"]


def _arguments(tool: BaseTool, arguments: dict[str, object]) -> dict[str, object]:
    schema = tool.args_schema
    normalized = _normalize_mcp_arguments(arguments, schema)
    if isinstance(schema, dict):
        validator_for(schema)(schema, registry=Registry()).validate(normalized)
    return normalized


def _original_calls(message: BaseMessage) -> dict[str, ToolCall]:
    return message.additional_kwargs.get(_DISPATCHED_CALLS, {})


def _is_dispatched(request: ToolCallRequest) -> bool:
    message = next(
        (
            message
            for message in reversed(request.state["messages"])
            if isinstance(message, AIMessage)
        ),
        None,
    )
    return message is not None and request.tool_call["id"] in _original_calls(message)


class DeferredMCPApprovalMiddleware(HumanInTheLoopMiddleware):
    """Keep reviewer edits of dispatched MCP calls on the reviewed target."""

    @property
    def name(self) -> str:
        return "HumanInTheLoopMiddleware"

    def _apply_edit(self, request: ToolCallRequest, executed: Action) -> ToolCallRequest:
        if executed["name"] != request.tool_call["name"] and _is_dispatched(request):
            msg = "An MCP dispatcher approval edit must keep the reviewed tool name."
            raise ValueError(msg)
        return super()._apply_edit(request, executed)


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
        self.targets: dict[str, BaseTool] = {}
        eligible = []
        for item in _ordinary_mcp_tools(tools):
            server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
            self.catalog.setdefault(server, []).append(item.name)
            self.targets[item.name] = item
            eligible.append((item, server))
        self.names = set(self.targets)
        self.tools = (
            [
                self._list_tool(),
                self._search_tool(eligible),
                self._select_tool(),
                self._dispatch_tool(),
            ]
            if eligible
            else []
        )

    def _visible_names(self) -> set[str] | frozenset[str]:
        turn = DEFERRED_MCP_TURN.get()
        return turn.available if turn is not None and turn.available is not None else self.names

    def _list_tool(self) -> BaseTool:
        @tool
        def list_mcp_tools() -> dict[str, list[str]]:
            """List MCP tool names by server. Select exact names before using call_mcp_tool."""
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
            """Find MCP tools by keyword (+term is required) for selection with select_mcp_tools."""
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
            """Select exact MCP tool names and return schemas for use with call_mcp_tool."""
            selected = runtime.state.get("talon_mcp_selection", {})
            visible = self._visible_names()
            results = {
                name: "unavailable"
                if name not in visible
                else "already selected"
                if name in selected
                else "selected"
                for name in dict.fromkeys(names)
            }
            schemas = [
                _schema(self.targets[name])
                for name, status in results.items()
                if status == "selected"
            ]
            return Command(
                update={
                    "talon_mcp_selection": {
                        name: runtime.state.get("talon_mcp_operator_turn", 0)
                        for name, result in results.items()
                        if result != "unavailable"
                    },
                    "messages": [
                        ToolMessage(
                            content=json.dumps({"status": results, "tools": schemas}),
                            tool_call_id=runtime.tool_call_id,
                        )
                    ],
                }
            )

        return select_mcp_tools

    def _dispatch_tool(self) -> BaseTool:
        @tool
        def call_mcp_tool(name: str, arguments: dict[str, object]) -> str:
            """Call a selected MCP tool by exact name and its JSON arguments object."""
            del name, arguments
            msg = "MCP dispatcher calls must be resolved before execution."
            raise RuntimeError(msg)

        call_mcp_tool.metadata = {_DISPATCH_METADATA_KEY: True}
        return call_mcp_tool

    def _resolve_dispatch(self, call: ToolCall) -> ToolCall:
        name = call["args"].get("name")
        turn = DEFERRED_MCP_TURN.get()
        if not isinstance(name, str) or turn is None or name not in turn.active:
            msg = f"Select {name} with select_mcp_tools before calling it."
            raise ValueError(msg)
        args = call["args"].get("arguments")
        if not isinstance(args, dict):
            msg = "MCP tool arguments must be a JSON object."
            raise TypeError(msg)
        return {**call, "name": name, "args": _arguments(self.targets[name], args)}

    def _resolve_message(self, message: BaseMessage) -> BaseMessage:
        if not isinstance(message, AIMessage):
            return message
        originals: dict[str, ToolCall] = {}
        calls = []
        ids = Counter(call["id"] for call in message.tool_calls)
        for call in message.tool_calls:
            call_id = call["id"]
            if call["name"] == _DISPATCH and call_id and ids[call_id] == 1:
                try:
                    resolved = self._resolve_dispatch(call)
                except TypeError, Unresolvable, ValueError, ValidationError:
                    pass
                else:
                    originals[call_id] = call
                    calls.append(resolved)
                    continue
            calls.append(call)
        if not originals:
            return message
        return message.model_copy(
            update={
                "tool_calls": calls,
                "additional_kwargs": {**message.additional_kwargs, _DISPATCHED_CALLS: originals},
            }
        )

    @staticmethod
    def _model_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
        restored = []
        dispatched = set()
        for original in messages:
            message = original
            if isinstance(message, AIMessage) and (originals := _original_calls(message)):
                dispatched.update(originals)
                metadata = message.additional_kwargs.copy()
                del metadata[_DISPATCHED_CALLS]
                message = message.model_copy(
                    update={
                        "tool_calls": [
                            originals.get(call["id"] or "", call) for call in message.tool_calls
                        ],
                        "additional_kwargs": metadata,
                    }
                )
            if isinstance(message, ToolMessage) and message.tool_call_id in dispatched:
                message = message.model_copy(update={"name": _DISPATCH})
                dispatched.discard(message.tool_call_id)
            restored.append(message)
        return restored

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

    def is_pending(self, name: str) -> bool:
        """Check whether a deferred tool was unselected or hidden at dispatch."""
        turn = DEFERRED_MCP_TURN.get()
        return name in self.names and (turn is None or name not in turn.active)

    def guard_approval(self, *, config: bool | InterruptOnConfig) -> InterruptOnConfig:
        """Keep the existing approval predicate for tools actually bound to the model."""
        policy: InterruptOnConfig = (
            config.copy()
            if isinstance(config, dict)
            else {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
        )
        when = policy.get("when")

        def required(request: ToolCallRequest) -> bool:
            return not self.is_pending(request.tool_call["name"]) and (
                when is None or when(request)
            )

        policy["when"] = required
        return policy

    def bind_request(self, request: ModelRequest, *, record: bool = True) -> ModelRequest:
        """Filter deferred schemas, recording the model binding only on dispatch."""
        tools = []
        deferred = {}
        for item in request.tools:
            if isinstance(item, BaseTool) and item.name in self.names:
                deferred[item.name] = item
            else:
                tools.append(item)
        if record and (turn := DEFERRED_MCP_TURN.get()) is not None:
            selected = request.state.get("talon_mcp_selection", {})
            turn.available = frozenset(deferred)
            turn.active = frozenset(name for name in selected if name in deferred)
        if not deferred:
            tools = [item for item in tools if item not in self.tools]
        return request.override(tools=tools, messages=self._model_messages(request.messages))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        # Resolve calls before the graph runs approval and hook middleware.
        response = await handler(self.bind_request(request))
        return replace(response, result=[self._resolve_message(msg) for msg in response.result])

    def _dispatch_error(self, call: ToolCall) -> str | None:
        name = call["name"]
        if name == _DISPATCH:
            try:
                self._resolve_dispatch(call)
            except ValidationError as exc:
                return exc.message
            except (TypeError, Unresolvable, ValueError) as exc:
                return str(exc)
            return "MCP dispatcher calls must be resolved before execution."
        if self.is_pending(name):
            return f"Select {name} with select_mcp_tools before calling it."
        return None

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        name = request.tool_call["name"]
        call_id = request.tool_call["id"]
        if error := self._dispatch_error(request.tool_call):
            return ToolMessage(content=error, name=name, tool_call_id=call_id, status="error")
        if name in self.names and _is_dispatched(request):
            try:
                args = _arguments(self.targets[name], request.tool_call["args"])
            except (Unresolvable, ValidationError) as exc:
                error = exc.message if isinstance(exc, ValidationError) else str(exc)
                return ToolMessage(content=error, name=name, tool_call_id=call_id, status="error")
            request = request.override(tool_call={**request.tool_call, "args": args})
        result = await handler(request)
        if name not in self.names or not isinstance(result, ToolMessage):
            return result
        return Command(
            update={
                "talon_mcp_selection": {name: request.state.get("talon_mcp_operator_turn", 0)},
                "messages": [result],
            }
        )


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    if not request.model.use_responses_api:
        return request
    tools = []
    for item in request.tools:
        metadata = (item.metadata or {}) if isinstance(item, BaseTool) else {}
        if metadata.get(MCP_TOOL_METADATA_KEY) or metadata.get(_DISPATCH_METADATA_KEY):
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
