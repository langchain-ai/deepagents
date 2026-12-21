"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jsonschema.validators import validator_for
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from mcp.shared.exceptions import MCPError
from pydantic import BaseModel
from referencing import Registry

from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import AnyMessage, ToolCall
    from langgraph.runtime import Runtime
    from langgraph.types import Command

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_DISPATCH = "call_mcp_tool"
_DISPATCHED = "talon_dispatched_mcp"


def deferred_mcp_middleware(
    tools: Iterable[object],
    *,
    enabled: bool,
    eager_tool_limit: int = 0,
    server_statuses: Callable[[], tuple[dict[str, object], ...]] | None = None,
) -> DeferredMCPMiddleware | None:
    """Use the dispatcher for MCP tools unless eager binding is explicitly configured."""
    if not enabled:
        return None
    entries = [
        item
        for item in tools
        if isinstance(item, BaseTool) and (item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
    ]
    defer = len(entries) > eager_tool_limit
    if not defer and not (server_statuses and server_statuses()):
        return None
    return DeferredMCPMiddleware(entries, server_statuses=server_statuses, defer=defer)


@dataclass
class DeferredMCPTurn:
    """Hold the MCP names allowed by the last model request."""

    available: frozenset[str] = frozenset()


DEFERRED_MCP_TURN: ContextVar[DeferredMCPTurn | None] = ContextVar(
    "talon_deferred_mcp_turn", default=None
)


class DeferredMCPMiddleware(AgentMiddleware):
    """Expose a stable MCP interface and route calls before hooks and approval."""

    def __init__(
        self,
        tools: Iterable[BaseTool],
        *,
        server_statuses: Callable[[], tuple[dict[str, object], ...]] | None = None,
        defer: bool = True,
    ) -> None:
        super().__init__()
        self._server_statuses = server_statuses
        self.catalog: dict[str, list[str]] = {}
        self._entries = {item.name: item for item in tools}
        self.names = frozenset(self._entries) if defer else frozenset()
        eligible = []
        for item in self._entries.values():
            server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
            self.catalog.setdefault(server, []).append(item.name)
            eligible.append((item, server))
        self._listing = self._list_tool(eligible)
        self.tools = [self._listing]
        if self.names:
            self.tools.extend([self._describe_tool(), self._call_tool()])

    def _unavailable_servers(self) -> list[dict[str, str]]:
        statuses = self._server_statuses() if self._server_statuses else ()
        return [
            {key: str(status[key]) for key in ("server_name", "status", "reason")}
            for status in statuses
            if status["status"] != "ok"
        ]

    def _visible_names(self) -> frozenset[str]:
        turn = DEFERRED_MCP_TURN.get()
        return turn.available if turn else frozenset()

    def _list_tool(self, eligible: list[tuple[BaseTool, str]]) -> BaseTool:
        index = MCPKeywordIndex(eligible)

        @tool
        def list_mcp_tools(
            query: str | None = None, limit: int = 5
        ) -> dict[str, object] | list[dict[str, str]]:
            """List MCP tools by server or search by keyword, including unavailable server notices.

            Prefix required keywords with +. The limit applies only to tool matches.
            """
            visible = self._visible_names()
            unavailable = self._unavailable_servers()
            if query is not None:
                scoped = (
                    index
                    if visible == self._entries.keys()
                    else MCPKeywordIndex(
                        [(item, server) for item, server in eligible if item.name in visible]
                    )
                )
                matches = scoped.search(query, limit)
                terms = {word.removeprefix("+").casefold() for word in query.split()}
                notices = [
                    {"type": "unavailable_server", **status}
                    for status in unavailable
                    if not matches or status["server_name"].casefold() in terms
                ]
                return [*matches, *notices]
            catalog = {
                server: matches
                for server, names in self.catalog.items()
                if (matches := [name for name in names if name in visible])
            }
            if unavailable:
                return {"tools_by_server": catalog, "unavailable_servers": unavailable}
            return dict(catalog)

        return list_mcp_tools

    def _describe_tool(self) -> BaseTool:
        @tool
        def describe_mcp_tools(names: list[str]) -> dict[str, object]:
            """Get descriptions and input schemas for exact MCP tool names."""
            visible = self._visible_names()
            return {
                "tools": {
                    name: self._describe(name) if name in visible else {"status": "unavailable"}
                    for name in dict.fromkeys(names)
                }
            }

        return describe_mcp_tools

    def _describe(self, name: str) -> dict[str, object]:
        entry = self._entries[name]
        return {"description": entry.description, "input_schema": _input_schema(entry)}

    @staticmethod
    def _call_tool() -> BaseTool:
        @tool
        def call_mcp_tool(name: str, arguments: dict[str, object]) -> str:
            """Call an MCP tool by exact name with an arguments object.

            Use list_mcp_tools to find names and describe_mcp_tools if you need the schema.
            """
            del name, arguments
            return "MCP dispatch is unavailable."

        return call_mcp_tool

    def _dispatch_error(self, call: ToolCall) -> str | None:
        args = call["args"]
        name, arguments = args.get("name"), args.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return "Provide an exact MCP tool name and an arguments object."
        if name not in self.names or name not in self._visible_names():
            return f"MCP tool {name!r} is unavailable. Use list_mcp_tools to find available tools."
        return _argument_error(self._entries[name], arguments)

    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict[str, object] | None:
        """Route valid calls under their real names before hooks and approval run."""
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
            and self._dispatch_error(call) is None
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

    def _is_unrouted(self, name: str, request: ToolCallRequest) -> bool:
        """Identify MCP calls that did not come through the dispatcher."""
        if name not in self.names:
            return False
        message = next(
            (msg for msg in reversed(request.state["messages"]) if isinstance(msg, AIMessage)), None
        )
        return (
            message is None
            or message.additional_kwargs.get(_DISPATCHED, {}).get(request.tool_call["id"]) != name
            or name not in self._visible_names()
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
            return not self._is_unrouted(request.tool_call["name"], request) and (
                when is None or when(request)
            )

        policy["when"] = required
        return policy

    def bind_request(self, request: ModelRequest, *, record: bool = True) -> ModelRequest:
        """Bind only the MCP interface and remember the visible targets for this request."""
        visible = frozenset(
            item.name
            for item in request.tools
            if isinstance(item, BaseTool) and item.name in self._entries
        )
        if record and (turn := DEFERRED_MCP_TURN.get()) is not None:
            turn.available = visible
        tools = [
            item
            for item in request.tools
            if not isinstance(item, BaseTool) or item.name not in self.names
        ]
        if not self.names or not visible:
            listing = self._listing if self._unavailable_servers() else None
            tools = [item for item in tools if item not in self.tools or item is listing]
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
            error = self._dispatch_error(call) or "Provide a unique MCP tool call ID."
        elif self._is_unrouted(name, request):
            error = f"Use {_DISPATCH} to call {name}."
        elif name in self.names:
            error = _argument_error(self._entries[name], call["args"])
        else:
            return await handler(request)
        if error:
            return ToolMessage(content=error, name=name, tool_call_id=call["id"], status="error")
        return await handler(request)


def _input_schema(entry: BaseTool) -> dict[str, object]:
    schema = entry.tool_call_schema
    if isinstance(schema, dict):
        return schema
    if issubclass(schema, BaseModel):
        return schema.model_json_schema()
    return schema.schema()


def _argument_error(entry: BaseTool, arguments: dict[str, object]) -> str | None:
    normalized = _normalize_mcp_arguments(arguments, entry.args_schema)
    try:
        schema = _input_schema(entry)
        validator = validator_for(schema)(schema, registry=Registry())
        error = next(iter(validator.iter_errors(normalized)), None)
    except Exception:  # noqa: BLE001  # Defer unsupported schemas to the MCP server.
        return None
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
