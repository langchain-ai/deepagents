"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import asyncio
import base64
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jsonschema.validators import validator_for
from langchain.agents.middleware import ToolSearchMiddleware
from langchain.agents.middleware.types import (
    AgentMiddleware,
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

from deepagents_talon.mcp import (
    _has_error,
    _MCPLoginRequiredError,
    _normalize_mcp_arguments,
    _run_authorized,
)
from deepagents_talon.mcp_auth import MCPLoginRequiredError, _mcp_failure

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.types import Command

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_DISPATCH = "call_tool"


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

    available: dict[str, BaseTool] = field(default_factory=dict)
    routed: dict[str, str] = field(default_factory=dict)


DEFERRED_MCP_TURN: ContextVar[DeferredMCPTurn | None] = ContextVar(
    "talon_deferred_mcp_turn", default=None
)


class DeferredMCPMiddleware(ToolSearchMiddleware):
    """Expose a stable MCP interface and route calls before hooks and approval."""

    def __init__(
        self,
        tools: Iterable[BaseTool],
        *,
        server_statuses: Callable[[], tuple[dict[str, object], ...]] | None = None,
        defer: bool = True,
    ) -> None:
        self._server_statuses = server_statuses
        self._entries = {item.name: item for item in tools}
        self.names = frozenset(self._entries) if defer else frozenset()
        super().__init__(
            loading="dispatch" if defer else None,
            searchable_tools=lambda _state, _runtime: list(self._visible_tools().values()),
            search_tool_name="search_tools",
        )

        @tool
        def list_mcp_tools() -> dict[str, object]:
            """List visible MCP tools by server and report unavailable servers."""
            catalog: dict[str, list[str]] = {}
            for item in self._visible_tools().values():
                server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
                catalog.setdefault(server, []).append(item.name)
            if unavailable := self._unavailable_servers():
                return {"tools_by_server": catalog, "unavailable_servers": unavailable}
            return dict(catalog)

        if not defer:
            self.tools = []
        self.listing = list_mcp_tools
        self.discovery = [*self.tools, self.listing]

    def _visible_tools(self) -> dict[str, BaseTool]:
        turn = DEFERRED_MCP_TURN.get()
        return turn.available if turn else {}

    def _unavailable_servers(self) -> list[dict[str, str]]:
        statuses = self._server_statuses() if self._server_statuses else ()
        return [
            {key: str(status[key]) for key in ("server_name", "status", "reason")}
            for status in statuses
            if status["status"] != "ok"
        ]

    def _call_error(self, request: ToolCallRequest) -> str | None:
        call = request.tool_call
        name = call["name"]
        turn = DEFERRED_MCP_TURN.get()
        if not turn or name not in turn.available or turn.routed.get(call["id"]) != name:
            return f"Use {_DISPATCH} to call an available MCP tool."
        return _argument_error(self._entries[name], call["args"])

    def guard_approval(self, *, config: bool | InterruptOnConfig) -> InterruptOnConfig:
        """Keep the target's existing approval predicate for routed calls."""
        policy: InterruptOnConfig = (
            config.copy()
            if isinstance(config, dict)
            else {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
        )
        when = policy.get("when")

        def required(request: ToolCallRequest) -> bool:
            return self._call_error(request) is None and (when is None or when(request))

        policy["when"] = required
        return policy

    def bind_request(self, request: ModelRequest, *, record: bool = True) -> ModelRequest:
        """Scope discovery to the tools left by skills and other request filters."""
        visible = {
            item.name: self._entries[item.name]
            for item in request.tools
            if isinstance(item, BaseTool) and item.name in self._entries
        }
        if record and (turn := DEFERRED_MCP_TURN.get()) is not None:
            turn.available = visible
        if not self.names or not visible:
            listing = self.listing if self._unavailable_servers() else None
            tools = [
                item for item in request.tools if item not in self.discovery or item is listing
            ]
            return request.override(tools=tools)
        if record and DEFERRED_MCP_TURN.get() is not None:
            return request
        return self.prepare_request(request, visible)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | AIMessage:
        scoped = self.bind_request(request)
        if not self.names:
            return await handler(scoped)

        async def capture(bound: ModelRequest) -> ModelResponse:
            # Before LangChain rewrites calls, distinguish dispatch from direct calls.
            response = await handler(bound)
            if turn := DEFERRED_MCP_TURN.get():
                calls = [
                    c for m in response.result if isinstance(m, AIMessage) for c in m.tool_calls
                ]
                counts = Counter(c.get("id") for c in calls)
                turn.routed = {
                    key: name
                    for c in calls
                    if c["name"] == _DISPATCH
                    and (key := c.get("id"))
                    and counts[key] == 1
                    and isinstance(name := c["args"].get("name"), str)
                }
            return response

        return await super().awrap_model_call(scoped, capture)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        call = request.tool_call
        if call["name"] in self.names and (error := self._call_error(request)):
            return ToolMessage(
                content=error, name=call["name"], tool_call_id=call["id"], status="error"
            )
        return await super().awrap_tool_call(request, handler)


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
            error = f"MCP protocol error {exc.code}: {exc.message}"
        except Exception as exc:
            if _has_error(
                exc, asyncio.CancelledError, MCPLoginRequiredError, _MCPLoginRequiredError
            ):
                raise
            failure = _mcp_failure(exc)
            if failure is None:
                raise
            server = (tool.metadata or {}).get("_deepagents_talon_mcp_server", "unknown")
            error = f"MCP server {server!r}: {failure[1]}"
        else:
            if isinstance(result.content, list):
                return result.model_copy(
                    update={"content": [_decode_text_attachment(block) for block in result.content]}
                )
            return result
        return ToolMessage(
            content=error,
            name=request.tool_call["name"],
            tool_call_id=request.tool_call["id"],
            status="error",
        )


def talon_mcp_middleware() -> AgentMiddleware:
    """Preserve MCP schemas and bind authorization state to MCP tool calls."""
    return TalonMCPMiddleware()


__all__ = ["MCP_TOOL_METADATA_KEY", "talon_mcp_middleware"]
