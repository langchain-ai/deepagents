"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, NotRequired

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
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.types import Command, Overwrite
from mcp.shared.exceptions import MCPError

from deepagents_code.provider_tool_search import MCPProviderToolSearchMiddleware
from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.runtime import Runtime

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"


def _ordinary_mcp_tools(tools: Iterable[object]) -> list[BaseTool]:
    return [
        item
        for item in tools
        if isinstance(item, BaseTool)
        and (metadata := item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
    ]


def mcp_tool_search(tools: Iterable[object]) -> MCPProviderToolSearchMiddleware:
    """Defer ordinary MCP tools while skills control their own tool disclosure."""
    return MCPProviderToolSearchMiddleware(_ordinary_mcp_tools(tools))


def _merge_selections(current: list[str], added: list[str]) -> list[str]:
    return list(dict.fromkeys([*current, *added]))


class _DeferredMCPState(AgentState):
    talon_mcp_selection: NotRequired[Annotated[list[str], PrivateStateAttr, _merge_selections]]


@dataclass
class DeferredMCPTurn:
    """Hold the last model binding for one invocation."""

    active: frozenset[str] = frozenset()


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
            [self._list_tool(), self._search_tool(MCPKeywordIndex(eligible)), self._select_tool()]
            if eligible
            else []
        )

    def _list_tool(self) -> BaseTool:
        @tool
        def list_mcp_tools() -> dict[str, list[str]]:
            """List exact MCP tool names by server. Use select_mcp_tools before calling them."""
            return self.catalog

        return list_mcp_tools

    def _search_tool(self, index: MCPKeywordIndex) -> BaseTool:
        @tool
        def search_mcp_tools(query: str, limit: int = 5) -> list[dict[str, str]]:
            """Find MCP tools by keyword (+term is required), then use select_mcp_tools."""
            return index.search(query, limit)

        return search_mcp_tools

    def _select_tool(self) -> BaseTool:
        @tool
        async def select_mcp_tools(names: list[str], runtime: ToolRuntime) -> Command:
            """Load exact tool names from search or listing on the next request."""
            selected = runtime.state.get("talon_mcp_selection", [])
            results = {
                name: "unavailable"
                if name not in self.names
                else "already selected"
                if name in selected
                else "selected"
                for name in dict.fromkeys(names)
            }
            return Command(
                update={
                    "talon_mcp_selection": [
                        name for name, result in results.items() if result == "selected"
                    ],
                    "messages": [
                        ToolMessage(content=json.dumps(results), tool_call_id=runtime.tool_call_id)
                    ],
                }
            )

        return select_mcp_tools

    async def abefore_model(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, Overwrite] | None:
        del runtime
        selected = state.get("talon_mcp_selection", [])
        eligible = [name for name in selected if name in self.names]
        return {"talon_mcp_selection": Overwrite(eligible)} if eligible != selected else None

    def is_pending(self, name: str) -> bool:
        """Check whether a deferred name was absent from the last model binding."""
        turn = DEFERRED_MCP_TURN.get()
        return name in self.names and (turn is None or name not in turn.active)

    def _bind(self, request: ModelRequest) -> ModelRequest:
        tools = []
        deferred = {}
        for item in request.tools:
            if isinstance(item, BaseTool) and item.name in self.names:
                deferred[item.name] = item
            else:
                tools.append(item)
        if (turn := DEFERRED_MCP_TURN.get()) is not None:
            selected = request.state.get("talon_mcp_selection", [])
            bindings = [deferred[name] for name in selected if name in deferred]
            turn.active = frozenset(item.name for item in bindings)
            tools.extend(bindings)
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
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        name = request.tool_call["name"]
        if self.is_pending(name):
            return ToolMessage(
                content=f"Select {name} with select_mcp_tools before calling it.",
                name=name,
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        return await handler(request)


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    # Native search also selects Responses when the model uses automatic routing.
    if not request.model.use_responses_api and {"type": "tool_search"} not in request.tools:
        return request
    tools = []
    for item in request.tools:
        if isinstance(item, BaseTool) and (item.metadata or {}).get(MCP_TOOL_METADATA_KEY):
            definition = convert_to_openai_tool(item, strict=False)
            if (item.extras or {}).get("defer_loading"):
                definition["defer_loading"] = True
            tools.append(definition)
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
