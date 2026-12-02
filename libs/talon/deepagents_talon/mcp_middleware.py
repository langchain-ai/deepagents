"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

import httpx
import httpx2
from langchain.agents.middleware.types import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from mcp.client.streamable_http import StreamableHTTPError
from mcp.shared.exceptions import MCPError

from deepagents_code.provider_tool_search import MCPProviderToolSearchMiddleware
from deepagents_talon import mcp as _mcp
from deepagents_talon.mcp import _exception_leaves, _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware.types import ToolCallRequest

logger = logging.getLogger(__name__)

MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_ANYIO_STREAM_ERRORS = frozenset({"BrokenResourceError", "ClosedResourceError", "EndOfStream"})


def _format_mcp_leaf_error(leaf: BaseException, seen: set[int]) -> str | None:
    if id(leaf) in seen:
        return None
    seen.add(id(leaf))
    if isinstance(leaf, MCPError):
        message: str | None = f"MCP protocol error {leaf.code}: {leaf.message}"
    elif isinstance(leaf, (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException)):
        message = "MCP tool call timed out."
    elif isinstance(leaf, (httpx.HTTPStatusError, httpx2.HTTPStatusError)):
        message = f"MCP server returned HTTP {leaf.response.status_code}."
    elif isinstance(
        leaf, (httpx.HTTPError, httpx2.HTTPError, StreamableHTTPError, ConnectionError)
    ) or (
        type(leaf).__module__.startswith("anyio") and type(leaf).__name__ in _ANYIO_STREAM_ERRORS
    ):
        message = f"MCP transport error ({type(leaf).__name__})."
    elif isinstance(leaf, RuntimeError) and leaf.__cause__ is not None:
        message = _format_mcp_tool_error(leaf.__cause__, seen)
    else:
        message = None
    return message


def _format_mcp_tool_error(
    exc: BaseException,
    seen: set[int] | None = None,
) -> str | None:
    if isinstance(exc, asyncio.CancelledError) or not isinstance(exc, Exception):
        return None
    visited = set() if seen is None else seen
    leaves = tuple(_exception_leaves(exc))
    if not leaves:
        return None
    formatted: list[str] = []
    for leaf in leaves:
        message = _format_mcp_leaf_error(leaf, visited)
        if message is None:
            return None
        formatted.append(message)
    return formatted[0]


def mcp_tool_search(tools: Iterable[object]) -> MCPProviderToolSearchMiddleware:
    """Defer ordinary MCP tools while skills control their own tool disclosure."""
    return MCPProviderToolSearchMiddleware(
        [
            tool
            for tool in tools
            if isinstance(tool, BaseTool)
            and (metadata := tool.metadata or {}).get(MCP_TOOL_METADATA_KEY)
            and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
        ]
    )


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    # Native search also selects Responses when the model uses automatic routing.
    if not request.model.use_responses_api and {"type": "tool_search"} not in request.tools:
        return request
    tools = []
    for tool in request.tools:
        if isinstance(tool, BaseTool) and (tool.metadata or {}).get(MCP_TOOL_METADATA_KEY):
            definition = convert_to_openai_tool(tool, strict=False)
            if (tool.extras or {}).get("defer_loading"):
                definition["defer_loading"] = True
            tools.append(definition)
        else:
            tools.append(tool)
    return request.override(tools=tools)


class TalonMCPMiddleware(AgentMiddleware):
    """Bind MCP schemas and authorize remote tool calls."""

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
            return await _run_authorized(
                request.tool_call["id"],
                lambda: handler(request),
                timeout_seconds=_mcp.MCP_CALL_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            error_message = _format_mcp_tool_error(exc)
            if error_message is None:
                raise
            logger.warning(
                "MCP tool %s failed (%s)",
                request.tool_call["name"],
                type(exc).__name__,
            )
            return ToolMessage(
                content=error_message,
                name=request.tool_call["name"],
                tool_call_id=request.tool_call["id"],
                status="error",
            )


def talon_mcp_middleware() -> AgentMiddleware:
    """Preserve MCP schemas and bind authorization state to MCP tool calls."""
    return TalonMCPMiddleware()


__all__ = ["MCP_TOOL_METADATA_KEY", "talon_mcp_middleware"]
