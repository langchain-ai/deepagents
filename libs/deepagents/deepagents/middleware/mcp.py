"""Middleware that keeps MCP tool calls from hanging or crashing an agent run.

MCP tools are the ones built by `langchain.mcp`, recognized by the `mcp` entry it
puts in each tool's metadata. A tool built some other way can opt in by carrying
an `mcp` metadata entry of its own, e.g. `{"mcp": {"server": {"name": "docs"}}}`.

`MCPToolTimeoutMiddleware` bounds each MCP call with a wall-clock limit, and
`MCPToolErrorMiddleware` turns any exception an MCP call raises (a timeout, a
dropped connection, an HTTP error) into an error `ToolMessage`, so the model can
retry or move on instead of the run ending. `create_deep_agent` installs both.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware import ToolErrorMiddleware
from langchain.agents.middleware.types import AgentMiddleware

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain_core.messages import ToolMessage
    from langchain_core.tools import BaseTool
    from langgraph.prebuilt.tool_node import ToolCallRequest
    from langgraph.types import Command

logger = logging.getLogger(__name__)

DEFAULT_MCP_TOOL_TIMEOUT = 300.0
"""Seconds an MCP tool call may run before `create_deep_agent` stops it."""


def _mcp_metadata(tool: BaseTool | None) -> dict[str, Any] | None:
    """Return the tool's `mcp` metadata entry, or `None` for a non-MCP tool."""
    metadata = getattr(tool, "metadata", None) or {}
    entry = metadata.get("mcp")
    return entry if isinstance(entry, dict) else None


def _server_name(entry: dict[str, Any]) -> str:
    """Return the MCP server name recorded in an `mcp` metadata entry."""
    server = entry.get("server")
    name = server.get("name") if isinstance(server, dict) else None
    return name if isinstance(name, str) and name else "unknown"


def _tool_name(request: ToolCallRequest) -> str:
    """Return the name of the tool the request calls."""
    return request.tool.name if request.tool else request.tool_call["name"]


class MCPToolTimeoutError(TimeoutError):
    """An MCP tool call ran past its time limit."""

    def __init__(self, server: str, tool: str, timeout: float) -> None:
        """Record which call timed out and after how long.

        Args:
            server: Name of the MCP server that served the tool.
            tool: Name of the tool that was called.
            timeout: The limit the call ran past, in seconds.
        """
        msg = (
            f"MCP tool {tool!r} on server {server!r} timed out after {timeout:g} seconds. "
            "It may still be running on the server, so retrying may repeat its work."
        )
        super().__init__(msg)
        self.server = server
        self.tool = tool
        self.timeout = timeout


class MCPToolTimeoutMiddleware(AgentMiddleware[Any, Any, Any]):
    """Stop an MCP tool call that runs past a wall-clock limit.

    On timeout it raises `MCPToolTimeoutError`. Pair it with
    `MCPToolErrorMiddleware`, placed outer, so the model receives the timeout as
    an error `ToolMessage`. Only the async path is bounded: `langchain.mcp` tools
    are async-only, so a sync call passes through unchanged.
    """

    def __init__(self, timeout: float = DEFAULT_MCP_TOOL_TIMEOUT) -> None:
        """Initialize the middleware.

        Args:
            timeout: Seconds each MCP tool call may run.

        Raises:
            ValueError: If `timeout` is not positive.
        """
        super().__init__()
        if timeout <= 0:
            msg = f"MCP tool timeout must be positive, got {timeout!r}"
            raise ValueError(msg)
        self.timeout = timeout
        self.tools = []

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Pass sync calls through; MCP tools only run on the async path."""
        return handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Run an MCP tool call under the time limit; other tools run as-is.

        Raises:
            MCPToolTimeoutError: If an MCP tool call runs past the limit.
        """
        entry = _mcp_metadata(request.tool)
        if entry is None:
            return await handler(request)
        try:
            return await asyncio.wait_for(handler(request), timeout=self.timeout)
        except TimeoutError:
            error = MCPToolTimeoutError(_server_name(entry), _tool_name(request), self.timeout)
            logger.warning("%s", error)
            raise error from None


def _mcp_error_content(exc: Exception, request: ToolCallRequest) -> str | None:
    """Describe a failed MCP call for the model; `None` re-raises other tools' errors."""
    entry = _mcp_metadata(request.tool)
    if entry is None:
        return None
    if isinstance(exc, MCPToolTimeoutError):
        return f"Error: {exc}"
    server = _server_name(entry)
    logger.warning("MCP tool %r on server %r failed", _tool_name(request), server, exc_info=exc)
    # Name the exception type, not its message: transport errors can quote URLs,
    # headers, or credentials.
    return (
        f"Error: MCP tool {_tool_name(request)!r} on server {server!r} failed with "
        f"{type(exc).__name__}. The server may be unavailable; retry or continue without it."
    )


class MCPToolErrorMiddleware(ToolErrorMiddleware):
    """Return any exception from an MCP tool call to the model as an error `ToolMessage`.

    Exceptions from other tools propagate unchanged. A timeout from
    `MCPToolTimeoutMiddleware` keeps its message; any other exception is reported
    by type only, since transport error messages can carry URLs or credentials.
    """

    def __init__(self) -> None:
        """Initialize the middleware."""
        super().__init__(_mcp_error_content)


__all__ = [
    "DEFAULT_MCP_TOOL_TIMEOUT",
    "MCPToolErrorMiddleware",
    "MCPToolTimeoutError",
    "MCPToolTimeoutMiddleware",
]
