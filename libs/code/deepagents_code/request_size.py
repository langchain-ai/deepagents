"""Record the size of what the latest model request sent, for `/context-doctor`."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.tools import BaseTool
from langgraph.types import Command

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

logger = logging.getLogger(__name__)

REQUEST_SIZE_STATE_KEY = "_request_size"
"""Private state channel holding the latest request's `RequestSize`."""

_MCP_METADATA_KEY = "_deepagents_code_mcp"


class RequestSize(TypedDict):
    """Character counts of the latest model request, before tokenization."""

    system_chars: int
    """Length of the final system prompt, after every middleware added to it."""

    tool_chars: int
    """Compact JSON length of the non-MCP tool definitions sent in full."""

    tools: int
    """Number of non-MCP tool definitions sent in full."""


class RequestSizeState(AgentState):
    """Agent state carrying the latest `RequestSize`."""

    _request_size: Annotated[NotRequired[RequestSize], PrivateStateAttr]


def read_request_size(values: Mapping[str, Any]) -> RequestSize | None:
    """Return a well-formed size record from thread state values, if present."""
    raw = values.get(REQUEST_SIZE_STATE_KEY)
    if not isinstance(raw, dict):
        return None
    counts = (raw.get("system_chars"), raw.get("tool_chars"), raw.get("tools"))
    if not all(type(n) is int and n >= 0 for n in counts):
        return None
    return RequestSize(
        system_chars=raw["system_chars"],
        tool_chars=raw["tool_chars"],
        tools=raw["tools"],
    )


def _schema_chars(tool: BaseTool | dict[str, Any]) -> int:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    schema = tool if isinstance(tool, dict) else convert_to_openai_tool(tool)
    return len(json.dumps(schema, separators=(",", ":"), sort_keys=True))


def _respond(
    request: ModelRequest, response: ModelResponse, size: RequestSize | None
) -> ModelResponse | ExtendedModelResponse:
    """Record the size in state unless the thread already holds it.

    Returns:
        The response, wrapped with a state update when the size changed.
    """
    if size is None or read_request_size(request.state or {}) == size:
        return response
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={REQUEST_SIZE_STATE_KEY: size}),
    )


class RequestSizeMiddleware(AgentMiddleware):
    """Keep the final system prompt and built-in tool sizes in private state.

    Install it innermost among the middleware that edit the prompt or tools, so
    it measures the request the model receives. MCP tools are excluded because
    `/context-doctor` sizes them per server.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    state_schema = RequestSizeState

    def __init__(self) -> None:
        """Start with an empty schema-size cache."""
        # Keyed by identity; the tool is kept so a reused id can't alias it.
        self._schema_sizes: dict[int, tuple[object, int]] = {}

    def _tool_chars(self, tool: BaseTool | dict[str, Any]) -> int:
        cached = self._schema_sizes.get(id(tool))
        if cached is not None and cached[0] is tool:
            return cached[1]
        size = _schema_chars(tool)
        if not isinstance(tool, dict):
            self._schema_sizes[id(tool)] = (tool, size)
        return size

    def _measure(self, request: ModelRequest) -> RequestSize | None:
        try:
            system = request.system_message
            tools = [
                tool
                for tool in request.tools
                if not (
                    isinstance(tool, BaseTool)
                    and (tool.metadata or {}).get(_MCP_METADATA_KEY)
                )
            ]
            return RequestSize(
                system_chars=len(system.text) if system is not None else 0,
                tool_chars=sum(self._tool_chars(tool) for tool in tools),
                tools=len(tools),
            )
        except Exception:
            logger.debug("Could not measure the model request", exc_info=True)
            return None

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse | ExtendedModelResponse:
        """Measure the request, then record it alongside the response.

        Returns:
            The response, with a state update when the size changed.
        """
        size = self._measure(request)
        return _respond(request, handler(request), size)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Measure the request, then record it alongside the async response.

        Returns:
            The response, with a state update when the size changed.
        """
        size = self._measure(request)
        return _respond(request, await handler(request), size)
