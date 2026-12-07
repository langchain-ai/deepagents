"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from mcp.shared.exceptions import MCPError

from deepagents_code.provider_tool_search import MCPProviderToolSearchMiddleware
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware.types import ToolCallRequest

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"


def mcp_tool_search(
    tools: Iterable[object], *, eager_tool_limit: int = 0
) -> MCPProviderToolSearchMiddleware:
    """Defer ordinary MCP tools when their count exceeds the eager limit."""
    candidates = [
        tool
        for tool in tools
        if isinstance(tool, BaseTool)
        and (metadata := tool.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
    ]
    return MCPProviderToolSearchMiddleware(candidates if len(candidates) > eager_tool_limit else [])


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
