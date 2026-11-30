"""MCP tool calls are bounded in time and never end the run."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from deepagents.graph import create_deep_agent
from deepagents.middleware.mcp import MCPToolTimeoutMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel

MCP_METADATA = {"mcp": {"server": {"name": "world", "version": "1.0"}}}


@tool
async def lookup(query: str) -> str:
    """Look something up."""
    if query == "hang":
        await asyncio.sleep(10)
    if query == "slow":
        await asyncio.sleep(0.2)
    if query == "broken":
        msg = "connect to https://user:secret@example.com failed"
        raise ConnectionError(msg)
    return f"found {query}"


def _mcp(source: BaseTool) -> BaseTool:
    return source.model_copy(update={"metadata": MCP_METADATA})


def _model(query: str) -> GenericFakeChatModel:
    call = {"name": "lookup", "args": {"query": query}, "id": "call_1", "type": "tool_call"}
    return GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="done")]))


async def _tool_result(query: str, tool: BaseTool, limit: float | None) -> ToolMessage:
    agent = create_deep_agent(model=_model(query), tools=[tool], mcp_tool_timeout=limit)
    result = await agent.ainvoke({"messages": [{"role": "user", "content": "go"}]})
    return next(m for m in result["messages"] if isinstance(m, ToolMessage))


async def test_timed_out_mcp_call_returns_error_message() -> None:
    message = await _tool_result("hang", _mcp(lookup), limit=0.05)

    assert message.status == "error"
    assert "'lookup'" in message.text
    assert "'world'" in message.text
    assert "timed out after 0.05 seconds" in message.text


async def test_mcp_call_within_limit_passes_through() -> None:
    message = await _tool_result("ok", _mcp(lookup), limit=5)

    assert message.status == "success"
    assert message.text == "found ok"


async def test_non_mcp_tool_is_not_bounded() -> None:
    message = await _tool_result("slow", lookup, limit=0.05)

    assert message.status == "success"
    assert message.text == "found slow"


async def test_failed_mcp_call_returns_error_without_exception_text() -> None:
    message = await _tool_result("broken", _mcp(lookup), limit=5)

    assert message.status == "error"
    assert "ConnectionError" in message.text
    assert "secret" not in message.text


async def test_non_mcp_tool_error_still_raises() -> None:
    with pytest.raises(ConnectionError):
        await _tool_result("broken", lookup, limit=5)


async def test_none_disables_limit_and_error_handling() -> None:
    message = await _tool_result("slow", _mcp(lookup), limit=None)
    assert message.text == "found slow"

    with pytest.raises(ConnectionError):
        await _tool_result("broken", _mcp(lookup), limit=None)


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        MCPToolTimeoutMiddleware(0)
