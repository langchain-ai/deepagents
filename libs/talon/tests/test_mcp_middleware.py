from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphBubbleUp
from mcp.shared.exceptions import MCPError

from deepagents_talon.authorization import current_authorization_invocation
from deepagents_talon.mcp_auth import DeviceAuthorizationCompletedError, MCPAuthorizationError
from deepagents_talon.mcp_middleware import MCP_TOOL_METADATA_KEY, talon_mcp_middleware


class Request:
    def __init__(self, tool: StructuredTool, tool_call: dict[str, object]) -> None:
        self.tool = tool
        self.tool_call = tool_call

    def override(self, *, tool_call: dict[str, object]) -> Request:
        return Request(self.tool, tool_call)


async def test_middleware_normalizes_and_binds_tool_call_id() -> None:
    async def invoke(**_kwargs: object) -> str:
        return "unused"

    tool = StructuredTool.from_function(
        coroutine=invoke,
        name="remote_search",
        description="Search",
        args_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}, "optional": {"type": "string"}},
            "required": ["query"],
        },
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    seen: list[tuple[str | None, dict[str, object]]] = []

    async def handler(request: Request) -> ToolMessage:
        seen.append((current_authorization_invocation(), request.tool_call["args"]))
        return ToolMessage(content="ok", tool_call_id=request.tool_call["id"])

    request = Request(
        tool,
        {"id": "call-42", "name": tool.name, "args": {"query": "", "optional": ""}},
    )
    result = await talon_mcp_middleware().awrap_tool_call(request, handler)

    assert result.content == "ok"
    assert seen == [("call-42", {"query": ""})]
    assert current_authorization_invocation() is None


async def test_middleware_ignores_unmarked_tools() -> None:
    tool = SimpleNamespace(metadata=None)
    request = Request(tool, {"id": "call-7", "name": "local", "args": {"value": ""}})

    async def handler(passed: Request) -> ToolMessage:
        assert current_authorization_invocation() is None
        assert passed is request
        return ToolMessage(content="ok", tool_call_id="call-7")

    await talon_mcp_middleware().awrap_tool_call(request, handler)


async def test_protocol_error_reaches_model_without_error_data() -> None:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    request = Request(tool, {"id": "call-8", "name": "remote_search", "args": {}})

    async def handler(_request: Request) -> ToolMessage:
        raise MCPError(-32602, "Invalid query", data={"private": "response-body"})

    message = await talon_mcp_middleware().awrap_tool_call(request, handler)

    assert message.status == "error"
    assert message.tool_call_id == "call-8"
    assert message.content == "MCP protocol error -32602: Invalid query"
    assert message.artifact is None
    assert current_authorization_invocation() is None


@pytest.mark.parametrize("retry_succeeds", [True, False])
async def test_middleware_retries_completed_device_login_once(*, retry_succeeds: bool) -> None:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    request = Request(tool, {"id": "call-8", "name": tool.name, "args": {}})
    seen = []

    async def handler(passed: Request) -> ToolMessage:
        seen.append((current_authorization_invocation(), passed.tool_call))
        if len(seen) == 2 and retry_succeeds:
            return ToolMessage(content="ok", tool_call_id=passed.tool_call["id"])
        login = DeviceAuthorizationCompletedError()
        group = ExceptionGroup("session", [ExceptionGroup("login", [login])])
        msg = "Client failed to connect"
        raise RuntimeError(msg) from group

    message = await talon_mcp_middleware().awrap_tool_call(request, handler)

    assert seen == [("call-8", request.tool_call)] * 2
    assert message.tool_call_id == "call-8"
    if retry_succeeds:
        assert message.content == "ok"
    else:
        assert message.status == "error"
        assert message.content.startswith("MCP tool remote_search failed:")
    assert current_authorization_invocation() is None


@pytest.mark.parametrize(
    ("cause", "detail"),
    [
        (None, "check the MCP server connection and availability."),
        (
            MCPAuthorizationError("Run MCP login for remote_search."),
            "Run MCP login for remote_search.",
        ),
    ],
)
async def test_non_protocol_error_returns_safe_tool_result(
    cause: Exception | None, detail: str
) -> None:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    request = Request(tool, {"id": "call-8", "name": tool.name, "args": {}})
    calls = 0

    async def handler(_request: Request) -> ToolMessage:
        nonlocal calls
        calls += 1
        msg = "transport failed with private diagnostic"
        raise RuntimeError(msg) from cause

    message = await talon_mcp_middleware().awrap_tool_call(request, handler)

    assert calls == 1
    assert message.status == "error"
    assert message.name == tool.name
    assert message.tool_call_id == "call-8"
    assert message.content == f"MCP tool remote_search failed: {detail}"
    assert current_authorization_invocation() is None


@pytest.mark.parametrize("signal", [GraphBubbleUp, asyncio.CancelledError])
@pytest.mark.parametrize("after_login", [False, True])
async def test_middleware_propagates_control_signals(
    signal: type[BaseException], *, after_login: bool
) -> None:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    request = Request(tool, {"id": "call-8", "name": tool.name, "args": {}})

    async def handler(_request: Request) -> ToolMessage:
        nonlocal after_login
        if after_login:
            after_login = False
            raise DeviceAuthorizationCompletedError
        raise signal

    with pytest.raises(signal):
        await talon_mcp_middleware().awrap_tool_call(request, handler)
