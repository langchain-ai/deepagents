from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import httpx2
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import GraphInterrupt
from mcp.client.auth import OAuthFlowError
from mcp.shared.exceptions import MCPError

from deepagents_talon import deadlines
from deepagents_talon.authorization import (
    AuthorizationBinding,
    current_authorization_attempt,
    current_authorization_invocation,
)
from deepagents_talon.mcp_auth import MCPAuthorizationError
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
        raise MCPError(
            -32602, "Invalid query: token=private-marker", data={"private": "response-body"}
        )

    message = await talon_mcp_middleware().awrap_tool_call(request, handler)

    assert message.status == "error"
    assert message.tool_call_id == "call-8"
    assert message.content == "MCP protocol error -32602."
    assert message.artifact is None
    assert current_authorization_invocation() is None


async def test_non_protocol_error_propagates() -> None:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    request = Request(tool, {"id": "call-8", "name": "remote_search", "args": {}})

    async def handler(_request: Request) -> ToolMessage:
        msg = "transport failed"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="transport failed"):
        await talon_mcp_middleware().awrap_tool_call(request, handler)
    assert current_authorization_invocation() is None


def _mcp_request() -> Request:
    tool = StructuredTool(
        name="remote_search",
        description="Search",
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    return Request(tool, {"id": "call-8", "name": "remote_search", "args": {}})


def _connect_runtime_wrapper() -> RuntimeError:
    err = RuntimeError("Client failed to connect: https://secret@mcp.example?token=xyz")
    err.__cause__ = httpx2.ConnectError("https://secret@mcp.example?token=xyz")
    return err


def _http_status_error() -> httpx2.HTTPStatusError:
    req = httpx2.Request("POST", "https://mcp.example/v1?token=secret")
    resp = httpx2.Response(503, text="secret upstream trace", request=req)
    return httpx2.HTTPStatusError("503 Service Unavailable", request=req, response=resp)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            httpx.ConnectError("https://user:secret@mcp.example?token=xyz"),
            "MCP transport error (ConnectError).",
        ),
        (
            httpx2.ReadTimeout("timed out reading https://mcp.example?token=xyz"),
            "MCP tool call timed out.",
        ),
        (
            _http_status_error(),
            "MCP server returned HTTP 503.",
        ),
        (
            ExceptionGroup(
                "task group",
                [
                    httpx2.ConnectError("secret-token reset"),
                    ExceptionGroup("nested", [httpx.ReadError("secret-token eof")]),
                ],
            ),
            "MCP transport error (ConnectError).",
        ),
        (
            ExceptionGroup(
                "task group",
                [
                    MCPError(
                        -32602, "Invalid query: token=private-marker", data={"private": "secret"}
                    )
                ],
            ),
            "MCP protocol error -32602.",
        ),
        (
            _connect_runtime_wrapper(),
            "MCP transport error (ConnectError).",
        ),
    ],
)
async def test_transport_and_grouped_errors_return_sanitized_tool_message(
    exc: Exception,
    expected: str,
) -> None:
    async def handler(_request: Request) -> ToolMessage:
        raise exc

    message = await talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler)

    assert message.status == "error"
    assert message.tool_call_id == "call-8"
    assert message.content == expected
    assert "secret" not in str(message.content)
    assert "token" not in str(message.content)
    assert current_authorization_invocation() is None


@pytest.mark.parametrize(
    "exc",
    [
        asyncio.CancelledError(),
        BaseExceptionGroup("mixed", [httpx2.ConnectError("reset"), asyncio.CancelledError()]),
        MCPAuthorizationError("OAuth token expired"),
        ExceptionGroup(
            "mixed", [httpx2.ConnectError("reset"), MCPAuthorizationError("OAuth token expired")]
        ),
        OAuthFlowError("invalid_grant"),
        GraphInterrupt(()),
    ],
)
async def test_cancellation_auth_and_approval_errors_propagate(exc: BaseException) -> None:
    async def handler(_request: Request) -> ToolMessage:
        raise exc

    with pytest.raises(type(exc)):
        await talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler)
    assert current_authorization_invocation() is None


async def test_mcp_invocation_times_out_on_monotonic_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.mcp.MCP_CALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 10.0)
    fixed = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: fixed)
    cancelled = asyncio.Event()

    async def handler(_request: Request) -> ToolMessage:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError

    message = await talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler)

    assert cancelled.is_set()
    assert message.status == "error"
    assert message.content == "MCP tool call timed out."
    assert current_authorization_invocation() is None


async def test_mcp_invocation_times_out_across_simulated_sleep_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.mcp.MCP_CALL_TIMEOUT_SECONDS", 90.0)
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 0.01)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: now)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(_request: Request) -> ToolMessage:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError

    task = asyncio.create_task(talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler))
    await asyncio.wait_for(started.wait(), 1)
    now += timedelta(minutes=5)
    message = await asyncio.wait_for(task, 1)

    assert cancelled.is_set()
    assert message.status == "error"
    assert message.content == "MCP tool call timed out."
    assert current_authorization_invocation() is None


async def test_authorization_started_before_expiry_suspends_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.mcp.MCP_CALL_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 10.0)

    async def handler(_request: Request) -> ToolMessage:
        await asyncio.sleep(0)
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.bind(AuthorizationBinding("remote", "call-8", float("inf")))
        await asyncio.sleep(0.1)
        attempt.complete()
        return ToolMessage(content="authorized", tool_call_id="call-8")

    message = await talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler)
    assert message.content == "authorized"


async def test_mcp_timeout_restarts_at_credential_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 1, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: now)

    async def handler(_request: Request) -> ToolMessage:
        nonlocal now
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.bind(AuthorizationBinding("remote", "call-8", float("inf")))
        now += timedelta(hours=1)
        attempt.complete()
        now += timedelta(hours=1)
        return ToolMessage(content="stale", tool_call_id="call-8")

    message = await talon_mcp_middleware().awrap_tool_call(_mcp_request(), handler)
    assert message.content == "MCP tool call timed out."
