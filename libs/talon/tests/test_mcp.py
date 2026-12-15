from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING, ClassVar, Self
from unittest.mock import MagicMock

import anyio
import httpx2
import pytest
from fastmcp.client.transports import SSETransport, StreamableHttpTransport
from httpx2 import ConnectError
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.client.auth import OAuthFlowError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import SecretStr

from deepagents_talon import mcp
from deepagents_talon.authorization import (
    AuthorizationAttempt,
    AuthorizationBinding,
    AuthorizationCompleted,
    AuthorizationEvent,
    DeviceCode,
    current_authorization_attempt,
    reset_authorization_handler,
    set_authorization_handler,
)
from deepagents_talon.config import TalonConfig
from deepagents_talon.mcp import (
    MCPConfigError,
    MCPServerInfo,
    MCPToolInfo,
    MCPToolProvider,
    _connection,
    _normalize_mcp_arguments,
    _run_authorized,
    load_mcp_tools,
    login_mcp_server,
    mcp_config_path,
    track_mcp_changes,
)
from deepagents_talon.mcp_auth import (
    DeviceAuthorizationCompletedError,
    FileTokenStorage,
    MCPAuthorizationError,
    _DeviceCodeResponse,
    _no_authorization_channel_error,
    _present_device_code,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from fastmcp.client.transports import ClientTransport

    from deepagents_talon.mcp_oauth import MCPOAuthConfig


class FakeMCPAdapter:
    connections: ClassVar[list[ClientTransport]] = []

    def __init__(self, connection: ClientTransport) -> None:
        self.connection = connection
        self.connections.append(connection)

    async def list_tools(self) -> list[StructuredTool]:
        return [
            StructuredTool(
                name="read",
                description="Read files",
                args_schema={"type": "object", "properties": {"path": {"type": "string"}}},
            )
        ]


@pytest.fixture(autouse=True)
def _fake_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeMCPAdapter.connections.clear()
    monkeypatch.setattr(mcp, "FastMCPClient", MagicMock())
    monkeypatch.setattr(mcp, "MCPAdapter", FakeMCPAdapter)


def _oauth_token() -> OAuthToken:
    return OAuthToken(access_token="secret-token")  # noqa: S106


async def _no_tokens() -> None:
    return None


async def _stored_tokens() -> OAuthToken:
    return _oauth_token()


class EmptyOAuthStorage:
    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    async def get_tokens(self) -> None:
        return None


def _write_config(path: Path, servers: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")


def _config(tmp_path: Path, env: dict[str, str] | None = None) -> TalonConfig:
    return TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "test",
            "DEEPAGENTS_TALON_WORKSPACE": str(tmp_path / "workspace"),
            **(env or {}),
        },
        base_home=tmp_path,
    )


async def _assert_refresh_scheduled(
    provider: MCPToolProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def load() -> SimpleNamespace:
        return SimpleNamespace(
            tools=(StructuredTool(name="refreshed", description="", args_schema={}),)
        )

    monkeypatch.setattr(provider, "load", load)
    refreshed = await provider.refresh_if_needed()
    assert refreshed is not None
    assert [tool.name for tool in refreshed] == ["refreshed"]


def test_mcp_metadata_contracts_are_talon_owned() -> None:
    tool = MCPToolInfo(
        name="search",
        description="Search documents",
        input_schema={"type": "object"},
    )
    server = MCPServerInfo(
        name="docs",
        transport="http",
        tools=(tool,),
        uses_oauth=True,
    )

    assert server.tools == (tool,)
    assert server.status == "ok"
    assert server.needs_attention() is False


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"error": "failed"}, "status='ok' cannot carry an error"),
        ({"status": "error"}, "requires an error message"),
        (
            {
                "status": "unauthenticated",
                "error": "login",
                "tools": (MCPToolInfo(name="search", description=""),),
            },
            "cannot carry tools",
        ),
        ({"pending_reconnect": True}, "pending_reconnect requires status='disabled'"),
    ],
)
def test_mcp_server_info_rejects_inconsistent_state(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        MCPServerInfo(name="docs", transport="http", **kwargs)


def test_mcp_server_info_reports_authentication_attention() -> None:
    server = MCPServerInfo(
        name="docs",
        transport="http",
        status="unauthenticated",
        error="login required",
    )

    assert server.needs_attention() is True


def test_mcp_config_path_uses_standard_path_or_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr("deepagents_talon.mcp.Path.home", lambda: home)

    assert mcp_config_path(_config(tmp_path)) == home / ".deepagents" / ".mcp.json"

    custom = tmp_path / "custom.mcp.json"
    assert (
        mcp_config_path(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(custom)})) == custom
    )


async def test_load_mcp_tools_uses_standard_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setattr("deepagents_talon.mcp.Path.home", lambda: home)
    _write_config(
        home / ".deepagents" / ".mcp.json",
        {"remote": {"type": "http", "url": "https://example.com/mcp"}},
    )
    result = await load_mcp_tools(_config(tmp_path))

    assert [tool.name for tool in result.tools] == ["remote_read"]
    assert result.tools[0].metadata == {
        "_deepagents_talon_mcp": True,
        "_deepagents_talon_mcp_server": "remote",
    }
    assert [server.name for server in result.servers] == ["remote"]
    assert result.servers[0].tools[0].input_schema == {
        "type": "object",
        "properties": {"path": {"type": "string"}},
    }
    connection = FakeMCPAdapter.connections[0]
    assert isinstance(connection, StreamableHttpTransport)
    assert connection.url == "https://example.com/mcp"
    assert connection.headers == {}


async def test_github_device_code_is_bound_outside_model_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.mcp_auth.Path.home", lambda: tmp_path)
    storage = FileTokenStorage("github", server_url="https://api.githubcopilot.com/mcp")
    device = _DeviceCodeResponse(
        device_code=SecretStr("device-secret"),
        user_code=SecretStr("ABCD-1234"),
        verification_uri="https://github.com/login/device",
        expires_in=120,
    )
    events: list[AuthorizationEvent] = []

    async def authorize(event: AuthorizationEvent) -> None:
        events.append(event)

    async def execute() -> None:
        await _present_device_code(
            "github",
            device,
            deadline=asyncio.get_running_loop().time() + 120,
            interactive=False,
        )
        await storage.set_tokens_and_client_info(
            _oauth_token(),
            OAuthClientInformationFull(
                redirect_uris=["http://localhost/callback"],
                client_id="client-id",
            ),
        )

    attempt = AuthorizationAttempt(terminal=True)
    token = set_authorization_handler(authorize)
    try:
        await _run_authorized("tool-call-42", execute, attempt=attempt)
    finally:
        reset_authorization_handler(token)

    assert [type(event) for event in events] == [DeviceCode, AuthorizationCompleted]
    assert all(event.binding.invocation_id == "tool-call-42" for event in events)
    assert attempt.completed is True
    assert "ABCD-1234" not in repr(events[0])
    assert "github.com/login/device" not in repr(events[0])


def test_normalize_mcp_arguments_omits_only_optional_empty_strings() -> None:
    schema = {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "integrationId": {"type": "string"},
            "fetchMode": {"type": "object"},
        },
        "required": ["query"],
    }

    arguments = _normalize_mcp_arguments(
        {"query": "", "integrationId": "", "fetchMode": {}}, schema
    )

    assert arguments == {"query": "", "fetchMode": {}}


async def test_mcp_tool_provider_exposes_only_configured_server_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(
        config_path,
        {"notion": {"url": "https://mcp.example", "auth": "oauth"}},
    )
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens",
        lambda _self: _no_tokens(),
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))

    loaded = await provider.load()

    tools = {tool.name: tool for tool in loaded.tools}
    status_tool = tools["get_mcp_server_status"]
    assert status_tool.invoke({}) == (
        {
            "server_name": "notion",
            "status": "unauthenticated",
            "can_authenticate": True,
            "reason": "MCP server needs authentication",
        },
    )
    assert status_tool.invoke({"server_name": "notion"}) == status_tool.invoke({})[0]
    assert loaded.servers[0].status == "unauthenticated"
    assert loaded.servers[0].uses_oauth is True
    schema = tools["authenticate_mcp_server"].tool_call_schema.model_json_schema()
    assert schema["properties"]["reauthenticate"] == {
        "default": False,
        "description": (
            "Set true only when the user explicitly asks to log in again or switch accounts."
        ),
        "title": "Reauthenticate",
        "type": "boolean",
    }
    result = await provider._authenticate("unconfigured", "tool-call")
    assert result["status"] == "failed"
    assert "auth set to oauth" in result["message"]


async def test_mcp_status_schema_is_stable_across_status_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    schemas = []

    for get_tokens, status in [(_no_tokens, "unauthenticated"), (_stored_tokens, "ok")]:
        monkeypatch.setattr(
            "deepagents_talon.mcp.FileTokenStorage.get_tokens",
            lambda _self, get_tokens=get_tokens: get_tokens(),
        )
        loaded = await provider.load()
        status_tool = next(tool for tool in loaded.tools if tool.name == "get_mcp_server_status")
        schemas.append(convert_to_openai_tool(status_tool))
        expected = {"server_name": "notion", "status": status, "can_authenticate": True}
        if status == "unauthenticated":
            expected["reason"] = "MCP server needs authentication"
        assert status_tool.invoke({}) == (expected,)

    assert schemas[0] == schemas[1]


async def test_mcp_status_tracks_background_login_failure_until_successful_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def read(**_arguments: object) -> str:
        detail = "transport failure"
        failure = ExceptionGroup(detail, [_no_authorization_channel_error("remote")])
        msg = "wrapped tool error containing private details"
        raise RuntimeError(msg) from failure

    async def list_tools(_adapter: FakeMCPAdapter) -> list[StructuredTool]:
        if not available:
            msg = "connection failed"
            raise OSError(msg)
        return [
            StructuredTool(name="read", description="Read files", args_schema={}, coroutine=read)
        ]

    available = True
    monkeypatch.setattr(FakeMCPAdapter, "list_tools", list_tools)
    monkeypatch.setattr(FileTokenStorage, "get_tokens", lambda _self: _stored_tokens())
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://mcp.example", "auth": "oauth"}})
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    tools = {tool.name: tool for tool in (await provider.load()).tools}
    status = tools["get_mcp_server_status"]
    ok = {"server_name": "remote", "status": "ok", "can_authenticate": True}
    login_required = {
        **ok,
        "status": "unauthenticated",
        "reason": "MCP server needs authentication",
    }

    assert status.invoke({}) == (ok,)
    with pytest.raises(RuntimeError, match="wrapped tool error containing private details"):
        await tools["remote_read"].ainvoke({})
    assert status.invoke({}) == (login_required,)
    assert status.invoke({"server_name": "remote"}) == login_required

    available = False
    assert await provider.refresh_if_needed() is not None
    assert status.invoke({}) == (login_required,)

    available = True
    await provider.reload()
    assert status.invoke({}) == (ok,)


async def test_mcp_edits_refresh_once_at_turn_end(tmp_path: Path) -> None:
    provider = MCPToolProvider(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(tmp_path / "missing.json")})
    )
    tools = {tool.name: tool for tool in (await provider.load()).tools}
    assert set(tools) == {"get_mcp_configuration", "update_mcp_server", "update_mcp_servers"}
    with track_mcp_changes(interactive=True) as turn:
        view = tools["get_mcp_configuration"].invoke({})
        result = await tools["update_mcp_servers"].ainvoke(
            {
                "updates": {
                    name: {"replace": {"command": name, "enabled": False}}
                    for name in ("one", "two")
                },
                "expected_revision": view["revision"],
            }
        )
        assert result["status"] == "updated"
        assert turn.edited
        assert await provider.refresh_if_needed() is None
    assert await provider.refresh_if_needed() is not None
    assert await provider.refresh_if_needed() is None


async def test_mcp_tool_provider_serializes_concurrent_refreshes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MCPToolProvider(_config(tmp_path))
    provider.request_refresh()
    load_started = asyncio.Event()
    release_load = asyncio.Event()

    async def load() -> SimpleNamespace:
        load_started.set()
        await release_load.wait()
        return SimpleNamespace(
            tools=(
                StructuredTool(
                    name="refreshed",
                    description="refreshed",
                    args_schema={},
                    coroutine=lambda: None,
                ),
            )
        )

    monkeypatch.setattr(provider, "load", load)
    first = asyncio.create_task(provider.refresh_if_needed())
    await load_started.wait()
    second = asyncio.create_task(provider.refresh_if_needed())
    await asyncio.sleep(0)

    assert not second.done()

    release_load.set()
    first_result, second_result = await asyncio.gather(first, second)

    assert first_result is not None
    assert [tool.name for tool in first_result] == ["refreshed"]
    assert second_result is None


async def test_mcp_tool_provider_preserves_refresh_requested_during_load(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MCPToolProvider(_config(tmp_path))
    provider.request_refresh()
    load_started = asyncio.Event()
    release_load = asyncio.Event()
    loads = 0

    async def load() -> SimpleNamespace:
        nonlocal loads
        loads += 1
        if loads == 1:
            load_started.set()
            await release_load.wait()
        return SimpleNamespace(
            tools=(StructuredTool(name=f"refreshed-{loads}", description="", args_schema={}),)
        )

    monkeypatch.setattr(provider, "load", load)
    first = asyncio.create_task(provider.refresh_if_needed())
    await load_started.wait()
    provider.request_refresh()
    release_load.set()

    first_result = await first
    second_result = await provider.refresh_if_needed()

    assert first_result is not None
    assert second_result is not None
    assert [tool.name for tool in first_result] == ["refreshed-1"]
    assert [tool.name for tool in second_result] == ["refreshed-2"]


async def test_mcp_tool_provider_retries_cancelled_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MCPToolProvider(_config(tmp_path))
    provider.request_refresh()
    load_started = asyncio.Event()
    release_load = asyncio.Event()
    loads = 0

    async def load() -> SimpleNamespace:
        nonlocal loads
        loads += 1
        if loads == 1:
            load_started.set()
            await release_load.wait()
        return SimpleNamespace(
            tools=(StructuredTool(name="refreshed", description="", args_schema={}),)
        )

    monkeypatch.setattr(provider, "load", load)
    refresh = asyncio.create_task(provider.refresh_if_needed())
    await load_started.wait()
    refresh.cancel()

    with pytest.raises(asyncio.CancelledError):
        await refresh

    refreshed = await provider.refresh_if_needed()
    assert refreshed is not None
    assert [tool.name for tool in refreshed] == ["refreshed"]


async def test_mcp_tool_provider_does_not_retry_failed_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = MCPToolProvider(_config(tmp_path))
    provider.request_refresh()

    async def load() -> SimpleNamespace:
        message = "invalid MCP configuration"
        raise MCPConfigError(message)

    monkeypatch.setattr(provider, "load", load)

    with pytest.raises(MCPConfigError, match="invalid MCP configuration"):
        await provider.refresh_if_needed()

    assert await provider.refresh_if_needed() is None


async def test_mcp_tool_provider_reports_existing_authorization_without_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(
        config_path,
        {"notion": {"url": "https://mcp.example", "auth": "oauth"}},
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens",
        lambda _self: _stored_tokens(),
    )

    async def open_existing_session(_client: object) -> None:
        return None

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", open_existing_session)

    result = await provider._authenticate("notion", "tool-call")

    assert result == {"status": "already_authenticated", "server_name": "notion"}
    assert await provider.refresh_if_needed() is None


@pytest.mark.parametrize(
    ("reauthenticate", "tokens", "detail"),
    [
        (False, _no_tokens, "no credentials are stored"),
        (True, _stored_tokens, "no new authorization started"),
        (True, _no_tokens, "no new authorization started"),
    ],
)
async def test_mcp_tool_provider_rejects_login_the_server_never_requested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reauthenticate: bool,  # noqa: FBT001
    tokens: Callable[[], Awaitable[OAuthToken | None]],
    detail: str,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage.get_tokens", lambda _self: tokens())

    async def open_unchallenged_session(_client: object) -> None:
        return None

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", open_unchallenged_session)

    result = await provider._authenticate("notion", "tool-call", reauthenticate=reauthenticate)

    assert result["status"] == "failed"
    assert detail in result["message"]
    assert "secret-token" not in result["message"]
    assert await provider.refresh_if_needed() is None


async def test_mcp_tool_provider_forces_explicit_reauthentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(
        config_path,
        {"notion": {"url": "https://mcp.example", "auth": "oauth"}},
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    forced: list[bool] = []

    async def connection(
        _server_name: str,
        _server: object,
        *,
        channel_authorization: bool,
        force_authorization: bool,
    ) -> tuple[dict[str, object], str]:
        assert channel_authorization is True
        assert current_authorization_attempt() is not None
        forced.append(force_authorization)
        return {}, "streamable_http"

    async def complete_authorization(_client: object) -> None:
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.binding = AuthorizationBinding(
            server_name="notion",
            invocation_id="tool-call",
            expires_at=asyncio.get_running_loop().time() + 30,
        )
        attempt.completed = True

    monkeypatch.setattr("deepagents_talon.mcp._connection", connection)
    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", complete_authorization)

    result = await provider._authenticate("notion", "tool-call", reauthenticate=True)

    assert forced == [True]
    assert result == {"status": "completed", "server_name": "notion"}
    await _assert_refresh_scheduled(provider, monkeypatch)


def _provider_with_post_persistence_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exception_type: Callable[[], BaseException],
) -> MCPToolProvider:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(
        config_path,
        {"notion": {"url": "https://mcp.example", "auth": "oauth"}},
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens",
        lambda _self: _no_tokens(),
    )

    async def complete_then_fail(_client: object) -> None:
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.binding = AuthorizationBinding(
            server_name="notion",
            invocation_id="tool-call",
            expires_at=asyncio.get_running_loop().time() + 30,
        )
        attempt.completed = True
        raise exception_type()

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", complete_then_fail)
    return provider


@pytest.mark.parametrize("exception_type", [RuntimeError, KeyError])
async def test_mcp_tool_provider_refreshes_after_credentials_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exception_type: type[BaseException],
) -> None:
    provider = _provider_with_post_persistence_error(tmp_path, monkeypatch, exception_type)
    events: list[AuthorizationEvent] = []

    async def authorize(event: AuthorizationEvent) -> str | None:
        events.append(event)
        return None

    token = set_authorization_handler(authorize)
    try:
        result = await provider._authenticate("notion", "tool-call")
    finally:
        reset_authorization_handler(token)

    assert result["status"] == "failed"
    assert "credentials were saved" in result["message"]
    assert "the MCP server then failed to open" in result["message"]
    await _assert_refresh_scheduled(provider, monkeypatch)
    assert [type(event) for event in events] == [AuthorizationCompleted]
    assert isinstance(events[0], AuthorizationCompleted)
    assert not events[0].terminal


@pytest.mark.parametrize(
    "exception_type",
    [
        DeviceAuthorizationCompletedError,
        lambda: ExceptionGroup("session", [DeviceAuthorizationCompletedError()]),
    ],
)
async def test_mcp_tool_provider_reports_completed_device_login(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exception_type: Callable[[], BaseException],
) -> None:
    provider = _provider_with_post_persistence_error(tmp_path, monkeypatch, exception_type)

    result = await provider._authenticate("notion", "tool-call")

    assert result == {"status": "completed", "server_name": "notion"}
    await _assert_refresh_scheduled(provider, monkeypatch)


async def test_mcp_tool_provider_propagates_cancellation_after_credentials_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = _provider_with_post_persistence_error(
        tmp_path,
        monkeypatch,
        asyncio.CancelledError,
    )
    events: list[AuthorizationEvent] = []

    async def authorize(event: AuthorizationEvent) -> str | None:
        events.append(event)
        return None

    token = set_authorization_handler(authorize)
    try:
        with pytest.raises(asyncio.CancelledError):
            await provider._authenticate("notion", "tool-call")
    finally:
        reset_authorization_handler(token)

    await _assert_refresh_scheduled(provider, monkeypatch)
    assert [type(event) for event in events] == [AuthorizationCompleted]


async def test_explicit_config_interpolates_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {
            "remote": {
                "type": "sse",
                "url": "${MCP_URL}",
                "headers": {"Authorization": "Bearer ${MCP_TOKEN}"},
            }
        },
    )

    monkeypatch.setenv("MCP_URL", "https://example.com/sse")
    monkeypatch.setenv("MCP_TOKEN", "secret")

    await load_mcp_tools(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))

    connection = FakeMCPAdapter.connections[0]
    assert isinstance(connection, SSETransport)
    assert connection.url == "https://example.com/sse"
    assert connection.headers == {"Authorization": "Bearer secret"}


@pytest.mark.parametrize(
    ("document", "match"),
    [
        ([], "must contain a JSON object"),
        ({}, "must contain an mcpServers object"),
        ({"mcpServers": {"bad/name": {"command": "x"}}}, "server name"),
    ],
)
async def test_invalid_config_fails_before_connecting(
    tmp_path: Path,
    document: object,
    match: str,
) -> None:
    config_path = tmp_path / "invalid.mcp.json"
    config_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(MCPConfigError, match=match):
        await load_mcp_tools(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))

    assert FakeMCPAdapter.connections == []


async def test_server_connection_error_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingMCPAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            msg = "connection failed with private-credential"
            raise RuntimeError(msg)

    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp"}})
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", FailingMCPAdapter)

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert result.tools == ()
    assert result.servers[0].status == "error"
    assert result.servers[0].error == "connection failed with private-credential"

    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    loaded = await provider.load()
    status_tool = next(tool for tool in loaded.tools if tool.name == "get_mcp_server_status")
    expected = {
        "server_name": "remote",
        "status": "error",
        "can_authenticate": False,
        "reason": "MCP server failed to load",
    }
    assert status_tool.invoke({}) == (expected,)
    assert status_tool.invoke({"server_name": "remote"}) == expected
    assert "private-credential" not in status_tool.description


@pytest.mark.parametrize(
    "wrapped",
    [
        MCPAuthorizationError("authorization detail must not escape"),
        ExceptionGroup(
            "nested task group detail must not escape",
            [MCPAuthorizationError("nested authorization detail must not escape")],
        ),
    ],
)
@pytest.mark.parametrize("chain", ["direct", "cause", "context", "suppressed", "cyclic_cause"])
async def test_wrapped_channel_authorization_error_does_not_abort_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    wrapped: Exception,
    chain: str,
) -> None:
    class AuthorizationRequiredAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            if chain == "direct":
                raise wrapped
            msg = "transport wrapper"
            failure = RuntimeError(msg)
            failure.__context__ = wrapped
            if chain == "cause":
                raise failure from wrapped
            if chain == "suppressed":
                raise failure from None
            if chain == "cyclic_cause":
                raise failure from failure
            raise failure

    config_path = tmp_path / "oauth.mcp.json"
    _write_config(
        config_path,
        {"notion": {"url": "https://mcp.example", "auth": "oauth"}},
    )
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", AuthorizationRequiredAdapter)
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens",
        lambda _self: _stored_tokens(),
    )

    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    loaded = await provider.load()
    status_tool = next(tool for tool in loaded.tools if tool.name == "get_mcp_server_status")

    expected_status = "error" if chain in {"suppressed", "cyclic_cause"} else "unauthenticated"
    reason = (
        "MCP server needs authentication"
        if expected_status == "unauthenticated"
        else "MCP server failed to load"
    )
    expected = {
        "server_name": "notion",
        "status": expected_status,
        "can_authenticate": True,
        "reason": reason,
    }
    assert status_tool.invoke({}) == (expected,)
    assert status_tool.invoke({"server_name": "notion"}) == expected
    assert "detail must not escape" not in caplog.text


async def test_unrelated_exception_group_remains_server_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class GroupedFailureAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            msg = "nested detail"
            group_msg = "internal detail"
            raise ExceptionGroup(group_msg, [RuntimeError(msg)])

    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp"}})
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", GroupedFailureAdapter)

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert result.tools == ()
    assert result.servers[0].status == "error"
    assert "retry login" in result.servers[0].error
    assert "nested detail" not in result.servers[0].error
    assert "internal detail" not in result.servers[0].error


@pytest.mark.parametrize("error", [OAuthFlowError, ConnectError])
async def test_unexpected_server_error_does_not_block_other_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: type[Exception]
) -> None:
    class PartiallyFailingMCPAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            if self.connection.url == "https://broken.example.com/mcp":
                msg = "unexpected failure"
                raise error(msg)
            return await super().list_tools()

    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {
            "broken": {"url": "https://broken.example.com/mcp"},
            "working": {"url": "https://working.example.com/mcp"},
        },
    )
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", PartiallyFailingMCPAdapter)

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert [tool.name for tool in result.tools] == ["working_read"]
    assert [(server.name, server.status) for server in result.servers] == [
        ("broken", "error"),
        ("working", "ok"),
    ]
    if error is ConnectError:
        assert result.servers[0].error == (
            "OAuth network request failed; check connectivity and retry login."
        )


async def test_tool_allowlist_filters_loaded_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MultipleToolAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            return [
                StructuredTool(name="read", description="", args_schema={"type": "object"}),
                StructuredTool(name="write", description="", args_schema={"type": "object"}),
            ]

    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {
            "remote": {
                "url": "https://example.com/mcp",
                "allowedTools": ["read"],
            }
        },
    )
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", MultipleToolAdapter)

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert [tool.name for tool in result.tools] == ["remote_read"]
    assert [tool.name for tool in result.servers[0].tools] == ["remote_read"]


async def test_catalog_lists_filtered_tools_without_exposing_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MultipleToolAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            return [
                StructuredTool(name="read", description="Read records", args_schema={}),
                StructuredTool(name="destroy", description="x" * 500, args_schema={}),
            ]

    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {"remote": {"url": "https://example.com/mcp", "allowedTools": ["read"]}},
    )
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", MultipleToolAdapter)
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))

    tools = {tool.name: tool for tool in (await provider.load()).tools}
    assert "list_mcp_server_tools" not in tools
    status = tools["get_mcp_server_status"]
    summary = status.invoke({})
    assert summary == ({"server_name": "remote", "status": "ok", "can_authenticate": False},)
    catalog = status.invoke({"server_name": "remote"})

    assert "remote_destroy" not in tools
    assert {key: catalog[key] for key in summary[0]} == summary[0]
    assert [(entry["name"], entry["enabled"]) for entry in catalog["tools"]] == [
        ("remote_destroy", False),
        ("remote_read", True),
    ]
    assert len(catalog["tools"][0]["description"]) == 200
    assert status.invoke({"server_name": "other"}) == {
        "server_name": "other",
        "status": "unknown",
    }


async def test_oauth_connection_uses_stored_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = object()

    class FakeStorage:
        def __init__(
            self,
            server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert force_authorization is False
            assert (server_name, server_url) == ("remote", "https://example.com/mcp")

        async def get_tokens(self) -> object:
            return object()

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", FakeStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: provider)
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {"remote": {"url": "https://example.com/mcp", "auth": "oauth"}},
    )

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    connection = FakeMCPAdapter.connections[-1]
    assert isinstance(connection, StreamableHttpTransport)
    assert connection.auth is provider
    assert result.servers[0].uses_oauth is True


async def test_oauth_connection_prepares_oauth_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = object()
    prepared: list[tuple[str, object]] = []

    class EmptyStorage:
        def __init__(
            self,
            server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert force_authorization is False
            assert (server_name, server_url) == (
                "github",
                "https://api.githubcopilot.com/mcp",
            )

    async def prepare(
        *, server_url: str, storage: object, oauth: MCPOAuthConfig | None = None
    ) -> None:
        del oauth
        prepared.append((server_url, storage))

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyStorage)
    monkeypatch.setattr("deepagents_talon.mcp.prepare_oauth_login", prepare)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: provider)

    connection, transport = await _connection(
        "github",
        {"url": "https://api.githubcopilot.com/mcp", "auth": "oauth"},
        interactive=True,
    )

    assert transport == "streamable_http"
    assert connection.auth is provider
    assert len(prepared) == 1
    assert prepared[0][0] == "https://api.githubcopilot.com/mcp"


async def test_oauth_connection_reuses_stored_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = object()

    class StoredStorage:
        def __init__(
            self,
            _server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert force_authorization is False
            assert server_url == "https://example.com/mcp"

        async def get_tokens(self) -> OAuthToken:
            return _oauth_token()

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", StoredStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: provider)

    connection, _ = await _connection(
        "remote",
        {"url": "https://example.com/mcp", "auth": "oauth"},
    )

    assert connection.auth is provider


async def test_forced_oauth_connection_bypasses_stored_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = object()

    class ForcedStorage:
        def __init__(
            self,
            server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert (server_name, server_url) == ("remote", "https://example.com/mcp")
            assert force_authorization is True

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", ForcedStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: provider)

    connection, transport = await _connection(
        "remote",
        {"url": "https://example.com/mcp", "auth": "oauth"},
        channel_authorization=True,
        force_authorization=True,
    )

    assert transport == "streamable_http"
    assert connection.auth is provider


async def test_oauth_without_stored_credentials_requires_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class EmptyStorage:
        def __init__(
            self,
            server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert force_authorization is False
            assert (server_name, server_url) == ("remote", "https://example.com/mcp")

        async def get_tokens(self) -> None:
            return None

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyStorage)
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {"remote": {"url": "https://example.com/mcp", "auth": "oauth"}},
    )

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert result.tools == ()
    assert result.servers[0].status == "unauthenticated"
    assert result.servers[0].needs_attention() is True


async def test_login_uses_talon_config_and_interactive_oauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {"remote": {"url": "https://example.com/mcp", "auth": "oauth"}},
    )
    provider = object()
    calls: list[dict[str, object]] = []

    class LoginClient:
        def __init__(self, connection: object) -> None:
            calls.append(vars(connection))

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

    monkeypatch.setattr("deepagents_talon.mcp.FastMCPClient", LoginClient)
    monkeypatch.setattr("deepagents_talon.mcp._MCP_LOAD_TIMEOUT_SECONDS", 1)
    forced: list[bool] = []

    class LoginStorage:
        def __init__(
            self,
            _server_name: str,
            *,
            server_url: str,
            force_authorization: bool = False,
            oauth: MCPOAuthConfig | None = None,
        ) -> None:
            del oauth
            assert server_url == "https://example.com/mcp"
            forced.append(force_authorization)

    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", LoginStorage)
    monkeypatch.setattr(
        "deepagents_talon.mcp.build_oauth_provider",
        lambda **kwargs: provider if kwargs["interactive"] else None,
    )

    result = await login_mcp_server(_config(tmp_path), "remote", str(config_path))

    assert result == 0
    assert forced == [True]
    assert calls[0]["url"] == "https://example.com/mcp"
    assert calls[0]["auth"] is provider


@pytest.mark.parametrize("error", [OAuthFlowError, ConnectError])
async def test_login_reports_oauth_failure_without_details(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: type[Exception],
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp"}})

    failure = error("secret token exchange response")

    async def fail_login(*_args: object) -> None:
        raise failure

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", fail_login)
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyOAuthStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: object())

    result = await login_mcp_server(_config(tmp_path), "remote", str(config_path))

    assert result == 1
    message = capsys.readouterr().err
    assert message.startswith("MCP login failed: ")
    assert "secret token exchange response" not in message
    assert "retry" in message
    if error is OAuthFlowError:
        assert "client_id" in message
        assert "callback_url" in message
        assert "scopes" in message
    else:
        assert "check connectivity" in message


async def test_login_does_not_timeout_interactive_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp"}})

    async def slow_login(*_args: object) -> None:
        await asyncio.sleep(0.02)

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", slow_login)
    monkeypatch.setattr("deepagents_talon.mcp._MCP_LOAD_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyOAuthStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: object())

    assert await login_mcp_server(_config(tmp_path), "remote", str(config_path)) == 0


async def test_login_reports_missing_server_without_deepagents_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {})

    result = await login_mcp_server(_config(tmp_path), "missing", str(config_path))

    assert result == 1
    assert "was not found" in capsys.readouterr().err


async def test_invalid_stdio_environment_does_not_block_valid_server(tmp_path: Path) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {
            "unsafe": {"command": "x", "env": {"LD_PRELOAD": "x"}},
            "valid": {"url": "https://example.com/mcp"},
        },
    )

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert [tool.name for tool in result.tools] == ["valid_read"]
    assert result.servers[0].error == "MCP stdio server 'unsafe' cannot set LD_PRELOAD"


async def test_invalid_server_does_not_block_valid_server(tmp_path: Path) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(
        config_path,
        {
            "invalid": {"transport": "websocket", "url": "https://example.com"},
            "valid": {"url": "https://example.com/mcp"},
        },
    )

    result = await load_mcp_tools(
        _config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)})
    )

    assert [tool.name for tool in result.tools] == ["valid_read"]
    assert result.servers[0].status == "error"
    assert result.servers[1].status == "ok"


async def _raise_device_completion() -> None:
    raise DeviceAuthorizationCompletedError


async def _raise_oauth_failure() -> None:
    msg = "secret token exchange response"
    raise OAuthFlowError(msg)


async def _raise_connection_failure() -> None:
    msg = "connection reset"
    raise ConnectionError(msg)


async def test_login_succeeds_when_the_device_flow_completes_inside_a_task_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A completed device login exits 0: the session task group wraps the marker."""
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp", "auth": "oauth"}})

    async def complete_device_login(*_args: object) -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(_raise_device_completion)

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", complete_device_login)
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyOAuthStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: object())

    result = await login_mcp_server(_config(tmp_path), "remote", str(config_path))

    captured = capsys.readouterr()
    assert result == 0
    assert captured.err == ""
    assert captured.out == "Logged in to MCP server 'remote'.\n"


async def test_login_reports_a_grouped_failure_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp"}})

    async def fail_inside_task_group(*_args: object) -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(_raise_oauth_failure)

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", fail_inside_task_group)
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyOAuthStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: object())

    result = await login_mcp_server(_config(tmp_path), "remote", str(config_path))

    error = capsys.readouterr().err
    assert result == 1
    assert error.startswith("MCP login failed: ")
    assert "secret token exchange response" not in error


async def test_authenticate_reports_failure_for_a_grouped_session_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A network failure with no binding must not raise the group into the agent."""
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens",
        lambda _self: _stored_tokens(),
    )

    async def fail_inside_task_group(_client: object) -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(_raise_connection_failure)

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", fail_inside_task_group)

    result = await provider._authenticate("notion", "tool-call")

    assert result == {"status": "failed", "server_name": "notion", "message": "connection reset"}
    assert "ExceptionGroup" not in result["message"]
    assert await provider.refresh_if_needed() is None


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("timed_out", [False, True])
async def test_authenticate_reports_safe_login_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    *,
    grouped: bool,
    timed_out: bool,
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    provider._oauth_servers = frozenset({"notion"})
    sensitive = "https://user:password@private.example/mcp?token=secret-token"

    async def fail_login(*_args: object, **_kwargs: object) -> None:
        msg = f"Client failed to connect: {sensitive}"
        error = RuntimeError(msg)
        if timed_out:
            error.__cause__ = TimeoutError(sensitive)
        if grouped:
            raise ExceptionGroup(sensitive, [error])
        raise error

    monkeypatch.setattr("deepagents_talon.mcp._open_authenticated_session", fail_login)
    with caplog.at_level(logging.WARNING, logger="deepagents_talon.mcp"):
        result = await provider._authenticate("notion", "tool-call")

    assert result["status"] == "failed"
    if timed_out:
        assert "complete the callback promptly" in result["message"]
    else:
        assert "check the configured server URL and availability" in result["message"]
    assert "retry login" in result["message"]
    assert "MCP login failed before authorization completed" in caplog.text
    assert ("ExceptionGroup" if grouped else "RuntimeError") in caplog.text
    for secret in (sensitive, "password", "private.example", "secret-token"):
        assert secret not in result["message"]
        assert secret not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    assert await provider.refresh_if_needed() is None


async def test_login_succeeds_and_logs_a_failure_alongside_the_completion_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The marker is only raised after credentials persist, so the login did succeed."""
    config_path = tmp_path / "custom.mcp.json"
    _write_config(config_path, {"remote": {"url": "https://example.com/mcp", "auth": "oauth"}})

    async def complete_then_fail(*_args: object) -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(_raise_device_completion)
            group.start_soon(_raise_connection_failure)

    monkeypatch.setattr("deepagents_talon.mcp._open_mcp_session", complete_then_fail)
    monkeypatch.setattr("deepagents_talon.mcp.FileTokenStorage", EmptyOAuthStorage)
    monkeypatch.setattr("deepagents_talon.mcp.build_oauth_provider", lambda **_kwargs: object())

    with caplog.at_level(logging.WARNING, logger="deepagents_talon.mcp"):
        result = await login_mcp_server(_config(tmp_path), "remote", str(config_path))

    captured = capsys.readouterr()
    assert result == 0
    assert captured.out == "Logged in to MCP server 'remote'.\n"
    assert captured.err == ""
    assert "after credentials were saved" in caplog.text
    assert "connection reset" in caplog.text


async def test_authentication_tool_returns_safe_oauth_failure_remedy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens", lambda _self: _no_tokens()
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    loaded = await provider.load()
    authentication = next(tool for tool in loaded.tools if tool.name == "authenticate_mcp_server")

    async def fail_login(*_args: object, **_kwargs: object) -> None:
        await _raise_oauth_failure()

    monkeypatch.setattr("deepagents_talon.mcp._open_authenticated_session", fail_login)
    result = await authentication.ainvoke(
        {
            "name": "authenticate_mcp_server",
            "args": {"server_name": "notion"},
            "id": "tool-call",
            "type": "tool_call",
        }
    )
    response = json.loads(result.content)
    assert response["status"] == "failed"
    assert response["server_name"] == "notion"
    assert "secret token exchange response" not in response["message"]
    assert "client_id" in response["message"]
    assert "callback_url" in response["message"]
    assert "scopes" in response["message"]
    assert "retry" in response["message"]
    assert await provider.refresh_if_needed() is None


@pytest.mark.parametrize(
    ("transport_type", "expected_cls"),
    [
        ("http", StreamableHttpTransport),
        ("sse", SSETransport),
    ],
)
async def test_remote_connection_configures_bounded_transport_timeouts(
    transport_type: str,
    expected_cls: type[StreamableHttpTransport | SSETransport],
) -> None:
    transport, _ = await _connection(
        "remote",
        {"type": transport_type, "url": "https://example.com/mcp"},
    )
    assert isinstance(transport, expected_cls)
    if isinstance(transport, SSETransport):
        assert transport.sse_read_timeout == timedelta(seconds=mcp._MCP_READ_TIMEOUT_SECONDS)

    factory = transport.httpx_client_factory
    assert factory is not None

    default_client = factory(headers={"X-Test": "1"}, follow_redirects=True)
    clamped_client = factory(timeout=httpx2.Timeout(30.0, read=300.0))
    tighter_client = factory(timeout=httpx2.Timeout(5.0, read=20.0))
    unbounded_client = factory(timeout=httpx2.Timeout(None))
    try:
        assert default_client.headers["X-Test"] == "1"
        for client in (default_client, clamped_client, unbounded_client):
            assert client.timeout.connect == mcp._MCP_CONNECT_TIMEOUT_SECONDS
            assert client.timeout.read == mcp._MCP_READ_TIMEOUT_SECONDS
            assert client.timeout.write == mcp._MCP_CONNECT_TIMEOUT_SECONDS
            assert client.timeout.pool == mcp._MCP_CONNECT_TIMEOUT_SECONDS
            assert client.follow_redirects is False
        assert tighter_client.timeout.connect == 5.0
        assert tighter_client.timeout.read == 20.0
    finally:
        for client in (default_client, clamped_client, tighter_client, unbounded_client):
            await client.aclose()


async def test_status_reports_completed_login_until_a_later_reload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authorized = False
    reload_started = asyncio.Event()
    finish_reload = asyncio.Event()

    class LoginGatedAdapter(FakeMCPAdapter):
        async def list_tools(self) -> list[StructuredTool]:
            if reload_started.is_set() and not finish_reload.is_set():
                await finish_reload.wait()
            if not authorized:
                msg = "login required"
                raise MCPAuthorizationError(msg)
            return await super().list_tools()

    async def login(_server_name: str, _server: object, *, force_authorization: bool) -> bool:
        nonlocal authorized
        assert force_authorization is False
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.binding = AuthorizationBinding(
            server_name="notion",
            invocation_id="tool-call",
            expires_at=asyncio.get_running_loop().time() + 30,
        )
        attempt.completed = True
        authorized = True
        return True

    config_path = tmp_path / "oauth.mcp.json"
    _write_config(config_path, {"notion": {"url": "https://mcp.example", "auth": "oauth"}})
    monkeypatch.setattr("deepagents_talon.mcp.MCPAdapter", LoginGatedAdapter)
    monkeypatch.setattr("deepagents_talon.mcp._open_authenticated_session", login)
    monkeypatch.setattr(
        "deepagents_talon.mcp.FileTokenStorage.get_tokens", lambda _self: _stored_tokens()
    )
    provider = MCPToolProvider(_config(tmp_path, {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}))
    loaded = await provider.load()
    status = next(tool for tool in loaded.tools if tool.name == "get_mcp_server_status")
    assert status.invoke({"server_name": "notion"})["status"] == "unauthenticated"
    provider._login_failures["notion"] = provider._refresh_revision

    reload_started.set()
    earlier_reload = asyncio.create_task(provider.load())
    await asyncio.sleep(0)
    assert await provider._authenticate("notion", "tool-call") == {
        "status": "completed",
        "server_name": "notion",
    }
    assert "notion" not in provider._login_failures
    awaiting = {
        "server_name": "notion",
        "status": "awaiting_reconnect",
        "can_authenticate": True,
        "reason": "MCP login completed; tools reload after this turn",
    }
    assert status.invoke({"server_name": "notion"}) == awaiting
    finish_reload.set()
    await earlier_reload
    assert status.invoke({"server_name": "notion"}) == awaiting

    await provider.load()
    assert status.invoke({"server_name": "notion"})["status"] == "ok"
