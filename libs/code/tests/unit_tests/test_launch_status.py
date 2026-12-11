"""Tests for the launch status shared by the server and interactive client."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_code import server_graph
from deepagents_code.launch_status import (
    LaunchStatus,
    LaunchStatusSnapshot,
    RuntimeBuildError,
    public_status_error,
    sanitize_status_error,
)
from deepagents_code.mcp_tools import ExternalErrorText, MCPServerInfo, MCPToolInfo
from deepagents_code.model_metadata import ModelMetadata

if TYPE_CHECKING:
    from collections.abc import Callable


def _metadata() -> ModelMetadata:
    return ModelMetadata("claude-sonnet-4-5", "anthropic", 200_000, frozenset())


def _parse(status: LaunchStatus) -> LaunchStatusSnapshot:
    return LaunchStatusSnapshot.from_payload(json.loads(json.dumps(status.snapshot())))


_HEALTHY_CONFIG = "deepagents_code.configuration.service.require_healthy_managed_config"


class TestLaunchStatus:
    def test_progress_then_final_server_list(self) -> None:
        status = LaunchStatus()
        status.mcp_discovery_started(["notion", "b"])
        status.mcp_server_settled()

        pending = _parse(status)
        assert (pending.mcp_state, pending.mcp_settled, pending.mcp_total) == (
            "pending",
            1,
            2,
        )
        assert pending.servers is None

        server = MCPServerInfo(
            name="notion",
            transport="http",
            tools=(MCPToolInfo("search", "Search"),),
            duration_ms=40,
        )
        status.mcp_finished([server])
        status.runtime_ready()

        final = _parse(status)
        assert final.mcp_terminal
        assert final.runtime_state == "ready"
        assert final.servers == [server]
        assert [s.duration_ms for s in final.servers or []] == [40]
        assert final.is_newer_than(pending)
        assert not pending.is_newer_than(final)
        assert _parse(LaunchStatus()).is_newer_than(final)

    def test_runtime_failure_settles_pending_mcp(self) -> None:
        status = LaunchStatus()
        status.runtime_failed("ValueError: bad tools")

        snapshot = _parse(status)

        assert snapshot.runtime_state == "failed"
        assert snapshot.mcp_state == "failed"

    @pytest.mark.parametrize(
        ("release", "expected"),
        [
            (lambda s: s.publish_model(_metadata(), deferred_failures=True), True),
            (lambda s: s.runtime_failed("RuntimeError: boom"), False),
        ],
    )
    async def test_model_waiters_are_released(
        self, release: Callable[[LaunchStatus], None], expected: bool
    ) -> None:
        status = LaunchStatus()
        waiter = asyncio.create_task(status.wait_for_model())
        await asyncio.sleep(0)
        assert not waiter.done()

        release(status)

        result = await asyncio.wait_for(waiter, timeout=1)
        assert (result == _metadata()) is expected

    def test_model_wait_works_on_a_second_event_loop(self) -> None:
        status = LaunchStatus()

        async def wait_briefly() -> None:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(status.wait_for_model(), timeout=0.01)

        asyncio.run(wait_briefly())
        status.publish_model(_metadata(), deferred_failures=True)

        assert asyncio.run(status.wait_for_model()) == _metadata()


class TestRuntimeFactory:
    """The launch runtime factory reports into the launch status."""

    async def test_failure_after_readiness_is_recorded_not_fatal(self) -> None:
        status = LaunchStatus()
        calls = 0

        async def build() -> server_graph.ServerRuntime:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0)
            status.publish_model(_metadata(), deferred_failures=True)
            msg = "interpreter_ptc names unknown tools"
            raise ValueError(msg)

        factory = server_graph._build_runtime_factory(build, status=status)
        with patch(_HEALTHY_CONFIG):
            for _ in range(2):
                with pytest.raises(RuntimeBuildError, match="interpreter_ptc"):
                    await factory()

        assert calls == 1
        assert status.runtime_state == "failed"

    @pytest.mark.parametrize("published", [None, False])
    async def test_other_failures_still_exit(self, published: bool | None) -> None:
        """Failing before the model is ready, or headless, still exits."""
        status = LaunchStatus()

        async def build() -> server_graph.ServerRuntime:
            await asyncio.sleep(0)
            if published is not None:
                status.publish_model(_metadata(), deferred_failures=published)
            msg = "sandbox failed"
            raise RuntimeError(msg)

        factory = server_graph._build_runtime_factory(build, status=status)
        with patch(_HEALTHY_CONFIG), pytest.raises(SystemExit):
            await factory()

    async def test_success_marks_the_runtime_ready(self) -> None:
        status = LaunchStatus()
        runtime = server_graph.ServerRuntime(object(), MagicMock(), MagicMock())
        factory = server_graph._build_runtime_factory(
            AsyncMock(return_value=runtime), status=status
        )
        with patch(_HEALTHY_CONFIG):
            assert await factory() is runtime

        assert status.runtime_state == "ready"

    def test_equivalent_cached_runtime_settles_the_launch_status(self) -> None:
        status = LaunchStatus()
        runtime = server_graph.ServerRuntime(
            object(),
            MagicMock(),
            MagicMock(),
            mcp_server_info=[],
            model_metadata=_metadata(),
        )
        with patch.object(server_graph, "LAUNCH_STATUS", status):
            server_graph._adopt_cached_launch_runtime(runtime)

        assert status.model_metadata == _metadata()
        assert status.mcp_state == "settled"
        assert status.runtime_state == "ready"

    async def test_launch_failure_is_shared_with_matching_workspace_requests(
        self,
    ) -> None:
        """Workspace requests reuse the launch failure instead of rebuilding."""
        binding = SimpleNamespace(
            workspace_id="w", runtime_fingerprint="r", config_fingerprint="c"
        )
        config = MagicMock(sandbox_type=None)
        config.runtime_fingerprint.return_value = "r"
        make = AsyncMock()
        with (
            patch.object(server_graph.ServerConfig, "from_env", return_value=config),
            patch.object(
                server_graph,
                "_default_workspace_binding",
                AsyncMock(return_value=binding),
            ),
            patch.object(server_graph, "_claim_sandbox_workspace"),
            patch.object(
                server_graph,
                "_get_runtime",
                AsyncMock(side_effect=RuntimeBuildError("ValueError: bad tools")),
            ),
            patch.object(
                server_graph,
                "_resolve_bound_workspace_config",
                AsyncMock(return_value=config),
            ),
            patch.object(server_graph, "_make_graphs", make),
            patch.dict(server_graph._failed_workspace_runtimes, clear=True),
        ):
            with pytest.raises(RuntimeBuildError):
                await server_graph.get_server_runtime()
            with pytest.raises(RuntimeBuildError, match="bad tools"):
                await server_graph._workspace_runtime(binding)  # ty: ignore[invalid-argument-type]

        make.assert_not_called()


class TestStartupModelMetadata:
    async def test_returns_before_the_runtime_build_finishes(self) -> None:
        """Readiness needs only the model, not MCP discovery or graph assembly."""
        status = LaunchStatus()
        release = asyncio.Event()

        async def slow_build() -> object:
            status.publish_model(_metadata(), deferred_failures=True)
            await release.wait()
            return object()

        with (
            patch.object(server_graph, "LAUNCH_STATUS", status),
            patch.object(server_graph, "_launch_build", None),
            patch.object(server_graph, "get_server_runtime", slow_build),
        ):
            metadata = await asyncio.wait_for(
                server_graph.startup_model_metadata(), timeout=2
            )
            build = server_graph._launch_build
            assert build is not None
            assert not build.done()
            release.set()
            await build

        assert metadata == _metadata()

    async def test_raises_when_the_build_failed_first(self) -> None:
        status = LaunchStatus()
        status.runtime_failed("RuntimeError: no model")
        with (
            patch.object(server_graph, "LAUNCH_STATUS", status),
            pytest.raises(RuntimeBuildError, match="no model"),
        ):
            await server_graph.startup_model_metadata()

    async def test_wakes_when_the_build_is_cancelled(self) -> None:
        status = LaunchStatus()
        started = asyncio.Event()

        async def hung_build() -> object:
            started.set()
            await asyncio.Event().wait()
            return object()

        with (
            patch.object(server_graph, "LAUNCH_STATUS", status),
            patch.object(server_graph, "_launch_build", None),
            patch.object(server_graph, "get_server_runtime", hung_build),
        ):
            request = asyncio.create_task(server_graph.startup_model_metadata())
            await started.wait()
            build = server_graph._launch_build
            assert build is not None
            build.cancel()
            with pytest.raises(RuntimeBuildError):
                await asyncio.wait_for(request, timeout=2)


async def test_status_route_serves_the_launch_snapshot() -> None:
    from deepagents_code import launch_status, model_api

    status = LaunchStatus()
    status.mcp_discovery_started(["a", "b"])
    local = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    remote = SimpleNamespace(client=SimpleNamespace(host="203.0.113.7"))
    with patch.object(launch_status, "LAUNCH_STATUS", status):
        response = await model_api.launch_mcp_status(local)  # ty: ignore[invalid-argument-type]
        forbidden = await model_api.launch_mcp_status(remote)  # ty: ignore[invalid-argument-type]

    assert forbidden.status_code == 403
    body = json.loads(bytes(response.body))
    assert body["version"] == 1
    assert body["mcp"] == {
        "state": "pending",
        "error": None,
        "total": 2,
        "settled": 0,
        "servers": None,
    }


_TIMEOUT_MESSAGE = (
    "MCP server 'slow' did not finish connecting and listing its tools within 5s. "
    "Raise `startupTimeout` for this server in its MCP config, or "
    "`[mcp].startup_timeout` in config.toml (DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT)."
)


class TestPublicErrors:
    """Only dcode's own guidance crosses the status route; the rest is categorized."""

    @pytest.mark.parametrize(
        ("raw", "status", "expected"),
        [
            # Third-party text: a category built from safe fields only.
            (
                ExternalErrorText(Exception("ENOENT: /workspace/acme/private/x.json")),
                "error",
                "Could not connect. ",
            ),
            (
                ExternalErrorText(
                    Exception("failed: https://internal.example.test/tenant/id/mcp")
                ),
                "error",
                "Could not connect. ",
            ),
            (
                ExternalErrorText(Exception("Authorization: Token SyntheticLetters")),
                "error",
                "Could not connect. ",
            ),
            (
                ExternalErrorText(
                    Exception(
                        "MCP server 'slow' did not finish connecting and listing its "
                        "tools within 5s. Failed to read /workspace/private.json"
                    )
                ),
                "error",
                "Could not connect. ",
            ),
            (
                ExternalErrorText(
                    Exception("httpx.ConnectError: [Errno 111] Connection refused")
                ),
                "error",
                "Could not connect (ConnectError: Connection refused).",
            ),
            (
                ExternalErrorText(
                    Exception("[Errno 2] No such file or directory: 'npx'")
                ),
                "error",
                "Could not connect (No such file or directory: npx).",
            ),
            (
                "ConnectError: https://user:pw@host.example/mcp?token=abc\nTrace",
                None,
                "Could not connect (ConnectError).",
            ),
            # dcode's own guidance: kept, with locations shortened.
            (
                "Server 'gh' 'startupTimeout' must be between 1 and 600 seconds",
                "error",
                "Server 'gh' 'startupTimeout' must be between 1 and 600 seconds",
            ),
            (
                "/home/a/proj/.mcp.json: Server 'x' missing required field 'command'",
                "error",
                ".mcp.json: Server 'x' missing required field 'command'",
            ),
            ("Not approved for this project.", "untrusted", "Not approved"),
            (_TIMEOUT_MESSAGE, "error", _TIMEOUT_MESSAGE),
        ],
    )
    def test_public_status_error(
        self, raw: str, status: str | None, expected: str
    ) -> None:
        error = public_status_error(raw, status=status)

        assert error is not None
        assert error.startswith(expected)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ('bad {"api_key": "sk-1"}', 'bad {"api_key": "***"}'),
            ("Authorization: token ghp_abc123456789", "Authorization: token ***"),
            ("access token has expired", "access token has expired"),
            ("https://api.example.com/home/v1", "https://api.example.com/home/v1"),
        ],
    )
    def test_composed_messages_are_still_redacted(
        self, raw: str, expected: str
    ) -> None:
        assert sanitize_status_error(raw) == expected

    @pytest.mark.parametrize(
        "config",
        [
            {"type": "http", "url": "https://h.example/mcp", "auth": "SyntheticCred"},
            {"type": "SyntheticCred", "url": "https://h.example/mcp"},
        ],
    )
    def test_rejected_config_values_never_reach_the_route(
        self, config: dict[str, str]
    ) -> None:
        """A credential pasted into `auth` or `type` is not echoed by validation."""
        from deepagents_code.mcp_tools import _validate_server_config

        with pytest.raises(ValueError, match="unsupported") as raised:
            _validate_server_config("x", config)
        status = LaunchStatus()
        status.mcp_finished(
            [
                MCPServerInfo(
                    name="x", transport="http", status="error", error=str(raised.value)
                )
            ]
        )

        assert "SyntheticCred" not in json.dumps(status.snapshot())
