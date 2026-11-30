"""Tests for the launch status shared by the server and interactive client."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_code.launch_status import (
    LaunchStatus,
    LaunchStatusSnapshot,
    RuntimeBuildError,
)
from deepagents_code.mcp_tools import MCPServerInfo, MCPToolInfo
from deepagents_code.model_metadata import ModelMetadata


def _metadata() -> ModelMetadata:
    return ModelMetadata("claude-sonnet-4-5", "anthropic", 200_000, frozenset())


def _parse(status: LaunchStatus) -> LaunchStatusSnapshot:
    return LaunchStatusSnapshot.from_payload(json.loads(json.dumps(status.snapshot())))


class TestLaunchStatus:
    def test_progress_is_visible_before_discovery_finishes(self) -> None:
        status = LaunchStatus()
        status.mcp_discovery_started(["a", "b", "c"])
        status.mcp_server_settled("a")

        snapshot = _parse(status)

        assert snapshot.mcp_state == "pending"
        assert not snapshot.mcp_terminal
        assert (snapshot.mcp_settled, snapshot.mcp_total) == (1, 3)
        assert snapshot.servers is None

    def test_settled_snapshot_carries_the_server_list(self) -> None:
        status = LaunchStatus()
        status.mcp_discovery_started(["notion"])
        server = MCPServerInfo(
            name="notion",
            transport="http",
            tools=(MCPToolInfo("search", "Search"),),
            duration_ms=40,
        )
        status.mcp_finished([server])
        status.runtime_ready()

        snapshot = _parse(status)

        assert snapshot.mcp_terminal
        assert snapshot.runtime_state == "ready"
        assert snapshot.servers == [server]

    def test_disabled_mcp_is_terminal_without_servers(self) -> None:
        status = LaunchStatus()
        status.mcp_disabled()

        snapshot = _parse(status)

        assert snapshot.mcp_state == "disabled"
        assert snapshot.mcp_terminal

    def test_runtime_failure_settles_pending_mcp(self) -> None:
        status = LaunchStatus()
        status.runtime_failed("ValueError: bad tools")

        snapshot = _parse(status)

        assert snapshot.runtime_state == "failed"
        assert snapshot.runtime_error is not None
        assert snapshot.runtime_error.startswith(
            "The agent failed to build (ValueError)"
        )
        assert snapshot.mcp_state == "failed"

    def test_newer_revisions_replace_older_ones_within_an_epoch(self) -> None:
        status = LaunchStatus()
        older = _parse(status)
        status.mcp_discovery_started(["a"])
        newer = _parse(status)

        assert newer.is_newer_than(older)
        assert not older.is_newer_than(newer)
        assert not newer.is_newer_than(newer)

    def test_a_new_epoch_always_wins(self) -> None:
        first = LaunchStatus()
        first.mcp_discovery_started(["a"])
        first.mcp_server_settled("a")
        restarted = _parse(LaunchStatus())

        assert restarted.is_newer_than(_parse(first))

    @pytest.mark.parametrize(
        "payload",
        [
            {"version": 99},
            {"version": 1, "epoch": "e", "revision": 0, "runtime": {}, "mcp": {}},
        ],
    )
    def test_unsupported_payloads_are_rejected(self, payload: dict) -> None:
        with pytest.raises(ValueError, match=r"Unsupported|Unknown"):
            LaunchStatusSnapshot.from_payload(payload)

    async def test_model_waiters_are_released_by_publication(self) -> None:
        status = LaunchStatus()
        waiter = asyncio.create_task(status.wait_for_model())
        await asyncio.sleep(0)
        assert not waiter.done()

        status.publish_model(_metadata(), deferred_failures=True)

        assert await asyncio.wait_for(waiter, timeout=1) == _metadata()

    async def test_model_waiters_are_released_by_failure(self) -> None:
        status = LaunchStatus()
        waiter = asyncio.create_task(status.wait_for_model())
        await asyncio.sleep(0)

        status.runtime_failed("RuntimeError: boom")

        assert await asyncio.wait_for(waiter, timeout=1) is None


class TestRuntimeFactory:
    """The launch runtime factory reports into the launch status."""

    async def test_failure_after_readiness_is_recorded_not_fatal(self) -> None:
        from deepagents_code import server_graph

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
        with patch(
            "deepagents_code.configuration.service.require_healthy_managed_config"
        ):
            with pytest.raises(RuntimeBuildError, match="ValueError: interpreter_ptc"):
                await factory()
            with pytest.raises(RuntimeBuildError, match="ValueError: interpreter_ptc"):
                await factory()

        assert calls == 1
        assert status.runtime_state == "failed"
        assert status.runtime_error == "ValueError: interpreter_ptc names unknown tools"

    async def test_failure_before_readiness_still_exits(self) -> None:
        from deepagents_code import server_graph

        status = LaunchStatus()
        factory = server_graph._build_runtime_factory(
            AsyncMock(side_effect=ValueError("bad model")), status=status
        )
        with (
            patch(
                "deepagents_code.configuration.service.require_healthy_managed_config"
            ),
            pytest.raises(SystemExit),
        ):
            await factory()

    async def test_headless_failures_still_exit(self) -> None:
        from deepagents_code import server_graph

        status = LaunchStatus()

        async def build() -> server_graph.ServerRuntime:
            await asyncio.sleep(0)
            status.publish_model(_metadata(), deferred_failures=False)
            msg = "sandbox failed"
            raise RuntimeError(msg)

        factory = server_graph._build_runtime_factory(build, status=status)
        with (
            patch(
                "deepagents_code.configuration.service.require_healthy_managed_config"
            ),
            pytest.raises(SystemExit),
        ):
            await factory()

    async def test_success_marks_the_runtime_ready(self) -> None:
        from deepagents_code import server_graph

        status = LaunchStatus()
        runtime = server_graph.ServerRuntime(object(), MagicMock(), MagicMock())
        factory = server_graph._build_runtime_factory(
            AsyncMock(return_value=runtime), status=status
        )
        with patch(
            "deepagents_code.configuration.service.require_healthy_managed_config"
        ):
            assert await factory() is runtime

        assert status.runtime_state == "ready"


class TestStartupModelMetadata:
    async def test_returns_before_the_runtime_build_finishes(self) -> None:
        """Readiness needs only the model, not MCP discovery or graph assembly."""
        from deepagents_code import server_graph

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
        from deepagents_code import server_graph

        status = LaunchStatus()
        status.runtime_failed("RuntimeError: no model")
        with (
            patch.object(server_graph, "LAUNCH_STATUS", status),
            pytest.raises(RuntimeBuildError, match="no model"),
        ):
            await server_graph.startup_model_metadata()


async def test_status_route_serves_the_launch_snapshot() -> None:
    from types import SimpleNamespace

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


class TestFailureAndRecovery:
    def test_runtime_errors_cross_the_route_as_categories(self) -> None:
        status = LaunchStatus()
        status.runtime_failed(
            "ConnectError: https://user:pw@host.example/mcp?token=abc failed\nTrace"
        )

        error = status.snapshot()["runtime"]["error"]

        assert error.startswith("The agent failed to build (ConnectError).")
        assert "host.example" not in error
        assert "server log" in error

    @pytest.mark.parametrize(
        "raw",
        [
            "ENOENT: /workspace/acme/private/.mcp.json",
            "connect failed: https://internal.example.test/tenant/private-id/mcp",
            "Authorization: Token SyntheticLettersOnly",
            'bad {"api_key": "sk-1"}',
            (
                "MCP server 'slow' did not finish connecting and listing its tools "
                "within 5s. Failed to read /workspace/demo/private.json"
            ),
        ],
    )
    def test_raw_server_errors_never_cross_the_route(self, raw: str) -> None:
        from deepagents_code.launch_status import public_status_error
        from deepagents_code.mcp_tools import ExternalErrorText

        error = public_status_error(ExternalErrorText(Exception(raw)), status="error")

        assert error is not None
        for fragment in ("workspace", "internal", "Synthetic", "sk-1", "private"):
            assert fragment not in error

    @pytest.mark.parametrize(
        ("raw", "status", "expected"),
        [
            (
                "Server 'gh' 'startupTimeout' must be between 1 and 600 seconds",
                "error",
                "Server 'gh' 'startupTimeout' must be between 1 and 600 seconds",
            ),
            (
                "Command 'uvx' for MCP server 'x' was not found on PATH",
                "error",
                "Command 'uvx' for MCP server 'x' was not found on PATH",
            ),
            (
                "/home/a/proj/.mcp.json: Server 'x' missing required field 'command'",
                "error",
                ".mcp.json: Server 'x' missing required field 'command'",
            ),
            ("Login required.", "unauthenticated", "Login required."),
            (
                "Not approved for this project.",
                "untrusted",
                "Not approved for this project.",
            ),
            (_TIMEOUT_MESSAGE, "error", _TIMEOUT_MESSAGE),
        ],
    )
    def test_actionable_messages_survive(
        self, raw: str, status: str, expected: str
    ) -> None:
        from deepagents_code.launch_status import public_status_error

        error = public_status_error(raw, status=status)

        assert error is not None
        assert error.startswith(expected)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (
                "httpx.ConnectError: [Errno 111] Connection refused",
                "Could not connect (ConnectError: Connection refused).",
            ),
            (
                "Client failed to connect: [Errno 2] No such file or directory: 'npx'",
                "Could not connect (No such file or directory: npx).",
            ),
        ],
    )
    def test_third_party_errors_keep_their_category(
        self, raw: str, expected: str
    ) -> None:
        from deepagents_code.launch_status import public_status_error
        from deepagents_code.mcp_tools import ExternalErrorText

        error = public_status_error(ExternalErrorText(Exception(raw)), status="error")

        assert error is not None
        assert error.startswith(expected)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ('bad {"api_key": "sk-1"}', 'bad {"api_key": "***"}'),
            ("Authorization: token ghp_abc123456789", "Authorization: token ***"),
            ("access token has expired", "access token has expired"),
            ("ENOENT /Users/dariel/p/.mcp.json", "ENOENT ~/p/.mcp.json"),
            ("https://api.example.com/home/v1", "https://api.example.com/home/v1"),
        ],
    )
    def test_composed_messages_are_still_redacted(
        self, raw: str, expected: str
    ) -> None:
        from deepagents_code.launch_status import sanitize_status_error

        assert sanitize_status_error(raw) == expected

    def test_model_wait_works_on_a_second_event_loop(self) -> None:
        status = LaunchStatus()

        async def wait_briefly() -> None:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(status.wait_for_model(), timeout=0.01)

        asyncio.run(wait_briefly())
        status.publish_model(_metadata(), deferred_failures=True)

        assert asyncio.run(status.wait_for_model()) == _metadata()

    async def test_metadata_request_wakes_when_the_build_is_cancelled(self) -> None:
        from deepagents_code import server_graph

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

    async def test_failed_launch_runtime_is_not_rebuilt_per_request(self) -> None:
        from types import SimpleNamespace

        from deepagents_code import server_graph

        binding = SimpleNamespace(
            workspace_id="w", runtime_fingerprint="r", config_fingerprint="c"
        )
        config = MagicMock()
        config.runtime_fingerprint.return_value = "r"
        key = server_graph._runtime_cache_key(
            binding,  # ty: ignore[invalid-argument-type]  # duck-typed binding double
            current_config_fingerprint="r",
        )
        make = AsyncMock()
        with (
            patch.object(
                server_graph,
                "_resolve_bound_workspace_config",
                AsyncMock(return_value=config),
            ),
            patch.object(server_graph, "_make_graphs", make),
            patch.dict(server_graph._failed_workspace_runtimes, {key: "boom"}),
            pytest.raises(RuntimeBuildError, match="boom"),
        ):
            await server_graph._workspace_runtime(binding)  # ty: ignore[invalid-argument-type]

        make.assert_not_called()

    def test_equivalent_cached_runtime_settles_the_launch_status(self) -> None:
        from deepagents_code import server_graph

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
        """The key the launch path records is the one workspace lookups check."""
        from types import SimpleNamespace

        from deepagents_code import server_graph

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

    @pytest.mark.parametrize(
        ("config", "guidance"),
        [
            (
                {
                    "type": "http",
                    "url": "https://h.example/mcp",
                    "auth": "SyntheticCredentialOnly",
                },
                "Only 'oauth' is supported",
            ),
            (
                {"type": "SyntheticCredentialOnly", "url": "https://h.example/mcp"},
                "Supported types: stdio, sse, http",
            ),
        ],
    )
    def test_rejected_values_never_reach_the_route(
        self, config: dict[str, str], guidance: str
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

        body = json.dumps(status.snapshot())

        assert "SyntheticCredentialOnly" not in body
        assert guidance in body
