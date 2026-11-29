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
        assert snapshot.runtime_error == "ValueError: bad tools"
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
    from deepagents_code import launch_status, model_api

    status = LaunchStatus()
    status.mcp_discovery_started(["a", "b"])
    with patch.object(launch_status, "LAUNCH_STATUS", status):
        response = await model_api.launch_mcp_status(None)  # ty: ignore[invalid-argument-type]

    body = json.loads(bytes(response.body))
    assert body["version"] == 1
    assert body["mcp"] == {
        "state": "pending",
        "error": None,
        "total": 2,
        "settled": 0,
        "servers": None,
    }
