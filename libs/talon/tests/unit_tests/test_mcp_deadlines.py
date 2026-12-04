from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from deepagents_talon import deadlines
from deepagents_talon.authorization import (
    AuthorizationBinding,
    current_authorization_attempt,
    current_authorization_invocation,
)
from deepagents_talon.mcp import _run_authorized


async def test_mcp_invocation_times_out_on_monotonic_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 10.0)
    fixed = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: fixed)
    cancelled = asyncio.Event()

    async def operation() -> str:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError

    with pytest.raises(TimeoutError, match="MCP tool call timed out"):
        await _run_authorized("call-8", operation, timeout_seconds=0.05)

    assert cancelled.is_set()
    assert current_authorization_invocation() is None


async def test_mcp_invocation_times_out_across_simulated_sleep_jump(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 0.01)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: now)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def operation() -> str:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError

    task = asyncio.create_task(_run_authorized("call-8", operation))
    await asyncio.wait_for(started.wait(), 1)
    now += timedelta(minutes=5)
    with pytest.raises(TimeoutError, match="MCP tool call timed out"):
        await asyncio.wait_for(task, 1)

    assert cancelled.is_set()
    assert current_authorization_invocation() is None


async def test_authorization_started_before_expiry_suspends_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(deadlines, "WALL_CLOCK_CHECK_INTERVAL_SECONDS", 10.0)

    async def operation() -> str:
        await asyncio.sleep(0)
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.bind(AuthorizationBinding("remote", "call-8", float("inf")))
        await asyncio.sleep(0.1)
        attempt.complete()
        return "authorized"

    assert await _run_authorized("call-8", operation, timeout_seconds=0.05) == "authorized"


async def test_mcp_timeout_restarts_at_credential_persistence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2026, 6, 1, tzinfo=UTC)
    monkeypatch.setattr(deadlines, "utc_now", lambda: now)

    async def operation() -> str:
        nonlocal now
        attempt = current_authorization_attempt()
        assert attempt is not None
        attempt.bind(AuthorizationBinding("remote", "call-8", float("inf")))
        now += timedelta(hours=1)
        attempt.complete()
        now += timedelta(hours=1)
        return "stale"

    with pytest.raises(TimeoutError, match="MCP tool call timed out"):
        await _run_authorized("call-8", operation)
