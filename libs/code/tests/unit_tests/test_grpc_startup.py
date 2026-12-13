"""Tests for ordering langgraph-api's gRPC readiness probe after its server start."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from deepagents_code import _grpc_startup
from deepagents_code._grpc_startup import install_grpc_start_before_probe

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@pytest.fixture(autouse=True)
def _server_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Satisfy `langgraph_api.config`, which reads server env vars on import."""
    monkeypatch.setenv("REDIS_URI", "fake")


@dataclass
class _Upstream:
    """Fake gRPC server start and readiness probe inside langgraph-api."""

    module: ModuleType
    listening: bool = False
    probe_found_listener: bool | None = None
    start_error: Exception | None = None
    start_gate: asyncio.Event | None = None


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> _Upstream:
    """Replace langgraph-api's gRPC server start and readiness probe with fakes.

    The fakes keep the upstream parameters, which the patch checks. As
    upstream does, the start yields to the event loop more often before it
    listens than the probe does before it connects, so a probe that does not
    wait finds no listener.
    """
    import langgraph_api.grpc.server as grpc_server

    fake = _Upstream(module=grpc_server)

    async def start(port=None, host=None) -> None:  # noqa: ARG001  # upstream parameters
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        if fake.start_gate is not None:
            await fake.start_gate.wait()
        if fake.start_error is not None:
            raise fake.start_error
        fake.listening = True

    async def probe(timeout_seconds=10.0, interval_seconds=0.5) -> None:  # noqa: ARG001  # upstream parameters
        await asyncio.sleep(0)
        fake.probe_found_listener = fake.listening

    monkeypatch.setattr(grpc_server, "start_python_grpc_server", start)
    monkeypatch.setattr(grpc_server, "wait_until_python_grpc_ready", probe)
    return fake


async def _start_and_probe() -> asyncio.Task[None]:
    """Start and probe the gRPC server in the order of langgraph-api's lifespan.

    `run_python_grpc_server` is the real upstream entry point, so the server
    start is reached the way the lifespan reaches it.

    Returns:
        The background task that starts the server.
    """
    # Imported here, as the lifespan does, so the names resolve after a patch.
    from langgraph_api.grpc.server import (
        run_python_grpc_server,
        wait_until_python_grpc_ready,
    )

    starting = asyncio.create_task(run_python_grpc_server(port=0))
    await asyncio.gather(wait_until_python_grpc_ready())
    return starting


async def test_probe_waits_for_the_server_start(upstream: _Upstream) -> None:
    # Upstream order: the probe connects while the start is still in flight.
    await (await _start_and_probe())
    assert upstream.probe_found_listener is False

    upstream.listening = False
    assert install_grpc_start_before_probe()
    await (await _start_and_probe())

    assert upstream.probe_found_listener is True


async def test_failed_server_start_does_not_hold_the_probe(upstream: _Upstream) -> None:
    upstream.start_error = RuntimeError("bind failed")
    assert install_grpc_start_before_probe()

    # The probe must run when the start fails, not when the wait for it expires.
    async with asyncio.timeout(_grpc_startup._START_WAIT / 2):
        starting = await _start_and_probe()

    assert upstream.probe_found_listener is False
    with pytest.raises(RuntimeError, match="bind failed"):
        await starting


async def test_hung_server_start_does_not_block_the_probe(
    upstream: _Upstream, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_grpc_startup, "_START_WAIT", 0.01)
    upstream.start_gate = asyncio.Event()
    assert install_grpc_start_before_probe()

    starting = await _start_and_probe()

    assert upstream.probe_found_listener is False
    upstream.start_gate.set()
    await starting


async def test_probe_does_not_wait_without_a_server_start(upstream: _Upstream) -> None:
    assert install_grpc_start_before_probe()

    # No start is in flight: the probe must run at once, not wait for one.
    async with asyncio.timeout(_grpc_startup._START_WAIT / 2):
        await upstream.module.wait_until_python_grpc_ready()

    assert upstream.probe_found_listener is False


def test_second_install_keeps_the_first_wrappers(upstream: _Upstream) -> None:
    assert install_grpc_start_before_probe()
    start = upstream.module.start_python_grpc_server
    probe = upstream.module.wait_until_python_grpc_ready

    assert install_grpc_start_before_probe()

    assert upstream.module.start_python_grpc_server is start
    assert upstream.module.wait_until_python_grpc_ready is probe


def _synchronous_start(port=None, host=None) -> None: ...


async def _probe_with_another_parameter(
    timeout_seconds=10.0, interval_seconds=0.5, address=""
) -> None: ...


@pytest.mark.parametrize(
    ("name", "replacement"),
    [
        pytest.param("run_python_grpc_server", None, id="missing function"),
        pytest.param(
            "start_python_grpc_server",
            _synchronous_start,
            id="not a coroutine function",
        ),
        pytest.param(
            "wait_until_python_grpc_ready",
            _probe_with_another_parameter,
            id="changed parameters",
        ),
    ],
)
def test_changed_upstream_shape_is_left_untouched(
    upstream: _Upstream,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    replacement: object,
) -> None:
    if replacement is None:
        monkeypatch.delattr(upstream.module, name)
    else:
        monkeypatch.setattr(upstream.module, name, replacement)
    start = upstream.module.start_python_grpc_server
    probe = upstream.module.wait_until_python_grpc_ready

    assert not install_grpc_start_before_probe()

    assert upstream.module.start_python_grpc_server is start
    assert upstream.module.wait_until_python_grpc_ready is probe


def test_missing_upstream_module_is_tolerated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langgraph_api.grpc.server", None)

    assert not install_grpc_start_before_probe()


def test_installed_langgraph_api_has_the_supported_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import langgraph_api.grpc.server as grpc_server

    for name in ("start_python_grpc_server", "wait_until_python_grpc_ready"):
        # Drop a wrapper that an earlier install left in this process, and
        # restore the module when the test ends.
        original = inspect.unwrap(getattr(grpc_server, name))
        monkeypatch.setattr(grpc_server, name, original)

    assert install_grpc_start_before_probe()


async def test_generated_checkpointer_orders_the_probe(
    upstream: _Upstream, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code import sessions
    from deepagents_code.client.launch.server_manager import _write_checkpointer

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    # `_write_checkpointer` exports the path; register it for cleanup first.
    monkeypatch.setenv("DEEPAGENTS_CODE_SERVER_DB_PATH", "")
    _write_checkpointer(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "grpc_startup_checkpointer", tmp_path / "checkpointer.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async with module.create_checkpointer():
        await (await _start_and_probe())

    assert upstream.probe_found_listener is True
