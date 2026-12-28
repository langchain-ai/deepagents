"""Order langgraph-api's gRPC readiness probe after its gRPC server start.

A custom checkpointer makes the LangGraph dev server start a Python gRPC
server, so its Go core can reach the saver. The server lifespan schedules that
start as a background task and probes the server with a health check right
away. The two race. When the probe connects before the server listens, the
connection is refused and the probe's channel enters gRPC's reconnect backoff,
about one second. The probe sleeps 0.5 s between attempts, so it only succeeds
on attempt 3 or 4. The HTTP port opens after the lifespan, so server startup
idles for 1.0 to 1.5 s.

This module is a best-effort patch over langgraph-api. It holds the probe back
while a server start is in flight, so the first attempt connects. It patches
only the shape of `langgraph_api.grpc.server` that it was validated against
(langgraph-api 0.20.2). On any other shape it logs a warning and changes
nothing, so the server starts as upstream ships it.

Remove this module, its call in the generated checkpointer module
(`server_manager._write_checkpointer`) and its tests when dcode requires a
langgraph-api whose lifespan starts the gRPC server before it probes it.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import inspect
import logging
from annotationlib import Format
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from types import ModuleType

logger = logging.getLogger(__name__)

_SUPPORTED_SHAPE = {
    "run_python_grpc_server": ("port", "host"),
    "start_python_grpc_server": ("port", "host"),
    "wait_until_python_grpc_ready": ("timeout_seconds", "interval_seconds"),
}
"""Coroutine functions the patch relies on, with their parameter names.

The lifespan starts the server through `run_python_grpc_server`, which looks
up `start_python_grpc_server` in its module on each call. The lifespan imports
`wait_until_python_grpc_ready` from the module when it runs. The wrappers
forward every argument, so the parameter names only identify the functions
that the patch was validated against.
"""

_START_WAIT = 10.0
"""Seconds the probe waits for a server start in flight before it runs anyway.

Matches the probe's own readiness budget. On expiry the unpatched probe runs
and reports a failure in its usual way.
"""

_PATCHED = "_dcode_probe_after_start"
"""Attribute that marks the wrapped probe, so the patch is applied only once."""


@dataclass
class _ServerStart:
    """The latest gRPC server start, shared by the two wrappers."""

    finished: asyncio.Event | None = None
    """Set when the start returns or raises. `None` until a start begins."""


def _signal_after[**P, T](
    start: Callable[P, Awaitable[T]], latest: _ServerStart
) -> Callable[P, Awaitable[T]]:
    """Wrap the server start so the probe can wait for it.

    Returns:
        The wrapped start coroutine function.
    """

    @functools.wraps(start)
    async def start_then_signal(*args: P.args, **kwargs: P.kwargs) -> T:
        finished = latest.finished = asyncio.Event()
        try:
            return await start(*args, **kwargs)
        finally:
            # Also on failure: the probe must still run to report it.
            finished.set()

    return start_then_signal


def _probe_after[**P, T](
    probe: Callable[P, Awaitable[T]], latest: _ServerStart
) -> Callable[P, Awaitable[T]]:
    """Wrap the readiness probe so it waits for a server start in flight.

    A probe with no start in flight runs at once, as it does without this
    patch. The lifespan schedules the start first, so the start is entered
    before the probe.

    Returns:
        The wrapped probe coroutine function.
    """

    @functools.wraps(probe)
    async def probe_after_start(*args: P.args, **kwargs: P.kwargs) -> T:
        if (finished := latest.finished) is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(finished.wait(), _START_WAIT)
        return await probe(*args, **kwargs)

    setattr(probe_after_start, _PATCHED, True)
    return probe_after_start


def _check_shape(grpc_server: ModuleType) -> None:
    """Check that `grpc_server` has the functions the patch was validated against.

    Raises:
        TypeError: If a function is missing, is not a coroutine function, or
            takes other parameters.
    """
    for name, expected in _SUPPORTED_SHAPE.items():
        function = getattr(grpc_server, name, None)
        if not inspect.iscoroutinefunction(function):
            msg = f"`{name}` is not a coroutine function"
            raise TypeError(msg)
        # Only the names matter, so upstream's annotations are not evaluated.
        signature = inspect.signature(function, annotation_format=Format.STRING)
        found = tuple(signature.parameters)
        if found != expected:
            msg = f"`{name}` takes {found}, not {expected}"
            raise TypeError(msg)


def _order_probe_after_start() -> None:
    """Replace langgraph-api's start and probe with the ordered wrappers.

    An import error, a missing attribute or an unsupported shape propagates
    before anything is replaced.
    """
    import langgraph_api.grpc.server as grpc_server

    probe = grpc_server.wait_until_python_grpc_ready
    if getattr(probe, _PATCHED, False):
        return
    _check_shape(grpc_server)
    latest = _ServerStart()
    start = grpc_server.start_python_grpc_server
    # `ty` accepts no replacement for a module-level function, hence the ignores.
    grpc_server.start_python_grpc_server = _signal_after(start, latest)  # ty: ignore[invalid-assignment]
    grpc_server.wait_until_python_grpc_ready = _probe_after(probe, latest)  # ty: ignore[invalid-assignment]


def install_grpc_start_before_probe() -> bool:
    """Make langgraph-api probe its Python gRPC server only after it starts.

    Call this in the server process before the lifespan starts the gRPC
    server. It is idempotent and it never raises. When the installed
    langgraph-api does not have the supported shape, it logs a warning and
    leaves the upstream functions as they are.

    Returns:
        `True` when the probe is ordered after the start, `False` when the
            patch was skipped.
    """
    try:
        _order_probe_after_start()
    except Exception as exc:  # noqa: BLE001  # a best-effort patch must never stop server startup
        logger.warning("langgraph-api gRPC startup patch skipped: %s", exc)
        return False
    return True
