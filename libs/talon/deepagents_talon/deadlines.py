"""Wall-clock UTC deadline helpers resilient to host sleep.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

WALL_CLOCK_CHECK_INTERVAL_SECONDS = 1.0


def utc_now() -> datetime:
    """Return the current wall-clock UTC timestamp."""
    return datetime.now(UTC)


async def _watch_utc_deadline(
    deadline: datetime,
    timeout_seconds: float,
    *,
    monotonic_timeout: asyncio.Timeout,
    suspend_while: Callable[[], bool] | None,
) -> None:
    suspended = False
    while True:
        interval = WALL_CLOCK_CHECK_INTERVAL_SECONDS
        if suspend_while is not None and suspend_while():
            suspended = True
            monotonic_timeout.reschedule(asyncio.get_running_loop().time() + timeout_seconds)
            await asyncio.sleep(interval)
            continue
        if suspended:
            suspended = False
            deadline = utc_now() + timedelta(seconds=timeout_seconds)
            monotonic_timeout.reschedule(asyncio.get_running_loop().time() + timeout_seconds)
        remaining = (deadline - utc_now()).total_seconds()
        if remaining <= 0:
            return
        await asyncio.sleep(min(interval, remaining))


async def run_with_utc_deadline[ResultT](
    operation: Callable[[], Awaitable[ResultT]],
    *,
    timeout_seconds: float,
    timeout_message: str = "Operation timed out",
    suspend_while: Callable[[], bool] | None = None,
) -> ResultT:
    """Run an operation under both a UTC wall-clock deadline and monotonic timeout."""
    if timeout_seconds <= 0:
        raise TimeoutError(timeout_message)
    deadline = utc_now() + timedelta(seconds=timeout_seconds)

    async def _run() -> ResultT:
        return await operation()

    async with asyncio.timeout(timeout_seconds) as monotonic_timeout:
        work = asyncio.create_task(_run())
        watchdog = asyncio.create_task(
            _watch_utc_deadline(
                deadline,
                timeout_seconds,
                monotonic_timeout=monotonic_timeout,
                suspend_while=suspend_while,
            )
        )
        try:
            done, _ = await asyncio.wait(
                {work, watchdog},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if work in done:
                return work.result()
            if watchdog in done and not watchdog.cancelled():
                watchdog.result()
        finally:
            for task in (work, watchdog):
                if not task.done():
                    task.cancel()
            await asyncio.gather(work, watchdog, return_exceptions=True)

        raise TimeoutError(timeout_message)


__all__ = ["WALL_CLOCK_CHECK_INTERVAL_SECONDS", "run_with_utc_deadline", "utc_now"]
