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


class Deadline:
    """A UTC and monotonic deadline that can pause while awaiting authorization."""

    def __init__(self, seconds: float, message: str) -> None:
        """Start both clocks with the given timeout and expiry diagnostic."""
        self._seconds = seconds
        self._message = message
        self._loop = asyncio.get_running_loop()
        self._paused = True
        self.resume()

    def pause(self) -> None:
        """Pause a live deadline before presenting an authorization prompt."""
        self._remaining()
        self._paused = True

    def resume(self) -> None:
        """Start a fresh timeout when authorization completes."""
        if self._paused:
            self._utc_end = utc_now() + timedelta(seconds=self._seconds)
            self._monotonic_end = self._loop.time() + self._seconds
            self._paused = False

    def _remaining(self, suspend_while: Callable[[], bool] | None = None) -> float:
        if suspend_while is not None:
            if suspend_while():
                self._paused = True
            else:
                self.resume()
        if self._paused:
            return WALL_CLOCK_CHECK_INTERVAL_SECONDS
        remaining = min(
            (self._utc_end - utc_now()).total_seconds(), self._monotonic_end - self._loop.time()
        )
        if remaining <= 0:
            raise TimeoutError(self._message)
        return min(remaining, WALL_CLOCK_CHECK_INTERVAL_SECONDS)

    async def run[ResultT](
        self,
        operation: Callable[[], Awaitable[ResultT]],
        *,
        suspend_while: Callable[[], bool] | None = None,
    ) -> ResultT:
        """Wait for work, checking both clocks again before accepting a result."""
        self._remaining()
        work = asyncio.ensure_future(operation())
        try:
            while not work.done():
                await asyncio.wait({work}, timeout=self._remaining(suspend_while))
        finally:
            if not work.done():
                work.cancel()
            await asyncio.gather(work, return_exceptions=True)
        result = work.result()
        self._remaining(suspend_while)
        return result


async def run_with_utc_deadline[ResultT](
    operation: Callable[[], Awaitable[ResultT]],
    *,
    timeout_seconds: float,
    timeout_message: str = "Operation timed out",
    suspend_while: Callable[[], bool] | None = None,
) -> ResultT:
    """Run work under UTC and monotonic deadlines, cancelling it on expiry.

    Args:
        operation: Async work to start.
        timeout_seconds: Time allowed for the operation.
        timeout_message: Diagnostic raised when this deadline expires.
        suspend_while: Pause expiry while this predicate holds. When work resumes,
            give it a fresh timeout.

    Returns:
        The operation's result.

    Raises:
        TimeoutError: If either clock reaches the deadline.
    """
    return await Deadline(timeout_seconds, timeout_message).run(
        operation, suspend_while=suspend_while
    )


__all__ = ["WALL_CLOCK_CHECK_INTERVAL_SECONDS", "Deadline", "run_with_utc_deadline", "utc_now"]
