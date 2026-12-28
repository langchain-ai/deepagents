"""Release cached local models after their last use."""

from __future__ import annotations

import math
import threading
import time
from typing import TYPE_CHECKING

from deepagents_talon._errors import TalonConfigError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def seconds_setting(env: Mapping[str, str], key: str, default: float) -> float:
    """Read a finite, nonnegative timer setting in seconds."""
    try:
        value = float(env[key]) if key in env else default
        if math.isfinite(value) and 0 <= value < threading.TIMEOUT_MAX:
            return value
    except ValueError:
        pass
    msg = f"{key} must be a finite, nonnegative duration in seconds"
    raise TalonConfigError(msg)


class IdleTimer:
    """Track an eviction deadline under the same lock that guards model use."""

    def __init__(self, lock: threading.Lock, evict: Callable[[], None]) -> None:
        """Serialize eviction with the caller's inference and cache access."""
        self._lock = lock
        self._evict = evict
        self._deadline = 0.0
        self._timer: threading.Timer | None = None

    def touch(self, seconds: float) -> None:
        """Extend the deadline while holding the model lock; zero evicts immediately."""
        deadline = time.monotonic() + seconds
        if deadline < self._deadline:
            self.cancel()
        self._deadline = deadline
        if self._timer is None:
            self._schedule(seconds)

    def _schedule(self, seconds: float) -> None:
        self._timer = threading.Timer(seconds, self._expire)
        self._timer.daemon = True
        self._timer.start()

    def _expire(self) -> None:
        with self._lock:
            if self._timer is not threading.current_thread():
                return
            remaining = self._deadline - time.monotonic()
            if remaining > 0:
                self._schedule(remaining)
            else:
                self._timer = None
                self._evict()

    def cancel(self) -> None:
        """Disarm the timer while holding the model lock."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
