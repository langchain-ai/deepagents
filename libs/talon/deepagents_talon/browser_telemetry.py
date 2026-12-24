"""Keep CDP wire diagnostics out of Talon's browser telemetry."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

from langsmith import tracing_context

if TYPE_CHECKING:
    from collections.abc import Generator

_PRIVATE_WIRE: ContextVar[bool] = ContextVar("talon_private_browser_wire", default=False)


def _allow_wire_log(_record: logging.LogRecord) -> bool:
    return not _PRIVATE_WIRE.get()


@contextmanager
def browser_provider_scope() -> Generator[None]:
    """Do not emit browser protocol diagnostics or SDK spans inside this scope."""
    for name in ("websockets.client", "stagehand.cdp_client"):
        logging.getLogger(name).addFilter(_allow_wire_log)
    with _PRIVATE_WIRE.set(True), tracing_context(enabled=False, parent=False):
        yield
