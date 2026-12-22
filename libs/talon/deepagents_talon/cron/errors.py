"""Cron error types.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

from http import HTTPStatus


class CronJobError(ValueError):
    """Raised when a cron job request is invalid."""


class SafeCronModelError(RuntimeError):
    """The first model call failed transiently before the attempt could dispatch work."""


class CronOwnerActionRequiredError(RuntimeError):
    """An unattended occurrence reached an authorization or approval gate."""


GATEWAY_BILLING_NOTICE = "HTTP 402 blocked this model request. Check the gateway billing or policy."


def status_code(exc: BaseException) -> int | None:
    """Extract the HTTP status carried by a provider exception."""
    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for attr in ("status_code", "status"):
            value = getattr(source, attr, None)
            if isinstance(value, int):
                return value
    if isinstance(exc, BaseExceptionGroup):
        for item in exc.exceptions:
            value = status_code(item)
            if value is not None:
                return value
    return None


def is_gateway_billing_error(exc: BaseException) -> bool:
    """Return whether the provider rejected payment or billing policy."""
    return status_code(exc) == HTTPStatus.PAYMENT_REQUIRED
