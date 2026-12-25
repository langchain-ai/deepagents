"""Cron error types.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations


class CronJobError(ValueError):
    """Raised when a cron job request is invalid."""


class PlannerWakeSkippedError(Exception):
    """A planning lifecycle change prevented a check from completing."""


class SafeCronModelError(RuntimeError):
    """The first model call failed transiently before the attempt could dispatch work."""


class CronOwnerActionRequiredError(RuntimeError):
    """An unattended occurrence reached an authorization or approval gate."""
