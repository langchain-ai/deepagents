"""Read-only operating preferences shared by the Planner and its review pass."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from deepagents_talon._files import open_regular, read_bounded

PREFERENCES_ENV = "DEEPAGENTS_TALON_PLANNER_PREFERENCES"
_MAX_BYTES = 4096
ReviewKind = Literal["goal", "follow_up", "suggestion"]


class _PreferencesSection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PlannerPreferences(_PreferencesSection):
    """Presentation preferences for ordinary Planner turns."""

    batched_updates: bool = False


class ProactivePreferences(_PreferencesSection):
    """Filters for the Planner's suggestion-only review."""

    suppress_kinds: tuple[ReviewKind, ...] = Field(default=(), max_length=3)


class OperatingPreferences(_PreferencesSection):
    """Operator-managed preferences for both Planner passes."""

    planner: PlannerPreferences = Field(default_factory=PlannerPreferences)
    proactive: ProactivePreferences = Field(default_factory=ProactivePreferences)


def _operator_managed(info: os.stat_result) -> bool:
    return info.st_uid == 0 and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


def load_operating_preferences(path: str | None) -> OperatingPreferences:
    """Read an explicit admin-managed file or use safe defaults."""
    if not path or os.name != "posix" or os.geteuid() == 0:
        return OperatingPreferences()
    file = Path(path)
    if not file.is_absolute() or ".." in file.parts:
        return OperatingPreferences()
    error = ValueError("Invalid Planner operating preferences file")
    try:
        for parent in reversed(file.parents):
            info = parent.lstat()
            if not stat.S_ISDIR(info.st_mode) or not _operator_managed(info):
                return OperatingPreferences()
        with open_regular(file, error, max_size=_MAX_BYTES) as stream:
            if _operator_managed(os.fstat(stream.fileno())):
                return OperatingPreferences.model_validate_json(
                    read_bounded(stream, _MAX_BYTES, error)
                )
    except OSError, ValueError:
        pass
    return OperatingPreferences()
