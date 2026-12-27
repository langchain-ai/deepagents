"""Read-only browser settings and non-launching prerequisite checks."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from deepagents_talon._files import open_regular, read_bounded

if TYPE_CHECKING:
    from collections.abc import Mapping

_FILENAME = "browser.json"
_LIMIT = 8192
_FIELDS = {"provider", "idle_timeout_seconds", "handoff_timeout_seconds", "debug"}


class BrowserConfigError(ValueError):
    """Invalid browser settings, reported only by browser commands."""


@dataclass(frozen=True, slots=True)
class BrowserConfig:
    """Assistant-wide browser settings."""

    provider: Literal["disabled", "local", "langsmith"] = "disabled"
    idle_timeout_seconds: int = 900
    handoff_timeout_seconds: int = 3600
    debug: bool = False


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = dict(pairs)
    if len(data) != len(pairs):
        msg = "Remove duplicate fields in browser.json."
        raise BrowserConfigError(msg)
    return data


def _timeout(data: Mapping[str, object], key: str, default: int) -> int:
    value = data.get(key, default)
    if type(value) is not int or value <= 0:
        msg = f"Set {key} in browser.json to a positive integer."
        raise BrowserConfigError(msg)
    return value


def _debug(data: Mapping[str, object]) -> bool:
    value = data.get("debug", False)
    if type(value) is not bool:
        msg = "Set debug in browser.json to true or false."
        raise BrowserConfigError(msg)
    return value


def load_browser_config(home: Path, *, operator_debug: bool = False) -> BrowserConfig:
    """Read only browser.json in the assistant home; a missing file disables browsing."""
    file_error = BrowserConfigError("Use a readable regular browser.json of at most 8 KiB.")
    try:
        if home.resolve() != home.parent.resolve() / home.name:
            msg = "Keep browser.json in the assistant home without a home symlink."
            raise BrowserConfigError(msg)
        stream = open_regular(home / _FILENAME, file_error, max_size=_LIMIT)
    except FileNotFoundError:
        return BrowserConfig()
    except OSError:
        raise file_error from None

    try:
        with stream:
            raw = read_bounded(stream, _LIMIT, file_error)
    except OSError:
        raise file_error from None

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_keys)
    except BrowserConfigError:
        raise
    except ValueError, RecursionError:
        msg = "Fix browser.json: expected a UTF-8 JSON object."
        raise BrowserConfigError(msg) from None
    if not isinstance(data, dict):
        msg = "Fix browser.json: expected a JSON object."
        raise BrowserConfigError(msg)
    if data.keys() - _FIELDS:
        msg = (
            "Only provider, idle_timeout_seconds, handoff_timeout_seconds, and debug "
            "are allowed in browser.json."
        )
        raise BrowserConfigError(msg)
    provider = data.get("provider", "disabled")
    if provider not in ("disabled", "local", "langsmith"):
        msg = "Set provider in browser.json to disabled or local; langsmith is unsupported."
        raise BrowserConfigError(msg)
    debug = _debug(data)
    defaults = BrowserConfig()
    return BrowserConfig(
        provider=provider,
        debug=debug and operator_debug,
        idle_timeout_seconds=_timeout(data, "idle_timeout_seconds", defaults.idle_timeout_seconds),
        handoff_timeout_seconds=_timeout(
            data, "handoff_timeout_seconds", defaults.handoff_timeout_seconds
        ),
    )


def _chrome_executable() -> str | None:
    if sys.platform == "darwin":
        path = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    for binary in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser"):
        if executable := shutil.which(binary):
            return executable
    return None


def trusted_browser_host() -> bool:
    """Require operator acknowledgment outside assistant-controlled configuration."""
    return os.environ.get("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER") == "1"


def _local_prerequisite_error() -> str | None:
    if sys.platform not in {"linux", "darwin"}:
        return "Local requires Linux or macOS. Set provider to disabled here."
    if find_spec("stagehand") is None:
        return "Install 'deepagents-talon[browser]' in Talon's environment."
    if _chrome_executable() is None:
        return "Install Chrome or Chromium and make it available on PATH."
    if not trusted_browser_host():
        return (
            "Chrome exposes unauthenticated local control. Only on a trusted single-user host, "
            "set DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER=1 and restart Talon."
        )
    return None


@dataclass(frozen=True, slots=True)
class BrowserActivity:
    """Redacted manager state; defaults describe an inactive browser."""

    main: int = 0
    public: int = 0
    windows: int = 0
    idle: str = "n/a"
    pending: int = 0
    controller: str = "none"
    next_expiry: int | None = None

    def __str__(self) -> str:
        """Render the owner-facing activity summary."""
        expiry = f" (next expiry: {self.next_expiry}s)" if self.next_expiry is not None else ""
        return (
            f"Live instances: Main {self.main}, Public {self.public}. "
            f"Conversation windows: {self.windows} (Main). Remaining idle: {self.idle}. "
            f"Pending job handoffs: {self.pending}{expiry}. Main controller: {self.controller}."
        )


def browser_status(home: Path) -> str:
    """Describe browser settings and prerequisites without importing or launching a provider."""
    try:
        config = load_browser_config(home)
    except BrowserConfigError as exc:
        return f"Browser configuration error: {exc}"
    if config.provider == "disabled":
        return "Browser: disabled."
    if config.provider == "langsmith":
        return "Browser unavailable: langsmith is unsupported. Set provider to local or disabled."
    if error := _local_prerequisite_error():
        return f"Browser: local unavailable. {error}"
    return (
        "Browser: local prerequisites found (not launched by status). "
        f"Idle timeout: {config.idle_timeout_seconds}s; "
        f"handoff timeout: {config.handoff_timeout_seconds}s."
    )
