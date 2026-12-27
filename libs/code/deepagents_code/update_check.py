"""Update lifecycle for `deepagents-code`.

Handles version checking against PyPI (with caching), install-method detection,
auto-upgrade execution, config-driven opt-in/out, notification throttling, and
"what's new" tracking.

Most public entry points absorb errors and return sentinel values.
`set_auto_update` raises on write failures so callers can surface
actionable feedback.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import operator
import os
import re
import shlex
import shutil
import signal
import sys
import sysconfig
import tempfile
import threading
import time
import tomllib
import uuid
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TextIO

from packaging.utils import NormalizedName, canonicalize_name
from packaging.version import InvalidVersion, Version

from deepagents_code._paths import (
    PATHS,
    first_writable,
    harden_state_dir,
)
from deepagents_code._version import PYPI_URL, SDK_PYPI_URL, USER_AGENT, __version__
from deepagents_code.model_config import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_STATE_DIR,
    default_cache_dir,
)

if TYPE_CHECKING:
    from packaging.specifiers import SpecifierSet

    from deepagents_code.config_manifest import ConfigOption
    from deepagents_code.configuration.resolver import ResolvedValue
    from deepagents_code.configuration.service import ConfigSources

logger = logging.getLogger(__name__)

CACHE_FILE: Path = DEFAULT_STATE_DIR / "latest_version.json"
"""On-disk cache of the latest published dcode/SDK versions and SDK release times.

Populated by `get_latest_version`; reads short-circuit on the cached payload
when it is younger than `CACHE_TTL`. SDK upload timestamps are stored under
`_SDK_RELEASE_TIMES_KEY`.
"""

UPDATE_LOCK_FILE: Path = PATHS.installation.locks_dir / "update.lock"
"""Advisory lock file serializing dcode self-upgrades across processes.

Held for the duration of an install by whichever process is upgrading, so
several concurrently launched terminals do not each run their own
`uv tool install -U` against the same tool environment. Carries no data — only
the lock matters. Its installation-derived location is shared by every profile
that launches this tool environment. See `update_install_lock`.
"""

FALLBACK_UPDATE_LOCK_FILE: Path = PATHS.profile.locks_dir / "update.lock"
"""Profile-scoped lock used when the installation locks directory is unwritable.

A system or root-owned `sys.prefix` makes `UPDATE_LOCK_FILE`'s parent
uncreatable for a normal user. Without this fallback the lock would fail open
on *every* launch, which is the concurrent-install race it exists to prevent.
Profile-scoped serialization is weaker than installation-scoped — two profiles
sharing one unwritable installation would not serialize against each other —
but it is strictly better than no lock at all.
"""

UPDATE_STATE_FILE: Path = DEFAULT_STATE_DIR / "update_state.json"
"""Persistent flags for the update-notification UX.

Tracks which version the user has been notified about (`notified_version`,
`notified_at`) and the most recent version they've seen the splash for
(`seen_version`, `seen_at`). Read by `should_notify_update` and friends
to suppress repeat notifications across invocations. Auto-update opt-outs
live in `config.toml`, not here.
"""

CACHE_TTL = 86_400  # 24 hours
"""Maximum age in seconds before `CACHE_FILE` entries are considered stale.

A cached `latest_version.json` younger than this is reused without an HTTP
call to PyPI; older payloads trigger a fresh fetch. Set conservatively at
24h since release cadence is on the order of days, not minutes.
"""

INSTALLED_AGE_NOTICE_DAYS = 7
"""Minimum installed-version age before update notices call it out explicitly."""

INSTALLED_STALE_NOTICE_DAYS = 7
"""Minimum installed-version age (days) before the stale-install banner shows.

Deliberately a separate knob from `INSTALLED_AGE_NOTICE_DAYS`, which they
currently coincide with: that one only adds an age phrase to a notice the user
asked for, while this one forces a persistent header banner. Tune them apart
rather than collapsing them into one constant.
"""

_SDK_RELEASE_TIMES_KEY = "sdk_release_times"
"""`CACHE_FILE` key for cached SDK upload timestamps, keyed by version string."""

_RELEASE_PRERELEASE_PINS_KEY = "release_prerelease_pins"
"""`CACHE_FILE` key mapping a release version to its targeted pre-release pins.

Values are lists of exact pin strings (e.g. `["deepagents==0.7.0a7"]`) that a
stable `deepagents-code` release mandates as direct, unconditional dependencies.
An empty list means the release needs no pre-release admission.

This intentionally replaces (rather than reuses) the older
`"release_requires_prereleases"` cache key, whose values were marker-agnostic
booleans: an old `True` said only that *some* specifier named a pre-release
(including upper bounds like `pydantic<2.14.0a0` or exclusions like
`package!=1.0rc1`), never *which* requirement to pin. Those booleans are not
authoritative under the targeted-constraint semantics, so the new code never
reads that legacy key.
"""

UvPrereleaseStrategy = Literal["if-necessary-or-explicit"]
"""Type of the targeted uv `--prerelease` strategy.

A one-member `Literal` rather than a bare `str`: the only non-`None` strategy
the targeted-constraints path ever emits is `_UV_TARGETED_PRERELEASE_STRATEGY`,
so the type says exactly that and rejects arbitrary strings at the boundary.
"""

_UV_TARGETED_PRERELEASE_STRATEGY: UvPrereleaseStrategy = "if-necessary-or-explicit"
"""uv `--prerelease` strategy paired with targeted first-party constraints.

Unlike the global `allow` strategy, `if-necessary-or-explicit` only admits a
pre-release when a constraint pins it exactly (explicit) or no stable release
can satisfy the requirement (if-necessary). Combined with a constraints file
listing the exact SDK pin, it lets a stable dcode target install its required
pre-release dependency without widening the candidate set for unrelated
optional providers — the bug behind #4524, where a global `allow` pulled in an
unbuildable `litellm` RC.
"""

_PRERELEASE_CONSTRAINTS_FILE_PREFIX = "dcode-prereleases-"
"""Temp-file prefix for the targeted pre-release uv constraints file."""

InstallMethod = Literal["uv", "brew", "other", "unknown"]

FALLBACK_UPGRADE_COMMAND = "uv tool install -U deepagents-code"
"""Generic upgrade hint used when install-method detection fails.

Callers that surface an upgrade command in user-facing text should prefer
`upgrade_command()`; this constant exists so those callers have something
to render when detection raises unexpectedly. The documented install path
is `uv tool install` (see `scripts/install.sh`), so the uv command is the
right display fallback. Uses `uv tool install -U` rather than `uv tool
upgrade` for the same receipt-pin reason documented on `_UPGRADE_COMMANDS`:
showing a user the `upgrade` form would hand them a command that silently
stays on the old version for a pinned install. Execution paths still refuse
unrecognized installs instead of updating a separate environment.
"""

_UPGRADE_COMMANDS: dict[InstallMethod, str] = {
    # Use `uv tool install -U` instead of `uv tool upgrade`: the latter
    # *respects* the requirement string baked into the uv tool receipt by the
    # original install (or by any prior `perform_upgrade` or
    # `dependency_refresh_command`, which both write `deepagents-code==<version>`
    # into the receipt). When that requirement is pinned, `uv tool upgrade`
    # "succeeds" but re-installs the same pinned version, silently leaving the
    # user behind latest. This bare form is the *displayed* manual hint;
    # `perform_upgrade` runs the receipt-preserving `upgrade_install_command`
    # instead, pinned to the inspected release. `dependency_refresh_command`
    # builds the same pinned form at the current version for the explicit
    # "stay on this version, refresh deps" flow.
    "uv": FALLBACK_UPGRADE_COMMAND,
    "brew": "brew upgrade deepagents-code",
}
"""Upgrade commands keyed by install method.

`perform_upgrade` runs only the command matching the detected install method;
no fallback chain. Unknown non-editable installs are refused rather than
upgraded with a different package manager, because that can update a separate
environment from the one currently providing `dcode`.
"""

_UV_PRERELEASE_UPGRADE_COMMAND = f"{FALLBACK_UPGRADE_COMMAND} --prerelease allow"
"""uv upgrade command that opts into alpha/beta/rc release resolution.

Uses `uv tool install -U` (not `uv tool upgrade`) for the same receipt-pin
reason documented on `_UPGRADE_COMMANDS`.
"""

_PRERELEASE_UNSUPPORTED_MESSAGE = (
    "Pre-release updates aren't supported for this install. Reinstall with "
    "pre-releases enabled:\n"
    '  curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_PRERELEASE="allow" bash'
)
"""User-facing reason a pre-release upgrade is refused on non-uv installs.

Points at the install script (uv under the hood) rather than raw uv commands,
since that one-liner is the path we promote.
"""

_UPGRADE_TIMEOUT = 120  # seconds
"""Default wall-clock cap for install subprocesses.

A Python migration uses `_MIGRATION_TIMEOUT` instead.
"""

_MIGRATION_TIMEOUT = 600  # seconds
"""Wall-clock cap for a Python migration.

A migration can download an interpreter and reinstall every package, and
killing uv mid-rebuild can leave the tool environment broken.
"""

_TERMINATE_WAIT_TIMEOUT = 5  # seconds
"""Cap on reaping a killed install subprocess so cleanup cannot hang launch."""

INSTALL_SCRIPT_COMMAND = "curl -LsSf https://langch.in/dcode | bash"
"""Promoted public install command for Deep Agents Code."""

_PYTHON_MIGRATION_INSTALL_COMMAND = (
    "curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_PYTHON=3.14 bash"
)
"""Recovery installer for Python 3.14 migrations.

The plain installer defaults to an older Python, so it would resolve the
newest release compatible with that Python instead of one that requires 3.14.
"""

UPDATE_LOG_DIR: Path = default_cache_dir() / "deepagents-code" / "update_logs"
"""Directory for persisted update command logs.

Lives under the OS cache directory (`default_cache_dir()`), since these are
ephemeral `uv`/`pip` diagnostics rather than app state. Note the install
script's `<cache>/deepagents-code/install.log` follows
`${XDG_CACHE_HOME:-~/.cache}` unconditionally, so on macOS the two logs land
under different roots.
"""

UPDATE_LOG_RETENTION_DAYS = 14
"""Delete update logs older than this many days."""

UPDATE_LOG_MAX_FILES = 10
"""Keep at most this many newest update logs."""

STARTUP_AUTO_UPDATE_FAILURE_COOLDOWN = CACHE_TTL
"""Seconds to suppress same-version startup auto-update retries after failure."""

RESUME_AUTO_UPDATE_GRACE_PERIOD = 7 * 24 * 60 * 60
"""Seconds resumed sessions may bypass the startup auto-update path."""

_STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY = "startup_auto_update_failed_version"
_STARTUP_AUTO_UPDATE_FAILED_AT_KEY = "startup_auto_update_failed_at"
_STARTUP_AUTO_UPDATE_DEFERRED_KEY = "startup_auto_update_deferred"
_STARTUP_AUTO_UPDATE_FAILURE_KEYS: tuple[str, ...] = (
    _STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY,
    _STARTUP_AUTO_UPDATE_FAILED_AT_KEY,
    _STARTUP_AUTO_UPDATE_DEFERRED_KEY,
)
_RESUME_AUTO_UPDATE_DEFERRED_AT_KEY = "resume_auto_update_deferred_at"

UpgradeProgressCallback = Callable[[str], Awaitable[None] | None]


def _parse_version(v: str) -> Version:
    """Parse a PEP 440 version string into a comparable `Version` object.

    Supports stable (`1.2.3`) and pre-release (`1.2.3a1`, `1.2.3rc2`) versions.

    Args:
        v: Version string like `'1.2.3'` or `'1.2.3a1'`.

    Returns:
        A `packaging.version.Version` instance.
    """
    return Version(v.strip())  # raises InvalidVersion for non-PEP 440 strings


def is_installed_version_at_least(version: str) -> bool:
    """Return whether installed package metadata is at least `version`."""
    try:
        from importlib.metadata import PackageNotFoundError, version as pkg_version

        installed = _parse_version(pkg_version("deepagents-code"))
        target = _parse_version(version)
    except InvalidVersion, PackageNotFoundError:
        return False
    return installed >= target


def _latest_from_releases(
    releases: Mapping[str, Sequence[object]],
    *,
    include_prereleases: bool,
) -> str | None:
    """Pick the newest version from a PyPI `releases` mapping.

    Skips versions with no uploaded files (empty entries) and, when
    *include_prereleases* is `False`, skips pre-release versions.

    Args:
        releases: The `releases` dict from the PyPI JSON API.
        include_prereleases: Whether to consider pre-release versions.

    Returns:
        The highest matching version string, or `None` if none qualify.
    """
    best: Version | None = None
    best_str: str | None = None
    for ver_str, files in releases.items():
        if not files:
            continue
        try:
            ver = Version(ver_str)
        except InvalidVersion:
            logger.debug("Skipping unparseable release key: %s", ver_str)
            continue
        if not include_prereleases and ver.is_prerelease:
            continue
        if best is None or ver > best:
            best = ver
            best_str = ver_str
    return best_str


def _distribution_dist_infos() -> list[Path] | None:
    """List the running environment's `deepagents_code-*.dist-info` directories.

    Returns:
        The matching directories, or `None` when site-packages is unreadable.
    """
    # `sysconfig`'s purelib resolves the per-platform layout (`lib/pythonX.Y/
    # site-packages` on POSIX, `Lib\site-packages` on Windows), so the
    # readback works for uv tool environments on every supported OS.
    site_packages = Path(sysconfig.get_path("purelib"))
    try:
        return [
            entry
            for entry in site_packages.iterdir()
            if entry.name.startswith("deepagents_code-")
            and entry.name.endswith(".dist-info")
        ]
    except OSError:
        logger.debug(
            "Could not list site-packages at %s to read the installed version",
            site_packages,
            exc_info=True,
        )
        return None


def read_installed_distribution_version() -> str | None:
    """Read the currently installed `deepagents-code` distribution version.

    Unlike `__version__`, this does not come from the module this process
    imported at launch: it reads the running tool environment's
    `deepagents_code-*.dist-info` directory name from disk, so it reflects the
    install even after an in-session upgrade rewrote the environment. Used to
    verify what an upgrade actually installed.

    Returns:
        The installed version string, or `None` when it cannot be determined
            (missing/ambiguous dist-info, unreadable directory, or a version
            this process's `packaging` rejects).
    """
    candidates = _distribution_dist_infos()
    if candidates is None:
        return None
    if len(candidates) != 1:
        # Zero matches means the distribution is missing from this environment;
        # more than one means leftover dist-infos make the installed version
        # ambiguous. `_verify_uv_install` decides how each affects an
        # upgrade, so debug is loud enough here.
        logger.debug(
            "Expected exactly one deepagents_code dist-info under %s, found %d",
            sysconfig.get_path("purelib"),
            len(candidates),
        )
        return None
    raw = candidates[0].name[len("deepagents_code-") : -len(".dist-info")]
    try:
        return str(_parse_version(raw))
    except InvalidVersion:
        # A newer packaging could accept a version this process's copy rejects;
        # reporting nothing beats reporting an unparseable string.
        logger.debug("Unparseable installed dist-info version: %s", raw)
        return None


def cached_release_requires_prereleases(version: str | None) -> bool | None:
    """Return cached pre-release-pin status, or `None` without a fresh answer."""
    if not version:
        return None
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        checked_at = _coerce_checked_at(data.get("checked_at"))
        if not is_update_cache_fresh(checked_at):
            return None
        values = data.get(_RELEASE_PRERELEASE_PINS_KEY)
        cached = values.get(version) if isinstance(values, dict) else None
        if not isinstance(cached, list):
            return None
        pins = [_canonical_prerelease_pin(pin) for pin in cached]
        return bool(pins) if all(pin is not None for pin in pins) else None
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug("Failed to read cached release pre-release pins", exc_info=True)
        return None


def get_cached_update_available() -> tuple[bool, str | None]:
    """Check for updates using only a fresh local cache entry.

    This is the startup fast path: it never contacts PyPI. Stale, missing,
    corrupt, or unparsable cache data is treated as "no cached update answer" so
    callers can launch immediately and let a background update check refresh the
    cache later.

    Returns:
        A `(available, latest)` tuple. `latest` is `None` when the cache cannot
            provide a fresh answer.
    """
    try:
        installed = _parse_version(__version__)
    except InvalidVersion:
        logger.warning(
            "Installed version %r is not PEP 440 compliant; "
            "cache-only update checks disabled for this install",
            __version__,
        )
        return False, None

    cache_key = "version_prerelease" if installed.is_prerelease else "version"
    try:
        if not CACHE_FILE.exists():
            return False, None
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, None
        checked_at = data.get("checked_at")
        checked_at = _coerce_checked_at(checked_at)
        if checked_at is None:
            return False, None
        if time.time() - checked_at >= CACHE_TTL:
            return False, None
        value = data.get(cache_key)
        if not isinstance(value, str):
            return False, None
        return _parse_version(value) > installed, value
    except OSError, json.JSONDecodeError, TypeError, InvalidVersion:
        logger.debug("Failed to read cache-only update answer", exc_info=True)
        return False, None


def _coerce_checked_at(value: object) -> float | None:
    """Return a valid epoch timestamp from cached state, or `None`."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    checked_at = float(value)
    if not math.isfinite(checked_at):
        return None
    try:
        datetime.fromtimestamp(checked_at, tz=UTC)
    except OverflowError, OSError, ValueError:
        return None
    return checked_at


def get_last_update_check_time() -> float | None:
    """Return the epoch time of the last PyPI update check, or `None`.

    Reads the `checked_at` stamp recorded in `CACHE_FILE` when the update cache
    is written (primarily by `get_latest_version`; also seeded by
    `_write_release_prerelease_pins`). Missing, corrupt, or non-numeric
    data fail-soft to `None` so callers can render an "unknown" state without
    contacting the network.
    """
    try:
        if not CACHE_FILE.exists():
            return None
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        checked_at = data.get("checked_at")
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug("Failed to read last update check time", exc_info=True)
        return None
    return _coerce_checked_at(checked_at)


def is_update_cache_fresh(checked_at: float | None) -> bool:
    """Return whether a recorded check stamp is still within `CACHE_TTL`.

    Lets status surfaces tell "the cache expired" apart from "the cache is
    current but holds no usable answer for this install" — states that
    `get_cached_update_available` collapses into the same `(False, None)`
    result. Takes the stamp instead of reading it so a caller that already
    called `get_last_update_check_time` does not read `CACHE_FILE` twice and
    risk straddling a concurrent refresh.

    Args:
        checked_at: Epoch time of the last recorded check, as returned by
            `get_last_update_check_time`.

    Returns:
        `True` when `checked_at` is set and younger than `CACHE_TTL`.
    """
    return checked_at is not None and time.time() - checked_at < CACHE_TTL


def _canonical_prerelease_pin(raw: object) -> str | None:
    """Return the canonical targeted pre-release pin for `raw`, or `None`.

    `raw` is a single `Requires-Dist`-style requirement string (from PyPI
    metadata or a round-tripped cache entry, which may be non-string or
    non-PEP-508 junk). It qualifies as a *targeted pre-release constraint* — safe
    to hand uv as a first-party constraint that admits exactly one pre-release
    without widening the candidate set for anything else — only when it is:

    - **mandatory** — no environment marker at all, so it is neither gated behind
        an optional `extra` (`; extra == "litellm"`) nor conditioned on
        the target interpreter/platform (`; python_version >= "3.10"`);
    - a **positive exact pin** — the specifier set is a single `==`/`===` clause;
    - whose pinned version is a **pre-release** (`0.7.0a7`, `1.2.0rc1`, ...).

    Everything else returns `None`, matching the constraints uv would actually
    need:

    - upper bounds such as `pydantic<2.14.0a0` (not a positive pin);
    - exclusions such as `package!=1.0rc1` (not a positive pin);
    - extra-gated pins such as `package==1.0rc1; extra == "x"` (not mandatory);
    - interpreter/platform-gated pins such as `pkg==1a1; python_version < "3.0"`.

    Marker-bearing pins are intentionally out of the supported contract: the uv
    tool receipt may target a different interpreter than the one currently
    running dcode, so evaluating `python_version`/`sys_platform` markers here
    could resolve them against the wrong environment. Rather than guess, the
    initial contract is limited to unconditional exact pins (which covers the
    real-world `deepagents==0.7.0a7` SDK pin); widening it later must evaluate
    markers against the *target* environment, not the running one.

    Returns:
        The canonical pin string (e.g. `"deepagents==0.7.0a7"`), or `None` when
            `raw` falls outside the contract above.
    """
    if not isinstance(raw, str):
        return None
    # Deferred: every launch imports this module, and only requirement parsing
    # needs this import.
    from packaging.requirements import InvalidRequirement, Requirement

    try:
        requirement = Requirement(raw)
    except InvalidRequirement:
        logger.debug("Skipping unparseable Requires-Dist entry: %r", raw)
        return None
    specifiers = list(requirement.specifier)
    if len(specifiers) != 1:
        return None
    specifier = specifiers[0]
    if specifier.operator not in {"==", "==="}:
        return None
    try:
        version = Version(specifier.version)
    except InvalidVersion:
        logger.debug(
            "Skipping unparseable requirement version: %r",
            specifier.version,
        )
        return None
    if not version.is_prerelease:
        return None
    # Only reached for a single positive `==`/`===` pin to a pre-release — the
    # one shape inside the contract. A marker still disqualifies it (see the
    # docstring), but because it would *otherwise* qualify, log the drop so a
    # future marker-gated SDK pin that silently resolves to no admission is
    # greppable. Checking the marker here (rather than first) keeps this quiet
    # for ordinary extra-gated optional deps, which never reach this point.
    if requirement.marker is not None:
        logger.debug(
            "Skipping marker-gated pre-release pin outside the targeted "
            "contract (marker %r): %r",
            str(requirement.marker),
            raw,
        )
        return None
    return f"{canonicalize_name(requirement.name)}=={version}"


def _prerelease_pin_requirements(
    requirements: Sequence[object] | None,
) -> list[str]:
    """Return the mandatory, unconditional, exact pre-release pins in a metadata list.

    Accepts the raw `Requires-Dist` list from PyPI metadata, which may contain
    non-string or non-PEP-508 junk; such entries are skipped rather than raising
    so one malformed line cannot poison the whole check. Each entry is classified
    by `_canonical_prerelease_pin`; see it for the supported contract.

    Returns:
        A sorted list of canonical pin strings (e.g. `["deepagents==0.7.0a7"]`).
            Empty when the release needs no targeted pre-release admission.
    """
    if not requirements:
        return []
    pins: set[str] = set()
    for raw in requirements:
        pin = _canonical_prerelease_pin(raw)
        if pin is not None:
            pins.add(pin)
    return sorted(pins)


def _atomic_write_cache(data: dict[str, Any]) -> None:
    """Write `data` to `CACHE_FILE` as JSON atomically.

    A plain `write_text` truncates the file before writing, so a crash or a
    concurrent reader/writer can observe a half-written cache. Serializing to a
    sibling temp file and `os.replace`-ing it into place makes the swap atomic,
    so readers always see either the old or new contents — never a partial one.

    Raises:
        OSError: If the cache directory or temp file cannot be written, or the
            atomic replace fails. Callers handle reporting.
    """
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=CACHE_FILE.parent, prefix=".latest_version-", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        tmp_path.replace(CACHE_FILE)
    except OSError:
        with suppress(OSError):
            tmp_path.unlink()
        raise


def _write_release_prerelease_pins(version: str, pins: Sequence[str]) -> None:
    """Cache the targeted pre-release pins a release requires (versioned cache)."""
    try:
        data: dict[str, Any]
        if CACHE_FILE.exists():
            loaded = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            data = loaded if isinstance(loaded, dict) else {}
        else:
            data = {}
        values = data.get(_RELEASE_PRERELEASE_PINS_KEY)
        if not isinstance(values, dict):
            values = {}
        values[version] = list(pins)
        data[_RELEASE_PRERELEASE_PINS_KEY] = values
        data.setdefault("checked_at", time.time())
        _atomic_write_cache(data)
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug(
            "Failed to write release pre-release pins cache",
            exc_info=True,
        )


def _pypi_request_kwargs(*, bypass_cache: bool) -> dict[str, Any]:
    """Build `requests.get` keyword arguments for a PyPI metadata request.

    PyPI's JSON API is served through a CDN (Fastly). Bypassing only the local
    on-disk cache is not enough immediately after a release: an edge node can
    keep serving a stale copy for a few seconds until the purge propagates, so
    a forced check may still report "already on the latest version" until a
    retry. When `bypass_cache` is set, send no-cache request headers and a
    unique cache-busting query parameter so the CDN cache key misses and the
    response is fetched fresh from origin.

    Args:
        bypass_cache: When `True`, defeat CDN edge caching as well as the local
            cache.

    Returns:
        Keyword arguments to pass to `requests.get`. Callers still pass
        `timeout` explicitly so the timeout lint rule can see it.
    """
    headers = {"User-Agent": USER_AGENT}
    kwargs: dict[str, Any] = {"headers": headers}
    if bypass_cache:
        headers["Cache-Control"] = "no-cache"
        headers["Pragma"] = "no-cache"
        kwargs["params"] = {"_": uuid.uuid4().hex}
    return kwargs


def get_latest_version(
    *,
    bypass_cache: bool = False,
    include_prereleases: bool = False,
) -> str | None:
    """Fetch the latest deepagents-code version from PyPI, with caching.

    Results are cached to `CACHE_FILE` to avoid repeated network calls.
    The cache stores both the latest stable and pre-release versions so a
    single PyPI request serves both code paths.

    Args:
        bypass_cache: Skip the cache and always hit PyPI.
        include_prereleases: When `True`, consider pre-release versions
            (alpha, beta, rc). Stable users should leave this `False`.

    Returns:
        The latest version string, or `None` on any failure.
    """
    cache_key = "version_prerelease" if include_prereleases else "version"
    cached_version: str | None = None

    try:
        if not bypass_cache and CACHE_FILE.exists():
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            fresh = time.time() - data.get("checked_at", 0) < CACHE_TTL
            if fresh and cache_key in data:
                value = data[cache_key]
                cached_version = value if isinstance(value, str) else None
            release_times = data.get("release_times")
            has_installed_release_time = (
                isinstance(release_times, dict) and __version__ in release_times
            )
            if fresh and cache_key in data and has_installed_release_time:
                return cached_version
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug("Failed to read update-check cache", exc_info=True)

    try:
        import requests
    except ImportError:
        logger.warning(
            "requests package not installed — update checks disabled. "
            "Install with: uv tool install --reinstall -U deepagents-code "
            "--with requests"
        )
        return cached_version

    try:
        resp = requests.get(
            PYPI_URL,
            timeout=3,
            **_pypi_request_kwargs(bypass_cache=bypass_cache),
        )
        resp.raise_for_status()
        payload = resp.json()
        info = payload.get("info")
        if not isinstance(info, dict):
            logger.debug("PyPI response missing object 'info' key")
            return cached_version
        value = info.get("version")
        if not isinstance(value, str):
            logger.debug("PyPI response missing string 'info.version' key")
            return cached_version
        stable = value
        releases: dict[str, list[object]] = payload.get("releases", {})
        if not releases:
            logger.debug("PyPI response missing or empty 'releases' key")
        prerelease = _latest_from_releases(releases, include_prereleases=True)
        stable_prerelease_pins = _prerelease_pin_requirements(info.get("requires_dist"))
    except requests.RequestException, OSError, KeyError, json.JSONDecodeError:
        logger.debug("Failed to fetch latest version from PyPI", exc_info=True)
        return cached_version

    release_times = _extract_release_times(
        payload, stable=stable, prerelease=prerelease, installed=__version__
    )

    # Preserve per-version pre-release-pin entries written by
    # `_write_release_prerelease_pins` for *other* versions; this refresh only
    # knows the pins for `stable`, so merge rather than overwrite the map
    # (otherwise a routine check would evict a cached answer and force a re-fetch
    # that, on a PyPI hiccup, falls back to the conservative empty-pins default).
    prerelease_pins: dict[str, Any] = {}
    try:
        if CACHE_FILE.exists():
            existing = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                cached_pins = existing.get(_RELEASE_PRERELEASE_PINS_KEY)
                if isinstance(cached_pins, dict):
                    prerelease_pins = cached_pins
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug(
            "Failed to read cached pre-release pins before refresh", exc_info=True
        )
    prerelease_pins[stable] = stable_prerelease_pins

    try:
        _atomic_write_cache(
            {
                "version": stable,
                "version_prerelease": prerelease,
                "release_times": release_times,
                _RELEASE_PRERELEASE_PINS_KEY: prerelease_pins,
                "checked_at": time.time(),
            }
        )
    except OSError:
        logger.debug("Failed to write update-check cache", exc_info=True)

    return prerelease if include_prereleases else stable


def release_prerelease_pins(
    version: str | None,
    *,
    bypass_cache: bool = False,
) -> list[str]:
    """Return the targeted pre-release pins installing `version` requires.

    A stable `deepagents-code` release may mandate an exact pre-release
    dependency (for example `deepagents==0.7.0a7`). This resolves those pins from
    the release's PyPI metadata so command builders can pass them to uv as
    first-party constraints — admitting *only* the named pre-release rather than
    opting the whole resolution into pre-releases with a global `--prerelease
    allow`.

    Args:
        version: `deepagents-code` version to inspect.
        bypass_cache: Skip cached release metadata and fetch PyPI directly.

    Returns:
        A sorted list of exact pin strings (e.g. `["deepagents==0.7.0a7"]`), or
            an empty list when the release needs no targeted pre-release
            admission.

    Note:
        On any lookup failure (no `requests`, network/parse error) this returns
        `[]` — "no pre-release admission". That is deliberately conservative
        rather than fail-safe: the truly safe default would be to admit
        pre-releases, but a spurious non-empty result would make
        `prerelease_upgrade_supported` *refuse* the upgrade outright on non-uv
        installs (Homebrew/other), regressing the common case. `[]` keeps those
        installs upgradable; the cost is that, during a PyPI outage, a stable
        release that genuinely pins a pre-release dependency may be installed
        stable-only (and may then fail to resolve). Failures are logged at
        `warning` so the blind decision is at least visible.
    """
    if not version:
        return []
    try:
        if not bypass_cache and CACHE_FILE.exists():
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                values = data.get(_RELEASE_PRERELEASE_PINS_KEY)
                if isinstance(values, dict):
                    cached = values.get(version)
                    if isinstance(cached, list):
                        # Re-validate every stored entry against the current
                        # contract rather than trusting the raw JSON: these
                        # strings are written verbatim into a uv constraints
                        # file, which honors directives like `-r`/`-c`/`--hash`.
                        # A dropped or altered entry means the value drifted or
                        # was tampered with (CACHE_FILE is user-local state), so
                        # fall through to a fresh fetch rather than feed a
                        # partial or mutated constraint set to uv.
                        revalidated: set[str] = set()
                        for raw_pin in cached:
                            pin = _canonical_prerelease_pin(raw_pin)
                            if pin is not None:
                                revalidated.add(pin)
                        if len(revalidated) == len(cached):
                            return sorted(revalidated)
    except OSError, json.JSONDecodeError, TypeError:
        logger.debug(
            "Failed to read release pre-release pins cache",
            exc_info=True,
        )

    try:
        import requests
    except ImportError:
        logger.warning(
            "requests package not installed — cannot check whether v%s pins a "
            "pre-release dependency; assuming no pre-release admission",
            version,
        )
        return []

    try:
        url = f"{PYPI_URL.removesuffix('/json')}/{version}/json"
        resp = requests.get(
            url,
            timeout=3,
            **_pypi_request_kwargs(bypass_cache=bypass_cache),
        )
        resp.raise_for_status()
        payload = resp.json()
        info = payload.get("info")
        requires = info.get("requires_dist") if isinstance(info, dict) else None
        pins = _prerelease_pin_requirements(requires)
    except requests.RequestException, OSError, KeyError, json.JSONDecodeError:
        logger.warning(
            "Failed to fetch dependency metadata for v%s from PyPI; assuming "
            "no pre-release admission",
            version,
            exc_info=True,
        )
        return []

    _write_release_prerelease_pins(version, pins)
    return pins


def release_requires_prereleases(
    version: str | None,
    *,
    bypass_cache: bool = False,
) -> bool:
    """Return whether installing `version` needs uv pre-release admission.

    Boolean view over `release_prerelease_pins`, kept for display-only callers
    that only decide *whether* to show a pre-release-aware upgrade hint, not
    which pins to constrain. `True` iff the release mandates at least one exact
    pre-release dependency.

    Args:
        version: `deepagents-code` version to inspect.
        bypass_cache: Skip cached release metadata and fetch PyPI directly.
    """
    return bool(release_prerelease_pins(version, bypass_cache=bypass_cache))


def _extract_release_times(
    payload: dict[str, Any],
    *,
    stable: str,
    prerelease: str | None,
    installed: str | None = None,
) -> dict[str, str]:
    """Pull `upload_time_iso_8601` for the given versions out of a PyPI payload.

    PyPI lists per-file uploads; the first file's timestamp is used as a
    stand-in for the release's publish time (files typically land within
    seconds of each other). Looks up both versions under `releases[ver]`
    rather than `payload["urls"]`, which reflects the project's
    `info.version` and may not match `stable` when the latest on PyPI is
    a pre-release.

    Args:
        payload: Parsed PyPI JSON response.
        stable: Latest stable version string.
        prerelease: Latest pre-release version string, if any.
        installed: Currently installed version string, if it should be cached.

    Returns:
        Mapping of version string to ISO-8601 upload time. Silently drops
        versions whose timestamp is missing or malformed.
    """
    times: dict[str, str] = {}
    releases = payload.get("releases")
    if not isinstance(releases, dict):
        return times
    for ver in (stable, prerelease, installed):
        if not ver:
            continue
        files = releases.get(ver)
        if not isinstance(files, list) or not files:
            continue
        ts = _upload_time(files[0])
        if ts:
            times[ver] = ts
    return times


def _upload_time(file_entry: object) -> str | None:
    """Return `upload_time_iso_8601` from a PyPI file entry, or `None`."""
    if not isinstance(file_entry, dict):
        return None
    # `isinstance(..., dict)` narrows to `dict[Unknown, Unknown]`, so `.get()`
    # overload resolution is ambiguous. PyPI payloads are str-keyed in practice
    # and the `isinstance(value, str)` check below validates the result anyway.
    value = file_entry.get("upload_time_iso_8601")
    return value if isinstance(value, str) else None


def get_release_time(version: str | None) -> str | None:
    """Return the cached ISO-8601 upload time for `version`, or `None`.

    Only versions captured during a prior `get_latest_version` call are
    available; unknown versions, or a `None` input, return `None`.
    """
    if not version:
        return None
    try:
        if CACHE_FILE.exists():
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                times = data.get("release_times")
                if isinstance(times, dict):
                    value = times.get(version)
                    if isinstance(value, str):
                        return value
    except OSError, json.JSONDecodeError:
        logger.debug("Failed to read release_times from cache", exc_info=True)
    return None


def _format_age_from_iso(iso: str | None) -> str:
    """Return `'released Nd ago'` for an ISO-8601 timestamp, or `""` on failure."""
    if not iso:
        return ""
    from deepagents_code.sessions import format_relative_timestamp

    age = format_relative_timestamp(iso)
    return f"released {age}" if age else ""


def format_release_age(version: str | None) -> str:
    """Return a human-readable age for `version` (e.g., `'released 3d ago'`).

    Returns an empty string when the upload time is unknown (cache entry
    lacks `release_times` for this version, or a `None` version) so callers
    can concatenate unconditionally.
    """
    return _format_age_from_iso(get_release_time(version))


def format_age_suffix(version: str | None) -> str:
    """Return `", released Nd ago"` for `version`, or `""` when unknown.

    The `", "` separator is included so callers can splice the age into a
    parenthetical unconditionally — if the age is unknown, the empty
    string collapses cleanly into the surrounding text.
    """
    age = format_release_age(version)
    return f", {age}" if age else ""


def format_release_age_parenthetical(version: str | None) -> str:
    """Return `" (released Nd ago)"` for `version`, or `""` when unknown."""
    age = format_release_age(version)
    return f" ({age})" if age else ""


def _days_old_from_iso(iso: str | None) -> int | None:
    """Return whole elapsed days for an ISO-8601 timestamp, or `None` on failure."""
    if not iso:
        return None
    try:
        dt = datetime.fromisoformat(iso).astimezone()
    except ValueError, TypeError:
        logger.debug(
            "Failed to parse release timestamp %r for installed age",
            iso,
            exc_info=True,
        )
        return None

    days = (datetime.now(tz=dt.tzinfo) - dt).days
    return max(days, 0)


def format_installed_age_suffix(version: str | None) -> str:
    """Return `" (N days old)"` for installed versions at least a week old."""
    days = _days_old_from_iso(get_release_time(version))
    if days is None or days < INSTALLED_AGE_NOTICE_DAYS:
        return ""
    unit = "day" if days == 1 else "days"
    return f" ({days} {unit} old)"


def installed_days_old() -> int | None:
    """Return whole days since the installed version's release, or `None`.

    Cache-only (`get_release_time`), so it never blocks on the network.
    Returns `None` when the release time is unknown (cold cache or an
    unparseable timestamp). Best-effort: any unexpected error degrades to
    `None` rather than propagating, since this runs on the startup path.
    """
    try:
        return _days_old_from_iso(get_release_time(__version__))
    except Exception:
        logger.debug("Failed to compute installed version age", exc_info=True)
        return None


def is_installation_stale() -> bool:
    """Return whether an older installed version should warn about updating.

    `True` only when a fresh cache says an update is available and the installed
    version's release is at least `INSTALLED_STALE_NOTICE_DAYS` old. Returns
    `False` for editable/dev installs and installs from version control (release
    age is meaningless there), when
    update checks are disabled (the opt-out silences this too), and when the age
    or update answer is unknown.

    Best-effort: any unexpected error degrades to `False` rather than
    propagating, so this cosmetic check can never abort TUI startup.
    """
    from deepagents_code.config import _get_vcs_install_source, _is_editable_install

    try:
        if (
            _is_editable_install()
            or _get_vcs_install_source() is not None
            or not is_update_check_enabled()
        ):
            return False
        available, _ = get_cached_update_available()
        if not available:
            return False
        days = installed_days_old()
    except Exception:
        logger.debug("Failed to determine installation staleness", exc_info=True)
        return False
    return days is not None and days >= INSTALLED_STALE_NOTICE_DAYS


def get_sdk_release_time(
    version: str | None, *, bypass_cache: bool = False
) -> str | None:
    """Return the ISO-8601 upload time for `deepagents` SDK `version`.

    Reads from `CACHE_FILE` under `sdk_release_times`, falling back to a
    single PyPI fetch on cache miss and writing the result back so
    subsequent calls stay local.

    Args:
        version: Installed SDK version string.
        bypass_cache: Skip the cache read and always hit PyPI.

            The result is still written back to the cache.

    Returns:
        The ISO-8601 upload timestamp, or `None` on any failure (missing
            version, unresolvable on PyPI, `requests` unavailable, or
            network error).
    """
    if not version:
        return None

    try:
        if not bypass_cache and CACHE_FILE.exists():
            data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                times = data.get(_SDK_RELEASE_TIMES_KEY)
                if isinstance(times, dict):
                    cached = times.get(version)
                    if isinstance(cached, str):
                        return cached
    except OSError, json.JSONDecodeError:
        logger.debug("Failed to read sdk release_times from cache", exc_info=True)

    try:
        import requests
    except ImportError:
        logger.debug("requests unavailable — SDK release time lookup disabled")
        return None

    try:
        resp = requests.get(
            SDK_PYPI_URL,
            timeout=3,
            **_pypi_request_kwargs(bypass_cache=bypass_cache),
        )
        resp.raise_for_status()
        payload = resp.json()
        releases = payload.get("releases")
        if not isinstance(releases, dict):
            return None
        files = releases.get(version)
        if not isinstance(files, list) or not files:
            return None
        iso = _upload_time(files[0])
    except requests.RequestException, OSError, json.JSONDecodeError:
        logger.debug("Failed to fetch SDK release time from PyPI", exc_info=True)
        return None

    if iso:
        _write_sdk_release_time(version, iso)
    return iso


def _write_sdk_release_time(version: str, iso: str) -> None:
    """Merge a single SDK release timestamp into `CACHE_FILE`.

    A corrupt existing cache is overwritten rather than propagating the
    decode error — otherwise every caller would keep paying the PyPI
    round-trip because the write never succeeds.
    """
    data: dict[str, object] = {}
    if CACHE_FILE.exists():
        try:
            raw = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning(
                "SDK release-time cache is corrupt; overwriting", exc_info=True
            )
        except OSError:
            logger.debug("Failed to read SDK release-time cache", exc_info=True)
            return
        else:
            if isinstance(raw, dict):
                data = raw

    times: dict[str, str] = {}
    existing = data.get(_SDK_RELEASE_TIMES_KEY)
    if isinstance(existing, dict):
        times.update(
            {
                k: v
                for k, v in existing.items()
                if isinstance(k, str) and isinstance(v, str)
            }
        )
    times[version] = iso
    data[_SDK_RELEASE_TIMES_KEY] = times
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        logger.debug("Failed to write SDK release time to cache", exc_info=True)


def format_sdk_release_age(version: str | None) -> str:
    """Return a human-readable age for SDK `version` (e.g., `'released 3d ago'`).

    May trigger a single PyPI fetch on cache miss (3s timeout). Returns an
    empty string on any failure so callers can concatenate unconditionally.
    """
    return _format_age_from_iso(get_sdk_release_time(version))


def format_sdk_age_suffix(version: str | None) -> str:
    """Return `", released Nd ago"` for SDK `version`, or `""` when unknown.

    The `", "` separator is included so callers can splice the age into a
    line unconditionally — if the age is unknown, the empty string
    collapses cleanly into the surrounding text. May trigger a single
    PyPI fetch on cache miss.
    """
    age = format_sdk_release_age(version)
    return f", {age}" if age else ""


def _read_update_state() -> dict[str, object]:
    """Read the shared update state file.

    Returns:
        Parsed dict, or empty dict on missing/corrupt file.
    """
    try:
        if UPDATE_STATE_FILE.exists():
            raw = json.loads(UPDATE_STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return raw
    except OSError, json.JSONDecodeError:
        logger.debug("Failed to read update state file", exc_info=True)
    return {}


def _write_update_state(
    patch: dict[str, object], *, remove_keys: tuple[str, ...] = ()
) -> bool:
    """Merge *patch* into the shared update state file and drop *remove_keys*.

    Args:
        patch: Keys to merge into the existing state.
        remove_keys: Keys to drop from the existing state before writing.

    Returns:
        `True` if the state was persisted, `False` if the write failed (the
            error is logged, not raised, so callers stay fail-soft but can surface
            the miss when a stale state has user-visible consequences).
    """
    data = _read_update_state()
    for key in remove_keys:
        data.pop(key, None)
    data.update(patch)
    try:
        UPDATE_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        UPDATE_STATE_FILE.write_text(json.dumps(data), encoding="utf-8")
    except OSError:
        logger.warning(
            "Failed to write update state to %s",
            UPDATE_STATE_FILE,
            exc_info=True,
        )
        return False
    return True


def should_defer_startup_auto_update_for_resume() -> bool:
    """Return whether a resumed session is still in its update grace period.

    The first resumed launch starts a fixed grace period. Later resumes do not
    extend it, so a resume-only workflow eventually follows the normal startup
    auto-update path. If the marker cannot be persisted, fail closed and run
    the update path rather than allowing an unbounded bypass.
    """
    data = _read_update_state()
    now = time.time()
    deferred_at = _coerce_checked_at(data.get(_RESUME_AUTO_UPDATE_DEFERRED_AT_KEY))
    if deferred_at is None or deferred_at > now:
        return _write_update_state({_RESUME_AUTO_UPDATE_DEFERRED_AT_KEY: now})
    return now - deferred_at < RESUME_AUTO_UPDATE_GRACE_PERIOD


def clear_resume_auto_update_deferral() -> None:
    """Reset the resume grace period after a normal interactive launch."""
    data = _read_update_state()
    if _RESUME_AUTO_UPDATE_DEFERRED_AT_KEY not in data:
        return
    _write_update_state({}, remove_keys=(_RESUME_AUTO_UPDATE_DEFERRED_AT_KEY,))


def should_skip_startup_auto_update_after_failure(version: str) -> bool:
    """Return whether startup auto-update should skip a recently failed version.

    A deferred migration is not a failure, so it never starts the cooldown.
    """
    data = _read_update_state()
    failed_version = data.get(_STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY)
    failed_at = data.get(_STARTUP_AUTO_UPDATE_FAILED_AT_KEY)
    return bool(
        failed_version == version
        and data.get(_STARTUP_AUTO_UPDATE_DEFERRED_KEY) is not True
        and isinstance(failed_at, (int, float))
        and time.time() - failed_at < STARTUP_AUTO_UPDATE_FAILURE_COOLDOWN
    )


def mark_startup_auto_update_failed(version: str, *, deferred: bool = False) -> bool:
    """Persist a same-version marker for a failed or deferred startup auto-update.

    Only a failure starts a retry cooldown; a deferral is retried on the next
    launch that finds no other session running.

    Args:
        version: Target version the attempt did not install.
        deferred: Whether the attempt deliberately deferred a Python migration
            rather than failing, so the next launch can say so and retry once
            no other session is running.

    Returns:
        `True` if the marker was written, `False` otherwise.
    """
    return _write_update_state(
        {
            _STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY: version,
            _STARTUP_AUTO_UPDATE_FAILED_AT_KEY: time.time(),
            _STARTUP_AUTO_UPDATE_DEFERRED_KEY: deferred,
        }
    )


def startup_auto_update_was_deferred(version: str) -> bool:
    """Return whether the last startup attempt at `version` deferred a migration."""
    data = _read_update_state()
    return (
        data.get(_STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY) == version
        and data.get(_STARTUP_AUTO_UPDATE_DEFERRED_KEY) is True
    )


def clear_startup_auto_update_failure(version: str) -> None:
    """Clear a startup auto-update failure marker for `version` if present."""
    data = _read_update_state()
    if data.get(_STARTUP_AUTO_UPDATE_FAILED_VERSION_KEY) != version:
        return
    _write_update_state({}, remove_keys=_STARTUP_AUTO_UPDATE_FAILURE_KEYS)


def should_notify_update(latest: str) -> bool:
    """Return whether the user should be notified about version *latest*.

    Throttles notifications to at most once per `CACHE_TTL` period for a
    given version, preventing repeated banners every session.

    Args:
        latest: The version string to check against.

    Returns:
        `True` if the user should see the update banner, `False` if the
            notification was already shown within the `CACHE_TTL` window.
    """
    data = _read_update_state()
    notified_at = data.get("notified_at", 0)
    notified_version = data.get("notified_version")
    return not (
        isinstance(notified_at, (int, float))
        and notified_version == latest
        and time.time() - notified_at < CACHE_TTL
    )


def mark_update_notified(latest: str) -> None:
    """Record that the user was notified about version *latest*.

    Writes into the shared update state file so a subsequent
    `should_notify_update` call can suppress duplicate banners.

    Args:
        latest: The version string that was shown.
    """
    _write_update_state({"notified_at": time.time(), "notified_version": latest})


def clear_update_notified() -> None:
    """Clear the "already notified" marker so the update modal re-opens next launch.

    Removes both `notified_at` and `notified_version` from the shared
    update state file.
    """
    _write_update_state({}, remove_keys=("notified_at", "notified_version"))


def is_update_available(
    *,
    bypass_cache: bool = False,
    include_prereleases: bool | None = None,
) -> tuple[bool, str | None]:
    """Check whether a newer version of deepagents-code is available.

    When the installed version is a pre-release (e.g. `0.0.35a1`),
    pre-release versions on PyPI are included in the comparison so alpha
    testers are notified of newer alphas and the eventual stable release.
    Stable installs only compare against stable PyPI releases unless
    `include_prereleases` is explicitly set.

    Args:
        bypass_cache: Skip the cache and always hit PyPI.
        include_prereleases: Override whether alpha/beta/rc releases are
            considered. When `None`, this follows the installed version.

    Returns:
        A `(available, latest)` tuple.

            `latest` is the PyPI version string when it was fetched and parsed
            successfully, or `None` when the PyPI check itself fails (network
            error, unparseable response, or non-PEP 440 installed version).
            `available` is `True` only when `latest` is strictly newer than
            the installed version. Callers can therefore distinguish "already
            up to date" (`(False, "1.2.3")`) from "could not reach PyPI"
            (`(False, None)`).
    """
    try:
        installed = _parse_version(__version__)
    except InvalidVersion:
        logger.warning(
            "Installed version %r is not PEP 440 compliant; "
            "update checks disabled for this install",
            __version__,
        )
        return False, None

    include_prereleases = _resolve_include_prereleases(
        include_prereleases,
        installed=installed,
    )
    latest = get_latest_version(
        bypass_cache=bypass_cache,
        include_prereleases=include_prereleases,
    )
    if latest is None:
        return False, None

    try:
        return _parse_version(latest) > installed, latest
    except InvalidVersion:
        logger.debug("Failed to compare versions", exc_info=True)
        return False, None


# ---------------------------------------------------------------------------
# Install method detection
# ---------------------------------------------------------------------------


def _resolve_include_prereleases(
    include_prereleases: bool | None,
    *,
    installed: Version | None = None,
) -> bool:
    """Resolve update channel preference from the requested or installed channel.

    Args:
        include_prereleases: Explicit channel preference, or `None` to infer
            from the installed version.
        installed: Parsed installed version to reuse when the caller already
            has one.

    Returns:
        `True` when pre-release versions should be considered.
    """
    if include_prereleases is not None:
        return include_prereleases
    if installed is None:
        try:
            installed = _parse_version(__version__)
        except InvalidVersion:
            logger.warning(
                "Installed version %r is not PEP 440 compliant; "
                "defaulting to stable-only upgrades",
                __version__,
            )
            return False
    return installed.is_prerelease


def vcs_install_update_message(source: str) -> str:
    """Explain why an install from version control is not updated to a release.

    Args:
        source: Display form of the source, from `_get_vcs_install_source`.

    Returns:
        The message, including both ways forward: reinstalling from the same
        source, or moving to released versions with the installer.
    """
    return (
        f"dcode was installed from {source}, so release updates are turned off: "
        "one would replace that source with the published release. Reinstall "
        "from the same source to pick up newer commits, or switch to released "
        f"versions with the installer: {INSTALL_SCRIPT_COMMAND}"
    )


def vcs_install_auto_update_message(source: str) -> str:
    """Explain why auto-update cannot be toggled for a version-control install.

    Args:
        source: Display form of the source, from `_get_vcs_install_source`.

    Returns:
        The one-line message.
    """
    return f"Auto-updates are not available for installs from {source}."


def detect_install_method() -> InstallMethod:
    """Detect how `deepagents-code` was installed.

    Checks `sys.prefix` against known paths for uv and Homebrew.

    Returns:
        The detected install method: `'uv'`, `'brew'`, `'other'`, or `'unknown'`
            (editable/dev installs).
    """
    from deepagents_code.config import _is_editable_install

    prefix = sys.prefix
    # uv tool installs live under ~/.local/share/uv/tools/
    if "/uv/tools/" in prefix or "\\uv\\tools\\" in prefix:
        return "uv"
    # Homebrew prefixes
    if any(
        prefix.startswith(p)
        for p in ("/opt/homebrew", "/usr/local/Cellar", "/home/linuxbrew")
    ):
        return "brew"
    # Editable / dev installs — don't auto-upgrade
    if _is_editable_install():
        return "unknown"
    return "other"


def upgrade_command(
    method: InstallMethod | None = None,
    *,
    include_prereleases: bool | None = None,
    version: str | None = None,
) -> str:
    """Return the shell command to upgrade `deepagents-code`.

    Falls back to the documented uv command for display-only guidance.

    Args:
        method: Install method override.

            Auto-detected if `None`.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel. When `True`,
            returns the uv pre-release command regardless of `method`, since
            only uv can be steered onto the pre-release channel.
        version: Optional exact `deepagents-code` version pin for uv guidance.
    """
    include_prereleases = _resolve_include_prereleases(include_prereleases)
    if version is not None:
        requirement = _dcode_extras_requirement((), version=version)
        cmd = f"uv tool install -U {requirement}"
        if include_prereleases:
            cmd += " --prerelease allow"
        return cmd
    if include_prereleases:
        return _UV_PRERELEASE_UPGRADE_COMMAND
    if method is None:
        method = detect_install_method()
    return _UPGRADE_COMMANDS.get(method, FALLBACK_UPGRADE_COMMAND)


def prerelease_upgrade_supported(
    method: InstallMethod | None = None,
) -> tuple[bool, str | None]:
    """Return whether pre-release upgrades are supported for the install method.

    Pre-release channel switching is only safe for `uv tool` installs, where
    `uv tool upgrade --prerelease allow` re-resolves against the pre-release
    feed. Other package managers can't be steered onto that channel, so callers
    should refuse before promising an upgrade.

    Args:
        method: Install method override.

            Auto-detected if `None`.

    Returns:
        A `(supported, reason)` tuple. `reason` is `None` when supported, else a
        user-facing explanation of why the pre-release upgrade is refused.
    """
    if method is None:
        method = detect_install_method()
    if method != "uv":
        return False, _PRERELEASE_UNSUPPORTED_MESSAGE
    return True, None


_DEPENDENCY_REFRESH_UNSUPPORTED: dict[InstallMethod, str] = {
    "unknown": "Editable install detected — skipping dependency refresh.",
    "brew": (
        "Homebrew install detected — dependency-only refresh is not "
        "supported without upgrading deepagents-code."
    ),
    "other": (
        "Unsupported install method detected — cannot refresh dependencies "
        "without knowing which environment provides `dcode`."
    ),
}
"""Why each non-uv install method can't do a dependency-only refresh."""


def dependency_refresh_supported(
    method: InstallMethod | None = None,
) -> tuple[bool, str | None]:
    """Return whether a dependency-only refresh is possible for the install.

    A dependency refresh reinstalls the *current* `deepagents-code` version with
    upgraded dependency resolution (`uv tool install -U deepagents-code==<v>`).
    Only uv-managed installs can express that without crossing to a newer app
    version, so callers should refuse before prompting or shelling out. This is
    the single source of truth for both the gate in the TUI and the refusal in
    `perform_dependency_refresh`.

    Args:
        method: Install method override. Auto-detected if `None`.

    Returns:
        A `(supported, reason)` tuple. `reason` is `None` when supported, else a
            user-facing explanation of why the refresh is refused.
    """
    if method is None:
        method = detect_install_method()
    if method == "uv":
        return True, None
    return False, _DEPENDENCY_REFRESH_UNSUPPORTED[method]


def _is_windows() -> bool:
    """Return whether the current platform uses Windows executable suffixes."""
    return os.name == "nt"


def _shell_quote(arg: str) -> str:
    """Quote *arg* for a uv command that dcode runs or prints.

    On Windows, `asyncio.create_subprocess_shell` runs commands through
    cmd.exe, which passes single quotes on to uv as part of the argument, and
    users paste printed commands into cmd.exe or PowerShell. Double quotes are
    the only quoting both shells remove. They suit every value quoted here:
    package names, versions, uv Python requests and Windows paths cannot
    contain a double quote.

    Returns:
        *arg* quoted for POSIX `sh`, or for both cmd.exe and PowerShell on
            Windows.
    """
    if not _is_windows():
        return shlex.quote(arg)
    return f'"{arg}"'


def _upgraded_entry_point(upgraded_bin_dir: Path, name: str) -> Path:
    """Find a console-script shim without searching outside uv's bin directory.

    On Windows, a console-script name without a suffix can refer to any
    executable extension in `PATHEXT`. Construct the candidate paths directly
    instead of using `shutil.which`: Python may include the current directory
    in a Windows `which` lookup even when a `path` argument is supplied.

    Args:
        upgraded_bin_dir: Directory containing uv's console-script shims.
        name: Console-script name to resolve.

    Returns:
        The first existing executable candidate in `upgraded_bin_dir`, or the
        suffixless candidate when no shim can be found.
    """
    filename = Path(name).name
    candidates = [filename]
    if _is_windows() and not Path(filename).suffix:
        pathext = os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD")
        candidates = [
            f"{filename}{suffix}"
            for suffix in pathext.split(";")
            if suffix.startswith(".") and Path(suffix).name == suffix
        ]

    for candidate_name in candidates:
        candidate = upgraded_bin_dir / candidate_name
        # Keep the selection lexical: resolving a legitimate uv shim follows
        # its symlink into the tool environment, while this check only guards
        # against a malformed name or PATHEXT escaping uv's bin directory.
        if candidate.parent != upgraded_bin_dir:
            continue
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            logger.debug("Could not inspect upgraded shim candidate %s", candidate)

    return upgraded_bin_dir / filename


@dataclass(frozen=True)
class ShadowedDcode:
    """A different dcode entry point is winning on PATH than the one we upgraded.

    Returned by `detect_shadowed_dcode` after a successful upgrade so the user
    can be warned that a *manually* launched `dcode` will pick up the wrong
    binary. The startup auto-update's own restart is unaffected: it re-execs
    `upgraded_bin` directly rather than going through a `PATH` lookup. The most
    common cause is a pre-uv install (e.g. a leftover from a previous
    `pipx`/`pip`-based install) earlier on `PATH` than the uv tool shims.

    A frozen dataclass rather than a `NamedTuple` (unlike the sibling
    `DependencyChange`) so `__post_init__` can enforce the conflict invariant
    the type's name promises: an instance only exists when there genuinely is
    a shadow. The producer already guarantees this, so the check is defensive
    against future direct construction, not a runtime gate on the hot path.
    """

    shadowing_bin: Path
    """Absolute path to the `dcode` (or `deepagents-code`) binary the user's
    `PATH` currently resolves first — the file their next `dcode` will run.

    Reported as the un-followed `shutil.which` result rather than its symlink
    target, since that's the file the user needs to either delete or demote
    on `PATH`.
    """

    upgraded_bin_dir: Path
    """Absolute path to the bin directory uv installed the upgraded shim into.

    Resolved via uv's documented executable-directory precedence (see
    `_uv_tool_bin_dir`).
    """

    entry_point: str | None = field(default=None, compare=False)
    """Console-script name requested from `PATH`.

    Kept separately from `shadowing_bin` because Windows `PATHEXT` can make
    the latter end in `.cmd` or `.bat`, even though uv installed an `.exe`
    shim for the same entry point.
    """

    def __post_init__(self) -> None:
        """Reject a non-conflict instance — the type's namesake invariant.

        If the shadowing binary already lives in the upgraded bin dir there is
        no shadow, and a warning built from it would tell the user a binary
        shadows itself. `detect_shadowed_dcode` returns `None` in that case, so
        this only fires on a misconstructed instance.

        Raises:
            ValueError: If `shadowing_bin` already resides in `upgraded_bin_dir`.
        """
        if self.shadowing_bin.parent == self.upgraded_bin_dir:
            msg = (
                f"ShadowedDcode requires a real shadow, but {self.shadowing_bin} "
                f"already resides in the upgraded bin dir {self.upgraded_bin_dir}"
            )
            raise ValueError(msg)

    @property
    def upgraded_bin(self) -> Path:
        """Absolute path to the upgraded console-script shim uv installed.

        Resolves the requested entry point within uv's bin directory so
        Windows `PATHEXT` selects uv's actual executable suffix instead of
        reusing a shadowing `.cmd` or `.bat` suffix. On other platforms, this
        resolves the normal shim name directly.
        """
        entry_point = self.entry_point or self.shadowing_bin.name
        return _upgraded_entry_point(self.upgraded_bin_dir, entry_point)


def _uv_tool_bin_dir() -> Path | None:
    """Return the bin directory uv installed the running `dcode` shim into.

    Mirrors uv's documented executable-directory precedence so a custom
    layout (e.g. `XDG_BIN_HOME` set on Linux) is compared against the same
    directory uv would install into. Following uv's reference at
    https://docs.astral.sh/uv/reference/storage/#executable-directory:

    The precedence (single, unbranched code path): `UV_TOOL_BIN_DIR` →
    `XDG_BIN_HOME` → `$XDG_DATA_HOME/../bin` → the final `.local/bin` under
    the home directory. The last candidate is `Path.home() / ".local" / "bin"`,
    which `pathlib` resolves per-platform — `$HOME/.local/bin` on Unix and
    `%USERPROFILE%/.local/bin` on Windows — so one expression satisfies uv's
    documented fallback on both without an `os.name` branch here.

    The first candidate that exists as a directory wins; an existing but
    unusable candidate (read failures, race) is skipped so a transient
    glitch doesn't downgrade the answer to a less-preferred path.

    Returns:
        The absolute, resolved bin directory, or `None` when no candidate
            exists (e.g. a CI install that never created `~/.local/bin`).
    """

    def _from_env(name: str) -> Path | None:
        raw = os.environ.get(name)
        return Path(raw).expanduser() if raw else None

    home = Path.home()
    xdg_data_home_str = os.environ.get("XDG_DATA_HOME")
    xdg_data_home = (
        Path(xdg_data_home_str).expanduser()
        if xdg_data_home_str
        else home / ".local" / "share"
    )

    # Build candidates in uv's documented precedence order. None entries
    # (env var unset) are filtered out before iteration so each remaining
    # candidate is a real path.
    candidates: list[Path | None] = [
        _from_env("UV_TOOL_BIN_DIR"),
        _from_env("XDG_BIN_HOME"),
        # `$XDG_DATA_HOME/../bin` — uv's documented intermediate fallback.
        # Falls back to the spec default (`~/.local/share`) when the env
        # var is unset; the resulting `~/.local/share/../bin` = `~/.local/bin`
        # matches the final fallback below, which is fine — only the first
        # match wins.
        xdg_data_home.parent / "bin",
        home / ".local" / "bin",
    ]
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            logger.debug(
                "Could not resolve uv tool bin dir candidate %s",
                candidate,
                exc_info=True,
            )
            continue
        if resolved.is_dir():
            return resolved
    return None


def _resolves_to_upgraded_entry_point(
    path_entry: str,
    *,
    upgraded_bin_dir: Path,
    name: str,
) -> bool:
    """Report whether a PATH entry point resolves to the upgraded shim.

    Complements the directory comparison in `detect_shadowed_dcode`: a symlink
    outside uv's bin dir that points at uv's own shim runs the upgraded install,
    so warning about it would send the user chasing a conflict that does not
    exist.

    Args:
        path_entry: Un-followed `shutil.which` result for *name*.
        upgraded_bin_dir: Bin directory uv installed the upgraded shim into.
        name: Console-script name being checked.

    Returns:
        `True` when both paths resolve to the same file. `False` when they
            differ or either side cannot be resolved — the caller then reports
            the shadow, since an unverifiable alias is better surfaced than
            silently dismissed.
    """
    try:
        return (
            Path(path_entry).resolve()
            == _upgraded_entry_point(upgraded_bin_dir, name).resolve()
        )
    except OSError:
        # `Path.resolve` is non-strict, so a merely missing path does not land
        # here — an `OSError` means something abnormal (`ELOOP`, `EACCES` on a
        # path component, `ENAMETOOLONG`). The consequence is user-visible: a
        # false-positive warning telling them to fix a PATH conflict that may
        # not exist. Log at `warning` for the same reason the sibling
        # `path_dir.resolve()` guard in `detect_shadowed_dcode` does — an
        # indeterminate result is worth surfacing to a developer, not masking.
        logger.warning(
            "Could not compare %s at %s against the upgraded shim",
            name,
            path_entry,
            exc_info=True,
        )
        return False


def detect_shadowed_dcode() -> ShadowedDcode | None:
    """Return the shadowing dcode entry point on the user's PATH, if any.

    After a successful `uv tool upgrade`, the upgraded binary only takes effect
    on the next manual launch if the user's `PATH` resolves to uv's tool bin dir
    for `dcode` (and `deepagents-code`) — or to a link into it, which the
    resolved-target check below also accepts. A pre-uv install earlier on `PATH`
    will silently win and report the old version, which looks like "the upgrade
    didn't work" to the user.

    This compares each supported console script against uv's tool bin dir. A
    mismatch means a different binary will run the next time the user launches
    that entry point themselves.

    The primary comparison is between *directories* rather than resolved
    symlink targets (see the inline note below for why), but a directory
    mismatch alone would misreport a `dcode` symlink that lives in an
    unrelated bin dir and points *into* the upgraded tool venv (e.g. a
    manually-created convenience symlink, or a package manager that
    re-exposes uv's shim). Those launches do run the upgraded entry point, so
    a second check compares resolved targets before reporting a conflict.

    Returns:
        A `ShadowedDcode` describing the conflict, or `None` when there is no
            shadowing binary (the common case), when every entry point found on
            `PATH` resolves into the upgraded install despite living elsewhere,
            or when detection is not applicable (non-uv install, uv bin dir
            unknown, no supported entry point on `PATH` at all).
    """
    if detect_install_method() != "uv":
        return None
    upgraded_bin_dir = _uv_tool_bin_dir()
    if upgraded_bin_dir is None:
        return None
    # Check every supported entry point. One healthy command name does not
    # prove another command name cannot still be shadowed earlier on PATH.
    for name in ("dcode", "deepagents-code"):
        resolved = shutil.which(name)
        if resolved is None:
            continue
        # Compare the *PATH-entry directory* against uv's bin dir, NOT the
        # symlink target. uv exposes its tool entry points as symlinks under
        # the user's bin dir (e.g. `~/.local/bin/dcode` -> the tool venv at
        # `~/.local/share/uv/tools/deepagents-code/bin/dcode`). Following the
        # link would make every healthy uv install look shadowed, because the
        # resolved parent is the tool venv's bin dir rather than the
        # PATH-visible one. Take the parent of the un-followed `which`
        # result so we answer the question we actually care about: "is uv's
        # bin dir what PATH resolves to?" `Path(...).parent` does not follow
        # the file's symlink. Only the directory is canonicalized, so
        # benign filesystem aliases (case folding, /private/var vs /var on
        # macOS, mount-point synonyms) still compare equal.
        path_dir = Path(resolved).parent
        try:
            canonical_path_dir = path_dir.resolve()
        except OSError:
            # Couldn't canonicalize the PATH-entry directory (e.g. a stale
            # symlink, a vanished mount). Returning `None` here would
            # silently hide a real shadow, so continue to the next candidate
            # name if any; if this was the last (`deepagents-code`), the loop
            # falls through to `None` — an indeterminate result we'd rather
            # surface to a developer than mask, hence `warning`, not `debug`.
            logger.warning(
                "Could not resolve PATH directory for %s at %s",
                name,
                path_dir,
                exc_info=True,
            )
            continue
        if canonical_path_dir == upgraded_bin_dir:
            # This entry point resolves to the directory uv just wrote into.
            # Keep checking the other supported entry point before declaring
            # there is no shadow.
            continue
        if _resolves_to_upgraded_entry_point(
            resolved,
            upgraded_bin_dir=upgraded_bin_dir,
            name=name,
        ):
            # A symlink outside uv's bin dir that still points at uv's own
            # shim. PATH wins, but it wins *into* the upgraded install, so
            # there is nothing for the user to fix.
            continue
        return ShadowedDcode(
            shadowing_bin=Path(resolved),
            upgraded_bin_dir=upgraded_bin_dir,
            entry_point=name,
        )
    return None


def detect_shadowed_dcode_safe() -> ShadowedDcode | None:
    """Best-effort `detect_shadowed_dcode` that never raises.

    The shadow check only ever runs to decorate an already-successful upgrade,
    so a defect in detection — or an unexpected error escaping the narrow
    `OSError` guards inside `detect_shadowed_dcode` — must not turn a working
    upgrade into a user-facing failure. Any unexpected exception is logged and
    treated as "no shadow detected", matching the fail-open bias the detector
    already applies internally.

    Returns:
        Whatever `detect_shadowed_dcode` returns, or `None` if it raised.
    """
    try:
        return detect_shadowed_dcode()
    except Exception:
        logger.warning("Shadow detection failed after upgrade", exc_info=True)
        return None


def format_shadowed_dcode_warning(shadow: ShadowedDcode) -> str:
    """Render a user-facing warning for a shadowed-dcode situation.

    Shared by the `/update` slash command, the update-notification "Install
    now" action, and the pre-launch auto-update path so the wording stays
    consistent.

    Args:
        shadow: The shadowing-binary description returned by
            `detect_shadowed_dcode`.

    Returns:
        A plain-text, multi-line warning suitable for either the TUI message
            stream or a Rich `console.print`.
    """
    fix_command = format_shadowed_dcode_fix_command(shadow)
    indented_command = fix_command.replace("\n", "\n  ")
    return (
        "Update installed, but another `dcode` is earlier on your PATH and "
        "will run the old version the next time you launch it yourself:\n"
        f"  Shadowing binary: {shadow.shadowing_bin}\n"
        f"  Upgraded shim:    {shadow.upgraded_bin}\n"
        "After closing dcode, run this to make the upgraded shim win in this "
        "terminal:\n"
        f"  {indented_command}\n"
        "Then relaunch dcode. To make the fix permanent, add the PATH change "
        "to your shell profile, or uninstall the older dcode if you no longer "
        "need it."
    )


def format_shadowed_dcode_fix_command(shadow: ShadowedDcode) -> str:
    """Return a session-scoped shell command to prefer the upgraded shim.

    The command targets the shell that matches the current platform: PowerShell
    on Windows (where `_uv_tool_bin_dir` can resolve `%USERPROFILE%/.local/bin`
    and `export`/`hash` are not valid), and POSIX `sh`/`bash`/`zsh` elsewhere.

    Args:
        shadow: The shadowing-binary description returned by
            `detect_shadowed_dcode`.

    Returns:
        A copy-pasteable shell command that updates only the current terminal
            session and, on POSIX, clears the shell's command-path cache.
    """
    bin_dir = str(shadow.upgraded_bin_dir)
    if os.name == "nt":
        # PowerShell, the default Windows shell. Single-quote the literal path so
        # `$`, `$()`, and backticks in directory names are not expanded, then
        # concatenate the live session PATH outside the literal. No cache flush is
        # needed — PowerShell resolves executables per invocation rather than
        # caching like POSIX shells' `hash`.
        quoted = bin_dir.replace("'", "''")
        return f"$env:PATH = '{quoted};' + $env:PATH"
    quoted = shlex.quote(bin_dir)
    return f"export PATH={quoted}:$PATH\nhash -r 2>/dev/null || true"


def cleanup_update_logs(
    *,
    retention_days: int = UPDATE_LOG_RETENTION_DAYS,
    max_files: int = UPDATE_LOG_MAX_FILES,
) -> None:
    """Remove old update logs while preserving the newest recent logs.

    Args:
        retention_days: Maximum age in days to keep.
        max_files: Maximum number of newest log files to keep.
    """
    try:
        if not UPDATE_LOG_DIR.exists():
            return
        logs = sorted(
            (
                (p, p.stat().st_mtime)
                for p in UPDATE_LOG_DIR.glob("*.log")
                if p.is_file()
            ),
            key=operator.itemgetter(1),
            reverse=True,
        )
        cutoff = time.time() - (retention_days * 86_400)
        for idx, (path, mtime) in enumerate(logs):
            if idx >= max_files or mtime < cutoff:
                path.unlink(missing_ok=True)
    except OSError:
        logger.debug("Failed to clean up update logs", exc_info=True)


def create_update_log_path() -> Path:
    """Return a new timestamped update log path and clean stale logs."""
    cleanup_update_logs()
    stamp = datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    return UPDATE_LOG_DIR / f"{stamp}-update.log"


def create_update_log_file() -> Path | None:
    """Create an empty update log file and return its path.

    Callers that *advertise* the log to a user — "Update log: tail -f <path>" —
    must use this rather than `create_update_log_path`, which only computes a
    path. `perform_upgrade` refuses some upgrades before ever spawning an
    installer (e.g. an unsupported install method, `brew` missing from `PATH`,
    the pre-release gate, or a deferred Python migration), and
    `_run_install_subprocess` degrades to not persisting output when the log
    cannot be opened. In all of those cases the path alone would name a file
    that never comes into existence, leaving the user tailing an `ENOENT`.

    Returns:
        The created log path, or `None` if it could not be created — callers
            should then omit the log hint rather than point at a missing file.
    """
    log_path = create_update_log_path()
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.touch()
    except OSError:
        logger.warning(
            "Could not create update log at %s; not advertising it",
            log_path,
            exc_info=True,
        )
        return None
    return log_path


def format_log_follow_command(log_path: Path | str) -> str:
    """Return a copy-pasteable command for following a log file as it is written.

    Args:
        log_path: Log file to follow.

    Returns:
        A `tail -f` invocation on POSIX, or its PowerShell equivalent on
            Windows, where `tail` is not available.
    """
    if sys.platform == "win32":
        # PowerShell, the default Windows shell. Single-quote the literal path
        # so `$`, `$()`, and backticks in it are not expanded, doubling any
        # embedded quote as PowerShell requires. `-LiteralPath` additionally
        # keeps `[`/`]` in a cache path from being read as wildcards.
        quoted = str(log_path).replace("'", "''")
        return f"Get-Content -Wait -LiteralPath '{quoted}'"
    return f"tail -f {shlex.quote(str(log_path))}"


async def _emit_progress(callback: UpgradeProgressCallback | None, line: str) -> None:
    """Send a progress line to *callback*, supporting sync or async callbacks."""
    if callback is None:
        return
    result = callback(line)
    if isinstance(result, Awaitable):
        await result


async def _read_stream(
    stream: asyncio.StreamReader,
    *,
    lines: list[str],
    log_file: TextIO | None,
    progress: UpgradeProgressCallback | None,
) -> None:
    """Read subprocess output, append it to the log file, and emit progress."""
    while True:
        raw = await stream.readline()
        if not raw:
            return
        line = raw.decode(errors="replace").rstrip("\n")
        lines.append(line)
        if log_file is not None:
            with suppress(OSError):
                log_file.write(f"{line}\n")
                log_file.flush()
        await _emit_progress(progress, line)


async def _terminate_install_process(proc: asyncio.subprocess.Process) -> None:
    """Best-effort kill of an install subprocess and its descendants.

    On POSIX the sole caller starts the child in its own session
    (`start_new_session=True`), so `proc.pid` doubles as the process-group id
    and `killpg` reaps descendants too; do not call this on a process not
    started that way or it would signal the caller's own group.

    This is teardown that runs *under* a timeout or cancellation, so it must
    never raise — a stray error here would mask the failure it is cleaning up
    after. Every step therefore swallows benign races (a process that already
    exited, a group we cannot signal) and the final reap is time-bounded so an
    unreapable child cannot hang startup before the TUI.
    """
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            # e.g. EPERM if the group contains a privileged descendant; fall
            # back to killing the direct child so at least it is reaped.
            with suppress(OSError):
                proc.kill()
    elif proc.returncode is None:
        with suppress(OSError):
            proc.kill()
    with suppress(OSError, TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_WAIT_TIMEOUT)
    # Reaping the process is not enough: when this cleanup runs after we stopped
    # draining stdout/stderr (timeout/cancellation), those pipes never reach EOF,
    # so the pipe transports — and the parent subprocess transport — stay open
    # until garbage collection. If the event loop has closed by then,
    # `BaseSubprocessTransport.__del__` retries the close on a dead loop and
    # raises "Event loop is closed" (surfaced as PytestUnraisableExceptionWarning
    # under pytest). Close it eagerly while the loop is still alive. `_transport`
    # is the only handle asyncio exposes, and close() must not break teardown.
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        with suppress(Exception):
            transport.close()


async def _run_install_subprocess(
    cmd: str,
    *,
    progress: UpgradeProgressCallback | None,
    log_path: Path | None,
    max_seconds: float = _UPGRADE_TIMEOUT,
) -> tuple[bool, str]:
    """Run a shell command, streaming stdout/stderr to *progress* and a log file.

    Shared subprocess plumbing for `perform_upgrade` and
    `perform_install_extra`. Returns `(success, combined_output)` where
    *combined_output* is the concatenated stdout+stderr, stripped.

    On timeout or `OSError`, the process is killed and a synthetic error
    line is emitted both to the log and via *progress*.

    Args:
        cmd: Shell command to execute.
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output. Falls back to a
            fresh `create_update_log_path()` when `None`.
        max_seconds: Wall-clock cap for the command.

    Returns:
        `(success, output)` — *success* is `True` iff the subprocess exited 0.

    Raises:
        asyncio.CancelledError: If the calling task is cancelled.
    """
    if log_path is None:
        log_path = create_update_log_path()

    output_lines: list[str] = []
    proc: asyncio.subprocess.Process | None = None
    log_file: TextIO | None = None
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = log_path.open("w", encoding="utf-8")
        log_file.write(f"$ {cmd}\n")
        log_file.flush()
    except OSError:
        logger.warning(
            "Could not create install log at %s; subprocess output will not be "
            "persisted to disk",
            log_path,
            exc_info=True,
        )
        log_file = None

    try:
        if os.name == "posix":
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        await asyncio.wait_for(
            asyncio.gather(
                _read_stream(
                    proc.stdout,  # ty: ignore[invalid-argument-type]
                    lines=output_lines,
                    log_file=log_file,
                    progress=progress,
                ),
                _read_stream(
                    proc.stderr,  # ty: ignore[invalid-argument-type]
                    lines=output_lines,
                    log_file=log_file,
                    progress=progress,
                ),
                proc.wait(),
            ),
            timeout=max_seconds,
        )
    except TimeoutError:
        if proc is not None:
            await _terminate_install_process(proc)
        msg = f"Command timed out after {max_seconds}s: {cmd}"
        if log_file is not None:
            with suppress(OSError):
                log_file.write(f"{msg}\n")
                log_file.close()
        await _emit_progress(progress, msg)
        logger.warning(msg)
        return False, msg
    except asyncio.CancelledError:
        if proc is not None:
            await _terminate_install_process(proc)
        if log_file is not None:
            with suppress(OSError):
                log_file.close()
        raise
    except OSError as exc:
        if log_file is not None:
            with suppress(OSError):
                log_file.close()
        logger.warning("Failed to execute command: %s", cmd, exc_info=True)
        return False, f"Failed to execute: {cmd}\n{type(exc).__name__}: {exc}"

    if log_file is not None:
        with suppress(OSError):
            log_file.close()
    output = "\n".join(output_lines).strip()
    if proc.returncode == 0:
        return True, output
    logger.warning(
        "Command exited with code %d: %s\n%s",
        proc.returncode,
        cmd,
        output,
    )
    return False, output


_UPDATE_INSTALL_THREAD_LOCK = threading.Lock()
"""Process-local half of `update_install_lock`.

`update_install_lock` builds a fresh `FileLock(thread_local=False)` per call, so
the cross-process lock alone would not stop two threads in one dcode process
from both entering the install. This guarantees a single in-process holder,
independent of the filelock backend's cross-thread behavior.

`thread_local=False` is required rather than incidental: `_perform_app_upgrade`
holds this lock across `await`s, so acquisition and release are not guaranteed
to happen on the same thread, and a thread-local `FileLock` would refuse to
release on a different one.
"""


def _resolve_update_lock_file() -> Path | None:
    """Return the first usable lock path, preferring installation scope.

    Returns:
        The lock file whose parent directory is writable, or `None` when
        neither is. The caller then proceeds without a lock.
    """
    candidates = (UPDATE_LOCK_FILE, FALLBACK_UPDATE_LOCK_FILE)
    chosen_dir = first_writable(
        [candidate.parent for candidate in candidates],
        mode=0o700,
        what="Update lock",
    )
    if chosen_dir is None:
        return None
    chosen = next(c for c in candidates if c.parent == chosen_dir)
    if chosen != UPDATE_LOCK_FILE:
        logger.warning(
            "Using the profile update lock %s because the shared "
            "installation lock directory %s is not writable; upgrades are "
            "serialized per profile only",
            chosen,
            UPDATE_LOCK_FILE.parent,
        )
    return chosen


def _legacy_update_lock_file() -> Path | None:
    """Find the lock path in a pre-existing legacy installation lock directory.

    Never create the directory: fresh installs must not add an invalid tool
    entry for uv. Existing roots remain available to older sessions, including
    those that have not yet attempted their first update.

    Returns:
        The legacy path, or `None` when its root is absent, unsafe or inaccessible.
    """
    root = PATHS.installation.root
    legacy = root.parent / f".{root.name}.deepagents-code-locks" / "update.lock"
    try:
        if legacy.parent.is_symlink() or legacy.is_symlink():
            return None
        if not legacy.parent.is_dir():
            return None
        if not legacy.exists() or legacy.is_file():
            return legacy
    except OSError:
        logger.warning("Could not prepare legacy update lock %s", legacy, exc_info=True)
    return None


_WARNED_LOCK_UNAVAILABLE = False
"""Whether the "no update lock" warning already reached stderr this process."""

UPDATE_LOCK_CONTENDED_MESSAGE = (
    "Another dcode update or install is already running. "
    "Wait for it to finish, then try again."
)
"""Refusal shown when `update_install_lock` is held by another process.

Shared by every operation that serializes behind the lock so users see one
wording no matter which command lost the race.
"""


@contextmanager
def update_install_lock() -> Iterator[bool]:
    """Try to claim the exclusive right to self-upgrade dcode.

    Startup auto-update, `dcode update`, `/update`, and the update notification
    all replace the same installed package, so concurrently launched terminals
    would otherwise each run their own install against one tool environment.
    Whichever process wins the lock performs the upgrade; the rest keep running
    the version they launched with and pick the new one up on their next launch.

    Non-blocking by design: a loser returns immediately rather than stalling
    startup behind an install it does not need.

    If a legacy directory exists, hold its lock alongside the current lock for
    the entire install, creating the file if necessary: older sessions may
    attempt their first update after we acquire the current lock. Keep its inode
    after release so those sessions always contend on the same file. An older
    process that creates a legacy directory later cannot share this protection.

    The locking itself never raises; exceptions from the caller's own body
    propagate as usual. When the lock is unusable — an unwritable state
    directory, or a filesystem whose locking the OS refuses — this yields
    `True` and lets the caller proceed unsynchronized. That is the behavior
    from before this lock existed, and it is the fail-open choice: yielding
    `False` there would mean updates never run again on that machine. Only a
    lock genuinely held elsewhere yields `False`.

    Yields:
        `True` while this process may install, `False` when an install is
        already under way — in another process, on another thread, or on this
        same thread, since the lock is not reentrant. Callers must not upgrade
        unless they were handed `True`.
    """
    # Deferred: importing `filelock` costs tens of milliseconds, and this module
    # is imported on every launch to decide whether an update is even due. Only
    # a launch that reaches an actual install pays for it. This only helps while
    # nothing else on the pre-TUI path imports `filelock`; `mcp_auth` and
    # `thread_ownership` import it at module level, so moving either onto that
    # path would quietly make this deferral pointless.
    try:
        from filelock import FileLock, Timeout
    except ImportError:
        # A self-upgrade replaces the very environment this process imports
        # from, so a clobbered or half-written `site-packages` is exactly this
        # function's domain. Fail open rather than raise out of a caller that
        # would report it as an update failure.
        logger.warning(
            "Proceeding without the update lock; filelock is unavailable",
            exc_info=True,
        )
        yield True
        return

    if not _UPDATE_INSTALL_THREAD_LOCK.acquire(blocking=False):
        logger.info("Skipping update install; one is already running in this process")
        yield False
        return
    try:
        lock_file = _resolve_update_lock_file()
        if lock_file is None:
            # Both locations failed, so the lock is fail-open on every launch
            # from now on — the permanent state `FALLBACK_UPDATE_LOCK_FILE`
            # exists to prevent. A warning alone is invisible, so say it on
            # stderr once per process.
            message = (
                "Proceeding without the update lock; could not create "
                f"{UPDATE_LOCK_FILE.parent} or "
                f"{FALLBACK_UPDATE_LOCK_FILE.parent}. Concurrent dcode "
                "upgrades will not be serialized."
            )
            global _WARNED_LOCK_UNAVAILABLE  # noqa: PLW0603  # once per process
            if not _WARNED_LOCK_UNAVAILABLE:
                _WARNED_LOCK_UNAVAILABLE = True
                print(f"Warning: {message}", file=sys.stderr)  # noqa: T201
            logger.warning("%s", message)
            yield True
            return
        # Only the permission hardening can fail here. The directory is still
        # usable for locking (CIFS/exFAT mounts routinely refuse `chmod`), so
        # abandoning the lock would disable this protection for no reason.
        harden_state_dir(lock_file.parent)
        legacy = _legacy_update_lock_file()
        lock_files = [lock_file]
        # Existing legacy roots also cover older sessions' first update attempts.
        if legacy is not None:
            lock_files.append(legacy)
        acquired_locks = []
        try:
            for lock_file in lock_files:
                file_lock = FileLock(str(lock_file), timeout=0, thread_local=False)
                try:
                    file_lock.acquire()
                # `filelock.Timeout` subclasses `TimeoutError`, hence `OSError`, so this
                # clause MUST stay above the one below. Reorder them and every "another
                # process is installing" case silently becomes a fail-open `yield True`
                # — the concurrent double-install this lock exists to prevent.
                except Timeout:
                    logger.info(
                        "Skipping update install; %s is held by another dcode process",
                        lock_file,
                    )
                    yield False
                    return
                except OSError:
                    logger.warning(
                        "Proceeding without the update lock; could not acquire %s. "
                        "If this persists, removing that file may clear it.",
                        lock_file,
                        exc_info=True,
                    )
                    yield True
                    return
                acquired_locks.append(file_lock)
            yield True
        finally:
            for file_lock in reversed(acquired_locks):
                # Releasing must not mask the install's own outcome, and the lock is
                # dropped when the process exits regardless. But it is not harmless:
                # `UnixFileLock._release` clears its fd handle *before* unlocking, so
                # a raising `flock` leaks an fd that still holds the lock, and every
                # later attempt in this session then reports a phantom concurrent
                # install. Log it, or that failure is undiagnosable.
                try:
                    file_lock.release()
                except OSError:
                    logger.warning(
                        "Failed to release the update lock at %s; further update "
                        "attempts in this session may report a concurrent install "
                        "until dcode is restarted",
                        file_lock.lock_file,
                        exc_info=True,
                    )
    finally:
        _UPDATE_INSTALL_THREAD_LOCK.release()


def _release_python_requirement(version: str) -> SpecifierSet:
    """Fetch and validate the exact release's Python requirement.

    Returns:
        The validated release requirement.

    Raises:
        ValueError: If metadata is unavailable, invalid, or mismatched.
    """
    try:
        import requests
    except ImportError as exc:
        msg = f"Could not load the HTTP client to read v{version} metadata: {exc}"
        raise ValueError(msg) from exc

    target = Version(version)
    try:
        response = requests.get(
            f"{PYPI_URL.removesuffix('/json')}/{target}/json",
            timeout=3,
            **_pypi_request_kwargs(bypass_cache=True),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as exc:
        # Includes `requests.JSONDecodeError`; other errors are bugs, not
        # unavailable metadata.
        msg = f"Could not fetch Python compatibility metadata for v{target}: {exc}"
        raise ValueError(msg) from exc
    info = payload.get("info") if isinstance(payload, dict) else None
    if not isinstance(info, dict) or info.get("version") != str(target):
        msg = f"Missing or mismatched release metadata for v{target}"
        raise ValueError(msg)
    requires_python = info.get("requires_python")
    if not isinstance(requires_python, str) or not requires_python.strip():
        msg = f"Missing Requires-Python metadata for v{target}"
        raise ValueError(msg)
    # Deferred: every launch imports this module, and only this check needs the
    # specifier parser.
    from packaging.specifiers import SpecifierSet

    return SpecifierSet(requires_python)


def _allows_python_314(requirement: SpecifierSet) -> bool:
    """Check whether any stable 3.14 patch can satisfy the requirement.

    Specifier boundaries and their next patch cover every interval that can
    admit a CPython patch release, including individually excluded patches.
    This checks eligibility; uv still resolves an available interpreter.

    Returns:
        Whether the requirement admits at least one stable 3.14 patch.
    """
    candidates = {Version("3.14")}
    for specifier in requirement:
        try:
            boundary = Version(specifier.version.removesuffix(".*"))
        except InvalidVersion:
            continue
        if boundary.release[:2] == (3, 14):
            patch = boundary.micro
            candidates.update(Version(f"3.14.{part}") for part in (patch, patch + 1))
    return any(requirement.contains(candidate) for candidate in candidates)


_UV_PYTHON_CONFLICT_PATTERN = re.compile(
    r"requires-python|\bPython\s*(?:[<>=!~]=?|===)\s*\d", re.IGNORECASE
)
"""Matches uv resolver output that rejects a release for its Python version."""


class _PythonRequirementUnavailableError(ValueError):
    """The target's `Requires-Python` metadata could not be read."""


class _PythonMigrationRefusedError(ValueError):
    """No supported interpreter change can satisfy the target release."""


def _upgrade_python(version: str) -> str | None:
    """Choose the interpreter for the target release.

    Returns `'3.14'` when the target excludes the running Python but admits a
    3.14 patch release. A running Python newer than 3.14 is never moved down.

    Returns:
        The migration interpreter, or `None` to preserve the receipt.

    Raises:
        _PythonRequirementUnavailableError: If the target's metadata cannot be
            read.
        _PythonMigrationRefusedError: If the running Python is newer than 3.14
            and incompatible, or no 3.14 patch satisfies the requirement.
    """
    try:
        requirement = _release_python_requirement(version)
    except ValueError as exc:
        raise _PythonRequirementUnavailableError(str(exc)) from exc
    running = ".".join(str(part) for part in sys.version_info[:3])
    if requirement.contains(running):
        return None
    # The bridge only moves forward; a newer interpreter must not be silently
    # downgraded to 3.14.
    if sys.version_info[:2] > (3, 14):
        msg = (
            f"v{version} requires Python {requirement}; running Python {running} "
            "is incompatible, and dcode does not move to an older interpreter. "
            "Install a compatible interpreter manually."
        )
        raise _PythonMigrationRefusedError(msg)
    if _allows_python_314(requirement):
        return "3.14"
    msg = (
        f"v{version} requires Python {requirement}; running Python {running} is "
        "incompatible and the supported migration to Python 3.14 cannot satisfy it. "
        "Install a compatible interpreter manually."
    )
    raise _PythonMigrationRefusedError(msg)


class _MigrationVerificationError(Exception):
    """The rebuilt environment's interpreter could not confirm the install."""


def _read_migrated_distribution_version() -> str:
    """Verify the rebuilt environment using its new interpreter.

    Assumes uv rebuilt the tool environment at the same `sys.prefix`. The
    child also checks that it runs on Python 3.14, so a wrong interpreter
    fails verification instead of reporting a stale version.

    Returns:
        The installed version.

    Raises:
        _MigrationVerificationError: If verification fails, with the reason.
    """
    import subprocess  # noqa: S404  # Run only the tool's interpreter with fixed code.

    python = Path(sys.prefix) / (
        "Scripts/python.exe" if os.name == "nt" else "bin/python"
    )
    try:
        result = subprocess.run(  # noqa: S603  # Fixed argv, no shell or external code.
            [
                str(python),
                "-I",
                "-c",
                (
                    "import sys\n"
                    "if sys.version_info[:2] != (3, 14):\n"
                    "    got = sys.version.split()[0]\n"
                    "    sys.exit(f'expected Python 3.14, got {got}')\n"
                    "from importlib.metadata import version\n"
                    "print(version('deepagents-code'))"
                ),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            timeout=10,
        )
        return str(Version(result.stdout.strip()))
    except (OSError, subprocess.SubprocessError, InvalidVersion) as exc:
        reason = _verification_failure_reason(exc)
        logger.warning(
            "Could not verify the migrated tool environment: %s",
            reason,
            exc_info=True,
        )
        raise _MigrationVerificationError(reason) from exc


def _verification_failure_reason(exc: Exception) -> str:
    """Summarize why the migrated interpreter could not verify the install.

    Returns:
        The last line of the child's stderr when it has one, else the error.
    """
    stderr = getattr(exc, "stderr", None) or ""
    if isinstance(stderr, bytes):
        # `TimeoutExpired` can carry raw bytes even with `text=True`.
        stderr = stderr.decode("utf-8", errors="replace")
    lines = stderr.strip().splitlines()
    # The last line names the cause (wrong interpreter, missing package);
    # the exception alone only shows the exit status.
    return lines[-1] if lines else str(exc) or type(exc).__name__


def _sentence(exc: BaseException) -> str:
    """Render an exception message as one sentence ending in a period.

    Returns:
        The message with exactly one trailing period.
    """
    return f"{str(exc).rstrip().rstrip('.')}."


def _target_python(target_version: str) -> tuple[str | None, bool]:
    """Pick the interpreter for *target_version*, tolerating missing metadata.

    Returns:
        `(python, requirement_unknown)`. *python* is the `--python` request,
        or `None` to keep the receipt's interpreter. *requirement_unknown* is
        `True` when the release metadata could not be read.
    """
    try:
        return _upgrade_python(target_version), False
    except _PythonRequirementUnavailableError:
        # Keep the receipt's interpreter. The install pins `==version`, so uv
        # refuses a target that needs a newer Python rather than changing
        # anything. One failed request must not block upgrades that need no
        # migration, or upgrades for users behind a mirror that cannot reach
        # PyPI.
        logger.warning(
            "Could not read Python requirement for v%s; keeping the current "
            "interpreter",
            target_version,
            exc_info=True,
        )
        return None, True


def _migration_notice(target_version: str) -> str:
    """Return a brief notice before a Python migration starts."""
    return (
        f"Updating to Python 3.14 for v{target_version}. "
        "Keep other dcode sessions closed during the update. "
        "Your settings and conversations will be preserved."
    )


def migration_deferral_message(target_version: str) -> str:
    """Return the guidance for a migration that this caller may not run.

    Returns:
        A user-facing message that names the safe `update` command, or on
        Windows the uv command to run outside dcode.
    """
    if _is_windows():
        command = _windows_upgrade_command(target_version, python="3.14")
        return (
            f"v{target_version} requires migrating dcode to Python 3.14. "
            f"{_windows_install_deferral(command)}"
        )
    from deepagents_code._invocation import invoked_name

    return (
        f"v{target_version} needs a Python update. Nothing was installed. "
        f"Quit every dcode session, then run `{invoked_name()} update` "
        "from your shell."
    )


def _windows_install_deferral(command: str) -> str:
    """Return the guidance for a uv install that dcode must not run on Windows.

    After installing, uv replaces the tool's entry points, but Windows keeps
    the running `dcode.exe` locked. uv then deletes the tool environment it
    could not finish replacing, and dcode cannot start until it is reinstalled
    by hand. So on Windows every install is left to the user's shell.

    Returns:
        A user-facing message that names *command*.
    """
    return (
        "On Windows, dcode cannot rebuild the environment it runs from. "
        "Nothing was installed. Quit every dcode session, then run from "
        f"your shell: {command}"
    )


def _windows_upgrade_command(
    target_version: str,
    *,
    python: str | None = None,
    include_prereleases: bool | None = None,
) -> str:
    """Return the uv command that upgrades dcode from outside its environment.

    Returns:
        The receipt-preserving command, or a bare one with a reminder when
        the receipt cannot be read.
    """
    from deepagents_code.extras_info import ExtrasIntrospectionError

    try:
        return upgrade_install_command(
            include_prereleases=include_prereleases,
            version=target_version,
            python=python,
        )
    except ExtrasIntrospectionError, ToolRequirementIntrospectionError:
        logger.warning(
            "Could not read the uv receipt for the upgrade command",
            exc_info=True,
        )
        command = upgrade_command(
            include_prereleases=include_prereleases, version=target_version
        )
        if python is not None:
            command += f" --python {_shell_quote(python)}"
        return f"{command} (reselect extras and added packages)"


def windows_uv_update_guidance(target_version: str) -> str:
    """Return instructions for upgrading a Windows uv install from the shell.

    Args:
        target_version: The available dcode release.

    Returns:
        The manual upgrade instructions or an incompatible Python explanation.
    """
    try:
        python, _ = _target_python(target_version)
    except _PythonMigrationRefusedError as exc:
        return str(exc)
    include_prereleases = _resolve_include_prereleases(
        None
    ) or release_requires_prereleases(target_version)
    command = _windows_upgrade_command(
        target_version, python=python, include_prereleases=include_prereleases
    )
    return _windows_install_deferral(command)


_MIGRATION_RECOVERY = (
    "Do not uninstall dcode first. "
    f"Recovery installer: {_PYTHON_MIGRATION_INSTALL_COMMAND} "
    "(reselect extras and added packages)."
)
"""Recovery steps for a migration that stopped partway."""


async def _run_migration_subprocess(
    cmd: str,
    *,
    progress: UpgradeProgressCallback | None,
    log_path: Path | None,
    on_notice: UpgradeProgressCallback | None,
) -> tuple[bool, str]:
    """Run a migration install, giving recovery steps if it is cancelled.

    Cancellation (Ctrl+C) kills uv mid-rebuild, which can leave the tool
    environment broken, so the recovery notice is sent before the
    cancellation propagates.

    Returns:
        The `_run_install_subprocess` result.
    """
    try:
        return await _run_install_subprocess(
            cmd, progress=progress, log_path=log_path, max_seconds=_MIGRATION_TIMEOUT
        )
    except asyncio.CancelledError:
        logger.warning("Python 3.14 migration was interrupted")
        try:
            await _emit_progress(
                on_notice,
                f"Python 3.14 migration was interrupted. {_MIGRATION_RECOVERY}",
            )
        except Exception:
            # The cancellation must still propagate.
            logger.warning("Could not show migration recovery steps", exc_info=True)
        raise


def _install_failure_guidance(
    target_version: str, *, migrating: bool, requirement_unknown: bool, output: str
) -> str | None:
    """Return recovery steps for a failed uv install, if any apply.

    Returns:
        Migration guidance, or `None` when the generic failure path fits.
    """
    if migrating:
        return (
            "Python 3.14 migration failed. Check the update log for a timeout, "
            "network errors, or dependency conflicts. If Python downloads are "
            "disabled, provision Python 3.14 with uv or your administrator, or "
            f"allow uv downloads and retry. {_MIGRATION_RECOVERY}"
        )
    if not requirement_unknown or not _UV_PYTHON_CONFLICT_PATTERN.search(output):
        return None
    from deepagents_code._invocation import invoked_name

    # Callers hide uv's output after a notice, so name the likely fix.
    return (
        f"Could not check v{target_version}'s Python requirement before "
        "installing. If the update log shows it needs a newer Python, retry "
        f"`{invoked_name()} update` later, or use the Python 3.14 installer: "
        f"{_PYTHON_MIGRATION_INSTALL_COMMAND} "
        "(reselect extras and added packages)."
    )


async def _verify_uv_install(
    target_version: str, *, migrating: bool
) -> tuple[str | None, str | None]:
    """Read back a uv install and compare it with *target_version*.

    Returns:
        `(installed_version, failure)`. *failure* is `None` when the install
        matches the target, and otherwise describes what was found.
    """
    verification_error: str | None = None
    installed_version: str | None = None
    try:
        installed_version = await asyncio.to_thread(
            _read_migrated_distribution_version
            if migrating
            else read_installed_distribution_version
        )
    except _MigrationVerificationError as exc:
        verification_error = str(exc)
    if installed_version is None and not migrating:
        dist_infos = await asyncio.to_thread(_distribution_dist_infos)
        if dist_infos is not None and len(dist_infos) > 1:
            # In-place readback is ambiguous when stale dist-info directories
            # remain. uv exited 0 with an exact `==target` pin, so trust the
            # pin rather than report a landed install as a failure. A missing
            # dist-info or unreadable site-packages is never trusted.
            logger.warning(
                "Could not read back the installed version; trusting the "
                "exact uv pin v%s",
                target_version,
            )
            installed_version = target_version
    try:
        if installed_version is not None and Version(installed_version) == Version(
            target_version
        ):
            return installed_version, None
    except InvalidVersion:
        logger.warning(
            "Could not compare installed version %r with target v%s",
            installed_version,
            target_version,
            exc_info=True,
        )
    if verification_error is not None:
        return None, (
            f"check with the migrated interpreter failed: {verification_error}"
        )
    return None, f"found {installed_version or 'no readable installed version'}"


async def perform_upgrade(
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
    include_prereleases: bool | None = None,
    target_version: str | None = None,
    on_notice: UpgradeProgressCallback | None = None,
    allow_python_migration: bool = True,
    on_migration_deferred: Callable[[], None] | None = None,
    on_unverified_install: Callable[[], None] | None = None,
) -> tuple[bool, str, str | None]:
    """Attempt to upgrade `deepagents-code` using the detected install method.

    Only tries the detected method — does not fall back to other package
    managers to avoid cross-environment contamination. On Windows a uv upgrade
    is always deferred: the guidance names the command to run once dcode is
    closed (see `_windows_install_deferral`).

    Args:
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel and the target
            release's dependency metadata. Pre-release upgrades require the uv
            install method; returns failure otherwise.
        target_version: Release to install. For uv, the install is pinned to
            it exactly; it defaults to the latest release on the resolved
            channel, and its `Requires-Python` decides whether to migrate the
            interpreter. Other methods install their latest release and report
            this value. Also used to detect pinned pre-release dependencies.
        on_notice: Receives user-facing messages that must be shown in full:
            the pre-install migration notice, and failures that carry their
            own recovery steps. Callers should show no generic upgrade command
            after one. *output* also includes the failure text.
        allow_python_migration: When `False` and the target needs a Python
            migration, install nothing and return failure with deferral
            guidance (also sent to `on_notice`). Disable wherever a rebuilt
            environment could break a running session.
        on_migration_deferred: Called when the upgrade is deferred instead of
            run (a Python migration that `allow_python_migration` forbids, or
            any uv upgrade on Windows), so callers can report a deferral
            rather than a failure.
        on_unverified_install: Called when uv exited successfully but the
            installed version could not be verified. The tool environment has
            changed, so a caller that has not loaded its code yet must not
            continue on the previous version.

    Returns:
        `(success, output, installed_version)` — *output* is the combined
        stdout/stderr, preceded by a failure explanation where one applies.
        For uv, *installed_version* is read back from the tool environment on
        disk, or after a migration from the rebuilt environment's interpreter.
        A successful installer exit is a failure unless it matches the exact
        target. Without a migration, stale dist-info directories make that
        readback ambiguous; the exact pin is then trusted. For other methods
        it is *target_version*. It is `None` when the upgrade failed.

    Raises:
        OSError: Propagated from building the upgrade command or running the
            install subprocess (e.g. unreadable distribution metadata). An
            `OSError` from *staging* the pre-release constraints file is handled
            internally and reported as a `(False, output)` failure instead.
    """
    from deepagents_code.config import _get_vcs_install_source

    method = detect_install_method()
    if method == "unknown":
        return False, "Editable install detected — skipping auto-update.", None
    vcs_source = _get_vcs_install_source()
    if vcs_source is not None:
        # An index upgrade would silently move the install off its branch or
        # commit. Say so here rather than letting the receipt check below
        # report a healthy receipt as needing repair.
        refusal = vcs_install_update_message(vcs_source)
        await _emit_progress(on_notice, refusal)
        return False, refusal, None
    if method == "other":
        return (
            False,
            (
                "Unsupported install method detected — cannot auto-update without "
                "knowing which environment provides `dcode`. Reinstall with "
                "`uv tool install -U deepagents-code` or upgrade with the package "
                "manager originally used for this install."
            ),
            None,
        )
    resolved_include_prereleases = _resolve_include_prereleases(include_prereleases)
    python: str | None = None
    requirement_unknown = False
    recovery_installer = INSTALL_SCRIPT_COMMAND
    if method == "uv":
        target_version = target_version or await asyncio.to_thread(
            get_latest_version, include_prereleases=resolved_include_prereleases
        )
        if not target_version:
            return (
                False,
                "Could not determine the target release; retry the update later.",
                None,
            )
        try:
            python, requirement_unknown = await asyncio.to_thread(
                _target_python, target_version
            )
        except _PythonMigrationRefusedError as exc:
            logger.warning("Refused to install v%s: %s", target_version, exc)
            refusal = (
                f"Update stopped before installation: {_sentence(exc)} "
                "Nothing was installed."
            )
            await _emit_progress(on_notice, refusal)
            return False, refusal, None
    if python is not None:
        # The plain installer defaults to an older Python, which would resolve
        # the newest compatible release instead of this target.
        recovery_installer = _PYTHON_MIGRATION_INSTALL_COMMAND
    if (
        python is not None
        and target_version
        and not allow_python_migration
        and not _is_windows()
    ):
        logger.info("Deferred the Python 3.14 migration for v%s", target_version)
        guidance = migration_deferral_message(target_version)
        # Flag first: if showing the notice raises, the caller must still
        # report a deferral rather than a failure.
        if on_migration_deferred is not None:
            on_migration_deferred()
        await _emit_progress(on_notice, guidance)
        return False, guidance, None
    # Targeted pre-release admission: a *stable* dcode target that mandates an
    # exact pre-release dependency (e.g. `deepagents==0.7.0a7`). Rather than opt
    # the whole resolution into pre-releases with a global `--prerelease allow`
    # — which let an unrelated optional provider float to an unbuildable RC in
    # #4524 — pin that dependency in a uv constraints file and use the scoped
    # `if-necessary-or-explicit` strategy so only the named pre-release is
    # admitted. Kept separate from the explicit pre-release *channel* below,
    # where the user deliberately follows dcode's own pre-release feed.
    targeted_pins: list[str] = []
    if not resolved_include_prereleases and include_prereleases is None:
        targeted_pins = release_prerelease_pins(target_version)

    if method == "uv" and target_version and _is_windows():
        logger.info("Deferred the update to v%s on Windows", target_version)
        # The printed command cannot reference the temporary constraints
        # file, so it admits pre-releases the way the manual hints do.
        command = _windows_upgrade_command(
            target_version,
            python=python,
            include_prereleases=resolved_include_prereleases or bool(targeted_pins),
        )
        guidance = _windows_install_deferral(command)
        if python is not None:
            guidance = (
                f"v{target_version} requires migrating dcode to Python 3.14. "
                + guidance
            )
        if on_migration_deferred is not None:
            on_migration_deferred()
        await _emit_progress(on_notice, guidance)
        return False, guidance, None

    if resolved_include_prereleases or targeted_pins:
        supported, reason = prerelease_upgrade_supported(method)
        if not supported:
            return False, reason or _PRERELEASE_UNSUPPORTED_MESSAGE, None

    # Skip brew if binary not on PATH (before touching temp files).
    if method == "brew" and not shutil.which("brew"):
        return False, "brew not found on PATH.", None

    prerelease_strategy = _UV_TARGETED_PRERELEASE_STRATEGY if targeted_pins else None
    constraints_staged = False
    try:
        with _prerelease_constraints_file(targeted_pins) as constraints_path:
            # The constraints file (if any) is now written; any OSError past
            # this point originates in command-building or the subprocess
            # wrapper, not constraint staging.
            constraints_staged = True
            if method == "uv":
                from deepagents_code.extras_info import ExtrasIntrospectionError

                # Refuse rather than fall back to a bare command: it would drop
                # extras and, during a migration, the interpreter choice too.
                try:
                    cmd = upgrade_install_command(
                        include_prereleases=resolved_include_prereleases,
                        version=target_version,
                        python=python,
                        constraints_path=constraints_path,
                        prerelease_strategy=prerelease_strategy,
                    )
                except (
                    ExtrasIntrospectionError,
                    ToolRequirementIntrospectionError,
                ) as exc:
                    refusal = (
                        "Could not preserve your installation options: "
                        f"{_sentence(exc)} "
                        "The existing installation was left unchanged. "
                        "Retry after repairing the uv receipt, or rerun the "
                        "installer and reselect extras and added packages: "
                        f"{recovery_installer}"
                    )
                    await _emit_progress(on_notice, refusal)
                    return False, refusal, None
            else:
                cmd = upgrade_command(
                    method,
                    include_prereleases=resolved_include_prereleases,
                )

            if python is not None and target_version:
                await _emit_progress(on_notice, _migration_notice(target_version))
            if python is None:
                success, output = await _run_install_subprocess(
                    cmd,
                    progress=progress,
                    log_path=log_path,
                    max_seconds=_UPGRADE_TIMEOUT,
                )
            else:
                success, output = await _run_migration_subprocess(
                    cmd, progress=progress, log_path=log_path, on_notice=on_notice
                )
    except OSError as exc:
        if constraints_staged:
            # The constraints file was written successfully, so this OSError
            # came from command-building or the subprocess wrapper — not from
            # staging. Don't misreport it as a constraints-generation failure
            # (which, on the common non-targeted path, would even claim to
            # "install vNone"). Re-raise to surface the real error, matching the
            # pre-targeted-constraints behavior where these propagated.
            raise
        # Constraint-generation failure: we know the target needs a pinned
        # pre-release but could not stage the constraints file, so refuse rather
        # than fall back to a global `--prerelease allow`. Staging happens before
        # the install subprocess, so no subprocess ran and the existing install
        # is untouched.
        logger.warning(
            "Could not create pre-release constraints file for v%s",
            target_version,
            exc_info=True,
        )
        return (
            False,
            (
                "Could not prepare the pre-release dependency constraints required "
                f"to install v{target_version}; the existing installation was left "
                f"unchanged.\n{type(exc).__name__}: {exc}"
            ),
            None,
        )

    guidance = (
        None
        if success or not target_version
        else _install_failure_guidance(
            target_version,
            migrating=python is not None,
            requirement_unknown=requirement_unknown,
            output=output,
        )
    )
    if guidance is not None:
        output = f"{guidance}\n{output}"
        await _emit_progress(on_notice, guidance)
    installed_version: str | None = None
    if success and method == "uv" and target_version:
        installed_version, found = await _verify_uv_install(
            target_version, migrating=python is not None
        )
        if found is not None:
            failure = (
                f"Could not verify installation of v{target_version} ({found}). "
                "The installed files may have changed. Check the update log and "
                f"retry, or rerun the installer: {recovery_installer}"
            )
            await _emit_progress(on_notice, failure)
            if on_unverified_install is not None:
                on_unverified_install()
            return False, f"{failure}\n{output}", None
    elif success:
        installed_version = target_version
    return success, output, installed_version


class InstallOutcome(NamedTuple):
    """Result of an install, including guidance when execution was deferred."""

    success: bool
    output: str
    deferred: bool = False


async def perform_dependency_refresh(
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
    include_prereleases: bool | None = None,
) -> InstallOutcome:
    """Refresh dependencies while keeping `deepagents-code` on this version.

    Runs `uv tool install -U deepagents-code==<current>` instead of
    `uv tool upgrade deepagents-code`, so compatible dependency releases can be
    picked up without crossing to a newer app version. Only uv-managed installs
    are supported; other install methods cannot safely express this operation.
    On Windows the refresh is deferred to the user's shell instead (see
    `_windows_install_deferral`).

    Args:
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel.

    Returns:
        The install outcome. `output` is the combined stdout/stderr, or an
            explanatory message when the install method is unsupported, `uv` is
            unavailable, requirement introspection fails, the refresh is
            deferred, or the subprocess fails or times out.
    """
    supported, reason = dependency_refresh_supported()
    if not supported:
        return InstallOutcome(False, reason or "")
    if not shutil.which("uv"):
        return InstallOutcome(False, "`uv` not found on PATH.")

    from deepagents_code.extras_info import ExtrasIntrospectionError

    try:
        cmd = dependency_refresh_command(
            include_prereleases=include_prereleases,
        )
    except (
        ExtrasIntrospectionError,
        ToolRequirementIntrospectionError,
        ValueError,
    ) as exc:
        return InstallOutcome(False, f"{type(exc).__name__}: {exc}")
    if _is_windows():
        return InstallOutcome(False, _windows_install_deferral(cmd), deferred=True)
    return InstallOutcome(
        *await _run_install_subprocess(cmd, progress=progress, log_path=log_path)
    )


async def perform_dependency_refresh_dry_run(
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
    include_prereleases: bool | None = None,
) -> tuple[bool, str]:
    """Resolve a dependency refresh plan without mutating the tool environment.

    `uv tool install` has no `--dry-run`, so this targets the running tool
    environment with `uv pip install --dry-run --python <sys.executable>`. It
    uses the same pinned `deepagents-code` requirement, installed extras, and
    preserved `--with` packages as the real refresh command.

    Args:
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel.

    Returns:
        `(success, output)` — *output* is the combined stdout/stderr from uv, or
            an explanatory message when the plan cannot be computed safely.
    """
    supported, reason = dependency_refresh_supported()
    if not supported:
        return False, reason or ""
    if not shutil.which("uv"):
        return False, "`uv` not found on PATH."

    from deepagents_code.extras_info import ExtrasIntrospectionError

    try:
        cmd = dependency_refresh_dry_run_command(
            include_prereleases=include_prereleases,
        )
    except (
        ExtrasIntrospectionError,
        ToolRequirementIntrospectionError,
        ValueError,
    ) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return await _run_install_subprocess(cmd, progress=progress, log_path=log_path)


class DependencyChange(NamedTuple):
    """A single package version change parsed from uv's environment-diff output.

    Emitted by both `uv tool upgrade` and `uv tool install -U` (the
    dependency-refresh path), so the wording stays command-agnostic. `old` is
    `None` for a newly added package and `new` is `None` for a removed one; both
    are set for an in-place version bump. The `(None, None)` state is invalid —
    see `kind`.
    """

    name: str
    """Package name exactly as uv reported it in the diff line."""

    old: str | None
    """Version before the change; `None` when the package was newly added."""

    new: str | None
    """Version after the change; `None` when the package was removed."""

    @property
    def kind(self) -> Literal["added", "removed", "bumped"]:
        """Classify the change from which version sides are present.

        Reading the case from here keeps consumers (e.g.
        `format_dependency_changes`) from re-deriving it via field truthiness,
        and turns the meaningless `(None, None)` shape into a hard error instead
        of silently rendering as a removal.

        Returns:
            `"added"` when only `new` is set, `"removed"` when only `old` is set,
                and `"bumped"` when both are set.

        Raises:
            ValueError: If neither `old` nor `new` is set.
        """
        if self.old is None and self.new is None:
            msg = (
                f"DependencyChange {self.name!r} records neither an old nor new version"
            )
            raise ValueError(msg)
        if self.old is None:
            return "added"
        if self.new is None:
            return "removed"
        return "bumped"


_DEP_CHANGE_RE = re.compile(
    r"^\s*([+-])\s+([A-Za-z0-9._-]+)==([^\s(]+)(?:\s+\(.*\))?\s*$"
)
"""Matches uv's environment-diff lines, e.g. ` - langchain-openai==1.3.2`.

The optional trailing group tolerates uv's source annotations for non-PyPI
packages, e.g. ` + example==0.1.0 (from file:///path)`.
"""


def parse_dependency_changes(output: str) -> list[DependencyChange]:
    """Parse package version changes from uv's environment-diff output.

    uv reports environment changes as paired ` - pkg==old` / ` + pkg==new`
    lines; this collapses them into one `DependencyChange` per package,
    preserving first-seen order.

    Args:
        output: Combined stdout/stderr from a `uv tool install`/`upgrade`
            subprocess.

    Returns:
        One entry per package whose version was added, removed, or bumped.
    """
    removed: dict[str, str] = {}
    added: dict[str, str] = {}
    order: list[str] = []
    seen: set[str] = set()
    for line in output.splitlines():
        match = _DEP_CHANGE_RE.match(line)
        if match is None:
            continue
        sign, name, version = match.group(1), match.group(2), match.group(3)
        (removed if sign == "-" else added)[name] = version
        if name not in seen:
            seen.add(name)
            order.append(name)
    return [
        DependencyChange(name=name, old=removed.get(name), new=added.get(name))
        for name in order
    ]


def format_dependency_changes(changes: Sequence[DependencyChange]) -> str:
    """Render dependency changes as an aligned, human-readable block.

    Args:
        changes: Parsed changes from `parse_dependency_changes`.

    Returns:
        A newline-joined, column-aligned summary, or `""` when empty.
    """
    if not changes:
        return ""
    width = max(len(change.name) for change in changes)
    lines: list[str] = []
    for change in changes:
        name = change.name.ljust(width)
        if change.kind == "bumped":
            lines.append(f"  {name}  {change.old} -> {change.new}")
        elif change.kind == "added":
            lines.append(f"  {name}  {change.new} (new)")
        else:  # removed
            lines.append(f"  {name}  {change.old} (removed)")
    return "\n".join(lines)


class ToolRequirementIntrospectionError(RuntimeError):
    """Raised when uv tool requested requirements cannot be preserved."""


_EXTRA_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[-_.A-Za-z0-9]*[A-Za-z0-9])?$")
"""Conservative package-extra name pattern used before shell command display."""


_PACKAGE_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[-_.A-Za-z0-9]*[A-Za-z0-9])?$")
"""Conservative package name pattern used before shell command display."""


def is_valid_extra_name(extra: str) -> bool:
    """Return whether `extra` is safe to embed in package-extra syntax.

    Args:
        extra: Candidate extra name from CLI or slash-command input.

    Returns:
        `True` when the value is a conservative PEP 508-style extra name.
    """
    return bool(_EXTRA_NAME_RE.fullmatch(extra))


def is_valid_package_name(package: str) -> bool:
    """Return whether `package` is safe to embed in a `--with` install command.

    Args:
        package: Candidate package name from CLI or slash-command input.

    Returns:
        `True` when the value is a conservative PEP 508-style package name.
    """
    return bool(_PACKAGE_NAME_RE.fullmatch(package))


def _uv_tool_receipt_path(tool_root: Path | None = None) -> Path:
    """Return the uv receipt path for the current tool environment.

    Args:
        tool_root: Optional uv tool environment root. Defaults to `sys.prefix`.

    Returns:
        The expected `uv-receipt.toml` path.
    """
    return (tool_root or Path(sys.prefix)) / "uv-receipt.toml"


def _uv_tool_receipt_data(tool_root: Path | None = None) -> dict[str, Any]:
    """Return parsed uv tool receipt data for the current tool environment.

    Args:
        tool_root: Optional uv tool environment root. Defaults to `sys.prefix`.

    Returns:
        Parsed TOML data from `uv-receipt.toml`.

    Raises:
        ToolRequirementIntrospectionError: If the receipt cannot be read or
            parsed.
    """
    receipt_path = _uv_tool_receipt_path(tool_root)
    try:
        return tomllib.loads(receipt_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        msg = f"uv tool receipt not found at {receipt_path}"
        raise ToolRequirementIntrospectionError(msg) from exc
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"Could not read uv tool receipt at {receipt_path}: {exc}"
        raise ToolRequirementIntrospectionError(msg) from exc


def _iter_uv_tool_requirements(
    data: dict[str, Any],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield validated `(name, entry)` pairs from a uv tool receipt.

    Shared by the selected-extras and `--with`-package readers so the receipt's
    `[tool].requirements` shape is validated — and its failure messages worded —
    in exactly one place. Callers apply their own per-entry key allowlist, which
    is the only part that legitimately differs between them.

    Args:
        data: Parsed `uv-receipt.toml` contents.

    Yields:
        Each requirement's declared `name` and its full table entry, in receipt
            order.

    Raises:
        ToolRequirementIntrospectionError: If `[tool].requirements` is missing or
            contains an entry that is not a table with a package name.
    """
    tool = data.get("tool")
    requirements = tool.get("requirements") if isinstance(tool, dict) else None
    if not isinstance(requirements, list):
        msg = "uv tool receipt is missing `[tool].requirements`"
        raise ToolRequirementIntrospectionError(msg)

    for entry in requirements:
        if not isinstance(entry, dict):
            msg = "uv tool receipt contains a non-table requirement entry"
            raise ToolRequirementIntrospectionError(msg)
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            msg = "uv tool receipt contains a requirement without a package name"
            raise ToolRequirementIntrospectionError(msg)
        yield name, entry


def _uv_tool_python(
    tool_root: Path | None = None,
    *,
    data: dict[str, Any] | None = None,
) -> str | None:
    """Return the Python interpreter recorded in the uv tool receipt.

    Args:
        tool_root: Optional uv tool environment root. Defaults to `sys.prefix`.
        data: Optional pre-parsed receipt contents. Supplied by callers that
            read several receipt fields at once so the file is parsed once
            rather than per field.

    Returns:
        The recorded `[tool].python` value, or `None` when the receipt does not
            pin an interpreter.

    Raises:
        ToolRequirementIntrospectionError: If the receipt cannot be read, parsed,
            or safely re-expressed as a `--python` value.
    """
    if data is None:
        data = _uv_tool_receipt_data(tool_root)
    tool = data.get("tool")
    if not isinstance(tool, dict):
        msg = "uv tool receipt is missing `[tool]`"
        raise ToolRequirementIntrospectionError(msg)
    python = tool.get("python")
    if python is None:
        return None
    if not isinstance(python, str) or not python:
        msg = "uv tool receipt contains an invalid `[tool].python` value"
        raise ToolRequirementIntrospectionError(msg)
    return python


def _uv_tool_selected_extras(
    *,
    distribution_name: str = "deepagents-code",
    tool_root: Path | None = None,
    data: dict[str, Any] | None = None,
) -> set[NormalizedName]:
    """Return extras explicitly selected on the uv tool requirement.

    Args:
        distribution_name: Main tool distribution whose extras to read.
        tool_root: Optional uv tool environment root. Defaults to `sys.prefix`.
        data: Optional pre-parsed receipt contents. Supplied by callers that
            read several receipt fields at once so the file is parsed once
            rather than per field.

    Raises:
        ToolRequirementIntrospectionError: If the receipt does not safely describe
            the main tool requirement and its selected extras.
    """
    if data is None:
        data = _uv_tool_receipt_data(tool_root)

    main = canonicalize_name(distribution_name)
    for name, entry in _iter_uv_tool_requirements(data):
        if canonicalize_name(name) != main:
            continue
        unsupported_keys = sorted(
            str(key)
            for key in entry
            if not isinstance(key, str) or key not in {"name", "extras", "specifier"}
        )
        if unsupported_keys:
            fields = ", ".join(unsupported_keys)
            msg = (
                f"uv tool receipt requirement {name!r} uses source fields "
                f"that cannot be preserved automatically: {fields}"
            )
            raise ToolRequirementIntrospectionError(msg)
        extras = entry.get("extras", [])
        if not isinstance(extras, list) or any(
            not isinstance(extra, str) or not is_valid_extra_name(extra)
            for extra in extras
        ):
            msg = "uv tool receipt contains invalid extras on the tool requirement"
            raise ToolRequirementIntrospectionError(msg)
        normalized = {canonicalize_name(extra) for extra in extras}
        if len(normalized) != len(extras):
            msg = "uv tool receipt contains duplicate canonical extra names"
            raise ToolRequirementIntrospectionError(msg)
        return normalized

    msg = f"uv tool receipt does not contain a {distribution_name!r} requirement"
    raise ToolRequirementIntrospectionError(msg)


def _uv_tool_with_packages(
    *,
    distribution_name: str = "deepagents-code",
    tool_root: Path | None = None,
    data: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Return package names recorded as uv tool `--with` requirements.

    uv records the tool's requested requirements in `uv-receipt.toml`. Reading
    that receipt preserves only packages the user asked uv to keep, avoiding the
    over-broad fallback of promoting every installed transitive dependency to a
    top-level `--with` requirement.

    Args:
        distribution_name: Main tool distribution to exclude from `--with`.
        tool_root: Optional uv tool environment root. Defaults to `sys.prefix`.
        data: Optional pre-parsed receipt contents. Supplied by callers that
            read several receipt fields at once so the file is parsed once
            rather than per field.

    Returns:
        A sorted tuple of validated package names to pass as `--with` values.

    Raises:
        ToolRequirementIntrospectionError: If the receipt cannot be read, parsed,
            or safely re-expressed as package-name `--with` requirements.
    """
    if data is None:
        data = _uv_tool_receipt_data(tool_root)

    main = canonicalize_name(distribution_name)
    packages: set[str] = set()
    for name, entry in _iter_uv_tool_requirements(data):
        if canonicalize_name(name) == main:
            continue
        unsupported_keys = sorted(
            str(key) for key in entry if not isinstance(key, str) or key != "name"
        )
        if unsupported_keys:
            msg = (
                f"uv tool receipt requirement {name!r} cannot be preserved "
                "automatically; reinstall it manually after refreshing "
                "dependencies"
            )
            raise ToolRequirementIntrospectionError(msg)
        if not is_valid_package_name(name):
            msg = (
                f"Invalid uv tool receipt package name {name!r}: must match "
                f"PEP 508 ({_PACKAGE_NAME_RE.pattern})"
            )
            raise ToolRequirementIntrospectionError(msg)
        packages.add(name)
    return tuple(sorted(packages))


def _dcode_extras_requirement(
    extras: Iterable[str],
    *,
    version: str | None = None,
) -> str:
    """Return the validated `deepagents-code[...]` requirement for a uv install.

    Shared by the extra- and package-install commands so already-installed
    extras survive a `uv tool install` reinstall — a bare `deepagents-code`
    request would replace the tool and drop them. Returns plain
    `deepagents-code` when no extras or version are selected; otherwise the
    requirement quoted by `_shell_quote`, which keeps zsh from globbing
    brackets.

    Args:
        extras: Extra names to encode. Each is validated against PEP 508
            grammar before interpolation. This is the authoritative gate for
            caller-supplied extras (`install_extras_command`) and a
            redundant re-check for extras read from the uv tool receipt
            (`install_package_command`).
        version: Optional exact `deepagents-code` version pin.

    Returns:
        Shell-safe requirement token, e.g. `deepagents-code` or
            `'deepagents-code[baseten,nvidia]==1.0.0'`.

    Raises:
        ValueError: If any extra fails PEP 508 validation.
    """
    names = sorted(set(extras))
    for name in names:
        if not is_valid_extra_name(name):
            msg = (
                f"Invalid extra name {name!r}: must match PEP 508 "
                f"({_EXTRA_NAME_RE.pattern})"
            )
            raise ValueError(msg)
    version_suffix = ""
    if version is not None:
        try:
            parsed = Version(version)
        except InvalidVersion as exc:
            msg = f"Invalid deepagents-code version {version!r}"
            raise ValueError(msg) from exc
        version_suffix = f"=={parsed}"
    extras_part = f"[{','.join(names)}]" if names else ""
    requirement = f"deepagents-code{extras_part}{version_suffix}"
    if not names and version is None:
        return requirement
    return _shell_quote(requirement)


def _uv_tool_install_command(
    *,
    version: str | None,
    include_prereleases: bool | None,
    distribution_name: str,
    extras_to_add: Iterable[str] = (),
    extras_to_remove: Iterable[str] = (),
    with_packages_to_add: Iterable[str] = (),
    python: str | None = None,
    reinstall: bool = False,
    constraints_path: Path | None = None,
    prerelease_strategy: UvPrereleaseStrategy | None = None,
) -> str:
    """Return the receipt-preserving `uv tool install -U` command.

    Args:
        version: Optional exact `deepagents-code` version pin.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel. Ignored when
            `constraints_path` or `prerelease_strategy` is set (targeted
            constraints drive the resolver instead of the global channel).
        distribution_name: Name of the installed distribution to inspect.
        extras_to_add: Extra names to merge into the receipt's selected extras.
            Canonicalized before merging, so a differently-spelled duplicate of
            an already-selected extra cannot be added twice.
        extras_to_remove: Extra names to drop from the receipt's selected extras.
            Applied after `extras_to_add`, so passing the same name to both
            removes it. Names absent from the receipt are ignored.
        with_packages_to_add: Package names to merge with the receipt's existing
            `--with` packages. Names already present (compared canonically) are
            not duplicated; genuinely new names are appended after the preserved
            ones. Callers must validate these names before passing them — the
            builder only quotes them with `_shell_quote`.
        python: Interpreter to pass as `--python` (e.g. `'3.14'`), overriding
            the receipt. When `None`, the receipt's interpreter is reused.
        reinstall: When `True`, add `--reinstall` so uv rebuilds the tool
            environment from scratch instead of patching it in place. An
            in-place `-U` upgrade can leave stale files behind (e.g. an old
            `tools.py` or its cached bytecode), which has been observed to
            produce a half-updated env that crashes the next server start with
            an `ImportError`; the preserved `--python` interpreter and `--with`
            packages still apply, so the rebuild keeps the existing tool
            context.
        constraints_path: Optional path to a uv constraints file, appended as
            `--constraints <path>`. Used to pin an exact pre-release dependency
            as a first-party constraint rather than admitting pre-releases
            globally. Callers own the file's lifecycle (see
            `_prerelease_constraints_file`); the builder only references it.
        prerelease_strategy: Optional uv `--prerelease` strategy (e.g.
            `if-necessary-or-explicit`). When set, it is emitted verbatim and
            takes precedence over the `include_prereleases`-driven global
            `allow`, so a stable target can admit exactly its constrained
            pre-release pins without widening the candidate set.

    Raises:
        ExtrasIntrospectionError: If a receipt-sourced or caller-supplied extra
            name fails PEP 508 validation.
        ValueError: If `version` is not PEP 440 compliant.

    Propagates `ToolRequirementIntrospectionError` if the uv tool receipt's
    selected extras, interpreter, or `--with` packages cannot be determined
    safely from the tool receipt.

    The extra set comes from the uv receipt — what the user actually asked uv to
    install — not from installed-package metadata. `installed_extra_names` reports
    an extra as installed when *any* one of its packages is present, so extras
    whose packages also arrive as base or transitive dependencies (e.g. `media`
    via `pillow`, `nvidia` via `aiohttp`) read as installed on every env. Deriving
    the set that way both injected phantom extras into rebuilt commands and
    silently restored extras the user had removed, since a removal cannot delete a
    base dependency. The receipt is the only source that distinguishes "selected"
    from "some package happens to be present".
    """
    from deepagents_code.extras_info import ExtrasIntrospectionError

    receipt = _uv_tool_receipt_data()
    selected_extras: set[str] = set(
        _uv_tool_selected_extras(distribution_name=distribution_name, data=receipt)
    )
    selected_extras.update(canonicalize_name(extra) for extra in extras_to_add)
    selected_extras.difference_update(
        canonicalize_name(extra) for extra in extras_to_remove
    )
    try:
        requirement = _dcode_extras_requirement(selected_extras, version=version)
    except ValueError as exc:
        if str(exc).startswith("Invalid deepagents-code version"):
            raise
        msg = f"uv tool receipt yielded an invalid extra name: {exc}"
        raise ExtrasIntrospectionError(msg) from exc
    cmd = "uv tool install --reinstall -U" if reinstall else "uv tool install -U"
    python = python if python is not None else _uv_tool_python(data=receipt)
    if python is not None:
        cmd += f" --python {_shell_quote(python)}"
    cmd += f" {requirement}"
    with_packages = list(
        _uv_tool_with_packages(distribution_name=distribution_name, data=receipt)
    )
    known = {canonicalize_name(package) for package in with_packages}
    for package in with_packages_to_add:
        if canonicalize_name(package) not in known:
            with_packages.append(package)
            known.add(canonicalize_name(package))
    for package in with_packages:
        cmd += f" --with {_shell_quote(package)}"
    if constraints_path is not None or prerelease_strategy is not None:
        return _append_uv_prerelease_flags(
            cmd,
            constraints_path=constraints_path,
            prerelease_strategy=prerelease_strategy,
        )
    if _resolve_include_prereleases(include_prereleases):
        cmd += " --prerelease allow"
    return cmd


def _append_uv_prerelease_flags(
    cmd: str,
    *,
    constraints_path: Path | None,
    prerelease_strategy: UvPrereleaseStrategy | None,
) -> str:
    """Append targeted `--constraints`/`--prerelease` flags to a uv command.

    Emits the scoped pre-release form: a constraints file pinning the exact
    pre-release dependency plus a non-`allow` strategy (e.g.
    `if-necessary-or-explicit`). The constraints path is quoted with
    `_shell_quote`; the strategy is a fixed internal literal.

    Returns:
        `cmd` with any `--constraints`/`--prerelease` flags appended.
    """
    if constraints_path is not None:
        cmd += f" --constraints {_shell_quote(str(constraints_path))}"
    if prerelease_strategy is not None:
        cmd += f" --prerelease {prerelease_strategy}"
    return cmd


@contextmanager
def _prerelease_constraints_file(pins: Sequence[str]) -> Iterator[Path | None]:
    """Yield a temp uv constraints file listing `pins`, removed on exit.

    Writes one pin per line (e.g. `deepagents==0.7.0a7`) to a `mkstemp` file so
    the exact pre-release dependency can be handed to uv as a first-party
    constraint. Yields `None` when `pins` is empty so callers can use one code
    path regardless of whether targeted constraints are needed.

    The file is created with `mkstemp` (mode `0600`) and unlinked in `finally`,
    so it stays alive for the full subprocess invocation and is cleaned up even
    when the install raises. Cleanup errors are logged but never raised, so a
    failed unlink cannot mask the install's own result.

    Raises:
        OSError: If the constraints file cannot be created or written. Callers
            treat this as a constraint-generation failure and must not run the
            install (the alternative — a global `--prerelease allow` fallback —
            is exactly the behavior this strategy exists to avoid).
    """
    if not pins:
        yield None
        return
    fd, name = tempfile.mkstemp(
        prefix=_PRERELEASE_CONSTRAINTS_FILE_PREFIX, suffix=".txt"
    )
    path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(pins) + "\n")
    except OSError:
        # If `os.fdopen` itself raised, it never took ownership of `fd`, so the
        # raw descriptor would leak — close it explicitly. When `fdopen`
        # succeeded and `write` failed, the `with` already closed `fd`, so this
        # `os.close` raises `OSError` (bad fd) and the `suppress` absorbs it.
        with suppress(OSError):
            os.close(fd)
        with suppress(OSError):
            path.unlink()
        raise
    try:
        yield path
    finally:
        try:
            path.unlink()
        except OSError:
            logger.debug(
                "Failed to remove temporary pre-release constraints file %s",
                path,
                exc_info=True,
            )


def upgrade_install_command(
    *,
    include_prereleases: bool | None = None,
    distribution_name: str = "deepagents-code",
    version: str | None = None,
    python: str | None = None,
    constraints_path: Path | None = None,
    prerelease_strategy: UvPrereleaseStrategy | None = None,
) -> str:
    """Return the receipt-preserving uv command that upgrades dcode.

    Uses `uv tool install -U` rather than `uv tool upgrade`, which only
    re-resolves *within* a version pin already in the receipt and so can
    silently keep the user on the same version. `perform_upgrade` passes the
    exact release it inspected as `version`, so the install matches the
    release it verifies afterward and the receipt records that pin. Installed
    extras and `--with` packages are preserved to mirror
    `dependency_refresh_command`.

    Args:
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel.
        distribution_name: Name of the installed distribution to inspect for
            already-installed extras.
        version: Optional exact `deepagents-code` version to pin in the
            requirement.
        python: Interpreter to pass as `--python` (e.g. `'3.14'`), overriding
            the receipt. When `None`, the receipt's interpreter is reused.
        constraints_path: Optional uv constraints file pinning the exact
            pre-release dependency, forwarded as `--constraints <path>`.
        prerelease_strategy: Optional uv `--prerelease` strategy (e.g.
            `if-necessary-or-explicit`) that admits only the constrained
            pre-release instead of a global `allow`.

    Returns:
        Shell command string suitable for execution via the shell.

    Propagates `ExtrasIntrospectionError` if a receipt-sourced extra name fails
    PEP 508 validation. Also propagates `ToolRequirementIntrospectionError` if the
    uv tool receipt's selected extras, `--with` packages, or interpreter cannot be
    determined safely from the tool receipt. `perform_upgrade` refuses on
    these errors rather than run a bare command that would drop extras.
    """
    return _uv_tool_install_command(
        version=version,
        include_prereleases=include_prereleases,
        distribution_name=distribution_name,
        python=python,
        constraints_path=constraints_path,
        prerelease_strategy=prerelease_strategy,
    )


def dependency_refresh_command(
    *,
    version: str = __version__,
    include_prereleases: bool | None = None,
    distribution_name: str = "deepagents-code",
) -> str:
    """Return the uv command that refreshes deps for the current dcode version.

    Args:
        version: Exact `deepagents-code` version to keep installed.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel.
        distribution_name: Name of the installed distribution to inspect for
            already-installed extras.

    Returns:
        Shell command string suitable for execution via the shell.

    Propagates `ExtrasIntrospectionError` if a receipt-sourced extra name fails
    PEP 508 validation, and `ToolRequirementIntrospectionError` if the uv tool
    receipt's selected extras, `--with` packages, or interpreter cannot be
    determined safely from the tool receipt. `perform_dependency_refresh`
    converts both into a user-facing failure.
    """
    return _uv_tool_install_command(
        version=version,
        include_prereleases=include_prereleases,
        distribution_name=distribution_name,
    )


def dependency_refresh_dry_run_command(
    *,
    version: str = __version__,
    include_prereleases: bool | None = None,
    distribution_name: str = "deepagents-code",
    python: str | None = None,
) -> str:
    """Return the uv command that plans a dependency refresh without installing.

    Args:
        version: Exact `deepagents-code` version to keep installed.
        include_prereleases: Whether to include alpha/beta/rc releases. When
            `None`, follows the installed version's channel.
        distribution_name: Name of the installed distribution to inspect for
            already-installed extras and uv receipt requirements.
        python: Python executable for the target environment. Defaults to the
            running interpreter, which is the current dcode tool environment.

    Returns:
        Shell command string suitable for execution via the shell.

    Raises:
        ToolRequirementIntrospectionError: If the target Python or uv tool receipt
            requirements cannot be determined safely.
    """
    target_python = python or sys.executable
    if not target_python:
        msg = "Could not determine the running Python executable"
        raise ToolRequirementIntrospectionError(msg)
    extras = _uv_tool_selected_extras(distribution_name=distribution_name)
    requirement = _dcode_extras_requirement(extras, version=version)
    cmd = (
        "uv pip install --dry-run --python "
        f"{_shell_quote(target_python)} -U {requirement}"
    )
    with_packages = _uv_tool_with_packages(distribution_name=distribution_name)
    for package in with_packages:
        cmd += f" {_shell_quote(package)}"
    if _resolve_include_prereleases(include_prereleases):
        cmd += " --prerelease allow"
    return cmd


def install_package_command(
    package: str,
    *,
    distribution_name: str = "deepagents-code",
) -> str:
    """Return the shell command that adds a package to the dcode tool env.

    The result is built for *execution* (via `perform_install_package`), not for
    display — surfacing raw `uv tool` invocations to the user is intentionally
    avoided. `package` is validated here against PEP 508 grammar and then
    quoted by the shared builder: the validation already blocks shell
    metacharacters, so the quoting is defense in depth that keeps the command
    safe even if the pattern is later loosened.

    Delegates to `_uv_tool_install_command` (the same builder the extras path
    uses), passing the new package as a `--with` requirement. That builder folds
    already-installed extras into the pinned `deepagents-code[...]` requirement,
    and preserves the uv-managed Python interpreter and the receipt's existing
    `--with` packages. Without this, reinstalling to add a second package would
    replace the tool with a plain `deepagents-code` (dropping extras the user
    added through `/install <extra>`), rebuild with only the newest `--with`
    package (dropping previously configured custom providers), or silently
    downgrade when the latest stable app depends on prerelease packages.

    Like the extras path (`_install_extra_uv_tool_command`), passes
    `reinstall=True` so the upgrade rebuilds the tool environment cleanly; see
    `_uv_tool_install_command`'s `reinstall` parameter for why an in-place
    upgrade is unsafe.

    Args:
        package: Package name to install into the existing tool environment.
        distribution_name: Name of the installed distribution to inspect for
            already-installed extras and uv receipt requirements.

    Returns:
        Shell command string suitable for execution via the shell.

    Raises:
        ValueError: If `package` fails PEP 508 validation.

    Propagates `ExtrasIntrospectionError` if a receipt-sourced extra name fails
    PEP 508 validation, and `ToolRequirementIntrospectionError` if the uv tool
    receipt's selected extras, interpreter, or `--with` packages cannot be
    determined safely.
    """
    if not _PACKAGE_NAME_RE.fullmatch(package):
        msg = (
            f"Invalid package name {package!r}: must match PEP 508 "
            f"({_PACKAGE_NAME_RE.pattern})"
        )
        raise ValueError(msg)
    return _uv_tool_install_command(
        version=__version__,
        include_prereleases=True,
        distribution_name=distribution_name,
        with_packages_to_add=(package,),
        reinstall=True,
    )


def install_extras_command(extras: Iterable[str]) -> str:
    """Return the install-script command that installs dcode extras.

    Args:
        extras: Extra names to include in the tool reinstall. Validated by
            `_dcode_extras_requirement`, which raises `ValueError` on any name
            that fails PEP 508 validation.

    Returns:
        Shell command string suitable for display in error messages.
    """
    names = sorted(extras)
    _dcode_extras_requirement(names)
    if not names:
        return INSTALL_SCRIPT_COMMAND
    extras_env = shlex.quote(",".join(names))
    return (
        f"curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_EXTRAS={extras_env} bash"
    )


def install_extra_command(
    extra: str,
    *,
    distribution_name: str = "deepagents-code",
) -> str:
    """Return the install-script command that adds `extra` to dcode.

    The promoted install path is the install script (see `scripts/install.sh`).
    This helper is display-only and avoids uv receipt introspection so
    unsupported installs can surface method-specific guidance before any uv
    receipt is read. Already-detected extras from distribution metadata are
    included when available, so following the command does not drop them.

    Args:
        extra: The extra name (e.g. `'quickjs'`, `'daytona'`, `'fireworks'`).
            Validated internally against PEP 508 grammar before interpolation
            into the shell command.
        distribution_name: Name of the installed distribution to inspect for
            already-installed extras.

    Returns:
        Shell command string suitable for display in error messages.

    Raises:
        ValueError: If `extra` fails PEP 508 validation.
    """
    if not is_valid_extra_name(extra):
        msg = (
            f"Invalid extra name {extra!r}: must match PEP 508 "
            f"({_EXTRA_NAME_RE.pattern})"
        )
        raise ValueError(msg)
    from deepagents_code.extras_info import installed_extra_names

    extras = installed_extra_names(distribution_name)
    extras.add(extra)
    return install_extras_command(extras)


def install_extra_recovery_command(extra: str) -> str:
    """Return a manual recovery command for the current install method.

    uv-managed installs can preserve the uv receipt's Python interpreter and
    `--with` requirements, so their recovery command uses the same uv path as
    the automatic installer. Unsupported methods keep the install-script command
    and deliberately avoid reading uv receipts.

    Args:
        extra: Extra name to add.

    Returns:
        Shell command string suitable for display in error messages.

    Propagates `ValueError` if `extra` fails PEP 508 validation, and (on the uv
    path) `ExtrasIntrospectionError` if installed extras cannot be determined
    safely or `ToolRequirementIntrospectionError` if the uv receipt's
    interpreter or `--with` packages cannot be preserved safely.
    """
    if detect_install_method() == "uv":
        return _install_extra_uv_tool_command(extra)
    return install_extra_command(extra)


def safe_install_extra_recovery_command(extra: str, *, fallback: str) -> str:
    """Return a manual recovery command, never raising.

    Wraps `install_extra_recovery_command` so recovery-hint call sites never
    let a second failure (validation, uv-receipt introspection, or unexpected
    metadata errors) replace the original install/user error. On any failure
    it logs and returns `fallback` so the hint is never empty.

    Args:
        extra: Extra name to add.
        fallback: Command to return when the recovery command cannot be derived.

    Returns:
        The recovery command, or `fallback` when it could not be determined.
    """
    try:
        return install_extra_recovery_command(extra)
    except Exception:  # best-effort hint; never re-raise over the original error
        logger.warning(
            "install_extra_recovery_command failed; using fallback", exc_info=True
        )
        return fallback


def _install_extra_uv_tool_command(
    extra: str,
    *,
    distribution_name: str = "deepagents-code",
) -> str:
    """Return the receipt-preserving uv command that installs one dcode extra.

    Pins the running `deepagents-code` version and allows prerelease dependency
    resolution so adding an extra cannot make uv backtrack to an older app release.
    Passes `reinstall=True` so the upgrade rebuilds the tool environment from
    scratch rather than patching it in place; see `_uv_tool_install_command`'s
    `reinstall` parameter for why an in-place upgrade is unsafe.

    Args:
        extra: The extra name to add. Validated against PEP 508 grammar before
            interpolation into the shell command.
        distribution_name: Name of the installed distribution whose uv receipt
            supplies the already-selected extras and `--with` requirements.

    Raises:
        ValueError: If `extra` fails PEP 508 validation.

    Propagates `ExtrasIntrospectionError` if a receipt-sourced extra name fails
    PEP 508 validation, and `ToolRequirementIntrospectionError` if the uv tool
    receipt's selected extras, interpreter, or `--with` packages cannot be
    preserved safely.
    """
    if not is_valid_extra_name(extra):
        msg = (
            f"Invalid extra name {extra!r}: must match PEP 508 "
            f"({_EXTRA_NAME_RE.pattern})"
        )
        raise ValueError(msg)
    return _uv_tool_install_command(
        version=__version__,
        include_prereleases=True,
        distribution_name=distribution_name,
        extras_to_add=(extra,),
        reinstall=True,
    )


class ExtraNotInstalledError(RuntimeError):
    """Raised when an extra cannot be removed from this install.

    Covers both "not selected on the tool requirement" and refusal subclasses.
    Callers distinguish them because only the base class is an idempotent no-op:
    re-running a removal for an extra that is already gone is a success, while
    refusing a protected or composite-supplied extra is not.
    """


class ProtectedExtraError(ExtraNotInstalledError):
    """Raised when an uninstall targets a required base-dependency extra.

    A subclass so callers that only care about "cannot remove" can catch the
    base class, while the CLI and TUI can report a refusal separately from a
    no-op.
    """


class CompositeExtraConflictError(ExtraNotInstalledError):
    """Raised when a selected composite still supplies the requested extra."""


def removable_extras(
    *,
    distribution_name: str = "deepagents-code",
) -> list[str]:
    """Return the selected extras this install can actually remove.

    Shared by the CLI and TUI `uninstall` help so both list the same set:
    receipt-selected extras minus targets removal refuses.

    A directly selected extra is excluded when a selected composite also supplies
    it, because removing its selector would leave its packages installed.

    Args:
        distribution_name: Name of the installed distribution to inspect.

    Returns:
        Sorted removable extra names.

    Propagates `ToolRequirementIntrospectionError` if the uv tool receipt cannot
    be read or does not safely describe the selected extras.
    """
    from deepagents_code.extras_info import (
        BASE_DEPENDENCY_EXTRAS,
        composite_extras_providing,
    )

    selected = _uv_tool_selected_extras(distribution_name=distribution_name)
    return sorted(
        extra
        for extra in selected - BASE_DEPENDENCY_EXTRAS
        if not composite_extras_providing(extra) & selected
    )


def uninstall_extra_command(
    extra: str,
    *,
    distribution_name: str = "deepagents-code",
    version: str = __version__,
) -> str:
    """Return the receipt-preserving command that removes one selected extra.

    Args:
        extra: Extra name to remove.
        distribution_name: Name of the installed distribution to inspect.
        version: Exact installed `deepagents-code` version to preserve.

    Raises:
        ValueError: If `extra` is not a valid PEP 508 extra name.
        ProtectedExtraError: If `extra` is a required base dependency.
        CompositeExtraConflictError: If a selected composite supplies `extra`.
        ExtraNotInstalledError: If `extra` is not selected in this install.

    Propagates `ToolRequirementIntrospectionError` if the uv tool receipt cannot
    be read, or does not safely describe the selected extras, the interpreter, or
    the `--with` packages.
    """
    if not is_valid_extra_name(extra):
        msg = (
            f"Invalid extra name {extra!r}: must match PEP 508 "
            f"({_EXTRA_NAME_RE.pattern})"
        )
        raise ValueError(msg)
    from deepagents_code.extras_info import BASE_DEPENDENCY_EXTRAS

    selected_extra = canonicalize_name(extra)
    if selected_extra in BASE_DEPENDENCY_EXTRAS:
        msg = f"Extra {extra!r} is a base dependency and cannot be removed."
        raise ProtectedExtraError(msg)

    extras = _uv_tool_selected_extras(distribution_name=distribution_name)
    conflict = _composite_extra_conflict_message(extra, selected=extras)
    if conflict is not None:
        raise CompositeExtraConflictError(conflict)
    if selected_extra not in extras:
        listed = ", ".join(sorted(extras)) or "(none)"
        msg = f"Extra {extra!r} is not installed. Selected extras: {listed}"
        raise ExtraNotInstalledError(msg)
    return _uv_tool_install_command(
        version=version,
        include_prereleases=_resolve_include_prereleases(
            None, installed=_parse_version(version)
        ),
        distribution_name=distribution_name,
        extras_to_remove=(selected_extra,),
        reinstall=True,
    )


def _composite_extra_conflict_message(
    extra: str,
    *,
    selected: Collection[str],
) -> str | None:
    """Return why a selected composite prevents removing `extra`, if any.

    A bare "not installed" is misleading when a selected composite extra
    provides the target: the packages *are* installed, just not through a
    requirement removal can edit. Naming the composite turns a dead end into an
    action the user can take.

    Args:
        extra: Extra name the user asked to remove, as typed.
        selected: Canonicalized extras selected on the uv tool requirement.

    Returns:
        The conflict message, or `None` when no selected composite provides the
        target.
    """
    from deepagents_code.extras_info import composite_extras_providing

    name = canonicalize_name(extra)
    providers = sorted(composite_extras_providing(name) & set(selected))
    if not providers:
        return None
    listed = ", ".join(providers)
    lead = (
        f"Extra {extra!r} is also provided by {listed} and cannot be removed "
        "independently."
        if name in selected
        else f"Extra {extra!r} is not selected directly — it is provided by {listed}."
    )
    return (
        f"{lead} Remove that extra instead, then reinstall the extras you want "
        "individually."
    )


def editable_extra_removal_hint(extra: str) -> str:
    """Return the action hint for removing an extra from an editable install.

    The result embeds a literal `deepagents-code[<extra>]`, so callers that print
    it through Rich markup must escape it first — the same contract as
    `editable_extra_hint`.

    Args:
        extra: Extra name to name in the hint.

    Returns:
        The action hint text.
    """
    return (
        "Rerun your `uv tool install --editable` command without "
        f"`--with 'deepagents-code[{extra}]'` so the extra is no longer "
        "resolved against the editable source."
    )


def uninstall_extra_method_error(
    extra: str,
    *,
    method: InstallMethod | None = None,
) -> str | None:
    """Return why the install method cannot remove `extra`, if applicable.

    The editable check is separate from `detect_install_method`: an editable
    checkout installed under a uv tool prefix is reported as `"uv"`, so the
    method alone would let a removal through that cannot work. Gating both here
    keeps one refusal message and makes `perform_uninstall_extra` safe for any
    caller rather than relying on each one to pre-check.

    Args:
        extra: Extra name the user asked to remove, used in the hint.
        method: Optional pre-detected install method. Defaults to detecting it.

    Returns:
        The refusal message, or `None` when this install can remove extras.
    """
    from deepagents_code.config import _is_editable_install

    method = method or detect_install_method()
    if method == "unknown" or _is_editable_install():
        return (
            "Editable install detected — cannot remove extras automatically.\n"
            + editable_extra_removal_hint(extra)
        )
    if method == "brew":
        return "Homebrew install detected — extras cannot be removed in place."
    if method == "other":
        return (
            "Unsupported install method detected — cannot remove extras without "
            "knowing which environment provides `dcode`."
        )
    return None


def editable_extra_hint(extra: str) -> str:
    """Return the canonical action hint for editable installs missing an extra.

    Shared by every site that detects an editable install and points the user
    at the correct `uv tool install --editable` invocation, so wording stays
    consistent and the literal `[<extra>]` bracket fragment is centrally
    defined (callers that print through Rich markup must still escape it).
    """
    return (
        "Rerun your `uv tool install --editable` command with "
        f"`--with 'deepagents-code[{extra}]'` added so the extra is "
        "resolved against the editable source."
    )


def editable_package_hint(package: str) -> str:
    """Return the canonical action hint for editable installs needing a package.

    Editable installs can't have packages added automatically, so this points
    the user at adding it to their own development environment. Phrased without
    a raw install command, since surfacing `uv tool` invocations to the user is
    intentionally avoided.
    """
    return (
        f"Add '{package}' to your editable checkout's environment (the one your "
        "editable install of dcode runs from), then relaunch."
    )


class ExtraInstallOutcome(NamedTuple):
    """Result of an attempted optional-extra install."""

    success: bool
    """Whether the tool environment was rebuilt with the extra."""

    output: str
    """Combined command output, or an explanatory refusal message."""

    manual_recovery_safe: bool = True
    """Whether offering a manual recovery command is safe.

    `False` only for lock contention, where the suggested command would bypass
    the update lock another process still holds.
    """

    deferred: bool = False
    """Whether output is guidance for an install that did not run."""


async def perform_install_extra(
    extra: str,
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
) -> ExtraInstallOutcome:
    """Add `extra` to the installed dcode tool environment.

    Runs `uv tool install --reinstall -U 'deepagents-code[<extras>]==<current>'
    --prerelease allow`, preserving any extras that are already installed.
    Command construction and execution hold the shared update/install lock so a
    concurrent install, removal, or upgrade cannot rebuild from a stale receipt.
    Editable installs are refused — the caller should rerun their
    `uv tool install --editable` command with `--with 'deepagents-code[<extra>]'`
    added so the extra is resolved against the editable source. On Windows the
    install is deferred to the user's shell instead (see
    `_windows_install_deferral`).

    Args:
        extra: The extra name to install. Must satisfy `is_valid_extra_name`;
            invalid names are rejected without invoking uv (defense in depth
            against shell injection via the `--force`/`--yes` bypass paths).
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.

    Returns:
        The install outcome. `output` is the combined stdout/stderr, or an
            explanatory error message when the install method is unsupported or
            `extra` is malformed. `manual_recovery_safe` is `False` when the
            failure was lock contention, so callers suppress a recovery command
            that would bypass the lock another process holds.
    """
    if not is_valid_extra_name(extra):
        return ExtraInstallOutcome(
            False,
            f"Invalid extra name {extra!r}: must match {_EXTRA_NAME_RE.pattern}",
        )
    method = detect_install_method()
    if method == "unknown":
        return ExtraInstallOutcome(
            False,
            "Editable install detected — cannot add extras automatically.\n"
            + editable_extra_hint(extra),
        )
    if method == "brew":
        # Homebrew formula doesn't expose extras; uv tool install is the
        # right escape hatch but would conflict with the brew-managed binary.
        return ExtraInstallOutcome(
            False,
            "Homebrew install detected — extras are not supported via brew. "
            f"Reinstall with `{install_extra_command(extra)}` to switch to a "
            "uv-managed tool install with extras.",
        )
    if method == "other":
        return ExtraInstallOutcome(
            False,
            "Unsupported install method detected — cannot add extras without "
            "knowing which environment provides `dcode`. Reinstall with "
            f"`{install_extra_command(extra)}` to switch to a uv-managed tool "
            "install with extras.",
        )

    if not shutil.which("uv"):
        return ExtraInstallOutcome(
            False,
            "`uv` not found on PATH. Reinstall dcode following the docs, or "
            "install uv (https://docs.astral.sh/uv/) so extras can be added.",
        )

    with update_install_lock() as holding_update_lock:
        if not holding_update_lock:
            return ExtraInstallOutcome(
                False,
                UPDATE_LOCK_CONTENDED_MESSAGE,
                manual_recovery_safe=False,
            )
        from deepagents_code.extras_info import ExtrasIntrospectionError

        try:
            cmd = _install_extra_uv_tool_command(extra)
        except (
            ExtrasIntrospectionError,
            ToolRequirementIntrospectionError,
            ValueError,
        ) as exc:
            return ExtraInstallOutcome(False, f"{type(exc).__name__}: {exc}")
        if _is_windows():
            return ExtraInstallOutcome(
                False, _windows_install_deferral(cmd), deferred=True
            )
        return ExtraInstallOutcome(
            *await _run_install_subprocess(cmd, progress=progress, log_path=log_path)
        )


class ExtraRemovalOutcome(NamedTuple):
    """Result of an attempted optional-extra removal."""

    success: bool
    """Whether the tool environment was rebuilt without the extra."""

    output: str
    """Subprocess output, or an explanatory message when nothing ran."""

    manual_recovery_safe: bool = True
    """Whether offering the equivalent manual uv command is safe.

    `False` when the failure was contention — another update or install already
    holds the install lock. Telling the user to hand-run
    `uv tool install --reinstall` while that is in flight is how the tool
    environment gets corrupted, so callers must suppress the hint.
    """

    manual_recovery_command: str | None = None
    """Receipt-preserving command generated while holding the install lock."""

    extra_was_absent: bool = False
    """Whether the target was already absent, making the request a no-op."""

    interrupted: bool = False
    """Whether cancellation interrupted a rebuild after command generation."""

    deferred: bool = False
    """Whether output is guidance for an install that did not run."""


async def perform_uninstall_extra(
    extra: str,
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
) -> ExtraRemovalOutcome:
    """Remove `extra` by rebuilding the current uv-managed tool environment.

    The install lock covers both receipt inspection and uv execution, so a
    concurrent upgrade, install, or removal cannot rebuild from a receipt this
    call is midway through replacing. It fail-opens when the lock file is unusable
    (see `update_install_lock`), so exclusion is best-effort. On Windows the
    rebuild is deferred to the user's shell instead (see
    `_windows_install_deferral`).

    Args:
        extra: Extra name to remove. Must satisfy `is_valid_extra_name`; invalid
            names are rejected without invoking uv. This mirrors the install
            performer's defense in depth — the name reaches a shell command, and
            the validation must not be refactored away.
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.

    Returns:
        The removal outcome. `manual_recovery_command` is generated from the
            installed version and receipt while the install lock is held.
            `manual_recovery_safe` is `False` when the failure was lock
            contention, and `interrupted` is `True` when cancellation stopped a
            rebuild after command generation.
    """
    if not is_valid_extra_name(extra):
        return ExtraRemovalOutcome(
            False,
            f"Invalid extra name {extra!r}: must match {_EXTRA_NAME_RE.pattern}",
        )
    method_error = uninstall_extra_method_error(extra)
    if method_error is not None:
        return ExtraRemovalOutcome(False, method_error)

    with update_install_lock() as holding_update_lock:
        if not holding_update_lock:
            return ExtraRemovalOutcome(
                False,
                UPDATE_LOCK_CONTENDED_MESSAGE,
                manual_recovery_safe=False,
            )
        installed_version = read_installed_distribution_version()
        if installed_version is None:
            return ExtraRemovalOutcome(
                False,
                "Could not determine the installed deepagents-code version; "
                "refusing to rebuild the tool environment.",
            )
        try:
            cmd = uninstall_extra_command(extra, version=installed_version)
        except (CompositeExtraConflictError, ProtectedExtraError) as exc:
            return ExtraRemovalOutcome(False, str(exc))
        except ExtraNotInstalledError as exc:
            return ExtraRemovalOutcome(False, str(exc), extra_was_absent=True)
        except (ToolRequirementIntrospectionError, ValueError) as exc:
            return ExtraRemovalOutcome(False, f"{type(exc).__name__}: {exc}")
        if not shutil.which("uv"):
            return ExtraRemovalOutcome(
                False, "`uv` not found on PATH; extras cannot be removed."
            )
        if _is_windows():
            return ExtraRemovalOutcome(
                False, _windows_install_deferral(cmd), deferred=True
            )
        try:
            success, output = await _run_install_subprocess(
                cmd, progress=progress, log_path=log_path
            )
        except asyncio.CancelledError:
            return ExtraRemovalOutcome(
                False,
                "Uninstall interrupted.",
                manual_recovery_command=cmd,
                interrupted=True,
            )
        except OSError as exc:
            return ExtraRemovalOutcome(
                False,
                f"{type(exc).__name__}: {exc}",
                manual_recovery_command=cmd,
            )
        return ExtraRemovalOutcome(
            success,
            output,
            manual_recovery_command=cmd,
        )


async def perform_install_package(
    package: str,
    *,
    progress: UpgradeProgressCallback | None = None,
    log_path: Path | None = None,
) -> InstallOutcome:
    """Add an arbitrary `package` to the installed dcode tool environment.

    Runs `uv tool install --reinstall -U 'deepagents-code[<extras>]==<current>'
    --with <package> --prerelease allow`, the escape hatch for a provider whose
    package is not a `deepagents-code` extra (e.g. a custom or in-house
    `class_path` model). Already-installed extras are preserved so the reinstall
    does not drop them. Command construction and execution hold the shared
    update/install lock so a concurrent install, removal, or upgrade cannot
    rebuild from a stale receipt.
    Editable installs are refused
    — the caller should rerun their `uv tool install --editable` command with
    `--with <package>` added so it resolves against the editable source. On
    Windows the install is deferred to the user's shell instead (see
    `_windows_install_deferral`).

    Args:
        package: The package name to install. Must satisfy
            `is_valid_package_name`; invalid names are rejected without invoking
            uv (defense in depth against shell injection via the
            `--force`/`--yes` bypass paths).
        progress: Optional callback invoked for each output line.
        log_path: Optional path to persist command output.

    Returns:
        The install outcome. On success, `output` is the combined
            stdout/stderr from the install. On failure it is an explanatory
            message: when the install method is unsupported, `package` is
            malformed, `uv` is unavailable, the install is deferred, or the
            install subprocess fails or times out.
    """
    if not is_valid_package_name(package):
        return InstallOutcome(
            False,
            f"Invalid package name {package!r}: must match {_PACKAGE_NAME_RE.pattern}",
        )
    method = detect_install_method()
    if method == "unknown":
        return InstallOutcome(
            False,
            "Editable install detected — cannot add packages automatically.\n"
            + editable_package_hint(package),
        )
    if method == "brew":
        return InstallOutcome(
            False,
            "Homebrew install detected — packages can't be added to a brew "
            "install. Reinstall dcode as a uv-managed tool (see the "
            "installation docs) to enable adding packages.",
        )
    if method == "other":
        return InstallOutcome(
            False,
            "Unsupported install method detected — cannot add packages without "
            "knowing which environment provides `dcode`. Reinstall dcode "
            "as a uv-managed tool (see the installation docs) to enable "
            "adding packages.",
        )

    if not shutil.which("uv"):
        return InstallOutcome(
            False,
            "Package installs require uv, which was not found. Reinstall "
            "dcode following the installation docs so packages can be "
            "added.",
        )

    with update_install_lock() as holding_update_lock:
        if not holding_update_lock:
            return InstallOutcome(False, UPDATE_LOCK_CONTENDED_MESSAGE)
        from deepagents_code.extras_info import ExtrasIntrospectionError

        try:
            cmd = install_package_command(package)
        except ValueError as exc:
            return InstallOutcome(False, f"{type(exc).__name__}: {exc}")
        except (ExtrasIntrospectionError, ToolRequirementIntrospectionError) as exc:
            # Distinct from a malformed package name: the running distribution's own
            # metadata, or the uv tool receipt, could not be read or parsed. Leave a
            # breadcrumb so the cause is recoverable from logs, even though the user
            # message is unchanged.
            logger.warning(
                "Could not introspect installed extras or uv receipt for package "
                "install of %r",
                package,
                exc_info=True,
            )
            return InstallOutcome(False, f"{type(exc).__name__}: {exc}")
        if _is_windows():
            return InstallOutcome(False, _windows_install_deferral(cmd), deferred=True)
        return InstallOutcome(
            *await _run_install_subprocess(cmd, progress=progress, log_path=log_path)
        )


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def _resolve_update_setting(
    option_key: str,
) -> tuple[ConfigSources, ConfigOption[object], ResolvedValue[object]]:
    """Resolve one update option from one managed/user snapshot generation.

    Returns:
        Sources, manifest declaration, and ranked resolution.

    Raises:
        RuntimeError: If `option_key` is missing from the manifest.
    """
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.providers import TomlFileProvider
    from deepagents_code.configuration.resolver import resolver_from_snapshots
    from deepagents_code.configuration.service import (
        ConfigSources,
        get_managed_snapshot,
    )

    option = get_option(option_key)
    if option is None:
        msg = f"missing update option: {option_key}"
        raise RuntimeError(msg)
    resolver_option = (
        replace(option, empty_env_is_false=True)
        if option_key == "update.auto_update"
        else option
    )
    sources = ConfigSources(
        managed=get_managed_snapshot(),
        user=TomlFileProvider("config.toml", DEFAULT_CONFIG_PATH).load(),
    )
    # Resolve against this exact snapshot generation: the caller reports the
    # sources' health next to the value, so both must come from the same read
    # rather than the shared process cache.
    resolved = resolver_from_snapshots(managed=sources.managed, user=sources.user).get(
        resolver_option
    )
    return sources, option, resolved


def _managed_update_failure(
    key: str,
    sources: ConfigSources,
    resolved: ResolvedValue[object],
) -> bool:
    """Apply the update subsystem's fail-closed policy to ranked health.

    Returns:
        Whether managed provider health or coercion forces the setting off.
    """
    from deepagents_code.configuration.resolver import MANAGED_RANK
    from deepagents_code.configuration.types import Invalid

    status = sources.managed.status
    if not status.usable:
        logger.error(
            "Managed config %s is %s (%s); disabling [update].%s until it is repaired",
            status.path,
            status.health.value,
            status.detail or "no detail",
            key,
        )
        return True
    managed = resolved.tier_health.get(MANAGED_RANK)
    if not isinstance(managed, Invalid):
        return False

    # Report the provider's own rejection. Re-deriving one from the raw table
    # cannot describe a malformed `[update]` section, which has no value to
    # name, and can only disagree with what the resolver actually saw.
    logger.error(
        "Disabling [update].%s until managed policy is repaired: %s",
        key,
        managed.reason,
    )
    return True


def _warn_invalid_update_environment(resolved: ResolvedValue[object]) -> None:
    """Emit the legacy warning carried by an invalid environment provider."""
    from deepagents_code.configuration.resolver import ENVIRONMENT_RANK
    from deepagents_code.configuration.types import Invalid

    result = resolved.tier_health[ENVIRONMENT_RANK]
    if isinstance(result, Invalid):
        logger.warning("%s", result.reason)


def _user_update_unreadable(sources: ConfigSources) -> bool:
    """Return whether the user provider cannot yield an `[update]` table."""
    section = sources.user.data.get("update")
    return not sources.user.status.usable or (
        section is not None and not isinstance(section, dict)
    )


def _managed_update_value(key: str) -> tuple[bool, bool]:
    """Return one managed update boolean from the ranked provider result.

    An unreadable or corrupt managed file, or a present value that is not a
    boolean, reports `(True, False)`, which turns the setting off. Policy that
    cannot be read must not be treated as absent, and this is the safe
    direction for a feature that reaches the network and installs binaries. The
    condition is logged, because "disabled by policy" and "policy unreadable"
    are otherwise indistinguishable to the user.

    Returns:
        Whether managed config decides the value, and the value.
    """
    from deepagents_code.configuration.resolver import MANAGED_RANK
    from deepagents_code.configuration.types import Found

    option_key = "update.no_update_check" if key == "check" else f"update.{key}"
    sources, _, resolved = _resolve_update_setting(option_key)
    if _managed_update_failure(key, sources, resolved):
        return True, False
    managed = resolved.tier_health[MANAGED_RANK]
    if not isinstance(managed, Found):
        return False, False
    value = bool(managed.value)
    return True, not value if key == "check" else value


def is_update_check_enabled() -> bool:
    """Return whether update checks are enabled.

    Managed config decides first: `[update].check` in `managed_config.toml`
    outranks both layers below, and a managed file that cannot be parsed
    forces `False`. Otherwise, checks the `DEEPAGENTS_CODE_NO_UPDATE_CHECK`
    env var and the `[update].check` key in `config.toml`.

    Defaults to enabled.
    """
    sources, _, resolved = _resolve_update_setting("update.no_update_check")
    if _managed_update_failure("check", sources, resolved):
        return False
    _warn_invalid_update_environment(resolved)
    if _user_update_unreadable(sources):
        logger.warning("Could not read [update] config — using defaults")
    return not bool(resolved.value)


def is_auto_update_enabled() -> bool:
    """Return whether auto-update is enabled.

    Editable installs and installs from version control (e.g. a git branch)
    are always disabled, before any layer is consulted: neither can be moved
    to a release without replacing its source.
    Otherwise managed config decides first: `[update].auto_update` in
    `managed_config.toml` outranks both layers below, and a managed file that
    cannot be parsed forces `False`. Otherwise, opt out via the
    `DEEPAGENTS_CODE_AUTO_UPDATE=0` env var or `[update].auto_update = false`
    in `config.toml`.

    Defaults to `True`.

    Unrecognized env values (neither truthy nor falsy) are ignored with a
    warning and fall through to the config read below.

    If `config.toml` exists but cannot be parsed, returns `False` (fail-closed):
    a corrupt file may hold an explicit opt-out, so it is not treated as the
    permissive default. A genuinely absent config falls through to `True`.
    """
    from deepagents_code.config import _get_vcs_install_source, _is_editable_install
    from deepagents_code.configuration.resolver import USER_RANK

    if _is_editable_install() or _get_vcs_install_source() is not None:
        return False
    sources, _, resolved = _resolve_update_setting("update.auto_update")
    if _managed_update_failure("auto_update", sources, resolved):
        return False
    _warn_invalid_update_environment(resolved)
    if _user_update_unreadable(sources) and not any(
        rank < USER_RANK for rank in resolved.ranks
    ):
        logger.warning(
            "Could not read [update] config; disabling auto-update until it is readable"
        )
        return False
    return bool(resolved.value)


def set_auto_update(enabled: bool) -> None:
    """Persist the auto-update preference to `config.toml`.

    Writes `[update].auto_update` so the setting survives across sessions.

    Args:
        enabled: Whether auto-update should be enabled.

    Raises:
        OSError: If the user config cannot be updated atomically.
    """
    from deepagents_code.configuration.writer import update_user_config

    def mutate(data: dict[str, Any]) -> bool:
        section = data.get("update")
        if not isinstance(section, dict):
            section = {}
            data["update"] = section
        if section.get("auto_update") is enabled:
            return False
        section["auto_update"] = enabled
        return True

    result = update_user_config(mutate, config_path=DEFAULT_CONFIG_PATH)
    if not result.ok:
        raise OSError(result.error or f"could not update {DEFAULT_CONFIG_PATH}")


def is_auto_update_explicitly_set() -> bool:
    """Return whether an explicit auto-update preference is in force.

    `True` when managed policy decides the value, when
    `DEEPAGENTS_CODE_AUTO_UPDATE` holds a recognized boolean, or when
    `[update].auto_update` is present in `config.toml`. Distinguishes a
    deliberate opt-in/out from the implicit opt-out default.

    Managed policy counts: it is the most explicit preference there is, and
    omitting it made `should_announce_auto_update_default` tell the user that
    the implicit default was in force on a machine where an administrator had
    set the value.
    """
    from deepagents_code.configuration.resolver import (
        ENVIRONMENT_RANK,
        MANAGED_RANK,
        USER_RANK,
    )
    from deepagents_code.configuration.types import Found, Invalid

    sources, _, resolved = _resolve_update_setting("update.auto_update")
    managed = resolved.tier_health[MANAGED_RANK]
    if not sources.managed.status.usable or isinstance(managed, (Found, Invalid)):
        return True
    return any(rank in resolved.ranks for rank in (ENVIRONMENT_RANK, USER_RANK))


def should_announce_auto_update_default() -> bool:
    """Return whether to show the one-time auto-update default migration notice.

    `True` when no explicit env/config preference is set (so auto-update is on
    only *implicitly*, via the opt-out default) and the notice has not been
    acknowledged yet. This does not itself verify that auto-update is enabled;
    callers must gate on `is_auto_update_enabled` first (e.g. an editable
    install has no explicit preference but never auto-updates).
    """
    if is_auto_update_explicitly_set():
        return False
    return not _read_update_state().get("auto_update_default_acknowledged", False)


def mark_auto_update_default_acknowledged() -> bool:
    """Record that the one-time auto-update default migration notice was shown.

    Returns:
        `True` if the acknowledgement was persisted. `False` means the state
            write failed, so the notice will fire again on the next launch;
            callers should surface that rather than letting the repeat
            look like a bug.
    """
    return _write_update_state({"auto_update_default_acknowledged": True})


def _note_install_baseline() -> None:
    """Pre-acknowledge the auto-update default notice for a fresh install.

    The migration notice (`should_announce_auto_update_default`) is intended to
    warn users who ran dcode *before* auto-update became the opt-out default; a
    brand-new install never experienced the old behavior, so the notice is
    meaningless to it. Call this on the first launch ever (see
    `should_show_whats_new`) so the notice never leaks into a new install — the
    notice itself fires pre-TUI in `_run_startup_auto_update`.

    Writes nothing when the user already set an explicit preference.
    """
    if is_auto_update_explicitly_set():
        return
    if not mark_auto_update_default_acknowledged():
        # Fail-soft: the same unwritable state dir also drops the adjacent
        # `seen_version` write, so the install stays "first run ever" and the
        # stamp is retried next launch. Log the operation for context — the
        # generic write warning in `_write_update_state` can't say which write
        # failed when both fire back-to-back.
        logger.debug(
            "Could not stamp install baseline; the auto-update default notice "
            "will be re-evaluated on the next launch",
        )


# ---------------------------------------------------------------------------
# "What's new" tracking
# ---------------------------------------------------------------------------


def get_seen_version() -> str | None:
    """Return the last version the user saw the "what's new" banner for."""
    value = _read_update_state().get("seen_version")
    return value if isinstance(value, str) else None


def mark_version_seen(version: str) -> None:
    """Record that the user has seen the "what's new" banner for *version*."""
    _write_update_state({"seen_version": version, "seen_at": time.time()})


def should_show_whats_new() -> bool:
    """Return `True` if this is the first launch on a newer version."""
    seen = get_seen_version()
    if seen is None:
        # First run ever — mark current as seen, don't show banner. This is the
        # canonical fresh-install signal, so also pre-acknowledge the
        # auto-update default migration notice (which only applies to users who
        # predate the opt-out default) before it can fire on a later launch.
        _note_install_baseline()
        mark_version_seen(__version__)
        return False
    try:
        return _parse_version(__version__) > _parse_version(seen)
    except InvalidVersion:
        logger.debug("Failed to compare versions for what's-new check", exc_info=True)
        return False
