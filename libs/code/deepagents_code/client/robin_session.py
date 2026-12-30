"""Remember a Robin sign-in between launches.

Sessions are kept in `robin.json` in dcode's state directory, readable only by
its owner, apart from model-provider credentials. Each is filed under the
dashboard API that issued it and is only ever read back for that same URL, so a
session is never sent to another deployment.

The same file records which deployments the person agreed to give their
LangSmith sign-in to. That sign-in works across LangSmith, not only in Robin,
so no deployment receives it on its own say-so.

The file also names the deployment last chatted with, so a later launch does
not have to be told again. That is an address, not a secret.

A session value must never be logged or put in an error message.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from time import time

_VERSION = 1

_MARGIN = 60
"""Seconds before a session expires at which it is no longer offered."""


def path() -> Path:
    """Locate the file that holds remembered sessions.

    Resolved when called, so tests can redirect dcode's state directory.

    Returns:
        The path, whether or not the file exists.
    """
    if (model_config := sys.modules.get("deepagents_code.model_config")) is not None:
        state_dir = model_config.DEFAULT_STATE_DIR
    else:
        from deepagents_code._paths import PATHS

        state_dir = PATHS.profile.state_dir
    return state_dir / "robin.json"


@dataclass
class _Contents:
    """What the file holds."""

    sessions: dict[str, dict[str, object]] = field(default_factory=dict)
    """Each session and when it expires, by the dashboard API that issued it."""

    shared: dict[str, str] = field(default_factory=dict)
    """The LangSmith each dashboard API may receive the person's sign-in with."""

    recent: str | None = None
    """Canonical URL of the deployment last chatted with."""


def _read() -> _Contents:
    """Read the file, leaving out expired sessions; an unreadable file is empty.

    Returns:
        What the file holds.
    """
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except OSError, ValueError:
        return _Contents()
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        return _Contents()
    sessions, shared = data.get("sessions"), data.get("langsmith")
    recent = data.get("recent")
    return _Contents(
        recent=recent if isinstance(recent, str) and recent else None,
        sessions={
            api: entry
            for api, entry in (sessions.items() if isinstance(sessions, dict) else ())
            if isinstance(entry, dict)
            and isinstance(entry.get("session"), str)
            and isinstance(expires := entry.get("expires_at"), int | float)
            and expires - _MARGIN > time()
        },
        shared={
            api: issuer
            for api, issuer in (shared.items() if isinstance(shared, dict) else ())
            if isinstance(api, str) and isinstance(issuer, str)
        },
    )


def _write(contents: _Contents) -> None:
    """Replace the file in one step, never leaving it readable by others.

    Args:
        contents: Everything to keep.
    """
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        target.parent.chmod(stat.S_IRWXU)
    # `mkstemp` creates the file readable and writable by its owner only.
    descriptor, name = tempfile.mkstemp(
        dir=target.parent, prefix="robin.", suffix=".tmp"
    )
    data = {
        "version": _VERSION,
        "sessions": contents.sessions,
        "langsmith": contents.shared,
        "recent": contents.recent,
    }
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(data, file)
        Path(name).replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(name).unlink()
        raise


def recent() -> str | None:
    """Look up the deployment last chatted with.

    Returns:
        Its URL, or `None` when no chat has started from this machine.
    """
    return _read().recent


def remember_recent(origin: str) -> None:
    """Keep the deployment a chat just started with, for later launches.

    An `OSError` from writing the file is left to the caller.

    Args:
        origin: The canonical deployment URL, including any path prefix.
    """
    contents = _read()
    if contents.recent != origin:
        contents.recent = origin
        _write(contents)


def remembered(api: str) -> str | None:
    """Look up the session a deployment issued, if it has not expired.

    Args:
        api: The deployment's dashboard API URL.

    Returns:
        The session, or `None` when there is none to reuse.
    """
    session = _read().sessions.get(api, {}).get("session")
    return session if isinstance(session, str) and session else None


def remember(api: str, session: str, lifetime: float) -> None:
    """Keep a session for later launches, dropping any that have expired.

    An `OSError` from writing the file is left to the caller.

    Args:
        api: The dashboard API URL that issued the session.
        session: The session value.
        lifetime: Seconds the deployment says the session lasts.
    """
    contents = _read()
    contents.sessions[api] = {"session": session, "expires_at": time() + lifetime}
    _write(contents)


def forget(api: str) -> None:
    """Drop the session a deployment issued; a no-op when there is none.

    An `OSError` from rewriting the file is left to the caller.

    Args:
        api: The deployment's dashboard API URL.
    """
    if not path().exists():
        return
    contents = _read()
    if contents.sessions.pop(api, None) is None:
        return
    _write(contents)


def shared_issuer(api: str) -> str | None:
    """Return the LangSmith issuer the person agreed to share with `api`.

    Args:
        api: The deployment's dashboard API URL.

    Returns:
        The agreed LangSmith API URL, or `None` when none is remembered.
    """
    return _read().shared.get(api)


def shares_langsmith(api: str, issuer: str) -> bool:
    """Tell whether the person agreed to give a deployment their LangSmith sign-in.

    The agreement covers one LangSmith. A deployment that later names another
    has to be agreed to again.

    Args:
        api: The deployment's dashboard API URL.
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        Whether that sign-in may be sent to the deployment.
    """
    return _read().shared.get(api) == issuer


def share_langsmith(api: str, issuer: str) -> None:
    """Record that a deployment may receive the person's LangSmith sign-in.

    An `OSError` from writing the file is left to the caller.

    Args:
        api: The deployment's dashboard API URL.
        issuer: API URL of the LangSmith the deployment names.
    """
    contents = _read()
    contents.shared[api] = issuer
    _write(contents)


def stop_sharing_langsmith(api: str) -> bool:
    """Take back the agreement to give a deployment the LangSmith sign-in.

    An `OSError` from rewriting the file is left to the caller.

    Args:
        api: The deployment's dashboard API URL.

    Returns:
        Whether there was an agreement to take back.
    """
    contents = _read()
    if contents.shared.pop(api, None) is None:
        return False
    _write(contents)
    return True
