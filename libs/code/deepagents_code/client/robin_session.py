"""Remember a Robin sign-in between launches.

Sessions are kept in `robin.json` in dcode's state directory, readable only by
its owner, apart from model-provider credentials. Each is filed under the
dashboard API that issued it and is only ever read back for that same URL, so a
session is never sent to another deployment.

The file also names the deployment last chatted with, so a later launch does
not have to be told again. That is an address, not a secret.

A session value must never be logged or put in an error message.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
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
    from deepagents_code.model_config import DEFAULT_STATE_DIR

    return DEFAULT_STATE_DIR / "robin.json"


def _live() -> dict[str, dict[str, object]]:
    """Read the sessions that have not expired; an unreadable file holds none.

    Returns:
        Each session and when it expires, by the dashboard API that issued it.
    """
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except OSError, ValueError:
        return {}
    known = data.get("version") == _VERSION if isinstance(data, dict) else False
    sessions = data.get("sessions") if known else None
    return {
        api: entry
        for api, entry in (sessions.items() if isinstance(sessions, dict) else ())
        if isinstance(entry, dict)
        and isinstance(entry.get("session"), str)
        and isinstance(expires := entry.get("expires_at"), int | float)
        and expires - _MARGIN > time()
    }


def _recent() -> str | None:
    """Read the deployment last chatted with; an unreadable file names none.

    Returns:
        The deployment's origin, or `None`.
    """
    try:
        data = json.loads(path().read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    known = data.get("version") == _VERSION if isinstance(data, dict) else False
    origin = data.get("recent") if known else None
    return origin if isinstance(origin, str) and origin else None


def _write(sessions: dict[str, dict[str, object]], recent: str | None) -> None:
    """Replace the file in one step, never leaving it readable by others.

    Args:
        sessions: Every session to keep.
        recent: The deployment last chatted with, if any.
    """
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        target.parent.chmod(stat.S_IRWXU)
    content: dict[str, object] = {"version": _VERSION, "sessions": sessions}
    if recent:
        content["recent"] = recent
    # `mkstemp` creates the file readable and writable by its owner only.
    descriptor, name = tempfile.mkstemp(
        dir=target.parent, prefix="robin.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(content, file)
        Path(name).replace(target)
    except BaseException:
        with contextlib.suppress(OSError):
            Path(name).unlink()
        raise


def recent() -> str | None:
    """Look up the deployment last chatted with.

    Returns:
        Its origin, or `None` when no chat has started from this machine.
    """
    return _recent()


def remember_recent(origin: str) -> None:
    """Keep the deployment a chat just started with, for later launches.

    An `OSError` from writing the file is left to the caller.

    Args:
        origin: The deployment's origin.
    """
    if _recent() != origin:
        _write(_live(), origin)


def remembered(api: str) -> str | None:
    """Look up the session a deployment issued, if it has not expired.

    Args:
        api: The deployment's dashboard API URL.

    Returns:
        The session, or `None` when there is none to reuse.
    """
    session = _live().get(api, {}).get("session")
    return session if isinstance(session, str) and session else None


def remember(api: str, session: str, lifetime: float) -> None:
    """Keep a session for later launches, dropping any that have expired.

    An `OSError` from writing the file is left to the caller.

    Args:
        api: The dashboard API URL that issued the session.
        session: The session value.
        lifetime: Seconds the deployment says the session lasts.
    """
    entry: dict[str, object] = {"session": session, "expires_at": time() + lifetime}
    _write({**_live(), api: entry}, _recent())


def forget(api: str) -> None:
    """Drop the session a deployment issued; a no-op when there is none.

    An `OSError` from rewriting the file is left to the caller.

    Args:
        api: The deployment's dashboard API URL.
    """
    if not path().exists():
        return
    sessions = _live()
    sessions.pop(api, None)
    _write(sessions, _recent())
