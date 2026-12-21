"""Move a dcode session into a Robin thread, and back.

The app does not change agents in place: too much of it assumes the server it
started with. Instead one session ends and the next starts in the same
terminal, by starting dcode again with other arguments. This module works out
those arguments, and checks before leaving that the next session can start, so
nobody is dropped out of dcode by a sign-in that fails.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from deepagents_code.client import robin_session
from deepagents_code.client.robin import RobinError, dashboard_api, langsmith_issuer

if TYPE_CHECKING:
    from pathlib import Path

_USAGE = "usage: /robin [owner/repo | thread | deployment URL]"

_UNKNOWN = (
    "dcode does not know where your Robin is yet. Tell it once with "
    "/robin https://<your Robin deployment>, and it is remembered."
)

_REPOSITORY = re.compile(r"[\w.-]+/[\w.-]+")
"""A GitHub repository in `owner/repo` form."""


@dataclass(frozen=True)
class Target:
    """The Robin thread a session is about to move to."""

    origin: str
    """Origin of the Robin deployment."""

    thread: str | None = None
    """Existing thread to open. `None` starts a new one."""

    repo: str | None = None
    """GitHub repository, as `owner/repo`, a new thread checks out."""


def target(argument: str, cwd: str | Path) -> Target:
    """Work out what `/robin` was asked for.

    With nothing after it, the command starts a thread on the repository the
    session is in, with the deployment used last. It also takes a deployment's
    URL (remembered from then on), an existing thread's ID or page, or another
    repository.

    Args:
        argument: What was typed after the command.
        cwd: Directory the session works in.

    Returns:
        Where to go.

    Raises:
        RobinError: The argument makes no sense, or no deployment is known yet.
    """
    words = argument.split()
    if len(words) > 1:
        raise RobinError(_USAGE)
    word = words[0] if words else ""
    if _is_origin(word):
        dashboard_api(word)
        return Target(word.rstrip("/"), repo=_repository(cwd))
    origin = robin_session.recent()
    if origin is None:
        raise RobinError(_UNKNOWN)
    if not word:
        return Target(origin, repo=_repository(cwd))
    if thread := _thread(word):
        return Target(origin, thread=thread)
    if _REPOSITORY.fullmatch(word):
        return Target(origin, repo=word)
    raise RobinError(_USAGE)


def _is_origin(word: str) -> bool:
    """Return whether `word` is a URL with no path, as a deployment's is."""
    parts = urlsplit(word)
    return bool(parts.scheme and parts.netloc) and parts.path in {"", "/"}


def _thread(word: str) -> str | None:
    """Return the thread ID `word` names, bare or at the end of a thread's page."""
    last = urlsplit(word).path.rstrip("/").rpartition("/")[2]
    try:
        return str(UUID(last))
    except ValueError:
        return None


def _repository(cwd: str | Path) -> str | None:
    """Return the GitHub repository checked out in `cwd`, as `owner/repo`."""
    from deepagents_code._git import parse_repository_metadata, resolve_git_remote_url

    metadata = parse_repository_metadata(resolve_git_remote_url(cwd))
    if metadata is None or metadata.provider != "github":
        return None
    return metadata.name


def sign_in_needed(origin: str) -> str | None:
    """Check that a chat with a deployment can start, before leaving for it.

    Makes network requests; call it off the event loop.

    Args:
        origin: Origin of the Robin deployment.

    Returns:
        The API URL of the LangSmith to sign in to first, or `None` when
            nothing stands in the way. That includes a deployment with a
            sign-in of its own, which it asks for in the browser as the chat
            starts.

    Raises:
        RobinError: The deployment cannot be reached, or does not accept the
            person's LangSmith sign-in.
    """
    from deepagents_code.client.commands import robin as command

    api = dashboard_api(origin)
    try:
        with httpx.Client(
            base_url=api,
            headers={"Origin": origin},
            follow_redirects=False,
            timeout=15,
        ) as http:
            issuer = langsmith_issuer(http, reachable=True)
            if issuer is None:
                return None
            session = command.find_langsmith_session(issuer)
            if session is None:
                return issuer
            command.check_langsmith_access(http, session)
    except httpx.HTTPError as exc:
        msg = f"Could not reach Robin at {urlsplit(origin).hostname}."
        raise RobinError(msg) from exc
    return None


def arguments(target: Target, *, return_to: str | None) -> tuple[str, ...]:
    """Build the dcode arguments that open a Robin thread.

    Args:
        target: Where to go.
        return_to: Thread on this machine to come back to, if there is one.

    Returns:
        Arguments for a new dcode process.
    """
    opened: tuple[str, ...] = ()
    if target.thread is not None:
        opened = ("--thread", target.thread)
    elif target.repo is not None:
        opened = ("--repo", target.repo)
    back = ("--return-to", return_to) if return_to is not None else ()
    return ("robin", target.origin, *opened, *back)


def leave_arguments(return_to: str | None) -> tuple[str, ...]:
    """Build the dcode arguments that go back to a session on this machine.

    Args:
        return_to: Thread to reopen. `None` starts a new session.

    Returns:
        Arguments for a new dcode process.
    """
    return ("-r", return_to) if return_to is not None else ()
