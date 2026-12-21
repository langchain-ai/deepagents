"""Move a dcode session into a Robin thread, and back.

The app does not change agents in place: too much of it assumes the server it
started with. Instead one session ends and the next starts in the same
terminal, by starting dcode again with other arguments. This module works out
those arguments, and checks before leaving that the next session can start, so
nobody is dropped out of dcode by a sign-in that fails.

A deployment only ever receives the person's LangSmith sign-in after they
agreed to that, here as in `dcode robin`.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlsplit
from uuid import UUID

import httpx

from deepagents_code.client import robin_session
from deepagents_code.client.robin import (
    RobinError,
    dashboard_api,
    langsmith_issuer,
    no_cookies,
    shown_host,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_USAGE = "usage: /robin [owner/repo | thread | deployment URL]"

_UNKNOWN = (
    "dcode does not know where your Robin is yet. Tell it once with "
    "/robin https://<your Robin deployment>, and it is remembered."
)

_UNKNOWN_FOR_LINK = (
    "a thread's page does not say which Robin deployment runs it, and dcode "
    "does not know yours yet. Tell it once with "
    "/robin https://<your Robin deployment>, then open the link again."
)

_REPOSITORY = re.compile(r"\w[\w.-]*/\w[\w.-]*")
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
    thread = _thread(word)
    if origin is None:
        # A thread's page is served by the deployment's web app, often on
        # another host, so a link cannot stand in for the deployment's URL.
        raise RobinError(_UNKNOWN_FOR_LINK if thread and "/" in word else _UNKNOWN)
    if not word:
        return Target(origin, repo=_repository(cwd))
    if thread:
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


@dataclass(frozen=True)
class Needs:
    """What a deployment needs from the person before a chat with it can start."""

    issuer: str | None = None
    """API URL of the LangSmith the deployment signs people in with.

    `None` for a deployment with a sign-in of its own, which it asks for in the
    browser as the chat starts. Nothing else is needed then.
    """

    agreement: bool = False
    """The person has yet to agree to give the deployment their LangSmith sign-in."""

    sign_in: bool = False
    """The person has yet to sign in to that LangSmith."""


@contextmanager
def _reaching(origin: str) -> Iterator[httpx.Client]:
    """Open a client on a deployment, reporting a failure to reach it.

    Args:
        origin: Origin of the Robin deployment.

    Yields:
        A client pointed at the deployment's dashboard API.

    Raises:
        RobinError: The deployment cannot be reached.
    """
    try:
        with httpx.Client(
            base_url=dashboard_api(origin),
            headers={"Origin": origin},
            cookies=no_cookies(),
            follow_redirects=False,
            timeout=15,
        ) as http:
            yield http
    except httpx.HTTPError as exc:
        msg = f"Could not reach Robin at {shown_host(origin)}."
        raise RobinError(msg) from exc


def needs(origin: str) -> Needs:
    """Find out what stands between the person and a chat with a deployment.

    Sends the deployment no credential. Makes a network request; call it off
    the event loop. A `RobinError` says the deployment cannot be reached, or
    that the person is signed in to a different LangSmith.

    Args:
        origin: Origin of the Robin deployment.

    Returns:
        What has to happen first.
    """
    from deepagents_code.client.commands import robin as command

    with _reaching(origin) as http:
        issuer = langsmith_issuer(http, reachable=True)
    if issuer is None:
        return Needs()
    return Needs(
        issuer=issuer,
        agreement=not robin_session.shares_langsmith(dashboard_api(origin), issuer),
        sign_in=command.find_langsmith_session(issuer) is None,
    )


def agree(origin: str, issuer: str) -> None:
    """Record that the person agreed to give a deployment their LangSmith sign-in.

    Args:
        origin: Origin of the Robin deployment.
        issuer: API URL of the LangSmith whose sign-in they agreed to share.

    Raises:
        RobinError: The answer could not be saved.
    """
    try:
        robin_session.share_langsmith(dashboard_api(origin), issuer)
    except OSError as exc:
        msg = f"could not remember that answer ({exc})."
        raise RobinError(msg) from exc


def check_access(origin: str, thread: str | None = None) -> None:
    """Check that a deployment accepts the person, and has the thread they want.

    This sends the LangSmith sign-in, so it refuses a deployment the person has
    not agreed to share it with. Makes network requests; call it off the event
    loop.

    Args:
        origin: Origin of the Robin deployment.
        thread: Existing thread the person asked to open, if any. A thread ID
            or page link can come from another deployment, and that has to be
            found out before this session ends.

    Raises:
        RobinError: The deployment cannot be reached, has not been agreed to,
            does not accept the person's LangSmith sign-in, or has no such
            thread.
    """
    from deepagents_code.client.commands import robin as command

    with _reaching(origin) as http:
        issuer = langsmith_issuer(http, reachable=True)
        if issuer is None:
            return
        if not robin_session.shares_langsmith(dashboard_api(origin), issuer):
            msg = f"your LangSmith sign-in is not shared with {shown_host(origin)}."
            raise RobinError(msg)
        session = command.find_langsmith_session(issuer)
        if session is None:
            msg = "the LangSmith sign-in did not take effect. Try again."
            raise RobinError(msg)
        auth = command.check_langsmith_access(http, session)
        if thread is not None:
            _check_thread(http.get(f"threads/{thread}", auth=auth), origin, thread)


def _check_thread(response: httpx.Response, origin: str, thread: str) -> None:
    """Turn a deployment's answer about a thread into something to tell the person.

    Raises:
        RobinError: The deployment does not have the thread, or will not show it.
    """
    if response.is_success:
        return
    host = shown_host(origin)
    if response.status_code == httpx.codes.NOT_FOUND:
        msg = (
            f"Robin at {host} has no thread {thread}. If it belongs to another "
            "deployment, name that one first: /robin https://<that deployment>"
        )
    elif response.status_code == httpx.codes.FORBIDDEN:
        msg = f"Robin at {host} does not let you open thread {thread}."
    else:
        status = response.status_code
        msg = f"Robin at {host} could not look up the thread (HTTP {status})."
    raise RobinError(msg)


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


def reopened(
    origin: str, thread: str | None, *, repo: str | None, return_to: str | None
) -> tuple[str, ...]:
    """Build the dcode arguments that move a Robin session to another thread.

    Args:
        origin: Origin of the deployment the session is in.
        thread: Thread to open. `None` starts a new one.
        repo: Repository the session was opened for. Only a new thread takes
            it: an existing thread already has its own.
        return_to: Thread on this machine the session came from, which the
            next one still goes back to.

    Returns:
        Arguments for a new dcode process.
    """
    target = Target(origin, thread, repo if thread is None else None)
    return arguments(target, return_to=return_to)


def leave_arguments(return_to: str | None) -> tuple[str, ...]:
    """Build the dcode arguments that go back to a session on this machine.

    Args:
        return_to: Thread to reopen. `None` starts a new session.

    Returns:
        Arguments for a new dcode process.
    """
    return ("-r", return_to) if return_to is not None else ()
