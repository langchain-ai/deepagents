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

import json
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
    backend_url,
    dashboard_api,
    http_origin,
    langsmith_issuer,
    no_cookies,
    shown_backend,
)

if TYPE_CHECKING:
    import argparse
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

_LOCAL_THREAD = re.compile(r"[A-Za-z0-9][\w.-]*")
"""A thread on this machine, as its ID. Never something read as an option."""

_VALUED = {
    "sandbox": "--sandbox",
    "sandbox_id": "--sandbox-id",
    "sandbox_snapshot_name": "--sandbox-snapshot-name",
    "sandbox_setup": "--sandbox-setup",
    "shell_allow_list": "--shell-allow-list",
    "mcp_config": "--mcp-config",
    "interpreter_tools": "--interpreter-tools",
    "allow_fs_tools": "--allow-fs-tools",
}
"""Options with a value that say where a session's work runs and what it may use.

Keyed by where dcode's parser keeps each. Only these come back from Robin with
`/local`: what a session was asked to do (a message, a skill, a thread to
resume) is not to be done twice, and what can be changed from inside a session
(the model, the agent, approvals) is left to the thread that is reopened.
"""

_SWITCHES = {
    "no_tracing": "--no-tracing",
    "no_mcp": "--no-mcp",
    "trust_project_mcp": "--trust-project-mcp",
    "trust_project_hooks": "--trust-project-hooks",
    "trust_project_extensions": "--trust-project-extensions",
}
"""Options without a value that are carried the same way."""

_INTERPRETER = {True: "--interpreter", False: "--no-interpreter"}
"""The interpreter switch, which can be turned on or off."""

_EXTENSION = "--extension"
"""Option that loads one extension, given once for each."""

_NOT_SANDBOXED = "none"
"""What dcode's parser holds for a session that runs on this machine."""

_CARRIED = frozenset(
    {*_VALUED.values(), *_SWITCHES.values(), *_INTERPRETER.values(), _EXTENSION}
)
"""Every option a session's setup may be made of."""

_RETURN_WITH = "--return-with"
"""Hidden `dcode robin` option that holds the setup to come back with."""


class UnknownDeploymentError(RobinError):
    """No Robin deployment was named, and none is remembered.

    Apart from the other things that can stop `/robin`, this one the person
    can settle on the spot, so the app asks them where their Robin is.
    """


def named(typed: str) -> str:
    """Read a deployment's address the way a person types one when asked.

    Args:
        typed: Deployment address, with or without `https://`.

    Returns:
        The deployment's canonical URL.

    Raises:
        RobinError: It is not the HTTPS address of a deployment.
    """  # noqa: DOC502 - raised by `backend_url`
    address = typed.strip()
    return backend_url(address if "://" in address else f"https://{address}")


@dataclass(frozen=True)
class Target:
    """The Robin thread a session is about to move to."""

    origin: str
    """URL of the Robin deployment."""

    thread: str | None = None
    """Existing thread to open. `None` starts a new one."""

    repo: str | None = None
    """GitHub repository, as `owner/repo`, a new thread checks out."""


def target(argument: str, cwd: str | Path, *, origin: str | None = None) -> Target:
    """Work out what `/robin` was asked for.

    With nothing after it, the command starts a thread on the repository the
    session is in, with the deployment used last. It also takes a deployment's
    URL (remembered from then on), an existing thread's ID or page, or another
    repository.

    Args:
        argument: What was typed after the command.
        cwd: Directory the session works in.
        origin: The deployment to use when the argument names none, in place
            of the one used last: the one a person just named when asked.

    Returns:
        Where to go.

    Raises:
        UnknownDeploymentError: No deployment is known yet.
        RobinError: The argument makes no sense.
    """
    words = argument.split()
    if len(words) > 1:
        raise RobinError(_USAGE)
    word = words[0] if words else ""
    thread = _thread(word)
    if thread is None and "://" in word:
        return Target(backend_url(word), repo=_repository(cwd))
    origin = origin or robin_session.recent()
    if word and not thread and not _REPOSITORY.fullmatch(word):
        # Said before asking where Robin is: an answer would not make this
        # mean anything.
        raise RobinError(_USAGE)
    if origin is None:
        # A thread's page is served by the deployment's web app, often on
        # another host, so a link cannot stand in for the deployment's URL.
        raise UnknownDeploymentError(
            _UNKNOWN_FOR_LINK if thread and "/" in word else _UNKNOWN
        )
    origin = backend_url(origin)
    if not word:
        return Target(origin, repo=_repository(cwd))
    if thread:
        return Target(origin, thread=thread)
    return Target(origin, repo=word)


def _thread(word: str) -> str | None:
    """Return the thread ID `word` names, bare or at the end of a thread's page."""
    try:
        parts = urlsplit(word)
        if parts.scheme or parts.netloc or "/" in word:
            parent, _, word = parts.path.rstrip("/").rpartition("/")
            if (
                parts.scheme not in {"", "https"}
                or (parts.scheme == "https" and not parts.hostname)
                or parent.rpartition("/")[2] not in {"agents", "threads"}
            ):
                return None
        return str(UUID(word))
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
        origin: URL of the Robin deployment.

    Yields:
        A client pointed at the deployment's dashboard API.

    Raises:
        RobinError: The deployment cannot be reached.
    """
    api = dashboard_api(origin)
    try:
        with httpx.Client(
            base_url=api,
            headers={"Origin": http_origin(api)},
            cookies=no_cookies(),
            follow_redirects=False,
            timeout=15,
        ) as http:
            yield http
    except httpx.HTTPError as exc:
        msg = f"Could not reach Robin at {shown_backend(origin)}."
        raise RobinError(msg) from exc


def needs(origin: str) -> Needs:
    """Find out what stands between the person and a chat with a deployment.

    Sends the deployment no credential. Makes a network request; call it off
    the event loop. A `RobinError` says the deployment cannot be reached, or
    that the person is signed in to a different LangSmith.

    Args:
        origin: URL of the Robin deployment.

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
        origin: URL of the Robin deployment.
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
        origin: URL of the Robin deployment.
        thread: Existing thread the person asked to open, if any. A thread ID
            or page link can come from another deployment, and that has to be
            found out before this session ends.

    Raises:
        RobinError: The deployment cannot be reached, has not been agreed to,
            does not accept the person's LangSmith sign-in, or has no such
            thread.
    """
    from deepagents_code.client.commands import robin as command
    from deepagents_code.integrations import langsmith_sign_in

    api = dashboard_api(origin)
    with _reaching(origin) as http:
        cached = robin_session.shared_issuer(api)
        cached_session = (
            langsmith_sign_in.find_session(cached) if cached is not None else None
        )
        if cached_session is not None:
            with command._access_auth(cached_session) as auth:
                response = http.get("me", auth=auth)
            if response.is_success:
                if thread is not None:
                    _check_thread(
                        http.get(f"threads/{thread}", auth=auth), origin, thread
                    )
                return
            if response.status_code not in {
                httpx.codes.UNAUTHORIZED,
                httpx.codes.FORBIDDEN,
            }:
                response.raise_for_status()
            issuer = langsmith_issuer(http, reachable=True)
            if issuer == cached:
                command._require_access(response, cached_session)
                return
        else:
            issuer = langsmith_issuer(http, reachable=True)
        if issuer is None:
            return
        if not robin_session.shares_langsmith(api, issuer):
            msg = f"your LangSmith sign-in is not shared with {shown_backend(origin)}."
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
    host = shown_backend(origin)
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


def setup_of(args: argparse.Namespace) -> tuple[str, ...]:
    """Say again, as dcode options, what a session on this machine was set up with.

    Args:
        args: What dcode's parser made of the command line the session was
            started with.

    Returns:
        The options that decide where the session's work runs and what it may
            use, each a single word, for a later session to be started with.
    """
    setup: list[str] = []
    for held, option in _VALUED.items():
        value = getattr(args, held, None)
        if value is None or (held == "sandbox" and value == _NOT_SANDBOXED):
            continue
        setup.append(f"{option}={value}")
    setup.extend(
        option for held, option in _SWITCHES.items() if getattr(args, held, False)
    )
    interpreter = getattr(args, "interpreter", None)
    if interpreter is not None:
        setup.append(_INTERPRETER[bool(interpreter)])
    setup.extend(f"{_EXTENSION}={path}" for path in getattr(args, "extension", ()))
    return tuple(setup)


def carrying(arguments: tuple[str, ...], setup: tuple[str, ...]) -> tuple[str, ...]:
    """Have a move to Robin take along the setup of the session it leaves.

    Args:
        arguments: Arguments for the next dcode process.
        setup: Setup of the session on this machine, from `setup_of`.

    Returns:
        The arguments, holding the setup when they open a Robin thread.
    """
    if not setup or arguments[:1] != ("robin",):
        return arguments
    return (*arguments, _RETURN_WITH, json.dumps(setup))


def carried(text: str | None) -> tuple[str, ...]:
    """Read back the setup a move to Robin took along.

    Args:
        text: What `dcode robin` was given as the setup to come back with.

    Returns:
        The setup. Empty unless every part of it is an option a setup is made
            of, so nothing else can be slipped into the session that follows.
    """
    if text is None:
        return ()
    try:
        setup = json.loads(text)
    except ValueError:
        return ()
    if not isinstance(setup, list):
        return ()
    for word in setup:
        if not isinstance(word, str) or word.partition("=")[0] not in _CARRIED:
            return ()
    return tuple(setup)


def leave_arguments(
    return_to: str | None, setup: tuple[str, ...] = ()
) -> tuple[str, ...]:
    """Build the dcode arguments that go back to a session on this machine.

    Args:
        return_to: Thread to reopen. `None`, or anything that is not a thread
            ID, starts a new session.
        setup: Setup the session on this machine was started with, which the
            one that follows is started with too.

    Returns:
        Arguments for a new dcode process.
    """
    if return_to is None or _LOCAL_THREAD.fullmatch(return_to) is None:
        return setup
    return ("-r", return_to, *setup)
