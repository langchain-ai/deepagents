"""Entry point for the Robin terminal frontend."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from dataclasses import dataclass
from functools import partial
from http.cookiejar import CookieJar, DefaultCookiePolicy
from typing import TYPE_CHECKING
from uuid import UUID

import httpx

from deepagents_code.client import robin_session
from deepagents_code.client.robin import (
    RobinClient,
    RobinError,
    SignInAuth,
    dashboard_api,
    langsmith_issuer,
    sign_in,
)

if TYPE_CHECKING:
    from deepagents_code.integrations.langsmith_sign_in import LangSmithSession

_COOKIE = "osw_session"


def _same_origin(api: str) -> dict[str, str]:
    """Name Robin's own origin, which its CSRF check requires on every write.

    Robin refuses a write that carries no credential header (the sign-in
    exchange) or only the session cookie unless its `Origin` is one Robin
    serves; the `robin` CLI and desktop app send the deployment's own.

    Args:
        api: Robin's dashboard API base URL.

    Returns:
        The headers to send with every request.
    """
    return {"Origin": api.removesuffix("/dashboard/api")}


def _as_cookie(session: str) -> dict[str, str]:
    return {"Cookie": f"{_COOKIE}={session}"}


@dataclass(frozen=True)
class _Credentials:
    """What authorizes requests to a deployment: one of the two, never both."""

    session: str | None = None
    """A session the deployment issued itself, sent as its cookie."""

    auth: httpx.Auth | None = None
    """The person's LangSmith sign-in, sent with each request."""


def _host(url: str) -> str:
    return httpx.URL(url).host


def find_langsmith_session(issuer: str) -> LangSmithSession | None:
    """Find the LangSmith sign-in a deployment trusts.

    Args:
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        A sign-in with that LangSmith, or `None` when the person has yet to
            sign in anywhere.

    Raises:
        RobinError: The person is signed in to a different LangSmith, which a
            new sign-in would replace.
    """
    from deepagents_code._invocation import invoked_name
    from deepagents_code.integrations import langsmith_sign_in

    session = langsmith_sign_in.find_session(issuer)
    if session is not None:
        return session
    elsewhere = langsmith_sign_in.get_session()
    if elsewhere is None:
        return None
    msg = (
        f"this Robin signs in with LangSmith at {_host(issuer)}, but you are "
        f"signed in to {_host(elsewhere.api_url)}. Sign in there under "
        "another LangSmith profile, then try again: "
        f"LANGSMITH_PROFILE=robin {invoked_name()} auth login --base-url {issuer}"
    )
    raise RobinError(msg)


def _langsmith_session(issuer: str) -> LangSmithSession:
    """Find the LangSmith sign-in a deployment trusts, signing in when needed.

    Args:
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        A sign-in with that LangSmith.

    Raises:
        RobinError: The sign-in did not finish.
    """
    from deepagents_code.integrations import langsmith_sign_in

    session = find_langsmith_session(issuer)
    if session is not None:
        return session
    sys.stdout.write("Robin uses your LangSmith sign-in.\n")
    try:
        return asyncio.run(langsmith_sign_in.sign_in(api_url=issuer))
    except langsmith_sign_in.LangSmithSignInError as exc:
        raise RobinError(str(exc)) from exc


def check_langsmith_access(http: httpx.Client, session: LangSmithSession) -> httpx.Auth:
    """Sign in to a deployment with the person's LangSmith sign-in.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        session: The person's sign-in with the LangSmith the deployment names.

    Returns:
        What authorizes later requests.

    Raises:
        RobinError: The sign-in has ended, or the deployment does not accept
            this LangSmith account.
    """
    from deepagents_code.integrations import langsmith_bearer
    from deepagents_code.integrations.langsmith_sign_in import LangSmithSignInError

    auth = SignInAuth(partial(langsmith_bearer.authorization, session))
    try:
        response = http.get("me", auth=auth)
    except LangSmithSignInError as exc:
        msg = f"{exc} {_sign_in_again(session)}"
        raise RobinError(msg) from exc
    if response.status_code == httpx.codes.UNAUTHORIZED:
        msg = (
            f"Robin no longer accepts your LangSmith sign-in. {_sign_in_again(session)}"
        )
        raise RobinError(msg)
    if response.status_code == httpx.codes.FORBIDDEN:
        msg = (
            f"your LangSmith account at {_host(session.api_url)} is not allowed "
            f"to use this Robin deployment.{_reason(response)}"
        )
        raise RobinError(msg)
    response.raise_for_status()
    return auth


def _sign_in_again(session: LangSmithSession) -> str:
    """Return how to renew a LangSmith sign-in, in the profile that holds it."""
    from deepagents_code._invocation import invoked_name
    from deepagents_code.integrations import langsmith_sign_in

    active = langsmith_sign_in.get_session()
    profile = (
        ""
        if active is not None and active.profile == session.profile
        else f"LANGSMITH_PROFILE={session.profile} "
    )
    command = f"{profile}{invoked_name()} auth login --base-url {session.api_url}"
    return f"Run: {command}"


def _reason(response: httpx.Response) -> str:
    """Return the reason a deployment gave for a refusal, when it gave one."""
    try:
        detail = response.json().get("detail")
    except ValueError, AttributeError:
        return ""
    if not isinstance(detail, str) or not detail.isprintable():
        return ""
    return f" It says: {detail[:200]}"


def _credentials(http: httpx.Client, api: str) -> _Credentials:
    """Work out how to sign in to a deployment, and do it.

    A deployment that names its LangSmith takes the person's LangSmith sign-in,
    the one `dcode auth login` and `/auth` make. Any other issues its own
    session through the browser.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        api: Robin's dashboard API base URL.

    Returns:
        What authorizes later requests.
    """
    issuer = langsmith_issuer(http)
    if issuer is None:
        return _Credentials(session=_session(http, api))
    auth = check_langsmith_access(http, _langsmith_session(issuer))
    # The LangSmith sign-in replaces a session remembered before it existed.
    with contextlib.suppress(OSError):
        robin_session.forget(api)
    return _Credentials(auth=auth)


def _session(http: httpx.Client, api: str) -> str:
    """Reuse the remembered sign-in when Robin still accepts it, else sign in.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        api: Robin's dashboard API base URL.

    Returns:
        A session Robin accepts.
    """
    session = robin_session.remembered(api)
    if session is not None:
        response = http.get("me", headers=_as_cookie(session))
        if response.is_success:
            return session
        if response.status_code not in {401, 403}:
            response.raise_for_status()
    session, lifetime = sign_in(http)
    try:
        if lifetime is None:
            robin_session.forget(api)
        else:
            robin_session.remember(api, session, lifetime)
    except OSError as exc:
        sys.stderr.write(f"Robin: could not remember this sign-in ({exc}).\n")
    return session


def _sign_out(http: httpx.Client, api: str) -> str:
    """End the remembered sign-in, in Robin and on this machine.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        api: Robin's dashboard API base URL.

    Returns:
        What happened, to tell the person.

    Raises:
        RobinError: The remembered sign-in could not be removed.
    """
    session = robin_session.remembered(api)
    try:
        robin_session.forget(api)
    except OSError as exc:
        msg = f"could not remove the remembered sign-in ({exc})."
        raise RobinError(msg) from exc
    if session is None:
        return _nothing_to_sign_out_of(http)
    try:
        http.post("auth/logout", headers=_as_cookie(session)).raise_for_status()
    except httpx.HTTPError:
        return "Forgot the Robin sign-in here, but Robin could not be told to end it."
    return "Signed out of Robin."


def _cookies(credentials: _Credentials) -> dict[str, str] | CookieJar:
    """Return the cookies a chat starts with, and whether it may gain more.

    Robin prefers a session cookie to any other credential. So with a LangSmith
    sign-in the client refuses every cookie: one Robin set along the way would
    quietly take over from the sign-in, and then outlive it.
    """
    if credentials.session is not None:
        return {_COOKIE: credentials.session}
    return CookieJar(DefaultCookiePolicy(allowed_domains=[]))


def _nothing_to_sign_out_of(http: httpx.Client) -> str:
    """Return where the sign-in lives when the deployment remembers none."""
    if langsmith_issuer(http) is None:
        return "No Robin sign-in is remembered for this deployment."
    from deepagents_code._invocation import invoked_name

    return (
        "This Robin uses your LangSmith sign-in. Sign out of LangSmith with "
        f"`{invoked_name()} auth logout`."
    )


@dataclass(frozen=True)
class _Chat:
    """What a chat opens, and where it leads back to."""

    backend: str
    """The deployment origin."""

    thread: str | None
    """Existing thread ID, if resuming."""

    repo: str | None
    """GitHub repository for a new thread."""

    return_to: str | None
    """Thread on this machine the person came from, if they came from one."""


async def _chat(chat: _Chat, credentials: _Credentials) -> tuple[str, ...] | None:
    """Open dcode's app on a Robin thread, then say where the thread lives.

    Args:
        chat: What to open.
        credentials: What authorizes requests to Robin.

    Returns:
        Arguments to start dcode with next when the person asked to move to
            another session, else `None`.

    Raises:
        RobinError: The app stopped with an error.
    """
    from deepagents_code._invocation import invoked_name
    from deepagents_code.app import TextualAppError, run_textual_app
    from deepagents_code.client.robin_agent import RobinAgent
    from deepagents_code.client.robin_switch import leave_arguments
    from deepagents_code.sessions import generate_thread_id

    api = dashboard_api(chat.backend)
    async with httpx.AsyncClient(
        base_url=api,
        auth=credentials.auth,
        cookies=_cookies(credentials),
        headers=_same_origin(api),
        timeout=httpx.Timeout(15, read=300),
        follow_redirects=False,
    ) as http:
        client = RobinClient(http)
        agent = RobinAgent(
            client,
            thread=chat.thread,
            repo=chat.repo,
            leave_arguments=leave_arguments(chat.return_to),
        )
        try:
            result = await run_textual_app(
                agent=agent,
                thread_id=chat.thread or generate_thread_id(),
                resume_thread=chat.thread,
                title="Robin",
            )
        except TextualAppError as exc:
            raise RobinError(str(exc)) from exc
        started = agent.robin_thread(result.thread_id)
        if started is not None:
            sys.stdout.write(
                f"Robin thread: {await client.thread_url(started)}\n"
                f"Resume with: {invoked_name()} robin {chat.backend} "
                f"--thread {started}\n"
            )
        return result.relaunch


def _known_backend(backend: str | None) -> str:
    """Return the deployment to chat with: the one named, else the last used.

    Raises:
        RobinError: None was named and none is remembered.
    """
    from deepagents_code._invocation import invoked_name

    origin = backend or robin_session.recent()
    if origin is None:
        msg = (
            "pass your Robin deployment's URL once, and it is remembered: "
            f"{invoked_name()} robin https://<your Robin deployment>"
        )
        raise RobinError(msg)
    return origin.rstrip("/")


def _start(chat: _Chat, *, sign_out: bool) -> tuple[str, ...] | None:
    """Sign in to a deployment and run the chat, or sign out of it.

    Returns:
        Arguments to start dcode with next, when the person asked to move on.
    """
    api = dashboard_api(chat.backend)
    with httpx.Client(
        base_url=api,
        headers=_same_origin(api),
        follow_redirects=False,
        timeout=15,
    ) as http:
        if sign_out:
            sys.stdout.write(_sign_out(http, api) + "\n")
            return None
        credentials = _credentials(http, api)
    with contextlib.suppress(OSError):
        robin_session.remember_recent(chat.backend)
    return asyncio.run(_chat(chat, credentials))


def _relaunch(arguments: tuple[str, ...]) -> int:
    """Start dcode again in this terminal, in place of this process.

    Returns:
        An exit status, only when the process could not be replaced.
    """
    from deepagents_code.main import _restart_current_process

    try:
        _restart_current_process(arguments=arguments)
    except (OSError, RuntimeError) as exc:
        sys.stderr.write(f"Could not start the next session: {exc}\n")
        return 1


def run_robin_command(
    backend: str | None,
    *,
    thread: str | None,
    repo: str | None,
    sign_out: bool = False,
    return_to: str | None = None,
) -> int:
    """Sign in using LangSmith and launch a Robin chat.

    A deployment that names its LangSmith takes the LangSmith sign-in dcode
    already has, so there is no separate Robin sign-in. Any other issues a
    session of its own, remembered until it expires.

    Args:
        backend: Trusted Robin deployment origin. `None` uses the one last
            chatted with.
        thread: Existing thread ID, if resuming.
        repo: GitHub repository, if starting a new thread with a checkout.
        sign_out: End the remembered sign-in instead of starting a chat.
        return_to: Thread on this machine to reopen when the person asks to go
            back, when the chat was started from one.

    Returns:
        The command exit status.
    """
    try:
        thread = str(UUID(thread)) if thread is not None else None
        chat = _Chat(_known_backend(backend), thread, repo, return_to)
        relaunch = _start(chat, sign_out=sign_out)
    except RobinError as exc:
        message = f"Robin: {exc}"
    except httpx.HTTPStatusError as exc:
        message = (
            f"Robin sign-in failed (HTTP {exc.response.status_code}). "
            "Check that the deployment supports LangSmith sign-in."
        )
    except httpx.RequestError, OSError:
        message = "Could not connect to Robin or open the local sign-in listener."
    except ValueError, httpx.InvalidURL:
        message = "Invalid Robin deployment URL, thread ID, or sign-in response."
    else:
        return 0 if relaunch is None else _relaunch(relaunch)
    sys.stderr.write(message + "\n")
    return 1
