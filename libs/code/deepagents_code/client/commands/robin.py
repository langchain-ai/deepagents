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


def _langsmith_session(issuer: str) -> LangSmithSession:
    """Find the LangSmith sign-in a deployment trusts, signing in when needed.

    Args:
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        A sign-in with that LangSmith.

    Raises:
        RobinError: The person is signed in to a different LangSmith, which a
            new sign-in would replace, or the sign-in did not finish.
    """
    from deepagents_code._invocation import invoked_name
    from deepagents_code.integrations import langsmith_sign_in

    session = langsmith_sign_in.find_session(issuer)
    if session is not None:
        return session
    elsewhere = langsmith_sign_in.get_session()
    if elsewhere is not None:
        msg = (
            f"this Robin signs in with LangSmith at {_host(issuer)}, but you are "
            f"signed in to {_host(elsewhere.api_url)}. Sign in there under "
            "another LangSmith profile, then try again: "
            f"LANGSMITH_PROFILE=robin {invoked_name()} auth login --base-url {issuer}"
        )
        raise RobinError(msg)
    sys.stdout.write("Robin uses your LangSmith sign-in.\n")
    try:
        return asyncio.run(langsmith_sign_in.sign_in(api_url=issuer))
    except langsmith_sign_in.LangSmithSignInError as exc:
        raise RobinError(str(exc)) from exc


def _langsmith_auth(http: httpx.Client, issuer: str) -> httpx.Auth:
    """Sign in to a deployment with the person's LangSmith sign-in.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        What authorizes later requests.

    Raises:
        RobinError: The sign-in has ended, or the deployment does not accept
            this LangSmith account.
    """
    from deepagents_code.integrations import langsmith_bearer
    from deepagents_code.integrations.langsmith_sign_in import LangSmithSignInError

    session = _langsmith_session(issuer)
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
            f"your LangSmith account at {_host(issuer)} is not allowed to use "
            f"this Robin deployment.{_reason(response)}"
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
    auth = _langsmith_auth(http, issuer)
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


async def _chat(
    api: str,
    backend: str,
    credentials: _Credentials,
    thread: str | None,
    repo: str | None,
) -> None:
    """Open dcode's app on a Robin thread, then say where the thread lives.

    Args:
        api: Robin's dashboard API base URL.
        backend: The deployment origin the person passed.
        credentials: What authorizes requests to Robin.
        thread: Existing thread ID, if resuming.
        repo: GitHub repository for a new thread.

    Raises:
        RobinError: The app stopped with an error.
    """
    from deepagents_code._invocation import invoked_name
    from deepagents_code.app import TextualAppError, run_textual_app
    from deepagents_code.client.robin_agent import RobinAgent
    from deepagents_code.sessions import generate_thread_id

    async with httpx.AsyncClient(
        base_url=api,
        auth=credentials.auth,
        cookies=_cookies(credentials),
        headers=_same_origin(api),
        timeout=httpx.Timeout(15, read=300),
        follow_redirects=False,
    ) as http:
        client = RobinClient(http)
        agent = RobinAgent(client, thread=thread, repo=repo)
        try:
            result = await run_textual_app(
                agent=agent,
                thread_id=thread or generate_thread_id(),
                resume_thread=thread,
                title="Robin",
            )
        except TextualAppError as exc:
            raise RobinError(str(exc)) from exc
        started = agent.robin_thread(result.thread_id)
        if started is not None:
            sys.stdout.write(
                f"Robin thread: {await client.thread_url(started)}\n"
                f"Resume with: {invoked_name()} robin {backend} --thread {started}\n"
            )


def run_robin_command(
    backend: str, *, thread: str | None, repo: str | None, sign_out: bool = False
) -> int:
    """Sign in using LangSmith and launch a Robin chat.

    A deployment that names its LangSmith takes the LangSmith sign-in dcode
    already has, so there is no separate Robin sign-in. Any other issues a
    session of its own, remembered until it expires.

    Args:
        backend: Trusted Robin deployment origin.
        thread: Existing thread ID, if resuming.
        repo: GitHub repository, if starting a new thread with a checkout.
        sign_out: End the remembered sign-in instead of starting a chat.

    Returns:
        The command exit status.
    """
    try:
        api = dashboard_api(backend)
        thread = str(UUID(thread)) if thread is not None else None
        with httpx.Client(
            base_url=api,
            headers=_same_origin(api),
            follow_redirects=False,
            timeout=15,
        ) as http:
            if sign_out:
                sys.stdout.write(_sign_out(http, api) + "\n")
                return 0
            credentials = _credentials(http, api)
        asyncio.run(_chat(api, backend, credentials, thread, repo))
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
        return 0
    sys.stderr.write(message + "\n")
    return 1
