"""Entry point for the Robin terminal frontend."""

from __future__ import annotations

import asyncio
import sys
from uuid import UUID

import httpx

from deepagents_code.client import robin_session
from deepagents_code.client.robin import RobinClient, RobinError, dashboard_api, sign_in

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
        return "No Robin sign-in is remembered for this deployment."
    try:
        http.post("auth/logout", headers=_as_cookie(session)).raise_for_status()
    except httpx.HTTPError:
        return "Forgot the Robin sign-in here, but Robin could not be told to end it."
    return "Signed out of Robin."


async def _chat(
    api: str, backend: str, session: str, thread: str | None, repo: str | None
) -> None:
    """Open dcode's app on a Robin thread, then say where the thread lives.

    Args:
        api: Robin's dashboard API base URL.
        backend: The deployment origin the person passed.
        session: A session Robin accepts.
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
        cookies={_COOKIE: session},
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
            pages = await client.pages_url() or backend.rstrip("/")
            sys.stdout.write(
                f"Robin thread: {pages}/agents/{started}\n"
                f"Resume with: {invoked_name()} robin {backend} --thread {started}\n"
            )


def run_robin_command(
    backend: str, *, thread: str | None, repo: str | None, sign_out: bool = False
) -> int:
    """Sign in using LangSmith and launch a Robin chat.

    The sign-in is remembered for this deployment until it expires, so later
    launches skip the browser.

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
            session = _session(http, api)
        asyncio.run(_chat(api, backend, session, thread, repo))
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
