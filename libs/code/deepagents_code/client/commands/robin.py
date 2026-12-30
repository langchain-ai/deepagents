"""Entry point for the Robin terminal frontend."""

from __future__ import annotations

import asyncio
import contextlib
import shlex
import sys
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from typing import TYPE_CHECKING
from uuid import UUID

import httpx

from deepagents_code._robin_feature import HOW_TO_TURN_ON, robin_enabled
from deepagents_code.client import robin_session
from deepagents_code.client.robin import (
    RobinClient,
    RobinError,
    SignInAuth,
    SignInLostError,
    backend_from_api,
    backend_url,
    dashboard_api,
    environment_from,
    http_origin,
    langsmith_issuer,
    no_cookies,
    shown_backend,
    shown_host,
    sign_in,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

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
    return {"Origin": http_origin(api)}


def _as_cookie(session: str) -> dict[str, str]:
    return {"Cookie": f"{_COOKIE}={session}"}


def _at_a_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _agrees_to_share(api: str, issuer: str) -> bool:
    """Ask the person whether a deployment may have their LangSmith sign-in.

    Args:
        api: The deployment's dashboard API URL.
        issuer: API URL of the LangSmith the deployment names.

    Returns:
        Whether they said yes.

    Raises:
        RobinError: Nobody is at a terminal to ask.
    """
    deployment = shown_backend(backend_from_api(api))
    if not _at_a_terminal():
        msg = (
            f"{deployment} asks for your LangSmith sign-in, and nobody is here to "
            "agree to that. Run this once in a terminal."
        )
        raise RobinError(msg)
    sys.stdout.write(
        f"Robin at {deployment} asks for your LangSmith sign-in "
        f"({shown_host(issuer)}).\n"
        "With it, that deployment can act as you across LangSmith, not only in "
        "Robin.\nOnly share it with a deployment you trust.\n"
    )
    try:
        answer = input(f"Share your LangSmith sign-in with {deployment}? [y/N] ")
    except EOFError, KeyboardInterrupt:
        sys.stdout.write("\n")
        return False
    return answer.strip().lower() in {"y", "yes"}


def _check_may_share(api: str, issuer: str) -> None:
    """Make sure the person agreed to give a deployment their LangSmith sign-in.

    A deployment names its LangSmith before anyone signs in, so its answer alone
    must not be what sends it a credential that works across LangSmith. The
    person is asked the first time, and the answer is remembered.

    Args:
        api: The deployment's dashboard API URL.
        issuer: API URL of the LangSmith the deployment names.

    Raises:
        RobinError: The person did not agree.
    """
    if robin_session.shares_langsmith(api, issuer):
        return
    if not _agrees_to_share(api, issuer):
        deployment = shown_backend(backend_from_api(api))
        msg = f"your LangSmith sign-in was not shared with {deployment}."
        raise RobinError(msg)
    try:
        robin_session.share_langsmith(api, issuer)
    except OSError as exc:
        sys.stderr.write(f"Robin: could not remember that answer ({exc}).\n")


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
        f"this Robin signs in with LangSmith at {shown_host(issuer)}, but you are "
        f"signed in to {shown_host(elsewhere.api_url)}. Sign in there under "
        "another LangSmith profile, then try again: "
        f"LANGSMITH_PROFILE=robin {invoked_name()} auth login --base-url "
        f"{shlex.quote(issuer)}"
    )
    raise RobinError(msg)


async def _langsmith_session(issuer: str) -> LangSmithSession:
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
        return await langsmith_sign_in.sign_in(api_url=issuer)
    except langsmith_sign_in.LangSmithSignInError as exc:
        raise RobinError(str(exc)) from exc


def check_langsmith_access(http: httpx.Client, session: LangSmithSession) -> httpx.Auth:
    """Sign in to a deployment with the person's LangSmith sign-in.

    Only call this for a deployment the person agreed to share that sign-in
    with: the first request here sends it.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        session: The person's sign-in with the LangSmith the deployment names.

    Returns:
        What authorizes later requests.
    """
    with _access_auth(session) as auth:
        response = http.get("me", auth=auth)
    _require_access(response, session)
    return auth


@contextlib.contextmanager
def _access_auth(session: LangSmithSession) -> Iterator[SignInAuth]:
    """Give both the TUI handoff and CLI the same recovery advice on expiry.

    Yields:
        The sign-in to check with Robin.

    Raises:
        RobinError: The sign-in could not be renewed.
    """
    from deepagents_code.integrations import langsmith_bearer

    try:
        yield SignInAuth(partial(langsmith_bearer.authorization, session))
    except SignInLostError as exc:
        msg = f"{exc} {_sign_in_again(session)}"
        raise RobinError(msg) from exc


def _require_access(response: httpx.Response, session: LangSmithSession) -> None:
    """Explain why Robin refused a sign-in.

    Raises:
        RobinError: The account is not signed in or is not allowed access.
    """
    if response.status_code == httpx.codes.UNAUTHORIZED:
        msg = (
            f"Robin no longer accepts your LangSmith sign-in. {_sign_in_again(session)}"
        )
        raise RobinError(msg)
    if response.status_code == httpx.codes.FORBIDDEN:
        msg = (
            f"your LangSmith account at {shown_host(session.api_url)} is not allowed "
            f"to use this Robin deployment.{_reason(response)}"
        )
        raise RobinError(msg)
    response.raise_for_status()


def _sign_in_again(session: LangSmithSession) -> str:
    """Return how to renew a LangSmith sign-in, in the profile that holds it."""
    from deepagents_code._invocation import invoked_name
    from deepagents_code.integrations import langsmith_sign_in

    active = langsmith_sign_in.get_session()
    profile = (
        ""
        if active is not None and active.profile == session.profile
        else f"LANGSMITH_PROFILE={shlex.quote(session.profile)} "
    )
    api_url = shlex.quote(session.api_url)
    command = f"{profile}{invoked_name()} auth login --base-url {api_url}"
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


class _RediscoverError(Exception):
    """A refusal may mean the deployment changed issuer or sign-in mode."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response


async def _check_cached_access(
    http: httpx.AsyncClient, backend: str, session: LangSmithSession
) -> None:
    """Check the remembered sign-in without ever prompting inside Textual.

    Raises:
        _RediscoverError: The deployment no longer accepts the sign-in.
    """
    with _access_auth(session) as auth:
        response = await http.get("me", auth=auth)
    if response.status_code in {httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN}:
        raise _RediscoverError(response)
    response.raise_for_status()
    http.auth = auth
    _ready(http, backend)
    with contextlib.suppress(OSError):
        robin_session.forget(dashboard_api(backend))


def _ready(http: httpx.AsyncClient, backend: str) -> None:
    """Remember only verified deployments and allow long reads for chat streams."""
    with contextlib.suppress(OSError):
        robin_session.remember_recent(backend)
    http.timeout = httpx.Timeout(15, read=300)


def _authenticate(
    runner: asyncio.Runner,
    http: httpx.AsyncClient,
    api: str,
    cached_issuer: str | None,
    cached_session: LangSmithSession | None,
    cached_refusal: httpx.Response | None,
) -> tuple[str | None] | None:
    """Discover the sign-in method and prompt outside the TUI if needed.

    Returns:
        `(pages_url,)` when `desktop/environments` was fetched, else `None`.
    """
    pages: tuple[str | None] | None = None
    try:
        env_response = runner.run(http.get("desktop/environments"))
        issuer, pages_url = environment_from(env_response)
        if env_response.is_success:
            pages = (pages_url,)
    except httpx.HTTPError:
        issuer = None
    if issuer is None:
        http.cookies = {_COOKIE: _session(runner, http, api)}
        return pages
    if (
        cached_refusal is not None
        and cached_session is not None
        and issuer == cached_issuer
    ):
        _require_access(cached_refusal, cached_session)
    _check_may_share(api, issuer)
    session = runner.run(_langsmith_session(issuer))
    with _access_auth(session) as auth:
        response = runner.run(http.get("me", auth=auth))
    _require_access(response, session)
    http.auth = auth
    # The LangSmith sign-in replaces a session remembered before it existed.
    with contextlib.suppress(OSError):
        robin_session.forget(api)
    return pages


def _session(runner: asyncio.Runner, http: httpx.AsyncClient, api: str) -> str:
    """Reuse the remembered sign-in when Robin still accepts it, else sign in.

    Args:
        runner: Runs requests on the same loop as the chat.
        http: Client pointed at the trusted Robin dashboard API.
        api: Robin's dashboard API base URL.

    Returns:
        A session Robin accepts.
    """
    session = robin_session.remembered(api)
    if session is not None:
        response = runner.run(http.get("me", headers=_as_cookie(session)))
        if response.is_success:
            return session
        if response.status_code not in {401, 403}:
            response.raise_for_status()
    with _browser_client(api) as browser:
        session, lifetime = sign_in(browser)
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
        shared = robin_session.stop_sharing_langsmith(api)
    except OSError as exc:
        msg = f"could not remove the remembered sign-in ({exc})."
        raise RobinError(msg) from exc
    if session is None:
        return _nothing_to_sign_out_of(http, shared=shared)
    try:
        http.post("auth/logout", headers=_as_cookie(session)).raise_for_status()
    except httpx.HTTPError:
        return "Forgot the Robin sign-in here, but Robin could not be told to end it."
    return "Signed out of Robin."


def _nothing_to_sign_out_of(http: httpx.Client, *, shared: bool) -> str:
    """Return where the sign-in lives when the deployment remembers none.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        shared: Whether this deployment had the LangSmith sign-in until now.
    """
    if not shared and langsmith_issuer(http) is None:
        return "No Robin sign-in is remembered for this deployment."
    from deepagents_code._invocation import invoked_name

    if shared:
        return (
            "Stopped sharing your LangSmith sign-in with this deployment. Sign "
            f"out of LangSmith itself with `{invoked_name()} auth logout`."
        )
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

    setup: tuple[str, ...] = ()
    """Setup of the session on this machine the person came from."""


async def _chat(
    chat: _Chat,
    http: httpx.AsyncClient,
    *,
    pages: tuple[str | None] | None = None,
    connection: asyncio.Task[None] | None = None,
) -> tuple[str, ...] | None:
    """Open dcode's app on a Robin thread, then say where the thread lives.

    Args:
        chat: What to open.
        http: The client shared with sign-in.
        connection: Pending check of a remembered sign-in.
        pages: Cached `(pages_url,)` from startup discovery, if fetched.

    Returns:
        Arguments to start dcode with next when the person asked to move to
            another session, else `None`.

    Raises:
        RobinError: The app stopped with an error.
    """
    from uuid_utils import uuid7

    from deepagents_code._invocation import invoked_name
    from deepagents_code.app import TextualAppError, run_textual_app
    from deepagents_code.client.robin_agent import RobinAgent
    from deepagents_code.client.robin_switch import leave_arguments

    client = RobinClient(http, pages=pages)
    agent = RobinAgent(
        client,
        thread=chat.thread,
        repo=chat.repo,
        leave_arguments=leave_arguments(chat.return_to, chat.setup),
    )
    agent.pending_connection = connection
    try:
        result = await run_textual_app(
            agent=agent,
            thread_id=chat.thread or str(uuid7()),
            resume_thread=chat.thread,
            title="Robin",
        )
    except TextualAppError as exc:
        raise RobinError(str(exc)) from exc
    if connection is not None:
        if not connection.done():
            return result.relaunch
        connection.result()
    started = agent.service_thread(result.thread_id)
    if started is not None:
        sys.stdout.write(
            f"Robin thread: {await client.thread_url(started)}\n"
            f"Resume with: {invoked_name()} robin {chat.backend} "
            f"--thread {started}\n"
        )
    return result.relaunch


def _known_backend(backend: str | None) -> str:
    """Return the deployment to chat with: the one named, else the last used.

    With neither, a person at a terminal is asked for it, so a first launch
    does not have to be typed twice.

    Raises:
        RobinError: None was named, none is remembered, and nobody said.
    """
    from deepagents_code._invocation import invoked_name

    address = backend or robin_session.recent() or _asked_where()
    if address is None:
        msg = (
            "pass your Robin deployment's URL once, and it is remembered: "
            f"{invoked_name()} robin https://<your Robin deployment>"
        )
        raise RobinError(msg)
    return backend_url(address)


def _asked_where() -> str | None:
    """Ask a person at a terminal where their Robin is.

    Returns:
        The URL they typed, with `https://` added if no scheme was given, or
            `None` when nobody is there to ask or they typed nothing. It is
            checked like one passed on the command line, and only remembered
            once a chat has started with it.
    """
    if not _at_a_terminal():
        return None
    sys.stdout.write(
        "dcode does not know where your Robin is yet. It is asked once, and "
        "remembered.\n"
    )
    try:
        answer = input("Robin HTTPS deployment URL (optional path prefix): ").strip()
    except EOFError, KeyboardInterrupt:
        sys.stdout.write("\n")
        return None
    if not answer:
        return None
    return answer if "://" in answer else f"https://{answer}"


def _browser_client(api: str) -> httpx.Client:
    """Return a synchronous client for the browser exchange or sign-out."""
    return httpx.Client(
        base_url=api,
        headers=_same_origin(api),
        cookies=no_cookies(),
        follow_redirects=False,
        timeout=15,
    )


def _preload_ui() -> None:
    """Import the TUI and Robin agent adapter while sign-in runs."""
    import_module("deepagents_code.app")
    import deepagents_code.client.robin_agent  # noqa: F401


def _not_connected(request: httpx.Request) -> httpx.Request:
    """Reject any early request that lacks the explicit auth used for `/me`.

    Raises:
        httpx.RequestError: The app has not yet verified access.
    """
    msg = "Still connecting to Robin."
    raise httpx.RequestError(msg, request=request)


async def _open_cached(
    chat: _Chat, http: httpx.AsyncClient, session: LangSmithSession
) -> tuple[str, ...] | None:
    """Overlap the access check with imports and typing.

    Returns:
        Relaunch arguments if the person switched sessions.
    """
    http.auth = _not_connected
    connection = asyncio.create_task(_check_cached_access(http, chat.backend, session))
    try:
        await asyncio.to_thread(_preload_ui)
        if connection.done():
            await connection
            return await _chat(chat, http)
        return await _chat(chat, http, connection=connection)
    finally:
        # Quit can arrive before /me answers. Stop it before closing the pool.
        connection.cancel()
        await asyncio.gather(connection, return_exceptions=True)


def _open(
    chat: _Chat, runner: asyncio.Runner, http: httpx.AsyncClient, api: str
) -> tuple[str, ...] | None:
    """Try remembered access first, returning the terminal before any consent prompt.

    Returns:
        Relaunch arguments if the person switched sessions.
    """
    from concurrent.futures import ThreadPoolExecutor

    from deepagents_code.integrations import langsmith_sign_in

    issuer = robin_session.shared_issuer(api)
    session = langsmith_sign_in.find_session(issuer) if issuer is not None else None
    refusal = None
    if session is not None:
        try:
            return runner.run(_open_cached(chat, http, session))
        except _RediscoverError as exc:
            # Discovery needs the default pass-through auth, not _not_connected.
            http.auth = httpx.Auth()
            refusal = exc.response
    with ThreadPoolExecutor(max_workers=1) as pool:
        app = pool.submit(_preload_ui)
        pages = _authenticate(runner, http, api, issuer, session, refusal)
        app.result()
    _ready(http, chat.backend)
    return runner.run(_chat(chat, http, pages=pages))


def _start(chat: _Chat, *, sign_out: bool) -> tuple[str, ...] | None:
    """Sign in to a deployment and run the chat, or sign out of it.

    Returns:
        Arguments to start dcode with next, when the person asked to move on.
    """
    api = dashboard_api(chat.backend)
    if sign_out:
        with _browser_client(api) as browser:
            sys.stdout.write(_sign_out(browser, api) + "\n")
        return None

    # Runner handles the first Ctrl+C by cancelling the running task. Keep
    # input() and the browser wait between runs so Ctrl+C interrupts them
    # immediately, but use one loop for the connection from discovery to chat.
    with asyncio.Runner() as runner:
        http = httpx.AsyncClient(
            base_url=api,
            headers=_same_origin(api),
            cookies=no_cookies(),
            follow_redirects=False,
            timeout=15,
        )
        try:
            return _open(chat, runner, http, api)
        finally:
            runner.run(http.aclose())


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
    return_with: str | None = None,
) -> int:
    """Sign in using LangSmith and launch a Robin chat.

    A deployment that names its LangSmith takes the LangSmith sign-in dcode
    already has, so there is no separate Robin sign-in. Any other issues a
    session of its own, remembered until it expires.

    Args:
        backend: Trusted Robin HTTPS deployment URL. `None` uses the one last
            chatted with.
        thread: Existing thread ID, if resuming.
        repo: GitHub repository, if starting a new thread with a checkout.
        sign_out: End the remembered sign-in instead of starting a chat.
        return_to: Thread on this machine to reopen when the person asks to go
            back, when the chat was started from one.
        return_with: Setup of the session on this machine the chat was started
            from, as `/robin` passed it along.

    Returns:
        The command exit status. `1` without starting anything when Robin has
            not been turned on.
    """
    from deepagents_code.client.robin_switch import carried

    if not sign_out and not robin_enabled():
        # Signing out stays possible: it only forgets what an earlier chat left.
        sys.stderr.write(HOW_TO_TURN_ON + "\n")
        return 1
    try:
        thread = str(UUID(thread)) if thread is not None else None
        chat = _Chat(
            _known_backend(backend), thread, repo, return_to, carried(return_with)
        )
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
