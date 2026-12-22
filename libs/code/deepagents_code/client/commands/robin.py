"""Entry point for the Robin terminal frontend."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

import httpx

from deepagents_code.client import robin_session
from deepagents_code.client.robin import (
    RobinClient,
    RobinError,
    SignInAuth,
    SignInLostError,
    dashboard_api,
    langsmith_issuer,
    no_cookies,
    shown_host,
    sign_in,
)

if TYPE_CHECKING:
    from http.cookiejar import CookieJar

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
    host = shown_host(api)
    if not _at_a_terminal():
        msg = (
            f"{host} asks for your LangSmith sign-in, and nobody is here to "
            "agree to that. Run this once in a terminal."
        )
        raise RobinError(msg)
    sys.stdout.write(
        f"Robin at {host} asks for your LangSmith sign-in ({shown_host(issuer)}).\n"
        "With it, that deployment can act as you across LangSmith, not only in "
        "Robin.\nOnly share it with a deployment you trust.\n"
    )
    try:
        answer = input(f"Share your LangSmith sign-in with {host}? [y/N] ")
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
        msg = f"your LangSmith sign-in was not shared with {shown_host(api)}."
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

    Only call this for a deployment the person agreed to share that sign-in
    with: the first request here sends it.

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

    auth = SignInAuth(partial(langsmith_bearer.authorization, session))
    try:
        response = http.get("me", auth=auth)
    except SignInLostError as exc:
        msg = f"{exc} {_sign_in_again(session)}"
        raise RobinError(msg) from exc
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
    the one `dcode auth login` and `/auth` make, once the person has agreed to
    share it with that deployment. Any other issues its own session through the
    browser.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        api: Robin's dashboard API base URL.

    Returns:
        What authorizes later requests.
    """
    issuer = langsmith_issuer(http)
    if issuer is None:
        return _Credentials(session=_session(http, api))
    _check_may_share(api, issuer)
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


def _cookies(credentials: _Credentials) -> dict[str, str] | CookieJar:
    """Return the cookies a chat starts with, and whether it may gain more.

    Robin prefers a session cookie to any other credential. So with a LangSmith
    sign-in the client refuses every cookie: one Robin set along the way would
    quietly take over from the sign-in, and then outlive it.
    """
    if credentials.session is not None:
        return {_COOKIE: credentials.session}
    return no_cookies()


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
            leave_arguments=leave_arguments(chat.return_to, chat.setup),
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

    With neither, a person at a terminal is asked for it, so a first launch
    does not have to be typed twice.

    Raises:
        RobinError: None was named, none is remembered, and nobody said.
    """
    from deepagents_code._invocation import invoked_name

    origin = backend or robin_session.recent() or _asked_where()
    if origin is None:
        msg = (
            "pass your Robin deployment's URL once, and it is remembered: "
            f"{invoked_name()} robin https://<your Robin deployment>"
        )
        raise RobinError(msg)
    return origin.rstrip("/")


def _asked_where() -> str | None:
    """Ask a person at a terminal where their Robin is.

    Returns:
        The URL they typed, with `https://` in front of a bare host name, or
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
        answer = input("Robin deployment URL: ").strip()
    except EOFError, KeyboardInterrupt:
        sys.stdout.write("\n")
        return None
    if not answer:
        return None
    return answer if "://" in answer else f"https://{answer}"


def _start(chat: _Chat, *, sign_out: bool) -> tuple[str, ...] | None:
    """Sign in to a deployment and run the chat, or sign out of it.

    Returns:
        Arguments to start dcode with next, when the person asked to move on.
    """
    api = dashboard_api(chat.backend)
    with httpx.Client(
        base_url=api,
        headers=_same_origin(api),
        # A session is always sent by name, never from what Robin set.
        cookies=no_cookies(),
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


HOW_TO_TURN_ON = (
    "Robin in dcode is experimental and off by default. Turn it on with "
    "DEEPAGENTS_CODE_ROBIN=1, or with `robin = true` under `[features]` in "
    "~/.deepagents/config.toml."
)
"""What to say when Robin is asked for and has not been turned on."""


def robin_enabled() -> bool:
    """Say whether the person turned Robin on.

    Returns:
        `True` when `features.robin` is set, through `DEEPAGENTS_CODE_ROBIN` or
            `[features].robin` in config.toml. A project `.env` cannot set it.
    """
    from deepagents_code.config import _ensure_bootstrap
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.resolver import get_config_resolver

    # `dcode robin` asks before anything else has loaded `~/.deepagents/.env`,
    # where the switch may be set.
    _ensure_bootstrap()
    option = get_option("features.robin")
    return option is not None and bool(get_config_resolver().get(option).value)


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
        backend: Trusted Robin deployment origin. `None` uses the one last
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
