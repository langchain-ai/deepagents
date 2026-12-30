"""Sign in to a Robin deployment and reach its dashboard API."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import re
import secrets
import sys
import webbrowser
from functools import cached_property
from http.cookiejar import CookieJar, DefaultCookiePolicy
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import httpx

from deepagents_code.client.hosted_agent import HostedError
from deepagents_code.integrations.langsmith_sign_in import LangSmithSignInError

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator

    from langgraph_sdk.client import LangGraphClient

_HELD = 30.0
"""Seconds a LangSmith credential is reused before it is asked for again.

The LangSmith SDK renews a session a minute before it expires, so a value held
for less than that is never sent expired.
"""


_LISTED: dict[str, str | list[str]] = {
    "owned": "true",
    "resolved": "false",
    "scope": "interactive",
    "exclude_source": ["slack", "schedule"],
    "sort_by": "updated_at",
    "limit": "50",
}
"""What a list of threads is asked for with: the filters Robin's own app starts with."""

_ANSWER = httpx.Timeout(15.0)
"""How long Robin has to answer a question that is not a run's stream.

The client the app is given waits minutes between a run's events, which is
right for a stream and far too long for a rename or a thread list: the app
waits on some of those with its keys held.
"""

_OPTIONS_HELD = 600.0
"""Seconds an answer about a deployment's models is reused.

The models change with a release of Robin or a change of its settings, not
while a person looks through them, and `/model`, `/effort` and the context
meter all ask.
"""


class RobinError(HostedError):
    """A user-facing error from the Robin client."""


class SignInLostError(httpx.RequestError):
    """The person's sign-in could not be renewed, so a request was not sent.

    A request error, so whatever already copes with a dropped connection copes
    with this too.
    """


_DASHBOARD_API = "/dashboard/api"
_AUTHORITY = re.compile(r"(?:[a-z0-9._-]+|\[[a-f0-9:.]+\])(?::[0-9]+)?")
_PREFIX_SEGMENT = re.compile(r"[A-Za-z0-9._~-]+")


def backend_url(backend: str) -> str:
    """Validate and canonicalize a Robin HTTPS URL with an optional plain path prefix.

    Args:
        backend: Deployment URL as supplied by the user.

    Returns:
        The deployment URL without a trailing slash or default port.

    Raises:
        RobinError: The URL is not a valid Robin deployment address.
    """
    msg = "Pass a trusted Robin HTTPS URL, optionally with a plain path prefix."
    if any(c.isspace() or not c.isprintable() for c in backend) or any(
        c in backend for c in "\\?#%"
    ):
        raise RobinError(msg)
    try:
        parts = urlsplit(backend)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or "@" in parts.netloc
            or parts.port == 0
        ):
            raise RobinError(msg)
        netloc = httpx.URL(f"https://{parts.netloc}").netloc.decode("ascii")
    except (ValueError, httpx.InvalidURL) as exc:
        raise RobinError(msg) from exc
    if not _AUTHORITY.fullmatch(netloc):
        raise RobinError(msg)
    prefix = parts.path.removesuffix("/")
    if prefix and any(
        segment in {".", ".."} or not _PREFIX_SEGMENT.fullmatch(segment)
        for segment in prefix[1:].split("/")
    ):
        raise RobinError(msg)
    return f"https://{netloc}{prefix}"


def dashboard_api(backend: str) -> str:
    """Return the dashboard API URL for a validated Robin deployment address."""
    return f"{backend_url(backend)}{_DASHBOARD_API}"


def backend_from_api(api: str) -> str:
    """Return the deployment URL from its canonical dashboard API URL."""
    return api.rstrip("/").removesuffix(_DASHBOARD_API)


def http_origin(url: httpx.URL | str) -> str:
    """Return only the scheme and authority for the HTTP `Origin` header."""
    parsed = httpx.URL(url)
    return f"{parsed.scheme}://{parsed.netloc.decode('ascii')}"


def shown_backend(backend: str) -> str:
    """Format a deployment address for a trust prompt.

    Returns:
        The ASCII authority and path, without the HTTPS scheme.
    """
    return backend_url(backend).removeprefix("https://")


def no_cookies() -> CookieJar:
    """Return a cookie jar that keeps nothing a deployment sets.

    Robin prefers a session cookie to any other credential. A client that
    sends a LangSmith sign-in, or a session it holds itself, must not also
    pick up a cookie along the way: it would quietly take over, and outlive
    what the person signed in with.

    Returns:
        A jar for an HTTP client's `cookies`.
    """
    return CookieJar(DefaultCookiePolicy(allowed_domains=[]))


def shown_host(url: str) -> str:
    """Return a URL's host as it is looked up, so look-alike letters show.

    Args:
        url: The URL.

    Returns:
        The host, in ASCII.
    """
    return httpx.URL(url).raw_host.decode("ascii")


def _https_url(value: object) -> str | None:
    """Return `value` when it is a printable HTTPS URL with a host, tidied."""
    if not isinstance(value, str) or not value.isprintable():
        return None
    if any(character.isspace() for character in value):
        # A browser would tidy the space away, and so would the lookup of the
        # host, but not everything that shows the URL to the person.
        return None
    try:
        parts = urlsplit(value)
    except ValueError:
        # Not an address at all, such as one with half a bracketed host.
        return None
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        return None
    return value.rstrip("/")


def langsmith_issuer(http: httpx.Client, *, reachable: bool = False) -> str | None:
    """Ask a deployment which LangSmith its people sign in with.

    The deployment answers this before any sign-in. One that names a LangSmith
    accepts a LangSmith browser sign-in as its credential.

    Args:
        http: Client pointed at the trusted Robin dashboard API.
        reachable: Require valid Robin deployment information. A sign-in in the
            terminal finds out soon enough; a caller about to leave what it is
            doing for this deployment wants to know first.

    Returns:
        That LangSmith's API URL, or `None` when the deployment names none and
            people sign in through the deployment itself.

    Raises:
        RobinError: `reachable` is set and the deployment did not answer as Robin.
    """
    try:
        response = http.get("desktop/environments")
    except httpx.HTTPError as exc:
        if reachable:
            msg = f"Could not reach Robin at {http.base_url.host}."
            raise RobinError(msg) from exc
        return None
    return environment_from(response, required=reachable)[0]


def issuer_from(response: httpx.Response) -> str | None:
    """Return the LangSmith issuer from Robin's public deployment information."""
    return environment_from(response)[0]


def environment_from(
    response: httpx.Response, *, required: bool = False
) -> tuple[str | None, str | None]:
    """Return `(issuer, pages_url)` from Robin's deployment information.

    Raises:
        RobinError: `required` is set and the response is not Robin discovery.
    """
    msg = "That URL did not return Robin deployment information."
    try:
        payload = response.raise_for_status().json()
    except (httpx.HTTPError, ValueError) as exc:
        if required:
            raise RobinError(msg) from exc
        return None, None
    if not isinstance(payload, dict):
        if required:
            raise RobinError(msg)
        return None, None
    named = payload.get("langsmith_sign_in")
    issuer = _https_url(named.get("issuer")) if isinstance(named, dict) else None
    if required and (
        "langsmith_sign_in" not in payload or (named is not None and issuer is None)
    ):
        raise RobinError(msg)
    pages = _https_url(payload.get("dashboard_link_base_url"))
    return issuer, pages


class SignInAuth(httpx.Auth):
    """Send a LangSmith browser sign-in with every request, kept fresh.

    The credential is asked for again as it ages, and once more when the
    deployment turns a request away, in case another program renewed the
    sign-in in the meantime.
    """

    def __init__(self, authorization: Callable[[], str]) -> None:
        """Take the source of the credential.

        Args:
            authorization: Returns the `Authorization` header value to send, or
                raises `LangSmithSignInError` when the sign-in cannot be
                renewed. May block, so it runs off the event loop.
        """
        self._authorization = authorization
        self._value = ""
        self._asked = 0.0

    def _current(self, request: httpx.Request, *, again: bool = False) -> str:
        if again or not self._value or monotonic() - self._asked > _HELD:
            try:
                self._value = self._authorization()
            except LangSmithSignInError as exc:
                raise SignInLostError(str(exc), request=request) from exc
            self._asked = monotonic()
        return self._value

    def sync_auth_flow(
        self, request: httpx.Request
    ) -> Generator[httpx.Request, httpx.Response]:
        """Authorize a request, asking for the credential again on a refusal.

        Yields:
            The request to send.
        """
        request.headers["Authorization"] = self._current(request)
        response = yield request
        if response.status_code == httpx.codes.UNAUTHORIZED:
            request.headers["Authorization"] = self._current(request, again=True)
            yield request

    async def async_auth_flow(
        self, request: httpx.Request
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        """Authorize a request, asking for the credential again on a refusal.

        Yields:
            The request to send.
        """
        # Asked off the event loop only when there is something to ask: a
        # credential still fresh is sent as it is held.
        fresh = self._value and monotonic() - self._asked <= _HELD
        request.headers["Authorization"] = (
            self._value if fresh else await asyncio.to_thread(self._current, request)
        )
        response = yield request
        if response.status_code == httpx.codes.UNAUTHORIZED:
            request.headers["Authorization"] = await asyncio.to_thread(
                self._current, request, again=True
            )
            yield request


def _browser_code(api: str, challenge: str) -> str:
    code = ""

    class Callback(BaseHTTPRequestHandler):
        timeout = 2

        def do_GET(self) -> None:
            nonlocal code
            path = urlsplit(self.path)
            candidates = parse_qs(path.query).get("code", [])
            if path.path != "/callback" or len(candidates) != 1:
                self.send_error(404)
                return
            code = candidates[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(b"Return to dcode to finish signing in.")

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002, PLR6301 - stdlib override
            del format, args

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        query = urlencode(
            {
                "desktop": "1",
                "desktop_handoff": challenge,
                "desktop_port": server.server_port,
            }
        )
        url = f"{api}/auth/langsmith/login?{query}"
        sys.stdout.write(f"Sign in to Robin via LangSmith: {url}\n")
        sys.stdout.flush()
        webbrowser.open(url)
        deadline = monotonic() + 180
        while not code and (remaining := deadline - monotonic()) > 0:
            server.timeout = remaining
            server.handle_request()
    if not code:
        msg = "Robin sign-in timed out before the browser returned."
        raise RobinError(msg)
    return code


def sign_in(http: httpx.Client) -> tuple[str, float | None]:
    """Exchange a browser handoff code for a Robin session.

    Args:
        http: Client pointed at the trusted Robin dashboard API.

    Returns:
        The Robin session value, and the seconds the deployment says it lasts
            when it says.

    Raises:
        RobinError: The exchange did not return a session.
    """
    verifier = secrets.token_urlsafe(32)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
        .decode()
        .rstrip("=")
    )
    code = _browser_code(str(http.base_url).rstrip("/"), challenge)
    response = http.post(
        "auth/desktop/exchange", json={"code": code, "verifier": verifier}
    )
    response.raise_for_status()
    payload = response.json()
    session = payload.get("session") if isinstance(payload, dict) else None
    if not isinstance(session, str) or not session:
        msg = "Robin didn't return a session after sign-in."
        raise RobinError(msg)
    lifetime = payload.get("expires_in")
    lasts = isinstance(lifetime, int | float) and not isinstance(lifetime, bool)
    return session, float(lifetime) if lasts and lifetime > 0 else None


def message_text(content: object) -> str:
    """Extract displayable text from a Robin message.

    Args:
        content: A string or LangChain content blocks.

    Returns:
        Text only, without reasoning or tool data.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "".join(
        text
        for block in content
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(text := block.get("text"), str)
    )


_INPUT_MESSAGE = re.compile(r"<input-message\b(?P<attributes>[^>]*)>(?P<body>[^<]*)<")
"""A saved message's envelope: its attributes, then the text before any child element.

Robin escapes `<`, `>` and `&` in both, so neither can hold a raw `<` or `>`.
"""


def person_text(text: str) -> str | None:
    """Recover what a person typed from a human message saved in a Robin thread.

    Robin saves a person's message inside an `<input-message kind="human">`
    envelope, and saves what it tells the model about the run (who is asking,
    the sandbox, the task) as human messages too, in `<dynamic-context>`.
    Only the first is something the person said.

    Args:
        text: The text of a saved human message.

    Returns:
        The person's words, or `None` for a message Robin wrote for the model.
    """
    stripped = text.strip()
    if stripped.startswith("<dynamic-context"):
        return None
    envelope = _INPUT_MESSAGE.match(stripped)
    if envelope is None:
        return text
    if 'kind="human"' not in envelope["attributes"]:
        return None
    return html.unescape(envelope["body"]).strip() or None


class RobinClient:
    """Create, read, and stream Robin threads without dcode workspace binding."""

    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        pages: tuple[str | None] | None = None,
    ) -> None:
        """Use an authenticated HTTP client for Robin's dashboard API."""
        self._http = http
        self._pages: tuple[str | None] | None = pages
        """Where the deployment said its pages live, once it has answered."""
        self._options: tuple[float, dict[str, object]] | None = None

    @cached_property
    def sdk(self) -> LangGraphClient:
        """Load the run protocol only when resuming or sending a message."""
        from langgraph_sdk.client import LangGraphClient

        # HTTPX appends SDK paths (even with a leading slash) to its base URL.
        return LangGraphClient(self._http)

    async def ensure_sdk(self) -> LangGraphClient:
        """Return `sdk`, offloading the cold `langgraph_sdk` import off-loop."""
        if "sdk" in self.__dict__:
            return self.sdk
        return await asyncio.to_thread(lambda: self.sdk)

    @property
    def host(self) -> str:
        """Host name of the deployment this client talks to, as it is looked up.

        In ASCII, so a name written with look-alike letters from another
        alphabet shows as the `xn--` name it really is.
        """
        return self._http.base_url.raw_host.decode("ascii")

    async def pages_url(self) -> str | None:
        """Ask the deployment where its web pages live.

        A deployment's pages are often not at its API's origin: Robin mounted in
        LangSmith serves them under a LangSmith workspace, and the API's own
        origin then serves no page a thread link could open.

        Asked once: where a deployment serves its pages does not change while
        the app runs, and every link to a thread is built on the answer.

        Returns:
            The base URL of the deployment's pages, or `None` when it names none.
        """
        if self._pages is not None:
            return self._pages[0]
        try:
            response = await self._http.get("desktop/environments", timeout=_ANSWER)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError, ValueError:
            return None
        base = (
            payload.get("dashboard_link_base_url")
            if isinstance(payload, dict)
            else None
        )
        # Only an answer is kept. A deployment out of reach is asked again.
        self._pages = (_https_url(base),)
        return self._pages[0]

    async def thread_summary(self, thread: str) -> dict[str, object]:
        """Read what Robin lists about a thread: its repository, model and more.

        Args:
            thread: A Robin thread ID.

        Returns:
            The thread's summary, or nothing when Robin did not answer with one.
        """
        try:
            response = await self._http.get(f"threads/{thread}", timeout=_ANSWER)
            response.raise_for_status()
            summary = response.json()
        except httpx.HTTPError, ValueError:
            return {}
        return summary if isinstance(summary, dict) else {}

    async def threads(self) -> list[dict[str, object]]:
        """Read the person's latest threads, as Robin's own app lists them.

        Robin does the choosing, with the filters its own app's list starts
        with: the person's own threads, still open, started by a person and
        not from Slack or on a schedule. Asking for its latest threads of any
        kind and choosing here would leave little to show somebody whose
        latest are mostly the other kinds.

        Returns:
            A summary of each thread, newest first.

        Raises:
            RobinError: Robin could not be reached, or did not answer with a
                list.
        """
        try:
            response = await self._http.get(
                "threads/page", params=_LISTED, timeout=_ANSWER
            )
            response.raise_for_status()
            page = response.json()
        except httpx.HTTPStatusError as exc:
            msg = f"could not list your threads (HTTP {exc.response.status_code})."
            raise RobinError(msg) from exc
        except SignInLostError as exc:
            raise RobinError(str(exc)) from exc
        except (httpx.HTTPError, ValueError) as exc:
            msg = "could not be reached to list your threads."
            raise RobinError(msg) from exc
        listed = page.get("items") if isinstance(page, dict) else None
        if not isinstance(listed, list):
            msg = "did not answer with a list of threads."
            raise RobinError(msg)
        return [summary for summary in listed if isinstance(summary, dict)]

    async def options(self) -> dict[str, object]:
        """Read what the deployment lets a person choose for a thread.

        An answer is kept for `_OPTIONS_HELD` seconds, so that looking at the
        models a second time does not wait on Robin.

        Returns:
            Robin's options: the models it offers, whether a person may pick
                one, and what it runs with by default.

        Raises:
            RobinError: Robin could not be reached, or did not answer with its
                options.
        """
        held = self._options
        if held is not None and monotonic() - held[0] <= _OPTIONS_HELD:
            return held[1]
        try:
            response = await self._http.get("options", timeout=_ANSWER)
            response.raise_for_status()
            options = response.json()
        except httpx.HTTPStatusError as exc:
            msg = f"could not list its models (HTTP {exc.response.status_code})."
            raise RobinError(msg) from exc
        except SignInLostError as exc:
            raise RobinError(str(exc)) from exc
        except (httpx.HTTPError, ValueError) as exc:
            msg = "could not be reached to list its models."
            raise RobinError(msg) from exc
        if not isinstance(options, dict):
            msg = "did not answer with its models."
            raise RobinError(msg)
        self._options = (monotonic(), options)
        return options

    async def rename_thread(self, thread: str, title: str) -> None:
        """Give a thread another title, as Robin's own app does.

        Args:
            thread: A Robin thread ID.
            title: The thread's new title.

        Raises:
            RobinError: Robin could not be reached, or did not take the title.
        """
        try:
            response = await self._http.patch(
                f"threads/{thread}", json={"title": title}, timeout=_ANSWER
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            msg = f"could not rename the thread (HTTP {exc.response.status_code})."
            raise RobinError(msg) from exc
        except SignInLostError as exc:
            raise RobinError(str(exc)) from exc
        except httpx.HTTPError as exc:
            msg = "could not be reached to rename the thread."
            raise RobinError(msg) from exc

    async def stop_thread(self, thread: str) -> None:
        """Stop what Robin is doing in a thread, as its own stop button does.

        Robin interrupts every run under way in the thread, leaves a follow-up
        somebody else queued, and marks the thread stopped, so a run that was
        still starting ends as well.

        Args:
            thread: A Robin thread ID.

        Raises:
            httpx.HTTPError: Robin could not be reached, or did not take the
                request.
        """  # noqa: DOC502 - raised by the request this waits for
        response = await self._http.post(f"threads/{thread}/cancel", timeout=_ANSWER)
        response.raise_for_status()

    async def terminal(self, thread: str) -> object:
        """Ask for a ticket to the terminal of a thread's sandbox.

        Args:
            thread: A Robin thread ID.

        Returns:
            Robin's answer: where the terminal is and a short-lived ticket to
                it, which is a credential and must not be shown or logged.

        Raises:
            RobinError: Robin could not be reached, or has no sandbox ready
                for the thread.
        """
        try:
            response = await self._http.post(
                f"threads/{thread}/terminal/connect", timeout=_ANSWER
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status == httpx.codes.NOT_FOUND:
                msg = (
                    "has no sandbox ready for this thread yet. Send a message "
                    "first, or wait for the one it is starting."
                )
            else:
                msg = f"would not open a terminal for this thread (HTTP {status})."
            raise RobinError(msg) from exc
        except SignInLostError as exc:
            raise RobinError(str(exc)) from exc
        except (httpx.HTTPError, ValueError) as exc:
            msg = "could not be reached to open a terminal."
            raise RobinError(msg) from exc

    @property
    def origin(self) -> str:
        """The deployment's origin, as a browser on its own app would send it."""
        return http_origin(self._http.base_url)

    async def thread_url(self, thread: str) -> str:
        """Build the link that opens a thread in the deployment's web app.

        Args:
            thread: A Robin thread ID.

        Returns:
            The thread's page, under the pages the deployment names or, when it
                names none, under the deployment URL.
        """
        pages = await self.pages_url() or backend_from_api(str(self._http.base_url))
        return f"{pages}/agents/{thread}"

    async def create_thread(self, prompt: str, repo: str | None) -> str:
        """Create a private thread without running the first prompt.

        Args:
            prompt: First message, used to seed the thread title.
            repo: Optional GitHub repository in `owner/repo` form.

        Returns:
            The server-assigned thread ID.

        Raises:
            RobinError: The deployment did not return a valid thread ID.
        """
        response = await self._http.post(
            "threads",
            json={
                "prompt": prompt,
                "repo": repo,
                "start": False,
                "visibility": "private",
            },
            timeout=_ANSWER,
        )
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as exc:
            # A proxy's page in place of Robin's answer, for one.
            msg = "Robin did not return a thread ID."
            raise RobinError(msg) from exc
        thread_id = payload.get("thread_id") if isinstance(payload, dict) else None
        if not isinstance(thread_id, str):
            msg = "Robin did not return a thread ID."
            raise RobinError(msg)
        try:
            return str(UUID(thread_id))
        except ValueError as exc:
            msg = "Robin returned an invalid thread ID."
            raise RobinError(msg) from exc
