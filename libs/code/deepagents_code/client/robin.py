"""Transport for dcode's experimental Robin thin client."""

from __future__ import annotations

import base64
import hashlib
import html
import re
import secrets
import sys
import webbrowser
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import httpx
from langgraph_sdk.client import LangGraphClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langgraph_sdk.schema import StreamPart


class RobinError(RuntimeError):
    """A user-facing error from the Robin client."""


def dashboard_api(backend: str) -> str:
    """Validate an HTTPS Robin origin and build its dashboard API URL.

    Args:
        backend: Robin deployment origin.

    Returns:
        The dashboard API base URL.

    Raises:
        RobinError: The URL is not an HTTPS origin.
    """
    parts = urlsplit(backend)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or any(c.isspace() or not c.isprintable() for c in backend)
        or "\\" in backend
        or parts.username is not None
        or parts.path not in {"", "/"}
        or "?" in backend
        or "#" in backend
    ):
        msg = "Pass the trusted Robin deployment's HTTPS origin, without a path."
        raise RobinError(msg)
    return f"{backend.rstrip('/')}/dashboard/api"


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


def sign_in(http: httpx.Client) -> str:
    """Exchange a browser handoff code for an in-memory Robin session.

    Args:
        http: Client pointed at the trusted Robin dashboard API.

    Returns:
        The Robin session value.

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
    return session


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

    def __init__(self, http: httpx.AsyncClient) -> None:
        """Use an authenticated HTTP client for Robin's dashboard API."""
        self._http = http
        self._sdk = LangGraphClient(http)

    async def pages_url(self) -> str | None:
        """Ask the deployment where its web pages live.

        A deployment's pages are often not at its API's origin: Robin mounted in
        LangSmith serves them under a LangSmith workspace, and the API's own
        origin then serves no page a thread link could open.

        Returns:
            The base URL of the deployment's pages, or `None` when it names none.
        """
        try:
            response = await self._http.get("desktop/environments")
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError, ValueError:
            return None
        base = (
            payload.get("dashboard_link_base_url")
            if isinstance(payload, dict)
            else None
        )
        if not isinstance(base, str):
            return None
        parts = urlsplit(base)
        if parts.scheme != "https" or not parts.hostname or not base.isprintable():
            return None
        return base.rstrip("/")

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
        )
        response.raise_for_status()
        payload = response.json()
        thread_id = payload.get("thread_id") if isinstance(payload, dict) else None
        if not isinstance(thread_id, str):
            msg = "Robin did not return a thread ID."
            raise RobinError(msg)
        try:
            return str(UUID(thread_id))
        except ValueError as exc:
            msg = "Robin returned an invalid thread ID."
            raise RobinError(msg) from exc

    async def history(self, thread_id: str) -> list[tuple[str, str]]:
        """Read the human and assistant transcript for a thread.

        Args:
            thread_id: ID of an existing Robin thread.

        Returns:
            The user-visible text messages in order.
        """
        state = await self._sdk.threads.get_state(thread_id)
        values = state.get("values")
        messages = values.get("messages") if isinstance(values, dict) else None
        if not isinstance(messages, list):
            return []
        transcript: list[tuple[str, str]] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            kind = message.get("type")
            text: str | None = message_text(message.get("content"))
            if kind == "human" and text:
                text = person_text(text)
            if kind in {"human", "ai"} and text:
                transcript.append((kind, text))
        return transcript

    @asynccontextmanager
    async def reply(
        self, thread_id: str, prompt: str
    ) -> AsyncIterator[AsyncIterator[str]]:
        """Start a turn and manage the lifetime of its HTTP stream.

        Args:
            thread_id: The existing Robin thread ID.
            prompt: The user message to send.

        Yields:
            A stream of assistant text chunks.
        """
        events = self._sdk.runs.stream(
            thread_id,
            assistant_id="agent",
            input={"messages": [{"type": "human", "content": prompt}]},
            stream_mode=["messages-tuple", "updates"],
            on_disconnect="continue",
        )
        chunks = _reply_text(events)
        try:
            yield chunks
        finally:
            await chunks.aclose()
            if isinstance(events, AsyncGenerator):
                await events.aclose()


async def _reply_text(events: AsyncIterator[StreamPart]) -> AsyncGenerator[str]:
    # A turn that calls tools speaks in several messages; without a break between
    # them the text before a tool call runs straight into the text after it.
    last_message: object = None
    async for part in events:
        data = part.data
        if part.event == "error" or (
            part.event == "end"
            and isinstance(data, dict)
            and data.get("status") in {"error", "timeout"}
        ):
            msg = "The Robin run failed. Open the thread in Robin for details."
            raise RobinError(msg)
        if (
            part.event == "updates"
            and isinstance(data, dict)
            and data.get("__interrupt__")
        ):
            msg = "Robin is waiting for input. Open the thread in Robin to respond."
            raise RobinError(msg)
        if (
            part.event in {"messages", "messages-tuple"}
            and isinstance(data, list)
            and data
        ):
            chunk = data[0]
            if (
                isinstance(chunk, dict)
                and chunk.get("type")
                in {
                    "ai",
                    "AIMessageChunk",
                }
                and (text := message_text(chunk.get("content")))
            ):
                message = chunk.get("id")
                if last_message is not None and message != last_message:
                    yield "\n\n"
                last_message = message
                yield text
