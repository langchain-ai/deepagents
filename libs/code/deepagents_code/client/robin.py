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
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import UUID

import httpx
from langgraph_sdk.client import LangGraphClient

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langgraph_sdk.schema import StreamPart


class RobinError(RuntimeError):
    """A user-facing error from the Robin client."""


@dataclass(frozen=True, slots=True)
class Asked:
    """Something the person said to Robin."""

    text: str


@dataclass(frozen=True, slots=True)
class Said:
    """Text Robin said, whole or as one streamed piece of a message."""

    message: str | None
    """ID of the message the text belongs to.

    A turn that calls tools speaks in several messages.
    """

    text: str


@dataclass(frozen=True, slots=True)
class ToolCalled:
    """A tool Robin started."""

    call: str
    name: str
    args: dict[str, object]


@dataclass(frozen=True, slots=True)
class ToolReturned:
    """What a tool Robin started gave back."""

    call: str
    output: str
    failed: bool


type Activity = Said | ToolCalled | ToolReturned
"""What Robin does during a turn."""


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

    async def history(self, thread_id: str) -> list[Asked | Activity]:
        """Read what was said and done in a thread.

        Args:
            thread_id: ID of an existing Robin thread.

        Returns:
            The person's messages, Robin's replies and its tool calls, in order.
        """
        state = await self._sdk.threads.get_state(thread_id)
        values = state.get("values")
        messages = values.get("messages") if isinstance(values, dict) else None
        if not isinstance(messages, list):
            return []
        transcript: list[Asked | Activity] = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            text = message_text(message.get("content"))
            if message.get("type") != "human":
                transcript.extend(_saved_activity(message))
            elif text and (said := person_text(text)):
                transcript.append(Asked(said))
        return transcript

    @asynccontextmanager
    async def reply(
        self, thread_id: str, prompt: str
    ) -> AsyncIterator[AsyncIterator[Activity]]:
        """Start a turn and manage the lifetime of its HTTP stream.

        Args:
            thread_id: The existing Robin thread ID.
            prompt: The user message to send.

        Yields:
            A stream of what Robin says and the tools it runs.
        """
        events = self._sdk.runs.stream(
            thread_id,
            assistant_id="agent",
            input={"messages": [{"type": "human", "content": prompt}]},
            stream_mode=["messages-tuple", "updates"],
            on_disconnect="continue",
        )
        activity = _reply_activity(events)
        try:
            yield activity
        finally:
            await activity.aclose()
            if isinstance(events, AsyncGenerator):
                await events.aclose()


def _saved_activity(message: dict) -> Iterator[Activity]:
    """Read a complete assistant or tool message.

    Args:
        message: A message as Robin saves it in a thread.

    Yields:
        The text it holds, then the tool calls it makes or answers.
    """
    kind = message.get("type")
    text = message_text(message.get("content"))
    if kind == "tool" and isinstance(call := message.get("tool_call_id"), str):
        yield ToolReturned(call, text, failed=message.get("status") == "error")
    if kind != "ai":
        return
    if text:
        identifier = message.get("id")
        yield Said(identifier if isinstance(identifier, str) else None, text)
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        if (
            isinstance(call, dict)
            and isinstance(identifier := call.get("id"), str)
            and isinstance(name := call.get("name"), str)
        ):
            args = call.get("args")
            yield ToolCalled(identifier, name, args if isinstance(args, dict) else {})


def _tool_activity(update: dict) -> Iterator[ToolCalled | ToolReturned]:
    """Read the tool calls and results that one step of a run added.

    Text streams piece by piece in `messages` events, but a tool call's
    arguments arrive there as fragments of JSON. The step's own update carries
    the finished call, and later the finished result.

    Args:
        update: An `updates` event, keyed by the step that produced it.

    Yields:
        Each tool call and tool result in the update.
    """
    for step in update.values():
        messages = step.get("messages") if isinstance(step, dict) else None
        for message in messages if isinstance(messages, list) else []:
            if isinstance(message, dict):
                for activity in _saved_activity(message):
                    if not isinstance(activity, Said):
                        yield activity


def _streamed_text(data: object) -> Said | None:
    chunk = data[0] if isinstance(data, list) and data else None
    if (
        isinstance(chunk, dict)
        and chunk.get("type") in {"ai", "AIMessageChunk"}
        and (text := message_text(chunk.get("content")))
    ):
        identifier = chunk.get("id")
        return Said(identifier if isinstance(identifier, str) else None, text)
    return None


async def _reply_activity(
    events: AsyncIterator[StreamPart],
) -> AsyncGenerator[Activity]:
    async for part in events:
        data = part.data
        if part.event == "error" or (
            part.event == "end"
            and isinstance(data, dict)
            and data.get("status") in {"error", "timeout"}
        ):
            msg = "The Robin run failed. Open the thread in Robin for details."
            raise RobinError(msg)
        if part.event == "updates" and isinstance(data, dict):
            if data.get("__interrupt__"):
                msg = "Robin is waiting for input. Open the thread in Robin to respond."
                raise RobinError(msg)
            for activity in _tool_activity(data):
                yield activity
        elif part.event in {"messages", "messages-tuple"} and (
            said := _streamed_text(data)
        ):
            yield said
