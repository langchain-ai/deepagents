"""Run a command in a Robin thread's sandbox, over Robin's own terminal.

Robin's web app has a terminal for each thread. This is the same door: a
ticket asked for over the dashboard API opens a WebSocket that runs one
command where Robin works and sends back what it prints.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import re
from contextlib import suppress
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from deepagents_code.client.robin import RobinError

if TYPE_CHECKING:
    from websockets.asyncio.client import ClientConnection

COMMAND_LIMIT = 4096
"""The longest command Robin's terminal takes, in characters."""


_OPENING = 15.0
"""Seconds Robin has to open the terminal, and then to say it is ready."""

_KEPT = 400_000
"""Characters of a command's output that are kept; the rest is cut off."""

_ESCAPES = re.compile(
    # Strings a terminal acts on rather than shows: titles, clipboard writes,
    # links (OSC), and device control, privacy and application strings.
    r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"
    r"|\x1b[PX^_][^\x1b]*(?:\x1b\\)?"
    # Colour, cursor movement and screen clears (CSI).
    r"|\x1b\[[0-?]*[ -/]*[@-~]"
    # Everything else introduced by an escape, such as a character set.
    r"|\x1b[ -/]*[0-~]?"
)


@dataclass(frozen=True)
class Terminal:
    """Where Robin says a thread's terminal is, and what opens it."""

    url: str
    """The terminal's WebSocket address."""

    protocol: str
    """The WebSocket subprotocol the terminal speaks."""

    ticket: str = field(repr=False)
    """A short-lived ticket for this thread's terminal. Never shown or logged."""


def terminal_from(answer: object) -> Terminal:
    """Read where a thread's terminal is from what Robin answered.

    The address is on the host Robin names, which need not be the one the
    dashboard API is on: Robin serves WebSockets directly, and its API may sit
    behind a proxy that carries only plain HTTP.

    Args:
        answer: The body of Robin's answer to a request for a terminal.

    Returns:
        The terminal to connect to.

    Raises:
        RobinError: Robin did not name a terminal a ticket may be sent to.
    """
    named = answer if isinstance(answer, dict) else {}
    url, protocol, ticket = (named.get(key) for key in ("url", "protocol", "ticket"))
    if (
        isinstance(url, str)
        and _may_carry_a_ticket(url)
        and isinstance(protocol, str)
        and _is_token(protocol)
        and isinstance(ticket, str)
        and _is_token(ticket)
    ):
        return Terminal(url, protocol, ticket)
    msg = "did not say where the thread's terminal is."
    raise RobinError(msg)


def _may_carry_a_ticket(url: str) -> bool:
    """Say whether a terminal address is one to send a ticket and a command to.

    Args:
        url: The address Robin named.

    Returns:
        `True` for an encrypted WebSocket address, and for a plain one on this
            machine, which is how a Robin under development is served.
    """
    if not url.isprintable() or any(character.isspace() for character in url):
        return False
    parts = urlsplit(url)
    if not parts.hostname or parts.username is not None or parts.query:
        return False
    if parts.scheme == "wss":
        return True
    return parts.scheme == "ws" and _is_this_machine(parts.hostname)


def _is_this_machine(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_token(value: str) -> bool:
    """Say whether a value can be offered as a WebSocket subprotocol.

    Args:
        value: The subprotocol, or the ticket sent as one.

    Returns:
        `True` when it is printable ASCII with no separator in it.
    """
    return bool(value) and value.isascii() and not re.search(r"[^!-~]|,", value)


def needs_extra() -> str:
    """Say how to get the WebSocket client the terminal needs.

    Returns:
        A sentence to show the person, after the service's name.
    """
    from deepagents_code._invocation import invoked_name

    return (
        "needs the `robin` extra to run a command in its sandbox. Quit and "
        f"run `{invoked_name()} install robin`."
    )


def takes(command: str) -> str | None:
    """Say why Robin's terminal would not take a command.

    Args:
        command: The command, as typed.

    Returns:
        A sentence to show the person, or `None` when the command is fine.
    """
    if not command.strip():
        return "There is no command to run."
    if len(command) > COMMAND_LIMIT or not command.isprintable():
        return (
            "Robin's terminal takes a command on one line, of at most "
            f"{COMMAND_LIMIT} characters."
        )
    return None


async def run(
    terminal: Terminal, command: str, *, origin: str | None = None
) -> tuple[str, int | None]:
    """Run one command in the thread's sandbox and wait for it to end.

    The command runs in a shell of its own, in the thread's checkout. A caller
    that gives up (cancels) has the command stopped before the connection is
    closed.

    Args:
        terminal: The terminal Robin named for the thread.
        command: The command, which `takes` found fine.
        origin: The `Origin` to connect with, as a browser on Robin's own app
            would send.

    Returns:
        What the command printed, with nothing in it a terminal would act on,
            and its exit status when Robin gave one.

    Raises:
        RobinError: The WebSocket client is not installed, the terminal could
            not be opened, or it closed before the command ended.
    """
    try:
        from websockets.asyncio.client import connect
        from websockets.exceptions import InvalidStatus, WebSocketException
        from websockets.typing import Origin, Subprotocol
    except ImportError as exc:
        raise RobinError(needs_extra()) from exc

    try:
        async with connect(
            f"{terminal.url}?mode=command",
            subprotocols=[Subprotocol(terminal.protocol), Subprotocol(terminal.ticket)],
            origin=Origin(origin) if origin else None,
            open_timeout=_OPENING,
        ) as socket:
            return await _run(socket, command)
    except InvalidStatus as exc:
        msg = (
            "would not open a terminal for this thread "
            f"(HTTP {exc.response.status_code})."
        )
        raise RobinError(msg) from exc
    except ImportError as exc:
        # The client goes through this machine's proxy, and leaves a SOCKS
        # one to a package that is not always there.
        msg = (
            "could not be reached to run the command: this machine's SOCKS "
            "proxy needs the `python-socks` package, which is not installed."
        )
        raise RobinError(msg) from exc
    except (OSError, TimeoutError, WebSocketException) as exc:
        msg = "could not be reached to run the command, or the connection was lost."
        raise RobinError(msg) from exc


async def _run(socket: ClientConnection, command: str) -> tuple[str, int | None]:
    """Send a command over an open terminal and collect what it prints.

    Args:
        socket: The open terminal.
        command: The command to run.

    Returns:
        What the command printed and its exit status.

    Raises:
        RobinError: The terminal reported a failure, or closed before the
            command ended.
        asyncio.CancelledError: The caller gave up on the command, which is
            stopped in the sandbox first.
    """
    from websockets.exceptions import ConnectionClosed

    try:
        # A terminal Robin closes for a reason of its own, such as having no
        # room for another, ends the same way as one that just closes.
        with suppress(ConnectionClosed):
            ended = await _until_it_ends(socket, command)
            if ended is not None:
                return ended
    except asyncio.CancelledError:
        # Closing the connection ends the command too; asking first lets it
        # end before the sandbox is used again.
        with suppress(Exception):
            await socket.send(json.dumps({"type": "kill"}))
        raise
    why = plain(socket.close_reason or "").rstrip(".")
    msg = "closed its terminal before the command ended" + (f": {why}." if why else ".")
    raise RobinError(msg)


async def _until_it_ends(
    socket: ClientConnection, command: str
) -> tuple[str, int | None] | None:
    """Send the command and read the terminal until the command ends.

    Args:
        socket: The open terminal.
        command: The command to run.

    Returns:
        What the command printed and its exit status, or `None` when the
            terminal closed without saying how the command ended.

    Raises:
        RobinError: The terminal reported a failure.
    """
    printed: list[str] = []
    kept = 0
    async with asyncio.timeout(_OPENING):
        # Robin starts nothing in the sandbox until it has the command.
        while _said(await socket.recv()).get("type") != "ready":
            pass
    await socket.send(json.dumps({"type": "command", "command": command}))
    async for frame in socket:
        said = _said(frame)
        kind, data = said.get("type"), said.get("data")
        if kind == "output" and isinstance(data, str) and kept <= _KEPT:
            printed.append(data)
            kept += len(data)
        elif kind == "exit":
            status = said.get("exitCode")
            return _shown(printed, kept), status if type(status) is int else None
        elif kind == "error":
            detail = said.get("message")
            why = plain(detail) if isinstance(detail, str) else ""
            msg = f"could not run the command: {why or 'its terminal failed'}."
            raise RobinError(msg)
    return None


def _said(frame: str | bytes) -> dict[str, Any]:
    """Read one message of the terminal's.

    Args:
        frame: A WebSocket message.

    Returns:
        The message, or an empty one for anything that is not a JSON object.
    """
    try:
        said = json.loads(frame)
    except ValueError:
        return {}
    return said if isinstance(said, dict) else {}


def _shown(printed: list[str], kept: int) -> str:
    """Join a command's output into what the app shows.

    Args:
        printed: The output, in the pieces it arrived in.
        kept: How many characters arrived before the rest was dropped.

    Returns:
        The output as plain text, saying so when some was cut off.
    """
    output = plain("".join(printed)[:_KEPT])
    if kept > _KEPT:
        output += f"\n[output cut off after {_KEPT} characters]"
    return output


def plain(text: str) -> str:
    """Reduce what a terminal printed to the text a person would read.

    Robin runs the command in a terminal of its own, so what comes back holds
    colours, cursor movement and whatever else the command wrote for one. None
    of it may reach this terminal, where it would be acted on.

    Args:
        text: The output as the sandbox's terminal received it.

    Returns:
        The lines as they would stand on a screen, with no control characters.
    """
    lines = []
    for line in _ESCAPES.sub("", text).replace("\r\n", "\n").split("\n"):
        # A carriage return starts the line over, as a progress bar does.
        last = line.rstrip("\r").rsplit("\r", 1)[-1]
        lines.append(
            "".join(char for char in last if char.isprintable() or char == "\t")
        )
    return "\n".join(lines).strip()
