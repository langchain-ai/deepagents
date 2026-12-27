"""Tests for running a command in a Robin thread's sandbox."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
from http import HTTPStatus
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from websockets.asyncio.client import connect as real_connect
from websockets.asyncio.server import ServerConnection, serve

from deepagents_code.client import robin_terminal
from deepagents_code.client.robin import RobinClient, RobinError, dashboard_api
from deepagents_code.client.robin_terminal import Terminal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from websockets.http11 import Request, Response

_URL = "wss://robin.example.com/dashboard/api/threads/t1/terminal"
_PROTOCOL = "open-swe-terminal"
_TERMINAL = Terminal(_URL, _PROTOCOL, "ticket-1")


class _Sandbox:
    """Robin's terminal for one thread, recording what a client does to it."""

    def __init__(self) -> None:
        self.prints: list[dict[str, Any]] = [
            {"type": "attached", "offset": 0},
            {"type": "output", "data": "hello\r\n", "offset": 7},
            {"type": "exit", "exitCode": 0},
        ]
        """What the terminal sends once it has the command."""
        self.refuses: HTTPStatus | None = None
        """The status the terminal turns a client away with, if it does."""
        self.hangs = False
        """Whether the command never ends."""
        self.full: tuple[int, str] | None = None
        """The code and reason the terminal closes with before it is ready."""
        self.closes: tuple[int, str] | None = None
        """The code and reason the terminal closes with once it has printed."""
        self.opened: list[tuple[str, str | None, str | None]] = []
        """The path, offered subprotocols and origin of each connection."""
        self.got: list[dict[str, Any]] = []
        """What clients sent, in order."""
        self.asked = asyncio.Event()
        """Set once a client has sent its command."""
        self.killed = asyncio.Event()
        """Set once a client has asked for the command to be stopped."""

    def admit(self, _connection: ServerConnection, request: Request) -> Response | None:
        self.opened.append(
            (
                request.path,
                request.headers.get("Sec-WebSocket-Protocol"),
                request.headers.get("Origin"),
            )
        )
        if self.refuses is None:
            return None
        return _connection.respond(self.refuses, "no")

    async def serve(self, socket: ServerConnection) -> None:
        if self.full is not None:
            await socket.close(*self.full)
            return
        await socket.send(json.dumps({"type": "ready"}))
        self.got.append(json.loads(await socket.recv()))
        self.asked.set()
        for said in self.prints:
            await socket.send(json.dumps(said))
        if self.closes is not None:
            await socket.close(*self.closes)
        if not self.hangs:
            return
        async for frame in socket:
            self.got.append(json.loads(frame))
            if self.got[-1] == {"type": "kill"}:
                self.killed.set()


@contextlib.asynccontextmanager
async def _serving(
    sandbox: _Sandbox, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[None]:
    """Serve `sandbox` on a socket of this machine, where the client is sent."""
    with tempfile.TemporaryDirectory(prefix="rt") as short:
        # A Unix socket's path has to be short, which pytest's own are not.
        path = str(Path(short) / "s")
        async with serve(
            sandbox.serve,
            unix=True,
            path=path,
            subprotocols=[_PROTOCOL],  # ty: ignore[invalid-argument-type]
            process_request=sandbox.admit,
        ):

            def connect(uri: str, **options: Any) -> Any:  # noqa: ANN401 - stands in for the library's own
                assert uri.startswith("wss://robin.example.com/")
                plain = uri.replace("wss:", "ws:", 1)
                return real_connect(plain, unix=True, path=path, **options)

            monkeypatch.setattr("websockets.asyncio.client.connect", connect)
            yield


@pytest.mark.parametrize("prefix", ["", "/v1/platform/robin"])
async def test_a_command_runs_in_the_sandbox_and_its_output_comes_back(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
) -> None:
    sandbox = _Sandbox()
    path = f"{prefix}/dashboard/api/threads/t1/terminal"

    def ticket(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"{path}/connect"
        return httpx.Response(
            200,
            json={
                "url": f"wss://robin.example.com{path}",
                "protocol": _PROTOCOL,
                "ticket": "ticket-1",
            },
        )

    async with (
        httpx.AsyncClient(
            base_url=dashboard_api(f"https://robin.example.com{prefix}"),
            transport=httpx.MockTransport(ticket),
        ) as http,
        _serving(sandbox, monkeypatch),
    ):
        client = RobinClient(http)
        terminal = robin_terminal.terminal_from(await client.terminal("t1"))
        ran = await robin_terminal.run(terminal, "echo hello", origin=client.origin)

    assert ran == ("hello", 0)
    assert sandbox.got == [{"type": "command", "command": "echo hello"}]
    # The ticket goes as a subprotocol, which is how Robin's terminal takes it.
    assert sandbox.opened == [
        (
            f"{path}?mode=command",
            f"{_PROTOCOL}, ticket-1",
            "https://robin.example.com",
        )
    ]


async def test_a_failed_command_says_how_it_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = _Sandbox()
    sandbox.prints = [
        {"type": "output", "data": "ls: nope: No such file\r\n"},
        {"type": "exit", "exitCode": 2},
    ]
    async with _serving(sandbox, monkeypatch):
        ran = await robin_terminal.run(_TERMINAL, "ls nope")

    assert ran == ("ls: nope: No such file", 2)


@pytest.mark.parametrize(
    ("prints", "refuses", "message"),
    [
        (
            [{"type": "error", "message": "Cloud terminal\x1b[2J disconnected"}],
            None,
            r"could not run the command: Cloud terminal disconnected\.$",
        ),
        ([{"type": "output", "data": "half"}], None, "closed its terminal before"),
        ([], HTTPStatus.FORBIDDEN, r"would not open a terminal .*\(HTTP 403\)"),
    ],
    ids=["failed", "closed", "turned away"],
)
async def test_a_command_the_sandbox_did_not_finish_says_why(
    prints: list[dict[str, Any]],
    refuses: HTTPStatus | None,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = _Sandbox()
    sandbox.prints, sandbox.refuses = prints, refuses
    async with _serving(sandbox, monkeypatch):
        with pytest.raises(RobinError, match=message):
            await robin_terminal.run(_TERMINAL, "make test")


@pytest.mark.parametrize(
    ("full", "closes", "message"),
    [
        (
            (1013, "Cloud terminal capacity reached"),
            None,
            "Cloud terminal capacity reached",
        ),
        (None, (1008, "Command is\x1b[2J not allowed."), "Command is not allowed"),
    ],
    ids=["before it is ready", "after the command"],
)
async def test_a_terminal_robin_closes_says_why(
    full: tuple[int, str] | None,
    closes: tuple[int, str] | None,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Robin closes a terminal it will not serve with a reason, not a message."""
    sandbox = _Sandbox()
    sandbox.prints, sandbox.full, sandbox.closes = [], full, closes
    async with _serving(sandbox, monkeypatch):
        with pytest.raises(RobinError) as said:
            await robin_terminal.run(_TERMINAL, "make test")

    assert str(said.value) == (
        f"closed its terminal before the command ended: {message}."
    )


async def test_giving_up_on_a_command_stops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox = _Sandbox()
    sandbox.prints, sandbox.hangs = [{"type": "attached", "offset": 0}], True
    async with _serving(sandbox, monkeypatch):
        running = asyncio.create_task(robin_terminal.run(_TERMINAL, "sleep 600"))
        await asyncio.wait_for(sandbox.asked.wait(), timeout=5)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        await asyncio.wait_for(sandbox.killed.wait(), timeout=5)


async def test_a_terminal_that_cannot_be_reached_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def connect(uri: str, **_options: Any) -> Any:  # noqa: ANN401 - stands in for the library's own
        del uri
        msg = "No route to host"
        raise OSError(msg)

    monkeypatch.setattr("websockets.asyncio.client.connect", connect)

    with pytest.raises(RobinError, match="could not be reached to run the command"):
        await robin_terminal.run(_TERMINAL, "ls")


async def test_a_proxy_the_client_cannot_use_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client leaves a SOCKS proxy to a package that may not be there."""

    def connect(uri: str, **_options: Any) -> Any:  # noqa: ANN401 - stands in for the library's own
        del uri
        msg = "python-socks is required to use a SOCKS proxy"
        raise ImportError(msg)

    monkeypatch.setattr("websockets.asyncio.client.connect", connect)

    with pytest.raises(RobinError, match="SOCKS proxy needs the `python-socks`"):
        await robin_terminal.run(_TERMINAL, "ls")


@pytest.mark.parametrize(
    ("printed", "shown"),
    [
        ("\x1b[31mred\x1b[0m and \x1b[1;32mgreen\x1b[m\r\n", "red and green"),
        # A title, a clipboard write and a link are acted on, never shown.
        ("\x1b]0;owned\x07a\x1b]52;c;QUJD\x1b\\b", "ab"),
        ("\x1b]8;;https://evil.example\x07click\x1b]8;;\x07", "click"),
        # A screen clear and a cursor move do not reach this terminal.
        ("\x1b[2J\x1b[Hdone", "done"),
        # A line written over, as a progress bar does, ends as it last stood.
        ("10%\r50%\r100%\r\nready\r\n", "100%\nready"),
        ("bell\x07 null\x00 tab\there", "bell null tab\there"),
        ("an escape cut short \x1b", "an escape cut short"),
    ],
)
def test_what_a_sandbox_printed_is_shown_as_plain_text(
    printed: str, shown: str
) -> None:
    assert robin_terminal.plain(printed) == shown


async def test_output_past_what_is_kept_is_cut_off_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(robin_terminal, "_KEPT", 10)
    sandbox = _Sandbox()
    sandbox.prints = [
        {"type": "output", "data": "0123456789ab"},
        {"type": "output", "data": "never kept"},
        {"type": "exit", "exitCode": 0},
    ]
    async with _serving(sandbox, monkeypatch):
        output, status = await robin_terminal.run(_TERMINAL, "yes")

    assert output == "0123456789\n[output cut off after 10 characters]"
    assert status == 0


@pytest.mark.parametrize(
    "url",
    [
        "wss://robin.example.com/dashboard/api/threads/t1/terminal",
        # A Robin under development is served from this machine.
        "ws://localhost:2024/dashboard/api/threads/t1/terminal",
        "ws://127.0.0.1:2024/terminal",
    ],
)
def test_a_terminal_robin_names_is_taken(url: str) -> None:
    named = {"url": url, "protocol": _PROTOCOL, "ticket": "ticket-1"}

    assert robin_terminal.terminal_from(named) == Terminal(url, _PROTOCOL, "ticket-1")


@pytest.mark.parametrize(
    "named",
    [
        None,
        {"url": _URL, "protocol": _PROTOCOL},
        {"url": _URL, "protocol": _PROTOCOL, "ticket": ""},
        # A ticket is only sent encrypted, or to this machine.
        {"url": "ws://robin.example.com/t", "protocol": _PROTOCOL, "ticket": "t"},
        {"url": "https://robin.example.com/t", "protocol": _PROTOCOL, "ticket": "t"},
        {"url": "wss://me@robin.example.com/t", "protocol": _PROTOCOL, "ticket": "t"},
        {
            "url": "wss://robin.example.com/t?mode=x",
            "protocol": _PROTOCOL,
            "ticket": "t",
        },
        {"url": "wss://robin.example.com/ t", "protocol": _PROTOCOL, "ticket": "t"},
        # Neither may smuggle a second subprotocol or a header into the request.
        {"url": _URL, "protocol": "a, b", "ticket": "t"},
        {"url": _URL, "protocol": _PROTOCOL, "ticket": "t\r\nHost: evil.example"},
    ],
)
def test_a_terminal_a_ticket_may_not_be_sent_to_is_refused(named: object) -> None:
    with pytest.raises(RobinError, match="did not say where"):
        robin_terminal.terminal_from(named)


def test_a_ticket_is_never_shown() -> None:
    assert "ticket-1" not in repr(_TERMINAL)


@pytest.mark.parametrize(
    ("command", "taken"),
    [
        ("git status", True),
        ("", False),
        ("   ", False),
        ("echo one\necho two", False),
        ("x" * (robin_terminal.COMMAND_LIMIT + 1), False),
        ("x" * robin_terminal.COMMAND_LIMIT, True),
    ],
)
def test_only_a_command_robins_terminal_takes_is_sent(
    command: str, *, taken: bool
) -> None:
    assert (robin_terminal.takes(command) is None) is taken


async def test_without_the_extra_it_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "websockets.asyncio.client", None)

    with pytest.raises(RobinError, match=r"install robin`\.$"):
        await robin_terminal.run(_TERMINAL, "ls")
