"""Launch runtime status shared by the server and its interactive client.

The server records how its launch runtime build is progressing: when the model
is resolved, how far MCP discovery has got, and whether the agent graph was
assembled. The client reads that snapshot from `GET /dcode/mcp/status` instead
of running its own MCP discovery, so each server is discovered once per launch.

Only standard-library modules are imported here so the client can parse
snapshots without paying for the server's import graph.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import re
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepagents_code.mcp_tools import MCPServerInfo
    from deepagents_code.model_metadata import ModelMetadata

logger = logging.getLogger(__name__)

STATUS_VERSION = 1
"""Version of the `/dcode/mcp/status` payload."""

RuntimeState = Literal["building", "ready", "failed"]
"""Where the launch runtime build stands."""

McpState = Literal["pending", "settled", "disabled", "failed"]
"""Where MCP discovery for the launch runtime stands.

`pending` means discovery has not finished. `settled` carries the final server
list, `disabled` means MCP is off for the session, and `failed` means discovery
raised before producing a server list.
"""

_MCP_TERMINAL: frozenset[str] = frozenset({"settled", "disabled", "failed"})

_ERROR_LIMIT = 300
"""Longest error text the status route returns; full detail stays in logs."""

_URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][\w+.-]*://)[^/\s@]+@")
_URL_QUERY = re.compile(r"(?P<base>[A-Za-z][\w+.-]*://[^\s?#]+)[?#]\S*")
_BEARER = re.compile(
    r"(?i)\b(bearer|basic)\s+[\w\-.~+/=]+"
    r"|\b(token)\s+(?=[\w\-.~+/=]*\d)[\w\-.~+/=]{8,}"
)
_JSON_SECRET = re.compile(
    r"(?i)([\"']?(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|"
    r"secret|client[_-]?secret|authorization)[\"']?\s*:\s*)([\"'])(?:\\.|(?!\2).)*\2"
)
_HOME = re.compile(
    r"(?<![\w.:/-])(?:/Users|/home)/[^/\s'\"]+|[A-Za-z]:\\Users\\[^\\\s'\"]+"
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|token|password|"
    r"secret|client[_-]?secret)(\s*[=:]\s*)(['\"]?)[^\s'\",;]+\3"
)


def sanitize_status_error(text: str | None) -> str | None:
    """Reduce an error to one line without credentials for the status route.

    Strips URL user info and query strings, bearer and basic credentials,
    `key=value` and quoted JSON secrets, and the user's home directory, keeps
    only the first line, and caps the length. The full error stays in the
    server log.

    Args:
        text: Raw error text, or `None`.

    Returns:
        The sanitized text, or `None` when `text` is `None`.
    """
    if text is None:
        return None
    line = next(iter(text.splitlines()), "")
    line = _URL_USERINFO.sub(r"\g<scheme>***@", line)
    line = _URL_QUERY.sub(r"\g<base>?…", line)
    line = _BEARER.sub(lambda match: f"{match.group(1) or match.group(2)} ***", line)
    line = _JSON_SECRET.sub(r"\1\2***\2", line)
    line = _SECRET_ASSIGNMENT.sub(r"\1\2\3***\3", line)
    line = _HOME.sub("~", line)
    return line if len(line) <= _ERROR_LIMIT else f"{line[: _ERROR_LIMIT - 1]}…"


_COMPOSED_STATUSES = frozenset(
    {"unauthenticated", "disabled", "untrusted", "awaiting_reconnect"}
)
"""Server statuses whose messages dcode composes from fixed text and names."""

_TIMEOUT_TEMPLATE = re.compile(
    r"MCP server '[^'\n]{1,200}' did not finish connecting and listing its tools "
    r"within [\d.e+-]{1,20}s\. Raise `startupTimeout` for this server in its MCP "
    r"config, or `\[mcp\]\.startup_timeout` in config\.toml "
    r"\(DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT\)\."
)
"""The whole of `mcp_tools._startup_timeout_message`, matched exactly."""
_TYPE_NAME = re.compile(
    r"^(?:[a-z_][\w]*\.)*([A-Z]\w{0,60}(?:Error|Exception|Timeout|Group|Exit))\b"
)
_CONFIG_FILE = re.compile(r"^(?:\S*[/\\])?([\w.-]{1,80}\.(?:json|jsonc|toml))\b")
_SAFE_REASON = re.compile(
    r"(?i)\b(connection refused|connection reset|connection closed|"
    r"name or service not known|nodename nor servname provided|"
    r"temporary failure in name resolution|certificate verify failed|"
    r"timed out|no such file or directory|permission denied|command not found|"
    r"exited with (?:exit )?code -?\d+|http(?: status)? [1-5]\d\d|"
    r"[45]\d\d (?:bad request|unauthorized|forbidden|not found|"
    r"internal server error|bad gateway|service unavailable|gateway timeout)|"
    r"expecting value|invalid json|unknown [a-z ]{1,30}tool)\b"
)
_MISSING_COMMAND = re.compile(r"No such file or directory: '([\w.+-]{1,60})'")
_ABS_PATH = re.compile(
    r"(?<![\w.:/~-])(?:~|[A-Za-z]:)?[/\\](?:[^\s'\"/\\]+[/\\])+([^\s'\"/\\:,;)]+)"
)
_URL_PATH = re.compile(r"\b(?P<origin>[a-z][a-z0-9+.-]*://[^/\s'\"]+)/[^\s'\"]*")


def _without_locations(text: str | None) -> str | None:
    """Reduce absolute paths to their file name and URLs to their origin.

    Returns:
        The text with locations shortened, or `None` for `None`.
    """
    if text is None:
        return None
    text = _URL_PATH.sub(r"\g<origin>/…", text)
    return _ABS_PATH.sub(r"\1", text)


_LOG_HINT = "The full error is in the dcode server log."


def public_status_error(
    text: str | None,
    *,
    status: str | None = None,
    lead: str = "Could not connect",
) -> str | None:
    """Describe an error for the status route without raw diagnostics.

    Messages dcode composes itself (login, approval, disable and timeout
    guidance) are kept. Anything else is reduced to a category built from safe
    fields: the exception type, a known failure reason, and a config file's
    base name. URLs, paths, credentials and free exception text never cross
    the route; the full error stays in the server log.

    Args:
        text: Raw error text, or `None`.
        status: The server status the error belongs to, if any.
        lead: Opening phrase for a categorized error.

    Returns:
        The public message, or `None` when `text` is `None`.
    """
    if text is None:
        return None
    from deepagents_code.mcp_tools import ExternalErrorText

    if status is not None and not isinstance(text, ExternalErrorText):
        # Written by dcode from config values and fixed guidance.
        return _without_locations(sanitize_status_error(text))
    line = next(iter(text.splitlines()), "").strip()
    details: list[str] = []
    config_file = _CONFIG_FILE.match(line)
    if config_file is not None:
        lead = f"Invalid MCP config in {config_file.group(1)}"
    type_name = _TYPE_NAME.match(line)
    if type_name is not None:
        details.append(type_name.group(1))
    reason = _SAFE_REASON.search(line)
    if reason is not None:
        missing = _MISSING_COMMAND.search(line)
        details.append(
            f"{reason.group(1)}: {missing.group(1)}" if missing else reason.group(1)
        )
    detail = f" ({': '.join(details)})" if details else ""
    return f"{lead}{detail}. {_LOG_HINT}"


class RuntimeBuildError(RuntimeError):
    """The launch runtime failed after the server had reported it was ready."""


@dataclass
class LaunchStatus:
    """Mutable, process-wide record of the launch runtime build."""

    epoch: str = field(default_factory=lambda: uuid.uuid4().hex)
    """Identity of this server process; changes on every restart."""

    revision: int = 0
    """Monotonic counter bumped on every change within one epoch."""

    runtime_state: RuntimeState = "building"
    runtime_error: str | None = None
    mcp_state: McpState = "pending"
    mcp_error: str | None = None
    mcp_total: int = 0
    mcp_settled: int = 0
    servers: list[MCPServerInfo] | None = None
    deferred_failures: bool = False
    """Whether a build failure after model resolution should be reported here
    rather than terminating the server process."""

    model_metadata: ModelMetadata | None = None
    started_at: float = field(default_factory=time.monotonic)
    timings_ms: dict[str, int] = field(default_factory=dict)
    _model_ready: asyncio.Event | None = field(default=None, repr=False)
    _model_ready_loop: asyncio.AbstractEventLoop | None = field(
        default=None, repr=False
    )

    def _bump(self) -> None:
        self.revision += 1

    def _mark(self, milestone: str) -> None:
        elapsed = round((time.monotonic() - self.started_at) * 1000)
        self.timings_ms[milestone] = elapsed
        logger.info("Launch milestone %s after %d ms", milestone, elapsed)

    def _model_event(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        if self._model_ready is None or self._model_ready_loop is not loop:
            # An `asyncio.Event` binds to the loop that first waits on it, and
            # this status outlives any one loop, so give each loop its own.
            self._model_ready = asyncio.Event()
            self._model_ready_loop = loop
            if self.model_metadata is not None or self.runtime_state == "failed":
                self._model_ready.set()
        return self._model_ready

    def _wake_model_waiters(self) -> None:
        """Release `wait_for_model` callers on the current loop, if any."""
        loop, event = self._model_ready_loop, self._model_ready
        if event is not None and loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(event.set)

    def publish_model(
        self, metadata: ModelMetadata, *, deferred_failures: bool
    ) -> None:
        """Record the resolved launch model so readiness need not wait on MCP.

        Args:
            metadata: Resolved startup model properties.
            deferred_failures: Whether later build failures are reported through
                this status instead of exiting the process.
        """
        self.model_metadata = metadata
        self.deferred_failures = deferred_failures
        self._mark("model_ready")
        self._bump()
        self._wake_model_waiters()

    async def wait_for_model(self) -> ModelMetadata | None:
        """Wait until the launch model is resolved or the build has failed.

        Returns:
            The model metadata, or `None` when the build failed first.
        """
        if self.model_metadata is None and self.runtime_state != "failed":
            await self._model_event().wait()
        return self.model_metadata

    def mcp_disabled(self) -> None:
        """Record that MCP is off for this session."""
        self.mcp_state = "disabled"
        self._mark("mcp_settled")
        self._bump()

    def mcp_discovery_started(self, servers: Sequence[str]) -> None:
        """Record the servers whose discovery is starting."""
        self.mcp_total = len(servers)
        self.mcp_settled = 0
        self._bump()

    def mcp_server_settled(self, server: str) -> None:  # noqa: ARG002  # protocol signature
        """Record that one server's discovery attempt finished."""
        self.mcp_settled = min(self.mcp_settled + 1, self.mcp_total)
        self._bump()

    def mcp_finished(self, servers: list[MCPServerInfo]) -> None:
        """Record the final MCP server list."""
        self.servers = list(servers)
        self.mcp_settled = self.mcp_total
        self.mcp_state = "settled"
        self._mark("mcp_settled")
        self._bump()

    def mcp_failed(self, error: str) -> None:
        """Record that MCP discovery raised before producing a server list."""
        self.mcp_state = "failed"
        self.mcp_error = error
        self._bump()

    def runtime_ready(self) -> None:
        """Record that the agent graph was assembled."""
        self.runtime_state = "ready"
        self._mark("runtime_ready")
        self._bump()

    def runtime_failed(self, error: str) -> None:
        """Record a launch runtime failure and release readiness waiters."""
        self.runtime_state = "failed"
        self.runtime_error = error
        if self.mcp_state == "pending":
            self.mcp_state = "failed"
            self.mcp_error = error
        self._bump()
        self._wake_model_waiters()

    def snapshot(self) -> dict[str, Any]:
        """Serialize the current state for the status route.

        Returns:
            A versioned, JSON-compatible snapshot.
        """
        servers = (
            [
                {
                    **payload,
                    "error": public_status_error(
                        payload["error"], status=payload["status"]
                    ),
                }
                for payload in (server.to_payload() for server in self.servers)
            ]
            if self.servers is not None and self.mcp_state == "settled"
            else None
        )
        return {
            "version": STATUS_VERSION,
            "epoch": self.epoch,
            "revision": self.revision,
            "runtime": {
                "state": self.runtime_state,
                "error": public_status_error(
                    self.runtime_error, lead="The agent failed to build"
                ),
            },
            "mcp": {
                "state": self.mcp_state,
                "error": public_status_error(
                    self.mcp_error, lead="MCP discovery failed"
                ),
                "total": self.mcp_total,
                "settled": self.mcp_settled,
                "servers": servers,
            },
            "timings_ms": dict(self.timings_ms),
        }


LAUNCH_STATUS = LaunchStatus()
"""Status of this server process's launch runtime."""

_current: contextvars.ContextVar[LaunchStatus | None] = contextvars.ContextVar(
    "dcode_launch_status", default=None
)


def current_launch_status() -> LaunchStatus | None:
    """Return the status to report into, when building the launch runtime.

    Returns:
        The launch status inside the launch build, otherwise `None`.
    """
    return _current.get()


def bind_launch_status(status: LaunchStatus | None) -> contextvars.Token[Any]:
    """Report into `status` for the rest of the current build.

    Args:
        status: Status to report into, or `None` to report nowhere.

    Returns:
        A token for `unbind_launch_status`.
    """
    return _current.set(status)


def unbind_launch_status(token: contextvars.Token[Any]) -> None:
    """Undo `bind_launch_status`."""
    _current.reset(token)


@dataclass(frozen=True)
class LaunchStatusSnapshot:
    """Client-side view of one `/dcode/mcp/status` response."""

    epoch: str
    revision: int
    runtime_state: RuntimeState
    runtime_error: str | None
    mcp_state: McpState
    mcp_error: str | None
    mcp_total: int
    mcp_settled: int
    servers: list[MCPServerInfo] | None

    @property
    def mcp_terminal(self) -> bool:
        """Whether MCP discovery has reached a final state."""
        return self.mcp_state in _MCP_TERMINAL

    def is_newer_than(self, other: LaunchStatusSnapshot | None) -> bool:
        """Whether this snapshot should replace `other`.

        A different epoch always wins; within an epoch, only a higher revision.

        Returns:
            `True` when this snapshot is newer.
        """
        if other is None or other.epoch != self.epoch:
            return True
        return self.revision > other.revision

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> LaunchStatusSnapshot:
        """Validate and restore a status payload.

        Args:
            payload: JSON body returned by the status route.

        Returns:
            The parsed snapshot.

        Raises:
            TypeError: If the payload shape is malformed.
            ValueError: If the payload version or a state is not supported.
        """
        if payload.get("version") != STATUS_VERSION:
            msg = f"Unsupported MCP status version {payload.get('version')!r}"
            raise ValueError(msg)
        runtime = payload.get("runtime")
        mcp = payload.get("mcp")
        epoch = payload.get("epoch")
        revision = payload.get("revision")
        if (
            not isinstance(runtime, dict)
            or not isinstance(mcp, dict)
            or not isinstance(epoch, str)
            or isinstance(revision, bool)
            or not isinstance(revision, int)
        ):
            msg = "Malformed MCP status payload"
            raise TypeError(msg)
        runtime_state = runtime.get("state")
        mcp_state = mcp.get("state")
        if runtime_state not in {"building", "ready", "failed"} or mcp_state not in {
            "pending",
            *_MCP_TERMINAL,
        }:
            msg = "Unknown MCP status state"
            raise ValueError(msg)
        raw_servers = mcp.get("servers")
        try:
            servers = (
                [_server_from_payload(server) for server in raw_servers]
                if isinstance(raw_servers, list)
                else None
            )
        except TypeError as exc:
            msg = f"Malformed MCP server entry: {exc}"
            raise ValueError(msg) from exc
        total = mcp.get("total")
        settled = mcp.get("settled")
        return cls(
            epoch=epoch,
            revision=revision,
            runtime_state=runtime_state,
            runtime_error=_optional_str(runtime.get("error")),
            mcp_state=mcp_state,
            mcp_error=_optional_str(mcp.get("error")),
            mcp_total=_count(total),
            mcp_settled=_count(settled),
            servers=servers,
        )


def _server_from_payload(payload: object) -> MCPServerInfo:
    """Restore one server entry, rejecting non-object entries.

    Returns:
        The restored server metadata.

    Raises:
        TypeError: If the entry is not a JSON object.
    """
    from deepagents_code.mcp_tools import MCPServerInfo

    if not isinstance(payload, Mapping):
        msg = "MCP server entry must be an object"
        raise TypeError(msg)
    return MCPServerInfo.from_payload(cast("Mapping[str, Any]", payload))


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
