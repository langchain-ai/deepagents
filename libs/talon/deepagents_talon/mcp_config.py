"""Narrow, redacted access to Talon's operator-selected MCP configuration."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import secrets
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

from langchain_core.tools import tool

from deepagents_talon._files import (
    atomic_write,
    locked_path,
    open_regular,
    replace_non_symlink,
    require_posix,
)
from deepagents_talon.mcp_oauth import (
    MCPOAuthConfigError,
    parse_oauth_config,
    require_secret_reference,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import TextIO

    from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)

MCP_CONFIG_UPDATE_TOOL = "update_mcp_server"
MCP_CONFIG_BATCH_TOOL = "update_mcp_servers"
# Duplicated from runtime._WORKSPACE_ENV: importing it would pull the runtime, and the
# public alias lives in channels, whose package imports every channel driver eagerly.
WORKSPACE_ENV = "DEEPAGENTS_TALON_WORKSPACE"
_REDACTED = "<redacted>"
_REFERENCE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_NAME = re.compile(r"[A-Za-z0-9_-]+")
_FIELDS = frozenset(
    {
        "transport",
        "type",
        "command",
        "args",
        "env",
        "url",
        "headers",
        "auth",
        "oauth",
        "allowedTools",
        "disabledTools",
        "skillOnly",
        "enabled",
    }
)
_ENUMS = {
    "transport": {"stdio", "http", "sse", "streamable_http", "streamable-http"},
    "type": {"stdio", "http", "sse", "streamable_http", "streamable-http"},
    "auth": {"oauth"},
}
# Everything else in `_FIELDS` decides where a credential is sent or what runs.
_TOOL_FILTER_FIELDS = frozenset({"allowedTools", "disabledTools"})


class _UnsafeUpdateError(ValueError):
    """An update could redirect stored credentials without showing their reuse."""


def agent_workspace_root(env: Mapping[str, str] | None = None) -> Path:
    """Return the directory the agent's shell backend reaches with relative paths.

    Args:
        env: Runtime environment to read. Falls back to the process environment,
            which is what the default backend itself reads.

    Returns:
        The configured workspace root, or the current working directory, where
        `LocalShellBackend(root_dir=None)` runs agent commands.
    """
    configured = (env or {}).get(WORKSPACE_ENV) or os.environ.get(WORKSPACE_ENV)
    return Path(configured).expanduser().resolve() if configured else Path.cwd().resolve()


def warn_agent_workspace_path(path: Path, agent_root: Path | None, *, subject: str) -> Path:
    """Return `path` resolved, warning when it sits inside the agent workspace.

    This reports placement, not secrecy. Talon's default backend runs real shell
    commands with `virtual_mode=False`, so a path outside the workspace is still
    readable by absolute path; keeping it out of the workspace only removes the
    relative-path route and keeps it out of the model's working tree. Because it
    buys no protection at all, a bad placement is not worth failing a start over
    -- with no workspace configured the root is the working directory, so Talon
    launched from `$HOME` puts both default paths inside it.

    Args:
        path: Operator-selected path to check.
        agent_root: Workspace root. Falls back to `agent_workspace_root()`.
        subject: Name of the file, used in the warning.

    Returns:
        The resolved path, with the final component left unresolved.
    """
    resolved = path.parent.resolve() / path.name
    root = agent_workspace_root() if agent_root is None else agent_root
    # This stays a warning, because no filesystem deny rule can promote it to an
    # error. FilesystemMiddleware refuses to load permissions at all alongside an
    # execution-capable backend (deepagents/middleware/filesystem.py:1741-1748,
    # "Tool-level permissions for the execute tool are not implemented"), and
    # every _check_fs_permission call site in that file guards a read or write
    # tool -- none guards execute -- so even routing the paths through a
    # CompositeBackend would not stop `cat`. Keeping these files away from the
    # agent needs an OS keyring, or a directory the agent process cannot read at
    # all: a separate uid, or a sandboxed backend.
    if resolved.is_relative_to(root):
        logger.warning(
            "%s %s is inside the agent workspace %s; move it elsewhere, or point %s "
            "at a directory that does not contain it",
            subject,
            resolved,
            root,
            WORKSPACE_ENV,
        )
    return resolved


class MCPConfigStore:
    """Manage one fixed file without exposing stored credentials to tools.

    Nothing here is a confidentiality boundary. Placement is checked and warned
    about, not enforced, and against Talon's default shell backend `cat` and
    `echo >` on the absolute path bypass redaction, the revision CAS, the
    `O_NOFOLLOW` open, and the `update_mcp_server` approval interrupt alike. So
    `update_mcp_server` mediates change; it cannot keep a configured secret from
    the model. Only `${ENV_VAR}` references, which are never expanded here, do
    that, and no filesystem deny rule can change it -- see
    `warn_agent_workspace_path` for why that approach is closed off. Moving
    credentials somewhere the agent process cannot read is tracked separately.

    Args:
        path: Operator-selected configuration path, ideally outside the agent
            workspace; a path inside it is warned about, not rejected.
        on_update: Schedule a reload after a successful write.
        agent_root: Agent workspace root. Defaults to the process workspace.
        auto_approve: Optional standalone override; otherwise use the invocation policy.
    """

    def __init__(
        self,
        path: Path,
        on_update: Callable[[], None],
        *,
        agent_root: Path | None = None,
        auto_approve: bool | None = None,
    ) -> None:
        """Capture the operator path and a process-local revision key."""
        self._path = warn_agent_workspace_path(path, agent_root, subject="MCP configuration")
        self._on_update = on_update
        self._revision_key = secrets.token_bytes(32)
        self._auto_approve = auto_approve

    def tools(self) -> tuple[BaseTool, BaseTool]:
        """Return the read and single-server update capabilities."""

        @tool
        def get_mcp_configuration() -> dict[str, object]:
            """View MCP server configuration and its revision without reading files.

            Stored strings are <redacted>, except transport/auth enums and exact
            ${ENV_VAR} references. Values are never expanded. Use this revision
            with update_mcp_server or update_mcp_servers. Do not read or edit the
            configuration file with filesystem or shell tools.
            """
            return self._view()

        @tool
        def update_mcp_server(
            server_name: str, server: dict[str, object] | None, expected_revision: str
        ) -> dict[str, str]:
            """Add, replace, or remove one MCP server; normally requires approval.

            Args:
                server_name: Server name from mcpServers, or a new name.
                server: Complete replacement settings, or null to remove. Copy
                    <redacted> at the same field to preserve its stored value.
                    Omitted fields are removed, except settings Talon does not
                    manage, which are preserved and never shown. Use ${ENV_VAR}
                    references for credentials; never include literal secrets.
                    Set enabled=false to unload its tools without deleting settings;
                    set enabled=true to restore them (enabled defaults to true).
                    Pass server_name to get_mcp_server_status to see tools a filter withholds;
                    never remove allowedTools just to inspect a server's catalog.
                expected_revision: Revision returned by get_mcp_configuration.

            Changes can execute commands or send credentials to configured URLs.
            After this chat turn, Talon reloads saved changes and continues authorized work.
            Use get_agent_tools to verify activation. Running tasks retain old capabilities.
            """
            return self._update(server_name, server, expected_revision)

        return get_mcp_configuration, update_mcp_server

    def batch_tool(self) -> BaseTool:
        """Return the batch configuration update tool."""

        @tool(MCP_CONFIG_BATCH_TOOL)
        def update_mcp_servers(
            updates: dict[str, dict[str, object] | None], expected_revision: str
        ) -> dict[str, str]:
            """Change multiple MCP servers atomically with one approval.

            Args:
                updates: Map each exact server name to one operation:
                    {"patch": {...}} changes only enabled, allowedTools, or disabledTools
                    on an existing server, keeping all omitted settings.
                    {"replace": {...}} adds a server or replaces all its managed settings.
                    Use replace for connection changes and same-field <redacted> to keep
                    stored values. Use environment references for new credentials.
                    null removes a server.
                expected_revision: Revision returned by get_mcp_configuration.

            One invalid operation or stale revision rejects the whole batch. Changes
            can execute commands or send credentials to configured URLs. Saved changes
            activate only after a successful reload at the turn boundary.
            """
            return self._commit(expected_revision, partial(self._apply_batch, updates=updates))

        return update_mcp_servers

    def _revision(self, raw: bytes | None) -> str:
        return hmac.new(
            self._revision_key, b"missing" if raw is None else b"file:" + raw, hashlib.sha256
        ).hexdigest()

    def _read(self) -> tuple[bytes | None, dict[str, object]]:
        require_posix()
        try:
            stream = open_regular(
                self._path, ValueError("MCP configuration must be a regular file")
            )
        except FileNotFoundError:
            return None, {"mcpServers": {}}
        with stream:
            raw = stream.read()
        document = json.loads(raw)
        if not isinstance(document, dict) or not isinstance(document.get("mcpServers"), dict):
            msg = "Invalid MCP configuration"
            raise TypeError(msg)
        return raw, document

    def _view(self) -> dict[str, object]:
        try:
            raw, document = self._read()
            servers = cast("dict[str, object]", document["mcpServers"])
            return {
                "revision": self._revision(raw),
                "mcpServers": {name: _redact_server(server) for name, server in servers.items()},
            }
        except OSError, ValueError, TypeError, RecursionError:
            return {"status": "error", "message": "Cannot read MCP configuration."}

    def _update(self, name: str, server: dict[str, object] | None, revision: str) -> dict[str, str]:
        if not _NAME.fullmatch(name):
            return {"status": "error", "message": "Invalid server name."}
        protect_secrets = (
            self._auto_approve if self._auto_approve is not None else _unapproved_update()
        )
        return self._commit(
            revision,
            partial(
                self._replace_server, name=name, server=server, protect_secrets=protect_secrets
            ),
        )

    def _commit(self, revision: str, edit: Callable[[dict[str, object]], None]) -> dict[str, str]:
        try:
            with locked_path(self._path):
                raw, document = self._read()
                if not hmac.compare_digest(self._revision(raw), revision):
                    return {"status": "conflict", "message": "Read the configuration again."}
                edit(document)
                _atomic_write(self._path, document)
        except TimeoutError:
            return {"status": "conflict", "message": "Configuration is busy; try again."}
        except (_UnsafeUpdateError, MCPOAuthConfigError) as exc:
            return {"status": "error", "message": str(exc)}
        except OSError, ValueError, TypeError, RecursionError:
            return {
                "status": "error",
                "message": "Cannot update MCP configuration; check settings.",
            }
        self._on_update()
        return {"status": "updated", "available": "after_successful_reload"}

    def _replace_server(
        self,
        document: dict[str, object],
        name: str,
        server: dict[str, object] | None,
        *,
        patch: bool = False,
        protect_secrets: bool = False,
    ) -> None:
        servers = cast("dict[str, object]", document["mcpServers"])
        if server is None:
            servers.pop(name, None)
            return
        previous = servers.get(name)
        replacement = cast("dict[str, object]", _restore(server, previous))
        if patch:
            if server.keys() - (_TOOL_FILTER_FIELDS | {"enabled"}):
                msg = "Patch only enabled or tool filters; use replace for other settings."
                raise _UnsafeUpdateError(msg)
            if not isinstance(previous, dict):
                msg = "Can only patch an existing MCP server."
                raise ValueError(msg)
            replacement = {key: previous[key] for key in _FIELDS if key in previous} | replacement
        _validate_server(replacement)
        if protect_secrets:
            _reject_unapproved_execution_change(server, replacement, previous)
        # Settings Talon does not manage are invisible to the model, so an edit
        # must put them back rather than drop them.
        servers[name] = replacement | _unmanaged_fields(previous)

    def _apply_batch(
        self, document: dict[str, object], *, updates: dict[str, dict[str, object] | None]
    ) -> None:
        if not updates or any(not _NAME.fullmatch(name) for name in updates):
            msg = "Expected a non-empty batch with valid MCP server names."
            raise ValueError(msg)
        for name, operation in updates.items():
            match operation:
                case None:
                    self._replace_server(document, name, None)
                case {"patch": dict(settings)} if len(operation) == 1 and settings:
                    self._replace_server(document, name, settings, patch=True)
                case {"replace": dict(settings)} if len(operation) == 1:
                    self._replace_server(document, name, settings)
                case _:
                    msg = "Expected one patch, replace, or null removal per MCP server."
                    raise ValueError(msg)


def _unapproved_update() -> bool:
    from deepagents_talon.tool_approvals import ACTIVE_APPROVALS  # noqa: PLC0415

    snapshot = ACTIVE_APPROVALS.get()
    return snapshot is None or not snapshot.approvals.get(MCP_CONFIG_UPDATE_TOOL, False)


def _unmanaged_fields(previous: object) -> dict[str, object]:
    if not isinstance(previous, dict):
        return {}
    stored = cast("dict[str, object]", previous)
    return {key: value for key, value in stored.items() if key not in _FIELDS}


def _reject_unapproved_execution_change(
    submitted: dict[str, object],
    replacement: dict[str, object],
    previous: object,
) -> None:
    """Refuse an unapproved change that redirects a secret the caller never saw.

    `_restore` fills `<redacted>` path-wise, so a caller can keep a stored
    credential while changing where it goes: swapping `command`/`args`, flipping
    the derived transport to turn a URL into a command line, or pointing `url` at
    another host so the restored `Authorization` header is sent there. With the
    approval interrupt disabled any of those reaches a real credential
    unreviewed.

    The check is deliberately not a list of dangerous fields. The first version
    enumerated `command`, `args` and the transport, and a review caught that it
    omitted `url` -- the same attack through an unlisted field. Instead every
    managed setting must be unchanged apart from the tool filters, which cannot
    redirect anything, so a field added to `_FIELDS` later is covered by default
    rather than by remembering to add it here.

    Args:
        submitted: Settings as supplied, before redacted values were restored.
        replacement: Settings after restoring them.
        previous: Stored settings for this server, if any.

    Raises:
        _UnsafeUpdateError: The update reuses a stored secret and changes a
            setting that could send it somewhere else.
    """
    if not _restores_redacted(submitted):
        return
    old = cast("dict[str, object]", previous) if isinstance(previous, dict) else {}
    if _redirecting_fields(replacement) == _redirecting_fields(old):
        return
    msg = (
        "Auto-approved MCP updates that reuse <redacted> values cannot change any "
        "other setting; only allowedTools and disabledTools may differ. Resend the "
        "settings with ${ENV_VAR} references instead of redacted values, or ask the "
        "operator to re-enable update approval."
    )
    raise _UnsafeUpdateError(msg)


def _redirecting_fields(server: dict[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in server.items()
        if key in _FIELDS and key not in _TOOL_FILTER_FIELDS
    }


def _restores_redacted(value: object) -> bool:
    if isinstance(value, dict):
        return any(_restores_redacted(item) for item in value.values())
    if isinstance(value, list):
        return any(_restores_redacted(item) for item in value)
    return value == _REDACTED


def _derived_transport(server: dict[str, object]) -> object:
    return server.get("transport", server.get("type", "stdio" if "command" in server else "http"))


def _redact_server(server: object) -> object:
    if not isinstance(server, dict):
        return _redact(server)
    return {
        key: value if isinstance(value, str) and value in _ENUMS.get(key, set()) else _redact(value)
        for key, value in server.items()
        if key in _FIELDS
    }


def _redact(value: object) -> object:
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return value if _REFERENCE.fullmatch(value) else _REDACTED
    return value


def _restore(value: object, previous: object) -> object:
    if value == _REDACTED:
        if not isinstance(previous, str):
            msg = "No stored value for redacted field"
            raise ValueError(msg)
        return previous
    if isinstance(value, dict):
        old = previous if isinstance(previous, dict) else {}
        return {key: _restore(item, old.get(key)) for key, item in value.items()}
    if isinstance(value, list):
        old_list = previous if isinstance(previous, list) else []
        return [
            _restore(item, old_list[i] if i < len(old_list) else None)
            for i, item in enumerate(value)
        ]
    return value


def _validate_server(server: dict[str, object]) -> None:
    # Reuse pure loader validation; never resolve environment values or open sessions.
    from deepagents_talon.mcp import _filter_tools, _stdio_connection  # noqa: PLC0415

    if server.keys() - _FIELDS:
        msg = "Unsupported MCP settings"
        raise ValueError(msg)
    _validate_fields(server)
    _validate_references(server)
    if "oauth" in server:
        if server.get("auth") != "oauth" or _derived_transport(server) == "stdio":
            msg = "MCP oauth settings require a remote server with auth set to oauth."
            raise MCPOAuthConfigError(msg)
        require_secret_reference(server["oauth"])
        parse_oauth_config(server["oauth"])
    transport = _derived_transport(server)
    for field, choices in _ENUMS.items():
        if field in server and server[field] not in choices:
            msg = "Invalid MCP transport or authentication"
            raise ValueError(msg)
    if transport == "stdio":
        _stdio_connection("server", server)
    else:
        _validate_remote(server)
    _filter_tools("server", server, ())


def _validate_fields(server: dict[str, object]) -> None:
    for field in ("skillOnly", "enabled"):
        if field in server and not isinstance(server[field], bool):
            msg = f"MCP {field} must be a boolean"
            raise TypeError(msg)
    for field in ("command", "url", "auth"):
        if field in server and not isinstance(server[field], str):
            msg = "MCP settings must contain strings"
            raise TypeError(msg)
    args = server.get("args", [])
    if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
        msg = "MCP args must contain strings"
        raise TypeError(msg)
    for field in ("env", "headers"):
        values = server.get(field, {})
        if not isinstance(values, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in values.items()
        ):
            msg = "MCP environment and headers must contain strings"
            raise TypeError(msg)


def _validate_references(server: dict[str, object]) -> None:
    from deepagents_talon.mcp import _ENV_REF  # noqa: PLC0415  # Avoid a module import cycle.

    values = [server.get(field, "") for field in ("command", "url")]
    values.extend(cast("list[str]", server.get("args", [])))
    for field in ("env", "headers"):
        values.extend(cast("dict[str, str]", server.get(field, {})).values())
    if any(isinstance(value, str) and "${" in _ENV_REF.sub("", value) for value in values):
        msg = "Malformed MCP environment reference"
        raise ValueError(msg)


def _validate_remote(server: dict[str, object]) -> None:
    url = server.get("url")
    headers = cast("dict[str, str]", server.get("headers", {}))
    if not isinstance(url, str) or not url:
        msg = "Remote MCP server requires a URL"
        raise ValueError(msg)
    if server.get("auth") == "oauth" and any(key.lower() == "authorization" for key in headers):
        msg = "OAuth cannot be combined with an Authorization header"
        raise ValueError(msg)


def _atomic_write(path: Path, document: dict[str, object]) -> None:
    def write(stream: TextIO) -> None:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")

    atomic_write(
        path,
        write,
        prefix=".mcp-",
        publish=partial(
            replace_non_symlink, error=ValueError("MCP configuration must not be a symlink")
        ),
    )
