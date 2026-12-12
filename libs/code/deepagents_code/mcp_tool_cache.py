"""Last-known MCP tool definitions, kept on disk per server.

A tool found through Anthropic tool search is named by a `tool_reference` in
the thread's history, and the API resolves every one of those against the
request's `tools` on every request. When a server stops loading (an expired
login, a crashed process), its tools leave `tools` and every later request in
that thread fails with `400 Tool reference '...' not found`. Keeping the last
known definitions lets the loader declare stand-ins instead, so the history
stays valid and `tools` keeps the same bytes.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from deepagents_code._paths import PATHS

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

_CACHE_VERSION = 1


@dataclass(frozen=True, slots=True)
class CachedTool:
    """One tool as its server last offered it."""

    name: str
    """Server-side tool name, before the loader prefixes and caps it."""

    description: str
    args_schema: dict[str, Any]
    """The JSON schema the loaded tool sent to the model, already normalized."""

    annotations: dict[str, Any]
    """MCP annotation hints (`readOnlyHint` and friends) from tool metadata."""


@dataclass(frozen=True, slots=True)
class CachedServer:
    """A server's last successful tool list and the definition it came from."""

    identity: str
    tools: tuple[CachedTool, ...]


def server_identity(
    transport: str, server_config: Mapping[str, Any], *, cwd: str | None = None
) -> str:
    """Return a digest of the fields that decide which server a name points to.

    Two projects can each configure a server called `db`. Matching on the
    endpoint as well keeps one project's tools from standing in for the
    other's. Hashed so a token embedded in a URL or argument never reaches
    the cache file.

    Args:
        transport: Resolved transport type (`stdio`, `http`, `sse`).
        server_config: The server's raw config entry.
        cwd: Directory a stdio server runs in when its config sets none, so
            `python server.py` in two projects stays two servers.

    Returns:
        A `sha256:` digest.
    """
    fields = {
        "transport": transport,
        # Only a stdio server runs in a directory; for a remote one the
        # launch directory would split one server across many entries.
        "cwd": (server_config.get("cwd") or cwd) if transport == "stdio" else None,
        "url": server_config.get("url"),
        "command": server_config.get("command"),
        "args": server_config.get("args"),
    }
    encoded = json.dumps(fields, sort_keys=True, default=str).encode()
    return f"sha256:{sha256(encoded).hexdigest()}"


def _encode(server_name: str, server: CachedServer) -> dict[str, Any]:
    return {
        "version": _CACHE_VERSION,
        "server": server_name,
        "identity": server.identity,
        "tools": [
            {
                "name": tool.name,
                "description": tool.description,
                "args_schema": tool.args_schema,
                "annotations": tool.annotations,
            }
            for tool in server.tools
        ],
    }


def _decode(payload: object, server_name: str, identity: str) -> CachedServer | None:
    if not isinstance(payload, dict):
        return None
    if (
        payload.get("version") != _CACHE_VERSION
        or payload.get("server") != server_name
        or payload.get("identity") != identity
    ):
        return None
    raw_tools = payload.get("tools")
    if not isinstance(raw_tools, list):
        return None
    tools: list[CachedTool] = []
    for raw in raw_tools:
        if not isinstance(raw, dict):
            return None
        name = raw.get("name")
        description = raw.get("description")
        args_schema = raw.get("args_schema")
        annotations = raw.get("annotations")
        if not (
            isinstance(name, str)
            and isinstance(description, str)
            and isinstance(args_schema, dict)
            and isinstance(annotations, dict)
        ):
            return None
        tools.append(
            CachedTool(
                name,
                description,
                cast("dict[str, Any]", args_schema),
                cast("dict[str, Any]", annotations),
            )
        )
    return CachedServer(identity, tuple(tools))


def _cache_dir() -> Path:
    return PATHS.profile.state_dir / "mcp-tool-cache"


def _cache_file(server_name: str, identity: str) -> Path:
    # Keyed by identity too, so same-named servers in two projects don't
    # overwrite each other's entry.
    digest = sha256(f"{server_name}\0{identity}".encode()).hexdigest()[:32]
    return _cache_dir() / f"{digest}.json"


def read_cached_servers(identities: Mapping[str, str]) -> dict[str, CachedServer]:
    """Load cached tool lists for servers whose definition still matches.

    Blocking file IO; call it off the event loop.

    Args:
        identities: Expected `server_identity` per server name.

    Returns:
        Cached servers keyed by name. Missing, unreadable, or stale entries
            are left out.
    """
    found: dict[str, CachedServer] = {}
    for server_name, identity in identities.items():
        path = _cache_file(server_name, identity)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except OSError, ValueError:
            logger.debug("Ignoring unreadable MCP tool cache %s", path, exc_info=True)
            continue
        server = _decode(payload, server_name, identity)
        if server is not None:
            found[server_name] = server
    return found


def write_cached_servers(servers: Mapping[str, CachedServer]) -> None:
    """Replace each server's cached tool list.

    Blocking file IO; call it off the event loop. Failures are logged and
    swallowed: losing the cache only loses the stand-ins it would provide.

    Args:
        servers: Freshly loaded tool lists keyed by server name.
    """
    if not servers:
        return
    directory = _cache_dir()
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    except OSError:
        logger.warning("Could not create MCP tool cache %s", directory, exc_info=True)
        return
    for server_name, server in servers.items():
        path = _cache_file(server_name, server.identity)
        try:
            _atomic_write_json(path, _encode(server_name, server))
        except OSError, TypeError, ValueError:
            logger.warning("Could not write MCP tool cache %s", path, exc_info=True)


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            # Key order is kept: a reordered schema changes the bytes sent in
            # `tools` and misses the prompt cache.
            json.dump(data, file)
        Path(tmp_name).replace(path)
    except BaseException:
        with suppress(OSError):
            Path(tmp_name).unlink()
        raise


def cached_tools(
    entries: Sequence[tuple[str, str, Any, Mapping[str, Any]]],
) -> tuple[CachedTool, ...]:
    """Build cache entries from loaded tools, skipping ones without a dict schema.

    Args:
        entries: `(name, description, args_schema, annotations)` per loaded
            tool, with `name` the server-side tool name.

    Returns:
        Cacheable tools in input order.
    """
    return tuple(
        CachedTool(name, description, dict(schema), dict(annotations))
        for name, description, schema, annotations in entries
        if isinstance(schema, dict)
    )


__all__ = [
    "CachedServer",
    "CachedTool",
    "cached_tools",
    "read_cached_servers",
    "server_identity",
    "write_cached_servers",
]
