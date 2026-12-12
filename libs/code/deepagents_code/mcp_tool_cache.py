"""Keep MCP tool references valid across server failures."""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CachedTool:
    """A normalized tool definition with its original server-side name."""

    name: str
    description: str
    args_schema: dict[str, Any]
    annotations: dict[str, Any]


@dataclass(frozen=True, slots=True)
class CachedServer:
    """A server's last successful discovery, before tool filters."""

    version: Literal[1]
    server: str
    identity: str
    tools: tuple[CachedTool, ...]


_SERVER = TypeAdapter(CachedServer)


def server_identity(
    transport: str, server_config: Mapping[str, Any], *, cwd: str | None = None
) -> str:
    """Return a server digest without persisting URLs or arguments."""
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


def _cache_file(server_name: str, identity: str) -> Path:
    from deepagents_code.model_config import DEFAULT_STATE_DIR

    digest = sha256(f"{server_name}\0{identity}".encode()).hexdigest()[:32]
    return DEFAULT_STATE_DIR / "mcp-tool-cache" / f"{digest}.json"


def read_cached_servers(
    identities: Mapping[str, str],
) -> dict[str, tuple[CachedTool, ...]]:
    """Return cached tools for matching servers, ignoring unreadable entries."""
    found: dict[str, tuple[CachedTool, ...]] = {}
    for name, identity in identities.items():
        path = _cache_file(name, identity)
        try:
            entry = _SERVER.validate_json(path.read_bytes(), strict=True)
        except FileNotFoundError:
            continue
        except OSError, ValueError:
            logger.debug("Ignoring unreadable MCP tool cache %s", path, exc_info=True)
            continue
        if entry.server == name and entry.identity == identity:
            found[name] = entry.tools
    return found


def write_cached_servers(servers: Sequence[CachedServer]) -> None:
    """Atomically replace each entry without letting cache failures break discovery."""
    for server in servers:
        path = _cache_file(server.server, server.identity)
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
            ) as file:
                json.dump(asdict(server), file)
                file.close()
                Path(file.name).replace(path)
        except OSError, TypeError, ValueError:
            logger.warning("Could not write MCP tool cache %s", path, exc_info=True)
