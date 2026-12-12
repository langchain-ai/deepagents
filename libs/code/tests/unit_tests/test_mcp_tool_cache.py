"""Tests for the on-disk MCP tool cache."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from deepagents_code import mcp_tool_cache
from deepagents_code.mcp_tool_cache import (
    CachedServer,
    CachedTool,
    cached_tools,
    read_cached_servers,
    server_identity,
    write_cached_servers,
)

if TYPE_CHECKING:
    from pathlib import Path

_IDENTITY = server_identity("stdio", {"command": "node", "args": ["server.js"]})
_SERVER = CachedServer(
    _IDENTITY,
    (
        CachedTool(
            "read",
            "Read a record",
            {"type": "object", "properties": {"id": {"type": "string"}}},
            {"readOnlyHint": True},
        ),
    ),
)


def test_round_trip() -> None:
    write_cached_servers({"records": _SERVER})

    assert read_cached_servers({"records": _IDENTITY}) == {"records": _SERVER}


def test_entry_for_another_definition_is_ignored() -> None:
    write_cached_servers({"records": _SERVER})
    other = server_identity("stdio", {"command": "node", "args": ["other.js"]})

    assert read_cached_servers({"records": other}) == {}


def test_same_named_servers_keep_separate_entries() -> None:
    other = CachedServer(
        server_identity("stdio", {"command": "node", "args": ["other.js"]}),
        (CachedTool("write", "Write a record", {"type": "object"}, {}),),
    )

    write_cached_servers({"records": _SERVER})
    write_cached_servers({"records": other})

    assert read_cached_servers({"records": _IDENTITY}) == {"records": _SERVER}
    assert read_cached_servers({"records": other.identity}) == {"records": other}


def test_stdio_identity_includes_the_working_directory() -> None:
    config = {"command": "python", "args": ["server.py"]}

    assert server_identity("stdio", config, cwd="/a") != server_identity(
        "stdio", config, cwd="/b"
    )


def test_remote_identity_ignores_the_launch_directory() -> None:
    config = {"url": "https://mcp.example.com/mcp"}

    assert server_identity("http", config, cwd="/repo") == server_identity(
        "http", config, cwd="/repo/src"
    )


def test_schema_key_order_survives_a_round_trip() -> None:
    """A reordered schema would change the bytes sent in `tools`."""
    schema = {"type": "object", "properties": {"zeta": {}, "alpha": {}}}
    server = CachedServer(_IDENTITY, (CachedTool("read", "Read", schema, {}),))
    write_cached_servers({"records": server})

    (tool,) = read_cached_servers({"records": _IDENTITY})["records"].tools

    assert json.dumps(tool.args_schema) == json.dumps(schema)


def test_missing_entry_is_ignored() -> None:
    assert read_cached_servers({"records": _IDENTITY}) == {}


@pytest.mark.parametrize(
    "payload",
    [
        "not json",
        json.dumps([]),
        json.dumps({"version": 999}),
        json.dumps(
            {
                "version": 1,
                "server": "records",
                "identity": _IDENTITY,
                "tools": [{"name": "read"}],
            }
        ),
    ],
)
def test_unreadable_entry_is_ignored(payload: str) -> None:
    write_cached_servers({"records": _SERVER})
    mcp_tool_cache._cache_file("records", _IDENTITY).write_text(
        payload, encoding="utf-8"
    )

    assert read_cached_servers({"records": _IDENTITY}) == {}


def test_write_failure_is_logged_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(mcp_tool_cache, "_cache_dir", lambda: blocker / "cache")

    write_cached_servers({"records": _SERVER})

    assert "Could not create MCP tool cache" in caplog.text


def test_cached_tools_skip_tools_without_a_dict_schema() -> None:
    assert cached_tools(
        [
            ("read", "Read", {"type": "object"}, {}),
            ("write", "Write", None, {}),
        ]
    ) == (CachedTool("read", "Read", {"type": "object"}, {}),)
