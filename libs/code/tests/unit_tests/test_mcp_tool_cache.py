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


def test_identity_never_contains_the_raw_config() -> None:
    identity = server_identity("http", {"url": "https://mcp.example.com/?token=s3cret"})

    assert "s3cret" not in identity
    assert identity.startswith("sha256:")


def test_cached_tools_skip_tools_without_a_dict_schema() -> None:
    assert cached_tools(
        [
            ("read", "Read", {"type": "object"}, {}),
            ("write", "Write", None, {}),
        ]
    ) == (CachedTool("read", "Read", {"type": "object"}, {}),)
