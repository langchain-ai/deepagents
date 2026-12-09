"""Test MCP selector scope and PTC config validation."""

from typing import TYPE_CHECKING

import pytest
from langchain_core.tools import StructuredTool

from deepagents_code._ptc_selectors import expand_mcp_selectors
from deepagents_code.config import _parse_interpreter_ptc
from deepagents_code.configuration.provider import parse_interpreter_tools
from deepagents_code.configuration.types import Invalid

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


def _mcp_tool(name: str, server: str, raw_name: str, **hints: bool) -> BaseTool:
    return StructuredTool.from_function(
        lambda: "",
        name=name,
        description="Test MCP tool",
        metadata={
            "_deepagents_code_mcp_server": server,
            "_deepagents_code_mcp_tool": raw_name,
            **hints,
        },
    )


@pytest.mark.parametrize(
    "entry",
    ["*", "slack_read_*", "mcp:*", "mcp:sl?ck/read_*", "mcp:/read_*", "mcp:slack/"],
)
def test_rejects_unscoped_and_malformed_selectors(entry: str) -> None:
    with pytest.raises(ValueError, match="PTC"):
        _parse_interpreter_ptc([entry])
    assert isinstance(parse_interpreter_tools(entry), Invalid)


def test_selectors_match_original_names_and_only_read_only_tools() -> None:
    search = _mcp_tool(
        "renamed_slack_read", "slack", "slack_read_threads", readOnlyHint=True
    )
    other_reader = _mcp_tool("slack_find", "slack", "find", readOnlyHint=True)
    unannotated = _mcp_tool("slack_read_unknown", "slack", "slack_read_unknown")
    destructive = _mcp_tool(
        "slack_read_delete",
        "slack",
        "slack_read_delete",
        readOnlyHint=True,
        destructiveHint=True,
    )
    other_server = _mcp_tool(
        "slack_other_read", "slack-other", "slack_read_threads", readOnlyHint=True
    )
    candidates = [search, other_reader, unannotated, destructive, other_server]

    entries = ["safe", "mcp:slack/slack_read_*", "slack_read_unknown"]
    assert _parse_interpreter_ptc(entries) == entries
    assert parse_interpreter_tools(",".join(entries)) == entries
    assert expand_mcp_selectors(entries, candidates) == (
        ["safe", "renamed_slack_read", "slack_read_unknown"],
        {"renamed_slack_read": search},
    )
    assert expand_mcp_selectors(["mcp:slack"], candidates) == (
        ["renamed_slack_read", "slack_find"],
        {"renamed_slack_read": search, "slack_find": other_reader},
    )
