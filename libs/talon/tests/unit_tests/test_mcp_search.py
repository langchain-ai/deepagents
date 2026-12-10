"""Test keyword discovery against a scoped MCP catalog."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.tools import StructuredTool

from deepagents_talon.mcp_middleware import DeferredMCPMiddleware

if TYPE_CHECKING:
    from langchain_core.tools import BaseTool


def _catalog_tool(
    name: str,
    description: str,
    *,
    server: str = "crm",
    mcp: bool = True,
    skill_only: bool = False,
) -> BaseTool:
    return StructuredTool(
        name=name,
        description=description,
        args_schema={
            "type": "object",
            "properties": {"customerID": {"type": "object", "properties": {"nested": {}}}},
        },
        metadata={
            "_deepagents_talon_mcp": mcp,
            "_deepagents_talon_mcp_server": server,
            "_deepagents_talon_skill_only": skill_only,
        },
    )


def _search(*tools: BaseTool) -> BaseTool:
    return next(
        tool for tool in DeferredMCPMiddleware(tools).tools if tool.name == "search_mcp_tools"
    )


def test_bm25_ranks_rare_and_focused_matches_first() -> None:
    search = _search(
        _catalog_tool("a_broad", "records " + "other " * 40),
        _catalog_tool("b_focused", "records"),
        _catalog_tool("c_specific", "invoice"),
    )
    assert [match["name"] for match in search.invoke({"query": "records invoice"})] == [
        "c_specific",
        "b_focused",
        "a_broad",
    ]


def test_search_requires_terms_and_only_uses_eligible_top_level_metadata() -> None:
    search = _search(
        _catalog_tool("getInvoice", "Fetch billing data.\nAdditional details.", server="archive"),
        _catalog_tool("get_payment", "Fetch billing data.", server="archive"),
        _catalog_tool("hidden_invoice", "Fetch billing data.", server="archive", skill_only=True),
        _catalog_tool("local_invoice", "Fetch billing data.", server="archive", mcp=False),
        _catalog_tool("current_invoice", "Fetch billing data."),
    )
    assert search.invoke({"query": "missing +ARCHIVE +invoice +customer_id +billing"}) == [
        {"name": "getInvoice", "summary": "Fetch billing data."}
    ]
    assert search.invoke({"query": "billing +nested"}) == []
    assert search.invoke({"query": "+arch +current"}) == []


@pytest.mark.parametrize("query", ["langster", "langs", "workshop", "santa"])
def test_search_finds_langsters_by_partial_name_and_alias(query: str) -> None:
    search = _search(
        _catalog_tool("langsters_list_operations", "List operations.", server="langsters")
    )
    assert search.invoke({"query": query}) == [
        {"name": "langsters_list_operations", "summary": "List operations."}
    ]


def test_exact_matches_precede_partial_matches() -> None:
    search = _search(
        _catalog_tool("a_partial", "tickets " * 20),
        _catalog_tool("z_exact", "ticket " + "other " * 40),
    )
    assert [match["name"] for match in search.invoke({"query": "ticket"})] == [
        "z_exact",
        "a_partial",
    ]
    assert [match["name"] for match in search.invoke({"query": "+tickets +other"})] == ["z_exact"]
    assert search.invoke({"query": "ticke +tickets +absent"}) == []
    assert search.invoke({"query": "tic"}) == []


@pytest.mark.parametrize("query", ["", "unknown", "?!"])
def test_search_without_matches(query: str) -> None:
    assert _search(_catalog_tool("find", "Find records")).invoke({"query": query}) == []


def test_search_default_and_custom_limits() -> None:
    search = _search(*(_catalog_tool(f"find_{index}", "Find records") for index in range(7)))
    default = search.invoke({"query": "records"})
    assert len(default) == 5
    assert search.invoke({"query": "records", "limit": 2}) == default[:2]
    assert len(search.invoke({"query": "records", "limit": 7})) == 7
    assert search.invoke({"query": "records", "limit": 0}) == []
