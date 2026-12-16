"""Test keyword discovery against a scoped MCP catalog."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.tools import StructuredTool

from deepagents_talon.mcp_middleware import (
    DEFERRED_MCP_TURN,
    DeferredMCPTurn,
    deferred_mcp_middleware,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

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


@pytest.fixture(autouse=True)
def _turn() -> Iterator[None]:
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        yield


def _search(*tools: BaseTool) -> BaseTool:
    middleware = deferred_mcp_middleware(tools, enabled=True)
    assert middleware is not None
    visible = [item for item in tools if not item.metadata["_deepagents_talon_skill_only"]]
    request = ModelRequest(
        model=FakeMessagesListChatModel(responses=[]),
        messages=[],
        tools=[*visible, *middleware.tools],
    )
    return next(
        item for item in middleware.bind_request(request).tools if item.name == "list_mcp_tools"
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
    assert search.invoke({"query": "nest"}) == []
    assert {match["name"] for match in search.invoke({"query": "invo"})} == {
        "getInvoice",
        "current_invoice",
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("cale", ["calendar_events"]),
        ("cal", []),
        ("+cale", []),
        ("+cale events", []),
        ("+calendar even", ["calendar_events"]),
        ("+calendar +invite even", []),
        ("id", ["calendar_events", "invite_guest"]),
        ("lend", []),
        ("calender", []),
    ],
)
def test_search_only_expands_ordinary_prefixes(query: str, expected: list[str]) -> None:
    search = _search(
        _catalog_tool("calendar_events", "List dates."),
        _catalog_tool("invite_guest", "Invite a guest."),
    )
    assert [match["name"] for match in search.invoke({"query": query})] == expected


def test_search_ranks_exact_above_repeated_prefix_and_breaks_ties_by_name() -> None:
    search = _search(
        _catalog_tool("z_calendar", "calendar " * 40),
        _catalog_tool("b_calendar", "calendar " * 40),
        _catalog_tool("z_cale", "List dates."),
    )
    assert [match["name"] for match in search.invoke({"query": "cale", "limit": 2})] == [
        "z_cale",
        "b_calendar",
    ]
    assert [match["name"] for match in search.invoke({"query": "+cale calendar"})] == ["z_cale"]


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
