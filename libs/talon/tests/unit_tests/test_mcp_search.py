"""Test MCP server discovery with eager or unavailable tools."""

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


@pytest.fixture(autouse=True)
def _turn() -> Iterator[None]:
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        yield


@pytest.mark.parametrize("loaded", [False, True])
def test_discovery_reports_unavailable_servers(*, loaded: bool) -> None:
    crm: dict[str, object] = {
        "server_name": "crm",
        "status": "unauthenticated",
        "reason": "Needs sign-in",
    }
    archive: dict[str, object] = {
        "server_name": "archive",
        "status": "error",
        "reason": "Failed to load",
    }
    statuses: tuple[dict[str, object], ...] = (crm, archive)
    find = StructuredTool(
        name="find",
        description="Find records",
        args_schema={},
        metadata={"_deepagents_talon_mcp": True, "_deepagents_talon_mcp_server": "crm"},
    )
    tools = [find] if loaded else []
    assert deferred_mcp_middleware(tools, enabled=False, server_statuses=lambda: statuses) is None
    middleware = deferred_mcp_middleware(
        tools, enabled=True, eager_tool_limit=1, server_statuses=lambda: statuses
    )
    assert middleware is not None
    request = ModelRequest(
        model=FakeMessagesListChatModel(responses=[]),
        messages=[],
        tools=[*tools, *middleware.discovery],
    )
    bound = middleware.bind_request(request).tools
    listing = middleware.listing
    assert bound == [*tools, listing]
    assert listing.invoke({}) == {
        "tools_by_server": {"crm": ["find"]} if loaded else {},
        "unavailable_servers": [crm, archive],
    }
    statuses = ()
    assert middleware.bind_request(request).tools == tools
    assert listing.invoke({}) == ({"crm": ["find"]} if loaded else {})
