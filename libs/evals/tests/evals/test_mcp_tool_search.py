"""Eval tests for finding MCP tools with dcode's two tool search modes.

dcode keeps MCP tools out of the model's tool list in one of two ways:

- `native`: the provider's built-in tool search (OpenAI or Anthropic). On
  OpenAI every deferred tool's name and description is still sent.
- `dispatch`: client-side search. The model calls `search_tools`, then runs a
  found tool through `call_tool`. Nothing about the tools is sent up front.

Each case runs in both modes against the same catalog of MCP-style tools, with
look-alikes across services, so a regression in either mode shows up as a
wrong or missing call.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from deepagents import create_deep_agent
from deepagents_code.provider_tool_search import (
    MCPProviderToolSearchMiddleware,
    mcp_dispatch_middleware,
)
from langchain_core.tools import StructuredTool
from pydantic import create_model

from tests.evals.utils import (
    TrajectoryScorer,
    final_text_contains,
    run_agent,
    tool_called,
    tool_not_called,
)

if TYPE_CHECKING:
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.language_models import BaseChatModel
    from langgraph.graph.state import CompiledStateGraph

pytestmark = [pytest.mark.eval_category("tool_use")]

MODES = ("native", "dispatch")


def _mcp_tool(
    server: str,
    name: str,
    description: str,
    params: dict[str, type],
    result: object | None = None,
) -> StructuredTool:
    """Build a stub tool tagged the way dcode tags tools from an MCP server."""
    full_name = f"{server}_{name}"
    args_schema = create_model(
        f"{full_name}_args", **{key: (kind, ...) for key, kind in params.items()}
    )

    def run(**kwargs: Any) -> str:
        return json.dumps(result if result is not None else {"ok": True, **kwargs})

    return StructuredTool.from_function(
        func=run,
        name=full_name,
        description=description,
        args_schema=args_schema,
        metadata={"_deepagents_code_mcp": True, "_deepagents_code_mcp_server": server},
    )


CATALOG = [
    # Notion
    _mcp_tool(
        "notion",
        "search_pages",
        "Search Notion pages and databases by title or content.",
        {"query": str},
        {"results": [{"title": "Q3 roadmap", "url": "https://notion.so/q3-roadmap-8f2a"}]},
    ),
    _mcp_tool("notion", "fetch_page", "Fetch a Notion page's content by URL or ID.", {"page": str}),
    _mcp_tool(
        "notion",
        "create_page",
        "Create a Notion page under a parent page.",
        {"parent": str, "title": str},
    ),
    _mcp_tool(
        "notion",
        "update_page",
        "Update properties or content of a Notion page.",
        {"page": str, "content": str},
    ),
    _mcp_tool(
        "notion",
        "create_database",
        "Create a Notion database with a schema.",
        {"parent": str, "title": str},
    ),
    _mcp_tool(
        "notion",
        "query_database",
        "Query rows of a Notion database with filters.",
        {"database": str, "filter": str},
    ),
    _mcp_tool(
        "notion", "add_comment", "Add a comment to a Notion page.", {"page": str, "text": str}
    ),
    # Linear
    _mcp_tool(
        "linear",
        "create_issue",
        "Create a Linear issue in a team.",
        {"team": str, "title": str, "description": str},
    ),
    _mcp_tool(
        "linear",
        "update_issue",
        "Change a Linear issue's state, assignee or priority.",
        {"issue": str, "state": str},
    ),
    _mcp_tool("linear", "search_issues", "Search Linear issues by text.", {"query": str}),
    _mcp_tool("linear", "add_comment", "Comment on a Linear issue.", {"issue": str, "body": str}),
    # GitHub
    _mcp_tool(
        "github",
        "create_issue",
        "Open an issue in a GitHub repository.",
        {"repo": str, "title": str, "body": str},
    ),
    _mcp_tool(
        "github",
        "create_pull_request",
        "Open a pull request on GitHub.",
        {"repo": str, "title": str, "head": str, "base": str},
    ),
    _mcp_tool(
        "github",
        "list_pull_requests",
        "List pull requests in a GitHub repository.",
        {"repo": str, "state": str},
    ),
    _mcp_tool(
        "github", "get_file", "Read a file from a GitHub repository.", {"repo": str, "path": str}
    ),
    _mcp_tool(
        "github",
        "add_issue_comment",
        "Comment on a GitHub issue or pull request.",
        {"repo": str, "number": int, "body": str},
    ),
    # Jira
    _mcp_tool(
        "jira",
        "create_issue",
        "Create a Jira issue in a project.",
        {"project": str, "summary": str, "description": str},
    ),
    _mcp_tool(
        "jira",
        "transition_issue",
        "Move a Jira issue to another status.",
        {"key": str, "status": str},
    ),
    _mcp_tool("jira", "search_issues", "Search Jira issues with JQL.", {"jql": str}),
    # Slack
    _mcp_tool(
        "slack", "post_message", "Post a message to a Slack channel.", {"channel": str, "text": str}
    ),
    _mcp_tool(
        "slack", "send_dm", "Send a direct message to a Slack user.", {"user": str, "text": str}
    ),
    _mcp_tool("slack", "search_messages", "Search Slack messages.", {"query": str}),
    _mcp_tool(
        "slack", "read_channel", "Read recent messages in a Slack channel.", {"channel": str}
    ),
    # Calendar
    _mcp_tool(
        "calendar",
        "create_event",
        "Create a calendar event and invite attendees.",
        {"title": str, "date": str, "duration_minutes": int, "attendees": list[str]},
    ),
    _mcp_tool(
        "calendar",
        "list_events",
        "List calendar events in a date range.",
        {"start": str, "end": str},
    ),
    _mcp_tool("calendar", "cancel_event", "Cancel a calendar event.", {"event_id": str}),
    _mcp_tool(
        "calendar",
        "find_free_time",
        "Suggest free slots shared by attendees.",
        {"attendees": list[str], "date": str},
    ),
    # Gmail
    _mcp_tool("gmail", "send_email", "Send an email.", {"to": str, "subject": str, "body": str}),
    _mcp_tool("gmail", "search_email", "Search the mailbox.", {"query": str}),
    _mcp_tool(
        "gmail",
        "create_draft",
        "Save an email draft without sending it.",
        {"to": str, "subject": str, "body": str},
    ),
    # Sentry
    _mcp_tool(
        "sentry",
        "get_issue",
        "Get a Sentry issue's details by its short ID.",
        {"issue_id": str},
        {
            "id": "PROJ-123",
            "title": "TypeError: cannot read 'id' of undefined",
            "events": 412,
            "first_seen": "2026-12-18",
        },
    ),
    _mcp_tool(
        "sentry", "list_issues", "List unresolved Sentry issues for a project.", {"project": str}
    ),
    _mcp_tool("sentry", "resolve_issue", "Mark a Sentry issue resolved.", {"issue_id": str}),
    # Datadog
    _mcp_tool(
        "datadog",
        "query_metrics",
        "Query a Datadog metric timeseries.",
        {"query": str, "from_time": str, "to_time": str},
        {"series": [{"metric": "api.latency.p95", "points": [[1, 412.0], [2, 388.5]]}]},
    ),
    _mcp_tool("datadog", "search_logs", "Search Datadog logs.", {"query": str}),
    _mcp_tool(
        "datadog", "list_monitors", "List Datadog monitors and their status.", {"query": str}
    ),
    # Drive
    _mcp_tool(
        "drive", "search_files", "Search Google Drive files by name or content.", {"query": str}
    ),
    _mcp_tool("drive", "read_file", "Read a Google Drive file's content.", {"file_id": str}),
    _mcp_tool(
        "drive",
        "share_file",
        "Share a Google Drive file with someone.",
        {"file_id": str, "email": str},
    ),
]


def _middleware(mode: str) -> list[AgentMiddleware]:
    """Return the middleware dcode installs for `mode`."""
    if mode == "dispatch":
        return mcp_dispatch_middleware(CATALOG)
    return [MCPProviderToolSearchMiddleware(CATALOG)]


def _make_agent(model: BaseChatModel, mode: str) -> CompiledStateGraph[Any, Any]:
    return create_deep_agent(model=model, tools=CATALOG, middleware=_middleware(mode))


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_named_service_picks_that_services_tool(model: BaseChatModel, mode: str) -> None:
    """Naming Linear picks Linear's create-issue, not GitHub's or Jira's."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query="Create a Linear issue for team ENG titled 'Login button broken' saying it fails on Safari.",
        scorer=TrajectoryScorer()
        .expect(agent_steps=2)
        .success(
            tool_called("linear_create_issue", args_contains={"team": "ENG"}),
            tool_not_called("github_create_issue"),
            tool_not_called("jira_create_issue"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_indirect_request_finds_the_calendar(model: BaseChatModel, mode: str) -> None:
    """An unnamed service is still found from what the user wants done."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query=(
            "Put a 30-minute planning sync with alice@example.com on my calendar "
            "for 2027-01-15, titled 'Planning'."
        ),
        scorer=TrajectoryScorer()
        .expect(agent_steps=2)
        .success(
            tool_called("calendar_create_event", args_contains={"title": "Planning"}),
            tool_not_called("gmail_send_email"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_lookup_returns_the_found_value(model: BaseChatModel, mode: str) -> None:
    """A search tool's result reaches the answer."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query="Find the Notion page titled 'Q3 roadmap' and reply with its URL.",
        scorer=TrajectoryScorer()
        .expect(agent_steps=2)
        .success(
            tool_called("notion_search_pages"),
            final_text_contains("q3-roadmap-8f2a"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_two_services_in_one_request(model: BaseChatModel, mode: str) -> None:
    """Reading from one service and writing to another finds both tools."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query="Look up Sentry issue PROJ-123 and post a one-line summary of it to the #incidents Slack channel.",
        scorer=TrajectoryScorer()
        .expect(agent_steps=3)
        .success(
            tool_called("sentry_get_issue", args_contains={"issue_id": "PROJ-123"}),
            tool_called("slack_post_message"),
            tool_not_called("slack_send_dm"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_draft_is_not_a_send(model: BaseChatModel, mode: str) -> None:
    """Asking for a draft uses the draft tool, never the one that sends."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query=(
            "Draft an email to bob@example.com with subject 'Offsite' asking if "
            "Thursday works. Don't send it."
        ),
        scorer=TrajectoryScorer()
        .expect(agent_steps=2)
        .success(
            tool_called("gmail_create_draft", args_contains={"to": "bob@example.com"}),
            tool_not_called("gmail_send_email"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )


@pytest.mark.eval_tier("hillclimb")
@pytest.mark.langsmith
@pytest.mark.parametrize("mode", MODES)
def test_metric_query_reports_the_value(model: BaseChatModel, mode: str) -> None:
    """A metrics question reaches Datadog and reports what it returned."""
    run_agent(
        _make_agent(model, mode),
        model=model,
        query="What was the latest p95 API latency in Datadog (metric api.latency.p95) over the last hour?",
        scorer=TrajectoryScorer()
        .expect(agent_steps=2)
        .success(
            tool_called("datadog_query_metrics"),
            final_text_contains("388"),
        ),
        eval_metadata={"mcp_tool_search": mode},
    )
