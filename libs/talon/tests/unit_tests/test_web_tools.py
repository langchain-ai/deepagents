"""Web retrieval through Main and delegated Workers."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from deepagents_talon.interfaces import AgentRequest
from tests.unit_tests.test_research_subagents import ToolModel, _call, _runtime, _write_agent

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def stub_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch_url(url: str) -> dict[str, str]:
        """Fetch a page."""
        return {"url": url, "markdown_content": "Talon guide"}

    monkeypatch.setattr("deepagents_talon.runtime.fetch_url", fetch_url)
    monkeypatch.setattr(
        "tavily.TavilyClient.search",
        lambda _client, query, **_kwargs: {"results": [{"content": f"Evidence for {query}"}]},
    )


async def test_main_can_search_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    main = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("web_search", query="Talon")]),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(
        tmp_path, monkeypatch, main, main, include_web_tools=True, env={"TAVILY_API_KEY": "key"}
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Find Talon"))
        assert any(
            isinstance(message, ToolMessage) and "Evidence for Talon" in message.content
            for message in main._seen[-1]
        )
    finally:
        await runtime.stop()


@pytest.mark.parametrize("planner", [False, True])
async def test_worker_web_selection_lasts_one_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, planner: bool
) -> None:
    _write_agent(tmp_path, "[fetch_url]", name="editor")
    select = _call(
        "task", description="Check links", subagent_type="editor", tools=["fetch_url", "web_search"]
    )
    repeat = _call("task", description="Check again", subagent_type="editor")
    parent = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[select]),
            AIMessage(content="Dispatched"),
            AIMessage(content="", tool_calls=[repeat]),
            AIMessage(content="Dispatched"),
        ]
    )
    worker = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("web_search", query="guide"),
                    _call("fetch_url", url="https://example.com"),
                ],
            ),
            AIMessage(content="Found"),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(
        tmp_path, monkeypatch, parent, worker, include_web_tools=True, env={"TAVILY_API_KEY": "key"}
    )
    done = asyncio.Event()
    pool = runtime.planner_background if planner else runtime.background
    pool.set_completion_handler(lambda _: done.set())
    invoke = runtime.invoke_planner if planner else runtime.invoke
    await runtime.start()
    try:
        await invoke(AgentRequest("chat", "Check links"))
        await asyncio.wait_for(done.wait(), 3)
        if planner:
            assert not {"fetch_url", "web_search"}.intersection(parent._tools[0])
        assert sorted(worker._tools[0]) == ["fetch_url", "web_search"]
        assert "Evidence for guide" in str(worker._seen[-1])
        assert "Talon guide" in str(worker._seen[-1])
        done.clear()
        await invoke(AgentRequest("chat", "Check again"))
        await asyncio.wait_for(done.wait(), 3)
        assert worker._tools[-1] == ["fetch_url"]
    finally:
        await runtime.stop()
