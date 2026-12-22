"""Exercise the shared allowance through LangGraph's real task dispatch."""

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents import create_deep_agent
from deepagents.middleware import SharedModelCallLimitMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel


def _team(limit: SharedModelCallLimitMiddleware):
    names = ["reader-a", "reader-b", "reader-c"]
    calls = [{"name": "task", "args": {"description": "Read a page", "subagent_type": name}, "id": name, "type": "tool_call"} for name in names]
    parent = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=calls), AIMessage(content="Summary")]))
    return create_deep_agent(
        model=parent,
        middleware=[limit],
        subagents=[
            {
                "name": name,
                "description": "Read a page",
                "system_prompt": "Review the text.",
                "model": GenericFakeChatModel(messages=iter([AIMessage(content="Reviewed")])),
                "middleware": [limit],
            }
            for name in names
        ],
    )


@pytest.mark.parametrize("use_async", [True, False])
async def test_share_calls_and_preserve_parent_summary(*, use_async: bool) -> None:
    limit = SharedModelCallLimitMiddleware()
    agent = _team(limit)
    inputs = {"messages": [HumanMessage(content="Review all three pages")]}
    with limit.scope(4, reserve=1):
        output = await agent.ainvoke(inputs) if use_async else agent.invoke(inputs)
    reports = [m.content for m in output["messages"] if isinstance(m, ToolMessage)]
    assert reports.count("Reviewed") == 2
    assert reports.count("Task incomplete: shared model call limit reached.") == 1
    assert output["messages"][-1].content == "Summary"


async def test_overlapping_scopes_do_not_share_counters() -> None:
    limit = SharedModelCallLimitMiddleware()

    async def invoke(n: int) -> int:
        agent = _team(limit)
        with limit.scope(n, reserve=1):
            output = await agent.ainvoke({"messages": [HumanMessage(content="Review")]})
        return sum(1 for msg in output["messages"] if isinstance(msg, ToolMessage) and msg.content == "Reviewed")

    assert await asyncio.gather(invoke(2), invoke(5)) == [0, 3]


def test_no_scope_or_nesting_leaks_after_error() -> None:
    limit = SharedModelCallLimitMiddleware()
    inputs = {"messages": [HumanMessage(content="Review")]}
    with limit.scope(1):
        msg = "abort"
        with pytest.raises(RuntimeError, match="abort"), limit.scope(5):
            raise RuntimeError(msg)
        assert "limit reached" in _team(limit).invoke(inputs)["messages"][-1].content
    assert _team(limit).invoke(inputs)["messages"][-1].content == "Summary"


@pytest.mark.parametrize(("limit", "reserve"), [(0, 0), (3, -1), (3, 4), (True, 0), (1, 0.5)])
def test_invalid_limits(limit: int, reserve: int) -> None:
    with pytest.raises(ValueError, match="positive integer"), SharedModelCallLimitMiddleware().scope(limit, reserve=reserve):
        pass
