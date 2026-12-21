from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    get_notification_metadata,
)
from langgraph.runtime import Runtime

from deepagents_code import headless_time
from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.headless_time import HeadlessTimeMiddleware

if TYPE_CHECKING:
    import pytest
    from langchain.agents.middleware.types import AgentState


async def test_headless_timeout_keeps_cacheable_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 11_000_000_000
    monkeypatch.setattr(headless_time.time, "monotonic_ns", lambda: now)
    runtime = Runtime(
        context=CLIContextSchema(
            headless_timeout_seconds=10,
            headless_started_ns=10_000_000_000,
        )
    )
    middleware = HeadlessTimeMiddleware()
    state: AgentState = {"messages": [HumanMessage("Implement the fix")]}
    first = await middleware.abefore_model(state, runtime)
    assert first is not None
    initial_notice = first["messages"][0]
    assert "about 9s remaining" in initial_notice.text
    assert "Deadline (UTC):" in initial_notice.text
    assert get_notification_metadata(initial_notice) == {"source": "headless_time"}
    state["messages"].extend(first["messages"])
    first_prefix = list(state["messages"])
    state["messages"].extend(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "inspect", "args": {}, "id": "call_1"}],
            ),
            ToolMessage("inspected", tool_call_id="call_1"),
        ]
    )

    now = 12_000_000_000
    assert await middleware.abefore_model(state, runtime) is None
    now = 15_000_000_000
    halfway = await middleware.abefore_model(state, runtime)
    assert halfway is not None
    assert "about 5s remaining" in halfway["messages"][0].text
    assert halfway["messages"][0].id != initial_notice.id
    state["messages"].extend(halfway["messages"])
    assert state["messages"][: len(first_prefix)] == first_prefix

    now = 21_000_000_000
    final_notice = await middleware.abefore_model(state, runtime)
    assert final_notice is not None
    assert "about 0s remaining" in final_notice["messages"][0].text


def test_no_headless_timeout_leaves_history_unchanged() -> None:
    runtime = Runtime(context=CLIContextSchema())
    assert HeadlessTimeMiddleware().before_model({"messages": []}, runtime) is None
