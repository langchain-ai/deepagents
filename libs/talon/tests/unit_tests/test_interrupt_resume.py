"""Exercise the shared interrupt-resume loop and the Worker boundary with scripted results."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langgraph.types import Interrupt

from deepagents_talon import subagents
from deepagents_talon.tool_approvals import (
    ACTIVE_SUBAGENT_APPROVAL,
    SubagentApprovalContext,
    resume_interrupts,
)

_APPROVAL = Interrupt(id="approval", value={"action_requests": [{"name": "write"}]})
_HOOK = Interrupt(id="hook", value={})


@pytest.fixture
def hooks():
    async def resume(interrupts):
        responses = {"hook": "fulfilled"} if _HOOK in interrupts else {}
        return [item for item in interrupts if item != _HOOK], responses

    return SimpleNamespace(context={}, record=Mock(), resume=resume)


async def test_hook_only_then_mixed_round(hooks):
    done = {"messages": []}
    graph = SimpleNamespace(
        ainvoke=AsyncMock(
            side_effect=[{"__interrupt__": [_HOOK]}, {"__interrupt__": [_APPROVAL, _HOOK]}, done]
        )
    )
    decide = AsyncMock(return_value=("approve", None))
    with ACTIVE_SUBAGENT_APPROVAL.set(SubagentApprovalContext(decide)):
        result = await subagents._invoke_fresh_graph(
            graph, {"messages": []}, hooks=hooks, checkpointer=True, thread_id="test"
        )
    assert result is done
    decide.assert_awaited_once()
    assert [call.args[0].resume for call in graph.ainvoke.await_args_list[1:]] == [
        {"hook": "fulfilled"},
        {"hook": "fulfilled", "approval": {"decisions": [{"type": "approve"}]}},
    ]


@pytest.mark.parametrize("interrupt", [_HOOK, _APPROVAL], ids=["hook", "approval"])
async def test_resume_stops_at_recursion_limit(hooks, interrupt):
    blocked = {"__interrupt__": [interrupt]}
    invoke = AsyncMock(return_value=blocked)
    with pytest.raises(RuntimeError, match="limit"):
        await resume_interrupts(
            blocked, hooks, AsyncMock(return_value={}), invoke, recursion_limit=3
        )
    assert invoke.await_count == 3


@pytest.mark.parametrize("checkpointed", [True, False])
async def test_worker_returns_paused_state_without_resumable_approval(hooks, checkpointed):
    paused = {"__interrupt__": [_HOOK, _APPROVAL]}
    graph = SimpleNamespace(ainvoke=AsyncMock(return_value=paused))
    decide = AsyncMock()
    with ACTIVE_SUBAGENT_APPROVAL.set(None if checkpointed else SubagentApprovalContext(decide)):
        result = await subagents._invoke_fresh_graph(
            graph, {"messages": []}, hooks=hooks, checkpointer=checkpointed, thread_id="test"
        )
    assert result is paused
    graph.ainvoke.assert_awaited_once()
    decide.assert_not_awaited()
