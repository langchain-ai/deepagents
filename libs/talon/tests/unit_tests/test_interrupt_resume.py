"""Exercise the runtime and Worker interrupt boundaries with scripted graph results."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langgraph.types import Interrupt

from deepagents_talon import runtime, subagents
from deepagents_talon.hooks import ACTIVE_HOOKS
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.tool_approvals import ACTIVE_SUBAGENT_APPROVAL, SubagentApprovalContext

_APPROVAL = Interrupt(id="approval", value={"action_requests": [{"name": "write"}]})
_HOOK = Interrupt(id="hook", value={})


async def worker_turn(graph, hooks, decide, monkeypatch):
    monkeypatch.setattr(subagents, "_FRESH_AGENT_RECURSION_LIMIT", 3)
    monkeypatch.setattr(subagents, "DEFAULT_MAX_SUBAGENT_APPROVAL_ROUNDS", 1)
    with ACTIVE_SUBAGENT_APPROVAL.set(SubagentApprovalContext(decide)):
        return await subagents._invoke_fresh_graph(
            graph, {"messages": []}, hooks=hooks, checkpointer=True, thread_id="test"
        )


async def runtime_turn(graph, hooks, decide, monkeypatch):
    monkeypatch.setattr(runtime, "DEFAULT_MAX_APPROVAL_ROUNDS", 1)
    agent = runtime.DeepAgentRuntime(model="unused", recursion_limit=3, env={})
    agent._graph = graph

    async def approve(request):
        decision, _ = await decide(request.interrupt_id, request.action_requests)
        return decision

    with ACTIVE_HOOKS.set(hooks):
        return await agent._invoke_until_unblocked(
            "work", AgentRequest("test", "work", approval_handler=approve), None
        )


@pytest.fixture
def hooks():
    async def resume(interrupts):
        responses = {"hook": "fulfilled"} if _HOOK in interrupts else {}
        return [item for item in interrupts if item != _HOOK], responses

    return SimpleNamespace(context={}, record=Mock(), resume=resume)


async def test_hook_only_then_mixed_round(hooks, monkeypatch):
    done = {"messages": []}
    graph = SimpleNamespace(
        ainvoke=AsyncMock(
            side_effect=[{"__interrupt__": [_HOOK]}, {"__interrupt__": [_APPROVAL, _HOOK]}, done]
        )
    )
    decide = AsyncMock(return_value=("approve", None))
    assert await worker_turn(graph, hooks, decide, monkeypatch) is done
    decide.assert_awaited_once()
    assert [call.args[0].resume for call in graph.ainvoke.await_args_list[1:]] == [
        {"hook": "fulfilled"},
        {"hook": "fulfilled", "approval": {"decisions": [{"type": "approve"}]}},
    ]


@pytest.mark.parametrize("run_turn", [runtime_turn, worker_turn])
@pytest.mark.parametrize(
    ("rounds", "approval_count"),
    [([[_HOOK], [_HOOK], [_HOOK], []], 0), ([[_APPROVAL], [_APPROVAL]], 1)],
    ids=["completed-on-final-resume", "approval-limit-reached"],
)
async def test_resume_limits(run_turn, hooks, rounds, approval_count, monkeypatch):
    graph = SimpleNamespace(
        ainvoke=AsyncMock(side_effect=[{"__interrupt__": items} for items in rounds])
    )
    decide = AsyncMock(return_value=("approve", None))
    with pytest.raises(RuntimeError, match="limit"):
        await run_turn(graph, hooks, decide, monkeypatch)
    assert graph.ainvoke.await_count == len(rounds)
    assert decide.await_count == approval_count


async def test_worker_approval_cancellation_propagates(hooks, monkeypatch):
    graph = SimpleNamespace(ainvoke=AsyncMock(return_value={"__interrupt__": [_APPROVAL]}))
    with pytest.raises(asyncio.CancelledError):
        await worker_turn(graph, hooks, AsyncMock(side_effect=asyncio.CancelledError), monkeypatch)
    graph.ainvoke.assert_awaited_once()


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
