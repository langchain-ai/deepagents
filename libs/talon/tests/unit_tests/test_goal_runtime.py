"""Exercise persisted goal decisions against a real LangGraph interrupt."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.goals import GoalSuspendedError
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder
from tests.unit_tests.test_tool_approval_runtime import ToolModel, call

if TYPE_CHECKING:
    from pathlib import Path


async def test_resume_preserves_parallel_tool_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    effects: list[str] = []

    @tool
    async def deploy() -> str:
        """Start the rollout."""
        effects.append("deploy")
        return "Receipt 987"

    batch = AIMessage(
        content="",
        tool_calls=[
            *call("deploy").tool_calls,
            *call("manage_goal", action="wait", seconds=60, text="Rollout").tool_calls,
        ],
    )
    model = ToolRecorder(responses=[batch, AIMessage("Rollout healthy")])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=tmp_path,
        env={},
        tools=[deploy],
        include_web_tools=False,
        max_retries=1,
    )

    async def wait_for_receipt(action: str, number: int | None, text: str) -> str:
        assert (action, number, text) == ("wait", None, "60 Rollout")
        # Suspend only once the sibling has finished and its pending write is visible.
        async with asyncio.timeout(3):
            while True:
                history = await runtime.goal_snapshot("goal:parallel")
                if any(isinstance(m, ToolMessage) and m.text == "Receipt 987" for m in history):
                    raise GoalSuspendedError
                await asyncio.sleep(0)

    request = AgentRequest(
        "goal:parallel", "Deploy", metadata={"trigger": "goal"}, goal_handler=wait_for_receipt
    )
    await runtime.start()
    try:
        with pytest.raises(GoalSuspendedError):
            await runtime.invoke(request)
        await runtime.invoke(
            AgentRequest("goal:parallel", "Check rollout", metadata={"trigger": "goal"})
        )
        for messages in (model.seen[-1], await runtime.goal_snapshot("goal:parallel")):
            results = [m for m in messages if isinstance(m, ToolMessage)]
            assert [m.tool_call_id for m in results] == ["deploy", "manage_goal"]
            assert results[0].text == "Receipt 987"
            assert all(m.status == "success" for m in results)
        assert effects == ["deploy"]
    finally:
        await runtime.stop()


async def test_goal_question_stops_graph_until_owner_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    chat = Chat()

    @tool
    def check_region(region: str) -> str:
        """Verify the chosen region is available."""
        assert region == "East"
        return "East is available"

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Choose a region", criteria="- Region chosen"),
            call(
                "ask_user",
                questions=[
                    {
                        "header": "Deployment",
                        "question": "Which region?",
                        "options": [{"label": "West"}, {"label": "East"}],
                    }
                ],
            ),
            call("check_region", region="East"),
            AIMessage("Selected East per owner request"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Owner chose East",
                criteria=[{"name": "Region chosen", "passed": True}],
            ),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env={},
        tools=[check_region],
        include_web_tools=False,
        max_retries=1,
    )
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "/goal Choose a region")
        await until(lambda: bool(chat.prompts("room", "Which region?")))
        assert len(model.seen) == 2
        await chat.say("room", "2")
        await until(lambda: bool(chat.prompts("room", "completed")))
        assert "East" in model.seen[2][-1].text
        assert not any("cancelled" in m.text for m in model.seen[2][1:])
        assert any(isinstance(m, ToolMessage) and m.status == "success" for m in model.seen[2])
        assert "Selected East" in model.seen[-1][-1].text
        assert "East is available" in model.seen[-1][-1].text
    finally:
        await host.stop()


async def test_grade_includes_pre_wait_evidence_but_not_seed_or_previous_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    chat = Chat()
    now = 1_800_000_000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)

    @tool
    def deploy() -> str:
        """Start a deployment."""
        return "Deployment receipt: 987"

    model = ToolRecorder(
        responses=[
            AIMessage("Earlier chat result"),
            call("deploy"),
            call("manage_goal", action="wait", seconds=60, text="Waiting for the rollout"),
            AIMessage("Rollout healthy"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Verified rollout",
                criteria=[{"name": "Deploy", "passed": True}],
            ),
            AIMessage("New task verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Unsupported pass",
                criteria=[{"name": "Check docs", "passed": True}],
            ),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    monkeypatch.setattr(
        "deepagents_talon.goals.criteria", AsyncMock(side_effect=["- Deploy", "- Check docs"])
    )
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env={},
        tools=[deploy],
        include_web_tools=False,
        max_retries=1,
    )
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "Hello")
        await until(lambda: bool(chat.prompts("room", "Earlier chat result")))
        await chat.say("room", "/goal Deploy")
        await until(lambda: any(g.status == "waiting" for g in host.goals.items.values()))
        now += 60
        host.goals.wake.set()
        await until(lambda: bool(chat.prompts("room", "Rollout healthy")))
        assert not any("Task interrupted by user" in m.text for m in model.seen[3])
        evidence = model.seen[-1][-1].text
        assert "Deployment receipt: 987" in evidence
        assert "Rollout healthy" in evidence
        assert "Earlier chat result" not in evidence
        await chat.say("room", "/goal amend 1 Check docs")
        await until(lambda: any(g.status == "waiting" for g in host.goals.items.values()))
        assert not chat.prompts("room", "New task verified")
        assert "Check docs" in model.seen[-1][-1].text
        assert sum("GraderResponse" in schemas for schemas in model.schemas) == 1
    finally:
        await host.stop()


async def test_goal_resumes_original_interrupt_once_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    chat = Chat()
    chat.next_message_id = "prompt"
    saver = InMemorySaver()
    effects: list[str] = []

    @tool
    def publish(report: str) -> str:
        """Publish a report."""
        effects.append(report)
        return "Published"

    def build_host(*responses: AIMessage) -> TalonHost:
        model = ToolModel(responses=list(responses))
        monkeypatch.setattr(
            "deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model
        )
        runtime = DeepAgentRuntime(
            model="test:goal",
            assistant_dir=config.home,
            env={},
            tools=[publish],
            checkpointer=saver,
            include_web_tools=False,
            max_retries=1,
        )
        return TalonHost(config=config, agent=runtime, channels=[chat])

    grade = AsyncMock(return_value=(True, "Verified"))
    monkeypatch.setattr("deepagents_talon.goals.criteria", AsyncMock(return_value="- Publish"))
    monkeypatch.setattr("deepagents_talon.goals.grade", grade)
    host = build_host(call("publish", report="quarterly"))
    assert isinstance(host.agent, DeepAgentRuntime)
    store = host.agent.approval_store
    store.update({"publish": True}, store.ensure().revision)
    await host.start()
    try:
        await chat.say("room", "/goal distribute results")
        await until(lambda: bool(chat.prompts("room", "quarterly")))
        assert not effects
        grade.assert_not_awaited()
    finally:
        await host.stop()

    host = build_host(
        AIMessage(content="Published quarterly"),
        call("manage_goal", action="block", text="Which recipients?"),
        AIMessage(content="Awaiting input"),
    )
    await host.start()
    try:
        assert not effects
        await chat.say("room", "approve", quote="prompt")
        await until(lambda: bool(chat.prompts("room", "completed")))
        await chat.receive_reaction(
            "\U0001f44d", conversation_id="room", message_id="prompt", sender_id="alice"
        )
        await chat.say("room", "/goal prepare a follow-up")
        await until(lambda: bool(chat.prompts("room", "Which recipients?")))
        assert effects == ["quarterly"]
        grade.assert_awaited_once()
        assert grade.await_args is not None
        evidence = grade.await_args.args[-1]
        assert any(isinstance(m, ToolMessage) and m.tool_call_id == "publish" for m in evidence)
    finally:
        await host.stop()
