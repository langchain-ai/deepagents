"""Exercise persisted goal decisions against a real LangGraph interrupt."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.host import TalonHost
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder
from tests.unit_tests.test_tool_approval_runtime import ToolModel, call

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


async def test_goal_question_stops_graph_until_owner_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    chat = Chat()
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
        model="test:goal", assistant_dir=config.home, env={}, include_web_tools=False, max_retries=1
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
        assert "Selected East" in model.seen[3][-1].text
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
