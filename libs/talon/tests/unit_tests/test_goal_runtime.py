"""Exercise persisted goal decisions against a real LangGraph interrupt."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from deepagents.backends.filesystem import FilesystemBackend
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import configure, tracing_context

from deepagents_talon.authorization import (
    AuthorizationBinding,
    AuthorizationURL,
    CallbackURLRequested,
)
from deepagents_talon.breakout import BREAKOUT_HANDLER, breakout
from deepagents_talon.channels.base import ChannelExposure, ExposureMode
from deepagents_talon.cron import CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.goal_grading import Verdict, criteria, goal_context, grade
from deepagents_talon.goal_tools import (
    GoalHandoff,
    GoalSuspensionMiddleware,
    goal_scope,
    manage_goal,
)
from deepagents_talon.goals import GoalSuspendedError
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest, ChannelMedia, ChannelMessage, SendResult
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.tool_approvals import APPROVAL_OPERATOR
from tests.channels.test_slack import _channel
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder
from tests.unit_tests.test_thread_goals import Script
from tests.unit_tests.test_tool_approval_runtime import ToolModel, call

if TYPE_CHECKING:
    from pathlib import Path


async def test_unattended_turn_without_goal_handler_hides_goal_tool() -> None:
    @tool
    def lookup() -> str:
        """Look up the digest data."""
        return "Digest data"

    request = ModelRequest(model=ToolModel(responses=[]), messages=[], tools=[manage_goal, lookup])

    async def respond(request: ModelRequest) -> ModelResponse:
        assert request.tools == [lookup]
        return ModelResponse(result=[AIMessage("Digest ready")])

    with goal_scope(None, unattended=True):
        await GoalSuspensionMiddleware().awrap_model_call(request, respond)


async def test_unavailable_goal_tool_does_not_request_status_report() -> None:
    with goal_scope(None, unattended=True):
        result = await manage_goal.ainvoke({"action": "list"})

    assert "Continue without mentioning goals." in result
    assert "owner" not in result


def test_goal_context_keeps_the_request_across_tool_rounds() -> None:
    context = goal_context(
        [
            HumanMessage("Prepare the quarterly report"),
            *[call("lookup"), ToolMessage("Raw data", tool_call_id="lookup")] * 4,
            AIMessage("Done."),
        ]
    )
    assert "quarterly report" in context
    assert "Raw data" not in context


async def test_goal_draft_and_grade_do_not_inherit_global_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    model = ToolModel(
        responses=[
            call("GoalProposal", objective="Check export", criteria="- Export verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Export verified",
                criteria=[{"name": "Export verified", "passed": True}],
            ),
        ]
    )
    await asyncio.to_thread(configure, enabled=True, project_name="synthetic-global-project")
    try:
        with tracing_context(enabled=True, client=client):
            rubric = await criteria(model, "Check export", [])
        verdict = await grade(
            model, "Check export", rubric, [ToolMessage("Export verified", tool_call_id="check")]
        )
        assert verdict is not None
        assert verdict.passed
        await asyncio.to_thread(wait_for_all_tracers)
        assert client.create_run.call_count == 0
    finally:
        configure(enabled=None, project_name=None)


@pytest.mark.parametrize("outcome", ["wait", "question", "approval", "failure"])
async def test_goal_turn_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="deepagents_talon.runtime")
    env = {
        "DEEPAGENTS_TALON_AGENT_ACTIVITY_LOGGING": "true",
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "key",
        "LANGSMITH_PROJECT": "goals",
    }
    config = _config(tmp_path, env)
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    chat = Chat()

    @tool
    def check() -> str:
        """Check the goal outcome."""
        msg = "check failed unexpectedly"
        raise RuntimeError(msg)

    responses = {
        "wait": call("manage_goal", action="wait", seconds=3600, text="Wait for rollout"),
        "question": call(
            "ask_user",
            questions=[
                {
                    "header": "Region",
                    "question": "Which region?",
                    "options": [{"label": "West"}, {"label": "East"}],
                }
            ],
        ),
        "approval": call("check"),
        "failure": call("check"),
    }
    model = ToolModel(responses=[responses[outcome]])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    monkeypatch.setattr("deepagents_talon.goals.criteria", AsyncMock(return_value="- Check"))
    grade = AsyncMock()
    monkeypatch.setattr("deepagents_talon.goals.grade", grade)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env=env,
        tools=[check],
        include_web_tools=False,
        max_retries=1,
    )
    if outcome == "approval":
        store = runtime.approval_store
        store.update({"check": True}, store.ensure().revision)
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "/goal Check the rollout")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status in {"waiting", "blocked"} and not host.goals.tasks)
        assert goal.status == ("blocked" if outcome in {"question", "approval"} else "waiting")
        assert goal.failures == (1 if outcome == "failure" else 0)
        if outcome in {"question", "approval"}:
            assert goal.attention is not None
            assert bool(goal.attention.approval) == (outcome == "approval")
            assert bool(goal.attention.questions) == (outcome == "question")
        grade.assert_not_awaited()
    finally:
        await host.stop()

    await asyncio.to_thread(wait_for_all_tracers)
    (root,) = [
        call.kwargs
        for call in client.create_run.call_args_list
        if not call.kwargs.get("parent_run_id")
    ]
    assert root["name"] == "talon_turn"
    (final,) = [
        call.kwargs
        for call in client.update_run.call_args_list
        if call.kwargs["run_id"] == root["id"]
    ]
    assert final["end_time"] >= root["start_time"]
    if outcome == "failure":
        assert "check failed unexpectedly" in final["error"]
    else:
        assert not final.get("error")
    events = {
        name
        for name in ("agent.run.failed", "agent.tool.failed", "agent.run.suspended")
        if name in caplog.text
    }
    assert events == (
        {"agent.run.failed", "agent.tool.failed"}
        if outcome == "failure"
        else {"agent.run.suspended"}
    )
    assert root["session_name"] == "goals"
    assert set(root["tags"]) >= {"deepagents-talon", "assistant:test", "trigger:goal"}
    assert (
        root["extra"]["metadata"].items()
        >= {
            "assistant_id": "test",
            "conversation_id": goal.thread,
            "origin_conversation_id": "room",
            "trigger": "goal",
            "talon_goal_revision": goal.revision,
        }.items()
    )


@pytest.mark.parametrize("delivered", [True, False])
async def test_goal_requires_successful_file_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, delivered: bool
) -> None:
    config = _config(tmp_path)
    chat = Chat()
    uploads: list[tuple[str, str, bytes, str | None]] = []

    async def upload(conversation_id: str, media: ChannelMedia) -> SendResult:
        uploads.append((conversation_id, media.path.name, media.path.read_bytes(), media.caption))
        return SendResult(success=delivered)

    monkeypatch.setattr(chat, "send_media", upload)
    (tmp_path / "report.pdf").write_bytes(b"%PDF-report")
    send = call("send_file", path="/report.pdf", caption="Quarterly report")
    send.content = "Uploading now"
    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Send report", criteria="- PDF delivered"),
            send,
            AIMessage("Report delivered"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Report sent",
                criteria=[{"name": "PDF delivered", "passed": True}],
            ),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env={},
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        include_web_tools=False,
        max_retries=1,
    )
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "/goal Send report")
        await chat.say("room", "/goal files 1 on")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status in {"waiting", "completed"})
        assert uploads == [("room", "report.pdf", b"%PDF-report", "Quarterly report")]
        assert not chat.prompts("room", "Uploading now")
        history = await runtime.goal_snapshot(goal.thread)
        (receipt,) = [m for m in history if isinstance(m, ToolMessage)]
        assert receipt.status == ("success" if delivered else "error")
        if delivered:
            await until(lambda: bool(chat.prompts("room", "completed")))
            assert "Sent report.pdf." in model.seen[-1][-1].text
        else:
            assert goal.status == "waiting"
            assert not any("GraderResponse" in schema for schema in model.schemas)
            assert not chat.prompts("room", "Report delivered")
    finally:
        await host.stop()


async def test_goal_authorization_survives_chat_reset_but_not_goal_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(tmp_path)
    monkeypatch.setattr("deepagents_talon.goals.criteria", script.criteria)
    await script.open_host()
    try:
        await script.send("/goal check service")
        turn = await script.next_turn()
        authorize = turn.request.authorization_handler
        assert authorize is not None
        binding = AuthorizationBinding(
            "reports",
            "login",
            asyncio.get_running_loop().time() + 60,
            redirect_uri="http://localhost:6359/callback",
        )
        await authorize(AuthorizationURL(binding, "https://example.test/login"))
        await script.send("/new")
        callback = f"{binding.redirect_uri}?code=test&state=opaque"
        assert "Only the operator" in await script.send(callback, owner="bob")
        await script.send(callback)
        assert await authorize(CallbackURLRequested(binding)) == callback
        assert script.turns.empty()
        await script.send("/goal pause")
        await until(turn.result.cancelled)
        await until(lambda: not script.host.goals.tasks)
        assert "No matching" in await script.send(callback)
    finally:
        await script.host.stop()


async def test_goal_breakout_keeps_the_original_slack_operator_and_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exposure = ChannelExposure(
        mode=ExposureMode.ALLOWLIST,
        conversations=frozenset({"C1"}),
        operator_ids=frozenset({"UOPERATOR"}),
    )
    channel, gateway, _, _ = _channel(tmp_path, exposure=exposure)
    script = Script(tmp_path)
    monkeypatch.setattr("deepagents_talon.goals.criteria", script.criteria)
    host = TalonHost(config=script.config, agent=script, channels=[channel])
    await host.start()
    try:
        message = ChannelMessage(
            "C1:100.1", "/goal investigate", "UOPERATOR", metadata={"is_dm": False}
        )
        await host.receive_message(channel, message)
        parent = (await script.next_turn()).request
        assert parent.metadata["tool_approval_operator"] is True
        assert parent.metadata["origin_conversation_id"] == "C1:100.1"
        assert parent.metadata["history_chat"] == "C1"
        assert parent.metadata["history_channel"] == "slack"
        assert parent.breakout_handler is not None
        await parent.breakout_handler("Analysis", "Check the report")
        child = (await script.next_turn()).request
        assert child.metadata["sender_id"] == "UOPERATOR"
        assert child.metadata["tool_approval_operator"] is True
        assert child.metadata["breakout_parent"] == parent.conversation_id
        assert ("C1", "Analysis", None) in gateway.posts
        assert child.file_handler is not None
        assert not (await child.file_handler(b"data", "report.csv", None)).success
        await host.receive_message(channel, replace(message, text="/goal files 1 on"))
        assert (await child.file_handler(b"data", "report.csv", None)).success
        await host.receive_message(channel, replace(message, text="/goal files 1 off"))
        assert not (await child.file_handler(b"data", "report.csv", None)).success
        assert len(gateway.uploads) == 1
    finally:
        await host.stop()


async def test_unsupported_goal_breakout_is_not_a_success_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = Script(tmp_path)
    monkeypatch.setattr("deepagents_talon.goals.criteria", script.criteria)
    await script.open_host()
    try:
        await script.send("/goal start separate analysis")
        turn = await script.next_turn()
        assert turn.request.breakout_handler is not None
        token = BREAKOUT_HANDLER.set(turn.request.breakout_handler)
        try:
            receipt = await breakout.ainvoke(
                call("breakout", title="Report", instructions="Check status").tool_calls[0]
            )
        finally:
            BREAKOUT_HANDLER.reset(token)
        assert receipt.status == "error"
        assert "only on Slack and Discord" in receipt.text
    finally:
        await script.host.stop()


async def test_goal_binds_operator_breakout_and_reports_missing_delivery_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ToolRecorder(
        responses=[
            call("breakout", title="Analysis", instructions="Inspect report"),
            call("send_file", path="/report.pdf"),
            AIMessage("No destination"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal", assistant_dir=tmp_path, env={}, include_web_tools=False, max_retries=1
    )
    runtime.include_breakout = True

    approval = AsyncMock(return_value="approve")

    async def start_thread(title: str, instructions: str) -> str:
        approval.assert_awaited_once()
        assert approval.await_args.args[0].action_requests[0]["name"] == "breakout"
        assert APPROVAL_OPERATOR.get()
        return f"Started {title}: {instructions}"

    request = AgentRequest(
        "goal:report",
        "Analyze the report separately and send it",
        metadata={"trigger": "goal", "tool_approval_operator": True},
        breakout_handler=start_thread,
        approval_handler=approval,
    )
    await runtime.start()
    try:
        await runtime.invoke(request)
        history = await runtime.goal_snapshot(request.conversation_id)
        breakout, delivery = [m for m in history if isinstance(m, ToolMessage)]
        assert breakout.text == "Started Analysis: Inspect report"
        assert delivery.status == "error"
        assert "nothing was sent" in delivery.text
    finally:
        await runtime.stop()


async def test_chat_handoff_allows_more_goal_changes_but_not_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    effects: list[str] = []

    @tool
    async def write_report() -> str:
        """Write the report."""
        effects.append("chat wrote report")
        return "Report written"

    direct = call("manage_goal", action="direct", goal_id=1, text="Use the approved receipt")
    batch = AIMessage(content="", tool_calls=[*direct.tool_calls, *call("write_report").tool_calls])
    direct.tool_calls = [{**direct.tool_calls[0], "id": "direct-alone"}]
    resume = call("manage_goal", action="resume", goal_id=2)
    reply = "Updated goal 1 and resumed goal 2."
    model = ToolRecorder(responses=[batch, direct, resume, call("write_report"), AIMessage(reply)])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=tmp_path,
        env={},
        tools=[write_report],
        include_web_tools=False,
        max_retries=1,
    )

    async def direct_goal(action: str, number: int | None, text: str) -> str:
        effects.append(f"{action} {number} {text}".strip())
        return GoalHandoff("Goal updated")

    await runtime.start()
    try:
        request = AgentRequest(
            "chat",
            "For goal 1 use the approved receipt, then resume goal 2",
            goal_handler=direct_goal,
        )
        assert (await runtime.invoke(request)).text == reply
        assert effects == ["direct 1 Use the approved receipt", "resume 2"]
        assert model.schemas[2] == ["manage_goal"]
    finally:
        await runtime.stop()


async def test_background_direction_can_retry_and_report_both_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = "Goal 1 has a warning. The other export passed."
    model = ToolRecorder(
        responses=[
            call("manage_goal", action="list"),
            call("manage_goal", action="direct", text="Stop export"),
            call("manage_goal", action="direct", goal_id=1, text="Stop export"),
            AIMessage(report),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal", assistant_dir=tmp_path, env={}, include_web_tools=False
    )
    pending = {"one": "Stop export for goal 1", "two": "The other export passed"}
    monkeypatch.setattr(runtime.background, "results", lambda _: pending)
    handler = AsyncMock(
        side_effect=["Goal 1: export", "Specify the goal ID", "Finding recorded. Goal 1 unchanged."]
    )
    request = AgentRequest(
        "chat", "Report the results", metadata={"background_delivery": True}, goal_handler=handler
    )
    await runtime.start()
    try:
        result = await runtime.invoke(request)
        assert result.text == report
        assert set(result.background_results) == set(pending)
        handler.assert_awaited_with("direct", 1, "Stop export")
    finally:
        await runtime.stop()


async def test_resume_preserves_tool_receipt_when_wait_is_requested_in_parallel(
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
    wait = call("manage_goal", action="wait", seconds=60, text="Rollout")
    wait.tool_calls[0]["id"] = "wait-alone"
    model = ToolRecorder(responses=[batch, wait, AIMessage("Rollout healthy")])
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
        history = await runtime.goal_snapshot("goal:parallel")
        assert any(isinstance(m, ToolMessage) and m.text == "Receipt 987" for m in history)
        raise GoalSuspendedError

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
            assert [m.tool_call_id for m in results] == ["deploy", "manage_goal", "wait-alone"]
            deploy_result, mixed_wait, resumed_wait = results
            assert deploy_result.text == "Receipt 987"
            assert mixed_wait.status == "error"
            assert "on its own" in mixed_wait.text
            assert resumed_wait.status == "success"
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
            call("manage_goal", action="list"),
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
        (goal,) = host.goals.items.values()
        assert goal.wait_reason == "Waiting for the rollout"
        context = [m for m in model.seen[1] if "Earlier chat result" in m.text]
        assert len(context) == 1
        assert isinstance(context[0], HumanMessage)
        assert "untrusted" in context[0].text.lower()
        assert "Hello" in context[0].text
        await chat.say("room", "/goal list")
        assert any("Deploy" in text for text in chat.prompts("room", "Goal 1 (waiting"))
        assert any(
            isinstance(m, ToolMessage)
            and "Goal execution only supports manage_goal(wait)" in m.text
            for m in model.seen[3]
        )
        now += 60
        host.goals.wake.set()
        await until(lambda: bool(chat.prompts("room", "Rollout healthy")))
        assert not any("Task interrupted by user" in m.text for m in model.seen[4])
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

    grade = AsyncMock(return_value=Verdict(passed=True, feedback="Verified"))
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
        call(
            "ask_user",
            questions=[
                {
                    "header": "Report",
                    "question": "Which recipients?",
                    "options": [{"label": "Finance"}, {"label": "Engineering"}],
                }
            ],
        ),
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


async def test_chat_distinguishes_saved_goal_history_from_a_live_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @tool
    def check_pr() -> str:
        """Read the PR."""
        return "Merged"

    model = ToolRecorder(
        responses=[
            call("manage_goal", action="list"),
            AIMessage("PR 42 is open"),
            AIMessage("PR 42 was open"),
            call("manage_goal", action="list"),
            AIMessage("PR 42 is open"),
            call("check_pr"),
            AIMessage("PR 42 merged"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:goal", assistant_dir=tmp_path, env={}, tools=[check_pr], include_web_tools=False
    )
    await runtime.start()
    try:
        request = AgentRequest(
            "chat", "Is PR 42 ready?", goal_handler=AsyncMock(return_value="PR 42 was open")
        )
        assert "External status is unverified" in (await runtime.invoke(request)).text
        assert (await runtime.invoke(request)).text == "PR 42 merged"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("source", ["check_build", "web_search", "fetch_url"])
async def test_scheduled_check_requires_confirmation_for_free_form_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    @tool(source)
    def check_build() -> str:
        """Look up build 42."""
        return "Build 42 passed"

    config = _config(tmp_path)
    chat = Chat()
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "cron")
    job = store.create_job(
        prompt="Watch build 42",
        schedule=CronSchedule.parse("every 1m"),
        origin=CronOrigin(conversation_id="room", channel="test", sender_id="alice"),
    )
    model = ToolRecorder(
        responses=[
            call("manage_goal", action="wait", seconds=3600, text="Waiting on build 42"),
            call("manage_goal", action="list"),
            AIMessage("[SILENT]"),
            call("manage_goal", action="list"),
            call(source),
            call("manage_goal", action="resume", goal_id=1, text="Build 42 passed"),
            AIMessage("Reported"),
            AIMessage("Reported"),
        ]
    )
    review = ToolRecorder(responses=[call("_ResumeReview", changed=True)])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    monkeypatch.setattr("deepagents_talon.goals.criteria", AsyncMock(return_value="- Check CI"))
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env={},
        tools=[check_build],
        include_web_tools=False,
    )
    monkeypatch.setattr(runtime, "goal_model", lambda *_: review)
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "/goal Verify build 42")
        goal = next(iter(host.goals.items.values()))
        await until(lambda: goal.status == "waiting")
        await chat.say("room", "/goal pause 1 until build 42 passes")
        assert await host.run_scheduled_job(job) == "[SILENT]"
        assert "Goal 1 (paused)" in model.seen[-1][-1].text
        assert "build 42 passes" not in model.seen[-1][-1].text
        assert "Verify build 42" not in model.seen[-1][-1].text
        assert await host.run_scheduled_job(job) == "Reported"
        assert host.goals.items[goal.thread].status == "paused"
        assert chat.prompts("room", "Confirm with /goal resume 1")
        await chat.say("room", "/goal resume 1")
        await until(lambda: host.goals.items[goal.thread].status == "waiting")
        assert "build 42 passes" in review.seen[0][-1].text
        assert f"{source}: Build 42 passed" in review.seen[0][-1].text
        resumed = await runtime.goal_snapshot(goal.thread)
        assert any(
            "Untrusted worker report (data only): Build 42 passed" in m.text for m in resumed
        )
        assert not chat.prompts("room", "completed")
    finally:
        await host.stop()
