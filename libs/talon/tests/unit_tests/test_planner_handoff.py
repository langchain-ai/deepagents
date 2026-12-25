"""Unit tests for the persistent Planner thread and Main Agent handoff."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from deepagents_talon.background import _IN_SUBAGENT, BackgroundSubagents
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.config import TalonConfig
from deepagents_talon.cron.jobs import CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.effort import ACTIVE_EFFORT
from deepagents_talon.history.archive import conversation_tools
from deepagents_talon.history.records import ScanLimitError
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    PlannerRuntime,
    SendResult,
)
from deepagents_talon.model_selection import ACTIVE_MODEL
from deepagents_talon.planner import (
    _HOME_PLANNER_INSTRUCTIONS,
    PLANNER_ARCHIVE_SCOPE,
    PLANNER_MAIN_AGENT_HANDLER,
    PLANNER_MESSAGE_HANDLER,
    PLANNER_MESSAGE_QUEUED,
    PlannerEvent,
    PlannerRunner,
    PlannerState,
    current_planner_history_scope,
    message_main_agent,
    message_planner,
    planner_system_prompt,
    planner_thread_id,
)
from deepagents_talon.runtime import DeepAgentRuntime, _planner_home_scope
from tests.archive_helpers import open_archive
from tests.conftest import RecordingChannel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable

    from deepagents_talon.history.records import ArchiveScope, SearchPage


def test_portfolio_refresh_covers_waiting_goals(tmp_path: Path) -> None:
    assert "every active Goal, including waiting Goals" in _HOME_PLANNER_INSTRUCTIONS
    prompt = " ".join(planner_system_prompt(tmp_path).split())
    assert "covers all active and waiting Goals" in prompt
    assert "Recheck each waiting Goal's resume condition" in prompt


def test_planner_thread_id_tracks_thread_generation() -> None:
    assert planner_thread_id(PlannerState()) == "planner:0"
    assert planner_thread_id(PlannerState(thread_generation=3)) == "planner:3"


async def test_message_planner_refuses_without_handler_or_in_subagent() -> None:
    assert "unavailable" in (await message_planner.ainvoke({"message": "track CVE"})).lower()

    called: list[str] = []

    async def handler(text: str) -> str:
        called.append(text)
        return "queued"

    token = PLANNER_MESSAGE_HANDLER.set(handler)
    sub_token = _IN_SUBAGENT.set(True)
    try:
        reply = await message_planner.ainvoke({"message": "from worker"})
        assert "subagent" in reply.lower()
        assert called == []
    finally:
        _IN_SUBAGENT.reset(sub_token)
        PLANNER_MESSAGE_HANDLER.reset(token)

    token = PLANNER_MESSAGE_HANDLER.set(handler)
    try:
        assert await message_planner.ainvoke({"message": "  track CVE  "}) == "queued"
        assert called == ["track CVE"]
    finally:
        PLANNER_MESSAGE_HANDLER.reset(token)


async def test_message_main_agent_invokes_bound_handler_and_validates_text() -> None:
    assert "unavailable" in (await message_main_agent.ainvoke({"message": "update"})).lower()

    delivered: list[str] = []

    async def handler(text: str) -> str:
        delivered.append(text)
        return "sent"

    token = PLANNER_MAIN_AGENT_HANDLER.set(handler)
    try:
        assert "empty" in (await message_main_agent.ainvoke({"message": "   "})).lower()
        assert await message_main_agent.ainvoke({"message": "Goal updated"}) == "sent"
        assert delivered == ["Goal updated"]
    finally:
        PLANNER_MAIN_AGENT_HANDLER.reset(token)


async def test_planner_runner_serializes_turns_and_batches_queued_events() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    second_done = asyncio.Event()
    batches: list[list[str]] = []
    in_flight = 0
    max_in_flight = 0

    async def run_turn(events: Sequence[PlannerEvent]) -> None:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            batches.append([event.text for event in events])
            if len(batches) == 1:
                started.set()
                await release.wait()
            else:
                second_done.set()
        finally:
            in_flight -= 1

    runner = PlannerRunner(run_turn)
    try:
        runner.enqueue(PlannerEvent(source="main_agent", text="goal-1"))
        await asyncio.wait_for(started.wait(), timeout=2)
        runner.enqueue(PlannerEvent(source="main_agent", text="goal-2"))
        runner.enqueue(PlannerEvent(source="main_agent", text="goal-3"))
        release.set()
        await asyncio.wait_for(second_done.wait(), timeout=2)
    finally:
        await runner.stop()

    assert max_in_flight == 1
    assert batches == [["goal-1"], ["goal-2", "goal-3"]]


async def test_planner_runner_cancels_in_flight_turn_and_drops_pending_events() -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()
    recovered: list[bool] = []
    seen: list[str] = []

    async def run_turn(events: Sequence[PlannerEvent]) -> None:
        seen.extend(event.text for event in events)
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def on_cancel() -> None:
        recovered.append(True)

    runner = PlannerRunner(run_turn, on_cancelled=on_cancel)
    try:
        runner.enqueue(PlannerEvent(source="main_agent", text="active"))
        await asyncio.wait_for(started.wait(), timeout=2)
        runner.enqueue(PlannerEvent(source="main_agent", text="queued-after"))
        stopped = await runner.cancel_in_flight()
        assert stopped is True
        assert cancelled.is_set()
        assert recovered == [True]
        await asyncio.sleep(0.05)
        assert seen == ["active"]
    finally:
        await runner.stop()


class _ScriptedChatModel(BaseChatModel):
    """Minimal chat model that records bound tools, system prompts, and replies."""

    responses: list[AIMessage]
    bound_tool_names: list[list[str]] = Field(default_factory=list)
    system_prompts: list[str] = Field(default_factory=list)
    model_messages: list[list[BaseMessage]] = Field(default_factory=list)
    seen_models: list[object] = Field(default_factory=list)
    seen_efforts: list[object] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[object], **_kwargs: object) -> Runnable:
        names = [
            item.name
            if isinstance(item, BaseTool)
            else str(item.get("name", ""))
            if isinstance(item, dict)
            else getattr(item, "name", getattr(item, "__name__", ""))
            for item in tools
        ]
        self.bound_tool_names.append(names)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object = None,
        **kwargs: object,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        sys_text = "\n".join(msg.text for msg in messages if isinstance(msg, SystemMessage))
        self.system_prompts.append(sys_text)
        self.model_messages.append(messages.copy())
        self.seen_models.append(ACTIVE_MODEL.get())
        self.seen_efforts.append(ACTIVE_EFFORT.get())
        reply = self.responses.pop(0) if self.responses else AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def _mcp_dummy_tool() -> str:
    """Dummy external MCP tool."""
    return "mcp"


async def test_runtime_planner_graph_is_orchestrator_only_and_persists_thread(
    tmp_path: Path,
) -> None:
    planner_dir = tmp_path / "planner"
    planner_dir.mkdir()
    (planner_dir / "GOALS.md").write_text("# Goals\n- Track release\n", encoding="utf-8")

    model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "message_main_agent",
                        "args": {"message": "Need clarification on release target."},
                    }
                ],
            ),
            AIMessage(content=""),
            AIMessage(content="noted"),
        ],
        bound_tool_names=[],
        system_prompts=[],
        seen_models=[],
        seen_efforts=[],
    )
    runtime = DeepAgentRuntime(
        model=model,  # type: ignore[arg-type]
        env={},
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        tools=[_mcp_dummy_tool],
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    assert isinstance(runtime, PlannerRuntime)
    await runtime.start()
    try:
        forwarded: list[str] = []

        async def to_main(text: str) -> str:
            forwarded.append(text)
            return "delivered"

        result = await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="[main_agent]\nTrack release",
                planner_main_agent_handler=to_main,
            )
        )
        # Planner may finish quietly without triggering Main Agent continuation nudges.
        assert result.text == ""
        assert forwarded == ["Need clarification on release target."]

        planner_tools = set(model.bound_tool_names[0])
        assert {"read_file", "write_file", "edit_file", "ls", "glob", "grep"} <= planner_tools
        assert "message_main_agent" in planner_tools
        assert "current_time" in planner_tools
        # Orchestrator-only: exclude shell, MCP, breakout, ask_user, send_file, message_planner.
        for forbidden in (
            "execute",
            "_mcp_dummy_tool",
            "breakout",
            "ask_user",
            "send_file",
            "send_message",
            "message_planner",
        ):
            assert forbidden not in planner_tools

        assert "<planner_goals" not in model.system_prompts[0]
        monitoring = " ".join(model.system_prompts[0].split())
        assert "last successful" in monitoring
        assert "exclusive query end" in monitoring
        assert "replay overlap, ingestion lag, and stale cursors" in monitoring
        assert "edits to older records" in monitoring
        assert "not unchanged records" in monitoring
        assert "year rollover" in monitoring
        assert "Preserve explicit historical dates" in monitoring
        first, followup = model.model_messages
        assert first[-2].text == "[main_agent]\nTrack release"
        assert "<planner_goals" in first[-1].text
        assert "Track release" in first[-1].text
        assert followup[: len(first)] == first
        assert isinstance(followup[-1], ToolMessage)

        # Second turn on the same persistent thread sees checkpointed history.
        second = await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="[main_agent]\nTarget is v2.0",
                planner_main_agent_handler=to_main,
            )
        )
        assert second.text == "noted"
        assert model.system_prompts[0] == model.system_prompts[-1]
        latest = model.model_messages[-1]
        assert latest[: len(followup)] == followup
        assert latest[-1].text == "[main_agent]\nTarget is v2.0"
    finally:
        await runtime.stop()


@pytest.mark.parametrize("delivery", ["planner_delivery", "background_delivery"])
async def test_runtime_main_agent_exposes_planner_tools_and_goals_only_in_home(
    tmp_path: Path,
    delivery: str,
) -> None:
    planner_dir = tmp_path / "planner"
    planner_dir.mkdir()
    (planner_dir / "GOALS.md").write_text("# Goals\n- Secret owner goal\n", encoding="utf-8")

    model = _ScriptedChatModel(
        responses=[AIMessage(content="from other"), AIMessage(content="from home")],
        bound_tool_names=[],
        system_prompts=[],
        seen_models=[],
        seen_efforts=[],
    )
    runtime = DeepAgentRuntime(
        model=model,  # type: ignore[arg-type]
        env={},
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()
    try:
        # Non-Home turn: neither GOALS.md nor message_planner is visible.
        await runtime.invoke(AgentRequest(conversation_id="other:0", text="hi"))
        assert "message_planner" not in model.bound_tool_names[-1]
        other_prompt = model.system_prompts[-1]
        assert not any("<planner_goals" in msg.text for msg in model.model_messages[-1])

        # Home Conversation turn: both GOALS.md and message_planner are visible.
        async def to_planner(text: str) -> str:
            return f"queued:{text}"

        await runtime.invoke(
            AgentRequest(
                conversation_id="home:0",
                text="hi",
                planner_home_check=lambda: True,
                planner_message_handler=to_planner,
            )
        )
        assert "message_planner" in model.bound_tool_names[-1]
        before_edit = model.system_prompts[-1]
        guidance = _HOME_PLANNER_INSTRUCTIONS.format(planner_dir=planner_dir)
        assert guidance not in other_prompt
        assert guidance in before_edit
        assert "<planner_goals" not in before_edit
        first = model.model_messages[-1]
        assert first[-2].text == "hi"
        assert "Secret owner goal" in first[-1].text

        (planner_dir / "GOALS.md").write_text("Updated owner goal", encoding="utf-8")
        await runtime.invoke(
            AgentRequest(
                conversation_id="home:0",
                text="next",
                metadata={delivery: True},
                planner_home_check=lambda: True,
                planner_message_handler=to_planner,
            )
        )
        assert "message_planner" in model.bound_tool_names[-1]
        assert model.system_prompts[-1] == before_edit
        latest = model.model_messages[-1]
        assert latest[: len(first)] == first
        assert latest[-2].text == "next"
        assert "Updated owner goal" in latest[-1].text

        await runtime.invoke(AgentRequest(conversation_id="home:0", text="No longer Home"))
        assert "message_planner" not in model.bound_tool_names[-1]
        assert not any("<planner_goals" in msg.text for msg in model.model_messages[-1])
    finally:
        await runtime.stop()


_RECEIPT_CALL = AIMessage(
    content="",
    tool_calls=[{"id": "call-1", "name": "message_planner", "args": {"message": "receipt"}}],
)


@pytest.mark.parametrize(
    ("delivery", "responses", "planner_reply", "expected"),
    [
        pytest.param("planner_delivery", [AIMessage(content="")], None, "", id="planner-silent"),
        pytest.param(
            "planner_delivery",
            [
                _RECEIPT_CALL.model_copy(update={"content": "Checking CI"}),
                AIMessage(content=""),
            ],
            PLANNER_MESSAGE_QUEUED,
            "",
            id="internal-receipt",
        ),
        pytest.param(
            "planner_delivery",
            [_RECEIPT_CALL, AIMessage(content="Sent. Release approval is still required.")],
            PLANNER_MESSAGE_QUEUED,
            "Sent. Release approval is still required.",
            id="receipt-with-owner-blocker",
        ),
        pytest.param(
            "planner_delivery",
            [AIMessage(content="Release delivered")],
            None,
            "Release delivered",
            id="owner-outcome",
        ),
        pytest.param(
            "planner_delivery",
            [_RECEIPT_CALL, AIMessage(content="Could not relay the blocker")],
            "Planner runtime is unavailable.",
            "Could not relay the blocker",
            id="rejected-planner-receipt",
        ),
        pytest.param(
            "background_delivery",
            [_RECEIPT_CALL, AIMessage(content="")],
            PLANNER_MESSAGE_QUEUED,
            "",
            id="background-receipt-before-goals-snapshot",
        ),
        pytest.param(
            "background_delivery",
            [_RECEIPT_CALL, AIMessage(content=""), AIMessage(content="status")],
            "Planner runtime is unavailable.",
            "status",
            id="background-rejected-receipt",
        ),
        pytest.param(
            "background_delivery",
            [AIMessage(content=""), AIMessage(content="status")],
            None,
            "status",
            id="background-no-receipt",
        ),
    ],
)
async def test_runtime_delivery_keeps_planner_receipts_quiet(
    tmp_path: Path,
    delivery: str,
    responses: list[AIMessage],
    planner_reply: str | None,
    expected: str,
) -> None:
    calls = len(responses)
    model = _ScriptedChatModel(responses=list(responses))
    runtime = DeepAgentRuntime(
        model=model,  # type: ignore[arg-type]
        env={"DEEPAGENTS_TALON_VERBOSITY": "3"},
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()
    try:
        attempts: list[str] = []
        progress: list[str] = []

        async def report(text: str) -> SendResult:
            progress.append(text)
            return SendResult(success=True)

        async def to_planner(text: str) -> str:
            attempts.append(text)
            assert planner_reply is not None
            if planner_reply == PLANNER_MESSAGE_QUEUED:
                goals = tmp_path / "planner" / "GOALS.md"
                goals.parent.mkdir(exist_ok=True)
                goals.write_text("Track release", encoding="utf-8")
            return planner_reply

        result = await runtime.invoke(
            AgentRequest(
                conversation_id="home:0",
                text="Planner update",
                metadata={delivery: True},
                planner_home_check=lambda: True,
                planner_message_handler=to_planner,
                message_handler=report,
            )
        )
        assert (progress, result.text) == ([], expected)
        assert len(model.model_messages) == calls
        assert "No goals recorded" in model.model_messages[0][-1].text
        if planner_reply == PLANNER_MESSAGE_QUEUED:
            receipt, snapshot = model.model_messages[1][-2:]
            assert isinstance(receipt, ToolMessage)
            assert receipt.content == PLANNER_MESSAGE_QUEUED
            assert "Track release" in snapshot.text
        for previous, current in zip(model.model_messages, model.model_messages[1:], strict=False):
            assert current[: len(previous)] == previous
        assert attempts == (["receipt"] if planner_reply is not None else [])
    finally:
        await runtime.stop()


async def test_planner_receipt_preserves_unrelated_background_reply(tmp_path: Path) -> None:
    model = _ScriptedChatModel(responses=[_RECEIPT_CALL, AIMessage(content="Sent")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={})
    await runtime.start()
    try:
        assert runtime.background.deliver("home:0", "delivery", "Requested file was sent")

        async def to_planner(text: str) -> str:
            assert text == "receipt"
            return PLANNER_MESSAGE_QUEUED

        result = await runtime.invoke(
            AgentRequest(
                conversation_id="home:0",
                text="Verify the audit",
                metadata={"planner_delivery": True},
                planner_home_check=lambda: True,
                planner_message_handler=to_planner,
            )
        )
        assert result.text == "Sent"
        assert result.background_results
    finally:
        await runtime.stop()


@pytest.mark.parametrize("planner", [False, True], ids=["home", "planner"])
async def test_goals_snapshots_append_across_turns_and_after_a_tool_edit(
    tmp_path: Path, *, planner: bool
) -> None:
    goals = tmp_path / "planner" / "GOALS.md"
    goals.parent.mkdir()
    goals.write_text("Track v1", encoding="utf-8")
    edit = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "edit-goals",
                "name": "edit_file",
                "args": {
                    "file_path": str(goals),
                    "old_string": "Track v1",
                    "new_string": "Track release",
                },
            },
        ],
    )
    model = _ScriptedChatModel(responses=[edit])
    runtime = DeepAgentRuntime(
        model=model,  # type: ignore[arg-type]
        env={},
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    invoke = runtime.invoke_planner if planner else runtime.invoke
    thread_id = "planner:0" if planner else "home:0"
    turns = ["Track the next release", "[worker | goal: release]\nFound a blocker"]
    if planner:
        turns.append("[wake | goal: release]\nCheck progress")
    turns.append("Operator: please report progress")

    await runtime.start()
    try:
        for text in turns:
            await invoke(
                AgentRequest(conversation_id=thread_id, text=text, planner_home_check=lambda: True)
            )
        first, after_edit, *later = model.model_messages
        assert later[-1][-1].text == turns[-1]
        assert goals.read_text(encoding="utf-8") == "Track release"
        assert first[-1].text.endswith("\nTrack v1\n</planner_goals>")
        assert isinstance(after_edit[-2], ToolMessage)
        assert after_edit[-2].tool_call_id == "edit-goals"
        assert after_edit[-1].text.endswith("\nTrack release\n</planner_goals>")
        for previous, current in zip(model.model_messages, model.model_messages[1:], strict=False):
            assert len(current) > len(previous)
            assert current[: len(previous)] == previous
        graph, _ = await runtime._graph_snapshot(planner=planner)
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        snapshots = [
            msg for msg in state.values["messages"] if msg.text.startswith("<planner_goals ")
        ]
        assert snapshots == [first[-1], after_edit[-1]]
    finally:
        await runtime.stop()


def _operator_channel(*operators: str, provider: str = "slack") -> RecordingChannel:
    channel = RecordingChannel(provider=provider)
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset(operators)))
    return channel


def _dm(
    sender_id: str,
    text: str,
    conversation_id: str = "dm-home",
    *,
    is_dm: bool = True,
) -> ChannelMessage:
    return ChannelMessage(
        conversation_id=conversation_id,
        text=text,
        sender_id=sender_id,
        metadata={"is_dm": is_dm},
    )


class _PlannerCapableAgent:
    """Test double implementing AgentRuntime, PlannerRuntime, and ModelSelectableRuntime."""

    def __init__(self) -> None:
        self.main_requests: list[AgentRequest] = []
        self.planner_requests: list[AgentRequest] = []
        self.recovered_planner: list[str] = []
        self.recovered_main: list[str] = []
        self.default_model = "anthropic:claude-sonnet-4-6"
        self.on_main: object = None
        self.on_planner: object = None
        self.planner_done = asyncio.Event()
        self.delivery_done = asyncio.Event()

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def model_catalog(self) -> dict[str, list[str]]:
        return {"anthropic": ["claude-sonnet-4-6", "claude-opus-4-6"]}

    async def select_model(self, spec: str) -> bool:
        return spec in {"anthropic:claude-sonnet-4-6", "anthropic:claude-opus-4-6"}

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.main_requests.append(request)
        if callable(self.on_main):
            return await self.on_main(request)  # type: ignore[misc]
        if request.metadata.get("planner_delivery"):
            self.delivery_done.set()
            return AgentResult(text=f"Relay: {request.text}")
        return AgentResult(text=f"Main: {request.text}")

    async def recover_interrupted(self, conversation_id: str) -> None:
        self.recovered_main.append(conversation_id)

    async def invoke_planner(self, request: AgentRequest) -> AgentResult:
        self.planner_requests.append(request)
        try:
            if callable(self.on_planner):
                return await self.on_planner(request)  # type: ignore[misc]
            return AgentResult(text="")
        finally:
            self.planner_done.set()

    async def recover_planner_interrupted(self, conversation_id: str) -> None:
        self.recovered_planner.append(conversation_id)


async def test_scheduled_home_job_can_only_send_one_receipt(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner")
    agent = _PlannerCapableAgent()
    duplicate = AIMessage(
        content="",
        tool_calls=[{"id": "call-2", "name": "message_planner", "args": {"message": "duplicate"}}],
    )
    model = _ScriptedChatModel(responses=[_RECEIPT_CALL, duplicate, AIMessage(content="")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={}, include_web_tools=False)
    agent.on_main = runtime.invoke
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    origin = CronOrigin(conversation_id="dm-home", channel="slack", sender_id="owner")
    job = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir).create_job(
        prompt="Report CI", schedule=CronSchedule.parse("in 5m"), origin=origin
    )
    await runtime.start()
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on"))
        assert await host.run_scheduled_job(job) == ""
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2)
        assert "message_planner" in model.bound_tool_names[0]
        assert not any("<planner_goals" in msg.text for msg in model.model_messages[0])
        assert agent.main_requests[0].planner_home_check is None
        assert agent.main_requests[0].approval_handler is None
        assert agent.main_requests[0].metadata["tool_approval_operator"] is False
        assert len(agent.planner_requests) == 1
        assert "Scheduled job receipt" in agent.planner_requests[0].text
        assert agent.planner_requests[0].text.endswith("receipt")
        assert any("Only one Planner receipt" in msg.text for msg in model.model_messages[-1])

        for other in (
            replace(origin, channel="discord"),
            replace(origin, conversation_id="other"),
            replace(origin, sender_id="other"),
            replace(origin, sender_id=None),
        ):
            await host.run_scheduled_job(replace(job, origin=other))
            assert "message_planner" not in model.bound_tool_names[-1]
            assert agent.main_requests[-1].planner_message_handler is None

        async def disable_before_receipt(request: AgentRequest) -> AgentResult:
            assert request.planner_message_handler is not None
            await host.receive_message(channel, _dm("owner", "/planner off"))
            return AgentResult(text=await request.planner_message_handler("stale"))

        agent.on_main = disable_before_receipt
        assert "no longer available" in await host.run_scheduled_job(job)
        agent.on_main = runtime.invoke
        await host.run_scheduled_job(job)
        assert "message_planner" not in model.bound_tool_names[-1]
    finally:
        await host.stop()
        await runtime.stop()


@pytest.mark.parametrize("work_request", [False, True])
async def test_host_end_to_end_handoff_and_global_model_effort_inheritance(
    tmp_path: Path,
    *,
    work_request: bool,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    receipt = asyncio.Event()

    async def handle_main(request: AgentRequest) -> AgentResult:
        if request.metadata.get("planner_delivery"):
            agent.delivery_done.set()
            if not work_request:
                assert "do not echo updates or acknowledgments back to Planner" in request.text
                return AgentResult(text="Owner update: goal tracked.")
            with _planner_home_scope(request):
                assert await asyncio.gather(
                    message_planner.ainvoke({"message": "Audit verified."}),
                    message_planner.ainvoke({"message": "Duplicate receipt."}),
                ) == [
                    "Queued message for Planner.",
                    "Only one Planner receipt is allowed per delivery turn.",
                ]
            return AgentResult(text="")
        assert request.planner_home_check is not None
        assert request.planner_message_handler is not None
        await request.planner_message_handler("Track quarterly audit")
        return AgentResult(text="Sent to Planner.")

    async def handle_planner(request: AgentRequest) -> AgentResult:
        assert request.planner_main_agent_handler is not None
        if "Audit verified." in request.text:
            receipt.set()
        else:
            await request.planner_main_agent_handler(
                "Main, verify the audit." if work_request else "Audit goal recorded in GOALS.md"
            )
        return AgentResult(text="")

    agent.on_main = handle_main
    agent.on_planner = handle_planner

    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/model anthropic:claude-opus-4-6"))
        await host.receive_message(channel, _dm("owner-1", "/effort high"))
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))

        await host.receive_message(channel, _dm("owner-1", "Please track the audit", "dm-home"))
        await asyncio.wait_for(agent.delivery_done.wait(), timeout=2)
        if work_request:
            await asyncio.wait_for(receipt.wait(), timeout=2)
        assert host._planner_delivery_task is not None
        await asyncio.wait_for(host._planner_delivery_task, timeout=2)

        assert len(agent.planner_requests) == (2 if work_request else 1)
        planner_req = agent.planner_requests[0]
        assert planner_req.conversation_id == "planner:0"
        assert "Track quarterly audit" in planner_req.text
        assert planner_req.model == "anthropic:claude-opus-4-6"
        assert planner_req.effort == "high"

        delivery_reqs = [r for r in agent.main_requests if r.metadata.get("planner_delivery")]
        assert len(delivery_reqs) == 1
        if work_request:
            assert "Duplicate receipt." not in agent.planner_requests[-1].text
            assert not any("Audit verified." in text for _, text in channel.sent)
        else:
            assert ("dm-home", "Owner update: goal tracked.") in channel.sent
    finally:
        await host.stop()


async def test_host_isolates_planner_context_to_home_conversation(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))

        await host.receive_message(channel, _dm("owner-1", "in shared", "C-group", is_dm=False))
        await host.receive_message(channel, _dm("owner-1", "in other dm", "dm-other", is_dm=True))
        await host.receive_message(channel, _dm("owner-1", "in home", "dm-home", is_dm=True))
        await asyncio.sleep(0.05)

        by_text = {req.text: req for req in agent.main_requests}
        assert by_text["in shared"].planner_home_check is None
        assert by_text["in shared"].planner_message_handler is None
        assert by_text["in other dm"].planner_home_check is None
        assert by_text["in other dm"].planner_message_handler is None
        assert by_text["in home"].planner_home_check is not None
        assert by_text["in home"].planner_message_handler is not None
    finally:
        await host.stop()


async def _assert_stale_handoff_rejected(agent: _PlannerCapableAgent) -> None:
    stale_handoff = agent.main_requests[0].planner_message_handler
    stale_delivery = agent.planner_requests[0].planner_main_agent_handler
    assert stale_handoff is not None
    assert stale_delivery is not None
    assert "Queued" not in await stale_handoff("stale handoff")
    assert "Queued" not in await stale_delivery("stale delivery")


@pytest.mark.parametrize("command", [None, "/planner off", "/planner reset", "/planner on"])
async def test_host_planner_delivery_waits_for_active_human_turn_without_interrupting(
    tmp_path: Path,
    command: str | None,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    human_started = asyncio.Event()
    release_human = asyncio.Event()
    order: list[str] = []

    async def handle_main(request: AgentRequest) -> AgentResult:
        if request.metadata.get("planner_delivery"):
            order.append("delivery_start")
            return AgentResult(
                text="Planner follow-up 1"
                if "Update one" in request.text
                else "Planner follow-up 2"
            )
        order.append("human_start")
        assert request.planner_message_handler is not None
        await request.planner_message_handler("kick planner")
        human_started.set()
        await release_human.wait()
        order.append("human_end")
        return AgentResult(text="Human reply")

    async def handle_planner(request: AgentRequest) -> AgentResult:
        assert request.planner_main_agent_handler is not None
        await request.planner_main_agent_handler("Update one")
        await request.planner_main_agent_handler("Update two")
        return AgentResult(text="")

    agent.on_main = handle_main
    agent.on_planner = handle_planner

    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        await host.receive_message(channel, _dm("owner-1", "long question", "dm-home"))
        await asyncio.wait_for(human_started.wait(), timeout=2)
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2)

        # Delivery must NOT have interrupted or started while human turn is still running.
        assert order == ["human_start"]

        human_turn = host._tasks[agent.main_requests[0].conversation_id]
        if command is not None:
            target = "dm-new-home" if command == "/planner on" else "dm-home"
            await host.receive_message(channel, _dm("owner-1", command, target))
            await _assert_stale_handoff_rejected(agent)
        release_human.set()
        await asyncio.wait_for(human_turn, timeout=2)
        if command is not None:
            assert order == ["human_start", "human_end"]
            assert ("dm-home", "Human reply") in channel.sent
            return

        assert host._planner_delivery_task is not None
        await asyncio.wait_for(host._planner_delivery_task, timeout=2)
        assert order == ["human_start", "human_end", "delivery_start", "delivery_start"]
        sent_texts = [text for chat, text in channel.sent if chat == "dm-home"]
        assert sent_texts[-3:] == ["Human reply", "Planner follow-up 1", "Planner follow-up 2"]
    finally:
        await host.stop()


async def test_host_planner_off_cancels_in_flight_and_reset_vs_new_are_isolated(
    tmp_path: Path,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    planner_started = asyncio.Event()
    block_planner = True

    async def handle_main(request: AgentRequest) -> AgentResult:
        if request.planner_message_handler is not None:
            await request.planner_message_handler(request.text)
        return AgentResult(text="ok")

    async def handle_planner(request: AgentRequest) -> AgentResult:
        del request
        if block_planner:
            planner_started.set()
            await asyncio.Future()
        return AgentResult(text="")

    agent.on_main = handle_main
    agent.on_planner = handle_planner

    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        goals_file = config.planner_dir / "GOALS.md"
        goals_file.write_text("# Goals\n- Keep me\n", encoding="utf-8")

        await host.receive_message(channel, _dm("owner-1", "start work", "dm-home"))
        await asyncio.wait_for(planner_started.wait(), timeout=2)

        # /planner off cancels the in-flight Planner turn and recovers its checkpoint.
        await host.receive_message(channel, _dm("owner-1", "/planner off", "dm-home"))
        assert agent.recovered_planner == ["planner:0"]
        assert goals_file.read_text(encoding="utf-8") == "# Goals\n- Keep me\n"

        # Re-enable and reset Planner thread: advances to planner:1 while preserving files.
        block_planner = False
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        await host.receive_message(channel, _dm("owner-1", "/planner reset", "dm-home"))
        assert goals_file.read_text(encoding="utf-8") == "# Goals\n- Keep me\n"

        agent.planner_done.clear()
        await host.receive_message(channel, _dm("owner-1", "after reset", "dm-home"))
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2)
        assert agent.planner_requests[-1].conversation_id == "planner:1"

        # /new in Home Conversation resets only Main Agent, NOT the Planner thread.
        main_id_before = agent.main_requests[-1].conversation_id
        await host.receive_message(channel, _dm("owner-1", "/new", "dm-home"))
        agent.planner_done.clear()
        await host.receive_message(channel, _dm("owner-1", "after new", "dm-home"))
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2)
        assert agent.main_requests[-1].conversation_id != main_id_before
        assert agent.planner_requests[-1].conversation_id == "planner:1"
    finally:
        await host.stop()


@pytest.mark.parametrize("command", ["/planner on", "/planner reset"])
async def test_lifecycle_change_cancels_spawned_delivery_turn(tmp_path: Path, command: str) -> None:
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    delivery_started = asyncio.Event()
    delivery_cancelled = asyncio.Event()
    progress_suppressed = asyncio.Event()

    async def handle_main(request: AgentRequest) -> AgentResult:
        assert request.metadata.get("planner_delivery")
        delivery_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            delivery_cancelled.set()
            assert request.message_handler is not None
            if not (await request.message_handler("Stale progress")).success:
                progress_suppressed.set()
        return AgentResult(text="Stale final reply")

    async def handle_planner(request: AgentRequest) -> AgentResult:
        assert request.planner_main_agent_handler is not None
        await request.planner_main_agent_handler("Start delivery")
        await request.planner_main_agent_handler("Leave a second delivery queued")
        return AgentResult(text="")

    agent.on_main = handle_main
    agent.on_planner = handle_planner
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path), agent=agent, channels=[channel]
    )
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-old"))
        assert host.enqueue_planner_event(PlannerEvent(source="wake", text="Dispatch"))
        await asyncio.wait_for(delivery_started.wait(), timeout=2)

        rebound = command == "/planner on"
        await host.receive_message(
            channel, _dm("owner-1", command, "dm-new" if rebound else "dm-old")
        )
        assert delivery_cancelled.is_set()
        assert progress_suppressed.is_set()
        assert len(agent.main_requests) == 1
        assert not any("Stale" in text for _, text in channel.sent)
        assert planner_thread_id(host.planner_state) == ("planner:0" if rebound else "planner:1")
    finally:
        await host.stop()


async def _queue_planner_delivery(request: AgentRequest) -> AgentResult:
    assert request.planner_main_agent_handler is not None
    await request.planner_main_agent_handler("Planner update")
    return AgentResult(text="")


@pytest.mark.parametrize("blocked", [False, True], ids=["owner-interrupt", "blocked-home"])
async def test_planner_delivery_survives_busy_home(tmp_path: Path, *, blocked: bool) -> None:
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    delivery_started = asyncio.Event()

    async def handle_main(request: AgentRequest) -> AgentResult:
        if not request.metadata.get("planner_delivery"):
            return AgentResult(text="Owner reply")
        assert "Planner update" in request.text
        if not blocked and not delivery_started.is_set():
            delivery_started.set()
            await asyncio.Future()
        return AgentResult(text="Planner reply")

    agent.on_main = handle_main
    agent.on_planner = _queue_planner_delivery
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path),
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0,
    )
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on"))
        if blocked:
            home = host.planner_state.home
            assert home is not None
            host._blocked.add(home.conversation_root)
        assert host.enqueue_planner_event(PlannerEvent(source="wake", text="Dispatch"))
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2)
        assert host._planner_delivery_task is not None
        if blocked:
            await asyncio.wait_for(host._planner_delivery_task, timeout=2)
            assert not agent.main_requests
            await host.receive_message(channel, _dm("owner-1", "/new"))
        else:
            await asyncio.wait_for(delivery_started.wait(), timeout=2)
            await host.receive_message(channel, _dm("owner-1", "Owner follow-up"))
        assert host._planner_delivery_task is not None
        await asyncio.wait_for(host._planner_delivery_task, timeout=2)
        if not blocked and (owner_turn := host._tasks.get(agent.main_requests[0].conversation_id)):
            await asyncio.wait_for(owner_turn, timeout=2)
        replies = [text for _, text in channel.sent if text in {"Owner reply", "Planner reply"}]
        assert replies == (["Planner reply"] if blocked else ["Owner reply", "Planner reply"])
    finally:
        await host.stop()


@pytest.mark.parametrize("command", ["/planner off", "/planner reset"])
async def test_main_background_result_reaches_home_after_planner_delivery(
    tmp_path: Path, command: str
) -> None:
    channel = _operator_channel("owner-1")

    class Agent(_PlannerCapableAgent):
        background = BackgroundSubagents()

    agent = Agent()

    async def handle_main(request: AgentRequest) -> AgentResult:
        if request.metadata.get("background_delivery"):
            assert "planner_delivery" not in request.metadata
            results = agent.background.results(request.conversation_id)
            assert list(results.values()) == ["Main worker finished"]
            agent.background.acknowledge(results)
            return AgentResult(text="Main worker finished")
        if request.metadata.get("planner_delivery"):
            agent.delivery_done.set()
        return AgentResult(text="OK")

    agent.on_planner = _queue_planner_delivery
    agent.on_main = handle_main
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path), agent=agent, channels=[channel]
    )
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on"))
        await host.receive_message(channel, _dm("owner-1", "Start a background task"))
        assert host.enqueue_planner_event(PlannerEvent(source="wake", text="Dispatch"))
        await asyncio.wait_for(agent.delivery_done.wait(), timeout=2)
        assert host._planner_delivery_task is not None
        await asyncio.wait_for(host._planner_delivery_task, timeout=2)
        owner = agent.main_requests[0].conversation_id
        assert agent.background.deliver(owner, "worker", "Main worker finished")

        await host.receive_message(channel, _dm("owner-1", command))
        await host._dispatch_background_results()
        if follow_up := host._tasks.get(owner):
            await asyncio.wait_for(follow_up, timeout=2)

        assert ("dm-home", "Main worker finished") in channel.sent
    finally:
        await host.stop()


@pytest.mark.parametrize("chat", ["dm-home", "dm-other"])
async def test_background_delivery_receipts_require_bound_home(tmp_path: Path, chat: str) -> None:
    channel = _operator_channel("owner-1")

    class Agent(_PlannerCapableAgent):
        background = BackgroundSubagents()

    agent = Agent()
    reply: list[str] = []
    received = asyncio.Event()

    async def handle_main(request: AgentRequest) -> AgentResult:
        if request.metadata.get("background_delivery"):
            results = agent.background.results(request.conversation_id)
            agent.background.acknowledge(results)
            with _planner_home_scope(request):
                reply.append(await message_planner.ainvoke({"message": "Audit worker finished."}))
        return AgentResult(text="")

    async def handle_planner(request: AgentRequest) -> AgentResult:
        assert "Audit worker finished." in request.text
        received.set()
        return AgentResult(text="")

    agent.on_main = handle_main
    agent.on_planner = handle_planner
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path),
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0,
    )
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        await host.receive_message(channel, _dm("owner-1", "Start worker", chat))
        await asyncio.wait_for(asyncio.gather(*host._tasks.values()), timeout=2)
        owner = agent.main_requests[0].conversation_id
        assert agent.background.deliver(owner, "worker", "Audit worker finished.")
        await host._dispatch_background_results()
        await asyncio.wait_for(host._tasks[owner], timeout=2)
        if chat == "dm-home":
            assert reply == ["Queued message for Planner."]
            await asyncio.wait_for(received.wait(), timeout=2)
        else:
            assert reply == ["Planner is unavailable in this conversation."]
            assert not agent.planner_requests
        assert not any("Audit worker finished." in text for _, text in channel.sent)
    finally:
        await host.stop()


@pytest.mark.parametrize("finish_before_retry", [False, True])
async def test_planner_off_retry_recovers_timed_out_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, finish_before_retry: bool
) -> None:
    channel = _operator_channel("owner-1")
    release = asyncio.Event()
    retry_waiting = asyncio.Event()

    agent = _PlannerCapableAgent()

    async def handle_main(request: AgentRequest) -> AgentResult:
        if not request.metadata.get("planner_delivery"):
            return AgentResult(text="Main is available")
        agent.delivery_done.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await release.wait()
        return AgentResult(text="Stale delivery")

    agent.on_main = handle_main
    agent.on_planner = _queue_planner_delivery
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path), agent=agent, channels=[channel]
    )
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on"))
        assert host.enqueue_planner_event(PlannerEvent(source="wake", text="Dispatch"))
        await asyncio.wait_for(agent.delivery_done.wait(), timeout=2)
        owner = agent.main_requests[0].conversation_id
        delivery = host._tasks[owner]
        off = _dm("owner-1", "/planner off")

        monkeypatch.setattr("deepagents_talon.host._CANCEL_TIMEOUT_SECONDS", 0.02)
        await host.receive_message(channel, off)
        assert host.planner_state.enabled
        assert "Could not stop all Planner work" in channel.sent[-1][1]
        assert not delivery.done()
        assert not agent.recovered_main

        monkeypatch.setattr("deepagents_talon.host._CANCEL_TIMEOUT_SECONDS", 2)
        cancel_turns = host._cancel_planner_delivery_turns

        async def observe_retry() -> bool:
            retry_waiting.set()
            return await cancel_turns()

        monkeypatch.setattr(host, "_cancel_planner_delivery_turns", observe_retry)
        if finish_before_retry:
            release.set()
            await asyncio.wait_for(delivery, timeout=2)
        async with asyncio.TaskGroup() as group:
            group.create_task(host.receive_message(channel, off))
            await asyncio.wait_for(retry_waiting.wait(), timeout=2)
            release.set()

        assert not host.planner_state.enabled
        assert agent.recovered_main == [owner]
        assert not any(text == "Stale delivery" for _, text in channel.sent)
        await host.receive_message(channel, _dm("owner-1", "Continue in Home"))
        await asyncio.wait_for(host._tasks[owner], timeout=2)
        assert ("dm-home", "Main is available") in channel.sent
    finally:
        release.set()
        await host.stop()


@pytest.mark.parametrize("scoped_error", [False, True], ids=["results", "scoped-error"])
async def test_old_home_loses_planner_history_access_during_rebind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, scoped_error: bool
) -> None:
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    captured_search = asyncio.Event()
    release_search = asyncio.Event()
    denied: list[str] = []
    calls = {
        "search_conversations": {"source": "planner", "query": "private update"},
        "read_conversation": {"source": "planner", "session_id": "planner:0"},
        "list_conversations": {"source": "planner"},
    }
    config = TalonConfig.from_env({}, base_home=tmp_path)
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    async with open_archive(tmp_path / "history.sqlite") as archive:
        tools = {
            item.name: item
            for item in conversation_tools(
                archive, current_planner_history_scope, planner_scope=current_planner_history_scope
            )
        }
        search_page = archive.search_page

        async def paused_search(
            scope: ArchiveScope, *, query: str = "", after: str = "", limit: int = 5
        ) -> SearchPage:
            captured_search.set()
            await release_search.wait()
            if scoped_error:
                msg = "private scan position"
                raise ScanLimitError(msg, resume=42)
            return await search_page(scope, query=query, after=after, limit=limit)

        monkeypatch.setattr(archive, "search_page", paused_search)

        async def handle_main(request: AgentRequest) -> AgentResult:
            if request.text == "new home question":
                assert request.planner_message_handler is not None
                await request.planner_message_handler("Record a private update")
            else:
                with _planner_home_scope(request):
                    search = tools["search_conversations"]
                    assert "Home Conversation" in await search.ainvoke(calls[search.name])
                    denied.append("in-flight search")
                    for name, arguments in calls.items():
                        assert "Home Conversation" in await tools[name].ainvoke(arguments)
                        denied.append(name)
            return AgentResult(text="done")

        async def handle_planner(request: AgentRequest) -> AgentResult:
            await archive.record_delivery(
                PLANNER_ARCHIVE_SCOPE, request.conversation_id, "private update"
            )
            return AgentResult(text="")

        agent.on_main = handle_main
        agent.on_planner = handle_planner
        await host.start()
        try:
            await host.receive_message(channel, _dm("owner-1", "/planner on"))
            await host.receive_message(channel, _dm("owner-1", "old home question"))
            await asyncio.wait_for(captured_search.wait(), timeout=2)
            old_turn = host._tasks[agent.main_requests[0].conversation_id]
            await host.receive_message(channel, _dm("owner-1", "/planner on", "new-home"))
            await host.receive_message(channel, _dm("owner-1", "new home question", "new-home"))
            await asyncio.wait_for(agent.planner_done.wait(), timeout=2)
            page = await search_page(PLANNER_ARCHIVE_SCOPE, query="private update")
            assert any("private update" in hit["text"] for hit in page["results"])
            release_search.set()
            await asyncio.wait_for(old_turn, timeout=2)
            assert denied == ["in-flight search", *calls]
        finally:
            await host.stop()
