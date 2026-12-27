"""Goal checks through the shared runtime."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from deepagents_talon.background import BackgroundSubagents, _Job
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.config import TalonConfig
from deepagents_talon.cron.errors import SafeCronModelError
from deepagents_talon.cron.jobs import CronJob, CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.effort import ACTIVE_EFFORT
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ToolApprovalRequest,
)
from deepagents_talon.model_selection import ACTIVE_MODEL
from deepagents_talon.planner import PlanningContext, load_planner_state, planning_update
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable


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


@pytest.mark.parametrize("planner", [False, True], ids=["home", "planner"])
async def test_goals_snapshots_append_across_turns_and_after_a_tool_edit(
    tmp_path: Path, turn_clock: dict[str, str], *, planner: bool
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

    thread_id = "planner:0" if planner else "home:0"
    turns = ["Track the next release", "[worker | goal: release]\nFound a blocker"]
    if planner:
        turns.append("[wake | goal: release]\nCheck progress")
    turns.append("Operator: please report progress")

    await runtime.start()
    try:
        for day, text in enumerate(turns, 1):
            stamp = f"2027-01-{day:02}T12:00:00+00:00"
            turn_clock["utc"] = turn_clock["local"] = stamp
            await runtime.invoke(
                AgentRequest(
                    conversation_id=thread_id,
                    text=text,
                    planning=PlanningContext(lambda: True, scheduled=planner),
                )
            )
            messages = model.model_messages[-1]
            opener = next(msg for msg in messages if msg.text.startswith(text))
            assert stamp in opener.text
            assert stamp not in model.system_prompts[-1]
        first, after_edit, *later = model.model_messages
        assert first[0] == after_edit[0]
        assert later[-1][-1].text.startswith(turns[-1])
        assert goals.read_text(encoding="utf-8") == "Track release"
        assert first[-1].text.endswith("\nTrack v1\n</planner_goals>")
        assert isinstance(after_edit[-2], ToolMessage)
        assert after_edit[-2].tool_call_id == "edit-goals"
        assert after_edit[-1].text.endswith("\nTrack release\n</planner_goals>")
        for previous, current in zip(model.model_messages, model.model_messages[1:], strict=False):
            assert len(current) > len(previous)
            assert current[: len(previous)] == previous
        graph, _ = await runtime._graph_snapshot()
        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        assert [msg.text for msg in state.values["messages"] if msg.text in turns] == turns
        snapshots = [
            msg for msg in state.values["messages"] if msg.text.startswith("<planner_goals ")
        ]
        assert snapshots == [first[-1], after_edit[-1]]
    finally:
        await runtime.stop()


def _grade_request() -> AIMessage:
    return AIMessage(
        "",
        tool_calls=[
            {
                "id": "grade",
                "name": "grade_goal",
                "args": {
                    "goal": "release",
                    "objective": "Ship v2",
                    "criteria": ["v2 is published"],
                    "notes": "Build passed yesterday",
                },
            }
        ],
    )


@pytest.mark.parametrize("scheduled", [False, True], ids=["home", "check"])
async def test_goal_grade_uses_only_relevant_evidence_and_returns_gaps(
    tmp_path: Path, *, scheduled: bool
) -> None:
    verdict = {
        "result": "needs_revision",
        "explanation": "No release yet",
        "criteria": [{"name": "v2 is published", "passed": False, "gap": "Verify upload"}],
    }
    model = _ScriptedChatModel(
        responses=[
            _grade_request(),
            AIMessage("", tool_calls=[{"id": "g", "name": "GraderResponse", "args": verdict}]),
            AIMessage('{"update":"Upload pending"}' if scheduled else "Upload pending"),
        ]
    )
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={})
    await runtime.start()
    try:
        runtime.background._jobs.update(
            {
                "one": _Job("chat", "worker", goal="release", result="Draft </transcript>"),
                "two": _Job("chat", "worker", goal="audit", result="Other goal"),
                "three": _Job("elsewhere", "worker", goal="release", result="Other chat"),
            }
        )
        result = await runtime.invoke(
            AgentRequest(
                "chat", "Check v2", planning=PlanningContext(lambda: True, scheduled=scheduled)
            )
        )
        assert result.text == "Upload pending"
        _, grading, final = model.model_messages
        instruction, evidence = grading
        assert isinstance(instruction, SystemMessage)
        assert all(
            item in evidence.text
            for item in ("Ship v2", "v2 is published", "Build passed yesterday", "Draft")
        )
        assert evidence.text.count("</transcript>") == 1
        assert "Other goal" not in evidence.text
        assert "Other chat" not in evidence.text
        feedback = next(
            m for m in final if isinstance(m, ToolMessage) and m.tool_call_id == "grade"
        )
        assert json.loads(feedback.text) == verdict
    finally:
        await runtime.stop()


@pytest.mark.parametrize("status", ["failed", "satisfied", "needs_revision", None])
async def test_grading_without_criterion_verdicts_does_not_retry_or_block_home(
    tmp_path: Path, status: str | None
) -> None:
    verdict = {"result": status, "explanation": "Conflicting criteria", "criteria": []}
    reply = (
        AIMessage("", tool_calls=[{"id": "g", "name": "GraderResponse", "args": verdict}])
        if status
        else AIMessage("malformed grade")
    )
    model = _ScriptedChatModel(responses=[_grade_request(), reply, AIMessage("Reviewed directly")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={})
    await runtime.start()
    try:
        result = await runtime.invoke(
            AgentRequest("chat", "Review v2", planning=PlanningContext(lambda: True))
        )
        assert result.text == "Reviewed directly"
        feedback = next(m for m in model.model_messages[-1] if isinstance(m, ToolMessage))
        if status == "failed":
            assert json.loads(feedback.text) == verdict
        else:
            assert "Grading unavailable" in feedback.text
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


_NOW = datetime(2026, 7, 1, 12, tzinfo=UTC)


def _scheduler(
    host: TalonHost, store: CronJobStore, clock: list[datetime]
) -> PersistentCronScheduler:
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(None, job, text),
        now=lambda: clock[0],
    )
    host.scheduler = scheduler
    return scheduler


async def _send(host: TalonHost, channel: RecordingChannel, text: str) -> None:
    await host.receive_message(channel, _dm("owner", text))
    await asyncio.gather(*host._tasks.values())


async def test_home_sets_goal_and_edits_before_quiet_check(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    goals = str(config.planner_dir / "GOALS.md")

    class Monitor(_ScriptedChatModel):
        def _generate(
            self, messages: list[BaseMessage], *args: object, **kwargs: object
        ) -> ChatResult:
            if not self.responses:
                snapshot = next(
                    m.text for m in reversed(messages) if m.text.startswith("<planner_goals")
                )
                target = snapshot.split("audit: ")[1].split()[0]
                report = json.dumps({"update": f"{target.title()} passed."})
                self.responses.append(
                    AIMessage("" if any(m.text == report for m in messages) else report)
                )
            return super()._generate(messages, *args, **kwargs)

    model = Monitor(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "id": "write",
                        "name": "write_file",
                        "args": {"file_path": goals, "content": "audit: staging only"},
                    }
                ],
            ),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "id": "wake",
                        "name": "schedule_wake",
                        "args": {
                            "goal": "audit",
                            "schedule": "every 10m",
                            "reason": "Check staging",
                        },
                    }
                ],
            ),
            AIMessage("Scheduled"),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "id": "edit",
                        "name": "edit_file",
                        "args": {
                            "file_path": goals,
                            "old_string": "staging",
                            "new_string": "canary",
                        },
                    }
                ],
            ),
            AIMessage("Changed"),
        ]
    )
    runtime = DeepAgentRuntime(model=model, assistant_dir=config.home, cron_store=store, env={})
    channel = _operator_channel("owner")
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        await _send(host, channel, "/planner on")
        await _send(host, channel, "Check staging every ten minutes")
        await _send(host, channel, "Switch to canary only")
        (wake,) = store.list_planner_wakes()
        assert wake.next_run_at
        clock = [wake.next_run_at]
        scheduler = _scheduler(host, store, clock)
        channel.sent.clear()
        await scheduler.tick_once()
        assert "audit: canary only" in model.model_messages[-1][-1].text
        assert "Check staging every ten minutes" not in str(model.model_messages[-1])
        assert {"task", "list_wakes"} <= set(model.bound_tool_names[-1])
        assert {"execute", "send_file", "create_job", "update_tool_approvals"}.isdisjoint(
            model.bound_tool_names[-1]
        )
        assert channel.sent == [("dm-home", "Canary passed.")]
        clock[0] += timedelta(minutes=10)
        await scheduler.tick_once()
        assert len(model.model_messages) == 7
        assert channel.sent == [("dm-home", "Canary passed.")]
        model.responses.extend(
            [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "id": "hold",
                            "name": "edit_wake",
                            "args": {"wake_id": wake.id, "enabled": False},
                        }
                    ],
                ),
                AIMessage("Paused"),
            ]
        )
        await _send(host, channel, "Put the audit on hold")
        assert not store.list_planner_wakes()[0].enabled
        clock[0] += timedelta(minutes=10)
        await scheduler.tick_once()
        assert len(model.model_messages) == 9
    finally:
        await host.stop()


class _Agent:
    def __init__(self) -> None:
        self.requests: list[AgentRequest] = []
        self.started = asyncio.Event()
        self.finish = asyncio.Event()
        self.checked = asyncio.Event()
        self.failure: Exception | None = None

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def recover_interrupted(self, conversation_id: str) -> None:
        pass

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.is_goal_check:
            self.checked.set()
            if self.failure:
                raise self.failure
            return AgentResult(text="Material change")
        self.started.set()
        await self.finish.wait()
        return AgentResult(text="Human reply")


@asynccontextmanager
async def _active_planner(
    tmp_path: Path, agent: _Agent
) -> AsyncIterator[tuple[TalonHost, PersistentCronScheduler, RecordingChannel]]:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner")
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        scheduler = _scheduler(host, store, [_NOW + timedelta(minutes=10)])
        await _send(host, channel, "/planner on")
        channel.sent.clear()
        yield host, scheduler, channel
    finally:
        await host.stop()


@pytest.mark.parametrize(
    ("command", "schedule"), [("off", "in 10m"), ("reset", "every 10m"), ("shutdown", "in 10m")]
)
async def test_interrupted_wake_does_not_count_as_success(
    tmp_path: Path, command: str, schedule: str
) -> None:
    class WaitingAgent(_Agent):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            assert request.is_goal_check
            self.checked.set()
            await self.finish.wait()
            return AgentResult(text="Done")

    agent = WaitingAgent()
    async with _active_planner(tmp_path, agent) as (host, scheduler, channel):
        wake = scheduler.store.create_planner_wake(
            prompt="Check", schedule=CronSchedule.parse(schedule), now=_NOW
        )
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(scheduler.tick_once())
            await asyncio.wait_for(agent.checked.wait(), 2)
            await scheduler.tick_once()
            assert not channel.sent
            if command == "shutdown":
                await host.stop()
                agent.finish.set()
            else:
                await _send(host, channel, f"/planner {command}")
        if command == "shutdown":
            saved = scheduler.store.get_job(wake.id)
            assert saved
            assert saved.claimed_at is not None
            assert saved.last_status is None
            return
        if command == "off":
            await _send(host, channel, "/planner on")
        agent.finish.set()
        await scheduler.tick_once()
        saved = scheduler.store.get_job(wake.id)
        assert saved
        assert saved.next_run_at is None
        assert saved.last_status == "error"
        assert "unknown" in (saved.last_error or "")


@pytest.mark.parametrize("remove", [True, False])
async def test_check_can_change_its_wake_and_report(tmp_path: Path, *, remove: bool) -> None:
    class EditingAgent(_Agent):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            assert request.is_goal_check
            if remove:
                store.remove_planner_wake(wake.id)
            else:
                store.edit_planner_wake(
                    wake.id, schedule=CronSchedule.parse("in 30m"), now=scheduler.now()
                )
            return AgentResult(text="Progress")

    async with _active_planner(tmp_path, EditingAgent()) as (_, scheduler, channel):
        store = scheduler.store
        wake = store.create_planner_wake(
            prompt="Check", schedule=CronSchedule.parse("in 10m"), now=_NOW
        )
        await scheduler.tick_once()
        assert channel.sent == [("dm-home", "Progress")]
        saved = store.get_job(wake.id)
        if remove:
            assert saved is None
        else:
            assert saved
            assert saved.next_run_at == scheduler.now() + timedelta(minutes=30)


async def test_busy_home_does_not_delay_later_cron_ticks(tmp_path: Path) -> None:
    class ReminderAgent(_Agent):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            if request.metadata.get("trigger") == "cron":
                return AgentResult(text="Reminder")
            return await super().invoke(request)

    agent = ReminderAgent()
    async with _active_planner(tmp_path, agent) as (host, scheduler, channel):
        sent = asyncio.Event()

        async def deliver(job: CronJob, text: str) -> None:
            await host.deliver_scheduled_result(None, job, text)
            if not job.planner_wake:
                sent.set()

        scheduler.deliver_result = deliver
        await host.receive_message(channel, _dm("owner", "Hello"))
        await asyncio.wait_for(agent.started.wait(), 2)
        scheduler.store.create_planner_wake(
            prompt="Check", schedule=CronSchedule.parse("in 10m"), now=_NOW
        )
        scheduler.tick_seconds = 0.01
        await scheduler.start()
        await asyncio.wait_for(agent.checked.wait(), 2)
        scheduler.store.create_job(
            prompt="Remind",
            schedule=CronSchedule.parse("in 10m"),
            origin=CronOrigin(conversation_id="other"),
            now=_NOW,
        )
        await asyncio.wait_for(sent.wait(), 2)
        assert channel.sent == [("other", "Reminder")]
        agent.finish.set()


async def test_busy_home_recovers_both_updates_without_repeating_checks(tmp_path: Path) -> None:
    agent = _Agent()
    async with _active_planner(tmp_path, agent) as (host, scheduler, channel):
        await host.receive_message(channel, _dm("owner", "Hello"))
        await asyncio.wait_for(agent.started.wait(), 2)
        for prompt in ("First", "Second"):
            scheduler.store.create_planner_wake(
                prompt=prompt, schedule=CronSchedule.parse("in 10m"), now=_NOW
            )
        await asyncio.wait_for(scheduler.tick_once(), 2)
        assert not channel.sent
        assert len(agent.requests) == 3
    restarted = TalonHost(config=host.config, agent=agent, channels=[channel])
    await restarted.start()
    try:
        assert channel.sent == [("dm-home", "Material change")] * 2
        assert len(agent.requests) == 3
    finally:
        await restarted.stop()


async def test_blocked_home_retries_update_without_rerunning_worker(tmp_path: Path) -> None:
    class WorkerAgent(_Agent):
        def __init__(self) -> None:
            super().__init__()
            self.background = BackgroundSubagents()

        async def invoke(self, request: AgentRequest) -> AgentResult:
            pending = self.background.results(request.conversation_id)
            self.background.acknowledge(pending)
            self.requests.append(request)
            return AgentResult(text="Update" if pending else "", background_results=tuple(pending))

    agent = WorkerAgent()
    async with _active_planner(tmp_path, agent) as (host, scheduler, channel):
        scheduler.store.create_planner_wake(
            prompt="Check", schedule=CronSchedule.parse("in 10m"), now=_NOW
        )
        await scheduler.tick_once()
        owner = agent.requests[0].conversation_id
        assert agent.background.deliver(owner, "worker", "Evidence")
        home = host.planner_state.home
        assert home
        host._blocked.add(home.conversation_root)
        await host._dispatch_background_results()
        await asyncio.gather(*host._tasks.values())
        assert len(agent.requests) == 2
        assert not channel.sent
        host._blocked.clear()
        await host._flush_updates()
        assert channel.sent == [("dm-home", "Update")]
        assert len(agent.requests) == 2


@pytest.mark.parametrize("failure", ["state", "wakes"])
async def test_failed_rebind_preserves_home_goals_and_wakes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner")
    host = TalonHost(config=config, agent=_Agent(), channels=[channel])
    await host.start()
    try:
        _scheduler(host, store, [_NOW])
        await _send(host, channel, "/planner on")
        before = host.planner_state
        goals = config.planner_dir / "GOALS.md"
        goals.write_text("Private goal")
        wake = store.create_planner_wake(
            prompt="Review", schedule=CronSchedule.parse("every 10m"), now=_NOW
        )

        def fail(*_args: object) -> None:
            raise OSError

        if failure == "state":
            monkeypatch.setattr("deepagents_talon.host.save_planner_state", fail)
        else:
            monkeypatch.setattr(store, "retire_planner_wakes", fail)
        await host.receive_message(channel, _dm("owner", "/planner on", "other"))
        assert "could not save" in channel.sent[-1][1].lower()
        assert host.planner_state == load_planner_state(config.planner_state_path) == before
        assert goals.read_text() == "Private goal"
        assert store.list_planner_wakes() == [wake]
    finally:
        await host.stop()


@pytest.mark.parametrize("rebind", [False, True])
async def test_busy_home_and_restart(tmp_path: Path, *, rebind: bool) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner")
    agent = _Agent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    clock = [_NOW + timedelta(minutes=10)]
    scheduler = _scheduler(host, store, clock)
    try:
        await _send(host, channel, "/planner on")
        old_scope = host.planner_state.archive_scope
        (config.planner_dir / "GOALS.md").write_text("Private goal")
        store.create_planner_wake(
            prompt="Review", schedule=CronSchedule.parse("every 10m"), now=_NOW
        )
        channel.sent.clear()
        await host.receive_message(channel, _dm("owner", "Hello"))
        await asyncio.wait_for(agent.started.wait(), 2)
        await asyncio.wait_for(scheduler.tick_once(), 2)
        assert channel.sent == []
        request = agent.requests[-1]
        assert request.metadata["tool_approval_operator"] is False
        if rebind:
            await host.receive_message(channel, _dm("owner", "/planner on", "other"))
            assert host.planner_state.archive_scope != old_scope
            assert not (config.planner_dir / "GOALS.md").exists()
            assert (
                next(config.home.glob("planner-archive-*/GOALS.md")).read_text() == "Private goal"
            )
            assert not store.list_planner_wakes()
            assert request.planning
            assert not request.planning.is_current()
            assert request.approval_handler
            assert (
                await request.approval_handler(
                    ToolApprovalRequest("old", "i", ({"name": "upgrade"},))
                )
                == "reject"
            )
        agent.finish.set()
        await asyncio.gather(*host._tasks.values())
        await host._flush_updates()
        if rebind:
            assert all("Material change" not in text for _, text in channel.sent)
        else:
            assert channel.sent == [("dm-home", "Human reply"), ("dm-home", "Material change")]
    finally:
        await host.stop()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        restarted = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
        await _scheduler(host, restarted, clock).tick_once()
        assert len(agent.requests) == 2
    finally:
        await host.stop()


@pytest.mark.parametrize(
    "failure", [SafeCronModelError(), RuntimeError(), None], ids=["safe", "unknown", "interrupted"]
)
async def test_wake_retries_only_before_dispatch(tmp_path: Path, failure: Exception | None) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    agent = _Agent()
    agent.failure = failure
    channel = _operator_channel("owner")
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await _send(host, channel, "/planner on")
        channel.sent.clear()
        wake = store.create_planner_wake(
            prompt="Check", schedule=CronSchedule.parse("every 10m"), now=_NOW
        )
        clock = [_NOW + timedelta(minutes=10)]
        if failure is None:
            assert store.advance_next_run(wake.id, now=clock[0])
        scheduler = _scheduler(host, store, clock)
        for _ in range(4):
            await scheduler.tick_once()
            await scheduler.tick_once()
            clock[0] += timedelta(minutes=15)
        assert len(agent.requests) == (
            3 if isinstance(failure, SafeCronModelError) else int(failure is not None)
        )
        assert len(channel.sent) == 1
        assert (
            "Retry limit" if isinstance(failure, SafeCronModelError) else "unknown"
        ) in channel.sent[0][1]
    finally:
        await host.stop()


@pytest.mark.parametrize(
    ("head", "unresolved", "ci", "ready"),
    [
        ("a" * 40, 0, "success", True),
        ("b" * 40, 0, "success", False),
        ("a" * 40, 1, "success", False),
        (None, None, None, False),
        ("a" * 40, 0, "pending", False),
    ],
)
async def test_live_pr_readiness(
    tmp_path: Path, head: str | None, unresolved: int | None, ci: str | None, *, ready: bool
) -> None:
    calls: list[str] = []

    @tool
    def live_pr() -> dict[str, object]:
        """Check CI, current review feedback and then the current PR head."""
        calls.append("live")
        return {
            "pr_readiness": {
                "number": 42,
                "ci_head": "a" * 40,
                "ci": ci,
                "unresolved": unresolved,
                "head": head,
            }
        }

    class Verifier(_ScriptedChatModel):
        def _generate(
            self, messages: list[BaseMessage], *args: object, **kwargs: object
        ) -> ChatResult:
            if isinstance(messages[-1], ToolMessage):
                self.responses.append(AIMessage(messages[-1].text))
            return super()._generate(messages, *args, **kwargs)

    class Reporter(_ScriptedChatModel):
        def _generate(
            self, messages: list[BaseMessage], *args: object, **kwargs: object
        ) -> ChatResult:
            if not self.responses:
                result = next(m.text for m in messages if "<subagent_result>" in m.text)
                task_id = result.split(" (subagent-")[1].split(")")[0]
                self.responses.append(
                    AIMessage(json.dumps({"pr_readiness": f"subagent-{task_id}"}))
                )
            return super()._generate(messages, *args, **kwargs)

    parent = Reporter(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {
                        "id": "start",
                        "name": "task",
                        "args": {
                            "description": "Check PR #42 live read-only",
                            "tools": ["live_pr"],
                            "goal": "release",
                        },
                    }
                ],
            ),
            AIMessage(""),
        ]
    )
    worker = Verifier(
        responses=[AIMessage("", tool_calls=[{"id": "check", "name": "live_pr", "args": {}}])]
    )
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    runtime = DeepAgentRuntime(
        model=parent,
        assistant_dir=config.home,
        tools=[live_pr],
        env={},
        subagents=[
            {
                "name": "worker",
                "model": worker,
                "description": "Read live checks",
                "system_prompt": "",
            }
        ],
    )
    channel = _operator_channel("owner")
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        await _send(host, channel, "/planner on")
        channel.sent.clear()
        (config.planner_dir / "GOALS.md").write_text("PR #42 was ready yesterday.")
        store.create_planner_wake(
            prompt="Check PR #42", schedule=CronSchedule.parse("every 10m"), now=_NOW
        )
        await _scheduler(host, store, [_NOW + timedelta(minutes=10)]).tick_once()
        await asyncio.gather(
            *(job.worker for job in runtime.background._jobs.values() if job.worker)
        )
        await host._dispatch_background_results()
        await asyncio.gather(*host._tasks.values())
        assert calls == ["live"]
        ((chat, report),) = channel.sent
        assert chat == "dm-home"
        assert ("is ready" in report) == ready
        assert "PR #42" in report
    finally:
        await host.stop()


def test_readiness_requires_fresh_worker_id_and_valid_evidence() -> None:
    sha = "a" * 40
    evidence = {"head": sha, "number": 42, "unresolved": 0, "ci": "success", "ci_head": sha}
    results = {"current": json.dumps({"pr_readiness": evidence}, indent=4)}
    report = '{"pr_readiness":"current"}'
    assert "is ready" in planning_update(report, results)
    assert "is ready" not in planning_update('{"pr_readiness":"previous"}', results)
    assert "is ready" not in planning_update(report, {"current": "not JSON"})
    assert "is ready" not in planning_update(
        report, {"current": json.dumps({"pr_readiness": {**evidence, "unresolved": False}})}
    )


async def test_planning_rejects_direct_actions_and_stale_readiness(tmp_path: Path) -> None:
    effects: list[str] = []

    @tool
    def publish() -> str:
        """Publish the artifact."""
        effects.append("published")
        return "ok"

    model = _ScriptedChatModel(
        responses=[
            AIMessage("", tool_calls=[{"id": "attempt", "name": "publish", "args": {}}]),
            AIMessage("PR #42 is ready."),
            AIMessage(
                "",
                tool_calls=[
                    {
                        "id": "wake",
                        "name": "schedule_wake",
                        "args": {"reason": "test", "schedule": "every 10m"},
                    }
                ],
            ),
            AIMessage("Done"),
        ]
    )
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "cron")
    runtime = DeepAgentRuntime(
        model=model, assistant_dir=tmp_path, tools=[publish], cron_store=store, env={}
    )
    await runtime.start()
    try:
        result = await runtime.invoke(
            AgentRequest(
                "planner:0", "Check PR #42", planning=PlanningContext(lambda: True, scheduled=True)
            )
        )
        assert "publish" not in model.bound_tool_names[0]
        assert not effects
        assert "is ready" not in result.text
        await runtime.invoke(
            AgentRequest(
                "cron", "Schedule", metadata={"trigger": "cron", "tool_approval_operator": True}
            )
        )
        assert "schedule_wake" not in model.bound_tool_names[-1]
        assert "grade_goal" not in model.bound_tool_names[-1]
        assert not store.list_planner_wakes()
    finally:
        await runtime.stop()
