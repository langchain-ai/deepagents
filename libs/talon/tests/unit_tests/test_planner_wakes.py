"""Unit tests for direct Planner Wakes and fixed-window event coalescing."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables.config import set_config_context
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from langsmith import trace, tracing_context

from deepagents_talon.config import TalonConfig
from deepagents_talon.cron.errors import CronJobError
from deepagents_talon.cron.jobs import CronJob, CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.cron.tools import CronTools, PlannerWakeTools
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.mcp import ELICITATION_INTERRUPT_TYPE
from deepagents_talon.pairing import sender_jobs
from deepagents_talon.planner import (
    PlannerEvent,
    PlannerRunner,
    format_planner_status,
    load_planner_state,
)
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_planner_handoff import (
    _dm,
    _operator_channel,
    _PlannerCapableAgent,
    _ScriptedChatModel,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import ChatResult
    from langchain_core.runnables import RunnableConfig


def _store(tmp_path: Path) -> CronJobStore:
    return CronJobStore(assistant_id="talon", cron_dir=tmp_path / "cron")


def test_planner_wakes_crud_goal_tagging_and_user_cron_isolation(tmp_path: Path) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    user_origin = CronOrigin(conversation_id="dm-home", channel="slack", sender_id="owner-1")
    user_tools = CronTools(store=store, origin=lambda: user_origin)

    user_job = store.create_job(
        prompt="User morning brief",
        schedule=CronSchedule.parse("every 1h"),
        origin=user_origin,
        name="brief",
        now=now,
    )
    wake = store.create_planner_wake(
        prompt="Check open CVE advisories",
        schedule=CronSchedule.parse("every 30m"),
        goal="cve-triage",
        name="cve-check",
        now=now,
    )

    assert wake.planner_wake is True
    assert wake.goal == "cve-triage"
    assert wake.paused_by_planner_off is False

    # User cron tools and pairing lookup never see or mutate Planner Wakes.
    assert [job["id"] for job in user_tools.list_jobs()] == [user_job.id]
    assert [job.id for job in sender_jobs(store, "slack", "owner-1")] == [user_job.id]
    with pytest.raises(CronJobError):
        store.edit_job(wake.id, origin=user_origin, enabled=False)
    with pytest.raises(CronJobError):
        store.remove_job(wake.id, origin=user_origin)

    # Planner wake listing excludes ordinary user crons and filters by goal.
    assert [w.id for w in store.list_planner_wakes()] == [wake.id]
    assert [w.id for w in store.list_planner_wakes(goal="cve-triage")] == [wake.id]
    assert store.list_planner_wakes(goal="other") == []

    # Round-trip through disk preserves planner_wake and goal fields.
    reloaded = _store(tmp_path)
    loaded_wake = reloaded.get_job(wake.id)
    assert loaded_wake is not None
    assert loaded_wake.planner_wake is True
    assert loaded_wake.goal == "cve-triage"

    # Edit and remove work for Planner Wakes, never for ordinary user crons.
    edited = reloaded.edit_planner_wake(
        wake.id,
        prompt="Check urgent advisories",
        goal="security-audit",
        enabled=False,
        now=now,
    )
    assert edited.prompt == "Check urgent advisories"
    assert edited.goal == "security-audit"
    assert edited.enabled is False

    with pytest.raises(CronJobError):
        reloaded.edit_planner_wake(user_job.id, enabled=False)
    with pytest.raises(CronJobError):
        reloaded.remove_planner_wake(user_job.id)

    removed = reloaded.remove_planner_wake(wake.id)
    assert removed.id == wake.id
    assert reloaded.list_planner_wakes() == []
    assert [j.id for j in reloaded.list_jobs(origin=user_origin)] == [user_job.id]


@pytest.mark.parametrize(
    "bad_schedule",
    [
        "in 1m",
        "in 4m",
        "every 1m",
        "every 4m",
        "at 2026-06-01 12:04 UTC",
        "cron * * * * * UTC",
        "cron */2 * * * * UTC",
        "cron 0,3 * * * * UTC",
        "cron 58,1 9,10 * * * UTC",
        "cron 58,1 0,23 * * * UTC",
    ],
)
def test_planner_wake_enforces_five_minute_minimum_spacing(
    tmp_path: Path, bad_schedule: str
) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    with pytest.raises(CronJobError, match="5 minutes"):
        store.create_planner_wake(
            prompt="Too frequent",
            schedule=CronSchedule.parse(bad_schedule),
            goal="cve-triage",
            now=now,
        )


@pytest.mark.parametrize(
    "good_schedule",
    [
        "in 5m",
        "every 5m",
        "at 2026-06-01 12:05 UTC",
        "cron */5 * * * * UTC",
        "cron 58,1 9,12 * * * UTC",
        "daily at 12:02 UTC",
    ],
)
def test_planner_wake_allows_schedules_meeting_five_minute_floor(
    tmp_path: Path, good_schedule: str
) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    wake = store.create_planner_wake(
        prompt="Valid cadence",
        schedule=CronSchedule.parse(good_schedule),
        goal="cve-triage",
        now=now,
    )
    assert wake.enabled is True
    assert wake.next_run_at is not None


@pytest.mark.parametrize(
    "schedule_text",
    [
        "cron 0,59 1,3 * * * America/New_York",
        "cron 1,30 2,3 * * * America/New_York",
        "cron 30,59 1,2 * * * Australia/Lord_Howe",
    ],
)
def test_planner_wake_rejects_short_resolved_gaps_at_spring_forward(
    tmp_path: Path, schedule_text: str
) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 1, 1, tzinfo=UTC)

    with pytest.raises(CronJobError, match="5 minutes"):
        store.create_planner_wake(
            prompt="Too frequent at spring-forward",
            schedule=CronSchedule.parse(schedule_text),
            now=now,
        )


@pytest.mark.parametrize(
    "expression",
    ["0,59 1,3 * * mon-fri", "0,5 2,3 * * *"],
)
def test_planner_wake_allows_valid_spacing_at_spring_forward(
    tmp_path: Path, expression: str
) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 1, 1, tzinfo=UTC)

    wake = store.create_planner_wake(
        prompt="Valid cadence at spring-forward",
        schedule=CronSchedule.parse(f"cron {expression} America/New_York"),
        now=now,
    )
    assert wake.next_run_at is not None


def test_planner_wake_edit_also_enforces_five_minute_spacing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    wake = store.create_planner_wake(
        prompt="Initial",
        schedule=CronSchedule.parse("every 15m"),
        goal="cve-triage",
        now=now,
    )

    with pytest.raises(CronJobError, match="5 minutes"):
        store.edit_planner_wake(
            wake.id,
            schedule=CronSchedule.parse("every 2m"),
            now=now,
        )


def test_pause_and_resume_planner_wakes_preserves_planner_paused_goals_and_user_crons(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    user_origin = CronOrigin(conversation_id="dm-home", channel="slack", sender_id="owner-1")

    user_job = store.create_job(
        prompt="User check",
        schedule=CronSchedule.parse("every 1h"),
        origin=user_origin,
        now=now,
    )
    active_wake = store.create_planner_wake(
        prompt="Active goal wake",
        schedule=CronSchedule.parse("every 30m"),
        goal="goal-a",
        now=now,
    )
    goal_paused_wake = store.create_planner_wake(
        prompt="Paused goal wake",
        schedule=CronSchedule.parse("every 30m"),
        goal="goal-b",
        now=now,
    )
    # Planner itself pauses goal-b's wake.
    store.edit_planner_wake(goal_paused_wake.id, enabled=False, now=now)

    # /planner off pauses only active Planner Wakes, leaving user crons & goal-b untouched.
    paused_count = store.pause_planner_wakes()
    assert paused_count == 1

    reloaded = _store(tmp_path)
    loaded_user = reloaded.get_job(user_job.id)
    assert loaded_user is not None
    assert loaded_user.enabled is True
    w_a = reloaded.get_job(active_wake.id)
    w_b = reloaded.get_job(goal_paused_wake.id)
    assert w_a is not None
    assert w_a.enabled is False
    assert w_a.paused_by_planner_off is True
    assert w_b is not None
    assert w_b.enabled is False
    assert w_b.paused_by_planner_off is False

    # Nothing is due for Planner Wakes while paused.
    assert [j.id for j in reloaded.due_jobs(now=now + timedelta(hours=2))] == [user_job.id]

    # /planner on resumes only goal-a, leaving goal-b paused as the Planner intended.
    resumed_count = reloaded.resume_planner_wakes()
    assert resumed_count == 1
    w_a2 = reloaded.get_job(active_wake.id)
    w_b2 = reloaded.get_job(goal_paused_wake.id)
    assert w_a2 is not None
    assert w_a2.enabled is True
    assert w_a2.paused_by_planner_off is False
    assert w_b2 is not None
    assert w_b2.enabled is False
    assert w_b2.paused_by_planner_off is False


async def test_planner_wake_tools_manage_wakes_and_enforce_spacing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    tools = {t.name: t for t in PlannerWakeTools(store=store).as_langchain_tools()}
    assert set(tools) == {"schedule_wake", "list_wakes", "edit_wake", "remove_wake"}

    created = await tools["schedule_wake"].ainvoke(
        {
            "reason": "Check PR status",
            "schedule": "every 30m",
            "goal": "release-prep",
            "name": "pr-check",
        }
    )
    assert created["goal"] == "release-prep"
    assert created["reason"] == "Check PR status"
    assert created["enabled"] is True
    assert len(created["upcoming"]) == 3

    rejected = await tools["schedule_wake"].ainvoke(
        {"reason": "Too fast", "schedule": "every 2m", "goal": "release-prep"}
    )
    assert "error" in rejected
    assert "5 minutes" in rejected["error"]

    listed = await tools["list_wakes"].ainvoke({"goal": "release-prep"})
    assert [w["id"] for w in listed["wakes"]] == [created["id"]]
    assert listed["count"] == 1
    assert (await tools["list_wakes"].ainvoke({"goal": "other"}))["count"] == 0

    edited = await tools["edit_wake"].ainvoke(
        {"wake_id": created["id"], "enabled": False, "goal": "audit"}
    )
    assert edited["enabled"] is False
    assert edited["goal"] == "audit"

    removed = await tools["remove_wake"].ainvoke({"wake_id": created["id"]})
    assert removed["id"] == created["id"]
    assert await tools["list_wakes"].ainvoke({}) == {
        "wakes": [],
        "count": 0,
        "message": "No scheduled wakes match the request.",
    }


def test_one_shot_reuses_only_matching_recurring_coverage(tmp_path: Path) -> None:
    store = _store(tmp_path)
    tools = PlannerWakeTools(store=store)
    recurring = tools.schedule_wake(reason="Check CI", schedule="every 1h", goal="pr", name="ci")
    duplicate = tools.schedule_wake(reason="Recheck", schedule="in 1h", goal=" pr ", name="ci")
    assert duplicate["id"] == recurring["id"]
    assert "edit_wake" in duplicate["note"]
    assert len(store.list_planner_wakes()) == 1
    with pytest.raises(CronJobError, match="5 minutes"):
        tools.schedule_wake(reason="Too soon", schedule="in 1m", goal="pr", name="ci")

    for goal, name in [("pr", "review"), ("other", "ci")]:
        separate = tools.schedule_wake(reason="Check", schedule="in 1h", goal=goal, name=name)
        assert separate["id"] != recurring["id"]
    tools.edit_wake(recurring["id"], enabled=False)
    replacement = tools.schedule_wake(reason="Check", schedule="in 1h", goal="pr", name="ci")
    assert replacement["id"] != recurring["id"]


async def test_empty_wakes_are_visible_in_tool_message(tmp_path: Path) -> None:
    tools = PlannerWakeTools(store=_store(tmp_path)).as_langchain_tools()
    graph = StateGraph(MessagesState).add_node("tools", ToolNode(tools))
    graph.set_entry_point("tools")
    call = AIMessage(content="", tool_calls=[{"name": "list_wakes", "args": {}, "id": "list"}])
    result = await graph.compile().ainvoke({"messages": [call]})
    message = result["messages"][-1]
    assert isinstance(message, ToolMessage)
    assert isinstance(message.content, str)
    assert json.loads(message.content) == {
        "wakes": [],
        "count": 0,
        "message": "No scheduled wakes match the request.",
    }


async def test_planner_graph_exposes_wake_tools_only_to_planner(tmp_path: Path) -> None:
    store = _store(tmp_path)
    model = _ScriptedChatModel(responses=[])
    runtime = DeepAgentRuntime(
        model=model,
        backend=FilesystemBackend(root_dir=tmp_path),
        checkpointer=InMemorySaver(),
        assistant_dir=tmp_path,
        cron_store=store,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="Schedule a check",
                metadata={"trigger": "planner"},
            )
        )
        planner_tools = set(model.bound_tool_names[-1])
        assert {"schedule_wake", "list_wakes", "edit_wake", "remove_wake"} <= planner_tools
        assert "create_job" not in planner_tools

        await runtime.invoke(
            AgentRequest(
                conversation_id="home:0",
                text="Hi",
                planner_home_check=lambda: True,
                metadata={"channel": "slack", "conversation_id": "dm-home"},
            )
        )
        main_tools = set(model.bound_tool_names[-1])
        assert "schedule_wake" not in main_tools
        assert "list_wakes" not in main_tools
    finally:
        await runtime.stop()


async def test_traced_wake_runs_planner_in_its_own_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = {
        "LANGSMITH_TRACING": "true",
        "LANGSMITH_API_KEY": "key",
        "LANGSMITH_PROJECT": "planner-test",
    }
    config = TalonConfig.from_env(env, base_home=tmp_path)
    store = _store(tmp_path)
    checkpointer = InMemorySaver()

    async def respond(_state: MessagesState, config: RunnableConfig) -> dict[str, object]:
        assert config["configurable"]["thread_id"] == "planner:0"
        assert "chat_marker" not in config["configurable"]
        interrupt({"type": ELICITATION_INTERRUPT_TYPE, "requests": [{"key": "input"}]})
        return {"messages": [AIMessage(content="done")]}

    graph = StateGraph(MessagesState).add_node("respond", respond).set_entry_point("respond")
    compiled = graph.compile(checkpointer=checkpointer)
    monkeypatch.setattr(
        DeepAgentRuntime, "_create_planner_graph", lambda *_args, **_kwargs: compiled
    )
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    runtime = DeepAgentRuntime(
        model=_ScriptedChatModel(responses=[]),
        env=env,
        assistant_dir=tmp_path,
        checkpointer=checkpointer,
        cron_store=store,
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    channel = _operator_channel("owner-1")
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    store.create_planner_wake(prompt="Check status", now=now, schedule=CronSchedule.parse("in 10m"))

    await host.start()
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(None, job, text),
        now=lambda: now + timedelta(minutes=11),
    )
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        with (
            set_config_context(
                {
                    "configurable": {
                        "thread_id": "chat",
                        "checkpoint_ns": "tools:chat",
                        "chat_marker": True,
                    }
                }
            ),
            tracing_context(enabled=True, client=client),
            trace("wake_dispatch", metadata={"revision_id": "test-revision"}) as source,
        ):
            await scheduler.tick_once()
        task = host.planner_runner._task
        assert task is not None
        await asyncio.wait_for(task, timeout=2)
        snapshot = await compiled.aget_state(
            {"configurable": {"thread_id": "planner:0", "checkpoint_ns": ""}}
        )
        assert snapshot.values["messages"][-1].content == "done"
    finally:
        await host.stop()

    await asyncio.to_thread(wait_for_all_tracers)
    runs = [call.kwargs for call in client.create_run.call_args_list]
    (root,) = [run for run in runs if run["name"] == "talon_turn"]
    assert root.get("parent_run_id") is None
    assert root["session_name"] == "planner-test"
    metadata = root["extra"]["metadata"]
    assert metadata["trigger"] == "planner"
    assert metadata["conversation_id"] == "planner:0"
    assert metadata["revision_id"] == "test-revision"
    assert metadata["planner_source_run_ids"] == [str(source.id)]
    assert [run.get("parent_run_id") for run in runs if run["name"] == "LangGraph"] == [
        root["id"],
        root["id"],
    ]


async def test_planner_runner_coalesces_events_during_fixed_window() -> None:
    batches: list[list[tuple[str, str, str | None]]] = []
    done = asyncio.Event()

    async def run_turn(events: Sequence[PlannerEvent]) -> None:
        batches.append([(e.source, e.text, e.goal) for e in events])
        done.set()

    runner = PlannerRunner(run_turn, debounce_seconds=0.1)
    try:
        runner.enqueue(PlannerEvent(source="wake", text="wake 1", goal="goal-a"))
        await asyncio.sleep(0)
        runner.enqueue(PlannerEvent(source="main_agent", text="steer"))
        runner.enqueue(PlannerEvent(source="wake", text="wake 2", goal="goal-b"))
        await asyncio.wait_for(done.wait(), timeout=1.0)
        assert batches == [
            [
                ("wake", "wake 1", "goal-a"),
                ("main_agent", "steer", None),
                ("wake", "wake 2", "goal-b"),
            ]
        ]
    finally:
        await runner.stop()


async def test_planner_runner_retry_does_not_interrupt_cancellation_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.planner._CANCEL_TIMEOUT_SECONDS", 0.05)
    started = asyncio.Event()
    release = asyncio.Event()
    recovered = asyncio.Event()

    async def run_turn(_events: Sequence[PlannerEvent]) -> None:
        started.set()
        await asyncio.Future()

    async def recover() -> None:
        await release.wait()
        recovered.set()

    runner = PlannerRunner(run_turn, on_cancelled=recover)
    try:
        runner.enqueue(PlannerEvent(source="wake", text="active"))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert not await runner.cancel_in_flight()
        assert not recovered.is_set()
        release.set()
        assert await runner.cancel_in_flight()
        assert recovered.is_set()
    finally:
        release.set()
        await runner.stop()


async def test_planner_runner_cancel_during_debounce_discards_without_running() -> None:
    seen: list[str] = []
    ran = asyncio.Event()

    async def run_turn(events: Sequence[PlannerEvent]) -> None:
        seen.extend(e.text for e in events)
        ran.set()

    runner = PlannerRunner(run_turn, debounce_seconds=0.2)
    try:
        runner.enqueue(PlannerEvent(source="wake", text="should-drop", goal="g"))
        await asyncio.sleep(0.02)
        assert await runner.cancel_in_flight() is True
        await asyncio.sleep(0.25)
        assert seen == []

        # Re-enqueuing after a cancelled debounce still runs cleanly.
        runner.enqueue(PlannerEvent(source="wake", text="after-cancel", goal="g"))
        await asyncio.wait_for(ran.wait(), timeout=1.0)
        assert seen == ["after-cancel"]
    finally:
        await runner.stop()


def _assert_recurring_coverage(text: str, stored: CronJob | None, expected: datetime) -> None:
    assert "one-shot wake provides no future follow-up" in text
    assert "recurring wake" in text
    assert "already covers the Goal" in text
    assert stored is not None
    assert stored.next_run_at == expected
    assert expected.isoformat() in text


async def test_scheduler_dispatches_planner_wake_directly_without_cron_llm_turn_or_chat_post(
    tmp_path: Path,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()

    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0.05,
    )
    delivered_to_channel: list[tuple[str, str]] = []

    async def deliver(job: CronJob, text: str) -> None:
        delivered_to_channel.append((job.id, text))
        await host.deliver_scheduled_result(None, job, text)

    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=deliver,
        now=lambda: clock[0],
    )
    await host.start()
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        sent_before = len(channel.sent)

        store.create_planner_wake(
            prompt="Check open CVEs",
            schedule=CronSchedule.parse("in 10m"),
            goal="cve-triage",
            name="cve-poll",
            now=now,
        )
        recurring = store.create_planner_wake(
            prompt="Check release blockers",
            schedule=CronSchedule.parse("every 10m"),
            goal="release-prep",
            name="release-poll",
            now=now,
        )

        # Advance clock past due time and tick once: both wakes fire and coalesce.
        clock[0] = now + timedelta(minutes=11)
        await _tick_and_wait_for_planner(scheduler, agent.planner_done)

        # Zero intermediate cron LLM calls and zero direct chat messages.
        assert agent.main_requests == []
        assert delivered_to_channel == []
        assert len(channel.sent) == sent_before

        # Single coalesced Planner turn received both wakes with their goal labels.
        assert len(agent.planner_requests) == 1
        text = agent.planner_requests[0].text
        assert "[wake | goal: cve-triage]" in text
        assert "Check open CVEs" in text
        assert "[wake | goal: release-prep]" in text
        assert "Check release blockers" in text
        _assert_recurring_coverage(text, store.get_job(recurring.id), now + timedelta(minutes=20))
        store.remove_planner_wake(recurring.id)

        # Last wake timestamp is recorded and persisted.
        assert host.planner_state.last_wake_at is not None
        reloaded = load_planner_state(config.planner_state_path)
        assert reloaded.last_wake_at == host.planner_state.last_wake_at == clock[0].isoformat()

        expired = store.create_planner_wake(
            prompt="Do not run expired work",
            schedule=CronSchedule.parse("every 5m"),
            goal="expired-goal",
            until=clock[0] + timedelta(minutes=10),
            now=clock[0],
        )
        clock[0] += timedelta(hours=1)
        await _tick_and_wait_for_planner(scheduler, agent.planner_done)
        notice = f"Job {expired.id} missed its deadline. Scheduled work stopped."
        assert delivered_to_channel == [(expired.id, notice)]
        assert "[wake | goal: expired-goal]" in agent.planner_requests[-1].text
        assert notice in agent.planner_requests[-1].text
        assert reloaded.last_wake_at == host.planner_state.last_wake_at
        assert agent.main_requests == []
        assert len(channel.sent) == sent_before
    finally:
        await host.stop()


@pytest.mark.parametrize("restart", [False, True])
async def test_unacknowledged_wakes_retry_after_interruption(
    tmp_path: Path, *, restart: bool
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    start = datetime(2026, 12, 8, 1, 50, tzinfo=UTC)
    clock = [start]

    def make_host() -> tuple[TalonHost, PersistentCronScheduler]:
        host = TalonHost(config=config, agent=agent, channels=[channel])
        scheduler = PersistentCronScheduler(
            store=CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir),
            run_job=host.run_scheduled_job,
            deliver_result=lambda job, text: host.deliver_scheduled_result(None, job, text),
            now=lambda: clock[0],
        )
        return host, scheduler

    host, scheduler = make_host()
    entered = asyncio.Event()

    async def stall(_request: AgentRequest) -> None:
        entered.set()
        await asyncio.Event().wait()

    await host.start()
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        agent.on_planner = stall
        host.enqueue_planner_event(PlannerEvent(source="main_agent", text="Already running"))
        await entered.wait()
        wakes = [
            scheduler.store.create_planner_wake(
                prompt=f"Check goal {minutes}",
                schedule=CronSchedule.parse(f"in {minutes}m"),
                now=start,
            )
            for minutes in (9, 35)
        ]
        clock[0] = start + timedelta(minutes=116)
        await scheduler.tick_once()
        await scheduler.tick_once()
        assert len(agent.planner_requests) == 1
        _assert_wakes_pending(scheduler.store, wakes, clock[0])

        if restart:
            await host.stop()
            host, scheduler = make_host()
            await host.start()
            host.scheduler = scheduler
        else:
            assert await host.planner_runner.cancel_in_flight()

        entered.clear()
        await scheduler.tick_once()
        await entered.wait()
        await scheduler.tick_once()
        assert len(agent.planner_requests) == 2
        _assert_wakes_pending(scheduler.store, wakes, clock[0])
        assert await host.planner_runner.cancel_in_flight()

        agent.on_planner = None
        await _tick_and_wait_for_planner(scheduler, agent.planner_done)
        assert len(agent.planner_requests) == 3
        _assert_wakes_acknowledged(scheduler.store, wakes, agent.planner_requests[-1], clock[0])
        await scheduler.tick_once()
        assert scheduler.store.list_planner_wakes() == []
    finally:
        await host.stop()


async def _tick_and_wait_for_planner(
    scheduler: PersistentCronScheduler, done: asyncio.Event
) -> None:
    done.clear()
    await scheduler.tick_once()
    await asyncio.wait_for(done.wait(), timeout=2)


def _assert_wakes_pending(store: CronJobStore, wakes: list[CronJob], claimed_at: datetime) -> None:
    for wake in wakes:
        pending = store.get_job(wake.id)
        assert pending is not None
        assert pending.claimed_at == claimed_at
        assert pending.next_run_at == wake.next_run_at
        assert pending.last_run_at is None


def _assert_wakes_acknowledged(
    store: CronJobStore, wakes: list[CronJob], request: AgentRequest, completed_at: datetime
) -> None:
    for wake in wakes:
        assert request.text.count(wake.prompt) == 1
        completed = store.get_job(wake.id)
        assert completed is not None
        assert completed.last_status == "ok"
        assert completed.claimed_at is None
        assert completed.last_run_at == completed_at


def test_queued_wake_respects_pause_reschedule_and_removal(tmp_path: Path) -> None:
    store = _store(tmp_path)
    start = datetime(2026, 12, 8, 1, 50, tzinfo=UTC)
    wake = store.create_planner_wake(
        prompt="Check goal", schedule=CronSchedule.parse("in 9m"), now=start
    )
    due = start + timedelta(minutes=9)
    claim = store.advance_next_run(wake.id, now=due)
    assert claim is not None
    store.pause_planner_wakes()
    assert store.pending_planner_wake(claim, now=due) is None
    store.resume_planner_wakes()
    assert store.pending_planner_wake(claim, now=due) is not None
    store.edit_planner_wake(wake.id, schedule=CronSchedule.parse("in 10m"), now=due)
    assert store.pending_planner_wake(claim, now=due) is None
    assert not store.acknowledge_planner_wakes([claim], now=due)
    later = due + timedelta(minutes=10)
    replacement = store.advance_next_run(wake.id, now=later)
    assert replacement is not None
    store.remove_planner_wake(wake.id)
    assert store.pending_planner_wake(replacement, now=later) is None
    assert not store.acknowledge_planner_wakes([replacement], now=later)


@pytest.mark.parametrize("limit", ["repeat", "until"])
def test_final_recurring_claim_allows_a_new_follow_up(tmp_path: Path, limit: str) -> None:
    store = _store(tmp_path)
    now = datetime.now(UTC).replace(microsecond=0)
    due = now - timedelta(minutes=1)
    wake = store.create_planner_wake(
        prompt="Check",
        schedule=CronSchedule.parse("every 1h"),
        name="ci",
        goal="pr",
        repeat_times=1 if limit == "repeat" else None,
        until=now + timedelta(minutes=5) if limit == "until" else None,
        now=due - timedelta(hours=1),
    )
    claim = store.advance_next_run(wake.id, now=due)
    assert claim is not None
    host = TalonHost(
        config=TalonConfig.from_env({}, base_home=tmp_path),
        agent=_PlannerCapableAgent(),
        channels=[],
    )
    assert "final occurrence" in host._planner_wake_event(claim).text
    follow_up = PlannerWakeTools(store=store).schedule_wake(
        reason="Check", schedule="in 1h", goal="pr", name="ci"
    )
    assert follow_up["id"] != wake.id


def test_wake_repeat_advances_once_on_acknowledgment(tmp_path: Path) -> None:
    store = _store(tmp_path)
    start = datetime(2026, 12, 8, 1, 50, tzinfo=UTC)
    wake = store.create_planner_wake(
        prompt="Check goal",
        schedule=CronSchedule.parse("every 5m"),
        repeat_times=2,
        goal="release",
        name="checks",
        now=start,
    )
    due = start + timedelta(minutes=5)
    claim = store.advance_next_run(wake.id, now=due)
    assert claim is not None
    reloaded = _store(tmp_path)
    retry = reloaded.advance_next_run(wake.id, now=due + timedelta(minutes=15))
    assert retry == claim
    assert claim.repeat == wake.repeat
    completed = due + timedelta(minutes=16)
    duplicate = reloaded.create_planner_wake(
        prompt="Recheck",
        schedule=CronSchedule.parse("in 5m"),
        goal="release",
        name="checks",
        now=completed,
    )
    assert duplicate == claim
    assert reloaded.acknowledge_planner_wakes([claim], now=completed)
    assert not reloaded.acknowledge_planner_wakes([claim], now=completed)
    updated = reloaded.get_job(wake.id)
    assert updated is not None
    assert updated.repeat == wake.repeat.claim()
    assert updated.next_run_at is not None
    assert updated.next_run_at > completed


def test_wake_backoff_caps_and_resets_on_acknowledgment(tmp_path: Path) -> None:
    store = _store(tmp_path)
    start = datetime(2026, 12, 8, 1, 50, tzinfo=UTC)
    wake = store.create_planner_wake(
        prompt="Check goal",
        schedule=CronSchedule.parse("every 5m"),
        goal="release",
        name="checks",
        now=start,
    )
    due = start + timedelta(minutes=5)
    for delay in (15, 30, 60, 120, 120):
        claim = store.advance_next_run(wake.id, now=due)
        assert claim is not None
        store.record_planner_wake_failure([claim], now=due, error="Model unavailable")
        due += timedelta(minutes=delay)
        store = _store(tmp_path)
        assert not store.due_jobs(now=due - timedelta(seconds=1))
        assert [job.id for job in store.due_jobs(now=due)] == [wake.id]

    assert store.acknowledge_planner_wakes([claim], now=due)
    updated = store.get_job(wake.id)
    assert updated is not None
    assert updated.next_run_at is not None
    due = updated.next_run_at
    claim = store.advance_next_run(wake.id, now=due)
    assert claim is not None
    store.record_planner_wake_failure([claim], now=due, error="Model unavailable")
    assert [job.id for job in store.due_jobs(now=due + timedelta(minutes=15))] == [wake.id]


async def test_failed_wake_waits_before_retrying(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    clock = [datetime(2026, 12, 8, 1, 50, tzinfo=UTC)]
    failed = asyncio.Event()

    async def fail(_request: AgentRequest) -> None:
        failed.set()
        msg = "private provider error detail"
        raise RuntimeError(msg)

    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(None, job, text),
        now=lambda: clock[0],
    )
    await host.start()
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        wake = store.create_planner_wake(
            prompt="Check goal", schedule=CronSchedule.parse("in 5m"), now=clock[0]
        )
        clock[0] += timedelta(minutes=5)
        agent.on_planner = fail
        await scheduler.tick_once()
        await asyncio.wait_for(failed.wait(), timeout=2)

        reloaded = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
        pending = reloaded.get_job(wake.id)
        assert pending is not None
        assert pending.last_status == "error"
        assert pending.last_error == "Planner turn failed (RuntimeError)"
        assert pending.next_run_at == wake.next_run_at
        retry_at = clock[0] + timedelta(minutes=15)
        status = format_planner_status(host.planner_state, wakes=[pending])
        assert f"retry after: {retry_at.isoformat()}" in status
        assert "last attempt failed" in status
        clock[0] = retry_at - timedelta(seconds=1)
        assert reloaded.due_jobs(now=clock[0]) == []
        assert reloaded.advance_next_run(wake.id, now=clock[0]) is None
        await scheduler.tick_once()

        clock[0] = retry_at
        agent.on_planner = None
        await _tick_and_wait_for_planner(scheduler, agent.planner_done)
        assert len(agent.planner_requests) == 2
        _assert_wakes_acknowledged(store, [wake], agent.planner_requests[-1], retry_at)
    finally:
        await host.stop()


async def test_stalled_planner_model_times_out_and_thread_can_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StalledModel(_ScriptedChatModel):
        async def _agenerate(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: object = None,
            **kwargs: object,
        ) -> ChatResult:
            if not self.responses:
                await asyncio.Event().wait()
            return self._generate(messages, stop, run_manager, **kwargs)

    monkeypatch.setattr("deepagents_talon.planner._PLANNER_MODEL_TIMEOUT_SECONDS", 0.03)
    model = StalledModel(responses=[])
    runtime = DeepAgentRuntime(
        model=model,
        env={},
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()
    try:
        request = AgentRequest(conversation_id="planner:0", text="Scheduled wake")
        with pytest.raises(RuntimeError, match="Planner model call exceeded"):
            await runtime.invoke_planner(request)
        model.responses.append(AIMessage(content="done"))
        assert (await runtime.invoke_planner(request)).text == "done"
    finally:
        await runtime.stop()


async def test_planner_off_and_on_pauses_and_resumes_only_active_planner_wakes(
    tmp_path: Path,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0.02,
    )
    await host.start()
    host.scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(channel, job, text),
        now=lambda: now,
    )
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))

        user_job = store.create_job(
            prompt="User routine",
            schedule=CronSchedule.parse("every 1h"),
            origin=CronOrigin(conversation_id="dm-home", channel="slack", sender_id="owner-1"),
            now=now,
        )
        active_wake = store.create_planner_wake(
            prompt="Active wake",
            schedule=CronSchedule.parse("every 30m"),
            goal="cve-triage",
            now=now,
        )
        paused_wake = store.create_planner_wake(
            prompt="Goal paused by planner",
            schedule=CronSchedule.parse("every 30m"),
            goal="paused-goal",
            now=now,
        )
        store.edit_planner_wake(paused_wake.id, enabled=False, now=now)

        await host.receive_message(channel, _dm("owner-1", "/planner off", "dm-home"))
        u1 = store.get_job(user_job.id)
        a1 = store.get_job(active_wake.id)
        p1 = store.get_job(paused_wake.id)
        assert u1 is not None
        assert u1.enabled is True
        assert a1 is not None
        assert a1.enabled is False
        assert p1 is not None
        assert p1.enabled is False

        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        u2 = store.get_job(user_job.id)
        a2 = store.get_job(active_wake.id)
        p2 = store.get_job(paused_wake.id)
        assert u2 is not None
        assert u2.enabled is True
        assert a2 is not None
        assert a2.enabled is True
        assert p2 is not None
        assert p2.enabled is False
    finally:
        await host.stop()


async def test_bare_planner_command_displays_wakes_grouped_by_goal_and_last_wake(
    tmp_path: Path,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0.02,
    )
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(channel, job, text),
        now=lambda: clock[0],
    )
    await host.start()
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        store.create_planner_wake(
            prompt="Check CVEs",
            schedule=CronSchedule.parse("every 30m"),
            goal="cve-triage",
            name="cve-check",
            now=now,
        )
        audit_wake = store.create_planner_wake(
            prompt="Review audit",
            schedule=CronSchedule.parse("every 1h"),
            goal="audit",
            name="audit-check",
            now=now,
        )
        store.edit_planner_wake(audit_wake.id, enabled=False, now=now)
        store.create_planner_wake(
            prompt="General check",
            schedule=CronSchedule.parse("every 2h"),
            now=now,
        )

        # Fire the cve-triage wake so last_wake_at is recorded.
        clock[0] = now + timedelta(minutes=31)
        await scheduler.tick_once()
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2.0)

        await host.receive_message(channel, _dm("owner-1", "/planner", "dm-home"))
        status = channel.sent[-1][1]
        assert "Planner: enabled." in status
        assert "Last wake:" in status
        assert "cve-triage" in status
        assert "cve-check" in status
        assert "audit" in status
        assert "paused" in status.lower()
        assert "General check" in status
    finally:
        await host.stop()


async def test_planner_wake_missed_deadline_routes_to_planner_not_chat(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = _PlannerCapableAgent()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
        planner_debounce_seconds=0.02,
    )
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(channel, job, text),
        now=lambda: clock[0],
    )
    await host.start()
    host.scheduler = scheduler
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        sent_before = len(channel.sent)

        store.create_planner_wake(
            prompt="Check PR before freeze",
            schedule=CronSchedule.parse("every 15m"),
            goal="release-prep",
            until=now + timedelta(minutes=30),
            now=now,
        )

        # Jump well past until + grace so claim_missed_deadlines triggers.
        clock[0] = now + timedelta(hours=2)
        await scheduler.tick_once()
        await asyncio.wait_for(agent.planner_done.wait(), timeout=2.0)

        assert len(channel.sent) == sent_before
        assert len(agent.planner_requests) == 1
        assert "release-prep" in agent.planner_requests[0].text
        assert "missed its deadline" in agent.planner_requests[0].text.lower()
    finally:
        await host.stop()
