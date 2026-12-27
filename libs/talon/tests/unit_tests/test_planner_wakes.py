"""Unit tests for scheduled Goal checks."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from deepagents_talon.config import TalonConfig
from deepagents_talon.cron.errors import CronJobError
from deepagents_talon.cron.jobs import CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.cron.tools import CronTools, PlannerWakeTools
from deepagents_talon.host import TalonHost
from deepagents_talon.pairing import sender_jobs
from deepagents_talon.runtime import EchoAgentRuntime
from tests.unit_tests.test_planner import _dm, _operator_channel

if TYPE_CHECKING:
    from pathlib import Path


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
        agent=EchoAgentRuntime(),
        channels=[],
    )
    assert "final occurrence" in host._wake_prompt(claim)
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
    assert retry is None
    tools = PlannerWakeTools(store=reloaded)
    assert tools.list_wakes()[0]["claimed_at"] == due.isoformat()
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
    assert "claimed_at" not in tools.list_wakes()[0]
    assert updated.next_run_at is not None
    assert updated.next_run_at > completed


async def test_planner_off_and_on_pauses_and_resumes_only_active_planner_wakes(
    tmp_path: Path,
) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = EchoAgentRuntime()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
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
    agent = EchoAgentRuntime()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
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


async def test_planner_wake_missed_deadline_reaches_home(tmp_path: Path) -> None:
    config = TalonConfig.from_env({}, base_home=tmp_path)
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    channel = _operator_channel("owner-1")
    agent = EchoAgentRuntime()
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    clock = [now]

    host = TalonHost(
        config=config,
        agent=agent,
        channels=[channel],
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

        assert len(channel.sent) == sent_before + 1
        assert "missed its deadline" in channel.sent[-1][1]
    finally:
        await host.stop()
