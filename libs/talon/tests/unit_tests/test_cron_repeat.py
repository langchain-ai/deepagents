"""Repeat caps for one-shot jobs and Planner Wakes."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING

import pytest

from deepagents_talon.cron import (
    CronJobStore,
    CronOrigin,
    CronRepeat,
    CronSchedule,
    CronTools,
    PlannerWakeTools,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("planner_wake", [False, True], ids=["job", "wake"])
def test_one_shot_repeat_cap(tmp_path: Path, *, planner_wake: bool) -> None:
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path)
    origin = CronOrigin(conversation_id="chat")
    if planner_wake:
        tools = {tool.name: tool for tool in PlannerWakeTools(store=store).as_langchain_tools()}
        create, edit = tools["schedule_wake"], tools["edit_wake"]
        prompt, identifier = "reason", "wake_id"
    else:
        cron = CronTools(store=store, origin=lambda: origin)
        tools = {tool.name: tool for tool in cron.as_langchain_tools()}
        create, edit = tools["create_job"], tools["edit_job"]
        prompt, identifier = "prompt", "job_id"
    request = {prompt: "reminder", "schedule": "in 20m"}

    assert "repeat_times" in create.invoke({**request, "repeat_times": 2})["error"]
    created = create.invoke({**request, "repeat_times": 1})
    assert created["repeat"] == {"times": None, "completed": 0}
    assert len(created["upcoming"]) == 1

    target = {identifier: created["id"]}
    assert "repeat_times" in edit.invoke({**target, "repeat_times": 2})["error"]
    assert edit.invoke({**target, "repeat_times": 1})["repeat"] == created["repeat"]


@pytest.mark.parametrize("planner_wake", [False, True], ids=["job", "wake"])
@pytest.mark.parametrize("repeat_times", [None, 1])
def test_switch_to_one_shot_clears_repeat_state(
    tmp_path: Path, repeat_times: int | None, *, planner_wake: bool
) -> None:
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path)
    origin = CronOrigin(conversation_id="chat")
    create = store.create_planner_wake if planner_wake else partial(store.create_job, origin=origin)
    edit = store.edit_planner_wake if planner_wake else partial(store.edit_job, origin=origin)
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    job = create(prompt="check", schedule=CronSchedule.parse("every 20m"), repeat_times=2, now=now)
    due = now + timedelta(minutes=20)
    claim = store.advance_next_run(job.id, now=due)
    assert claim is not None
    if planner_wake:
        assert store.acknowledge_planner_wakes([claim], now=due)

    assert edit(job.id, name="updated", now=due).repeat == CronRepeat(times=2, completed=1)
    updated = edit(
        job.id, schedule=CronSchedule.parse("in 20m"), repeat_times=repeat_times, now=due
    )
    assert updated.repeat == CronRepeat()
    assert updated.upcoming() == [due + timedelta(minutes=20)]
