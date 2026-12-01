from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from deepagents_talon.cron import CronJobError, CronJobStore, CronOrigin, CronSchedule

if TYPE_CHECKING:
    from pathlib import Path


def test_create_one_shot_rejects_multiple_runs(tmp_path: Path) -> None:
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path / "cron")
    with pytest.raises(CronJobError, match="repeat cap is only valid for recurring jobs"):
        store.create_job(
            prompt="reminder",
            schedule=CronSchedule.parse("at 2026-09-04 13:00 UTC"),
            origin=CronOrigin(conversation_id="chat"),
            repeat_times=2,
            now=datetime(2026, 9, 3, tzinfo=UTC),
        )
    assert store.list_jobs() == []


@pytest.mark.parametrize("initial_schedule", ["at 2026-09-04 13:00 UTC", "every 15m"])
@pytest.mark.parametrize("repeat_times", [1, 2])
def test_edit_one_shot_repeat_cap(tmp_path: Path, initial_schedule: str, repeat_times: int) -> None:
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path / "cron")
    origin = CronOrigin(conversation_id="chat")
    now = datetime(2026, 9, 3, tzinfo=UTC)
    job = store.create_job(
        prompt="reminder",
        schedule=CronSchedule.parse(initial_schedule),
        origin=origin,
        repeat_times=2 if initial_schedule == "every 15m" else None,
        now=now,
    )
    schedule = (
        CronSchedule.parse("at 2026-09-04 13:00 UTC") if initial_schedule == "every 15m" else None
    )
    if repeat_times == 2:
        with pytest.raises(CronJobError, match="repeat cap is only valid for recurring jobs"):
            store.edit_job(
                job.id, origin=origin, schedule=schedule, repeat_times=repeat_times, now=now
            )
        assert store.get_job(job.id) == job
    else:
        updated = store.edit_job(
            job.id, origin=origin, schedule=schedule, repeat_times=repeat_times, now=now
        )
        assert updated.repeat.times is None
        assert store.list_jobs()[0].repeat.times is None
        assert updated.next_run_at == datetime(2026, 9, 4, 13, tzinfo=UTC)
