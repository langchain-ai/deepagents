"""Compatibility with the version 1 cron store and its original wire format."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from deepagents_talon.cron import (
    CronJob,
    CronJobError,
    CronJobStore,
    CronOrigin,
    CronRepeat,
    CronTools,
    PersistentCronScheduler,
    PlannerWakeTools,
)

_FIXTURES = Path(__file__).parent / "fixtures" / "cron"
_ORIGIN = CronOrigin("C1:1.2", "slack")
_NOW = datetime(2026, 3, 7, 13, tzinfo=UTC)


def _store(path: Path) -> CronJobStore:
    return CronJobStore(assistant_id="assistant", cron_dir=path)


@pytest.fixture
def store(tmp_path: Path) -> CronJobStore:
    store = _store(tmp_path)
    store.path.write_bytes((_FIXTURES / "jobs.json").read_bytes())
    return store


def test_version_one_edit_and_reload(store: CronJobStore, tmp_path: Path) -> None:
    disk = json.loads(store.path.read_bytes())
    wire = json.loads((_FIXTURES / "wire.json").read_bytes())
    assert [job.to_wire() for job in store.list_jobs()] == wire
    tools = CronTools(store=store, origin=lambda: _ORIGIN)
    listed = tools.list_jobs()
    assert [job["id"] for job in listed] == ["digest", "remind", "expired", "weekly"]
    assert all("occurrence_id" not in job and "attempt" not in job for job in listed)
    assert tools.edit_job("digest", name="updated")["name"] == "updated"
    disk["jobs"][0]["name"] = wire[0]["name"] = "updated"
    saved = json.loads(store.path.read_bytes())
    assert saved == disk
    assert type(saved["jobs"][0]["created_at"]) is int
    restarted = _store(tmp_path)
    assert [job.to_wire() for job in restarted.list_jobs()] == wire
    (wake,) = PlannerWakeTools(store=restarted).list_wakes(goal="launch")
    assert wake["reason"] == "review"
    assert not wake["enabled"]
    assert restarted.resume_planner_wakes() == 1


@pytest.mark.parametrize("explicit_null", [False, True], ids=["missing", "null"])
def test_legacy_defaults(store: CronJobStore, *, explicit_null: bool) -> None:
    record = json.loads(store.path.read_bytes())["jobs"][0]
    for key in (
        "deliver_to",
        "skills",
        "attempt",
        "occurrence_id",
        "last_status",
        "next_run_at",
        "last_run_at",
        "last_error",
        "planner_wake",
        "paused_by_planner_off",
        "goal",
    ):
        if explicit_null:
            record[key] = None
        else:
            record.pop(key, None)
    record["repeat"] = {"completed": None} if explicit_null else {}
    record["origin"] = {"conversation_id": "chat", "extra": True}
    record["schedule"].update(local_date="ignored", extra=True)
    job = CronJob.from_dict({**record, "extra": True})
    assert job.deliver_to == "channel"
    assert job.skills == ()
    assert job.attempt == 0
    assert job.occurrence_id is None
    assert job.repeat == CronRepeat()
    assert job.origin == CronOrigin("chat")
    assert job.next_run_at is job.last_run_at is job.last_status is job.last_error is None
    assert not job.planner_wake
    assert not job.paused_by_planner_off
    assert job.goal is None


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("enabled", 1),
        ("deliver_to", "everywhere"),
        ("created_at", "1772798400"),
        ("created_at", True),
        ("until", 1.5),
        ("claimed_at", 10**30),
        ("last_status", "pending"),
        ("planner_wake", "true"),
        ("attempt", False),
        ("origin", {"conversation_id": 1}),
        ("skills", "inbox"),
        ("skills", [None]),
        ("repeat", {"completed": False}),
        ("schedule", {"kind": "recurring", "display": "test", "minutes": 5}),
        ("schedule", {"kind": "bogus", "form": "interval", "display": "", "minutes": 1}),
        ("schedule", {"kind": "recurring", "form": "other", "display": ""}),
        ("schedule", []),
    ],
)
def test_invalid_record(store: CronJobStore, key: str, value: object) -> None:
    record = json.loads(store.path.read_bytes())["jobs"][0]
    with pytest.raises(CronJobError, match=key):
        CronJob.from_dict({**record, key: value})


def test_large_epoch_is_seconds(store: CronJobStore) -> None:
    record = json.loads(store.path.read_bytes())["jobs"][0]
    job = CronJob.from_dict({**record, "created_at": 32_503_680_000})
    assert job.created_at == datetime(3000, 1, 1, tzinfo=UTC)


async def test_bad_record_skips_whole_tick_then_recovers(
    store: CronJobStore, caplog: pytest.LogCaptureFixture
) -> None:
    run = AsyncMock(return_value="done")
    deliver = AsyncMock()
    scheduler = PersistentCronScheduler(
        store=store, run_job=run, deliver_result=deliver, now=lambda: _NOW
    )
    valid = json.loads(store.path.read_bytes())["jobs"][0]
    invalid = {**valid, "skills": ["PRIVATE PAYLOAD"]}
    payload = json.dumps({"version": 1, "jobs": [valid, invalid]})
    store.path.write_text(payload)
    await scheduler.tick_once()
    run.assert_not_awaited()
    assert store.path.read_text() == payload
    assert "record is malformed" in caplog.text
    assert "PRIVATE PAYLOAD" not in caplog.text
    store.path.write_text(json.dumps({"version": 1, "jobs": [valid]}))
    await scheduler.tick_once()
    deliver.assert_awaited_once()
    assert deliver.await_args_list[0].args[0].id == "digest"


def test_daily_claim_crosses_dst(store: CronJobStore, tmp_path: Path) -> None:
    claim = store.advance_next_run("digest", now=_NOW)
    assert claim is not None
    restarted = _store(tmp_path)
    assert restarted.get_job("digest") == claim
    restarted.mark_job_run("digest", status="ok", now=_NOW)
    saved = _store(tmp_path).get_job("digest")
    assert saved is not None
    assert saved.claimed_at is None
    assert saved.next_run_at == _NOW + timedelta(hours=23)
    assert saved.repeat == CronRepeat(times=3, completed=2)
    assert saved.deliver_to == "thread"


def test_retry_claimed_one_shot_after_upgrade(store: CronJobStore, tmp_path: Path) -> None:
    claim = store.get_job("remind")
    assert claim is not None
    assert claim.claimed_at is not None
    retry = store.finish_one_shot(claim, now=claim.claimed_at, error="busy", safe_retry=True)
    assert retry is not None
    assert retry.next_run_at == claim.claimed_at + timedelta(minutes=5)
    final = _store(tmp_path).advance_next_run(claim.id, now=retry.next_run_at)
    assert final is not None
    assert final.occurrence_id == "event"
    assert final.attempt == 3
    assert final.deliver_to == "thread"
