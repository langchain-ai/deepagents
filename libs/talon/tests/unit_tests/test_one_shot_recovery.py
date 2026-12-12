from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import PrivateAttr

from deepagents_talon.cron import CronJob, CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.cron.errors import SafeCronModelError
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest, SendResult
from deepagents_talon.mcp_auth import _no_authorization_channel_error
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel
from tests.test_host import _config

if TYPE_CHECKING:
    from pathlib import Path

NOW = datetime(2026, 1, 1, 12, tzinfo=UTC)
ORIGIN = CronOrigin(conversation_id="owner", channel="test")


class ScriptedModel(FakeMessagesListChatModel):
    _script: list[AIMessage | Exception] = PrivateAttr(default_factory=list)
    calls: int = 0

    def bind_tools(self, *_args: object, **_kwargs: object) -> ScriptedModel:
        return self

    async def _agenerate(self, *_args: Any, **_kwargs: Any) -> ChatResult:
        self.calls += 1
        response = self._script.pop(0)
        if isinstance(response, Exception):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])


class Harness:
    def __init__(self, path: Path, runtime: DeepAgentRuntime, channel: RecordingChannel) -> None:
        self.path = path
        self.host = TalonHost(config=_config(path), agent=runtime, channels=[channel])
        self.channel = channel
        self.model: ScriptedModel

    def store(self) -> CronJobStore:
        return CronJobStore(assistant_id="test", cron_dir=self.path / "cron")

    async def tick(self, at: datetime) -> None:
        scheduler = PersistentCronScheduler(
            store=self.store(),
            run_job=self.host.run_scheduled_job,
            deliver_result=partial(self.host.deliver_scheduled_result, None),
            now=lambda: at,
        )
        await scheduler.tick_once()

    def job(self, *, until: datetime | None = None) -> CronJob:
        return self.store().create_job(
            prompt="check the result",
            schedule=CronSchedule.parse("in 1m"),
            origin=ORIGIN,
            now=NOW,
            until=until,
        )

    def saved(self, job: CronJob) -> CronJob:
        saved = self.store().get_job(job.id)
        assert saved is not None
        return saved


@pytest.fixture
async def harness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs: list[DeepAgentRuntime] = []

    async def build(script, *, tools=(), channel=None, approvals=None):
        model = ScriptedModel(responses=[], profile={"max_input_tokens": 200_000})
        model._script = script
        monkeypatch.setattr("deepagents._models.init_chat_model", lambda *_a, **_kw: model)
        monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
        runtime = DeepAgentRuntime(
            model="test:model",
            tools=tools,
            include_web_tools=False,
            skills=(),
            memory=(),
            assistant_dir=tmp_path,
            env={"DEEPAGENTS_TALON_HOME": str(tmp_path)},
        )
        if approvals is not None:
            (tmp_path / "tools.json").write_text(json.dumps(approvals))
        await runtime.start()
        runs.append(runtime)
        result = Harness(tmp_path, runtime, channel or RecordingChannel())
        result.model = model
        return result

    yield build
    for runtime in runs:
        await runtime.stop()


async def test_cron_without_occurrence_metadata_reports_safe_model_failure(harness) -> None:
    run = await harness([ConnectionError("offline")])
    request = AgentRequest(
        conversation_id="cron", text="check status", metadata={"trigger": "cron"}
    )

    with pytest.raises(SafeCronModelError):
        await run.host.agent.invoke(request)

    assert run.model.calls == 1


async def test_safe_retry_keeps_occurrence_across_restart_and_runs_once(harness) -> None:
    run = await harness([ConnectionError("offline")])
    job = run.job()
    late = NOW + timedelta(hours=2)
    await run.tick(late)
    first = run.saved(job)
    assert first.occurrence_id
    assert first.attempt == 1
    assert first.last_status == "error"
    assert first.next_run_at == late + timedelta(minutes=1)
    assert run.model.calls == 1
    assert not run.channel.sent

    restarted = await harness([AIMessage("done")], channel=run.channel)
    await restarted.tick(late + timedelta(seconds=59))
    assert restarted.model.calls == 0
    await restarted.tick(first.next_run_at)
    second = restarted.saved(job)
    assert second.occurrence_id == first.occurrence_id
    assert second.attempt == 2
    assert second.last_status == "ok"
    assert second.next_run_at is None
    await restarted.tick(first.next_run_at)
    assert restarted.model.calls == 1
    assert run.channel.sent == [("owner", "done")]


async def test_exhaustion_notifies_owner_once(harness) -> None:
    run = await harness([ConnectionError("offline") for _ in range(3)])
    job = run.job()
    for minute in (1, 2):
        await run.tick(NOW + timedelta(minutes=minute))
    second = run.saved(job)
    assert second.attempt == 2
    assert second.next_run_at == NOW + timedelta(minutes=7)
    for minute in (6, 7, 8):
        await run.tick(NOW + timedelta(minutes=minute))
    final = run.saved(job)
    assert final.attempt == run.model.calls == 3
    assert final.next_run_at is None
    assert len(run.channel.sent) == 1
    assert "Retry limit reached" in run.channel.sent[0][1]


@pytest.mark.parametrize("mode", ["auth", "approval", "post-dispatch", "no-tool-result"])
async def test_auth_approval_and_unconfirmed_effects_are_not_replayed(harness, mode) -> None:
    effects = []

    @tool
    async def apply_change() -> str:
        """Apply a fake change."""
        if mode == "auth":
            server = "test-server"
            raise _no_authorization_channel_error(server)
        effects.append("changed")
        if mode == "no-tool-result":
            msg = "lost acknowledgement"
            raise ConnectionError(msg)
        return "changed"

    call = AIMessage("", tool_calls=[{"name": "apply_change", "args": {}, "id": "one"}])
    run = await harness(
        [call, ConnectionError("offline")],
        tools=(apply_change,),
        approvals={"apply_change": True} if mode == "approval" else None,
    )
    job = run.job()
    await run.tick(NOW + timedelta(minutes=1))
    await run.tick(NOW + timedelta(minutes=10))
    saved = run.saved(job)
    assert saved.attempt == 1
    assert saved.next_run_at is None
    assert len(run.channel.sent) == 1
    destination, text = run.channel.sent[0]
    assert destination == "owner"
    assert "verify" in text
    if mode in {"post-dispatch", "no-tool-result"}:
        assert effects == ["changed"]
        assert run.model.calls == (2 if mode == "post-dispatch" else 1)
        assert "Outcome unknown" in text
    else:
        assert not effects
        assert run.model.calls == 1
        assert "Owner action required" in text


@pytest.mark.parametrize("stop", ["remove", "disable", "deadline"])
async def test_cancellation_or_deadline_before_retry(harness, stop) -> None:
    run = await harness([ConnectionError("offline"), AIMessage("done")])
    due = NOW + timedelta(minutes=1)
    job = run.job(until=due + timedelta(minutes=1) if stop == "deadline" else None)
    await run.tick(due)
    assert run.saved(job).next_run_at == due + timedelta(minutes=1)
    if stop == "remove":
        run.store().remove_job(job.id, origin=ORIGIN)
    elif stop == "disable":
        run.store().edit_job(job.id, origin=ORIGIN, enabled=False)
    for seconds in (61, 120):
        await run.tick(due + timedelta(seconds=seconds))
    assert run.model.calls == 1
    if stop == "deadline":
        assert len(run.channel.sent) == 1
        assert "Deadline passed" in run.channel.sent[0][1]
    else:
        assert not run.channel.sent
    if stop == "disable":
        run.store().edit_job(job.id, origin=ORIGIN, enabled=True)
        await run.tick(due + timedelta(minutes=3))
        assert run.channel.sent == [("owner", "done")]
        assert run.saved(job).attempt == 2


async def test_first_attempt_at_deadline_allows_tick_latency(harness) -> None:
    run = await harness([AIMessage("done")])
    due = NOW + timedelta(minutes=1)
    run.job(until=due)
    await run.tick(due + timedelta(seconds=5))
    assert run.channel.sent == [("owner", "done")]


async def test_overlapping_tick_does_not_report_live_claim_as_orphaned(harness) -> None:
    started = asyncio.Event()
    finish = asyncio.Event()

    @tool
    async def wait_for_completion() -> str:
        """Wait until the test completes this call."""
        started.set()
        await finish.wait()
        return "done"

    call = AIMessage("", tool_calls=[{"name": "wait_for_completion", "args": {}, "id": "one"}])
    run = await harness([call, AIMessage("done")], tools=(wait_for_completion,))
    job = run.job()
    async with asyncio.TaskGroup() as tasks:
        tasks.create_task(run.tick(NOW + timedelta(minutes=1)))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            await run.tick(NOW + timedelta(minutes=2))
            assert run.saved(job).claimed_at is not None
            assert not run.channel.sent
        finally:
            finish.set()
    assert run.channel.sent == [("owner", "done")]


async def test_restart_with_unsettled_claim_reports_unknown_without_replay(harness) -> None:
    run = await harness([])
    job = run.job()
    due = NOW + timedelta(minutes=1)
    assert run.store().advance_next_run(job.id, now=due) is not None
    for minute in (2, 3):
        await run.tick(NOW + timedelta(minutes=minute))
    assert run.model.calls == 0
    assert len(run.channel.sent) == 1
    assert "Outcome unknown" in run.channel.sent[0][1]


@pytest.mark.parametrize("stopped", [False, True])
async def test_transient_delivery_failure_retries_only_the_send(harness, stopped) -> None:
    class RateLimitedChannel(RecordingChannel):
        attempts = 0

        async def send_message(self, conversation_id: str, text: str) -> SendResult:
            self.attempts += 1
            if self.attempts == 1:
                return SendResult(success=False, retryable=True)
            return await super().send_message(conversation_id, text)

    channel = RateLimitedChannel()
    run = await harness([ValueError("failed") if stopped else AIMessage("done")], channel=channel)
    job = run.job()
    await run.tick(NOW + timedelta(minutes=1))
    assert run.model.calls == 1
    assert channel.attempts == 2
    assert len(channel.sent) == 1
    text = channel.sent[0][1]
    assert text.startswith(f"Scheduled job {job.id} stopped:") if stopped else text == "done"


async def test_recurring_notice_logs_unconfirmed_delivery(harness, caplog) -> None:
    class UnavailableChannel(RecordingChannel):
        async def send_message(self, conversation_id: str, text: str) -> SendResult:
            self.sent.append((conversation_id, text))
            return SendResult(success=False)

    channel = UnavailableChannel()
    run = await harness([ValueError("failed")], channel=channel)
    job = run.store().create_job(
        prompt="check the result",
        schedule=CronSchedule.parse("every 5m"),
        origin=ORIGIN,
        now=NOW,
    )
    await run.tick(NOW + timedelta(minutes=5))

    assert run.saved(job).last_status == "error"
    assert len(channel.sent) == 1
    assert job.id in channel.sent[0][1]
    assert "Origin channel did not confirm delivery" in caplog.text
