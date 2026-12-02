from __future__ import annotations

from datetime import UTC, datetime, timedelta

from deepagents_talon.config import TalonConfig
from deepagents_talon.cron import CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
)
from tests.channel_helpers import RecordingChannel, wait_for_sent_count


class ScriptedAgent:
    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.requests: list[AgentRequest] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        return AgentResult(text=self.replies.get(request.text, f"reply:{request.text}"))


class SchedulingAgent(ScriptedAgent):
    def __init__(self, store: CronJobStore, now: datetime) -> None:
        super().__init__({"scheduled prompt": "cron result"})
        self.store = store
        self.now = now

    async def invoke(self, request: AgentRequest) -> AgentResult:
        if request.text == "schedule it":
            job = self.store.create_job(
                prompt="scheduled prompt",
                schedule=CronSchedule.parse("in 1m"),
                origin=CronOrigin(
                    conversation_id=str(
                        request.metadata.get("origin_conversation_id", request.conversation_id)
                    )
                ),
                name="integration",
                now=self.now,
            )
            return AgentResult(text=f"scheduled:{job.id}")
        return await super().invoke(request)


def _config(tmp_path) -> TalonConfig:
    return TalonConfig.from_env({"AGENT_ASSISTANT_ID": "assistant"}, base_home=tmp_path)


async def test_inbound_channel_message_produces_reply(tmp_path) -> None:
    channel = RecordingChannel("memory")
    agent = ScriptedAgent({"hello": "hi there"})
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])

    await host.start()
    await channel.receive("hello")
    await wait_for_sent_count(channel, 1)
    await host.stop()

    assert [request.text for request in agent.requests] == ["hello"]
    assert channel.sent == [("chat", "hi there")]


async def test_persisted_cron_execution_delivers_to_origin_channel(tmp_path) -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    channel = RecordingChannel("memory")
    agent = ScriptedAgent({"scheduled prompt": "cron result"})
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path / "assistant" / "cron")
    store.create_job(
        prompt="scheduled prompt",
        schedule=CronSchedule.parse("in 1m"),
        origin=CronOrigin(conversation_id="chat", channel="memory"),
        now=now,
    )
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(channel, job, text),
        now=lambda: now + timedelta(minutes=1),
    )

    await host.start()
    await scheduler.tick_once()
    await host.stop()

    assert [request.text for request in agent.requests] == ["scheduled prompt"]
    assert agent.requests[0].metadata["trigger"] == "cron"
    assert channel.sent == [("chat", "cron result")]


async def test_agent_can_create_job_that_later_runs(tmp_path) -> None:
    now = datetime(2026, 1, 1, 12, tzinfo=UTC)
    channel = RecordingChannel("memory")
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path / "assistant" / "cron")
    agent = SchedulingAgent(store, now)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(channel, job, text),
        now=lambda: now + timedelta(minutes=1),
    )

    await host.start()
    await channel.receive("schedule it")
    await wait_for_sent_count(channel, 1)
    await scheduler.tick_once()
    await host.stop()

    assert [request.text for request in agent.requests] == ["scheduled prompt"]
    assert channel.sent[0][1].startswith("scheduled:")
    assert channel.sent[1] == ("chat", "cron result")
