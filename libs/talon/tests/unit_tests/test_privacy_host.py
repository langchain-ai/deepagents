from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import ChannelMessage, SendResult
from tests.conftest import RecordingChannel
from tests.test_host import ArchiveAgent, _wait_for_request, _wait_for_sent_count

if TYPE_CHECKING:
    from pathlib import Path


class Agent(ArchiveAgent):
    def __init__(self) -> None:
        super().__init__()
        self.discarded: list[str] = []
        self.deliveries: list[str] = []

    async def record_delivered_reply(
        self, _conversation_id: str, _channel: str, _chat: str, text: str
    ) -> None:
        self.deliveries.append(text)

    async def discard_private(self, conversation_id: str) -> None:
        self.discarded.append(conversation_id)


class Chat(RecordingChannel):
    config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"op"})))

    async def send(self, host: TalonHost, text: str, sender: str = "op", **metadata: object) -> str:
        count = len(self.sent)
        await host.receive_message(
            self, ChannelMessage("chat", text, sender_id=sender, metadata=metadata)
        )
        await _wait_for_sent_count(self, count + 1)
        return self.sent[-1][1]


async def test_privacy_status_and_permissions(tmp_path: Path) -> None:
    agent, chat = Agent(), Chat()
    host = TalonHost(config=TalonConfig(assistant_id="test", home=tmp_path, env={}), agent=agent)
    assert "operator" in await chat.send(host, "/privacy on", "guest")
    assert "Privacy is off" in await chat.send(host, "/privacy", "guest")
    assert "/privacy" in await chat.send(host, "/privacy invalid")
    assert "Privacy is on" in await chat.send(host, "/privacy on")
    assert "Privacy is on" in await chat.send(host, "/privacy", "guest")
    assert not agent.requests


async def test_private_session_survives_restart_until_reset_or_exit(tmp_path: Path) -> None:
    agent, chat = Agent(), Chat()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "/privacy on")
    await chat.send(host, "secret")
    private = agent.requests[-1].conversation_id
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "/privacy on")
    await chat.send(host, "followup")
    assert agent.requests[-1].conversation_id == private
    await chat.send(host, "/new")
    await host.receive_message(chat, ChannelMessage("chat", "block", sender_id="op"))
    await _wait_for_request(agent, "block")
    fresh = agent.requests[-1].conversation_id
    assert fresh != private
    assert agent.discarded == [private]
    assert "Privacy is off" in await chat.send(host, "/privacy off")
    assert agent.discarded == [private, fresh]
    assert agent.recoveries == [fresh]
    assert ("chat", "reply:block") not in chat.sent


async def test_private_history_is_not_indexed_or_replayed(tmp_path: Path) -> None:
    agent, chat = Agent(), Chat()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "before")
    await chat.send(host, "/privacy on")
    await chat.send(host, "secret")
    assert agent.requests[-1].metadata["history_chat"] == "chat"
    assert agent.deliveries == ["reply:before"]
    await chat.send(host, "/privacy off")
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "after", slack_thread_context="secret", discord_thread_context="secret")
    assert "secret" not in str(agent.requests[-1].metadata)
    assert agent.requests[-1].text == "after"
    assert agent.deliveries == ["reply:before", "reply:after"]


async def test_private_home_does_not_forward_to_other_threads(tmp_path: Path) -> None:
    agent, chat = Agent(), Chat()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "/planner on", is_dm=True)
    await chat.send(host, "/privacy on")
    await chat.send(host, "secret")
    request = agent.requests[-1]
    assert request.planner_message_handler is None
    assert request.planner_home_check is None
    assert request.breakout_handler is None
    await chat.send(host, "/privacy off")
    await chat.send(host, "resume")
    assert agent.requests[-1].planner_message_handler is not None


async def test_undelivered_exit_warning_keeps_chat_private(tmp_path: Path) -> None:
    agent, chat = Agent(), Chat()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    host = TalonHost(config=config, agent=agent)
    await chat.send(host, "/privacy on")
    offline = Chat()
    offline.send_message = AsyncMock(return_value=SendResult(success=False))
    await host.receive_message(offline, ChannelMessage("chat", "/privacy off", sender_id="op"))
    assert "Privacy is on" in await chat.send(host, "/privacy")
    assert not agent.discarded
