from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from deepagents_talon.__main__ import _channels
from deepagents_talon.channels.discord import DiscordChannel
from deepagents_talon.channels.telegram import TelegramChannel
from deepagents_talon.channels.whatsapp import WhatsAppChannel
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest, AgentResult
from tests.channel_helpers import RecordingChannel

if TYPE_CHECKING:
    from pathlib import Path


class EchoAgent:
    def __init__(self) -> None:
        self.requests: list[AgentRequest] = []
        self.history: dict[str, list[str]] = {}

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        history = self.history.setdefault(request.conversation_id, [])
        seen = len(history)
        history.append(request.text)
        return AgentResult(text=f"seen:{seen}:{request.text}")


def test_channels_factory_selects_configured_channels(tmp_path: Path) -> None:
    cases: tuple[tuple[dict[str, str], bool, bool, bool, tuple[type[object], ...]], ...] = (
        (
            {
                "DEEPAGENTS_TALON_WHATSAPP_ENABLED": "1",
                "DEEPAGENTS_TALON_TELEGRAM_ENABLED": "1",
                "DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN": "test-token",
                "DEEPAGENTS_TALON_TELEGRAM_OPERATOR_ID": "999",
            },
            False,
            False,
            False,
            (WhatsAppChannel, TelegramChannel),
        ),
        (
            {
                "DEEPAGENTS_TALON_TELEGRAM_ENABLED": "1",
                "DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN": "test-token",
                "DEEPAGENTS_TALON_TELEGRAM_OPERATOR_ID": "999",
            },
            False,
            False,
            False,
            (TelegramChannel,),
        ),
        ({"DEEPAGENTS_TALON_WHATSAPP_ENABLED": "1"}, False, False, False, (WhatsAppChannel,)),
        ({}, False, False, False, ()),
        (
            {
                "DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN": "test-token",
                "DEEPAGENTS_TALON_TELEGRAM_OPERATOR_ID": "999",
            },
            True,
            True,
            False,
            (WhatsAppChannel, TelegramChannel),
        ),
        (
            {
                "DEEPAGENTS_TALON_DISCORD_ENABLED": "1",
                "DEEPAGENTS_TALON_DISCORD_BOT_TOKEN": "test-token",
                "DEEPAGENTS_TALON_DISCORD_OPERATOR_ID": "999",
            },
            False,
            False,
            False,
            (DiscordChannel,),
        ),
        (
            {
                "DEEPAGENTS_TALON_DISCORD_BOT_TOKEN": "test-token",
                "DEEPAGENTS_TALON_DISCORD_OPERATOR_ID": "999",
            },
            False,
            False,
            True,
            (DiscordChannel,),
        ),
    )

    for env, whatsapp, telegram, discord, expected_types in cases:
        config = TalonConfig.from_env(
            {"AGENT_ASSISTANT_ID": "assistant", **env},
            base_home=tmp_path,
        )

        channels = _channels(config, whatsapp=whatsapp, telegram=telegram, discord=discord)

        assert tuple(type(channel) for channel in channels) == expected_types


async def test_simultaneous_channels_coexist_without_interference(tmp_path: Path) -> None:
    whatsapp_channel = RecordingChannel("whatsapp")
    telegram_channel = RecordingChannel("telegram")
    discord_channel = RecordingChannel("discord")
    agent = EchoAgent()
    config = TalonConfig.from_env(
        {"AGENT_ASSISTANT_ID": "assistant"},
        base_home=tmp_path,
    )
    host = TalonHost(
        config=config,
        agent=agent,
        channels=[whatsapp_channel, telegram_channel, discord_channel],
    )

    await host.start()
    await whatsapp_channel.receive("hello from whatsapp", conversation_id="chat")
    await telegram_channel.receive("hello from telegram", conversation_id="chat")
    await discord_channel.receive("hello from discord", conversation_id="chat")
    await _drain()
    await host.stop()

    assert whatsapp_channel.started
    assert whatsapp_channel.stopped
    assert telegram_channel.started
    assert telegram_channel.stopped
    assert discord_channel.started
    assert discord_channel.stopped
    assert len(agent.requests) == 3
    assert agent.requests[0].conversation_id != agent.requests[1].conversation_id
    assert agent.requests[0].text == "hello from whatsapp"
    assert agent.requests[0].metadata["channel"] == "whatsapp"
    assert agent.requests[1].text == "hello from telegram"
    assert agent.requests[1].metadata["channel"] == "telegram"
    assert agent.requests[2].text == "hello from discord"
    assert agent.requests[2].metadata["channel"] == "discord"
    assert whatsapp_channel.sent == [("chat", "seen:0:hello from whatsapp")]
    assert telegram_channel.sent == [("chat", "seen:0:hello from telegram")]
    assert discord_channel.sent == [("chat", "seen:0:hello from discord")]


async def _drain() -> None:
    for _ in range(100):
        await asyncio.sleep(0)
