from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

from slack_sdk.webhook.async_client import AsyncWebhookClient
from slack_sdk.webhook.webhook_response import WebhookResponse

from deepagents_talon.channels import slack
from deepagents_talon.channels.slack import _convert_command, _SlackFile
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from tests.channels.test_discord import (
    RecordingGateway,
    RecordingResponder,
    _guild_message,
    _interaction,
    _started_channel,
)
from tests.channels.test_slack import _channel, _command, _command_payload, _dm
from tests.unit_tests.test_privacy_host import Agent

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from deepagents_talon.channels.discord import _DiscordContextMessage


async def test_slack_failed_exit_warning_keeps_dm_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel, gateway, _, _ = _channel(tmp_path)
    host = TalonHost(config=TalonConfig(assistant_id="test", home=tmp_path, env={}), agent=Agent())
    channel.set_message_handler(lambda message: host.receive_message(channel, message))
    await channel.start()
    await gateway.handle_message(_dm("/privacy on"))
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    response = WebhookResponse(url="", status_code=410, body="expired", headers={})
    monkeypatch.setattr(AsyncWebhookClient, "send", AsyncMock(return_value=response))
    await gateway.handle_command(_convert_command(_command_payload(text="privacy off")))
    await gateway.handle_message(_dm("/privacy"))
    assert "Privacy is on" in gateway.posts[-1][1]


async def test_slack_privacy_exit_waits_for_earlier_dm_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel, gateway, received, _ = _channel(tmp_path)
    await channel.start()
    file = _SlackFile("F1", "https://files.slack.com/a", "a.txt", "text/plain", 1)
    command, _ = _command("privacy")

    async def download(*_args: object, **_kwargs: object) -> None:
        await asyncio.sleep(0)

    monkeypatch.setattr(slack, "download_slack_file", download)
    await asyncio.gather(
        gateway.handle_message(replace(_dm("secret"), files=(file,))),
        gateway.handle_command(replace(command, argument="off")),
    )
    assert [message.text for message in received] == ["secret", "/privacy off"]


async def test_privacy_requires_a_dm_or_existing_thread(tmp_path: Path) -> None:
    gateway = RecordingGateway()
    _, received = await _started_channel(tmp_path, gateway)
    responder = RecordingResponder()
    interaction = _interaction("privacy", sender_id="operator", is_dm=False, responder=responder)

    await gateway.deliver_interaction(replace(interaction, argument="on"))
    await gateway.deliver_message(_guild_message("/PRIVACY on"))

    assert received == []
    assert "thread" in responder.rejects[0]
    assert gateway.sent_text == [("guild-chan", responder.rejects[0])]


async def test_discord_privacy_exit_waits_for_earlier_thread_history(tmp_path: Path) -> None:
    gateway = RecordingGateway()
    _, received = await _started_channel(tmp_path, gateway)
    interaction = _interaction("privacy", sender_id="operator", is_dm=False, channel_id="thread")

    async def history(*_args: str) -> list[_DiscordContextMessage]:
        await asyncio.sleep(0)
        return []

    gateway.thread_context = history
    await asyncio.gather(
        gateway.deliver_message(_guild_message("secret", channel_id="thread", parent_id="guild")),
        gateway.deliver_interaction(replace(interaction, argument="off", parent_id="guild")),
    )
    assert [message.text for message in received] == ["secret", "/privacy off"]
