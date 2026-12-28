from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import cast

import httpx
import pytest

from deepagents_talon.channels.base import (
    ChannelExposure,
    ChannelMediaError,
    ExposureMode,
    send_with_retry,
)
from deepagents_talon.channels.whatsapp import (
    DEFAULT_WHATSAPP_MAX_MEDIA_BYTES,
    WhatsAppChannel,
    WhatsAppChannelConfig,
    _bridge_script_path,
    _BridgeTransport,
    _parse_message,
    _WhatsAppBridgeError,
)
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import ChannelMedia, ChannelMessage


class RecordingTransport:
    def __init__(self, messages: list[dict[str, object]] | None = None) -> None:
        self.messages = messages or []
        self.posts: list[tuple[str, dict[str, object]]] = []
        self.media_bytes: list[bytes] = []

    async def get(self, path: str) -> object:
        if path == "/messages":
            messages = self.messages
            self.messages = []
            return messages
        if path == "/health":
            return {"status": "connected", "botId": "bot"}
        msg = f"unexpected get path: {path}"
        raise AssertionError(msg)

    async def post(self, path: str, payload: dict[str, object]) -> object:
        self.posts.append((path, payload))
        file_path = payload.get("filePath")
        if isinstance(file_path, str):
            self.media_bytes.append(await asyncio.to_thread(Path(file_path).read_bytes))
        return {"success": True, "message_id": "sent"}

    async def aclose(self) -> None:
        pass


class DelayedHealthTransport:
    def __init__(self) -> None:
        self.calls = 0

    async def get(self, path: str) -> object:
        assert path == "/health"
        self.calls += 1
        if self.calls == 1:
            msg = "bridge not listening yet"
            raise _WhatsAppBridgeError(msg)
        return {"status": "qr_pending", "botId": None}


class FailingSendTransport:
    def __init__(self, *, retryable: bool = False, failures: int | None = None) -> None:
        self.posts: list[tuple[str, dict[str, object]]] = []
        self.retryable = retryable
        self.failures = failures

    async def post(self, path: str, payload: dict[str, object]) -> object:
        self.posts.append((path, payload))
        if self.failures is not None and len(self.posts) > self.failures:
            return {"success": True, "message_id": "sent"}
        msg = f"WhatsApp bridge request failed: POST {path}"
        raise _WhatsAppBridgeError(msg, retryable=self.retryable)


class ClosingMockTransport(httpx.MockTransport):
    close_count = 0

    async def aclose(self) -> None:
        self.close_count += 1
        await super().aclose()


def test_config_from_talon_env_maps_exposure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_WHATSAPP_EXPOSURE": "allowlist",
            "DEEPAGENTS_TALON_WHATSAPP_ALLOWLIST_CHATS": "chat-1, chat-2",
            "DEEPAGENTS_TALON_WHATSAPP_MENTION_PATTERNS": "@agent *",
            "DEEPAGENTS_TALON_WHATSAPP_OPERATOR_ID": "operator",
            "DEEPAGENTS_TALON_WHATSAPP_BOT_HEADER": "test bot",
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.session_dir == tmp_path / "assistant" / "channels" / "whatsapp"
    assert whatsapp.inbound_media_dir == tmp_path / "assistant" / "media" / "inbound" / "whatsapp"
    assert whatsapp.outbound_media_dir == tmp_path / "assistant" / "media" / "outbound"
    assert whatsapp.max_media_bytes == DEFAULT_WHATSAPP_MAX_MEDIA_BYTES
    assert whatsapp.exposure == ChannelExposure(
        mode=ExposureMode.ALLOWLIST,
        operator_ids=frozenset({"operator"}),
        conversations=frozenset({"chat-1", "chat-2"}),
        mention_patterns=("@agent *",),
    )
    assert whatsapp.bot_header == "test bot"


def test_config_from_talon_env_maps_multiple_operator_ids(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_WHATSAPP_OPERATOR_ID": "operator, backup-operator",
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.exposure == ChannelExposure(
        operator_ids=frozenset({"operator", "backup-operator"}),
    )
    assert whatsapp.exposure.allows(
        ChannelMessage(conversation_id="chat", text="hi", sender_id="operator")
    )
    assert whatsapp.exposure.allows(
        ChannelMessage(conversation_id="chat", text="hi", sender_id="backup-operator")
    )
    assert not whatsapp.exposure.allows(
        ChannelMessage(conversation_id="chat", text="hi", sender_id="other")
    )


def test_config_from_talon_env_maps_max_media_bytes(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_MAX_MEDIA_BYTES": "12345",
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.max_media_bytes == 12345


def test_config_from_talon_env_clamps_large_max_media_bytes(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_MAX_MEDIA_BYTES": str(DEFAULT_WHATSAPP_MAX_MEDIA_BYTES + 1),
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.max_media_bytes == DEFAULT_WHATSAPP_MAX_MEDIA_BYTES


def test_config_from_talon_env_accepts_explicit_bridge_token(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_WHATSAPP_BRIDGE_TOKEN": "test-token",
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.bridge_token == "test-token"  # noqa: S105  # inert test token


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
async def test_bridge_transport_sends_bearer_token_on_loopback(tmp_path: Path, host: str) -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"success": True})

    config = WhatsAppChannelConfig(session_dir=tmp_path, host=host)
    transport = _BridgeTransport(
        base_url=config.base_url,
        timeout=2,
        token=config.bridge_token,
        transport=httpx.MockTransport(handle),
    )
    try:
        result = await transport.get("/health")
        assert transport._get_client().trust_env is False
    finally:
        await transport.aclose()

    assert result == {"success": True}
    (request,) = requests
    assert request.method == "GET"
    assert request.url.host == host
    assert request.url.path == "/health"
    assert request.headers["Authorization"] == f"Bearer {config.bridge_token}"
    assert request.extensions["timeout"] == dict.fromkeys(("connect", "read", "write", "pool"), 2)


@pytest.mark.parametrize("status", [307, 502, 503])
async def test_bridge_transport_rejects_non_success_without_following_redirects(
    status: int,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:3000/send"
        assert json.loads(request.content) == {"chatId": "chat", "text": "hello"}
        return httpx.Response(
            status,
            content=b"not JSON",
            headers={"Location": "http://example.com/not-the-bridge"},
        )

    transport = _BridgeTransport(
        base_url="http://127.0.0.1:3000", timeout=2, transport=httpx.MockTransport(handle)
    )
    try:
        with pytest.raises(_WhatsAppBridgeError, match="POST /send") as exc_info:
            await transport.post("/send", {"chatId": "chat", "text": "hello"})
    finally:
        await transport.aclose()

    assert exc_info.value.retryable is (status == 503)


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1:3000",
        "http://example.com:3000",
        "http://127.0.0.1@example.com:3000",
        "http://user:secret@127.0.0.1:3000",
        "http://127.0.0.1:70000",
        "http://[::1",
        "http://127.0.0.1:3000/?private=query",
    ],
)
def test_bridge_transport_rejects_invalid_origins(url: str) -> None:
    with pytest.raises(_WhatsAppBridgeError, match="must use an HTTP loopback origin"):
        _BridgeTransport(base_url=url, timeout=2)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_bridge_transport_rejects_unbounded_timeouts(timeout: float) -> None:
    with pytest.raises(_WhatsAppBridgeError, match="timeout must be positive and finite"):
        _BridgeTransport(base_url="http://127.0.0.1:3000", timeout=timeout)


async def test_bridge_transport_disallows_absolute_endpoint_urls() -> None:
    transport = _BridgeTransport(base_url="http://127.0.0.1:3000", timeout=2)
    try:
        with pytest.raises(_WhatsAppBridgeError, match="Invalid WhatsApp bridge endpoint"):
            await transport.get("http://example.com/path")
    finally:
        await transport.aclose()


def test_config_rejects_open_exposure_without_acknowledgement(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_WHATSAPP_EXPOSURE": "open",
        },
        base_home=tmp_path,
    )

    with pytest.raises(ValueError, match="allow-arbitrary-senders"):
        WhatsAppChannelConfig.from_talon_config(config)


def test_config_accepts_open_exposure_with_acknowledgement(tmp_path: Path) -> None:
    config = TalonConfig.from_env(
        {
            "AGENT_ASSISTANT_ID": "assistant",
            "DEEPAGENTS_TALON_WHATSAPP_EXPOSURE": "open",
            "DEEPAGENTS_TALON_WHATSAPP_OPEN_ACK": "allow-arbitrary-senders",
        },
        base_home=tmp_path,
    )

    whatsapp = WhatsAppChannelConfig.from_talon_config(config)

    assert whatsapp.exposure.mode == ExposureMode.OPEN


@pytest.mark.parametrize(
    ("reply_metadata", "expected_status"),
    [
        ({"quotedParticipant": "quoted-user@lid"}, "resolved"),
        ({"replyContextStatus": "lookup_failed"}, "lookup_failed"),
        ({"replyContextStatus": "untrusted-value"}, "not_reply"),
    ],
)
def test_channel_normalizes_reply_context_status(
    reply_metadata: dict[str, object],
    expected_status: str,
) -> None:
    message = _parse_message({"text": "message", "chat_id": "chat", **reply_metadata})

    assert message.metadata["reply_context_status"] == expected_status


async def test_channel_polls_and_dispatches_allowed_messages(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    quoted_participant = "quoted-user@s.whatsapp.net"
    quoted_message_id = "false_chat@lid_ABC"
    transport = RecordingTransport(
        messages=[
            {
                "text": "allowed",
                "chat_id": "chat",
                "user_id": "operator",
                "message_id": "message-1",
                "message_type": "chat",
                "quotedMessageId": quoted_message_id,
                "quotedParticipant": quoted_participant,
                "replyContextStatus": "resolved",
            },
            {
                "text": "blocked",
                "chat_id": "chat",
                "user_id": "other",
                "message_id": "message-2",
                "message_type": "chat",
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            exposure=ChannelExposure(operator_ids=frozenset({"operator"})),
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    with caplog.at_level(logging.DEBUG, logger="deepagents_talon.channels.whatsapp"):
        await channel.start()
        await asyncio.sleep(0)
        await channel.stop()

    assert [message.text for message in received] == ["allowed"]
    assert received[0].metadata["provider"] == "whatsapp"
    assert received[0].metadata["quoted_message_id"] == quoted_message_id
    assert received[0].metadata["quoted_participant"] == quoted_participant
    assert received[0].metadata["reply_context_status"] == "resolved"
    assert '"quoted_message_id_present": true' in caplog.text
    assert '"quoted_participant_present": true' in caplog.text
    assert '"reply_context_status": "resolved"' in caplog.text
    assert quoted_message_id not in caplog.text
    assert quoted_participant not in caplog.text


async def test_channel_rejects_truthy_non_boolean_self_markers(tmp_path: Path) -> None:
    transport = RecordingTransport(
        messages=[
            {
                "body": "not self",
                "chatId": "chat",
                "senderId": "other",
                "messageId": "message-1",
                "messageType": "chat",
                "fromSelf": "false",
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert received == []


async def test_channel_polls_self_messages_without_operator_id(tmp_path: Path) -> None:
    transport = RecordingTransport(
        messages=[
            {
                "body": "self chat",
                "chatId": "chat",
                "senderId": "operator",
                "messageId": "message-1",
                "messageType": "chat",
                "fromSelf": True,
                "selfChat": True,
            },
            {
                "body": "other",
                "chatId": "chat",
                "senderId": "other",
                "messageId": "message-2",
                "messageType": "chat",
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert [message.text for message in received] == ["self chat"]
    assert received[0].metadata["from_self"] is True


async def test_channel_never_dispatches_outbound_messages_to_other_chats(tmp_path: Path) -> None:
    transport = RecordingTransport(
        messages=[
            {
                "body": "outbound direct message",
                "chatId": "other-user",
                "senderId": "operator",
                "messageId": "message-1",
                "messageType": "chat",
                "fromSelf": True,
                "selfChat": False,
            },
            {
                "body": "inbound direct message",
                "chatId": "other-user",
                "senderId": "other-user",
                "messageId": "message-2",
                "messageType": "chat",
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            exposure=ChannelExposure(mode=ExposureMode.OPEN),
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert [message.text for message in received] == ["inbound direct message"]


async def test_channel_parses_inbound_media_payload(tmp_path: Path) -> None:
    media = tmp_path / "voice.ogg"
    media.write_bytes(b"voice")
    transport = RecordingTransport(
        messages=[
            {
                "body": "",
                "chatId": "chat@lid",
                "chatIdFrom": "123@s.whatsapp.net",
                "senderId": "operator",
                "messageId": "message-1",
                "messageType": "ptt",
                "mediaType": "voice",
                "mediaPaths": [str(media)],
                "mediaMimeTypes": ["audio/ogg"],
                "fromSelf": True,
                "selfChat": True,
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert received[0].conversation_id == "chat@lid"
    assert received[0].metadata["chat_id_from"] == "123@s.whatsapp.net"
    assert received[0].metadata["media_paths"] == [str(media)]
    assert received[0].metadata["media_mime_types"] == ["audio/ogg"]
    assert received[0].metadata["voice_path"] == str(media)


async def test_channel_filters_oversized_inbound_media_payload(tmp_path: Path) -> None:
    media = tmp_path / "voice.ogg"
    media.write_bytes(b"voice")
    transport = RecordingTransport(
        messages=[
            {
                "body": "oversized",
                "chatId": "chat@lid",
                "senderId": "operator",
                "messageId": "message-1",
                "messageType": "ptt",
                "mediaType": "voice",
                "mediaPaths": [str(media)],
                "mediaMimeTypes": ["audio/ogg"],
                "fromSelf": True,
                "selfChat": True,
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            max_media_bytes=1,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert received[0].text == "oversized"
    assert received[0].metadata["has_media"] is False
    assert "media_error" in received[0].metadata


async def test_channel_normalizes_ptt_payload_as_voice(tmp_path: Path) -> None:
    media = tmp_path / "voice.ogg"
    media.write_bytes(b"voice")
    transport = RecordingTransport(
        messages=[
            {
                "body": "",
                "chatId": "chat@lid",
                "messageType": "ptt",
                "mediaType": "document",
                "mediaPaths": [str(media)],
                "mediaMimeTypes": ["application/octet-stream"],
                "fromSelf": True,
                "selfChat": True,
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert received[0].metadata["media_type"] == "voice"
    assert received[0].metadata["voice_path"] == str(media)


async def test_channel_normalizes_audio_mime_payload_as_voice(tmp_path: Path) -> None:
    media = tmp_path / "audio.bin"
    media.write_bytes(b"voice")
    transport = RecordingTransport(
        messages=[
            {
                "body": "",
                "chatId": "chat@lid",
                "messageType": "document",
                "mediaType": "document",
                "mediaPaths": [str(media)],
                "mediaMimeTypes": ["audio/ogg; codecs=opus"],
                "fromSelf": True,
                "selfChat": True,
            },
        ],
    )
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(
            session_dir=tmp_path,
            poll_interval_seconds=60,
            health_interval_seconds=60,
        ),
        transport=cast("_BridgeTransport", transport),
    )
    received: list[ChannelMessage] = []

    async def record(message: ChannelMessage) -> None:
        received.append(message)

    channel.set_message_handler(record)

    await channel.start()
    await asyncio.sleep(0)
    await channel.stop()

    assert received[0].metadata["media_type"] == "voice"
    assert received[0].metadata["voice_path"] == str(media)


async def test_channel_sends_chunked_formatted_text(tmp_path: Path) -> None:
    transport = RecordingTransport()
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path),
        transport=cast("_BridgeTransport", transport),
    )

    await channel.send_message("chat", "**bold** " + ("x" * 4096))

    assert transport.posts[0] == (
        "/send",
        {"chatId": "chat", "text": "*deepagents bot*\n*bold*"},
    )
    assert transport.posts[1][0] == "/send"
    assert len(cast("str", transport.posts[1][1]["text"])) <= 4096
    assert cast("str", transport.posts[1][1]["text"]).startswith("*deepagents bot*\n")


async def test_send_message_debug_logs_are_payload_safe(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    transport = RecordingTransport()
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path),
        transport=cast("_BridgeTransport", transport),
    )
    conversation_id = "private-chat-123"
    text = "private message contents"

    with caplog.at_level(logging.DEBUG, logger="deepagents_talon.channels.whatsapp"):
        await channel.send_message(conversation_id, text)

    assert "whatsapp.outbound.text.started" in caplog.text
    assert "whatsapp.outbound.text.completed" in caplog.text
    assert '"chunk_count": 1' in caplog.text
    assert f'"text_chars": {len(text)}' in caplog.text
    assert conversation_id not in caplog.text
    assert text not in caplog.text


async def test_channel_does_not_retry_ambiguous_text_send_failures(tmp_path: Path) -> None:
    transport = FailingSendTransport()
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path),
        transport=cast("_BridgeTransport", transport),
    )

    result = await send_with_retry(
        lambda: channel.send_message("chat", "hello"),
        base_delay=0,
    )

    assert result.success is False
    assert result.retryable is False
    assert transport.posts == [("/send", {"chatId": "chat", "text": "*deepagents bot*\nhello"})]


async def test_channel_does_not_retry_ambiguous_media_send_failures(tmp_path: Path) -> None:
    transport = FailingSendTransport()
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, inbound_media_dir=tmp_path / "bridge-media"),
        transport=cast("_BridgeTransport", transport),
    )

    result = await send_with_retry(
        lambda: channel.send_media("chat", ChannelMedia(path=image, media_type="image")),
        base_delay=0,
    )

    assert result.success is False
    assert result.retryable is False
    assert [path for path, _payload in transport.posts] == ["/send-media"]
    staged = Path(cast("str", transport.posts[0][1]["filePath"]))
    assert not await asyncio.to_thread(staged.exists)


async def test_channel_retries_text_rejected_before_send(tmp_path: Path) -> None:
    transport = FailingSendTransport(retryable=True, failures=1)
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path),
        transport=cast("_BridgeTransport", transport),
    )

    result = await send_with_retry(
        lambda: channel.send_message("chat", "hello"),
        base_delay=0,
    )

    assert result.success is True
    assert [path for path, _payload in transport.posts] == ["/send", "/send"]


async def test_channel_retries_media_rejected_before_send(tmp_path: Path) -> None:
    transport = FailingSendTransport(retryable=True, failures=1)
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, inbound_media_dir=tmp_path / "bridge-media"),
        transport=cast("_BridgeTransport", transport),
    )

    result = await send_with_retry(
        lambda: channel.send_media("chat", ChannelMedia(path=image, media_type="image")),
        base_delay=0,
    )

    assert result.success is True
    assert [path for path, _payload in transport.posts] == ["/send-media", "/send-media"]
    for _path, payload in transport.posts:
        staged = Path(cast("str", payload["filePath"]))
        assert not await asyncio.to_thread(staged.exists)


async def test_channel_sends_media_and_edits_messages(tmp_path: Path) -> None:
    transport = RecordingTransport()
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    media_dir = tmp_path / "bridge-media"
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, inbound_media_dir=media_dir),
        transport=cast("_BridgeTransport", transport),
    )

    await channel.send_media(
        "chat", ChannelMedia(path=image, media_type="image", caption="caption")
    )
    await channel.edit_message("chat", "message", "# Updated")

    staged = Path(cast("str", transport.posts[0][1]["filePath"]))
    assert staged.parent == media_dir
    assert transport.media_bytes == [b"image"]
    assert not await asyncio.to_thread(staged.exists)
    assert transport.posts == [
        (
            "/send-media",
            {
                "chatId": "chat",
                "filePath": str(staged),
                "mediaType": "image",
                "caption": "*deepagents bot*\ncaption",
            },
        ),
        (
            "/edit",
            {
                "chatId": "chat",
                "messageId": "message",
                "content": "*deepagents bot*\nUpdated",
            },
        ),
    ]


async def test_channel_preserves_media_already_in_bridge_directory(tmp_path: Path) -> None:
    transport = RecordingTransport()
    media_dir = tmp_path / "bridge-media"
    media_dir.mkdir()
    image = media_dir / "image.png"
    image.write_bytes(b"image")
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, inbound_media_dir=media_dir),
        transport=cast("_BridgeTransport", transport),
    )

    await channel.send_media("chat", ChannelMedia(path=image, media_type="image"))

    assert await asyncio.to_thread(image.read_bytes) == b"image"


async def test_channel_rejects_media_outside_configured_outbound_root(tmp_path: Path) -> None:
    transport = RecordingTransport()
    root = tmp_path / "workspace"
    root.mkdir()
    outside = tmp_path / "outside.png"
    outside.write_bytes(b"image")
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, outbound_media_dir=root),
        transport=cast("_BridgeTransport", transport),
    )

    with pytest.raises(ChannelMediaError, match="escapes outbound root"):
        await channel.send_media("chat", ChannelMedia(path=outside, media_type="image"))

    assert transport.posts == []


async def test_channel_forwards_max_media_bytes_to_bridge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeProcess:
        stdout = None
        stderr = None
        returncode = None

    async def fake_create_subprocess_exec(
        *command: str,
        env: dict[str, str],
        stdout: object,
        stderr: object,
    ) -> FakeProcess:
        captured["command"] = command
        captured["env"] = env
        captured["stdout"] = stdout
        captured["stderr"] = stderr
        return FakeProcess()

    async def fake_wait_for_bridge() -> None:
        return None

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_create_subprocess_exec)
    config = WhatsAppChannelConfig(
        session_dir=tmp_path,
        bridge_command=("node", "bridge.js"),
        max_media_bytes=12345,
    )
    channel = WhatsAppChannel(config)
    monkeypatch.setattr(channel, "_wait_for_bridge", fake_wait_for_bridge)

    await channel._start_bridge()

    env = cast("dict[str, str]", captured["env"])
    assert env["WHATSAPP_MAX_MEDIA_BYTES"] == "12345"


async def test_channel_waits_for_bridge_health_before_polling(tmp_path: Path) -> None:
    transport = DelayedHealthTransport()
    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path),
        transport=cast("_BridgeTransport", transport),
    )

    await channel._wait_for_bridge()

    assert transport.calls == 2
    assert (await channel.status()).detail == "qr_pending"


async def test_channel_stop_cancels_poll_and_closes_transport(tmp_path: Path) -> None:
    poll_started = asyncio.Event()
    poll_cancelled = asyncio.Event()

    async def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "connected"})
        assert request.url.path == "/messages"
        poll_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            poll_cancelled.set()
        return httpx.Response(200, json=[])

    config = WhatsAppChannelConfig(session_dir=tmp_path)
    http_transport = ClosingMockTransport(handle)
    transport = _BridgeTransport(base_url=config.base_url, timeout=2, transport=http_transport)
    channel = WhatsAppChannel(config, transport=transport)
    for close_count in (1, 2):
        poll_started.clear()
        poll_cancelled.clear()
        await channel.start()
        try:
            await asyncio.wait_for(poll_started.wait(), timeout=1)
        finally:
            await channel.stop()
        assert poll_cancelled.is_set()
        assert http_transport.close_count == close_count
        assert (await channel.status()).connected is False


async def test_channel_failed_start_closes_transport_and_stops_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeProcess:
        stdout = None
        stderr = None
        returncode: int | None = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            assert self.returncode is not None
            return self.returncode

    process = FakeProcess()

    async def spawn(*_command: str, **_kwargs: object) -> FakeProcess:
        return process

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(503)

    monkeypatch.setattr("asyncio.create_subprocess_exec", spawn)
    monkeypatch.setattr(
        "deepagents_talon.channels.whatsapp.DEFAULT_BRIDGE_START_TIMEOUT_SECONDS", 0
    )
    config = WhatsAppChannelConfig(session_dir=tmp_path, bridge_command=("node", "bridge.js"))
    http_transport = ClosingMockTransport(handle)
    transport = _BridgeTransport(base_url=config.base_url, timeout=2, transport=http_transport)
    channel = WhatsAppChannel(config, transport=transport)

    with pytest.raises(_WhatsAppBridgeError, match="did not become ready before startup timeout"):
        await channel.start()

    assert process.returncode == 0
    assert http_transport.close_count == 1
    assert (await channel.status()).connected is False


async def test_channel_forwards_bridge_output_to_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stream = asyncio.StreamReader()
    channel = WhatsAppChannel(WhatsAppChannelConfig(session_dir=tmp_path))

    with caplog.at_level(logging.INFO, logger="deepagents_talon.channels.whatsapp"):
        task = asyncio.create_task(channel._forward_bridge_output(stream, logging.INFO))
        stream.feed_data(b"Scan this QR code to pair WhatsApp:\n")
        stream.feed_eof()
        await task

    assert "WhatsApp bridge: Scan this QR code to pair WhatsApp:" in caplog.text


async def test_restart_clears_exited_bridge_before_starting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExitedProcess:
        returncode = 1

        def terminate(self) -> None:
            msg = "an exited process must not be terminated"
            raise AssertionError(msg)

    channel = WhatsAppChannel(WhatsAppChannelConfig(session_dir=tmp_path))
    channel._process = cast("asyncio.subprocess.Process", ExitedProcess())
    started = False

    async def start_bridge() -> None:
        nonlocal started
        started = True
        assert channel._process is None

    monkeypatch.setattr(channel, "_start_bridge", start_bridge)

    await channel._restart_bridge()

    assert started


def test_bridge_script_is_packaged() -> None:
    assert _bridge_script_path().name == "bridge.js"
    assert _bridge_script_path().is_file()
    assert _bridge_script_path().with_name("id_compat.js").is_file()
    assert _bridge_script_path().with_name("package-lock.json").is_file()


@pytest.mark.parametrize("failure", [b"malformed JSON", b"\xff", None])
async def test_transport_wraps_ambiguous_failures_without_leaking_details(
    failure: bytes | None,
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if failure is not None:
            return httpx.Response(200, content=failure)
        msg = "sensitive connection details"
        raise httpx.ReadError(msg, request=request)

    transport = _BridgeTransport(
        base_url="http://127.0.0.1:3000", timeout=1, transport=httpx.MockTransport(handle)
    )
    try:
        with pytest.raises(_WhatsAppBridgeError, match="request failed: GET /health") as exc_info:
            await transport.get("/health")
    finally:
        await transport.aclose()

    assert exc_info.value.retryable is False
    assert exc_info.value.__context__ is None


async def test_channel_handles_bridge_error_payload_without_exposing_it(tmp_path: Path) -> None:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"success": False, "error": "private bridge details"})

    config = WhatsAppChannelConfig(session_dir=tmp_path)
    transport = _BridgeTransport(
        base_url=config.base_url, timeout=1, transport=httpx.MockTransport(handle)
    )
    channel = WhatsAppChannel(config, transport=transport)
    try:
        result = await channel.send_message("chat", "hello")
    finally:
        await channel.stop()

    assert result.success is False
    assert result.retryable is False
    assert result.error == "WhatsApp bridge returned an error"


async def test_health_watchdog_retries_failed_bridge_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnavailableTransport:
        async def get(self, path: str) -> object:
            assert path == "/health"
            msg = "bridge unavailable"
            raise _WhatsAppBridgeError(msg)

    channel = WhatsAppChannel(
        WhatsAppChannelConfig(session_dir=tmp_path, health_interval_seconds=0),
        transport=cast("_BridgeTransport", UnavailableTransport()),
    )
    restart_attempts = 0

    async def restart_bridge() -> None:
        nonlocal restart_attempts
        restart_attempts += 1
        if restart_attempts == 1:
            msg = "restart interrupted"
            raise _WhatsAppBridgeError(msg)
        channel._stopped.set()

    monkeypatch.setattr(channel, "_restart_bridge", restart_bridge)

    await channel._watch_health()

    assert restart_attempts == 2
