"""Telegram channel adapter backed by the Bot API over HTTPX.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import mimetypes
import re
import secrets
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import httpx

from deepagents_talon.channels.base import (
    DEFAULT_MAX_MEDIA_BYTES,
    MAX_TEXT_CHARS,
    ChannelExposure,
    ChannelExposureEnv,
    ChannelMediaError,
    ExposureMode,
    admits_operator_reaction,
    channel_exposure_from_env,
    chunk_text,
    dispatch_message,
    download_bounded_media,
    inbound_media_dir_from_config,
    max_media_bytes_from_env,
    message_with_media_paths,
    optional_str,
    parse_float,
    safe_filename_part,
    split_csv,
    validate_media,
    with_media_error,
)
from deepagents_talon.interfaces import (
    ChannelMedia,
    ChannelMessage,
    ChannelReaction,
    ChannelStatus,
    MessageHandler,
    ReactionHandler,
    SendResult,
)
from deepagents_talon.observability import log_debug_event
from deepagents_talon.pairing import SenderPairing, pairing_from_env

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator, Mapping
    from typing import BinaryIO

    from deepagents_talon.config import TalonConfig

logger = logging.getLogger(__name__)

DEFAULT_API_BASE = "https://api.telegram.org"
DEFAULT_POLL_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 1.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 35.0
MAX_CAPTION_CHARS = 1024
OPEN_EXPOSURE_ACK_ENV = "DEEPAGENTS_TALON_TELEGRAM_OPEN_ACK"
_ENV_PREFIX = "DEEPAGENTS_TALON_TELEGRAM"
_OFFSET_FILENAME = "telegram_offset.json"
_ALLOWED_UPDATES = ["message", "channel_post", "message_reaction"]
_C0_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_FILE_PATH_RE = re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")
_TELEGRAM_HTTP_ACTIVE: ContextVar[bool] = ContextVar("talon_telegram_http_active", default=False)
_TELEGRAM_HTTP_LOGGERS = tuple(
    logging.getLogger(name)
    for name in (
        "httpx",
        "httpcore.connection",
        "httpcore.http11",
        "httpcore.http2",
        "httpcore.proxy",
        "httpcore.socks",
    )
)


class _TelegramError(RuntimeError):
    """Raised when the Telegram Bot API reports or causes a transport error.

    Args:
        message: Error description.
        retry_after: Seconds to wait before retrying, as reported by a 429 response.
        error_type: Safe type name for an underlying transport error.
    """

    def __init__(
        self, message: str, *, retry_after: float | None = None, error_type: str | None = None
    ) -> None:
        """Initialize the Telegram error."""
        super().__init__(message)
        self.retry_after = retry_after
        self.error_type = error_type or type(self).__name__


@dataclass(frozen=True, slots=True)
class _TelegramMediaInfo:
    """Media metadata extracted from an inbound Telegram message."""

    media_type: str
    file_id: str
    file_name: str | None = None
    mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class TelegramChannelConfig:
    """Configuration for the Telegram channel adapter.

    Args:
        bot_token: Telegram Bot API authentication token.
        session_dir: Directory for Telegram session state (offset file).
        inbound_media_dir: Directory where inbound media is downloaded.
        outbound_media_dir: Optional root that outbound media must remain under.
        api_base: Telegram Bot API base URL.
        exposure: Inbound trigger policy.
        poll_timeout_seconds: Long-polling timeout passed to getUpdates.
        poll_interval_seconds: Delay between getUpdates calls.
        request_timeout_seconds: Per-request HTTP timeout for Bot API calls.
        max_media_bytes: Maximum media bytes allowed for inbound downloads and
            outbound local files before provider-specific limits are applied.
        allowed_user_ids: Telegram user IDs allowed to trigger private chats in
            allowlist exposure mode.
        pairing: Optional sender pairing policy that admits approved private-chat
            senders and issues codes to unknown ones.
    """

    bot_token: str = field(repr=False)
    session_dir: Path
    inbound_media_dir: Path | None = None
    outbound_media_dir: Path | None = None
    api_base: str = DEFAULT_API_BASE
    exposure: ChannelExposure = field(default_factory=ChannelExposure)
    poll_timeout_seconds: float = DEFAULT_POLL_TIMEOUT_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_media_bytes: int = DEFAULT_MAX_MEDIA_BYTES
    allowed_user_ids: frozenset[str] = field(default_factory=frozenset)
    pairing: SenderPairing | None = None

    @classmethod
    def from_talon_config(cls, config: TalonConfig) -> TelegramChannelConfig:
        """Build Telegram channel configuration from Talon environment values.

        Args:
            config: Talon process configuration.

        Returns:
            Telegram channel configuration.

        Raises:
            ValueError: If the bot token is missing or exposure config is invalid.
        """
        env = config.env
        token = env.get("DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN") or env.get("TELEGRAM_BOT_TOKEN")
        if not token:
            msg = (
                "Telegram bot token is required "
                "(DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN or TELEGRAM_BOT_TOKEN)"
            )
            raise ValueError(msg)
        session = Path(
            env.get("DEEPAGENTS_TALON_TELEGRAM_SESSION_DIR", str(config.channel_dir / "telegram")),
        )
        exposure = channel_exposure_from_env(
            env,
            ChannelExposureEnv(
                provider="Telegram",
                env_prefix=_ENV_PREFIX,
                open_ack=OPEN_EXPOSURE_ACK_ENV,
                require_self_operator=True,
            ),
        )
        return cls(
            bot_token=token,
            session_dir=session,
            inbound_media_dir=inbound_media_dir_from_config(config, provider="telegram"),
            outbound_media_dir=config.outbound_media_dir,
            api_base=env.get("DEEPAGENTS_TALON_TELEGRAM_API_BASE", DEFAULT_API_BASE),
            exposure=exposure,
            poll_timeout_seconds=parse_float(
                env.get("DEEPAGENTS_TALON_TELEGRAM_POLL_TIMEOUT_SECONDS"),
                DEFAULT_POLL_TIMEOUT_SECONDS,
            ),
            poll_interval_seconds=parse_float(
                env.get("DEEPAGENTS_TALON_TELEGRAM_POLL_INTERVAL_SECONDS"),
                DEFAULT_POLL_INTERVAL_SECONDS,
            ),
            request_timeout_seconds=parse_float(
                env.get("DEEPAGENTS_TALON_TELEGRAM_REQUEST_TIMEOUT_SECONDS"),
                DEFAULT_REQUEST_TIMEOUT_SECONDS,
            ),
            max_media_bytes=max_media_bytes_from_env(env),
            allowed_user_ids=frozenset(
                split_csv(env.get("DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_USERS", "")),
            ),
            pairing=pairing_from_env(
                env,
                provider="telegram",
                env_prefix=_ENV_PREFIX,
                open_exposure=exposure.mode == ExposureMode.OPEN,
                home=config.home,
            ),
        )

    @property
    def offset_file(self) -> Path:
        """Path to the persisted getUpdates offset file."""
        return self.session_dir / _OFFSET_FILENAME


class _TelegramTransport:
    """Reusable asynchronous client for the Telegram Bot API."""

    def __init__(
        self,
        *,
        api_base: str,
        token: str,
        timeout: float,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Validate transport settings without opening a client."""
        self._api_base = _validate_api_base(api_base)
        if not re.fullmatch(r"[A-Za-z0-9_:-]+", token):
            msg = "Telegram bot token contains invalid characters"
            raise ValueError(msg)
        if not math.isfinite(timeout) or timeout <= 0:
            msg = "Telegram request timeout must be finite and positive"
            raise ValueError(msg)
        self._token = token
        self._timeout = timeout
        self._http_transport = http_transport
        self._client: httpx.AsyncClient | None = None

    def open(self) -> None:
        """Open the shared client for the channel lifecycle."""
        if self._client is None:
            self._client = self._new_client()

    async def close(self) -> None:
        """Release the shared client and its connections."""
        client, self._client = self._client, None
        if client is not None:
            with _suppress_http_logs():
                await client.aclose()

    def _new_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._timeout,
            follow_redirects=False,
            trust_env=self._api_base.scheme == "https",
            transport=self._http_transport,
        )

    @asynccontextmanager
    async def _request_client(self) -> AsyncGenerator[httpx.AsyncClient]:
        with _suppress_http_logs():
            if self._client is not None:
                yield self._client
            else:
                async with self._new_client() as client:
                    yield client

    def _url(self, path: str) -> httpx.URL:
        return self._api_base.copy_with(
            raw_path=self._api_base.raw_path.rstrip(b"/") + f"/{path}".encode("ascii"),
        )

    async def call(self, method: str, **params: object) -> object:
        """Send exactly the Bot API method's JSON parameters and return its result."""
        return await self._post(method, content=json.dumps(params).encode())

    async def upload(
        self,
        method: str,
        *,
        file_field: str,
        file_path: Path,
        **params: object,
    ) -> object:
        """Upload one local file with the Bot API method's form parameters."""
        data = {key: _form_field_value(value) for key, value in params.items() if value is not None}
        filename = _C0_CONTROL_RE.sub("", file_path.name) or "file"
        mime_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        with file_path.open("rb") as file:
            return await self._post(
                method, data=data, files={file_field: (filename, file, mime_type)}
            )

    async def _post(
        self,
        method: str,
        *,
        content: bytes | None = None,
        data: dict[str, str] | None = None,
        files: dict[str, tuple[str, BinaryIO, str]] | None = None,
    ) -> object:
        event = "telegram.api.upload.failed" if files is not None else "telegram.api.request.failed"
        try:
            async with self._request_client() as client:
                response = await client.post(
                    self._url(f"bot{self._token}/{method}"),
                    content=content,
                    headers={"content-type": "application/json"} if content is not None else None,
                    data=data,
                    files=files,
                )
            return _bot_api_result(response, method)
        except (httpx.HTTPError, httpx.InvalidURL) as error:
            error_type = type(error).__name__
            log_debug_event(logger, event, error_type=error_type, method=method)
            msg = f"Telegram Bot API request failed: {method}"
            raise _TelegramError(msg, error_type=error_type) from None
        except _TelegramError as error:
            log_debug_event(logger, event, error_type=error.error_type, method=method)
            raise

    async def download(self, file_path: str, destination: Path, *, max_bytes: int) -> None:
        """Download from a relative path that stays under the configured Bot API."""
        msg = "Telegram getFile response contains an invalid relative file_path"
        if not _FILE_PATH_RE.fullmatch(file_path) or {".", ".."}.intersection(file_path.split("/")):
            raise ChannelMediaError(msg)
        try:
            url = self._url(f"file/bot{self._token}/{file_path}")
        except httpx.InvalidURL:
            raise ChannelMediaError(msg) from None
        async with self._request_client() as client:
            await download_bounded_media(client, url, destination, max_bytes=max_bytes)


def _validate_api_base(value: str) -> httpx.URL:
    msg = "Telegram API base must be an absolute HTTP(S) URL without userinfo, query, or fragment"
    try:
        url = httpx.URL(value)
    except httpx.InvalidURL:
        raise ValueError(msg) from None
    authority = value.partition("://")[2].partition("/")[0]
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or "@" in authority
        or any(char.isspace() for char in authority)
        or any(char in value for char in "?#\\")
    ):
        raise ValueError(msg)
    return url


@contextmanager
def _suppress_http_logs() -> Generator[None]:
    """Keep credentials out of HTTPX and HTTPcore logs for this operation only."""

    def allow_record(_record: logging.LogRecord) -> bool:
        return not _TELEGRAM_HTTP_ACTIVE.get()

    context_token = _TELEGRAM_HTTP_ACTIVE.set(True)
    for source in _TELEGRAM_HTTP_LOGGERS:
        source.addFilter(allow_record)
    try:
        yield
    finally:
        for source in _TELEGRAM_HTTP_LOGGERS:
            source.removeFilter(allow_record)
        _TELEGRAM_HTTP_ACTIVE.reset(context_token)


class TelegramChannel:
    """Channel adapter for Telegram via the Bot API with long polling.

    Only private chats and channel posts are processed. Messages from group
    and supergroup chats are silently dropped during parsing.
    """

    def __init__(
        self,
        config: TelegramChannelConfig,
        *,
        transport: _TelegramTransport | None = None,
    ) -> None:
        """Initialize the Telegram channel without starting it.

        Args:
            config: Telegram channel configuration.
            transport: Optional test transport implementing the Bot API.
        """
        self.config = config
        self._owns_transport = transport is None
        self._transport = (
            transport
            if transport is not None
            else _TelegramTransport(
                api_base=config.api_base,
                token=config.bot_token,
                timeout=config.request_timeout_seconds,
            )
        )
        self._handler: MessageHandler | None = None
        self._reaction_handler: ReactionHandler | None = None
        self._poll: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()
        self._status = ChannelStatus(provider="telegram", connected=False, detail="disconnected")
        self._exposure = config.exposure
        self._bot_id: str | None = None
        self._bot_username: str | None = None
        self._offset = 0

    def set_message_handler(self, handler: MessageHandler) -> None:
        """Register the host callback for inbound messages.

        Args:
            handler: Coroutine callback invoked for accepted inbound messages.
        """
        self._handler = handler

    def set_reaction_handler(self, handler: ReactionHandler) -> None:
        """Register the host callback for inbound reactions.

        Args:
            handler: Coroutine callback invoked for accepted inbound reactions.
        """
        self._reaction_handler = handler

    async def start(self) -> None:
        """Load persisted offset, call getMe, and start the long-polling loop."""
        if self._poll is not None:
            return
        log_debug_event(
            logger,
            "telegram.channel.starting",
            exposure=self._exposure.mode.value,
            inbound_media_enabled=self.config.inbound_media_dir is not None,
            poll_interval_seconds=self.config.poll_interval_seconds,
            poll_timeout_seconds=self.config.poll_timeout_seconds,
        )
        self.config.session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.config.session_dir.chmod(0o700)
        if self.config.inbound_media_dir is not None:
            self.config.inbound_media_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.config.inbound_media_dir.chmod(0o700)
        self._stopped.clear()
        self._offset = _load_offset(self.config.offset_file)
        if self._owns_transport:
            self._transport.open()
        try:
            await self._identify_bot()
            self._poll = asyncio.create_task(self._poll_updates(), name="talon:telegram:poll")
        except BaseException:
            if self._owns_transport:
                await self._transport.close()
            raise
        log_debug_event(
            logger,
            "telegram.channel.started",
            connected=self._status.connected,
            offset_loaded=self._offset > 0,
        )

    async def stop(self) -> None:
        """Stop polling and release the HTTP client owned by the channel."""
        log_debug_event(logger, "telegram.channel.stopping", poll_active=self._poll is not None)
        self._stopped.set()
        try:
            if self._poll is not None:
                self._poll.cancel()
                await asyncio.gather(self._poll, return_exceptions=True)
                self._poll = None
        finally:
            if self._owns_transport:
                await self._transport.close()
            self._status = ChannelStatus(
                provider="telegram", connected=False, detail="disconnected"
            )
        log_debug_event(logger, "telegram.channel.stopped")

    async def send_message(self, conversation_id: str, text: str) -> SendResult:
        """Send chunked plain text.

        Args:
            conversation_id: Telegram chat id.
            text: Message content to send.

        Returns:
            Result indicating whether the send succeeded.
        """
        chunks = chunk_text(text, limit=MAX_TEXT_CHARS)
        log_debug_event(
            logger,
            "telegram.outbound.text.started",
            chunk_count=len(chunks),
            text_chars=len(text),
        )
        for chunk in chunks:
            payload = await self._transport.call(
                "sendMessage",
                chat_id=conversation_id,
                text=chunk,
            )
        message_id = _extract_telegram_message_id(payload)
        log_debug_event(
            logger,
            "telegram.outbound.text.completed",
            chunk_count=len(chunks),
            message_id_present=message_id is not None,
        )
        return SendResult(success=True, message_id=message_id)

    async def send_media(self, conversation_id: str, media: ChannelMedia) -> SendResult:
        """Send validated image, video, or document media to a Telegram chat.

        Args:
            conversation_id: Telegram chat id.
            media: Media payload to send.

        Returns:
            Result indicating whether the send succeeded.

        Raises:
            ChannelMediaError: If the media is too large or invalid.
        """
        checked = validate_media(
            media,
            root=self.config.outbound_media_dir,
            max_bytes=self.config.max_media_bytes,
        )
        caption = await self._media_caption(conversation_id, checked.caption)
        method, file_field = _telegram_send_method(checked.media_type)
        log_debug_event(
            logger,
            "telegram.outbound.media.started",
            caption_present=caption is not None,
            media_type=checked.media_type,
            method=method,
        )
        params: dict[str, object] = {"chat_id": conversation_id}
        if caption:
            params["caption"] = caption
        payload = await self._transport.upload(
            method,
            file_field=file_field,
            file_path=checked.path,
            **params,
        )
        message_id = _extract_telegram_message_id(payload)
        log_debug_event(
            logger,
            "telegram.outbound.media.completed",
            media_type=checked.media_type,
            message_id_present=message_id is not None,
            method=method,
        )
        return SendResult(success=True, message_id=message_id)

    async def send_typing(self, conversation_id: str) -> None:
        """Send a Telegram typing indicator.

        Args:
            conversation_id: Telegram chat id.
        """
        try:
            await self._transport.call(
                "sendChatAction",
                chat_id=conversation_id,
                action="typing",
            )
        except _TelegramError as error:
            log_debug_event(
                logger,
                "telegram.outbound.typing.failed",
                error_type=error.error_type,
            )

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> SendResult:
        """Edit a previously sent Telegram message.

        Args:
            conversation_id: Telegram chat id.
            message_id: Telegram message id.
            text: Replacement message content.

        Returns:
            Result indicating whether the edit succeeded.
        """
        await self._transport.call(
            "editMessageText",
            chat_id=conversation_id,
            message_id=int(message_id),
            text=text,
        )
        return SendResult(success=True, message_id=message_id)

    async def status(self) -> ChannelStatus:
        """Report the most recent Telegram Bot API connection status."""
        return self._status

    async def _identify_bot(self) -> None:
        log_debug_event(logger, "telegram.bot.identification.started")
        try:
            payload = await self._transport.call("getMe")
        except _TelegramError as error:
            logger.log(logging.ERROR, "Telegram getMe failed during startup")
            log_debug_event(
                logger,
                "telegram.bot.identification.failed",
                error_type=error.error_type,
            )
            self._status = ChannelStatus(
                provider="telegram",
                connected=False,
                detail="getMe failed",
            )
            return
        result = _extract_result(payload)
        bot_id = result.get("id") if isinstance(result, dict) else None
        if isinstance(bot_id, int):
            self._bot_id = str(bot_id)
        username = result.get("username") if isinstance(result, dict) else None
        if isinstance(username, str):
            self._bot_username = username
            logger.info("Telegram bot connected")
        log_debug_event(
            logger,
            "telegram.bot.identification.completed",
            bot_id_present=self._bot_id is not None,
            username_present=self._bot_username is not None,
        )
        self._status = ChannelStatus(
            provider="telegram",
            connected=True,
            detail=f"connected as @{username}" if isinstance(username, str) else "connected",
        )

    async def _media_caption(self, conversation_id: str, caption: str | None) -> str | None:
        if not caption:
            return None
        if len(caption) <= MAX_CAPTION_CHARS:
            return caption
        await self.send_message(conversation_id, caption)
        return None

    async def _poll_updates(self) -> None:
        while not self._stopped.is_set():
            try:
                payload = await self._transport.call(
                    "getUpdates",
                    offset=self._offset,
                    timeout=int(self.config.poll_timeout_seconds),
                    allowed_updates=_ALLOWED_UPDATES,
                )
                updates = _extract_updates(payload)
                if updates:
                    log_debug_event(
                        logger,
                        "telegram.poll.batch.received",
                        update_count=len(updates),
                    )
                self._status = ChannelStatus(
                    provider="telegram",
                    connected=True,
                    detail="polling",
                )
                for update in updates:
                    await self._process_update(update)
                if updates:
                    self._advance_offset(updates)
                    log_debug_event(
                        logger,
                        "telegram.poll.batch.completed",
                        update_count=len(updates),
                    )
            except _TelegramError as error:
                delay = (
                    error.retry_after
                    if error.retry_after is not None
                    else self.config.poll_interval_seconds
                )
                logger.warning("Telegram long-polling error; retrying after %.1fs", delay)
                log_debug_event(
                    logger,
                    "telegram.poll.retrying",
                    error_type=error.error_type,
                    retry_after_seconds=delay,
                    server_retry_after=error.retry_after is not None,
                )
                self._status = ChannelStatus(
                    provider="telegram",
                    connected=False,
                    detail="polling error",
                )
                await asyncio.sleep(delay)
                continue
            await asyncio.sleep(self.config.poll_interval_seconds)

    def _advance_offset(self, updates: list[dict[str, object]]) -> None:
        """Advance the persisted offset past the last update in the batch.

        Args:
            updates: Updates from a single getUpdates response.
        """
        max_id = -1
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int) and update_id >= max_id:
                max_id = update_id
        if max_id < 0:
            return
        next_offset = max_id + 1
        if next_offset <= self._offset:
            return
        self._offset = next_offset
        _save_offset(self.config.offset_file, self._offset)

    async def _process_update(self, update: dict[str, object]) -> None:
        reaction = _parse_reaction_update(update)
        if reaction is not None:
            await self._process_reaction(reaction)
            return

        message = _parse_update(update)
        if message is None:
            return
        message = _with_from_self(message, self._bot_id)
        if not self._admits(message):
            log_debug_event(
                logger,
                "telegram.inbound.message.rejected",
                exposure=self._exposure.mode.value,
                has_media=bool(message.metadata.get("has_media")),
                text_chars=len(message.text),
            )
            if self.config.pairing is not None:
                await self.config.pairing.offer(message, self.send_message)
            return
        message = await self._prepare_inbound_media(message)
        log_debug_event(
            logger,
            "telegram.inbound.message.dispatching",
            has_media=bool(message.metadata.get("has_media")),
            media_type=message.metadata.get("media_type"),
            text_chars=len(message.text),
        )
        await dispatch_message(self._handler, message, provider="Telegram")
        log_debug_event(logger, "telegram.inbound.message.dispatched")

    def _admits(self, message: ChannelMessage) -> bool:
        if _allows_telegram_message(self._exposure, self.config.allowed_user_ids, message):
            return True
        return self.config.pairing is not None and self.config.pairing.admits(message)

    async def _process_reaction(self, reaction: ChannelReaction) -> None:
        if not admits_operator_reaction(
            reaction, self._exposure, self.config.allowed_user_ids, self.config.pairing
        ):
            log_debug_event(
                logger,
                "telegram.inbound.reaction.rejected",
                exposure=self._exposure.mode.value,
            )
            return
        log_debug_event(logger, "telegram.inbound.reaction.dispatching")
        await self._dispatch_reaction(reaction)
        log_debug_event(logger, "telegram.inbound.reaction.dispatched")

    async def _dispatch_reaction(self, reaction: ChannelReaction) -> None:
        if self._reaction_handler is None:
            logger.warning("Dropping Telegram reaction because no handler is registered")
            return
        await self._reaction_handler(reaction)

    async def _prepare_inbound_media(self, message: ChannelMessage) -> ChannelMessage:
        media_type = message.metadata.get("media_type")
        file_id = message.metadata.get("file_id")
        if not isinstance(media_type, str) or not isinstance(file_id, str):
            return message
        if self.config.inbound_media_dir is None:
            return message

        try:
            destination = await self._download_inbound_media(
                file_id,
                media_type=media_type,
                message_id=message.message_id,
            )
        except (ChannelMediaError, _TelegramError, OSError) as error:
            logger.warning("Skipping Telegram inbound media after download failure")
            log_debug_event(
                logger,
                "telegram.inbound.media.failed",
                error_type=type(error).__name__,
                media_type=media_type,
            )
            return with_media_error(
                message,
                "Telegram media could not be stored" if isinstance(error, OSError) else str(error),
            )
        path = str(destination)
        mime_type = _downloaded_mime_type(destination, dict(message.metadata))
        log_debug_event(
            logger,
            "telegram.inbound.media.completed",
            media_type=media_type,
            mime_type_present=mime_type is not None,
        )
        return message_with_media_paths(
            message,
            media_paths=[path],
            mime_types=[mime_type] if mime_type is not None else [],
        )

    async def _download_inbound_media(
        self,
        file_id: str,
        *,
        media_type: str,
        message_id: str | None,
    ) -> Path:
        """Download a file from the Telegram Bot API.

        Args:
            file_id: Telegram file identifier.
            media_type: Normalized media category.
            message_id: Telegram message identifier used to name the file.

        Returns:
            Local path to the downloaded file.
        """
        payload = await self._transport.call("getFile", file_id=file_id)
        result = _extract_result(payload)
        file_path = result.get("file_path") if isinstance(result, dict) else None
        if not isinstance(file_path, str):
            msg = "Telegram getFile response missing file_path"
            raise _TelegramError(msg)
        file_size = result.get("file_size") if isinstance(result, dict) else None
        if isinstance(file_size, int) and file_size > self.config.max_media_bytes:
            msg = (
                "Telegram media is too large: "
                f"{file_size} bytes exceeds {self.config.max_media_bytes}"
            )
            raise ChannelMediaError(msg)
        if self.config.inbound_media_dir is None:
            msg = "Telegram inbound media directory is not configured"
            raise _TelegramError(msg)
        suffix = _safe_suffix(file_path, media_type)
        destination = self.config.inbound_media_dir / _inbound_media_filename(
            message_id=message_id,
            file_id=file_id,
            suffix=suffix,
        )
        await self._transport.download(
            file_path, destination, max_bytes=self.config.max_media_bytes
        )
        return destination


def _telegram_send_method(media_type: str) -> tuple[str, str]:
    """Return the Bot API method and file field for a media type."""
    if media_type == "image":
        return ("sendPhoto", "photo")
    if media_type == "video":
        return ("sendVideo", "video")
    return ("sendDocument", "document")


def _form_field_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return str(value)


def _with_from_self(message: ChannelMessage, bot_id: str | None) -> ChannelMessage:
    if bot_id is None or message.sender_id != bot_id:
        return message
    metadata = dict(message.metadata)
    metadata["from_self"] = True
    return replace(message, metadata=metadata)


def _allows_telegram_message(
    exposure: ChannelExposure,
    allowed_user_ids: frozenset[str],
    message: ChannelMessage,
) -> bool:
    if (
        exposure.mode == ExposureMode.ALLOWLIST
        and message.metadata.get("chat_type") == "private"
        and message.sender_id in allowed_user_ids
    ):
        return True
    return exposure.allows(message)


_MIME_RE = re.compile(r"^[a-z]+/[a-z0-9.+\-]+$")


def _downloaded_mime_type(path: Path, metadata: dict[str, object]) -> str | None:
    """Determine MIME type for a downloaded media file.

    Checks metadata-provided MIME types first, falling back to file extension
    guessing. Metadata values are validated against the standard MIME format
    (``type/subtype``) rather than naively checking for a slash.
    """
    raw = metadata.get("mime_type")
    if isinstance(raw, str) and _MIME_RE.match(raw):
        return raw
    raw_many = metadata.get("media_mime_types")
    if isinstance(raw_many, list):
        for item in raw_many:
            if isinstance(item, str) and _MIME_RE.match(item):
                return item
    guessed, _ = mimetypes.guess_type(path)
    return guessed


def _safe_suffix(file_path: str, media_type: str) -> str:
    suffix = Path(file_path).suffix.lower()
    if media_type == "voice" and suffix in {".oga", ".opus"}:
        return ".ogg"
    if re.fullmatch(r"\.[a-z0-9]{1,16}", suffix):
        return suffix
    if media_type == "image":
        return ".jpg"
    if media_type == "voice":
        return ".ogg"
    if media_type == "video":
        return ".mp4"
    return ".bin"


def _inbound_media_filename(
    *,
    message_id: str | None,
    file_id: str,
    suffix: str,
) -> str:
    message = safe_filename_part(message_id or "message")[:64]
    token = safe_filename_part(file_id)[-24:]
    return f"{message}_{token}{suffix}"


def _bot_api_result(response: httpx.Response, method: str) -> object:
    if response.is_redirect:
        msg = f"Telegram Bot API request redirected: {method}"
        raise _TelegramError(msg)
    try:
        payload = json.loads(response.content.decode())
    except ValueError as error:
        if response.is_success:
            msg = f"Telegram Bot API request failed: {method}"
            raise _TelegramError(msg, error_type=type(error).__name__) from None
        payload = None
    values = cast("Mapping[str, object]", payload) if isinstance(payload, dict) else None
    if not response.is_success or (values is not None and not values.get("ok", True)):
        status = "" if response.is_success else f" (HTTP {response.status_code})"
        msg = f"Telegram Bot API error: {method}{status}"
        raise _TelegramError(msg, retry_after=_retry_after(values) if values is not None else None)
    if values is None:
        msg = "Telegram Bot API response must be an object"
        raise _TelegramError(msg)
    return values.get("result")


def _retry_after(payload: Mapping[str, object]) -> float | None:
    parameters = payload.get("parameters")
    raw = payload.get("retry_after")
    if isinstance(parameters, dict):
        raw = parameters.get("retry_after", raw)
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        return None
    try:
        seconds = float(raw)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _extract_result(result: object) -> dict[str, object]:
    """Extract a dict result from a validated Bot API response.

    Args:
        result: Validated ``result`` field from a Bot API response.

    Returns:
        The result object as a dict.

    Raises:
        _TelegramError: If the result is not a dict.
    """
    if not isinstance(result, dict):
        msg = "Telegram Bot API response missing result"
        raise _TelegramError(msg)
    return cast("dict[str, object]", result)


def _extract_telegram_message_id(payload: object) -> str | None:
    """Extract a message id from a Bot API send response payload."""
    result = _extract_result(payload)
    message_id = result.get("message_id")
    if isinstance(message_id, int):
        return str(message_id)
    return None


def _extract_updates(result: object) -> list[dict[str, object]]:
    """Extract the list of updates from a getUpdates response result.

    Args:
        result: Validated ``result`` field from a getUpdates response.

    Returns:
        List of update objects.

    Raises:
        _TelegramError: If the result is not a list.
    """
    if not isinstance(result, list):
        msg = "Telegram getUpdates result must be a list"
        raise _TelegramError(msg)
    return [cast("dict[str, object]", item) for item in result if isinstance(item, dict)]


def _parse_update(update: Mapping[str, object]) -> ChannelMessage | None:
    """Parse a single Telegram update into a ChannelMessage.

    Args:
        update: Raw update object from getUpdates.

    Returns:
        Parsed channel message, or ``None`` if the update should be skipped.
    """
    values = _message_values(update)
    if values is None:
        return None
    return ChannelMessage(
        conversation_id=str(values.chat_id),
        text=_message_text(values.msg),
        sender_id=_sender_id(values.msg),
        message_id=str(values.message_id),
        metadata=_message_metadata(values.msg, chat_type=values.chat_type),
    )


def _parse_reaction_update(update: Mapping[str, object]) -> ChannelReaction | None:
    """Parse a Telegram message_reaction update into a ChannelReaction.

    Args:
        update: Raw update object from getUpdates.

    Returns:
        Parsed channel reaction, or ``None`` if required fields are missing.
    """
    values = _reaction_values(update)
    if values is None:
        return None
    return ChannelReaction(
        conversation_id=str(values.chat_id),
        message_id=str(values.message_id),
        emoji=values.emoji,
        sender_id=values.sender_id,
        metadata={
            "provider": "telegram",
            "chat_type": values.chat_type,
        },
    )


class _ReactionValues(NamedTuple):
    """Parsed core fields from a Telegram reaction update payload."""

    chat_id: int
    message_id: int
    chat_type: str
    sender_id: str
    emoji: str


class _MessageValues(NamedTuple):
    """Parsed core fields from a Telegram update payload."""

    msg: Mapping[str, object]
    chat_id: int
    message_id: int
    chat_type: str


def _message_values(
    update: Mapping[str, object],
) -> _MessageValues | None:
    message = update.get("message")
    expected_chat_type = "private"
    if not isinstance(message, dict):
        message = update.get("channel_post")
        expected_chat_type = "channel"
    if not isinstance(message, dict):
        return None
    msg = cast("Mapping[str, object]", message)
    chat = msg.get("chat")
    if not isinstance(chat, dict):
        return None
    chat_values = cast("Mapping[str, object]", chat)
    chat_type = chat_values.get("type")
    if chat_type != expected_chat_type:
        logger.debug(
            "Skipping Telegram update with chat type %r (expected %r)",
            chat_type,
            expected_chat_type,
        )
        return None
    chat_id = chat_values.get("id")
    if not isinstance(chat_id, int):
        return None
    message_id = msg.get("message_id")
    if not isinstance(message_id, int):
        return None
    return _MessageValues(
        msg=msg,
        chat_id=chat_id,
        message_id=message_id,
        chat_type=expected_chat_type,
    )


def _reaction_values(update: Mapping[str, object]) -> _ReactionValues | None:
    raw = update.get("message_reaction")
    if not isinstance(raw, dict):
        return None
    reaction = cast("Mapping[str, object]", raw)
    chat = _reaction_chat(reaction)
    message_id = reaction.get("message_id")
    sender_id = _reaction_sender_id(reaction)
    emoji = _reaction_emoji(reaction.get("new_reaction"))
    if chat is None or not isinstance(message_id, int) or sender_id is None or emoji is None:
        return None
    return _ReactionValues(
        chat_id=chat.chat_id,
        message_id=message_id,
        chat_type=chat.chat_type,
        sender_id=sender_id,
        emoji=emoji,
    )


class _ReactionChat(NamedTuple):
    """Parsed chat fields from a Telegram reaction payload."""

    chat_id: int
    chat_type: str


def _reaction_chat(reaction: Mapping[str, object]) -> _ReactionChat | None:
    chat = reaction.get("chat")
    if not isinstance(chat, dict):
        return None
    chat_values = cast("Mapping[str, object]", chat)
    chat_id = chat_values.get("id")
    chat_type = chat_values.get("type")
    if not isinstance(chat_id, int) or not isinstance(chat_type, str):
        return None
    return _ReactionChat(chat_id=chat_id, chat_type=chat_type)


def _sender_id(msg: Mapping[str, object]) -> str | None:
    sender = msg.get("from")
    if isinstance(sender, dict):
        sender_id_raw = cast("Mapping[str, object]", sender).get("id")
        if isinstance(sender_id_raw, int):
            return str(sender_id_raw)
    return None


def _reaction_sender_id(reaction: Mapping[str, object]) -> str | None:
    sender = reaction.get("user")
    if not isinstance(sender, dict):
        return None
    sender_id_raw = cast("Mapping[str, object]", sender).get("id")
    if isinstance(sender_id_raw, int):
        return str(sender_id_raw)
    return None


def _reaction_emoji(value: object) -> str | None:
    if not isinstance(value, list):
        return None
    for item in value:
        if not isinstance(item, dict):
            continue
        reaction = cast("Mapping[str, object]", item)
        if reaction.get("type") != "emoji":
            continue
        emoji = reaction.get("emoji")
        if isinstance(emoji, str) and emoji:
            return emoji
    return None


def _message_text(msg: Mapping[str, object]) -> str:
    text = msg.get("text")
    if not isinstance(text, str):
        text = msg.get("caption")
    if not isinstance(text, str):
        return ""
    return text


def _message_metadata(msg: Mapping[str, object], *, chat_type: str) -> dict[str, object]:
    metadata: dict[str, object] = {
        "provider": "telegram",
        "chat_type": chat_type,
        "from_self": False,
    }

    reply = msg.get("reply_to_message")
    if isinstance(reply, dict) and isinstance(prompt_id := reply.get("message_id"), int):
        metadata["quoted_message_id"] = str(prompt_id)

    media_info = _extract_media_info(msg)
    if media_info is not None:
        metadata["media_type"] = media_info.media_type
        metadata["file_id"] = media_info.file_id
        if media_info.file_name is not None:
            metadata["file_name"] = media_info.file_name
        if media_info.mime_type is not None:
            metadata["mime_type"] = media_info.mime_type
            metadata["media_mime_types"] = [media_info.mime_type]

    return metadata


def _extract_media_info(msg: Mapping[str, object]) -> _TelegramMediaInfo | None:
    """Extract media type and file_id from a Telegram message.

    Args:
        msg: Telegram message object.

    Returns:
        Media info, or `None` if the message has no media.
    """
    photo = msg.get("photo")
    voice = msg.get("voice") or msg.get("audio")
    video = msg.get("video") or msg.get("video_note")
    document = msg.get("document")
    if isinstance(photo, list) and photo:
        file_id = _largest_photo_file_id(photo)
        if file_id is not None:
            return _TelegramMediaInfo(media_type="image", file_id=file_id)
    if isinstance(voice, dict):
        values = cast("Mapping[str, object]", voice)
        file_id = values.get("file_id")
        if isinstance(file_id, str):
            return _TelegramMediaInfo(
                media_type="voice",
                file_id=file_id,
                mime_type=optional_str(values.get("mime_type")),
            )
    if isinstance(video, dict):
        values = cast("Mapping[str, object]", video)
        file_id = values.get("file_id")
        if isinstance(file_id, str):
            return _TelegramMediaInfo(
                media_type="video",
                file_id=file_id,
                file_name=optional_str(values.get("file_name")),
                mime_type=optional_str(values.get("mime_type")),
            )
    if isinstance(document, dict):
        values = cast("Mapping[str, object]", document)
        file_id = values.get("file_id")
        if isinstance(file_id, str):
            file_name = optional_str(values.get("file_name"))
            mime_type = optional_str(values.get("mime_type"))
            return _TelegramMediaInfo(
                media_type=_document_media_type(file_name=file_name, mime_type=mime_type),
                file_id=file_id,
                file_name=file_name,
                mime_type=mime_type,
            )
    return None


def _document_media_type(*, file_name: str | None, mime_type: str | None) -> str:
    guessed = mimetypes.guess_type(file_name)[0] if file_name else None
    for candidate in (mime_type, guessed):
        if candidate is not None:
            if candidate.startswith("audio/"):
                return "voice"
            if candidate.startswith("video/"):
                return "video"
    return "document"


def _photo_size(size: dict[str, object]) -> int:
    """Extract a numeric file_size from a Telegram photo size object."""
    raw = size.get("file_size")
    return raw if isinstance(raw, int) else 0


def _largest_photo_file_id(photo_sizes: object) -> str | None:
    """Extract the file_id of the largest photo size from a photo array.

    Args:
        photo_sizes: List of photo size objects from a Telegram message.

    Returns:
        File id of the largest photo, or ``None``.
    """
    if not isinstance(photo_sizes, list):
        return None
    sizes = [cast("dict[str, object]", s) for s in photo_sizes if isinstance(s, dict)]
    if not sizes:
        return None
    best = max(sizes, key=_photo_size)
    file_id = best.get("file_id")
    return file_id if isinstance(file_id, str) else None


# --- Offset persistence (ticket 23) ---


def _load_offset(offset_file: Path) -> int:
    """Load the persisted getUpdates offset from disk.

    Args:
        offset_file: Path to the offset state file.

    Returns:
        Persisted offset value, or ``0`` if the file is missing or corrupt.
    """
    if not offset_file.is_file():
        return 0
    try:
        data = json.loads(offset_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError, OSError:
        logger.warning("Telegram offset file is corrupt or unreadable; starting with offset=0")
        return 0
    offset = data.get("offset") if isinstance(data, dict) else None
    if not isinstance(offset, int) or offset < 0:
        logger.warning("Telegram offset file contains invalid offset; starting with offset=0")
        return 0
    return offset


def _save_offset(offset_file: Path, offset: int) -> None:
    """Atomically persist the getUpdates offset to disk.

    Args:
        offset_file: Path to the offset state file.
        offset: Current offset value to persist.
    """
    offset_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    content = json.dumps({"offset": offset})
    tmp = offset_file.parent / f".{offset_file.name}.{secrets.token_hex(8)}.tmp"
    tmp.write_text(content, encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(offset_file)
