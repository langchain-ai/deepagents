"""Compose conversation archives with async LangGraph checkpointers.

Warning:
    Experimental API; subject to change with the Talon runtime.
"""

from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, TypeVar, cast
from urllib.parse import unquote, urlsplit

from langchain_core.messages import BaseMessage, HumanMessage, convert_to_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.types import _DeltaSnapshot

from deepagents_talon._errors import TalonConfigError
from deepagents_talon.history.records import ArchiveScope, finish, load_driver
from deepagents_talon.hook_transcripts import erase_hook_transcripts

if TYPE_CHECKING:
    from collections.abc import (
        AsyncGenerator,
        AsyncIterator,
        Callable,
        Collection,
        Mapping,
        Sequence,
    )
    from pathlib import Path

    from langchain_core.messages import MessageLikeRepresentation
    from langchain_core.runnables import RunnableConfig
    from langchain_core.runnables.utils import ConfigurableFieldSpec
    from langgraph.checkpoint.base import (
        ChannelVersions,
        Checkpoint,
        CheckpointMetadata,
        CheckpointTuple,
        DeltaChannelHistory,
    )

    from deepagents_talon.config import TalonConfig
    from deepagents_talon.history.archive import StoreConversationArchive

V = TypeVar("V", int, float, str)
_CURSOR_LIMIT = 64
_EARLY_WRITE_LIMIT = 16
_PENDING_WRITE_LIMIT = 32
_CURSOR_MESSAGE_LIMIT = 1024


@dataclass
class _PendingWrites:
    tasks: set[str] = field(default_factory=set)
    values: list[object] = field(default_factory=list)
    ambiguous: bool = False

    def track(self, writes: Sequence[tuple[str, object]], task_id: str) -> None:
        """Keep one message batch; retries and multiple batches need backend ordering."""
        if self.ambiguous or task_id in self.tasks or len(self.tasks) >= _PENDING_WRITE_LIMIT:
            self.ambiguous = True
            return
        self.tasks.add(task_id)
        pending = [value for channel, value in writes if channel == "messages"]
        if pending:
            if (
                self.values
                or len(pending) != 1
                or (isinstance(pending[0], list) and len(pending[0]) > _PENDING_WRITE_LIMIT)
            ):
                self.ambiguous = True
            else:
                self.values = pending


@dataclass
class _ArchiveCursor:
    checkpoint_id: str
    snapshot: tuple[BaseMessage, ...] = ()
    ids: set[str] = field(default_factory=set)
    writes: dict[str, _PendingWrites] = field(default_factory=dict)

    def suffix(self, snapshot: object) -> list[BaseMessage] | None:
        """Check that a snapshot keeps the same prefix of checkpoint message objects."""
        if not isinstance(snapshot, list):
            return None
        count = len(self.snapshot)
        if len(snapshot) < count or (count and snapshot[count - 1] is not self.snapshot[-1]):
            return None
        if not all(old is new for old, new in zip(self.snapshot, snapshot, strict=False)):
            return None
        suffix = snapshot[count:]
        if any(
            not isinstance(message, BaseMessage) or not message.id or message.id in self.ids
            for message in suffix
        ):
            return None
        return cast("list[BaseMessage]", suffix)

    def new_messages(self, suffix: list[BaseMessage]) -> list[BaseMessage] | None:
        """Diff only new messages when pending writes cannot overlap the prefix."""
        pending = self.writes.get(self.checkpoint_id)
        if pending is not None and pending.ambiguous:
            return None
        messages = _messages(pending.values[0]) if pending is not None and pending.values else []
        if any(not message.id or message.id in self.ids for message in messages):
            return None
        return _changed_messages([*messages, *_messages(suffix)], {})


class ConversationSaver(BaseCheckpointSaver[V]):
    """Add an archive to any saver implementing the async LangGraph contract.

    The caller owns both stores and their lifetimes. Use one wrapper per archive
    within a Talon host. Synchronous writes and administrative copy/prune APIs
    are deliberately unsupported so they cannot silently bypass the archive.

    Args:
        checkpointer: Backend for checkpoints, pending writes, and thread deletion.
        archive: Independent archive storage with idempotent writes and deletion.
    """

    def __init__(
        self, checkpointer: BaseCheckpointSaver[V], *, archive: StoreConversationArchive
    ) -> None:
        """Wrap the saver without taking ownership of either store."""
        super().__init__(serde=checkpointer.serde)
        self.checkpointer = checkpointer
        self.archive = archive
        self.transcript_home: Path | None = None
        self._lock = asyncio.Lock()
        self._active_sessions: dict[str, int] = {}
        self._cursors: dict[str, _ArchiveCursor] = {}

    @property
    def config_specs(self) -> list[ConfigurableFieldSpec]:
        """Preserve the underlying backend configuration contract."""
        return self.checkpointer.config_specs

    def get_next_version(self, current: V | None, channel: None) -> V:
        """Generate versions using the backend format.

        Args:
            current: Current channel version.
            channel: Deprecated LangGraph argument.
        """
        return self.checkpointer.get_next_version(current, channel)

    def with_allowlist(self, extra_allowlist: Collection[tuple[str, ...]]) -> ConversationSaver[V]:
        """Apply graph serialization permissions to the actual checkpoint backend.

        Args:
            extra_allowlist: Additional message and state types approved by the graph.
        """
        clone = ConversationSaver(
            self.checkpointer.with_allowlist(extra_allowlist), archive=self.archive
        )
        clone.transcript_home = self.transcript_home
        clone._lock = self._lock
        clone._active_sessions = self._active_sessions
        clone._cursors = self._cursors
        return clone

    @asynccontextmanager
    async def protect_session(self, session: str) -> AsyncGenerator[None]:
        """Protect a running graph from conversation-tool deletion.

        Args:
            session: Trusted graph thread identifier.

        Yields:
            Control while the session is protected.
        """
        async with self._lock:
            self._active_sessions[session] = self._active_sessions.get(session, 0) + 1
        try:
            yield
        finally:
            self._active_sessions[session] -= 1
            if not self._active_sessions[session]:
                del self._active_sessions[session]

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Read checkpoint state from the backend.

        Args:
            config: Checkpoint identifier.
        """
        if _scope(config) is None:
            return await self.checkpointer.aget_tuple(config)
        async with self._lock:
            saved = await self.checkpointer.aget_tuple(config)
            session = str(config["configurable"]["thread_id"])
            if session not in self._cursors:
                if saved is None:
                    self._remember(session, _ArchiveCursor(""))
                elif not saved.pending_writes:
                    self._remember(session, _archive_cursor(saved.checkpoint))
            return saved

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, object] | None = None,  # noqa: A002  # LangGraph saver API.
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List backend checkpoints with their original filters and ordering.

        Args:
            config: Thread and namespace filter.
            filter: Metadata filter.
            before: Upper checkpoint bound.
            limit: Maximum results.

        Yields:
            Backend checkpoint tuples.
        """
        async for item in self.checkpointer.alist(
            config, filter=filter, before=before, limit=limit
        ):
            yield item

    async def aget_delta_channel_history(
        self, *, config: RunnableConfig, channels: Sequence[str]
    ) -> Mapping[str, DeltaChannelHistory]:
        """Preserve backend delta reconstruction and optimizations.

        Args:
            config: Target checkpoint identifier.
            channels: Channels to reconstruct.
        """
        return await self.checkpointer.aget_delta_channel_history(config=config, channels=channels)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Save a checkpoint, then archive its committed message revisions.

        Archive failures propagate after checkpoint persistence; retry the same
        call to repair the archive without duplicate revisions. There is no
        transaction spanning the two stores. Cancellation waits for both writes
        to finish before propagating, so reset cannot race an unfinished archive write.

        Args:
            config: Checkpoint configuration with trusted host scope in metadata.
            checkpoint: Snapshot to persist.
            metadata: Backend checkpoint metadata.
            new_versions: Updated channel versions.
        """
        async with self._lock:
            task = asyncio.create_task(self._put(config, checkpoint, metadata, new_versions))
            cancelled = False
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            result = task.result()
            if cancelled:
                raise asyncio.CancelledError
            return result

    async def _put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Finish both writes under the caller's lock, even when the caller is cancelled."""
        scope = _scope(config)
        session = str(config["configurable"]["thread_id"])
        cursor = (
            None
            if config["configurable"].get("checkpoint_ns")
            else self._cursors.pop(session, None)
        )
        if scope is not None:
            await self.archive.append(scope, session, checkpoint["ts"], [])
            parent_id = str(config["configurable"].get("checkpoint_id", ""))
            if cursor is not None and cursor.checkpoint_id != parent_id:
                cursor = None
            acknowledged = await self.archive.checkpoint_acknowledged(session, parent_id)
            changed = "messages" in new_versions or "messages" not in checkpoint["channel_versions"]
            # Keep ownership for erasure without archiving a scheduled run's transcript.
            read_only = config.get("metadata", {}).get("talon_history_read_only") is True
            snapshot = checkpoint["channel_values"].get("messages", [])
            suffix = cursor.suffix(snapshot) if acknowledged and cursor is not None else None
            messages = []
            if not read_only and (changed or not acknowledged):
                cached = (
                    cursor.new_messages(suffix)
                    if cursor is not None and suffix is not None
                    else None
                )
                messages = (
                    cached
                    if cached is not None
                    else await self._messages(config, checkpoint, acknowledged=acknowledged)
                )
        result = await self.checkpointer.aput(config, checkpoint, metadata, new_versions)
        if scope is not None:
            await self.archive.append(scope, session, checkpoint["ts"], messages)
            await self.archive.acknowledge_checkpoint(session, checkpoint["id"])
            if not read_only and cursor is not None and checkpoint["id"] != parent_id:
                self._remember(session, _archive_cursor(checkpoint, cursor, suffix))
        return result

    def _remember(self, session: str, cursor: _ArchiveCursor | None) -> None:
        self._cursors.pop(session, None)
        if cursor is not None:
            self._cursors[session] = cursor
            if len(self._cursors) > _CURSOR_LIMIT:
                del self._cursors[next(iter(self._cursors))]

    async def _messages(
        self, config: RunnableConfig, checkpoint: Checkpoint, *, acknowledged: bool
    ) -> list[BaseMessage]:
        messages: list[BaseMessage] = []
        previous: dict[str, BaseMessage] = {}
        if config["configurable"].get("checkpoint_id"):
            parent = await self.checkpointer.aget_tuple(config)
            if parent is not None:
                if acknowledged:
                    snapshot = _messages(parent.checkpoint["channel_values"].get("messages", []))
                    previous = {message.id: message for message in snapshot if message.id}
                for _, channel, value in parent.pending_writes or []:
                    if channel == "messages":
                        messages.extend(_messages(value))
        messages.extend(_messages(checkpoint["channel_values"].get("messages", [])))
        return _changed_messages(messages, previous)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, object]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Persist pending writes; archive them when their next checkpoint commits.

        Args:
            config: Parent checkpoint configuration.
            writes: Channel updates.
            task_id: Task identifier.
            task_path: Backend task path.
        """
        async with self._lock:
            try:
                await self.checkpointer.aput_writes(config, writes, task_id, task_path)
            except BaseException:
                self._cursors.pop(str(config["configurable"]["thread_id"]), None)
                raise
            if not config["configurable"].get("checkpoint_ns"):
                self._track_writes(config, writes, task_id)

    def _track_writes(
        self, config: RunnableConfig, writes: Sequence[tuple[str, object]], task_id: str
    ) -> None:
        """Only cache unambiguous writes to the known parent checkpoint."""
        session = str(config["configurable"]["thread_id"])
        cursor = self._cursors.get(session)
        if cursor is None:
            return
        checkpoint_id = str(config["configurable"].get("checkpoint_id", ""))
        pending = cursor.writes.get(checkpoint_id)
        if pending is None:
            if len(cursor.writes) >= _EARLY_WRITE_LIMIT:
                self._cursors.pop(session, None)
                return
            pending = cursor.writes[checkpoint_id] = _PendingWrites()
        pending.track(writes, task_id)

    async def clear_history(self, scope: ArchiveScope) -> None:
        """Delete owned backend threads before removing their archive registrations.

        A failure leaves the current and remaining session registrations available
        for retry, including after restart. The host must stop chat workers first.

        Args:
            scope: Trusted channel/chat pair to erase.
        """
        async with self._lock:
            for session in await self.archive.sessions(scope):
                await self._delete_session(session)

    async def delete_conversations(
        self, scope: ArchiveScope, session_ids: Sequence[str], *, current_session: str
    ) -> dict[str, list[str]]:
        """Delete selected past sessions owned by this chat.

        Failures may leave a partially deleted batch; retry the same IDs to finish.

        Args:
            scope: Trusted channel/chat pair from the host.
            session_ids: Explicit session identifiers to erase.
            current_session: Trusted active session to protect from deletion.

        Returns:
            Deleted IDs and IDs not found in this chat.

        Raises:
            ValueError: If IDs are empty or include an active session.
        """
        if not session_ids or any(not session.strip() for session in session_ids):
            msg = "Provide one or more nonempty session IDs"
            raise ValueError(msg)
        if not current_session or current_session in session_ids:
            msg = "Cannot delete the active conversation; use /new first"
            raise ValueError(msg)
        result: dict[str, list[str]] = {"deleted": [], "not_found": []}
        async with self._lock:
            owned = set(await self.archive.sessions(scope))
            if owned.intersection(session_ids, self._active_sessions):
                msg = "Cannot delete a running conversation; wait for it to finish first"
                raise ValueError(msg)
            for session in dict.fromkeys(session_ids):
                if session in owned:
                    await self._delete_session(session)
                    result["deleted"].append(session)
                else:
                    result["not_found"].append(session)
        return result

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete a backend thread and its archive, in retryable order.

        Args:
            thread_id: Trusted thread identifier to erase.
        """
        async with self._lock:
            await self._delete_session(thread_id)

    async def _delete_session(self, session: str) -> None:
        self._cursors.pop(session, None)
        if self.transcript_home is not None:
            erase_hook_transcripts(self.transcript_home, session)
        await self.checkpointer.adelete_thread(session)
        await self.archive.delete_session(session)


def _archive_cursor(
    checkpoint: Checkpoint,
    parent: _ArchiveCursor | None = None,
    suffix: list[BaseMessage] | None = None,
) -> _ArchiveCursor | None:
    snapshot = checkpoint["channel_values"].get("messages", [])
    if isinstance(snapshot, _DeltaSnapshot):
        snapshot = snapshot.value
    if not isinstance(snapshot, list) or len(snapshot) > _CURSOR_MESSAGE_LIMIT:
        return None
    if parent is not None and suffix is not None:
        ids = parent.ids
        ids.update(message.id for message in suffix if message.id)
    else:
        ids = {
            message.id for message in snapshot if isinstance(message, BaseMessage) and message.id
        }
    if len(ids) != len(snapshot):
        return None
    writes = parent.writes if parent is not None else {}
    if parent is not None:
        writes.pop(parent.checkpoint_id, None)
    return _ArchiveCursor(checkpoint["id"], tuple(snapshot), ids, writes)


def _scope(config: RunnableConfig) -> ArchiveScope | None:
    if config["configurable"].get("checkpoint_ns"):
        return None
    metadata = config.get("metadata", {})
    channel, chat = metadata.get("talon_history_channel"), metadata.get("talon_history_chat")
    if isinstance(channel, str) and isinstance(chat, str):
        return ArchiveScope(talon_history_channel=channel, talon_history_chat=chat)
    return None


def _messages(value: object) -> list[BaseMessage]:
    if isinstance(value, _DeltaSnapshot):
        value = value.value
    values = value if isinstance(value, list) else [value]
    messages = convert_to_messages(cast("list[MessageLikeRepresentation]", values))
    return [_archive_message(message) for message in messages]


def _archive_message(message: BaseMessage) -> BaseMessage:
    source = message.additional_kwargs.get("talon_history_source")
    if isinstance(message, HumanMessage):
        if source is not None:
            return message
        source = "unknown"
    else:
        if source != "delivered":
            return message
        source = "internal"
    return message.model_copy(
        update={
            "additional_kwargs": {
                **message.additional_kwargs,
                "talon_history_source": source,
            }
        }
    )


def _changed_messages(
    messages: list[BaseMessage], previous: dict[str, BaseMessage]
) -> list[BaseMessage]:
    changed: list[BaseMessage] = []
    for message in messages:
        if message.id:
            if message == previous.get(message.id):
                continue
            previous[message.id] = message
        changed.append(message)
    return changed


type CheckpointFactory = Callable[[str], AbstractAsyncContextManager[BaseCheckpointSaver]]


@asynccontextmanager
async def open_checkpointer(config: TalonConfig) -> AsyncGenerator[BaseCheckpointSaver]:
    """Open the configured checkpointer, defaulting to the local SQLite database.

    Args:
        config: Host configuration containing the optional checkpoint URI.
    """
    uri = config.checkpoint_uri or config.checkpoint_path.as_uri()
    async with AsyncExitStack() as stack:
        try:
            factory = _checkpoint_factory(urlsplit(uri).scheme)
            saver = await stack.enter_async_context(factory(uri))
        except TalonConfigError, ImportError:
            raise
        except Exception:  # noqa: BLE001  # Driver errors can contain URI credentials.
            msg = "Could not initialize checkpointer; check installation, URI, and permissions"
            raise TalonConfigError(msg) from None
        yield saver


def _checkpoint_factory(scheme: str) -> CheckpointFactory:
    if factory := _BUILTIN_CHECKPOINTERS.get(scheme):
        return factory
    plugins = entry_points(group="deepagents_talon.checkpoint_backends", name=scheme)
    if len(plugins) == 1:
        return cast("CheckpointFactory", next(iter(plugins)).load())
    msg = (
        "DEEPAGENTS_TALON_CHECKPOINT_URI requires a built-in backend or exactly one "
        "installed deepagents_talon.checkpoint_backends entry point for its scheme"
    )
    raise TalonConfigError(msg)


@asynccontextmanager
async def _sqlite(uri: str) -> AsyncGenerator[BaseCheckpointSaver]:
    parsed = urlsplit(uri)
    if parsed.netloc or not parsed.path or parsed.path == "/":
        msg = "DEEPAGENTS_TALON_CHECKPOINT_URI requires a SQLite file path without a host"
        raise TalonConfigError(msg)
    driver = load_driver("langgraph.checkpoint.sqlite.aio", "sqlite", "Checkpointer requires")
    async with driver.AsyncSqliteSaver.from_conn_string(unquote(parsed.path)) as saver:
        await saver.setup()
        yield saver


def _remote_database(uri: str) -> str:
    parsed = urlsplit(uri)
    if not parsed.hostname or not parsed.path.strip("/"):
        msg = "DEEPAGENTS_TALON_CHECKPOINT_URI requires a host and database name"
        raise TalonConfigError(msg)
    return unquote(parsed.path.lstrip("/"))


@asynccontextmanager
async def _postgres(uri: str) -> AsyncGenerator[BaseCheckpointSaver]:
    _remote_database(uri)
    driver = load_driver("langgraph.checkpoint.postgres.aio", "postgres", "Checkpointer requires")
    async with AsyncExitStack() as stack:
        async with asyncio.timeout(15):
            saver = await stack.enter_async_context(driver.AsyncPostgresSaver.from_conn_string(uri))
            await saver.setup()
        yield saver


@asynccontextmanager
async def _mongodb(uri: str) -> AsyncGenerator[BaseCheckpointSaver]:
    database = _remote_database(uri)
    driver = load_driver("langgraph.checkpoint.mongodb", "mongodb", "Checkpointer requires")
    pymongo = load_driver("pymongo", "mongodb", "Checkpointer requires")
    client = pymongo.MongoClient(
        uri,
        connect=False,
        serverSelectionTimeoutMS=10000,
        connectTimeoutMS=10000,
        socketTimeoutMS=10000,
    )
    try:
        saver = await finish(asyncio.to_thread(driver.MongoDBSaver, client, db_name=database))
        yield saver
    finally:
        await finish(asyncio.to_thread(client.close))


_BUILTIN_CHECKPOINTERS: dict[str, CheckpointFactory] = {
    "sqlite": _sqlite,
    "file": _sqlite,
    "postgres": _postgres,
    "postgresql": _postgres,
    "mongodb": _mongodb,
    "mongodb+srv": _mongodb,
}
