"""Archive record types and portable, journaled Store access."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Literal, TypedDict, cast
from uuid import uuid4

from langgraph.store.base import PutOp

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Coroutine
    from types import ModuleType

    from langgraph.store.base import BaseStore


CHUNK_SIZE = 4000


class ScanLimitError(RuntimeError):
    """The scan budget ran out before a page claiming completeness was known."""

    def __init__(self, message: str, *, resume: int = 0) -> None:
        """Record where a caller can continue the interrupted read.

        Args:
            message: Description of the exhausted budget.
            resume: Cursor that continues the same read, or zero when none is known.
        """
        super().__init__(message)
        self.resume = resume


class ArchiveCursorError(ValueError):
    """A continuation cursor is not an entry of the session being read."""


Role = Literal["human", "ai", "tool"]


@dataclass(frozen=True)
class TranscriptFilter:
    """Select transcript chunks by role and archive time.

    Args:
        roles: Roles to keep; empty keeps every role.
        since: Keep chunks archived at or after this aware time.
        until: Keep chunks archived at or before this aware time.
        operator_ref: Restrict review to the authenticated operator who sent the original turn.
    """

    roles: frozenset[str] = frozenset()
    since: datetime | None = None
    until: datetime | None = None
    operator_ref: str | None = None

    def accepts(self, entry: ArchiveEntry) -> bool:
        """Return whether a visible chunk passes every configured criterion."""
        if self.roles and entry["role"] not in self.roles:
            return False
        return overlaps(entry["timestamp"], entry["timestamp"], self.since, self.until)


def overlaps(start: str, end: str, since: datetime | None, until: datetime | None) -> bool:
    """Return whether the archived span from `start` to `end` meets a time window.

    Unparseable or naive stored times never match a bounded window.

    Args:
        start: ISO timestamp the span begins at.
        end: ISO timestamp the span ends at.
        since: Window start, or None for unbounded.
        until: Window end, or None for unbounded.
    """
    if since is None and until is None:
        return True
    try:
        first, last = datetime.fromisoformat(start), datetime.fromisoformat(end)
    except ValueError:
        return False
    if first.tzinfo is None or last.tzinfo is None:
        return False
    return (since is None or last >= since) and (until is None or first <= until)


class ArchiveScope(TypedDict):
    """Trusted channel and chat identifiers supplied by the host."""

    talon_history_channel: str
    talon_history_chat: str


class ArchiveEntry(TypedDict):
    """A bounded transcript chunk or search hit."""

    cursor: int
    session_id: str
    timestamp: str
    role: str
    message_id: str
    part: int
    text: str


SemanticStatus = Literal[
    "completed", "disabled", "not_requested", "timeout", "error", "unavailable"
]


SearchVisibility = Literal["immediate", "unknown"]
IndexingStatus = Literal["ready", "pending", "unknown", "not_requested"]


class SearchPage(TypedDict):
    """Search results and explicit retrieval coverage for agent-facing tools."""

    results: list[ArchiveEntry]
    semantic_status: SemanticStatus
    indexing_pending: bool
    indexing_status: IndexingStatus
    has_more: bool
    next_after: str | None
    pagination_status: Literal["ok", "expired"]
    scan_status: Literal["ok", "limit_reached"]


def build_search_page(  # noqa: PLR0913  # Coverage flags stay keyword-only with defaults.
    hits: list[ArchiveEntry],
    limit: int,
    status: SemanticStatus,
    *,
    pending: bool = False,
    expired: bool = False,
    scan_limited: bool = False,
) -> SearchPage:
    """Build one page of results with its retrieval coverage, for any archive backend.

    Args:
        hits: Ranked entries, one more than `limit` when a further page exists.
        limit: Maximum entries to return.
        status: Whether semantic retrieval ran, degraded, or was not requested.
        pending: Whether source records are still awaiting indexing.
        expired: Whether the caller's continuation token no longer resolves.
        scan_limited: Whether the scan budget ran out before older records were read.
    """
    results = hits[:limit]
    has_more = len(hits) > limit or scan_limited
    return SearchPage(
        results=results,
        semantic_status=status,
        indexing_pending=pending,
        indexing_status=indexing_status(status, pending=pending, visibility="unknown"),
        has_more=has_more,
        next_after=str(results[-1]["cursor"]) if has_more and results else None,
        pagination_status="expired" if expired else "ok",
        scan_status="limit_reached" if scan_limited else "ok",
    )


def indexing_status(
    status: SemanticStatus, *, pending: bool, visibility: SearchVisibility
) -> IndexingStatus:
    """Report whether the index behind a search is known to be current.

    Args:
        status: Whether semantic retrieval ran, degraded, or was not requested.
        pending: Whether source records are still awaiting indexing.
        visibility: Whether acknowledged writes are immediately searchable.
    """
    if status in {"disabled", "not_requested"}:
        return "not_requested"
    if pending:
        return "pending"
    return "ready" if visibility == "immediate" else "unknown"


class ConversationSummary(TypedDict):
    """One archived session with timestamps, message count, and an opening preview."""

    cursor: int
    session_id: str
    started_at: str
    updated_at: str
    message_count: int
    preview: str


Row = tuple[int, str, str, str, int, str | None]


Record = dict[str, object]
Write = tuple[str, Record | None]
_MAX_WRITES = 12


def digest(*values: str) -> str:
    """Hash identifiers without relying on backend namespace escaping."""
    return hashlib.sha256(json.dumps(values, ensure_ascii=True).encode()).hexdigest()


def number(record: Record, key: str) -> int:
    """Read a numeric ordering field from a versioned archive record."""
    return cast("int", record.get(key, 0))


def scope_key(scope: ArchiveScope) -> str:
    """Encode a trusted chat scope as a backend-independent lookup key."""
    return "scope:" + digest(scope["talon_history_channel"], scope["talon_history_chat"])


async def finish[T](operation: Coroutine[object, object, T]) -> T:
    """Finish storage mutations before propagating cancellation to the caller."""
    task = asyncio.create_task(operation)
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


class StoreRecords:
    """Bounded redo journal for one active archive writer per namespace.

    The Store must provide read-after-write consistency and no automatic TTL.
    A journal makes partial batches restartable; it is not a distributed lock.
    """

    def __init__(self, store: BaseStore, namespace: tuple[str, ...]) -> None:
        """Keep caller ownership of the unindexed metadata Store."""
        if not namespace or any(not part for part in namespace):
            msg = "Archive namespace must contain nonempty components"
            raise ValueError(msg)
        self.store = store
        self.namespace = ("talon_archive_v1", digest(*namespace))
        self.lock = asyncio.Lock()

    @asynccontextmanager
    async def access(self) -> AsyncGenerator[None]:
        """Serialize access and recover interrupted writes before exposing records."""
        async with self.lock:
            await finish(self.recover())
            yield

    async def get(self, key: str) -> Record | None:
        """Read an authoritative record without refreshing any TTL."""
        item = await self.store.aget(self.namespace, key, refresh_ttl=False)
        return None if item is None else cast("Record", item.value)

    async def root(self) -> Record:
        """Read the versioned sequence and session registry."""
        root = await self.get("root")
        if root is None:
            root = {"version": 1, "last": 0}
        if root.get("version") != 1:
            msg = "Unsupported conversation archive format"
            raise ValueError(msg)
        return {"identity": uuid4().hex, "vectors": False, "deletions": 0, **root}

    async def commit(self, writes: list[Write]) -> None:
        """Durably record a bounded mutation before applying its idempotent writes."""
        if len(writes) > _MAX_WRITES:
            msg = "Archive mutation exceeds the bounded journal size"
            raise ValueError(msg)
        await finish(self._commit(writes))

    async def _commit(self, writes: list[Write]) -> None:
        await self.store.aput(self.namespace, "journal", {"writes": writes}, index=False, ttl=None)
        await self.recover()

    async def recover(self) -> None:
        """Replay a partially applied mutation; clear its journal only on success."""
        journal = await self.get("journal")
        if journal is None:
            return
        await self.store.abatch(
            [
                PutOp(self.namespace, key, value, index=False, ttl=None)
                for key, value in cast("list[Write]", journal["writes"])
            ]
        )
        await self.store.adelete(self.namespace, "journal")

    async def chain(self, cursor: int, link: str) -> AsyncIterator[tuple[int, Record]]:
        """Follow explicit ordering links without relying on backend search order."""
        while cursor:
            record = await self.get(str(cursor))
            if record is None:
                msg = "Conversation archive contains a missing ordering record"
                raise RuntimeError(msg)
            yield cursor, record
            previous = int(cast("int", record.get(link, 0)))
            if (
                previous < 0
                or previous == cursor
                or (previous and (previous > cursor) != (link == "next_session"))
            ):
                msg = "Conversation archive contains an invalid ordering link"
                raise RuntimeError(msg)
            cursor = previous


def load_driver(module: str, extra: str, subject: str) -> ModuleType:
    """Import an optional provider, naming the extra only when that extra is missing.

    Args:
        module: Importable module supplied by the extra.
        extra: Project extra that installs it.
        subject: Sentence lead-in ending in its verb, e.g. `History backend requires`.

    Raises:
        ImportError: The extra is absent, or the module itself failed to import. An
            installed extra that fails for its own reason (a broken native
            dependency, a missing system library) re-raises unchanged, because
            telling the user to install what they already have hides the cause.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        if (
            error.name is not None
            and module != error.name
            and not module.startswith(error.name + ".")
        ):
            raise
        msg = f"{subject} deepagents-talon[{extra}]: uv sync --extra {extra}"
        raise ImportError(msg) from error
