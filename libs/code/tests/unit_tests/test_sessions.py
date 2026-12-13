"""Tests for session/thread management."""

import asyncio
import json
import sqlite3
import threading
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from deepagents_code import sessions
from deepagents_code._constants import DEFAULT_THREAD_LIMIT
from deepagents_code._env_vars import RECENT_THREADS
from deepagents_code.app import TextualSessionState

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    import aiosqlite
    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Durability

_CHECKPOINTS_TABLE = (
    "CREATE TABLE checkpoints "
    "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
    "type TEXT, checkpoint BLOB, metadata TEXT)"
)
"""Checkpoint table for tests of the loaders that read both tables."""


async def test_thread_seed_is_resumable_and_preserves_later_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recovery seed supports preview and continuation without replacing work."""
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import HumanMessage

    from deepagents_code.thread_ownership import OWNER_KEY, ensure_owned, held_lease

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    values = {"messages": [HumanMessage("Saved summary")]}
    await sessions.save_thread_seed(
        "child", values, agent_name="agent", cwd=str(tmp_path)
    )
    threads = await sessions.list_threads(agent_name="agent", cwd=str(tmp_path))
    await sessions.populate_thread_checkpoint_details(threads)
    assert len(threads) == 1
    assert threads[0]["initial_prompt"] == "Saved summary"
    assert threads[0]["message_count"] == 1

    assert held_lease("child") is None
    lease = ensure_owned("child")
    try:
        async with sessions.get_checkpointer() as checkpointer:
            graph = create_agent(
                FakeListChatModel(responses=["Continued reply"]),
                checkpointer=checkpointer,
            )
            config: RunnableConfig = {
                "configurable": {"thread_id": "child", OWNER_KEY: lease.token}
            }
            state = await graph.aget_state(config)
            assert not state.next
            await graph.ainvoke({"messages": [HumanMessage("Continue")]}, config)
            await sessions.save_thread_seed(
                "child", values, agent_name="agent", cwd=str(tmp_path)
            )
            assert held_lease("child") is lease
            state = await graph.aget_state(config)
            assert [message.text for message in state.values["messages"]] == [
                "Saved summary",
                "Continue",
                "Continued reply",
            ]
    finally:
        lease.release()


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
async def test_failed_thread_seed_releases_reservation(
    failure: type[BaseException], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupted local seed must not prevent a later handoff attempt."""
    from deepagents_code.thread_ownership import try_acquire

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    with monkeypatch.context() as scoped:
        scoped.setattr(sessions, "_save_thread_seed", AsyncMock(side_effect=failure))
        with pytest.raises(failure):
            await sessions.save_thread_seed(
                "child", {"messages": []}, agent_name="agent", cwd=str(tmp_path)
            )
    lease = try_acquire("child")
    assert lease is not None
    lease.release()
    await sessions.save_thread_seed(
        "child", {"messages": []}, agent_name="agent", cwd=str(tmp_path)
    )
    assert await sessions.thread_exists("child")


async def test_activity_refresh_preserves_seed_creation_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated remote activity changes recency without changing creation order."""
    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    created = datetime(2025, 1, 1, tzinfo=UTC)
    for offset, thread_id in enumerate(("older", "newer")):
        await sessions.save_thread_seed(
            thread_id, {"messages": []}, agent_name="agent", cwd=str(tmp_path)
        )
        async with sessions._connect() as conn:
            await conn.execute(
                "UPDATE checkpoints SET metadata = json_set(metadata, "
                "'$.updated_at', ?) WHERE thread_id = ?",
                ((created + timedelta(days=offset)).isoformat(), thread_id),
            )
            await conn.commit()

    for days in (2, 3):
        updated = created + timedelta(days=days)
        await sessions.refresh_thread_activity("older", updated)
        by_creation = await sessions.list_threads(sort_by="created")
        assert [thread["thread_id"] for thread in by_creation] == ["newer", "older"]
        assert by_creation[1]["created_at"] == created.isoformat()
        assert by_creation[1]["updated_at"] == updated.isoformat()
        by_activity = await sessions.list_threads(sort_by="updated")
        assert [thread["thread_id"] for thread in by_activity] == ["older", "newer"]


async def test_thread_name_survives_checkpoints_and_manual_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from langchain_core.messages import HumanMessage

    from deepagents_code.thread_ownership import OWNER_KEY, ensure_owned

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    await sessions.save_thread_seed(
        "named",
        {"messages": [HumanMessage("Start")]},
        agent_name="agent",
        cwd=str(tmp_path),
    )
    assert await sessions.rename_thread("named", "First title", only_if_unnamed=True)
    assert await sessions.rename_thread("named", "  Manual title  ")
    assert not await sessions.rename_thread("named", "Late auto", only_if_unnamed=True)
    lease = ensure_owned("named")
    try:
        async with sessions.get_checkpointer() as checkpointer:
            graph = create_agent(
                FakeListChatModel(responses=["Reply"]), checkpointer=checkpointer
            )
            await graph.ainvoke(
                {"messages": [HumanMessage("Continue")]},
                {"configurable": {"thread_id": "named", OWNER_KEY: lease.token}},
            )
    finally:
        lease.release()
    assert await sessions.get_thread_name("named") == "Manual title"
    assert (await sessions.list_threads())[0]["thread_name"] == "Manual title"
    assert await sessions.delete_thread("named")
    assert await sessions.get_thread_name("named") is None
    assert not await sessions.rename_thread("named", "Late auto", only_if_unnamed=True)


async def test_concurrent_generated_names_have_one_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    assert not await sessions.rename_thread("missing", "Name")
    await sessions.save_thread_seed("named", {}, agent_name="agent", cwd=str(tmp_path))
    results = await asyncio.gather(
        sessions.rename_thread("named", "First", only_if_unnamed=True),
        sessions.rename_thread("named", "Second", only_if_unnamed=True),
    )
    assert sorted(results) == [False, True]
    assert await sessions.get_thread_name("named") == (
        "First" if results[0] else "Second"
    )


@pytest.mark.parametrize("index_version", [2, 3])
async def test_named_thread_listing_does_not_need_a_write_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    index_version: int,
) -> None:
    """Listing names reuses existing indexes while another connection writes."""
    db_path = tmp_path / "sessions.db"
    monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
    for thread_id in ("named", "legacy", "unnamed"):
        await sessions.save_thread_seed(
            thread_id, {}, agent_name="agent", cwd=str(tmp_path)
        )
    await sessions.rename_thread("named", "Saved name")
    async with sessions._connect() as conn:
        await conn.execute(
            "UPDATE checkpoints SET metadata = json_set(metadata, '$.thread_name', ?) "
            "WHERE thread_id IN ('named', 'legacy')",
            ("Checkpoint name",),
        )
        columns = (
            "thread_id, json_extract(metadata, '$.updated_at'), "
            "COALESCE(json_extract(metadata, '$.created_at'), "
            "json_extract(metadata, '$.updated_at')), checkpoint_id, "
            "json_extract(metadata, '$.agent_name'), "
            "json_extract(metadata, '$.git_branch'), json_extract(metadata, '$.cwd')"
        )
        if index_version == 3:
            columns += ", json_extract(metadata, '$.thread_name')"
        await conn.execute(
            f"CREATE INDEX idx_dcode_threads_list_v{index_version} "
            f"ON checkpoints({columns})"
        )
        await conn.commit()

    connect = sessions._connect

    @asynccontextmanager
    async def fail_fast_connection() -> AsyncIterator[aiosqlite.Connection]:
        async with connect() as conn:
            await conn.execute("PRAGMA busy_timeout = 0")
            yield conn

    monkeypatch.setattr(sessions, "_connect", fail_fast_connection)
    with closing(sqlite3.connect(db_path)) as writer, writer:
        writer.execute("BEGIN IMMEDIATE")
        threads = await sessions.list_threads()
    assert {thread["thread_id"]: thread.get("thread_name") for thread in threads} == {
        "named": "Saved name",
        "legacy": "Checkpoint name",
        "unnamed": None,
    }
    assert "database is locked" not in caplog.text


@pytest.mark.parametrize(
    "name", ["", "  ", "x" * 51, "a\nb", "a\x1bb", "a\x07b", "a\x9cb"]
)
def test_invalid_thread_names(name: str) -> None:
    with pytest.raises(ValueError, match="Thread names must"):
        sessions.validate_thread_name(name)


class TestGenerateThreadId:
    """Tests for generate_thread_id function."""


class TestMixedThreadIdFormats:
    """Old 8-char hex IDs and new UUID7 IDs coexist in the database."""

    def test_list_returns_both_formats(self, tmp_path: Path) -> None:
        """list_threads returns threads regardless of ID format."""
        db_path = tmp_path / "mixed.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        old_id = "a1b2c3d4"
        new_id = sessions.generate_thread_id()
        now = datetime.now(UTC).isoformat()
        for tid in (old_id, new_id):
            meta = json.dumps({"agent_name": "agent", "updated_at": now})
            conn.execute(
                "INSERT INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
                "VALUES (?, '', ?, ?)",
                (tid, f"cp_{tid}", meta),
            )
        conn.commit()
        conn.close()

        with patch.object(sessions, "get_db_path", return_value=db_path):
            threads = asyncio.run(sessions.list_threads())
            returned_ids = {t["thread_id"] for t in threads}
            assert old_id in returned_ids
            assert new_id in returned_ids


class TestThreadFunctions:
    """Tests for thread query functions."""

    @pytest.fixture
    def temp_db(self, tmp_path):
        """Create a temporary database with test data."""
        db_path = tmp_path / "test_sessions.db"

        # Create tables and insert test data
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT,
                value BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            )
        """)

        # Insert test threads with metadata as JSON
        now = datetime.now(UTC).isoformat()
        earlier = "2024-01-01T10:00:00+00:00"

        threads = [
            ("thread1", "agent1", now, "/home/user/project-a"),
            ("thread2", "agent2", earlier, "/tmp/workspace"),
            ("thread3", "agent1", earlier, None),
        ]

        for tid, agent, updated, cwd in threads:
            meta: dict[str, str] = {"agent_name": agent, "updated_at": updated}
            if cwd is not None:
                meta["cwd"] = cwd
            metadata = json.dumps(meta)
            conn.execute(
                "INSERT INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
                "VALUES (?, '', ?, ?)",
                (tid, f"cp_{tid}", metadata),
            )

        conn.commit()
        conn.close()

        return db_path

    def test_list_threads_empty(self, tmp_path):
        """List returns empty when no threads exist."""
        db_path = tmp_path / "empty.db"
        # Create empty db with table structure
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.commit()
        conn.close()
        with patch.object(sessions, "get_db_path", return_value=db_path):
            threads = asyncio.run(sessions.list_threads())
            assert threads == []

    def test_get_most_recent_empty(self, tmp_path):
        """Get most recent returns None when empty."""
        db_path = tmp_path / "empty.db"
        # Create empty db with table structure
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.commit()
        conn.close()
        with patch.object(sessions, "get_db_path", return_value=db_path):
            tid = asyncio.run(sessions.get_most_recent())
            assert tid is None

    def test_get_thread_updated_at_returns_latest_value(self, temp_db):
        """The resume-policy lookup uses the thread's newest update time."""
        conn = sqlite3.connect(str(temp_db))
        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
            "VALUES (?, '', ?, ?)",
            (
                "thread2",
                "zz_latest",
                json.dumps({"updated_at": "2026-06-01T12:00:00+00:00"}),
            ),
        )
        conn.commit()
        conn.close()

        with patch.object(sessions, "get_db_path", return_value=temp_db):
            updated_at = asyncio.run(sessions.get_thread_updated_at("thread2"))

        assert updated_at == "2026-06-01T12:00:00+00:00"

    def test_get_thread_updated_at_returns_none_when_missing(self, temp_db):
        """A thread with no update timestamp cannot be verified."""
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            updated_at = asyncio.run(sessions.get_thread_updated_at("missing"))

        assert updated_at is None

    def test_get_thread_cwd(self, temp_db):
        """Get thread cwd returns the stored working directory."""
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            cwd = asyncio.run(sessions.get_thread_cwd("thread1"))
            assert cwd == "/home/user/project-a"

    def test_get_thread_cwd_returns_latest_value(self, temp_db):
        """Get thread cwd uses the most recent checkpoint metadata."""
        conn = sqlite3.connect(str(temp_db))
        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
            "VALUES (?, '', ?, ?)",
            (
                "thread1",
                "zz_latest",
                json.dumps({"agent_name": "agent1", "cwd": "/tmp/new-cwd"}),
            ),
        )
        conn.commit()
        conn.close()
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            cwd = asyncio.run(sessions.get_thread_cwd("thread1"))
            assert cwd == "/tmp/new-cwd"

    def test_get_thread_cwd_not_found(self, temp_db):
        """Get thread cwd returns None when missing."""
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            cwd = asyncio.run(sessions.get_thread_cwd("thread3"))
            assert cwd is None

    def test_get_thread_cwd_ignores_empty_string(self, temp_db):
        """An empty stored cwd is treated as missing rather than returned."""
        conn = sqlite3.connect(str(temp_db))
        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
            "VALUES (?, '', ?, ?)",
            ("thread-empty", "c1", json.dumps({"cwd": ""})),
        )
        conn.commit()
        conn.close()
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            cwd = asyncio.run(sessions.get_thread_cwd("thread-empty"))
            assert cwd is None

    def test_delete_thread(self, temp_db, monkeypatch, tmp_path):
        """Delete thread removes thread."""
        monkeypatch.setattr(
            "deepagents_code.offload.get_deepagents_home",
            lambda: tmp_path / ".deepagents",
        )
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            result = asyncio.run(sessions.delete_thread("thread1"))
            assert result is True
            assert asyncio.run(sessions.thread_exists("thread1")) is False

    def test_delete_thread_not_found(self, temp_db, monkeypatch, tmp_path):
        """Delete thread returns False for non-existing thread."""
        monkeypatch.setattr(
            "deepagents_code.offload.get_deepagents_home",
            lambda: tmp_path / ".deepagents",
        )
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            result = asyncio.run(sessions.delete_thread("nonexistent"))
            assert result is False

    def test_delete_thread_cleans_offloaded_history(
        self, temp_db, monkeypatch, tmp_path
    ):
        """Deleting a thread removes its offloaded conversation history."""
        monkeypatch.setattr(
            "deepagents_code.offload.get_deepagents_home",
            lambda: tmp_path / ".deepagents",
        )
        archive_dir = tmp_path / ".deepagents" / "conversation_history"
        archive_dir.mkdir(parents=True)
        archive = archive_dir / "thread1.md"
        archive.write_text("history")
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            result = asyncio.run(sessions.delete_thread("thread1"))
            assert result is True
        assert not archive.exists()

    def test_delete_thread_succeeds_when_history_cleanup_fails(
        self, temp_db, monkeypatch, tmp_path
    ):
        """Checkpoint deletion drives the result; history cleanup is best-effort."""
        monkeypatch.setattr(
            "deepagents_code.offload.get_deepagents_home",
            lambda: tmp_path / ".deepagents",
        )
        # `delete_thread` imports the helper from `offload` at call time, so
        # patching it there simulates a failed (but swallowed) cleanup.
        from deepagents_code import offload

        monkeypatch.setattr(
            offload, "delete_offloaded_history", MagicMock(return_value=False)
        )
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            result = asyncio.run(sessions.delete_thread("thread1"))
        assert result is True

    def test_delete_thread_removes_orphan_archive_without_checkpoints(
        self, temp_db, monkeypatch, tmp_path
    ):
        """A thread with no checkpoints still has its orphaned archive cleaned."""
        monkeypatch.setattr(
            "deepagents_code.offload.get_deepagents_home",
            lambda: tmp_path / ".deepagents",
        )
        archive_dir = tmp_path / ".deepagents" / "conversation_history"
        archive_dir.mkdir(parents=True)
        archive = archive_dir / "orphan-thread.md"
        archive.write_text("history")
        with patch.object(sessions, "get_db_path", return_value=temp_db):
            result = asyncio.run(sessions.delete_thread("orphan-thread"))
        # No checkpoint rows existed, so the thread is reported "not found"...
        assert result is False
        # ...but its stranded archive is removed regardless.
        assert not archive.exists()

    @staticmethod
    def _add_subagent_rows(db_path: Path, thread_id: str) -> None:
        """Store rows that only a subagent namespace owns for `thread_id`."""
        metadata = json.dumps(
            {"agent_name": "agent1", "updated_at": "2026-06-01T12:00:00+00:00"}
        )
        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute(
                "INSERT INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
                "VALUES (?, 'task:abc', ?, ?)",
                (thread_id, f"sub_{thread_id}", metadata),
            )
            conn.commit()

    def test_thread_with_only_subagent_rows_is_not_listed(self, temp_db: Path) -> None:
        """A lost run can leave subagent rows; a resume cannot load them."""
        self._add_subagent_rows(temp_db, "ghost")
        self._add_subagent_rows(temp_db, "thread2")

        with patch.object(sessions, "get_db_path", return_value=temp_db):
            threads = asyncio.run(sessions.list_threads())

        assert {t["thread_id"] for t in threads} == {"thread1", "thread2", "thread3"}

    def test_thread_with_only_subagent_rows_cannot_be_renamed(
        self, temp_db: Path
    ) -> None:
        """A name needs a thread that the list shows."""
        self._add_subagent_rows(temp_db, "ghost")
        self._add_subagent_rows(temp_db, "thread2")

        with patch.object(sessions, "get_db_path", return_value=temp_db):
            ghost = asyncio.run(sessions.rename_thread("ghost", "Lost run"))
            stored = asyncio.run(sessions.rename_thread("thread2", "Kept run"))

        assert ghost is False
        assert stored is True


class TestFormatTimestamp:
    """Tests for format_timestamp helper."""

    # Naive inputs keep these exact: `astimezone` attaches the local zone to a
    # naive datetime without shifting the wall clock, so the rendering is the
    # same in every `TZ`. Offset-bearing inputs would not be.
    RENDERINGS: ClassVar = [
        ("2024-12-30T00:30:00", "dec 30, 12:30am"),  # midnight is 12, not 0
        ("2024-12-30T12:30:00", "dec 30, 12:30pm"),  # noon is 12, not 0
        ("2024-12-30T09:05:00", "dec 30, 9:05am"),  # hour unpadded, day padded
        ("2024-12-05T21:18:00", "dec 05, 9:18pm"),  # 12-hour clock, not 24
    ]

    def test_renders_expected_clock(self):
        """Pins the hand-derived 12-hour clock at every boundary."""
        for iso_timestamp, expected in self.RENDERINGS:
            assert sessions.format_timestamp(iso_timestamp) == expected

    def test_renders_where_strftime_rejects_dash_flag(self):
        """Renders identically where the platform strftime has no `-` flag.

        MSVC's CRT documents `#` as its only strftime flag and treats any
        other flag as an invalid formatting code; CPython surfaces that as
        `ValueError`. The stand-in reproduces that on any host, so the
        regression is caught without a Windows runner.
        """

        class _NoDashFlagDatetime(datetime):
            def strftime(self, format: str) -> str:  # noqa: A002  # matches `date.strftime`
                if "%-" in format:
                    msg = "Invalid format string"
                    raise ValueError(msg)
                return super().strftime(format)

        with patch.object(sessions, "datetime", _NoDashFlagDatetime):
            for iso_timestamp, expected in self.RENDERINGS:
                assert sessions.format_timestamp(iso_timestamp) == expected


class TestFormatRelativeTimestamp:
    """Tests for format_relative_timestamp helper."""

    def test_boundary_360_to_364_days_shows_months(self) -> None:
        """360-364 days old should show months, never the bogus '0y ago'."""
        for days in (360, 362, 364):
            ts = (datetime.now(tz=UTC) - timedelta(days=days, hours=1)).isoformat()
            result = sessions.format_relative_timestamp(ts)
            assert result == "12mo ago"

    def test_boundary_365_days_shows_years(self) -> None:
        """At exactly 365 days, the year bucket takes over with '1y ago'."""
        ts = (datetime.now(tz=UTC) - timedelta(days=365, hours=1)).isoformat()
        result = sessions.format_relative_timestamp(ts)
        assert result == "1y ago"


class TestFormatPath:
    """Tests for format_path helper."""


class TestTextualSessionState:
    """Tests for TextualSessionState from app.py."""

    def test_reset_thread_clears_approval_mode_key(self):
        """A new thread must not inherit the prior thread's live approval key.

        The key is hashed per thread; leaving a stale key would point the
        interrupt predicate at the previous thread's mode.
        """
        state = TextualSessionState(thread_id="original")
        state.approval_mode_key = "stale"
        state.reset_thread()
        assert state.approval_mode_key is None

    def test_thread_switch_resets_turn_markers(self):
        """Assigning a different thread_id must not carry the prior turn count.

        `/threads` switches and resume injection set `thread_id` directly
        (not via `reset_thread`); the per-thread turn sequence has to restart so
        the switched-to thread's traces aren't ordered under the previous
        thread's turn_number/turn_id.
        """
        state = TextualSessionState(thread_id="thread-a")
        state.advance_turn()
        state.advance_turn()
        assert state.turn_number == 2

        state.thread_id = "thread-b"
        assert state.turn_number == 0
        assert state.turn_id is None

        turn_id, turn_number = state.advance_turn()
        assert turn_number == 1
        assert state.turn_id == turn_id


class TestFindSimilarThreads:
    """Tests for find_similar_threads function."""

    @pytest.fixture
    def temp_db_with_threads(self, tmp_path: Path) -> Path:
        """Create a temporary database with test threads."""
        db_path = tmp_path / "test_sessions.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)

        # Insert threads with various IDs
        threads = ["abc12345", "abc99999", "abcdef00", "xyz12345"]
        for tid in threads:
            metadata = json.dumps({"agent_name": "agent1", "updated_at": "2024-01-01"})
            conn.execute(
                "INSERT INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
                "VALUES (?, '', ?, ?)",
                (tid, f"cp_{tid}", metadata),
            )

        conn.commit()
        conn.close()
        return db_path


class TestListThreadsWithMessageCount:
    """Tests for list_threads with message count."""

    @pytest.fixture
    def temp_db_with_messages(self, tmp_path: Path) -> Path:
        """Create a temporary database with threads and messages in checkpoint blob."""
        db_path = tmp_path / "test_sessions.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT,
                value BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            )
        """)

        # Create checkpoint with messages in the blob
        serde = JsonPlusSerializer()
        checkpoint_data = {
            "v": 1,
            "ts": "2024-01-01T00:00:00+00:00",
            "id": "test-checkpoint-id",
            "channel_values": {
                "messages": [
                    {"type": "human", "content": "msg1"},
                    {"type": "ai", "content": "msg2"},
                    {"type": "human", "content": "msg3"},
                ],
            },
            "channel_versions": {},
            "versions_seen": {},
            "updated_channels": [],
        }
        type_str, checkpoint_blob = serde.dumps_typed(checkpoint_data)
        metadata = json.dumps({"agent_name": "agent1", "updated_at": "2024-01-01"})
        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, type, checkpoint, metadata) "
            "VALUES (?, '', ?, ?, ?, ?)",
            ("thread1", "cp_1", type_str, checkpoint_blob, metadata),
        )

        conn.commit()
        conn.close()
        return db_path

    def test_message_count_uses_cache_for_unchanged_thread(
        self, temp_db_with_messages: Path
    ) -> None:
        """Second call should reuse cached count for unchanged checkpoint."""
        sessions._message_count_cache.clear()
        try:
            with (
                patch.object(
                    sessions, "get_db_path", return_value=temp_db_with_messages
                ),
                patch.object(
                    sessions,
                    "_get_jsonplus_serializer",
                    new_callable=AsyncMock,
                    return_value=object(),
                ),
                patch.object(
                    sessions,
                    "_load_latest_checkpoint_summaries_batch",
                    new_callable=AsyncMock,
                    return_value={
                        "thread1": sessions._CheckpointSummary(
                            message_count=3,
                            initial_prompt=None,
                        ),
                    },
                ) as mock_batch,
            ):
                first = asyncio.run(sessions.list_threads(include_message_count=True))
                second = asyncio.run(sessions.list_threads(include_message_count=True))

                assert first[0]["message_count"] == 3
                assert second[0]["message_count"] == 3
                assert mock_batch.await_count == 1
        finally:
            sessions._message_count_cache.clear()

    def test_message_count_cache_invalidates_on_new_checkpoint(
        self, temp_db_with_messages: Path
    ) -> None:
        """A newer checkpoint should invalidate cached message count."""
        sessions._message_count_cache.clear()
        call_count = 0
        try:
            with (
                patch.object(
                    sessions, "get_db_path", return_value=temp_db_with_messages
                ),
                patch.object(
                    sessions,
                    "_get_jsonplus_serializer",
                    new_callable=AsyncMock,
                    return_value=object(),
                ),
            ):
                results = [
                    {"thread1": sessions._CheckpointSummary(3, None)},
                    {"thread1": sessions._CheckpointSummary(4, None)},
                ]

                def _batch_side_effect(
                    *_args: object, **_kwargs: object
                ) -> dict[str, sessions._CheckpointSummary]:
                    nonlocal call_count
                    idx = min(call_count, len(results) - 1)
                    call_count += 1
                    return results[idx]

                with patch.object(
                    sessions,
                    "_load_latest_checkpoint_summaries_batch",
                    new_callable=AsyncMock,
                    side_effect=_batch_side_effect,
                ) as mock_batch:
                    first = asyncio.run(
                        sessions.list_threads(include_message_count=True)
                    )
                    assert first[0]["message_count"] == 3

                    conn = sqlite3.connect(str(temp_db_with_messages))
                    type_str, checkpoint_blob, metadata = conn.execute(
                        "SELECT type, checkpoint, metadata FROM checkpoints "
                        "WHERE thread_id = ? AND checkpoint_id = ?",
                        ("thread1", "cp_1"),
                    ).fetchone()
                    conn.execute(
                        "INSERT INTO checkpoints "
                        "(thread_id, checkpoint_ns, checkpoint_id, type, checkpoint, "
                        "metadata) "
                        "VALUES (?, '', ?, ?, ?, ?)",
                        ("thread1", "cp_2", type_str, checkpoint_blob, metadata),
                    )
                    conn.commit()
                    conn.close()

                    second = asyncio.run(
                        sessions.list_threads(include_message_count=True)
                    )
                    assert second[0]["message_count"] == 4
                    assert mock_batch.await_count == 2
        finally:
            sessions._message_count_cache.clear()


class TestPopulateThreadCheckpointDetails:
    """Tests for combined checkpoint-detail enrichment."""

    @pytest.fixture
    async def conn(self) -> AsyncIterator[aiosqlite.Connection]:
        """Yield an empty in-memory database for the mocked loaders."""
        import aiosqlite

        async with aiosqlite.connect(":memory:") as opened:
            yield opened

    async def test_populates_count_and_prompt_from_separate_sources(
        self, conn: aiosqlite.Connection
    ) -> None:
        """Counts come from the checkpoint summary, prompts from the writes table."""
        threads: list[sessions.ThreadInfo] = [
            {
                "thread_id": "thread-a",
                "agent_name": "agent",
                "updated_at": "2026-03-08T02:00:00+00:00",
                "latest_checkpoint_id": "cp_1",
            }
        ]

        with (
            patch.object(
                sessions,
                "_get_jsonplus_serializer",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                sessions,
                "_load_latest_checkpoint_summaries_batch",
                new_callable=AsyncMock,
                return_value={
                    "thread-a": sessions._CheckpointSummary(
                        message_count=4,
                        initial_prompt=None,
                    ),
                },
            ) as mock_summary,
            patch.object(
                sessions,
                "_load_initial_prompts_from_writes_batch",
                new_callable=AsyncMock,
                return_value={"thread-a": "hello world"},
            ) as mock_prompts,
        ):
            await sessions._populate_checkpoint_fields(  # pyright: ignore[reportPrivateUsage]
                conn,
                threads,
                include_message_count=True,
                include_initial_prompt=True,
            )

        assert threads[0]["message_count"] == 4
        assert threads[0]["initial_prompt"] == "hello world"
        assert mock_summary.await_count == 1
        assert mock_prompts.await_count == 1

    async def test_skips_prompt_query_when_not_requested(
        self, conn: aiosqlite.Connection
    ) -> None:
        """The writes-table prompt query should be skipped when prompts are off."""
        threads: list[sessions.ThreadInfo] = [
            {
                "thread_id": "thread-a",
                "agent_name": "agent",
                "updated_at": "2026-03-08T02:00:00+00:00",
                "latest_checkpoint_id": "cp_1",
            }
        ]

        with (
            patch.object(
                sessions,
                "_get_jsonplus_serializer",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                sessions,
                "_load_latest_checkpoint_summaries_batch",
                new_callable=AsyncMock,
                return_value={
                    "thread-a": sessions._CheckpointSummary(2, None),
                },
            ),
            patch.object(
                sessions,
                "_load_initial_prompts_from_writes_batch",
                new_callable=AsyncMock,
            ) as mock_prompts,
        ):
            await sessions._populate_checkpoint_fields(  # pyright: ignore[reportPrivateUsage]
                conn,
                threads,
                include_message_count=True,
                include_initial_prompt=False,
            )

        mock_prompts.assert_not_awaited()

    async def test_falls_back_to_checkpoint_prompt_when_writes_omit_thread(
        self, conn: aiosqlite.Connection
    ) -> None:
        """Sessions without message writes still show checkpoint-backed prompts."""
        sessions._initial_prompt_cache.clear()
        try:
            threads: list[sessions.ThreadInfo] = [
                {
                    "thread_id": "thread-a",
                    "agent_name": "agent",
                    "updated_at": "2026-03-08T02:00:00+00:00",
                    "latest_checkpoint_id": "cp_1",
                }
            ]

            with (
                patch.object(
                    sessions,
                    "_get_jsonplus_serializer",
                    new_callable=AsyncMock,
                    return_value=object(),
                ),
                patch.object(
                    sessions,
                    "_load_latest_checkpoint_summaries_batch",
                    new_callable=AsyncMock,
                    return_value={
                        "thread-a": sessions._CheckpointSummary(
                            message_count=2,
                            initial_prompt="hello from checkpoint",
                        ),
                    },
                ) as mock_summary,
                patch.object(
                    sessions,
                    "_load_initial_prompts_from_writes_batch",
                    new_callable=AsyncMock,
                    return_value={},
                ) as mock_prompts,
            ):
                await sessions._populate_checkpoint_fields(  # pyright: ignore[reportPrivateUsage]
                    conn,
                    threads,
                    include_message_count=False,
                    include_initial_prompt=True,
                )

            assert threads[0]["initial_prompt"] == "hello from checkpoint"
            mock_summary.assert_awaited_once()
            mock_prompts.assert_awaited_once()
        finally:
            sessions._initial_prompt_cache.clear()


class TestSavedMessageCounts:
    """Message counts saved for later sessions."""

    @staticmethod
    def _thread(checkpoint_id: str) -> sessions.ThreadInfo:
        return {
            "thread_id": "thread-a",
            "agent_name": "agent",
            "updated_at": "2026-03-08T02:00:00+00:00",
            "latest_checkpoint_id": checkpoint_id,
        }

    @staticmethod
    async def _populate(
        conn: aiosqlite.Connection, thread: sessions.ThreadInfo, count: int
    ) -> AsyncMock:
        """Populate one row's count as a fresh session would.

        Returns:
            The mocked checkpoint loader, to check whether it ran.
        """
        sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]
        with (
            patch.object(
                sessions,
                "_get_jsonplus_serializer",
                new_callable=AsyncMock,
                return_value=object(),
            ),
            patch.object(
                sessions,
                "_load_latest_checkpoint_summaries_batch",
                new_callable=AsyncMock,
                return_value={"thread-a": sessions._CheckpointSummary(count, None)},
            ) as mock_summary,
        ):
            await sessions._populate_checkpoint_fields(  # pyright: ignore[reportPrivateUsage]
                conn,
                [thread],
                include_message_count=True,
                include_initial_prompt=False,
            )
        return mock_summary

    async def test_later_session_reuses_saved_count(self, tmp_path: Path) -> None:
        """A new session reads the saved count instead of recomputing it."""
        import aiosqlite

        async with aiosqlite.connect(tmp_path / "sessions.db") as conn:
            await self._populate(conn, self._thread("cp_1"), 4)
            thread = self._thread("cp_1")
            mock_summary = await self._populate(conn, thread, 99)

        assert thread["message_count"] == 4
        mock_summary.assert_not_awaited()

    async def test_new_checkpoint_recomputes_saved_count(self, tmp_path: Path) -> None:
        """A saved count is ignored once the thread has a newer checkpoint."""
        import aiosqlite

        async with aiosqlite.connect(tmp_path / "sessions.db") as conn:
            await self._populate(conn, self._thread("cp_1"), 4)
            thread = self._thread("cp_2")
            await self._populate(conn, thread, 5)
            reread = self._thread("cp_2")
            mock_summary = await self._populate(conn, reread, 99)

        assert thread["message_count"] == 5
        assert reread["message_count"] == 5
        mock_summary.assert_not_awaited()

    async def test_locked_database_skips_save_without_waiting(
        self, tmp_path: Path
    ) -> None:
        """Counts still fill in when another connection holds the write lock."""
        import aiosqlite

        db_path = tmp_path / "sessions.db"
        async with aiosqlite.connect(db_path, timeout=30.0) as conn:
            with closing(sqlite3.connect(db_path)) as writer:
                writer.execute("BEGIN IMMEDIATE")
                thread = self._thread("cp_1")
                await asyncio.wait_for(self._populate(conn, thread, 4), timeout=5)
                writer.rollback()
            assert thread["message_count"] == 4
            # Nothing was saved, so a later session recomputes.
            mock_summary = await self._populate(conn, self._thread("cp_1"), 4)
        mock_summary.assert_awaited_once()

    async def test_unreadable_saved_counts_are_recomputed(self, tmp_path: Path) -> None:
        """A count table in an unexpected shape does not fail the listing."""
        import aiosqlite

        async with aiosqlite.connect(tmp_path / "sessions.db") as conn:
            await conn.execute(
                f"CREATE TABLE {sessions._MESSAGE_COUNTS_TABLE} (id TEXT)"  # pyright: ignore[reportPrivateUsage]
            )
            thread = self._thread("cp_1")
            await self._populate(conn, thread, 4)

        assert thread["message_count"] == 4

    async def test_count_saved_by_an_older_release_is_recomputed(
        self, tmp_path: Path
    ) -> None:
        """A count in the table of an older release is not reused.

        Older releases replayed every write of a thread. That count is wrong
        for a thread whose writes LangGraph did not keep.
        """
        import aiosqlite

        async with aiosqlite.connect(tmp_path / "sessions.db") as conn:
            await self._save_count_as_older_release(conn)
            thread = self._thread("cp_1")
            mock_summary = await self._populate(conn, thread, 4)

        assert thread["message_count"] == 4
        mock_summary.assert_awaited_once()

    @staticmethod
    async def _save_count_as_older_release(conn: aiosqlite.Connection) -> None:
        """Save a count for `thread-a` in the table that older releases used."""
        await conn.execute(
            "CREATE TABLE dcode_thread_message_counts (thread_id TEXT PRIMARY "
            "KEY NOT NULL, freshness TEXT NOT NULL, message_count INTEGER NOT NULL)"
        )
        await conn.execute(
            "INSERT INTO dcode_thread_message_counts VALUES ('thread-a', 'cp_1', 9)"
        )
        await conn.commit()

    async def test_delete_thread_removes_saved_count(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deleting a thread also deletes its saved count."""
        monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
        await sessions.save_thread_seed(
            "thread-a", {}, agent_name="agent", cwd=str(tmp_path)
        )
        async with sessions._connect() as conn:
            await self._populate(conn, self._thread("cp_1"), 4)

        assert await sessions.delete_thread("thread-a")
        async with (
            sessions._connect() as conn,
            conn.execute(
                f"SELECT COUNT(*) FROM {sessions._MESSAGE_COUNTS_TABLE}"  # pyright: ignore[reportPrivateUsage]
            ) as cursor,
        ):
            assert await cursor.fetchone() == (0,)

    async def test_delete_thread_removes_count_saved_by_an_older_release(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Deleting a thread also deletes the count that an older release saved."""
        monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
        await sessions.save_thread_seed(
            "thread-a", {}, agent_name="agent", cwd=str(tmp_path)
        )
        async with sessions._connect() as conn:
            await self._save_count_as_older_release(conn)

        assert await sessions.delete_thread("thread-a")
        async with (
            sessions._connect() as conn,
            conn.execute("SELECT COUNT(*) FROM dcode_thread_message_counts") as cursor,
        ):
            assert await cursor.fetchone() == (0,)


class TestApplyCachedThreadMessageCounts:
    """Tests for applying cached thread counts to rows."""

    def test_populates_rows_from_cache(self) -> None:
        """Rows with matching freshness should get counts from cache."""
        sessions._message_count_cache.clear()
        try:
            sessions._message_count_cache["thread-a"] = ("cp_1", 7)
            threads: list[sessions.ThreadInfo] = [
                {
                    "thread_id": "thread-a",
                    "agent_name": "agent1",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_1",
                },
                {
                    "thread_id": "thread-b",
                    "agent_name": "agent2",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_1",
                },
            ]

            populated = sessions.apply_cached_thread_message_counts(threads)

            assert populated == 1
            assert threads[0]["message_count"] == 7
            assert "message_count" not in threads[1]
        finally:
            sessions._message_count_cache.clear()

    def test_skips_stale_cache_entries(self) -> None:
        """Rows should not use cache when freshness token changes."""
        sessions._message_count_cache.clear()
        try:
            sessions._message_count_cache["thread-a"] = ("cp_1", 7)
            threads: list[sessions.ThreadInfo] = [
                {
                    "thread_id": "thread-a",
                    "agent_name": "agent1",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_2",
                }
            ]

            populated = sessions.apply_cached_thread_message_counts(threads)

            assert populated == 0
            assert "message_count" not in threads[0]
        finally:
            sessions._message_count_cache.clear()


class TestApplyCachedThreadInitialPrompts:
    """Tests for applying cached thread prompts to rows."""

    def test_populates_rows_from_cache(self) -> None:
        """Rows with matching freshness should get prompts from cache."""
        sessions._initial_prompt_cache.clear()
        try:
            sessions._initial_prompt_cache["thread-a"] = ("cp_1", "hello world")
            threads: list[sessions.ThreadInfo] = [
                {
                    "thread_id": "thread-a",
                    "agent_name": "agent1",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_1",
                },
                {
                    "thread_id": "thread-b",
                    "agent_name": "agent2",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_1",
                },
            ]

            populated = sessions.apply_cached_thread_initial_prompts(threads)

            assert populated == 1
            assert threads[0]["initial_prompt"] == "hello world"
            assert "initial_prompt" not in threads[1]
        finally:
            sessions._initial_prompt_cache.clear()

    def test_skips_stale_cache_entries(self) -> None:
        """Rows should not use prompt cache when freshness token changes."""
        sessions._initial_prompt_cache.clear()
        try:
            sessions._initial_prompt_cache["thread-a"] = ("cp_1", "hello world")
            threads: list[sessions.ThreadInfo] = [
                {
                    "thread_id": "thread-a",
                    "agent_name": "agent1",
                    "updated_at": "2024-01-01T00:00:00+00:00",
                    "latest_checkpoint_id": "cp_2",
                }
            ]

            populated = sessions.apply_cached_thread_initial_prompts(threads)

            assert populated == 0
            assert "initial_prompt" not in threads[0]
        finally:
            sessions._initial_prompt_cache.clear()


class TestPrewarmThreadMessageCounts:
    """Tests for thread-selector cache prewarming."""

    async def test_prewarm_respects_visible_thread_columns(self) -> None:
        """Prewarm should only fetch checkpoint fields for visible columns."""
        from deepagents_code.model_config import ThreadConfig

        threads: list[sessions.ThreadInfo] = [
            {
                "thread_id": "thread-a",
                "agent_name": "agent",
                "updated_at": "2026-03-08T02:00:00+00:00",
            }
        ]

        with (
            patch.object(
                sessions,
                "list_threads",
                new_callable=AsyncMock,
                return_value=threads,
            ),
            patch(
                "deepagents_code.model_config.load_thread_config",
                return_value=ThreadConfig(
                    columns={
                        "thread_id": False,
                        "messages": True,
                        "created_at": True,
                        "updated_at": True,
                        "git_branch": False,
                        "initial_prompt": False,
                        "agent_name": False,
                    },
                    relative_time=True,
                    sort_order="updated_at",
                    scope="cwd",
                ),
            ),
            patch.object(
                sessions,
                "_enrich_thread_checkpoint_details",
                new_callable=AsyncMock,
                return_value=threads,
            ) as mock_populate,
        ):
            await sessions.prewarm_thread_message_counts(limit=3)

        mock_populate.assert_awaited_once_with(
            threads,
            include_message_count=True,
            include_initial_prompt=False,
            source="startup-prewarm",
        )


class TestCacheMessageCount:
    """Tests for message-count cache eviction behavior."""


class TestMessageCountFromCheckpointBlob:
    """Tests for counting messages from checkpoint blob (not writes table).

    With durability="exit", LangGraph stores messages in the checkpoint blob
    but does NOT write individual entries to the writes table. The message
    count should still be accurate.
    """

    @pytest.fixture
    def temp_db_with_checkpoint_messages(self, tmp_path: Path) -> Path:
        """Create a database with messages in checkpoint blob, no writes."""
        db_path = tmp_path / "test_sessions.db"
        conn = sqlite3.connect(str(db_path))

        # Create tables matching LangGraph schema
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                parent_checkpoint_id TEXT,
                type TEXT,
                checkpoint BLOB,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT,
                value BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            )
        """)

        # Create checkpoint blob with messages (simulating real LangGraph data)
        serde = JsonPlusSerializer()
        checkpoint_data = {
            "v": 1,
            "ts": "2024-01-01T00:00:00+00:00",
            "id": "test-checkpoint-id",
            "channel_values": {
                "messages": [
                    {"type": "human", "content": "hello"},
                    {"type": "ai", "content": "hi there"},
                    {"type": "human", "content": "how are you?"},
                    {"type": "ai", "content": "I'm doing well!"},
                ],
            },
            "channel_versions": {},
            "versions_seen": {},
            "updated_channels": [],
        }
        type_str, checkpoint_blob = serde.dumps_typed(checkpoint_data)
        metadata = json.dumps({"agent_name": "agent1", "updated_at": "2024-01-01"})

        conn.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, type, checkpoint, metadata) "
            "VALUES (?, '', ?, ?, ?, ?)",
            ("thread_with_messages", "cp_1", type_str, checkpoint_blob, metadata),
        )

        # Note: NO entries in writes table - this simulates durability="exit"

        conn.commit()
        conn.close()
        return db_path

    def test_counts_messages_from_checkpoint_blob(
        self, temp_db_with_checkpoint_messages: Path
    ) -> None:
        """Message count should reflect messages in checkpoint blob.

        This test reproduces the bug where threads show 0 messages even
        though they have messages in the checkpoint blob. With durability="exit",
        messages are stored in the checkpoint but NOT in the writes table.
        """
        with patch.object(
            sessions, "get_db_path", return_value=temp_db_with_checkpoint_messages
        ):
            threads = asyncio.run(sessions.list_threads(include_message_count=True))
            assert len(threads) == 1
            # BUG: Currently returns 0 because it looks at writes table
            # EXPECTED: 4 messages from checkpoint blob
            assert threads[0]["message_count"] == 4

    @pytest.fixture
    def temp_db_delta_channel(self, tmp_path: Path) -> Path:
        """DB whose latest checkpoint omits `messages` (DeltaChannel, SDK >= 0.6).

        The full message list is not inlined in `channel_values`; it lives only
        as per-message deltas in the `writes` table, exactly as the deepagents
        SDK's `DeltaChannel` messages channel stores it between snapshots.
        """
        db_path = tmp_path / "delta.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute(
            "CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT "
            "DEFAULT '', checkpoint_id TEXT, parent_checkpoint_id TEXT, type "
            "TEXT, checkpoint BLOB, metadata BLOB, "
            "PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id))"
        )
        conn.execute(
            "CREATE TABLE writes (thread_id TEXT, checkpoint_ns TEXT DEFAULT '', "
            "checkpoint_id TEXT, task_id TEXT, idx INTEGER, channel TEXT, type "
            "TEXT, value BLOB, PRIMARY KEY "
            "(thread_id, checkpoint_ns, checkpoint_id, task_id, idx))"
        )

        serde = JsonPlusSerializer()
        # Latest checkpoint: messages absent from channel_values (DeltaChannel
        # only snapshots periodically); other channels still present.
        checkpoint_data = {
            "v": 1,
            "ts": "2024-01-01T00:00:00+00:00",
            "id": "cp_latest",
            "channel_values": {"_context_tokens": 5},
            "channel_versions": {"messages": "00000000000000000000000000000002"},
            "versions_seen": {},
            "updated_channels": [],
        }
        type_str, checkpoint_blob = serde.dumps_typed(checkpoint_data)
        metadata = json.dumps({"agent_name": "agent1", "updated_at": "2024-01-02"})
        conn.execute(
            "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, "
            "type, checkpoint, metadata) VALUES (?, '', ?, ?, ?, ?)",
            ("delta_thread", "cp_latest", type_str, checkpoint_blob, metadata),
        )

        # Three message deltas across two checkpoints (one human, one ai, one
        # tool) — the true current count is 3.
        deltas = [
            ("cp_a", "task1", 0, [{"type": "human", "content": "hi", "id": "h1"}]),
            ("cp_a", "task2", 0, [{"type": "ai", "content": "hello", "id": "a1"}]),
            (
                "cp_b",
                "task3",
                0,
                [{"type": "tool", "content": "ok", "id": "t1", "tool_call_id": "c1"}],
            ),
        ]
        for cid, task, idx, value in deltas:
            vtype, vblob = serde.dumps_typed(value)
            conn.execute(
                "INSERT INTO writes (thread_id, checkpoint_ns, checkpoint_id, "
                "task_id, idx, channel, type, value) VALUES (?, '', ?, ?, ?, "
                "'messages', ?, ?)",
                ("delta_thread", cid, task, idx, vtype, vblob),
            )

        conn.commit()
        conn.close()
        return db_path

    def test_counts_messages_from_writes_when_not_inlined(
        self, temp_db_delta_channel: Path
    ) -> None:
        """Regression: DeltaChannel threads reconstruct the count from writes.

        The latest checkpoint omits `messages` from `channel_values`, so the
        count must be rebuilt by replaying the `messages` writes. Before the
        fix this returned 0 for every such thread.
        """
        sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]
        try:
            with patch.object(
                sessions, "get_db_path", return_value=temp_db_delta_channel
            ):
                threads = asyncio.run(sessions.list_threads(include_message_count=True))
            assert len(threads) == 1
            assert threads[0]["message_count"] == 3
        finally:
            sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]

    def test_inlined_messages_take_precedence_over_writes(
        self, temp_db_with_checkpoint_messages: Path
    ) -> None:
        """When the latest checkpoint inlines messages, writes are not replayed.

        The fixture inlines 4 messages and has no writes; the count must come
        from the checkpoint without falling back to (here, empty) writes.
        """
        sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]
        try:
            with (
                patch.object(
                    sessions,
                    "get_db_path",
                    return_value=temp_db_with_checkpoint_messages,
                ),
                patch.object(
                    sessions,
                    "_load_message_counts_from_writes_batch",
                    new_callable=AsyncMock,
                ) as mock_writes,
            ):
                threads = asyncio.run(sessions.list_threads(include_message_count=True))
            assert threads[0]["message_count"] == 4
            mock_writes.assert_not_awaited()
        finally:
            sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]

    def test_writes_reconstructed_count_is_cached(
        self, temp_db_delta_channel: Path
    ) -> None:
        """A delta-channel count is cached so the writes replay runs only once.

        The freshness-keyed cache is what keeps the `/threads` modal cheap; a
        second open must not re-query the `writes` table.
        """
        sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]
        try:
            with patch.object(
                sessions, "get_db_path", return_value=temp_db_delta_channel
            ):
                first = asyncio.run(sessions.list_threads(include_message_count=True))
                assert first[0]["message_count"] == 3

                # Second open: the reconstructed count is served from cache, so
                # the writes-replay loader must not run again.
                with patch.object(
                    sessions,
                    "_load_message_counts_from_writes_batch",
                    new_callable=AsyncMock,
                ) as mock_writes:
                    second = asyncio.run(
                        sessions.list_threads(include_message_count=True)
                    )
                assert second[0]["message_count"] == 3
                mock_writes.assert_not_awaited()
        finally:
            sessions._message_count_cache.clear()  # pyright: ignore[reportPrivateUsage]


def _append(
    base: list[AnyMessage], writes: Sequence[list[AnyMessage]]
) -> list[AnyMessage]:
    return [*base, *(message for write in writes for message in write)]


@dataclass
class _ChatState:
    """Graph state that stores `messages` the way the dcode agent does.

    The channel is a LangGraph `DeltaChannel`: a checkpoint holds the full list
    only when the channel snapshots, here after three updates.
    """

    messages: Annotated[
        list[AnyMessage], DeltaChannel(_append, snapshot_frequency=3)
    ] = field(default_factory=list)
    replies: int = 1


def _reply_graph(checkpointer: AsyncSqliteSaver) -> CompiledStateGraph:
    """Build a graph that adds one AI message per superstep, `replies` times."""
    from langgraph.graph import END, START, StateGraph

    def reply(state: _ChatState) -> dict[str, object]:
        count = len(state.messages)
        return {
            "messages": [AIMessage(f"reply {count}", id=f"ai-{count}")],
            "replies": state.replies - 1,
        }

    builder = StateGraph(_ChatState)
    builder.add_node("reply", reply)
    builder.add_edge(START, "reply")
    builder.add_conditional_edges(
        "reply", lambda state: "reply" if state.replies > 0 else END
    )
    return builder.compile(checkpointer=checkpointer)


def _question_graph(checkpointer: AsyncSqliteSaver) -> CompiledStateGraph:
    """Build a graph where one task finishes while its sibling asks a question."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def note(state: _ChatState) -> dict[str, object]:
        count = len(state.messages)
        notes = [AIMessage(text, id=f"{text}-{count}") for text in ("note", "more")]
        return {"messages": notes}

    def ask(state: _ChatState) -> dict[str, object]:
        answer = interrupt("question")
        count = len(state.messages)
        return {"messages": [AIMessage(answer, id=f"answer-{count}")]}

    builder = StateGraph(_ChatState)
    for name, node in (("note", note), ("ask", ask)):
        builder.add_node(name, node)
        builder.add_edge(START, name)
        builder.add_edge(name, END)
    return builder.compile(checkpointer=checkpointer)


class TestThreadsStoredByRealRuns:
    """Thread rows must match the state that LangGraph rebuilds for the thread.

    With `durability="exit"` LangGraph stores a run when the run ends. A run
    that ends on a channel snapshot stores the full `messages` value and none
    of its writes, so the `writes` table alone no longer holds the conversation.
    """

    @pytest.fixture
    async def checkpointer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> AsyncIterator[AsyncSqliteSaver]:
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        db_path = tmp_path / "sessions.db"
        monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            yield saver

    @staticmethod
    async def _assert_row_matches_state(
        graph: CompiledStateGraph, config: RunnableConfig, count: int, prompt: str
    ) -> None:
        """Compare the listed thread row with the state a resume would load."""
        threads = await sessions.list_threads()
        await sessions.populate_thread_checkpoint_details(threads)
        state = await graph.aget_state(config)
        assert len(state.values["messages"]) == count
        assert [thread.get("message_count") for thread in threads] == [count]
        assert [thread.get("initial_prompt") for thread in threads] == [prompt]

    @staticmethod
    def _turn(index: int, replies: int = 1) -> _ChatState:
        prompt = HumanMessage(f"prompt {index}", id=f"human-{index}")
        return _ChatState(messages=[prompt], replies=replies)

    @pytest.mark.parametrize("durability", ["exit", "async"])
    async def test_count_and_prompt_follow_each_run(
        self, checkpointer: AsyncSqliteSaver, durability: Durability
    ) -> None:
        """Rows stay right when a run in the middle ends on a snapshot.

        The second run reaches the snapshot threshold. With `durability="exit"`
        its writes are not stored, and the third run's writes follow the
        snapshot.
        """
        graph = _reply_graph(checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
        for index in range(3):
            await graph.ainvoke(self._turn(index), config, durability=durability)
            await self._assert_row_matches_state(
                graph, config, 2 * (index + 1), "prompt 0"
            )

    async def test_first_run_on_snapshot_keeps_first_prompt(
        self, checkpointer: AsyncSqliteSaver
    ) -> None:
        """The first prompt survives when the first run stores no writes.

        The earliest write in the table then belongs to the second run.
        """
        graph = _reply_graph(checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
        await graph.ainvoke(self._turn(0, replies=2), config, durability="exit")
        await self._assert_row_matches_state(graph, config, 3, "prompt 0")
        await graph.ainvoke(self._turn(1), config, durability="exit")
        await self._assert_row_matches_state(graph, config, 5, "prompt 0")

    @pytest.mark.parametrize(
        ("prompt_mode", "answer_mode"),
        [("exit", "exit"), ("async", "async"), ("exit", "async")],
        ids=["exit", "async", "prompt-exit-answer-async"],
    )
    async def test_interrupted_run_counts_what_a_resume_loads(
        self,
        checkpointer: AsyncSqliteSaver,
        prompt_mode: Durability,
        answer_mode: Durability,
    ) -> None:
        """Rows follow the writes that LangGraph keeps and discards on interrupts.

        A finished sibling's two messages stay pending on the interrupted
        checkpoint and count. A new prompt in place of an answer discards them,
        and an answer keeps them. dcode sends `"exit"` with a prompt and
        `"async"` with an answer, so one thread holds runs of both modes.
        """
        from langgraph.types import Command

        graph = _question_graph(checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
        await graph.ainvoke(self._turn(0), config, durability=prompt_mode)
        await self._assert_row_matches_state(graph, config, 3, "prompt 0")
        await graph.ainvoke(self._turn(1), config, durability=prompt_mode)
        await self._assert_row_matches_state(graph, config, 4, "prompt 0")
        await graph.ainvoke(Command(resume="answer"), config, durability=answer_mode)
        await self._assert_row_matches_state(graph, config, 5, "prompt 0")
        await graph.ainvoke(self._turn(2), config, durability=prompt_mode)
        await self._assert_row_matches_state(graph, config, 8, "prompt 0")

    async def test_thread_seeded_by_state_update_shows_its_seed(
        self, checkpointer: AsyncSqliteSaver
    ) -> None:
        """A thread seeded with `aupdate_state`, as a handoff is, lists its seed.

        LangGraph stores the seed as a snapshot with no write, before and after
        the first run.
        """
        graph = _reply_graph(checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
        seed = {"messages": [HumanMessage("Summary", id="seed")], "replies": 0}
        await graph.aupdate_state(config, seed, as_node="reply")
        await self._assert_row_matches_state(graph, config, 1, "Summary")
        await graph.ainvoke(self._turn(1), config, durability="exit")
        await self._assert_row_matches_state(graph, config, 3, "Summary")


class TestGetThreadLimit:
    """Tests for get_thread_limit() env var parsing."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (None, DEFAULT_THREAD_LIMIT),
            ("invalid", DEFAULT_THREAD_LIMIT),
            ("7", 7),
            ("0", 1),
            ("-5", 1),
        ],
    )
    def test_environment_limit(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None, expected: int
    ) -> None:
        if value is None:
            monkeypatch.delenv(RECENT_THREADS, raising=False)
        else:
            monkeypatch.setenv(RECENT_THREADS, value)
        assert sessions.get_thread_limit() == expected

    @pytest.mark.parametrize("limit", [None, 7])
    async def test_database_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | None
    ) -> None:
        monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "threads.db")
        async with sessions._connect() as conn:
            await conn.execute(
                "CREATE TABLE checkpoints (thread_id TEXT, checkpoint_ns TEXT, "
                "checkpoint_id TEXT, metadata BLOB)"
            )
            await conn.executemany(
                "INSERT INTO checkpoints VALUES (?, '', 'cp', '{}')",
                [(f"thread-{i}",) for i in range(DEFAULT_THREAD_LIMIT + 1)],
            )
            await conn.commit()
        threads = (
            await sessions.list_threads()
            if limit is None
            else await sessions.list_threads(limit=limit)
        )
        assert len(threads) == (DEFAULT_THREAD_LIMIT if limit is None else limit)


class TestListThreadsSortAndBranch:
    """Tests for sort_by and branch params on list_threads."""

    @pytest.fixture
    def db_with_branches(self, tmp_path: Path) -> Path:
        """Create a database with threads on different branches.

        thread_a: created 2025-01-01, updated 2025-06-01 (on main)
        thread_b: created 2025-03-01, updated 2025-05-15 (on feat)

        sort_by="updated" → thread_a first (June > May)
        sort_by="created" → thread_b first (March > January)
        """
        db_path = tmp_path / "branches.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        conn.execute("""
            CREATE TABLE writes (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                idx INTEGER NOT NULL,
                channel TEXT NOT NULL,
                type TEXT,
                value BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
            )
        """)

        ins = (
            "INSERT INTO checkpoints"
            " (thread_id, checkpoint_ns, checkpoint_id, metadata)"
            " VALUES (?, '', ?, ?)"
        )

        # thread_a: created 2025-01-01, updated 2025-06-01, on main
        conn.execute(
            ins,
            (
                "thread_a",
                "cp1a",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-01-01T12:00:00+00:00",
                        "git_branch": "main",
                    }
                ),
            ),
        )
        # Second checkpoint for thread_a with a later updated_at
        conn.execute(
            ins,
            (
                "thread_a",
                "cp1b",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-06-01T12:00:00+00:00",
                        "git_branch": "main",
                    }
                ),
            ),
        )
        # thread_b: created 2025-03-01, updated 2025-05-15, on feat
        conn.execute(
            ins,
            (
                "thread_b",
                "cp2",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-03-01T12:00:00+00:00",
                        "git_branch": "feat",
                    }
                ),
            ),
        )
        # Second checkpoint for thread_b with a later updated_at
        conn.execute(
            ins,
            (
                "thread_b",
                "cp2b",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-05-15T12:00:00+00:00",
                        "git_branch": "feat",
                    }
                ),
            ),
        )
        conn.commit()
        conn.close()
        return db_path


class TestListThreadsCwdFilter:
    """Tests for the `cwd` filter on `list_threads`."""

    @pytest.fixture
    def db_with_cwds(self, tmp_path: Path) -> Path:
        """Database with threads stored under distinct cwd values.

        thread_a: cwd=/home/user/project-a, branch=main, agent=bot
        thread_b: cwd=/tmp/workspace, branch=feat, agent=bot
        thread_c: no cwd metadata (legacy), branch=main, agent=bot
        """
        db_path = tmp_path / "cwds.db"
        conn = sqlite3.connect(str(db_path))
        conn.execute("""
            CREATE TABLE checkpoints (
                thread_id TEXT NOT NULL,
                checkpoint_ns TEXT NOT NULL DEFAULT '',
                checkpoint_id TEXT NOT NULL,
                metadata BLOB,
                PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
            )
        """)
        ins = (
            "INSERT INTO checkpoints"
            " (thread_id, checkpoint_ns, checkpoint_id, metadata)"
            " VALUES (?, '', ?, ?)"
        )
        conn.execute(
            ins,
            (
                "thread_a",
                "cp_a",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-06-01T12:00:00+00:00",
                        "git_branch": "main",
                        "cwd": "/home/user/project-a",
                    }
                ),
            ),
        )
        conn.execute(
            ins,
            (
                "thread_b",
                "cp_b",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-05-15T12:00:00+00:00",
                        "git_branch": "feat",
                        "cwd": "/tmp/workspace",
                    }
                ),
            ),
        )
        conn.execute(
            ins,
            (
                "thread_c",
                "cp_c",
                json.dumps(
                    {
                        "agent_name": "bot",
                        "updated_at": "2025-04-01T12:00:00+00:00",
                        "git_branch": "main",
                    }
                ),
            ),
        )
        conn.commit()
        conn.close()
        return db_path

    def test_filter_by_cwd_excludes_legacy_rows(self, db_with_cwds: Path) -> None:
        """Threads without stored cwd metadata are dropped by the filter."""
        with patch.object(sessions, "get_db_path", return_value=db_with_cwds):
            threads = asyncio.run(sessions.list_threads(cwd="/tmp/workspace"))
        ids = {t["thread_id"] for t in threads}
        # thread_c (no cwd) must not leak through; only thread_b matches.
        assert ids == {"thread_b"}


class TestListThreadsQueryPlan:
    """The `list_threads` query must never read the blob-bearing table rows."""

    @pytest.fixture
    def db_path(self, tmp_path: Path) -> Path:
        """Database that mirrors `SqliteSaver`, with the state blob before metadata."""
        db_path = tmp_path / "plan.db"
        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("""
                CREATE TABLE checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT,
                    checkpoint BLOB,
                    metadata BLOB,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                )
            """)
            metadata = {"agent_name": "bot", "updated_at": "2025-06-01T12:00:00+00:00"}
            conn.execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint, "
                "metadata) VALUES ('t1', 'cp1', x'00', ?)",
                (json.dumps(metadata),),
            )
            conn.commit()
        return db_path

    @pytest.mark.parametrize(
        ("sort_by", "agent_name", "cwd"),
        [("updated", None, None), ("created", None, None), ("updated", "bot", "/w")],
    )
    @pytest.mark.skipif(
        sqlite3.sqlite_version_info <= (3, 46, 1),
        reason="SQLite 3.46.1 and older do not cover these grouped JSON expressions",
    )
    def test_uses_covering_index(
        self, db_path: Path, sort_by: str, agent_name: str | None, cwd: str | None
    ) -> None:
        """Every list query plan is an index-only scan."""
        statements: list[str] = []
        real_connect = sessions._connect

        @asynccontextmanager
        async def traced_connect() -> AsyncIterator[aiosqlite.Connection]:
            async with real_connect() as conn:
                await conn.set_trace_callback(statements.append)
                yield conn

        with (
            patch.object(sessions, "get_db_path", return_value=db_path),
            patch.object(sessions, "_connect", traced_connect),
        ):
            asyncio.run(
                sessions.list_threads(agent_name=agent_name, sort_by=sort_by, cwd=cwd)
            )

        listing = [sql for sql in statements if "GROUP BY thread_id" in sql]
        assert len(listing) == 1
        with closing(sqlite3.connect(str(db_path))) as conn:
            plan = conn.execute(f"EXPLAIN QUERY PLAN {listing[0]}").fetchall()
        details = [row[3] for row in plan]
        assert any("COVERING INDEX" in detail for detail in details), details


class TestListThreadsCommandConfigDefaults:
    """Tests for list_threads_command reading config defaults."""

    _THREAD: ClassVar[dict[str, str | int]] = {
        "thread_id": "abc123",
        "agent_name": "bot",
        "message_count": 2,
        "updated_at": "2025-06-01T12:00:00+00:00",
        "created_at": "2025-05-30T10:00:00+00:00",
    }


class TestListThreadsCommandNames:
    """Thread listing exposes literal names without a prompt fallback."""

    async def test_names_render_as_plain_text(self) -> None:
        from io import StringIO

        from rich.console import Console

        threads: list[sessions.ThreadInfo] = [
            {
                "thread_id": "named",
                "agent_name": "bot",
                "thread_name": "[bold]Login[/bold]",
                "updated_at": None,
            },
            {
                "thread_id": "unnamed",
                "agent_name": "bot",
                "initial_prompt": "Not a name",
                "updated_at": None,
            },
        ]
        output = StringIO()
        console = Console(file=output, width=160, color_system=None)
        with (
            patch.object(sessions, "list_threads", AsyncMock(return_value=threads)),
            patch("deepagents_code.config.console", console),
        ):
            await sessions.list_threads_command(sort_by="updated", relative=False)
        rendered = output.getvalue()
        assert "Name" in rendered
        assert "[bold]Login[/bold]" in rendered
        assert "unnamed" in rendered
        assert "Not a name" not in rendered


class TestListThreadsCommandVerboseRows:
    """Verbose rows render stored values literally, not as Rich markup."""

    async def test_bracketed_values_render_literally(self) -> None:
        from io import StringIO

        from rich.console import Console

        threads: list[sessions.ThreadInfo] = [
            {
                "thread_id": "closing-tag",
                "agent_name": "bot",
                "updated_at": None,
                "created_at": None,
                "git_branch": "fix/[wip]",
                "cwd": "/work/app/[slug]",
                "initial_prompt": "Explain the [/api/users] route",
            },
            {
                "thread_id": "style-tag",
                "agent_name": "[bot]",
                "updated_at": None,
                "created_at": None,
                "initial_prompt": "why is items[i] undefined",
            },
        ]
        output = StringIO()
        console = Console(file=output, width=240, color_system=None)
        with (
            patch.object(sessions, "list_threads", AsyncMock(return_value=threads)),
            patch.object(sessions, "populate_thread_checkpoint_details", AsyncMock()),
            patch("deepagents_code.config.console", console),
        ):
            await sessions.list_threads_command(
                sort_by="updated", relative=False, verbose=True
            )
        rendered = output.getvalue()
        assert "Explain the [/api/users] route" in rendered
        assert "fix/[wip]" in rendered
        assert "/work/app/[slug]" in rendered
        assert "[bot]" in rendered
        assert "why is items[i] undefined" in rendered


class TestListThreadsCommandJson:
    """Tests for list_threads_command JSON output."""

    _THREAD: ClassVar[dict] = {
        "thread_id": "abc12345",
        "agent_name": "agent",
        "updated_at": "2025-01-01T12:00:00",
        "created_at": "2025-01-01T11:00:00",
        "latest_checkpoint_id": "cp1",
        "git_branch": None,
        "cwd": "/tmp",
        "message_count": 5,
    }


class TestDeleteThreadCommandJson:
    """Tests for delete_thread_command JSON output."""


class TestBatchCheckpointSummaries:
    """Tests for _load_latest_checkpoint_summaries_batch."""

    async def test_batch_returns_summaries_for_multiple_threads(self) -> None:
        """Batch query should return summaries keyed by thread_id."""
        serde = JsonPlusSerializer()
        from langchain_core.messages import HumanMessage

        checkpoint_data = {
            "channel_values": {"messages": [HumanMessage(content="hello")]},
        }
        blob = serde.dumps_typed(checkpoint_data)

        import aiosqlite

        db_path = ":memory:"
        async with aiosqlite.connect(db_path) as conn:
            await conn.execute(
                "CREATE TABLE checkpoints "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "type TEXT, checkpoint BLOB, metadata TEXT)"
            )
            for tid, cpid in [("t1", "cp_1"), ("t1", "cp_2"), ("t2", "cp_1")]:
                await conn.execute(
                    "INSERT INTO checkpoints VALUES (?, '', ?, ?, ?, '{}')",
                    (tid, cpid, blob[0], blob[1]),
                )
            await conn.commit()

            results = await sessions._load_latest_checkpoint_summaries_batch(
                conn, ["t1", "t2"], serde
            )

        assert "t1" in results
        assert "t2" in results
        assert results["t1"].message_count == 1
        assert results["t1"].initial_prompt == "hello"
        assert results["t2"].message_count == 1

    async def test_selects_latest_checkpoint_across_namespaces(self) -> None:
        """The latest checkpoint should win without filtering its namespace."""
        serde = JsonPlusSerializer()
        older = serde.dumps_typed({"channel_values": {"messages": []}})
        newer = serde.dumps_typed(
            {"channel_values": {"messages": [{"role": "user", "content": "new"}]}}
        )

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE checkpoints "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "type TEXT, checkpoint BLOB, metadata TEXT)"
            )
            await conn.executemany(
                "INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, '{}')",
                [
                    ("t1", "", "cp_1", older[0], older[1]),
                    ("t1", "subgraph", "cp_2", newer[0], newer[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_latest_checkpoint_summaries_batch(
                conn, ["t1"], serde
            )

        assert results["t1"].message_count == 1
        assert results["t1"].initial_prompt == "new"

    async def test_batch_chunking_returns_all_results(self) -> None:
        """Chunking across multiple batches should merge all results."""
        serde = JsonPlusSerializer()
        from langchain_core.messages import HumanMessage

        checkpoint_data = {
            "channel_values": {"messages": [HumanMessage(content="hi")]},
        }
        blob = serde.dumps_typed(checkpoint_data)

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE checkpoints "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "type TEXT, checkpoint BLOB, metadata TEXT)"
            )
            thread_ids = [f"t{i}" for i in range(5)]
            for tid in thread_ids:
                await conn.execute(
                    "INSERT INTO checkpoints VALUES (?, '', 'cp1', ?, ?, '{}')",
                    (tid, blob[0], blob[1]),
                )
            await conn.commit()

            with patch.object(sessions, "_SQLITE_MAX_VARIABLE_NUMBER", 2):
                results = await sessions._load_latest_checkpoint_summaries_batch(
                    conn, thread_ids, serde
                )

        assert set(results.keys()) == set(thread_ids)
        for tid in thread_ids:
            assert results[tid].message_count == 1

    async def test_batch_empty_ids_returns_empty_dict(self) -> None:
        """Empty thread_ids list should return empty dict without querying."""
        serde = JsonPlusSerializer()
        result = await sessions._load_latest_checkpoint_summaries_batch(
            None,  # ty: ignore  # connection not used
            [],
            serde,
        )
        assert result == {}


class TestLoadInitialPromptsFromWritesBatch:
    """Tests for the writes-table initial-prompt loader."""

    async def test_returns_prompt_from_dict_message(self) -> None:
        """Initial input is an OpenAI-shape dict; helper should extract its text."""
        serde = JsonPlusSerializer()
        blob = serde.dumps_typed([{"role": "user", "content": "hi there"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.execute(
                "INSERT INTO writes VALUES (?, '', ?, '', 0, 'messages', ?, ?)",
                ("t1", "cp_a", blob[0], blob[1]),
            )
            await conn.commit()

            results = await sessions._load_initial_prompts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": "hi there"}

    async def test_picks_earliest_messages_write(self) -> None:
        """Earliest write by (checkpoint_id, idx) should win over later ones."""
        serde = JsonPlusSerializer()
        first_blob = serde.dumps_typed([{"role": "user", "content": "first"}])
        later_blob = serde.dumps_typed([{"role": "user", "content": "second"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, '', ?, 'messages', ?, ?)",
                [
                    ("t1", "cp_b", 0, later_blob[0], later_blob[1]),
                    ("t1", "cp_a", 0, first_blob[0], first_blob[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_initial_prompts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": "first"}

    async def test_reads_root_namespace_messages_writes_only(self) -> None:
        """The earliest root-namespace messages write wins over subgraph writes."""
        serde = JsonPlusSerializer()
        first = serde.dumps_typed([{"role": "user", "content": "first"}])
        later = serde.dumps_typed([{"role": "user", "content": "later"}])
        ignored = serde.dumps_typed([{"role": "user", "content": "ignored"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, ?, ?, '', ?, ?, ?, ?)",
                [
                    ("t1", "subgraph", "cp_a", 1, "messages", first[0], first[1]),
                    ("t1", "", "cp_b", 0, "messages", later[0], later[1]),
                    ("t1", "", "cp_0", 0, "other", ignored[0], ignored[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_initial_prompts_from_writes_batch(
                conn, ["t1"], serde
            )

        assert results == {"t1": "later"}

    async def test_omits_threads_with_no_messages_writes(self) -> None:
        """Threads without any messages-channel write should be absent from result."""
        serde = JsonPlusSerializer()

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)

            results = await sessions._load_initial_prompts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1", "t2"], serde
            )

        assert results == {}

    async def test_empty_input_returns_empty(self) -> None:
        """Empty thread list should short-circuit without touching the connection."""
        serde = JsonPlusSerializer()
        result = await sessions._load_initial_prompts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
            None,  # ty: ignore  # connection not used
            [],
            serde,
        )
        assert result == {}

    async def test_corrupt_blob_is_skipped_without_raising(self) -> None:
        """A row with valid type but undecodable bytes should be omitted, not raised."""
        serde = JsonPlusSerializer()

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.execute(
                "INSERT INTO writes VALUES (?, '', ?, '', 0, 'messages', ?, ?)",
                ("t1", "cp_a", "msgpack", b"\xff\xff garbage"),
            )
            await conn.commit()

            results = await sessions._load_initial_prompts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {}


class TestLoadMessageCountsFromWritesBatch:
    """Tests for the writes-table message-count reconstruction loader."""

    async def test_reconstructs_count_across_checkpoints(self) -> None:
        """Deltas spread across checkpoints fold into the full message count."""
        serde = JsonPlusSerializer()
        first = serde.dumps_typed([{"type": "human", "content": "hi", "id": "h1"}])
        second = serde.dumps_typed([{"type": "ai", "content": "yo", "id": "a1"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_b", "task2", second[0], second[1]),
                    ("t1", "cp_a", "task1", first[0], first[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 2}

    async def test_dedups_updates_by_id(self) -> None:
        """A later write that reuses a message ID updates, not appends."""
        serde = JsonPlusSerializer()
        original = serde.dumps_typed([{"type": "ai", "content": "draft", "id": "a1"}])
        updated = serde.dumps_typed([{"type": "ai", "content": "final", "id": "a1"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", original[0], original[1]),
                    ("t1", "cp_b", "task2", updated[0], updated[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 1}

    async def test_remove_message_tombstone_decrements(self) -> None:
        """A `RemoveMessage` write drops the matching message from the count."""
        from langchain_core.messages import RemoveMessage

        serde = JsonPlusSerializer()
        add_two = serde.dumps_typed(
            [
                {"type": "human", "content": "hi", "id": "h1"},
                {"type": "ai", "content": "yo", "id": "a1"},
            ]
        )
        remove_one = serde.dumps_typed([RemoveMessage(id="a1")])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", add_two[0], add_two[1]),
                    ("t1", "cp_b", "task2", remove_one[0], remove_one[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 1}

    async def test_overwrite_resets_accumulator(self) -> None:
        """An `Overwrite` write replaces the accumulated list as a reset point."""
        from langgraph.types import Overwrite

        serde = JsonPlusSerializer()
        seed = serde.dumps_typed(
            [
                {"type": "human", "content": "a", "id": "h1"},
                {"type": "ai", "content": "b", "id": "a1"},
                {"type": "human", "content": "c", "id": "h2"},
            ]
        )
        overwrite = serde.dumps_typed(
            Overwrite(value=[{"type": "human", "content": "fresh", "id": "h9"}])
        )

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", seed[0], seed[1]),
                    ("t1", "cp_b", "task2", overwrite[0], overwrite[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 1}

    async def test_remove_all_messages_resets_then_appends(self) -> None:
        """`REMOVE_ALL_MESSAGES` clears the list; later deltas rebuild from there.

        The deepagents SDK uses this for compaction/reset, so it is a live path
        for the threads this loader targets.
        """
        from langchain_core.messages import RemoveMessage
        from langgraph.graph.message import REMOVE_ALL_MESSAGES

        serde = JsonPlusSerializer()
        seed = serde.dumps_typed(
            [
                {"type": "human", "content": "a", "id": "h1"},
                {"type": "ai", "content": "b", "id": "a1"},
            ]
        )
        # Clear everything, then add a single fresh message in the same delta.
        reset = serde.dumps_typed(
            [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                {"type": "human", "content": "fresh", "id": "h9"},
            ]
        )

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", seed[0], seed[1]),
                    ("t1", "cp_b", "task2", reset[0], reset[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 1}

    async def test_excludes_subgraph_namespace_writes(self) -> None:
        """Only root-namespace writes count; subagent (`checkpoint_ns`) excluded.

        Subagents persist their own `messages` writes under the same
        `thread_id` with a non-empty `checkpoint_ns`; those must not inflate the
        root conversation's count.
        """
        serde = JsonPlusSerializer()
        root = serde.dumps_typed([{"type": "human", "content": "hi", "id": "h1"}])
        sub_a = serde.dumps_typed([{"type": "ai", "content": "x", "id": "s1"}])
        sub_b = serde.dumps_typed([{"type": "tool", "content": "y", "id": "s2"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, ?, ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "", "cp_a", "task1", root[0], root[1]),
                    ("t1", "subagent:abc", "cp_a", "task2", sub_a[0], sub_a[1]),
                    ("t1", "subagent:abc", "cp_b", "task3", sub_b[0], sub_b[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": 1}

    async def test_counts_each_thread_independently(self) -> None:
        """Multiple threads in one batch fold separately."""
        serde = JsonPlusSerializer()
        one = serde.dumps_typed([{"type": "human", "content": "hi", "id": "h1"}])
        two = serde.dumps_typed(
            [
                {"type": "human", "content": "x", "id": "h2"},
                {"type": "ai", "content": "y", "id": "a2"},
            ]
        )

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", one[0], one[1]),
                    ("t2", "cp_a", "task1", two[0], two[1]),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1", "t2"], serde
            )

        assert results == {"t1": 1, "t2": 2}

    async def test_omits_threads_with_no_messages_writes(self) -> None:
        """Threads without any messages-channel write are absent from result."""
        serde = JsonPlusSerializer()

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1", "t2"], serde
            )

        assert results == {}

    async def test_empty_input_returns_empty(self) -> None:
        """Empty thread list short-circuits without touching the connection."""
        serde = JsonPlusSerializer()
        result = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
            None,  # ty: ignore  # connection not used
            [],
            serde,
        )
        assert result == {}

    async def test_corrupt_blob_is_skipped_without_raising(self) -> None:
        """A row with undecodable bytes is skipped, not raised."""
        serde = JsonPlusSerializer()
        good = serde.dumps_typed([{"type": "human", "content": "hi", "id": "h1"}])

        import aiosqlite

        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                [
                    ("t1", "cp_a", "task1", good[0], good[1]),
                    ("t1", "cp_b", "task2", "msgpack", b"\xff\xff garbage"),
                ],
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        # The good write still counts; the corrupt one is skipped.
        assert results == {"t1": 1}

    async def test_large_append_history_counts_correctly(self) -> None:
        """A long append-only history counts correctly via the one-pass fold.

        Correctness-at-scale check for the `threads list` speedup. Note this
        does not guard against a perf regression on its own: the old O(n^2)
        fold returns the same count (just slowly), so a revert to the quadratic
        path would still pass. Wall-clock assertions are too flaky for CI; a
        codspeed benchmark would be the real regression guard.
        """
        serde = JsonPlusSerializer()

        import aiosqlite

        n = 4000
        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            await conn.execute(_CHECKPOINTS_TABLE)
            rows = []
            for i in range(n):
                type_str, blob = serde.dumps_typed(
                    [{"type": "human", "content": "x", "id": f"m{i}"}]
                )
                rows.append(("t1", f"cp_{i:06d}", "task1", type_str, blob))
            await conn.executemany(
                "INSERT INTO writes VALUES (?, '', ?, ?, 0, 'messages', ?, ?)",
                rows,
            )
            await conn.commit()

            results = await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

        assert results == {"t1": n}

    @staticmethod
    async def _count(
        checkpoints: list[tuple[str, str, object]],
        writes: list[tuple[str, str, object]],
    ) -> dict[str, int]:
        """Count thread `t1` from `(namespace, checkpoint_id, value)` rows.

        A `bytes` checkpoint value is stored as it is, to model a corrupt row.
        """
        import aiosqlite

        serde = JsonPlusSerializer()
        async with aiosqlite.connect(":memory:") as conn:
            await conn.execute(_CHECKPOINTS_TABLE)
            await conn.execute(
                "CREATE TABLE writes "
                "(thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT, "
                "task_id TEXT, idx INTEGER, channel TEXT, type TEXT, value BLOB)"
            )
            for namespace, checkpoint_id, value in checkpoints:
                blob = (
                    ("msgpack", value)
                    if isinstance(value, bytes)
                    else serde.dumps_typed({"channel_values": {"messages": value}})
                )
                await conn.execute(
                    "INSERT INTO checkpoints VALUES ('t1', ?, ?, ?, ?, '{}')",
                    (namespace, checkpoint_id, *blob),
                )
            for namespace, checkpoint_id, value in writes:
                await conn.execute(
                    "INSERT INTO writes "
                    "VALUES ('t1', ?, ?, 'task', 0, 'messages', ?, ?)",
                    (namespace, checkpoint_id, *serde.dumps_typed(value)),
                )
            await conn.commit()
            return await sessions._load_message_counts_from_writes_batch(  # pyright: ignore[reportPrivateUsage]
                conn, ["t1"], serde
            )

    @staticmethod
    def _messages(*ids: str) -> list[dict[str, str]]:
        return [{"type": "ai", "content": "text", "id": id_} for id_ in ids]

    async def test_counts_from_the_newest_stored_value(self) -> None:
        """A write from before the newest stored value is not replayed.

        LangGraph can discard a write and then store the full value, so only
        the stored value and the writes after it are the conversation.
        """
        results = await self._count(
            checkpoints=[
                ("", "cp_b", self._messages("m1")),
                ("", "cp_d", self._messages("m1", "m2", "m3")),
            ],
            writes=[
                ("", "cp_a", self._messages("m1")),
                ("", "cp_c", self._messages("discarded")),
                ("", "cp_d", self._messages("m4")),
                ("", "cp_e", self._messages("m5")),
            ],
        )

        assert results == {"t1": 5}

    async def test_ignores_value_stored_by_subagent_checkpoint(self) -> None:
        """A subagent checkpoint's stored messages are not the conversation.

        The root checkpoint stores no `messages` value here, so the search for
        a stored value goes on to older checkpoints.
        """
        results = await self._count(
            checkpoints=[
                ("task:abc", "cp_b", self._messages("s1", "s2", "s3")),
                ("", "cp_c", None),
            ],
            writes=[("", "cp_a", self._messages("m1"))],
        )

        assert results == {"t1": 1}

    async def test_unreadable_stored_value_falls_back_to_older_one(self) -> None:
        """A corrupt checkpoint does not hide the stored value before it."""
        results = await self._count(
            checkpoints=[
                ("", "cp_a", self._messages("m1", "m2")),
                ("", "cp_c", b"\xff\xff garbage"),
            ],
            writes=[("", "cp_b", self._messages("m3"))],
        )

        assert results == {"t1": 3}


class TestCountMessagesFromDeltas:
    """Tests for the delta-folding message counter and its exact fallback."""

    def test_internal_messages_do_not_inflate_count(self) -> None:
        """Metadata-marked local and remote notices are not user-visible rows."""
        from langchain_core.messages import HumanMessage

        deltas = [
            [HumanMessage(content="real", id="h1")],
            [
                HumanMessage(
                    content="hidden",
                    id="h2",
                    additional_kwargs={"lc_source": "goal_state"},
                )
            ],
            [
                {
                    "type": "human",
                    "content": "hidden remote",
                    "id": "h3",
                    "additional_kwargs": {"lc_source": "goal_state"},
                }
            ],
            [
                HumanMessage(
                    content="hidden continuation",
                    id="h4",
                    additional_kwargs={"lc_source": "goal_control"},
                )
            ],
            [
                HumanMessage(
                    content="hidden summary",
                    id="h5",
                    additional_kwargs={"lc_source": "summarization"},
                )
            ],
            [
                HumanMessage(
                    content="hidden local context",
                    id="h6",
                    additional_kwargs={"lc_source": "local_context"},
                )
            ],
        ]

        assert sessions._count_messages_from_deltas(deltas) == 1  # pyright: ignore[reportPrivateUsage]


def test_inlined_checkpoint_count_excludes_internal_messages() -> None:
    """Checkpoint summaries count only user-visible messages."""
    from langchain_core.messages import HumanMessage

    summary = sessions._summarize_checkpoint(  # pyright: ignore[reportPrivateUsage]
        {
            "channel_values": {
                "messages": [
                    HumanMessage(content="real", id="h1"),
                    HumanMessage(
                        content="hidden",
                        id="h2",
                        additional_kwargs={"lc_source": "goal_state"},
                    ),
                    HumanMessage(
                        content="hidden context",
                        id="h3",
                        additional_kwargs={"lc_source": "local_context"},
                    ),
                ]
            }
        }
    )

    assert summary.message_count == 1
    assert summary.initial_prompt == "real"


class TestReadThreadMessages:
    """`read_thread_messages` gives the messages that the graph state holds."""

    @pytest.fixture
    def db_path(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Point the sessions database at an empty temporary directory."""
        db_path = tmp_path / "sessions.db"
        monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
        return db_path

    @staticmethod
    def _files(db_path: Path) -> dict[str, bytes]:
        """Return the content of the database file and of its side files."""
        return {
            path.name: path.read_bytes()
            for path in db_path.parent.glob(f"{db_path.name}*")
        }

    @staticmethod
    async def _seed(db_path: Path, turns: int) -> list[BaseMessage]:
        """Run a delta-channel thread `t` and return the messages in its state.

        The fifth message makes the graph replace one message by ID and remove
        another, so the thread is not only appends.
        """
        from deepagents import DeepAgentState
        from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.graph import StateGraph

        # LangGraph resolves a node's annotations, so they name runtime imports.
        def reply(
            state: DeepAgentState,
        ) -> dict[str, list[AIMessage | HumanMessage | RemoveMessage]]:
            messages = state["messages"]
            update: list[AIMessage | HumanMessage | RemoveMessage] = [
                AIMessage(f"answer {len(messages)}")
            ]
            if len(messages) == 5:
                update += [
                    HumanMessage("edited", id=messages[0].id),
                    RemoveMessage(id=cast("str", messages[1].id)),
                ]
            return {"messages": update}

        # The type checker does not accept a `TypedDict` state schema.
        builder = StateGraph(cast("Any", DeepAgentState))
        builder.add_node("reply", reply)
        builder.add_edge("__start__", "reply")
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            graph = builder.compile(checkpointer=saver)
            for turn in range(turns):
                await graph.ainvoke(
                    {"messages": [HumanMessage(f"question {turn}")]}, config
                )
            state = await graph.aget_state(config)
        return state.values["messages"]

    @pytest.mark.parametrize(("turns", "snapshot"), [(3, False), (30, True)])
    async def test_matches_graph_state(
        self, db_path: Path, turns: int, snapshot: bool
    ) -> None:
        """The read equals the graph state before and after a `messages` snapshot."""
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        expected = await self._seed(db_path, turns)
        config: RunnableConfig = {
            "configurable": {"thread_id": "t", "checkpoint_ns": ""}
        }
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            history = await saver.aget_delta_channel_history(
                config=config, channels=["messages"]
            )
            # A writer keeps the database open, as the server does.
            stored = await sessions.read_thread_messages("t")

        assert ("seed" in history["messages"]) is snapshot
        assert len(expected) == 2 * turns - 1
        assert stored == expected

    async def test_applies_writes_pending_on_the_latest_checkpoint(
        self, db_path: Path
    ) -> None:
        """A step that failed part-way leaves writes that the state includes."""
        from deepagents import DeepAgentState
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.graph import StateGraph

        replied = asyncio.Event()

        # Both nodes are coroutines on one event loop, and `fail` waits for
        # `reply`. The write of `reply` is then saved in each run. Plain
        # functions run in threads, where `fail` can end first. For this
        # reason `reply` is `async` with no `await`.
        async def reply(  # noqa: RUF029
            state: DeepAgentState,
        ) -> dict[str, list[AIMessage]]:
            del state
            replied.set()
            return {"messages": [AIMessage("saved")]}

        async def fail(state: DeepAgentState) -> None:
            del state
            await replied.wait()
            msg = "interrupted"
            raise RuntimeError(msg)

        # The type checker does not accept a `TypedDict` state schema.
        builder = StateGraph(cast("Any", DeepAgentState))
        builder.add_node("reply", reply)
        builder.add_node("fail", fail)
        builder.add_edge("__start__", "reply")
        builder.add_edge("__start__", "fail")
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            graph = builder.compile(checkpointer=saver)
            with pytest.raises(RuntimeError, match="interrupted"):
                await graph.ainvoke({"messages": [HumanMessage("question")]}, config)
            state = await graph.aget_state(config)

        stored = await sessions.read_thread_messages("t")

        assert state.next == ("fail",)
        assert [message.content for message in stored] == ["question", "saved"]
        assert stored == state.values["messages"]

    async def test_reads_checkpoints_that_store_the_full_list(
        self, db_path: Path
    ) -> None:
        """A thread from before the delta channel keeps the list in each checkpoint."""
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langgraph.graph import MessagesState, StateGraph

        def reply(state: MessagesState) -> dict[str, list[AIMessage]]:
            del state
            return {"messages": [AIMessage("answer")]}

        # The type checker does not accept a `TypedDict` state schema.
        builder = StateGraph(cast("Any", MessagesState))
        builder.add_node("reply", reply)
        builder.add_edge("__start__", "reply")
        config: RunnableConfig = {"configurable": {"thread_id": "t"}}
        async with AsyncSqliteSaver.from_conn_string(str(db_path)) as saver:
            graph = builder.compile(checkpointer=saver)
            await graph.ainvoke({"messages": [HumanMessage("question")]}, config)
            state = await graph.aget_state(config)

        stored = await sessions.read_thread_messages("t")

        assert [message.content for message in stored] == ["question", "answer"]
        assert stored == state.values["messages"]

    async def test_unknown_thread_has_no_messages(self, db_path: Path) -> None:
        """A thread without a checkpoint reads as empty, not as an error."""
        await self._seed(db_path, turns=1)

        assert await sessions.read_thread_messages("other") == []

    async def test_reads_an_older_database_without_changing_it(
        self, db_path: Path
    ) -> None:
        """The read is read-only: it does not migrate a database that needs it.

        A saver with write access adds the `task_path` column to a database
        from before that column.
        """
        expected = await self._seed(db_path, turns=3)
        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.execute("ALTER TABLE writes DROP COLUMN task_path")
            conn.commit()
        before = self._files(db_path)
        connections: list[sqlite3.Connection] = []
        real_connect = sqlite3.connect

        def recording_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            # Any thread may use the connection, so this test can probe it.
            connections.append(real_connect(*args, **kwargs, check_same_thread=False))
            return connections[-1]

        with patch.object(sqlite3, "connect", recording_connect):
            stored = await sessions.read_thread_messages("t")

        after = self._files(db_path)
        assert stored == expected
        assert after[db_path.name] == before[db_path.name]
        # A write would also show in the write-ahead log.
        assert not after.get(f"{db_path.name}-wal")
        (conn,) = connections
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")

    @pytest.mark.parametrize("content", [None, b"not a database"])
    async def test_unreadable_database_raises_and_is_not_created(
        self, db_path: Path, content: bytes | None
    ) -> None:
        """A missing or corrupt database fails the read and stays as it was."""
        if content is not None:
            await asyncio.to_thread(db_path.write_bytes, content)
        before = self._files(db_path)

        with pytest.raises(sqlite3.Error):
            await sessions.read_thread_messages("t")

        assert self._files(db_path) == before

    async def test_cost_does_not_grow_with_the_database(self, db_path: Path) -> None:
        """Unrelated threads add no work: every lookup goes through an index.

        A table scan runs virtual-machine steps for each row, so the step count
        would grow with the 4,000 rows that are added here.
        """
        await self._seed(db_path, turns=3)
        steps = 0
        threads: set[int] = set()
        real_connect = sqlite3.connect

        def count() -> None:
            nonlocal steps
            steps += 1

        def counting_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
            conn = real_connect(*args, **kwargs)
            conn.set_progress_handler(count, 1)
            threads.add(threading.get_ident())
            return conn

        async def measure() -> int:
            nonlocal steps
            steps = 0
            with patch.object(sqlite3, "connect", counting_connect):
                await sessions.read_thread_messages("t")
            return steps

        small = await measure()
        with closing(sqlite3.connect(str(db_path))) as conn:
            conn.executemany(
                "INSERT INTO checkpoints (thread_id, checkpoint_id, checkpoint) "
                "VALUES (?, 'c', x'00')",
                [(f"other-{index}",) for index in range(2000)],
            )
            conn.executemany(
                "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, "
                "channel, value) VALUES (?, 'c', 'task', 0, 'messages', x'00')",
                [(f"other-{index}",) for index in range(2000)],
            )
            conn.commit()

        assert small > 0
        assert await measure() == small
        # The queries ran on a worker thread, not on the event loop.
        assert threading.get_ident() not in threads


class TestInitialPromptFromMessages:
    """Tests for the message-list parser used by the writes-table reader."""

    def test_handles_dict_with_user_role(self) -> None:
        """OpenAI-shape dicts (the initial-input format) should match."""
        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [{"role": "user", "content": "hello"}]
        )
        assert result == "hello"

    def test_handles_human_message_object(self) -> None:
        """LangChain `HumanMessage` objects continue to work."""
        from langchain_core.messages import AIMessage, HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [AIMessage(content="hi"), HumanMessage(content="hello")]
        )
        assert result == "hello"

    def test_returns_none_for_no_human_message(self) -> None:
        """Lists without any human/user message should return None."""
        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [{"role": "assistant", "content": "ack"}]
        )
        assert result is None

    def test_skips_system_prefixed_human_message(self) -> None:
        """Synthetic `[SYSTEM]` interrupt notices are not used as the prompt."""
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(
                    content="[SYSTEM] Task interrupted by user. "
                    "Previous operation was cancelled."
                ),
                HumanMessage(content="real prompt"),
            ]
        )
        assert result == "real prompt"

    def test_skips_system_prefixed_dict_message(self) -> None:
        """`[SYSTEM]`-prefixed OpenAI-shape dicts are skipped too."""
        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                {"role": "user", "content": "[SYSTEM] Task interrupted by user."},
                {"role": "user", "content": "real prompt"},
            ]
        )
        assert result == "real prompt"

    def test_skips_metadata_marked_local_and_remote_messages(self) -> None:
        """`lc_source` prevents hidden notices from becoming thread titles."""
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(
                    content="hidden local",
                    additional_kwargs={"lc_source": "goal_state"},
                ),
                {
                    "type": "human",
                    "content": "hidden remote",
                    "additional_kwargs": {"lc_source": "goal_state"},
                },
                HumanMessage(
                    content="hidden continuation",
                    additional_kwargs={"lc_source": "goal_control"},
                ),
                {"role": "user", "content": "real prompt"},
            ]
        )

        assert result == "real prompt"

    def test_skips_rendered_goal_context_with_objective_and_criteria(self) -> None:
        """Detailed model context must not leak into a thread title."""
        from deepagents_code.goal_state_notice import build_goal_state_notice

        notice = build_goal_state_notice(
            {
                "_goal_objective": "Keep the SSO migration confidential",
                "_goal_status": "active",
                "_goal_rubric": "Do not expose the customer rollout list",
            }
        )

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [notice, {"role": "user", "content": "continue the migration"}]
        )

        assert result == "continue the migration"

    def test_unknown_source_can_be_the_initial_prompt(self) -> None:
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(
                    content="connector prompt",
                    additional_kwargs={"lc_source": "slack"},
                )
            ]
        )

        assert result == "connector prompt"

    def test_returns_none_when_only_system_message(self) -> None:
        """A lone `[SYSTEM]` message yields no displayable prompt."""
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [HumanMessage(content="[SYSTEM] Task interrupted by user.")]
        )
        assert result is None

    def test_skips_system_message_across_mixed_shapes(self) -> None:
        """Skipping advances across object/dict shapes, not just within one.

        The first write to `messages` is a raw dict; later writes are serialized
        `BaseMessage` instances, so a real thread mixes the two shapes. The skip
        must carry over from a `[SYSTEM]` dict to a real `HumanMessage` object
        and vice versa.
        """
        from langchain_core.messages import HumanMessage

        dict_then_object = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                {"role": "user", "content": "[SYSTEM] Task interrupted by user."},
                HumanMessage(content="real prompt"),
            ]
        )
        assert dict_then_object == "real prompt"

        object_then_dict = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(content="[SYSTEM] Task interrupted by user."),
                {"role": "user", "content": "real prompt"},
            ]
        )
        assert object_then_dict == "real prompt"

    def test_skips_consecutive_system_messages(self) -> None:
        """A run of several `[SYSTEM]` messages is skipped, not just the first."""
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(content="[SYSTEM] first notice"),
                HumanMessage(content="[SYSTEM] second notice"),
                HumanMessage(content="real prompt"),
            ]
        )
        assert result == "real prompt"

    def test_empty_first_content_returns_without_falling_through(self) -> None:
        """Empty (non-`[SYSTEM]`) first content returns as-is, not skipped.

        Only `[SYSTEM]`-prefixed content is skipped; an empty-string first human
        message is returned verbatim (`""`) rather than falling through to a
        later message. This pins the `prompt is not None` guard so a future
        "skip empties" change cannot silently alter behavior.
        """
        from langchain_core.messages import HumanMessage

        result = sessions._initial_prompt_from_messages(  # pyright: ignore[reportPrivateUsage]
            [
                HumanMessage(content=""),
                HumanMessage(content="real prompt"),
            ]
        )
        assert result == ""
