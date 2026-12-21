from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from deepagents.graph import DeepAgentState
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveScope
from tests.archive_helpers import open_archive
from tests.unit_tests.test_store_archive import CountingStore

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.messages import BaseMessage
    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.base import ChannelVersions, Checkpoint, CheckpointMetadata

    from deepagents_talon.history.records import ArchiveEntry

SCOPE = ArchiveScope(talon_history_channel="whatsapp", talon_history_chat="chat")
OTHER = ArchiveScope(talon_history_channel="telegram", talon_history_chat="chat")


def _checkpoint(text="orchard"):
    checkpoint = empty_checkpoint()
    checkpoint["channel_values"] = {"messages": [HumanMessage(text, id="message")]}
    checkpoint["channel_versions"] = {"messages": "1"}
    return checkpoint


def _config(session="session", scope=SCOPE, namespace=""):
    return {
        "configurable": {"thread_id": session, "checkpoint_ns": namespace},
        "metadata": scope,
    }


async def _save(saver, session="session", scope=SCOPE, namespace=""):
    checkpoint = _checkpoint()
    return await saver.aput(
        _config(session, scope, namespace), checkpoint, {}, checkpoint["channel_versions"]
    )


async def test_backend_delete_failure_can_retry_after_archive_reopens(tmp_path, monkeypatch):
    backend = InMemorySaver()
    path = str(tmp_path / "archive.sqlite")
    async with open_archive(path) as archive:
        saver = ConversationSaver(backend, archive=archive)
        owned = await _save(saver)
        child = await _save(saver, namespace="worker")
        other = await _save(saver, "other", OTHER)
        deletion = backend.adelete_thread

        async def fail_delete(_thread):
            msg = "backend unavailable"
            raise OSError(msg)

        monkeypatch.setattr(backend, "adelete_thread", fail_delete)
        with pytest.raises(OSError, match="backend unavailable"):
            await saver.clear_history(SCOPE)
        assert await archive.sessions(SCOPE) == ["session"]
        assert await archive.entries(SCOPE)
        assert await saver.aget(owned)
    monkeypatch.setattr(backend, "adelete_thread", deletion)
    async with open_archive(path) as archive:
        saver = ConversationSaver(backend, archive=archive)
        await saver.clear_history(SCOPE)
        await saver.clear_history(SCOPE)
        assert await saver.aget(owned) is None
        assert await saver.aget(child) is None
        assert await archive.sessions(SCOPE) == []
        assert await archive.entries(SCOPE) == []
        assert await saver.aget(other)
        assert await archive.entries(OTHER)


async def test_scope_reassignment_rejected_before_checkpoint_mutation(tmp_path):
    async with open_archive(str(tmp_path / "archive.sqlite")) as archive:
        saver = ConversationSaver(InMemorySaver(), archive=archive)
        original = await _save(saver)
        with pytest.raises(ValueError, match="another scope"):
            await _save(saver, scope=OTHER)
        checkpoints = [item async for item in saver.alist(_config())]
        assert len(checkpoints) == 1
        assert checkpoints[0].config == original
        assert await archive.entries(OTHER, session_id="session") == []
        assert len(await archive.entries(SCOPE)) == 1


async def test_failed_checkpoint_does_not_archive_uncommitted_messages(tmp_path, monkeypatch):
    backend = InMemorySaver()
    async with open_archive(str(tmp_path / "archive.sqlite")) as archive:
        saver = ConversationSaver(backend, archive=archive)
        put = backend.aput

        async def fail_put(*_args: object):
            msg = "backend unavailable"
            raise OSError(msg)

        monkeypatch.setattr(backend, "aput", fail_put)
        with pytest.raises(OSError, match="backend unavailable"):
            await _save(saver)
        assert await archive.entries(SCOPE) == []
        assert await backend.aget(_config()) is None
        monkeypatch.setattr(backend, "aput", put)
        await _save(saver)
        assert len(await archive.entries(SCOPE)) == 1


@pytest.mark.parametrize("backend", [InMemorySaver, AsyncSqliteSaver])
async def test_archive_failure_retries_exact_checkpoint_after_reopen(
    tmp_path, monkeypatch, backend
):
    async with aiosqlite.connect(str(tmp_path / "checkpoints.sqlite")) as connection:
        backend = backend(connection) if backend is AsyncSqliteSaver else backend()
        path = str(tmp_path / "archive.sqlite")
        checkpoint = _checkpoint()
        async with open_archive(path) as archive:
            saver = ConversationSaver(backend, archive=archive)

            async def fail_message(*_args: object):
                msg = "archive unavailable"
                raise OSError(msg)

            monkeypatch.setattr(archive, "_append_chunk", fail_message)
            with pytest.raises(OSError, match="archive unavailable"):
                await saver.aput(_config(), checkpoint, {}, checkpoint["channel_versions"])
            assert await backend.aget(_config())
            assert await archive.entries(SCOPE) == []
        async with open_archive(path) as archive:
            saver = ConversationSaver(backend, archive=archive)
            for _ in range(2):
                await saver.aput(_config(), checkpoint, {}, checkpoint["channel_versions"])
            assert len(await archive.entries(SCOPE)) == 1
            assert len([item async for item in saver.alist(_config())]) == 1


async def test_unscoped_and_nested_writes_do_not_enter_archive(tmp_path):
    async with open_archive(str(tmp_path / "archive.sqlite")) as archive:
        saver = ConversationSaver(InMemorySaver(), archive=archive)
        await _save(saver, "cron", {})
        await _save(saver, "nested", namespace="worker")
        assert await archive.entries(SCOPE) == []
        assert await archive.sessions(SCOPE) == []
        assert await saver.aget(_config("cron"))
        assert await saver.aget(_config("nested", namespace="worker"))


@pytest.mark.parametrize("pause_at", ["checkpoint", "archive"])
@pytest.mark.parametrize("reset", [False, True])
async def test_cancelled_write_finishes_archiving_before_return_or_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause_at: str, *, reset: bool
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()
    observed: list[ArchiveEntry] = []
    async with (
        AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as backend,
        open_archive(str(tmp_path / "archive.sqlite")) as archive,
    ):
        saver = ConversationSaver(backend, archive=archive)
        put, append, delete = backend.aput, archive.append, backend.adelete_thread

        async def paused_put(
            config: RunnableConfig,
            checkpoint: Checkpoint,
            metadata: CheckpointMetadata,
            new_versions: ChannelVersions,
        ) -> RunnableConfig:
            result = await put(config, checkpoint, metadata, new_versions)
            if pause_at == "checkpoint":
                entered.set()
                await release.wait()
            return result

        async def paused_append(
            scope: ArchiveScope, session: str, timestamp: str, messages: Sequence[BaseMessage]
        ) -> None:
            if messages and pause_at == "archive":
                entered.set()
                await release.wait()
            await append(scope, session, timestamp, messages)

        async def observe_delete(thread: str) -> None:
            observed.extend(await archive.entries(SCOPE))
            await delete(thread)

        monkeypatch.setattr(backend, "aput", paused_put)
        monkeypatch.setattr(archive, "append", paused_append)
        monkeypatch.setattr(backend, "adelete_thread", observe_delete)
        write = asyncio.create_task(_save(saver))
        clearing = None
        try:
            await entered.wait()
            assert await backend.aget(_config())
            for _ in range(2):
                write.cancel()
                await asyncio.sleep(0)
                assert not write.done()
            if reset:
                clearing = asyncio.create_task(saver.clear_history(SCOPE))
                await asyncio.sleep(0)
                assert not clearing.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await write
            if clearing:
                await clearing
                assert [item["text"] for item in observed] == ["orchard"]
                assert await archive.entries(SCOPE) == []
                assert await backend.aget(_config()) is None
            else:
                assert [item["text"] for item in await archive.entries(SCOPE)] == ["orchard"]
        finally:
            release.set()
            await asyncio.gather(write, *([clearing] if clearing else []), return_exceptions=True)


async def test_idless_occurrences_survive_checkpoint_retries_and_reopening(tmp_path: Path) -> None:
    path = str(tmp_path / "archive.sqlite")
    backend = InMemorySaver()
    first, second = _checkpoint(), _checkpoint()
    messages = [
        HumanMessage("yes", id=None),
        HumanMessage("yes", id=None),
        HumanMessage("noted", id="stable"),
    ]
    first["channel_values"]["messages"] = messages
    second["channel_values"]["messages"] = messages
    for checkpoint in (first, first, second, second):
        async with open_archive(path) as archive:
            saver = ConversationSaver(backend, archive=archive)
            await saver.aput(_config(), checkpoint, {}, checkpoint["channel_versions"])
    async with open_archive(path) as archive:
        entries = await archive.entries(SCOPE, session_id="session")
        assert [item["text"] for item in entries] == ["yes", "yes", "noted", "yes", "yes"]
        assert len({item["message_id"] for item in entries}) == 5
        assert (await archive.conversations(SCOPE))[0]["message_count"] == 5
    assert [message.id for message in messages] == [None, None, "stable"]


@pytest.mark.parametrize("changed", [False, True])
async def test_snapshot_archiving_cost_depends_on_new_messages(*, changed: bool) -> None:
    metadata = CountingStore()
    archive = StoreConversationArchive(metadata, namespace=("checkpoint-cost",))
    saver = ConversationSaver(InMemorySaver(), archive=archive)
    first = _checkpoint()
    first["channel_values"]["messages"] = [
        HumanMessage(f"old-{index}", id=str(index)) for index in range(100)
    ]
    config = await saver.aput(_config(), first, {}, {"messages": "1"})
    config["metadata"] = SCOPE
    second = _checkpoint()
    second["channel_values"]["messages"] = list(first["channel_values"]["messages"])
    versions = {}
    if changed:
        added = HumanMessage("new", id="new")
        await saver.aput_writes(config, [("messages", [added])], "task")
        second["channel_values"]["messages"].append(added)
        second["channel_versions"]["messages"] = "2"
        versions = {"messages": "2"}
    metadata.reads = 0
    await saver.aput(config, second, {}, versions)
    assert metadata.reads < 30  # Independent of the 100 unchanged messages in the snapshot.
    entries = await archive.entries(SCOPE, session_id="session", query="new")
    assert [entry["text"] for entry in entries] == (["new"] if changed else [])


async def test_async_delta_steps_do_not_reread_parents(monkeypatch) -> None:
    archive = StoreConversationArchive(CountingStore(), namespace=("append-cache",))
    backend = InMemorySaver()
    read = AsyncMock(wraps=backend.aget_tuple)
    monkeypatch.setattr(backend, "aget_tuple", read)
    graph = StateGraph(DeepAgentState)
    graph.add_node("first", lambda _: {"messages": [HumanMessage("one", id="one")]})
    graph.add_node("second", lambda _: {"messages": [HumanMessage("two", id="two")]})
    graph.add_edge(START, "first").add_edge("first", "second").add_edge("second", END)
    agent = graph.compile(checkpointer=ConversationSaver(backend, archive=archive))
    await agent.ainvoke(
        {"messages": [HumanMessage("input", id="input")]}, _config(), durability="async"
    )
    read.assert_awaited_once()
    entries = await archive.entries(SCOPE, session_id="session")
    assert [entry["text"] for entry in entries] == ["input", "one", "two"]


async def test_snapshot_append_skips_read_but_earlier_edit_does_not(monkeypatch) -> None:
    archive = StoreConversationArchive(CountingStore(), namespace=("append-cache-edit",))
    backend = InMemorySaver()
    saver = ConversationSaver(backend, archive=archive)
    first, second, third = _checkpoint("before"), _checkpoint(), _checkpoint("after")
    tail = HumanMessage("tail", id="tail")
    second["channel_values"]["messages"] = [*first["channel_values"]["messages"], tail]
    third["channel_values"]["messages"].append(tail)
    await saver.aget_tuple(_config())
    config = await saver.aput(_config(), first, {}, {"messages": "1"})
    read = AsyncMock(wraps=backend.aget_tuple)
    monkeypatch.setattr(backend, "aget_tuple", read)
    config = await saver.aput({**config, "metadata": SCOPE}, second, {}, {"messages": "2"})
    read.assert_not_awaited()
    await saver.aput({**config, "metadata": SCOPE}, third, {}, {"messages": "3"})
    read.assert_awaited_once()
    entries = await archive.entries(SCOPE, session_id="session")
    assert [entry["text"] for entry in entries] == ["before", "tail", "after"]


async def test_snapshot_filter_preserves_edits_and_idless_occurrences() -> None:
    archive = StoreConversationArchive(CountingStore(), namespace=("snapshot-edits",))
    saver = ConversationSaver(InMemorySaver(), archive=archive)
    config = await saver.aput(_config(), _checkpoint("before"), {}, {"messages": "1"})
    config["metadata"] = SCOPE
    changed = HumanMessage("after", id="message")
    await saver.aput_writes(config, [("messages", [changed])], "task")
    checkpoint = _checkpoint()
    checkpoint["channel_values"]["messages"] = [changed, HumanMessage("yes"), HumanMessage("yes")]
    checkpoint["channel_versions"]["messages"] = "2"
    await saver.aput(config, checkpoint, {}, {"messages": "2"})
    entries = await archive.entries(SCOPE, session_id="session")
    assert [entry["text"] for entry in entries] == ["before", "after", "yes", "yes"]


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("backend", [InMemorySaver, AsyncSqliteSaver])
async def test_later_checkpoint_repairs_failed_parent_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend, *, changed: bool
) -> None:
    async with aiosqlite.connect(str(tmp_path / "checkpoints.sqlite")) as connection:
        saver_backend = backend(connection) if backend is AsyncSqliteSaver else backend()
        path = str(tmp_path / "archive.sqlite")
        async with open_archive(path) as archive:
            saver = ConversationSaver(saver_backend, archive=archive)

            async def fail_message(*_args: object) -> None:
                msg = "archive unavailable"
                raise OSError(msg)

            monkeypatch.setattr(archive, "_append_chunk", fail_message)
            with pytest.raises(OSError, match="archive unavailable"):
                await _save(saver)
            parent = await saver.aget_tuple(_config())
            assert parent is not None
            assert await archive.entries(SCOPE) == []
        async with open_archive(path) as archive:
            saver = ConversationSaver(saver_backend, archive=archive)
            config = {**parent.config, "metadata": SCOPE}
            checkpoint = _checkpoint()
            if changed:
                checkpoint["channel_values"]["messages"].append(HumanMessage("later", id="later"))
                checkpoint["channel_versions"]["messages"] = "2"
            await saver.aput(config, checkpoint, {}, {"messages": "2"} if changed else {})
            entries = await archive.entries(SCOPE, session_id="session")
            assert [entry["text"] for entry in entries] == (
                ["orchard", "later"] if changed else ["orchard"]
            )
