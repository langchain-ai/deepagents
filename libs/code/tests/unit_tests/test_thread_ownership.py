"""Cross-process thread ownership and stale-server fencing tests."""

import asyncio
import importlib.util
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from langgraph.checkpoint.base import empty_checkpoint

from deepagents_code.thread_ownership import (
    OWNER_KEY,
    ThreadLease,
    ThreadOwnershipError,
    ensure_owned,
    owned_saver_class,
    release_all,
    try_acquire,
    writer_guard,
)

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import AsyncMock

    from filelock import FileLock
    from langchain_core.runnables import RunnableConfig

    from deepagents_code.app import DeepAgentsApp

_CLIENT = """
import sys
from pathlib import Path
from deepagents_code.thread_ownership import try_acquire
lease = try_acquire(sys.argv[2], db_path=Path(sys.argv[1]))
print(lease.token if lease else "busy", flush=True)
if lease:
    sys.stdin.readline()
    lease.release()
"""


# Owns a thread like `_CLIENT`, then rotates its token on request. Prints
# "waiting" each time the rotation finds the writer gate busy.
_ROTATING_CLIENT = """
import asyncio
import sys
from pathlib import Path
from deepagents_code.thread_ownership import try_acquire


async def main():
    lease = try_acquire(sys.argv[2], db_path=Path(sys.argv[1]))
    print(lease.token, flush=True)
    sleep = asyncio.sleep

    async def report(delay, *args, **kwargs):
        if delay:
            print("waiting", flush=True)
        return await sleep(delay, *args, **kwargs)

    asyncio.sleep = report
    await asyncio.to_thread(sys.stdin.readline)
    await lease.rotate()
    print(lease.token, flush=True)
    await asyncio.to_thread(sys.stdin.readline)


asyncio.run(main())
"""


def _client(db_path, thread_id, script: str = _CLIENT) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", script, str(db_path), thread_id],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _stop(process) -> None:
    process.kill()
    process.communicate(timeout=10)


def _takeover(lease: ThreadLease, db_path) -> bool:
    """Release `lease`, then report whether a new client can reserve its thread.

    A new reservation needs the writer gate, so it fails while a writer holds it.
    """
    lease.release()
    successor = try_acquire(lease.thread_id, db_path=db_path)
    if successor is None:
        return False
    successor.release()
    return True


async def _queued(writer) -> asyncio.Task[None]:
    """Start `writer` and let it run until it waits for the busy gate."""
    task = asyncio.create_task(writer)
    await asyncio.sleep(0)
    return task


@pytest.fixture
def shared_gate(monkeypatch) -> None:
    """Let queued writers share the gate for a whole test, whatever the load."""
    from deepagents_code import thread_ownership

    monkeypatch.setattr(thread_ownership, "_GATE_HOLD_SECONDS", 60)


@pytest.fixture
def taken_locks(monkeypatch) -> list[FileLock]:
    """Record each file lock that the ownership code takes, and keep it alive.

    A file lock releases itself when it is collected. That would hide a gate
    that a writer did not release.
    """
    from deepagents_code import thread_ownership

    acquire = thread_ownership._acquire
    locks: list[FileLock] = []

    def record(lock) -> None:
        acquire(lock)
        locks.append(lock)

    monkeypatch.setattr(thread_ownership, "_acquire", record)
    return locks


def test_reservations_exclude_other_processes_and_allow_distinct_threads(tmp_path):
    db_path = tmp_path / "sessions.db"
    lease = try_acquire("one", db_path=db_path)
    assert lease is not None
    process = _client(db_path, "one")
    try:
        output, error = process.communicate(timeout=10)
        assert process.returncode == 0, error
        assert output.strip() == "busy"
        other = try_acquire("two", db_path=db_path)
        assert other is not None
        other.release()
    finally:
        lease.release()
        if process.poll() is None:
            _stop(process)
    replacement = try_acquire("one", db_path=db_path)
    assert replacement is not None
    replacement.release()


async def test_client_crash_fences_orphaned_server(tmp_path):
    db_path = tmp_path / "sessions.db"
    process = _client(db_path, "thread")
    try:
        assert process.stdout is not None
        token = await asyncio.to_thread(process.stdout.readline)
        token = token.strip()
        assert token
        assert token != "busy"
        async with writer_guard("thread", db_path=db_path, token=token):
            assert try_acquire("thread", db_path=db_path) is None
        _stop(process)
        with pytest.raises(ThreadOwnershipError, match="client exited"):
            async with writer_guard("thread", db_path=db_path, token=token):
                pytest.fail("An orphan server must not write after client death")
        successor = try_acquire("thread", db_path=db_path)
        assert successor is not None
        try:
            with pytest.raises(ThreadOwnershipError, match="ownership changed"):
                async with writer_guard("thread", db_path=db_path, token=token):
                    pytest.fail("An old writer must not write after takeover")
            async with writer_guard("thread", db_path=db_path, token=successor.token):
                pass
        finally:
            successor.release()
    finally:
        if process.poll() is None:
            _stop(process)


async def test_inflight_writer_blocks_takeover_after_client_release(tmp_path):
    db_path = tmp_path / "sessions.db"
    lease = try_acquire("thread", db_path=db_path)
    assert lease is not None
    async with writer_guard("thread", db_path=db_path, token=lease.token):
        lease.release()
        assert try_acquire("thread", db_path=db_path) is None
    replacement = try_acquire("thread", db_path=db_path)
    assert replacement is not None
    replacement.release()


async def test_saver_fences_checkpoints_writes_and_deletion(tmp_path, monkeypatch):
    from deepagents_code import sessions

    db_path = tmp_path / "sessions.db"
    monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
    lease = try_acquire("thread", db_path=db_path)
    assert lease is not None
    config: RunnableConfig = {
        "configurable": {
            "thread_id": "thread",
            "checkpoint_ns": "",
            OWNER_KEY: lease.token,
        }
    }
    checkpoint = empty_checkpoint()
    try:
        async with sessions.get_checkpointer() as saver:
            with pytest.raises(ThreadOwnershipError):
                await saver.aput(
                    {"configurable": {"thread_id": "thread", "checkpoint_ns": ""}},
                    checkpoint,
                    {},
                    {},
                )
            saved = await saver.aput(config, checkpoint, {}, {})
            await saver.aput_writes(saved, [("result", "first")], "task")
            with pytest.raises(ThreadOwnershipError, match="open elsewhere"):
                await saver.adelete_thread("thread")
            lease.release()
            with pytest.raises(ThreadOwnershipError):
                await saver.aput(config, empty_checkpoint(), {}, {})
            with pytest.raises(ThreadOwnershipError):
                await saver.aput_writes(saved, [("result", "stale")], "task")
            result = await saver.aget_tuple(saved)
            assert result is not None
            assert result.checkpoint["id"] == checkpoint["id"]
            assert result.pending_writes == [("task", "result", "first")]
            await saver.adelete_thread("thread")
            assert await saver.aget_tuple(saved) is None
            successor = try_acquire("thread", db_path=db_path)
            assert successor is not None
            successor.release()
    finally:
        lease.release()


async def test_cancelled_delete_acquisition_releases_reservation(tmp_path, monkeypatch):
    import threading

    from deepagents_code import thread_ownership

    db_path = tmp_path / "sessions.db"
    acquired = threading.Event()
    finish = threading.Event()
    acquire = thread_ownership.try_acquire

    def delayed(thread_id, *, db_path) -> ThreadLease | None:
        lease = acquire(thread_id, db_path=db_path)
        acquired.set()
        assert finish.wait(timeout=5)
        return lease

    monkeypatch.setattr(thread_ownership, "try_acquire", delayed)
    async with owned_saver_class(db_path=db_path).from_conn_string(
        str(db_path)
    ) as saver:
        task = asyncio.create_task(saver.adelete_thread("thread"))
        try:
            assert await asyncio.to_thread(acquired.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            successor = acquire("thread", db_path=db_path)
            assert successor is not None
            successor.release()
        finally:
            finish.set()
            await asyncio.gather(task, return_exceptions=True)


async def test_cancelled_delete_holds_reservation_until_database_finishes(
    tmp_path, monkeypatch
):
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db_path = tmp_path / "sessions.db"
    entered = asyncio.Event()
    finish = asyncio.Event()
    delete = AsyncSqliteSaver.adelete_thread

    async def delayed(self, thread_id) -> None:
        entered.set()
        await finish.wait()
        await delete(self, thread_id)

    monkeypatch.setattr(AsyncSqliteSaver, "adelete_thread", delayed)
    async with owned_saver_class(db_path=db_path).from_conn_string(
        str(db_path)
    ) as saver:
        await saver.setup()
        task = asyncio.create_task(saver.adelete_thread("thread"))
        try:
            await entered.wait()
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert try_acquire("thread", db_path=db_path) is None
            finish.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            successor = try_acquire("thread", db_path=db_path)
            assert successor is not None
            successor.release()
        finally:
            finish.set()
            await asyncio.gather(task, return_exceptions=True)


async def test_generated_server_checkpointer_enforces_ownership(tmp_path, monkeypatch):
    from deepagents_code import sessions
    from deepagents_code.client.launch.server_manager import _write_checkpointer

    db_path = tmp_path / "sessions.db"
    monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
    monkeypatch.setenv("DEEPAGENTS_CODE_SERVER_DB_PATH", "")
    monkeypatch.setenv("REDIS_URI", "fake")
    _write_checkpointer(tmp_path)
    spec = importlib.util.spec_from_file_location(
        "ownership_checkpointer", tmp_path / "checkpointer.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config: RunnableConfig = {
        "configurable": {"thread_id": "thread", "checkpoint_ns": ""}
    }
    async with module.create_checkpointer() as saver:
        with pytest.raises(ThreadOwnershipError):
            await saver.aput(config, empty_checkpoint(), {}, {})
        lease = try_acquire("thread", db_path=db_path)
        assert lease is not None
        try:
            config["configurable"][OWNER_KEY] = lease.token
            saved = await saver.aput(config, empty_checkpoint(), {}, {})
            assert await saver.aget_tuple(saved) is not None
        finally:
            lease.release()


async def test_local_remote_agent_propagates_tokens_without_claiming_reads(
    tmp_path, monkeypatch
):
    from unittest.mock import AsyncMock, MagicMock

    from deepagents_code import sessions
    from deepagents_code.client.remote_client import RemoteAgent

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    agent = RemoteAgent("http://localhost")
    graph = MagicMock()
    graph.aget_state = AsyncMock(return_value=None)
    graph.aupdate_state = AsyncMock()
    agent._graph = graph
    config = {"configurable": {"thread_id": "thread"}}
    await agent.aget_state(config)
    lease = try_acquire("thread")
    assert lease is not None
    try:
        await agent.aupdate_state(config, {"messages": []})
        prepared = graph.aupdate_state.call_args.args[0]
        assert prepared["configurable"][OWNER_KEY] == lease.token
        assert graph.aupdate_state.call_args.kwargs["headers"][OWNER_KEY] == lease.token
        assert OWNER_KEY not in config["configurable"]
        lease.release()
        with pytest.raises(ThreadOwnershipError, match="reservation changed"):
            await agent.aupdate_state(config, {})
        successor = ensure_owned("thread")
        try:
            with pytest.raises(ThreadOwnershipError, match="reservation changed"):
                await agent.aupdate_state(config, {})
            agent.bind_thread_ownership("thread")
            await agent.aupdate_state(config, {})
            assert (
                graph.aupdate_state.call_args.kwargs["headers"][OWNER_KEY]
                == successor.token
            )
            with pytest.raises(ThreadOwnershipError, match="reservation changed"):
                await agent.aupdate_state(prepared, {})
        finally:
            successor.release()
    finally:
        release_all()


async def test_rotation_waits_for_inflight_write_without_releasing_reservation(
    tmp_path,
):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    old_token = lease.token
    try:
        async with writer_guard("thread", db_path=db_path, token=old_token):
            rotation = asyncio.create_task(lease.rotate())
            await asyncio.sleep(0)
            assert not rotation.done()
            assert try_acquire("thread", db_path=db_path) is None
        await asyncio.wait_for(rotation, timeout=2)
        assert lease.token != old_token
        assert try_acquire("thread", db_path=db_path) is None
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            async with writer_guard("thread", db_path=db_path, token=old_token):
                pytest.fail("Old writer survived rotation")
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pass
    finally:
        lease.release()


async def test_concurrent_local_writers_queue_without_polling(tmp_path, monkeypatch):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    sleep = asyncio.sleep
    polls: list[float] = []

    async def spy(delay: float, *args: object, **kwargs: object) -> object:
        if delay:
            polls.append(delay)
        return await sleep(delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", spy)
    active = 0
    peak = 0

    async def write() -> None:
        nonlocal active, peak
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            active += 1
            peak = max(peak, active)
            # Yield to the other writers while the gate is held.
            await asyncio.to_thread(lambda: None)
            active -= 1

    try:
        await asyncio.wait_for(asyncio.gather(*(write() for _ in range(8))), 10)
    finally:
        lease.release()
    assert peak == 1
    assert polls == []


async def test_cancellation_during_lock_acquisition_releases_acquired_gate(
    tmp_path, monkeypatch
):
    import threading

    from deepagents_code import thread_ownership

    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    acquired = threading.Event()
    finish = threading.Event()
    acquire = thread_ownership._acquire

    def delayed(lock) -> None:
        acquire(lock)
        if str(lock.lock_file).endswith(".writer"):
            acquired.set()
            assert finish.wait(timeout=5)

    async def write() -> None:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pytest.fail("Cancelled acquisition must not enter the mutation")

    monkeypatch.setattr(thread_ownership, "_acquire", delayed)
    task = asyncio.create_task(write())
    try:
        assert await asyncio.to_thread(acquired.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        monkeypatch.setattr(thread_ownership, "_acquire", acquire)
        lease.release()
        successor = try_acquire("thread", db_path=db_path)
        assert successor is not None
        successor.release()
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        lease.release()


@pytest.mark.usefixtures("shared_gate")
async def test_queued_writers_share_one_gate_entry(tmp_path, taken_locks):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    active = 0
    peak = 0

    async def write() -> None:
        nonlocal active, peak
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            active += 1
            peak = max(peak, active)
            # Yield to the other writers while the gate is held.
            await asyncio.to_thread(lambda: None)
            active -= 1

    try:
        # Resolve the owner path first, so that the next writers queue at once.
        await write()
        taken_locks.clear()
        await asyncio.wait_for(asyncio.gather(*(write() for _ in range(8))), 10)
        gates = [lock for lock in taken_locks if lock.lock_file.endswith(".writer")]
        assert len(gates) == 1
        assert peak == 1
        assert _takeover(lease, db_path)
    finally:
        lease.release()


@pytest.mark.usefixtures("taken_locks")
@pytest.mark.parametrize("expiry", ["during the first write", "after the handover"])
async def test_queued_writer_validates_again_after_hold_limit(
    tmp_path, monkeypatch, expiry
):
    from types import SimpleNamespace

    from deepagents_code import thread_ownership

    now = 0.0
    # Only the ownership module reads this clock. The event loop keeps its own.
    monkeypatch.setattr(
        thread_ownership, "time", SimpleNamespace(monotonic=lambda: now)
    )
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)

    async def late() -> None:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pytest.fail("A writer skipped the client check after the hold limit")

    try:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            queued = await _queued(late())
            lease.release()
            if expiry == "during the first write":
                now += thread_ownership._GATE_HOLD_SECONDS
        # The queued writer has the gate now, but it has not run yet.
        if expiry == "after the handover":
            now += thread_ownership._GATE_HOLD_SECONDS
        with pytest.raises(ThreadOwnershipError, match="released ownership"):
            await asyncio.wait_for(queued, 10)
        assert _takeover(lease, db_path)
    finally:
        lease.release()


@pytest.mark.usefixtures("shared_gate", "taken_locks")
async def test_queued_writer_with_stale_token_is_refused(tmp_path):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)

    async def stale() -> None:
        async with writer_guard("thread", db_path=db_path, token="stale"):
            pytest.fail("A stale writer used the gate of the current owner")

    try:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            queued = await _queued(stale())
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            await asyncio.wait_for(queued, 10)
        assert _takeover(lease, db_path)
    finally:
        lease.release()


@pytest.mark.usefixtures("shared_gate")
async def test_rotation_queued_before_writer_fences_that_writer(tmp_path):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    old_token = lease.token

    async def late() -> None:
        async with writer_guard("thread", db_path=db_path, token=old_token):
            pytest.fail("Old writer survived rotation")

    try:
        async with writer_guard("thread", db_path=db_path, token=old_token):
            rotation = await _queued(lease.rotate())
            queued = await _queued(late())
        await asyncio.wait_for(rotation, 10)
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            await asyncio.wait_for(queued, 10)
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pass
    finally:
        lease.release()


@pytest.mark.usefixtures("shared_gate", "taken_locks")
@pytest.mark.parametrize("failure", ["error", "cancellation"])
async def test_failed_writer_passes_gate_to_queued_writer(tmp_path, failure):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    inside = asyncio.Event()
    fail = asyncio.Event()
    wrote = False

    async def failing() -> None:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            inside.set()
            await fail.wait()
            msg = "The database write failed."
            raise RuntimeError(msg)

    async def write() -> None:
        nonlocal wrote
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            wrote = True

    first = asyncio.create_task(failing())
    try:
        await asyncio.wait_for(inside.wait(), 10)
        queued = await _queued(write())
        if failure == "error":
            fail.set()
        else:
            first.cancel()
        expected = RuntimeError if failure == "error" else asyncio.CancelledError
        with pytest.raises(expected):
            await asyncio.wait_for(first, 10)
        await asyncio.wait_for(queued, 10)
        assert wrote
        assert _takeover(lease, db_path)
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        lease.release()


@pytest.mark.usefixtures("shared_gate", "taken_locks")
@pytest.mark.parametrize("moment", ["while it waits", "during the handover"])
async def test_cancelled_queued_writer_releases_gate(tmp_path, moment):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)

    async def cancelled() -> None:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pytest.fail("A cancelled writer must not enter the mutation")

    try:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            queued = await _queued(cancelled())
            if moment == "while it waits":
                queued.cancel()
                await asyncio.gather(queued, return_exceptions=True)
        # Otherwise the queued writer has the gate now, but it has not run yet.
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(queued, 10)
        assert _takeover(lease, db_path)
    finally:
        lease.release()


async def test_cancelled_wait_for_busy_gate_does_not_block_later_writers(
    tmp_path, monkeypatch, taken_locks
):
    db_path = tmp_path / "sessions.db"
    lease = ensure_owned("thread", db_path=db_path)
    sleep = asyncio.sleep
    polled = asyncio.Event()

    async def spy(delay: float, *args: object, **kwargs: object) -> object:
        if delay:
            polled.set()
        return await sleep(delay, *args, **kwargs)

    async def write() -> None:
        async with writer_guard("thread", db_path=db_path, token=lease.token):
            pass

    try:
        await write()
        # Hold the gate as a different process does.
        gate = next(lock for lock in taken_locks if lock.lock_file.endswith(".writer"))
        gate.acquire()
        try:
            monkeypatch.setattr(asyncio, "sleep", spy)
            waiter = asyncio.create_task(write())
            await asyncio.wait_for(polled.wait(), 10)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiter, 10)
        finally:
            gate.release()
        await asyncio.wait_for(write(), 10)
    finally:
        lease.release()


async def test_waiting_process_takes_gate_before_queued_writer(tmp_path, monkeypatch):
    from deepagents_code import thread_ownership

    # Each writer enters the gate for itself, as writers do after the hold limit.
    monkeypatch.setattr(thread_ownership, "_GATE_HOLD_SECONDS", 0)
    db_path = tmp_path / "sessions.db"
    process = _client(db_path, "thread", _ROTATING_CLIENT)
    try:
        assert process.stdin is not None
        assert process.stdout is not None
        token = (await asyncio.to_thread(process.stdout.readline)).strip()
        assert token

        async def late() -> None:
            async with writer_guard("thread", db_path=db_path, token=token):
                pytest.fail("A queued writer overtook the waiting process")

        async with writer_guard("thread", db_path=db_path, token=token):
            queued = await _queued(late())
            process.stdin.write("rotate\n")
            process.stdin.flush()
            waiting = await asyncio.to_thread(process.stdout.readline)
            assert waiting.strip() == "waiting"
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            await asyncio.wait_for(queued, 10)
    finally:
        _stop(process)


@pytest.mark.parametrize("loss", ["rotation", "client exit"])
async def test_ownership_loss_stops_continuous_handover(tmp_path, loss):
    db_path = tmp_path / "sessions.db"
    process = _client(db_path, "thread", _ROTATING_CLIENT)
    writers: list[asyncio.Task[None]] = []
    busy = asyncio.Event()
    writes = 0
    try:
        assert process.stdin is not None
        assert process.stdout is not None
        token = (await asyncio.to_thread(process.stdout.readline)).strip()
        assert token

        async def write_until_refused() -> None:
            nonlocal writes
            while True:
                async with writer_guard("thread", db_path=db_path, token=token):
                    writes += 1
                    if writes == 20:
                        busy.set()
                    await asyncio.sleep(0)

        # Each writer queues again at once, so a writer always waits.
        writers = [asyncio.create_task(write_until_refused()) for _ in range(4)]
        await asyncio.wait_for(busy.wait(), 10)
        if loss == "rotation":
            process.stdin.write("rotate\n")
            process.stdin.flush()
        else:
            await asyncio.to_thread(_stop, process)
        results = await asyncio.wait_for(
            asyncio.gather(*writers, return_exceptions=True), 10
        )
        expected = "ownership changed" if loss == "rotation" else "client exited"
        assert [type(result) for result in results] == [ThreadOwnershipError] * 4
        assert all(expected in str(result) for result in results)
    finally:
        for writer in writers:
            writer.cancel()
        await asyncio.gather(*writers, return_exceptions=True)
        if process.poll() is None:
            _stop(process)


async def test_failed_server_restart_still_fences_old_writer(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from deepagents_code import sessions
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.remote_client import RemoteAgent

    db_path = tmp_path / "sessions.db"
    monkeypatch.setattr(sessions, "get_db_path", lambda: db_path)
    app = DeepAgentsApp(thread_id="thread", server_kwargs={})
    app._reserve_thread("thread")
    old_client = RemoteAgent("http://localhost", local_ownership=True)
    config = {"configurable": {"thread_id": "thread"}}
    token = old_client._prepare_mutation(config)["configurable"][OWNER_KEY]
    app._agent = old_client
    app._server_proc = MagicMock()
    monkeypatch.setattr(app, "_sync_status_connection", MagicMock())
    monkeypatch.setattr(app, "post_message", MagicMock())
    monkeypatch.setattr(
        app,
        "_restart_server_process",
        AsyncMock(side_effect=RuntimeError("stop failed")),
    )
    try:
        result = await app._respawn_server(
            log_message="restart failed",
            mcp_failure_log="mcp failed",
            mcp_failure_toast="mcp failed",
        )
        assert not result.restarted
        assert try_acquire("thread") is None
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            async with writer_guard("thread", db_path=db_path, token=token):
                pytest.fail("Orphaned old writer survived failed restart")
        with pytest.raises(ThreadOwnershipError, match="reservation changed"):
            old_client._prepare_mutation(config)
    finally:
        release_all()


def _app_with_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: object
) -> tuple[DeepAgentsApp, AsyncMock, str]:
    """Build an app whose server restart fails after the ownership rotation.

    Returns:
        The app, the restart double, and the ownership token of the old server.
    """
    from unittest.mock import AsyncMock, MagicMock

    from deepagents_code import sessions
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.remote_client import RemoteAgent

    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    app = DeepAgentsApp(thread_id="thread", server_kwargs={})
    app._reserve_thread("thread")
    old_client = RemoteAgent("http://localhost", local_ownership=True)
    config = {"configurable": {"thread_id": "thread"}}
    token = old_client._prepare_mutation(config)["configurable"][OWNER_KEY]
    app._agent = old_client
    app._server_proc = MagicMock()
    restart = AsyncMock(side_effect=RuntimeError("stop failed"))
    monkeypatch.setattr(app, "_agent_worker", turn)
    monkeypatch.setattr(app, "_sync_status_connection", MagicMock())
    monkeypatch.setattr(app, "post_message", MagicMock())
    monkeypatch.setattr(app, "_restart_server_process", restart)
    return app, restart, token


async def _respawn(app: DeepAgentsApp) -> None:
    await app._respawn_server(
        log_message="restart failed",
        mcp_failure_log="mcp failed",
        mcp_failure_toast="mcp failed",
    )


async def test_cancelled_turn_stores_its_state_before_restart_fences_the_server(
    tmp_path, monkeypatch
):
    """A server restart during a turn must not refuse the last write of the turn.

    A run stores its state when it ends. The cleanup of the cancelled turn ends
    the run, so the fence must come after that cleanup.
    """
    db_path = tmp_path / "sessions.db"
    stored: list[str] = []

    class _CancelledTurn:
        """Worker double whose cleanup writes with the token of the old server."""

        is_cancelled = True

        async def wait(self) -> None:
            await asyncio.sleep(0)
            async with writer_guard("thread", db_path=db_path, token=token):
                stored.append("state of the cancelled turn")

    app, _restart, token = _app_with_turn(tmp_path, monkeypatch, _CancelledTurn())
    try:
        await _respawn(app)

        assert stored == ["state of the cancelled turn"]
        with pytest.raises(ThreadOwnershipError, match="ownership changed"):
            async with writer_guard("thread", db_path=db_path, token=token):
                pytest.fail("The old server can write after the restart")
    finally:
        release_all()


async def test_turn_that_does_not_end_cannot_block_a_restart(tmp_path, monkeypatch):
    """`/restart` exists for a stuck turn, so the wait for the turn has a limit."""
    released = asyncio.Event()

    class _StuckTurn:
        is_cancelled = True

        async def wait(self) -> None:
            await released.wait()

    app, restart, _token = _app_with_turn(tmp_path, monkeypatch, _StuckTurn())
    monkeypatch.setattr("deepagents_code.app._CANCELLED_TURN_WAIT_SECONDS", 0.01)
    try:
        async with asyncio.timeout(5) as guard:
            await _respawn(app)

        assert not guard.expired()
        restart.assert_awaited_once()
    finally:
        released.set()
        await asyncio.sleep(0)
        release_all()
