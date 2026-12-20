"""Tests for the heap freezing that keeps garbage collections short."""

from __future__ import annotations

import gc
import subprocess
import sys
import weakref
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_code._turn_heap import TurnHeap
from deepagents_code.app import DeepAgentsApp

if TYPE_CHECKING:
    from collections.abc import Iterator

_EXECUTE_TASK = "deepagents_code.tui.textual_adapter.execute_task_textual"

_LONG_SESSION = """
import gc
import weakref

from deepagents_code._turn_heap import _FULL_COLLECTION_TURNS, TurnHeap


class Row:
    def __init__(self):
        self.ring = [self]


gc.disable()
heap = TurnHeap()
kept = []
alive = weakref.WeakSet()
most_alive = 0
for _ in range(20 * _FULL_COLLECTION_TURNS):
    heap.turn_started()
    row = Row()
    kept.append(row)
    alive.add(row)
    del row
    heap.turn_ended()
    heap.settle()
    # The session drops its oldest row. That row is frozen, so it is garbage
    # that the collection after a turn cannot free.
    del kept[:-3]
    most_alive = max(most_alive, len(alive))
assert most_alive <= 3 + _FULL_COLLECTION_TURNS, most_alive
"""


class _Cycle:
    """An object in a reference cycle, so only the collector can free it."""

    def __init__(self) -> None:
        self.ring = [self]


@pytest.fixture(autouse=True)
def _no_automatic_collection() -> Iterator[None]:
    """Let only the code under test start a collection."""
    was_enabled = gc.isenabled()
    gc.disable()
    yield
    if was_enabled:
        gc.enable()


def _is_scanned(obj: object) -> bool:
    """Return whether a collection scans `obj`. It does not scan frozen objects."""
    return any(candidate is obj for candidate in gc.get_objects())


class TestTurnHeap:
    """Tests for `TurnHeap` against the real collector."""

    def test_startup_end_takes_the_startup_heap_out_of_collections(self) -> None:
        """A collection before the first turn skips what startup built."""
        built_at_startup = _Cycle()
        heap = TurnHeap()

        heap.startup_ended()
        created_later = _Cycle()

        assert not _is_scanned(built_at_startup)
        assert _is_scanned(created_later)

    def test_only_the_first_startup_end_freezes(self) -> None:
        """A server restart must not freeze garbage that no turn has collected."""
        heap = TurnHeap()
        heap.startup_ended()
        garbage = weakref.ref(_Cycle())

        heap.startup_ended()
        gc.collect()

        assert garbage() is None

    def test_turn_start_takes_existing_objects_out_of_collections(self) -> None:
        """A collection during a turn scans only what the turn creates."""
        existing = _Cycle()
        heap = TurnHeap()

        heap.turn_started()
        created_in_turn = _Cycle()

        assert not _is_scanned(existing)
        assert _is_scanned(created_in_turn)

    def test_settle_frees_turn_garbage_and_freezes_survivors(self) -> None:
        """The next turn starts with no garbage and no unfrozen survivors."""
        heap = TurnHeap()
        heap.turn_started()
        garbage = weakref.ref(_Cycle())
        survivor = _Cycle()
        heap.turn_ended()

        heap.settle()

        assert garbage() is None
        assert not _is_scanned(survivor)

    def test_turn_that_starts_before_settle_keeps_garbage_collectable(self) -> None:
        """A queued turn can start before the last turn is settled.

        A freeze at that point would keep the garbage of the last turn in
        memory, because the collector never frees a frozen object.
        """
        heap = TurnHeap()
        heap.turn_started()
        garbage = weakref.ref(_Cycle())
        heap.turn_ended()

        heap.turn_started()
        heap.settle()

        assert garbage() is None

    def test_settle_without_a_finished_turn_does_not_collect(self) -> None:
        """A repeated call cannot stop the UI thread in the middle of a turn."""
        heap = TurnHeap()
        heap.turn_started()
        garbage = weakref.ref(_Cycle())

        heap.settle()

        assert garbage() is not None

    def test_frozen_garbage_stays_bounded_in_a_long_session(self) -> None:
        """Objects that die after they are frozen do not accumulate over 200 turns.

        Runs in a child process. The collection that scans the frozen heap would
        otherwise scan everything that earlier tests left in this process, and
        run its finalizers.
        """
        result = subprocess.run(
            [sys.executable, "-c", _LONG_SESSION],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert result.returncode == 0, result.stderr


class TestApp:
    """Tests that `DeepAgentsApp` applies `TurnHeap` to startup and to each turn."""

    async def test_server_ready_freezes_the_startup_heap(self) -> None:
        """A collection while the user types the first message skips startup."""
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            built_at_startup = _Cycle()

            app.post_message(
                app.ServerReady(agent=MagicMock(), server_proc=None, mcp_server_info=[])
            )
            await pilot.pause()

            assert not _is_scanned(built_at_startup)

    async def test_reply_streams_with_the_existing_heap_frozen(self) -> None:
        """Collections during a reply skip what the session held before it."""
        scanned: list[bool] = []
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            held_before_turn = _Cycle()

            def reply(**_: object) -> None:
                scanned.append(_is_scanned(held_before_turn))

            with patch(_EXECUTE_TASK, new_callable=AsyncMock, side_effect=reply):
                await app._run_agent_task("hello")

        assert scanned == [False]

    async def test_turn_garbage_is_collected_after_the_next_refresh(self) -> None:
        """The collection does not delay the frame that shows the finished turn."""
        garbage: list[weakref.ref[_Cycle]] = []

        def reply(**_: object) -> None:
            garbage.append(weakref.ref(_Cycle()))

        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            with patch(_EXECUTE_TASK, new_callable=AsyncMock, side_effect=reply):
                await app._run_agent_task("hello")
            alive_at_turn_end = garbage[0]() is not None
            await app.wait_for_refresh()

        assert alive_at_turn_end
        assert garbage[0]() is None

    async def test_back_to_back_turns_free_the_garbage_of_both(self) -> None:
        """A turn that starts before the refresh does not keep garbage in memory."""
        garbage: list[weakref.ref[_Cycle]] = []

        def reply(**_: object) -> None:
            garbage.append(weakref.ref(_Cycle()))

        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            with patch(_EXECUTE_TASK, new_callable=AsyncMock, side_effect=reply):
                await app._run_agent_task("first")
                await app._run_agent_task("second")
            await app.wait_for_refresh()

        assert [reference() for reference in garbage] == [None, None]

    async def test_no_collection_while_the_app_quits(self) -> None:
        """A collection during shutdown would only delay the exit."""
        garbage: list[weakref.ref[_Cycle]] = []

        def reply(**_: object) -> None:
            garbage.append(weakref.ref(_Cycle()))

        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            with patch(_EXECUTE_TASK, new_callable=AsyncMock, side_effect=reply):
                await app._run_agent_task("hello")
            app._exiting = True
            await app.wait_for_refresh()

            assert garbage[0]() is not None
