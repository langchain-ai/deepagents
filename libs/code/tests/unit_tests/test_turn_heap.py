"""Tests for the heap freezing that keeps garbage collections short."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
import weakref
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from textual.events import Paste
from textual.screen import ModalScreen

from deepagents_code import _turn_heap
from deepagents_code._turn_heap import TurnHeap
from deepagents_code.app import DeepAgentsApp

if TYPE_CHECKING:
    from collections.abc import Iterator

_EXECUTE_TASK = "deepagents_code.tui.textual_adapter.execute_task_textual"

_CHILD_PREAMBLE = """
import gc
import weakref

from deepagents_code._turn_heap import (
    _FORCED_FULL_COLLECTION_TURNS,
    _FULL_COLLECTION_TURNS,
    TurnHeap,
)


class Row:
    def __init__(self):
        self.ring = [self]


def turn(heap):
    heap.turn_started()
    heap.turn_ended()
    heap.settle()


def frozen_garbage(heap):
    # A row that survives its turn is frozen. Once the session drops it, it is
    # garbage that the collection after a turn cannot free.
    heap.turn_started()
    row = Row()
    heap.turn_ended()
    heap.settle()
    return weakref.ref(row)


def is_scanned(obj):
    return any(candidate is obj for candidate in gc.get_objects())


gc.disable()
heap = TurnHeap()
"""

_SETTLE_ON_A_DUE_TURN = """
garbage = frozen_garbage(heap)
for _ in range(_FULL_COLLECTION_TURNS):
    turn(heap)
assert heap.full_collection_due
assert garbage() is not None
"""

_WHOLE_HEAP_COLLECTION = """
garbage = frozen_garbage(heap)
survivor = Row()
for _ in range(_FULL_COLLECTION_TURNS):
    turn(heap)
heap.collect_whole_heap()
assert garbage() is None
assert not is_scanned(survivor)
assert not heap.full_collection_due
"""

_NO_IDLE_MOMENT = """
garbage = frozen_garbage(heap)
for _ in range(_FORCED_FULL_COLLECTION_TURNS - 2):
    turn(heap)
assert garbage() is not None
turn(heap)
assert garbage() is None
assert not heap.full_collection_due
"""

_WHOLE_HEAP_COLLECTION_BEFORE_SETTLE = """
heap.turn_started()
turn_garbage = weakref.ref(Row())
heap.turn_ended()
heap.collect_whole_heap()
assert turn_garbage() is None
created_later = weakref.ref(Row())
heap.settle()
assert created_later() is not None
"""

_LONG_SESSION = """
kept = []
alive = weakref.WeakSet()
most_alive = 0
for _ in range(20 * _FORCED_FULL_COLLECTION_TURNS):
    heap.turn_started()
    row = Row()
    kept.append(row)
    alive.add(row)
    del row
    heap.turn_ended()
    heap.settle()
    if IDLE_AFTER_EACH_TURN and heap.full_collection_due:
        heap.collect_whole_heap()
    # The session drops its oldest row. That row is frozen, so it is garbage
    # that the collection after a turn cannot free.
    del kept[:-3]
    most_alive = max(most_alive, len(alive))
if IDLE_AFTER_EACH_TURN:
    assert most_alive <= 3 + _FULL_COLLECTION_TURNS, most_alive
else:
    assert most_alive <= 3 + _FORCED_FULL_COLLECTION_TURNS, most_alive
"""


def _run_in_child(script: str) -> None:
    """Run a `TurnHeap` scenario in a child process and fail on its error.

    A collection that scans the frozen heap would otherwise scan everything
    that earlier tests left in this process, and run its finalizers.
    """
    result = subprocess.run(
        [sys.executable, "-c", _CHILD_PREAMBLE + script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stderr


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

    def test_settle_on_a_due_turn_leaves_the_frozen_heap_alone(self) -> None:
        """The pause after a turn stays short when a whole-heap collection is due."""
        _run_in_child(_SETTLE_ON_A_DUE_TURN)

    def test_whole_heap_collection_frees_frozen_garbage(self) -> None:
        """The idle collection frees what `settle` cannot, and freezes the rest."""
        _run_in_child(_WHOLE_HEAP_COLLECTION)

    def test_settle_scans_the_frozen_heap_when_no_idle_moment_came(self) -> None:
        """A session that is never idle still frees its frozen garbage."""
        _run_in_child(_NO_IDLE_MOMENT)

    def test_settle_after_a_whole_heap_collection_does_not_collect(self) -> None:
        """The idle collection covers the finished turn, so nothing runs twice."""
        _run_in_child(_WHOLE_HEAP_COLLECTION_BEFORE_SETTLE)

    @pytest.mark.parametrize("idle_after_each_turn", [True, False])
    def test_frozen_garbage_stays_bounded_in_a_long_session(
        self, *, idle_after_each_turn: bool
    ) -> None:
        """Objects that die after they are frozen do not accumulate over 600 turns.

        The bound is the turns until a whole-heap collection is due when the
        owner has idle moments, and the turns until `settle` forces one when it
        has none.
        """
        _run_in_child(f"IDLE_AFTER_EACH_TURN = {idle_after_each_turn}\n{_LONG_SESSION}")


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


@pytest.fixture
def whole_heap_scans(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record each whole-heap collection, and make one due after every turn.

    Only a whole-heap collection releases the frozen heap, so the fixture
    records the releases. It also keeps them from happening: a real one would
    let the collection scan everything that earlier tests left in this process,
    and run its finalizers.
    """
    scans: list[bool] = []
    monkeypatch.setattr(gc, "unfreeze", lambda: scans.append(True))
    monkeypatch.setattr(_turn_heap, "_FULL_COLLECTION_TURNS", 1)
    return scans


@pytest.fixture
def manual_quiet_period(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the quiet period from ending by itself. The test ends it instead."""
    monkeypatch.setattr("deepagents_code.app._FULL_COLLECTION_QUIET_SECONDS", 3600.0)


async def _finish_turn(app: DeepAgentsApp) -> None:
    """Run one turn, then let the app settle the heap after the next refresh."""
    with patch(_EXECUTE_TASK, new_callable=AsyncMock):
        await app._run_agent_task("hello")
    await app.wait_for_refresh()


def _end_quiet_period(app: DeepAgentsApp) -> None:
    """Do what the app does when its timer for the quiet period fires."""
    app._collect_whole_heap_when_idle()


class TestIdleCollection:
    """Tests that `DeepAgentsApp` scans the whole heap only when the user is idle."""

    async def test_runs_once_after_a_quiet_period(
        self, monkeypatch: pytest.MonkeyPatch, whole_heap_scans: list[bool]
    ) -> None:
        """The frozen garbage is collected while nobody types, and only once."""
        monkeypatch.setattr("deepagents_code.app._FULL_COLLECTION_QUIET_SECONDS", 0.01)
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _finish_turn(app)

            deadline = time.monotonic() + 10
            while not whole_heap_scans and time.monotonic() < deadline:
                await pilot.pause(0.01)
            # The collection must not run a second time.
            await pilot.pause(0.05)

        assert len(whole_heap_scans) == 1

    @pytest.mark.usefixtures("manual_quiet_period")
    @pytest.mark.parametrize("user_input", ["key", "mouse", "paste"])
    async def test_input_starts_the_quiet_period_again(
        self, user_input: str, whole_heap_scans: list[bool]
    ) -> None:
        """The pause does not land on a user who types, clicks, or pastes."""
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _finish_turn(app)
            if user_input == "key":
                await pilot.press("a")
            elif user_input == "mouse":
                await pilot.click()
            else:
                app.post_message(Paste("text"))
                await pilot.pause()

            _end_quiet_period(app)
            scans_after_input = len(whole_heap_scans)
            _end_quiet_period(app)

        assert scans_after_input == 0
        assert len(whole_heap_scans) == 1

    @pytest.mark.usefixtures("manual_quiet_period")
    async def test_waits_for_a_running_turn_to_end(
        self, whole_heap_scans: list[bool]
    ) -> None:
        """A quiet period that ends during a turn does not interrupt the reply."""
        scans_during_turn: list[int] = []

        def reply(**_: object) -> None:
            _end_quiet_period(app)
            scans_during_turn.append(len(whole_heap_scans))

        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _finish_turn(app)

            app._agent_running = True
            with patch(_EXECUTE_TASK, new_callable=AsyncMock, side_effect=reply):
                await app._run_agent_task("next")
            await app.wait_for_refresh()
            _end_quiet_period(app)

        assert scans_during_turn == [0]
        assert len(whole_heap_scans) == 1

    @pytest.mark.usefixtures("manual_quiet_period")
    async def test_waits_for_a_modal_to_close(
        self, whole_heap_scans: list[bool]
    ) -> None:
        """A modal expects input, so the pause must not land while it is open."""
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _finish_turn(app)
            await app.push_screen(ModalScreen())

            _end_quiet_period(app)
            scans_with_modal_open = len(whole_heap_scans)
            await app.pop_screen()
            _end_quiet_period(app)

        assert scans_with_modal_open == 0
        assert len(whole_heap_scans) == 1

    @pytest.mark.usefixtures("manual_quiet_period")
    async def test_no_whole_heap_collection_while_the_app_quits(
        self, whole_heap_scans: list[bool]
    ) -> None:
        """A collection during shutdown would only delay the exit."""
        app = DeepAgentsApp(agent=MagicMock())
        async with app.run_test() as pilot:
            await pilot.pause()
            await _finish_turn(app)
            app._exiting = True

            _end_quiet_period(app)

        assert whole_heap_scans == []
