"""Keep garbage collection pauses short in an interactive session.

A full collection scans every tracked object that is not frozen, and the UI
thread cannot run until it ends. The client holds several hundred thousand
long-lived objects (modules, the agent client stack, mounted widgets), so one
full collection stops key echo and painting for tens of milliseconds. A streamed
reply allocates enough to start several of them.

`TurnHeap` freezes the heap when startup ends and when each turn starts. A
collection then scans only the objects that the session created since.

The collector never frees a frozen object, so the frozen heap needs a
collection of its own from time to time. That collection scans the whole heap
and takes hundreds of milliseconds in a long session. `TurnHeap` therefore does
not run it after a turn, where the user may already type the next message. It
reports that the collection is due, and the owner runs it when the user is idle.
"""

from __future__ import annotations

import gc

_FULL_COLLECTION_TURNS = 10
"""Turns after which a collection that also scans the frozen heap is due.

The collector never frees a frozen object. A frozen object that becomes
unreachable in a reference cycle, such as a pruned transcript row, stays in
memory until `gc.unfreeze` gives it back to the collector.
`TurnHeap.collect_whole_heap` does that. After this many turns
`TurnHeap.full_collection_due` asks the owner to call it at an idle moment.
"""

_FORCED_FULL_COLLECTION_TURNS = 30
"""Turns after which `TurnHeap.settle` scans the frozen heap itself.

Such a session had no idle moment for the collection that is due, for example
because each turn started from the queue as the last one ended. The limit
counts turns, not seconds, because turns produce the garbage: it holds the
frozen garbage to that of this many turns at any pace. The pause then comes
right after a turn, as it did every `_FULL_COLLECTION_TURNS` turns before the
collection moved to idle moments.
"""


class TurnHeap:
    """Limits what the garbage collector scans after startup and during turns.

    The owner reports the end of startup with `startup_ended`, and each turn
    with `turn_started` and `turn_ended`. After a turn it calls `settle` at a
    moment when a short pause is not visible. While `full_collection_due` is
    true, it calls `collect_whole_heap` at the next moment when a long pause is
    not visible either: no turn runs and the user does not type.
    """

    def __init__(self) -> None:
        """Start with an unfrozen startup heap and no turn to settle."""
        self._startup_frozen = False
        self._settle_pending = False
        self._turns_since_full_collection = 0

    @property
    def full_collection_due(self) -> bool:
        """Whether enough turns ended for `collect_whole_heap` to be worth its pause."""
        return self._turns_since_full_collection >= _FULL_COLLECTION_TURNS

    def startup_ended(self) -> None:
        """Freeze the heap that startup built. Only the first call has an effect.

        A collection before the first turn then skips the startup heap.

        A later call, such as after a server restart, does nothing. A freeze
        keeps the garbage that exists at that moment until a collection scans
        the whole heap, and a session can restart the server many times without
        a turn.
        """
        if not self._startup_frozen:
            self._startup_frozen = True
            gc.freeze()

    def turn_started(self) -> None:
        """Freeze the heap so collections during the turn skip existing objects.

        Does nothing while a `settle` is pending. A freeze at that point puts
        the garbage of the last turn out of the collector's reach before
        `settle` collects it. `settle` freezes the heap itself.
        """
        if not self._settle_pending:
            gc.freeze()

    def turn_ended(self) -> None:
        """Record that a turn ended and left garbage for `settle` to collect."""
        self._settle_pending = True
        self._turns_since_full_collection += 1

    def settle(self) -> None:
        """Collect the garbage of the finished turn, then freeze the survivors.

        Older objects are frozen, so the collection scans one turn of objects.
        It leaves the garbage that formed among the frozen objects to
        `collect_whole_heap`. Only when `_FORCED_FULL_COLLECTION_TURNS` turns
        ended without that call does it scan the whole heap itself.

        The UI thread cannot run during the collection. Call this when no frame
        waits to be drawn. Does nothing when no turn ended since the last call.
        """
        if not self._settle_pending:
            return
        if self._turns_since_full_collection >= _FORCED_FULL_COLLECTION_TURNS:
            self.collect_whole_heap()
            return
        self._settle_pending = False
        gc.collect()
        gc.freeze()

    def collect_whole_heap(self) -> None:
        """Collect all garbage, frozen or not, then freeze the survivors.

        This frees the garbage that formed among the frozen objects. It also
        does the work of a pending `settle`, so that call then does nothing.

        The collection scans every tracked object, and the UI thread cannot run
        until it ends. Call this when the user is idle.
        """
        self._settle_pending = False
        self._turns_since_full_collection = 0
        gc.unfreeze()
        gc.collect()
        gc.freeze()
