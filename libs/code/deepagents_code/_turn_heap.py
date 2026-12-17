"""Keep garbage collection pauses short in an interactive session.

A full collection scans every tracked object that is not frozen, and the UI
thread cannot run until it ends. The client holds several hundred thousand
long-lived objects (modules, the agent client stack, mounted widgets), so one
full collection stops key echo and painting for tens of milliseconds. A streamed
reply allocates enough to start several of them.

`TurnHeap` freezes the heap when startup ends and when each turn starts. A
collection then scans only the objects that the session created since.
"""

from __future__ import annotations

import gc

_FULL_COLLECTION_TURNS = 10
"""Turns between collections that also scan the frozen heap.

The collector never frees a frozen object. A frozen object that becomes
unreachable in a reference cycle, such as a pruned transcript row, stays in
memory until `gc.unfreeze` gives it back to the collector. `TurnHeap.settle`
does that once in this many turns, so such garbage cannot accumulate over a
session.
"""


class TurnHeap:
    """Limits what the garbage collector scans after startup and during turns.

    The owner reports the end of startup with `startup_ended`, and each turn
    with `turn_started` and `turn_ended`. After a turn it calls `settle` at a
    moment when a pause is not visible.
    """

    def __init__(self) -> None:
        """Start with an unfrozen startup heap and no turn to settle."""
        self._startup_frozen = False
        self._settle_pending = False
        self._turns_since_full_collection = 0

    def startup_ended(self) -> None:
        """Freeze the heap that startup built. Only the first call has an effect.

        A collection before the first turn then skips the startup heap.

        A later call, such as after a server restart, does nothing. A freeze
        keeps the garbage that exists at that moment until `settle` scans the
        whole heap, and a session can restart the server many times without a
        turn.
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
        Once in `_FULL_COLLECTION_TURNS` turns it scans the whole heap instead,
        which frees the garbage that formed among the frozen objects.

        The UI thread cannot run during the collection. Call this when no frame
        waits to be drawn. Does nothing when no turn ended since the last call.
        """
        if not self._settle_pending:
            return
        self._settle_pending = False
        if self._turns_since_full_collection >= _FULL_COLLECTION_TURNS:
            self._turns_since_full_collection = 0
            gc.unfreeze()
        gc.collect()
        gc.freeze()
