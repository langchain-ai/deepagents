"""Pause the cyclic garbage collector while `dcode` starts.

Startup allocates many long-lived objects (modules, classes, the widget tree)
and almost no cyclic garbage. The collector still runs each time the young
generation fills, and each run scans live objects to free almost nothing.
`cli_main` pauses automatic collection so that a launch does not pay for those
scans.

The pause ends at the first of these points:

- After the first frame, for a launch that opens the TUI. `on_mount` freezes
    the startup heap before that frame, so collection restarts with only the
    objects allocated after the freeze.
- When the launch mode shows that no TUI opens.
- When `cli_main` returns or raises.

Reference counting frees everything that is not part of a cycle, paused or not.
"""

from __future__ import annotations

import gc

_paused = False
"""Whether the collector is off because `pause_startup_gc` turned it off."""


def pause_startup_gc() -> None:
    """Turn automatic collection off until `resume_startup_gc` runs.

    Does nothing when collection is already off, so a host process that
    disabled the collector keeps control of it.
    """
    global _paused  # noqa: PLW0603  # process-wide latch for a process-wide switch
    if gc.isenabled():
        # Latch first: a signal between these lines must not leave the
        # collector off with nothing recorded to turn it back on.
        _paused = True
        gc.disable()


def resume_startup_gc() -> None:
    """Turn automatic collection back on if `pause_startup_gc` turned it off.

    More than one launch path can call this, so a repeated call does nothing.
    """
    global _paused  # noqa: PLW0603  # process-wide latch for a process-wide switch
    if _paused:
        # Enable first, for the same reason as the order in `pause_startup_gc`.
        gc.enable()
        _paused = False
