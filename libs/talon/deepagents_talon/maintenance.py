"""Offline operator maintenance for a stopped Talon host.

Talon is an experimental runtime and is subject to change or removal at any time.

Maintenance commands rewrite state the running host owns, so they coordinate
through one lock file in the assistant home. Every host holds the lock shared
for its whole lifetime; a maintenance command takes it exclusively and refuses
to start while any host is running. The lock is advisory and local to the
assistant home: a host on another machine that shares remote checkpoint or
history backends is not detected.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from deepagents_talon.host import (
    _RESET_THREAD_SEPARATOR,
    _load_conversation_resets,
    _save_conversation_resets,
)
from deepagents_talon.planner import (
    PLANNER_ARCHIVE_CHANNEL,
    PLANNER_ARCHIVE_SCOPE,
    PlannerState,
    load_planner_state,
    save_planner_state,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from pathlib import Path

    from deepagents_talon.config import TalonConfig
    from deepagents_talon.history.checkpoints import ConversationSaver
    from deepagents_talon.history.records import ArchiveScope

logger = logging.getLogger(__name__)

HOST_LOCK_FILENAME = "host.lock"
"""Lock file in the assistant home, shared by hosts and taken by maintenance."""


class HostLockError(RuntimeError):
    """The assistant home is in use by a host or by another maintenance command."""


@contextmanager
def host_lock(config: TalonConfig, *, exclusive: bool) -> Generator[None]:
    """Hold the assistant home's host lock while the block runs.

    Acquisition never waits, so a conflict is reported at once instead of
    stalling host startup or a maintenance command.

    Args:
        config: Configuration naming the assistant home.
        exclusive: Take the lock for maintenance rather than for a running host.

    Yields:
        None, with the lock held.

    Raises:
        HostLockError: Another process holds a conflicting lock, or an exclusive
            lock was requested where POSIX file locking is unavailable.
    """
    if os.name != "posix":
        if exclusive:
            msg = "Offline maintenance requires POSIX file locking"
            raise HostLockError(msg)
        yield
        return
    import fcntl  # noqa: PLC0415  # Keep Talon importable on non-POSIX hosts.

    descriptor = os.open(
        config.home / HOST_LOCK_FILENAME, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    try:
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            raise HostLockError(_busy_message(exclusive=exclusive)) from None
        yield
    finally:
        os.close(descriptor)


def _busy_message(*, exclusive: bool) -> str:
    if exclusive:
        return "Talon is running for this assistant home. Stop it, then run the command again."
    return "An offline maintenance command is running for this assistant home. Try again later."


@dataclass(frozen=True, slots=True)
class HistoryReset:
    """Everything one offline history reset will erase.

    Args:
        scope: Archive scope of the target chat.
        sessions: Sessions registered to the target chat.
        planner_sessions: Planner sessions erased with it when the target is the
            Planner's Home Conversation.
        clears_planner: Whether the target is the Planner's Home Conversation.
    """

    scope: ArchiveScope
    sessions: tuple[str, ...]
    planner_sessions: tuple[str, ...]
    clears_planner: bool

    @property
    def empty(self) -> bool:
        """Whether there is nothing stored to erase."""
        return not self.sessions and not self.planner_sessions


async def plan_history_reset(
    config: TalonConfig, saver: ConversationSaver, scope: ArchiveScope
) -> HistoryReset:
    """List what resetting one chat's history would erase, without changing anything.

    Args:
        config: Configuration naming the assistant home.
        saver: Conversation saver over the assistant's stores.
        scope: Archive scope of the target chat.

    Returns:
        The reset to confirm and pass to `apply_history_reset`.

    Raises:
        ValueError: If the scope names the Planner's own archive.
    """
    if scope["talon_history_channel"] == PLANNER_ARCHIVE_CHANNEL:
        msg = "Reset the Planner's Home Conversation to clear Planner history"
        raise ValueError(msg)
    home = load_planner_state(config.planner_state_path).home
    clears_planner = (
        home is not None
        and home.channel == scope["talon_history_channel"]
        and home.archive_chat == scope["talon_history_chat"]
    )
    planner_sessions = await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE) if clears_planner else []
    return HistoryReset(
        scope=scope,
        sessions=tuple(await saver.archive.sessions(scope)),
        planner_sessions=tuple(planner_sessions),
        clears_planner=clears_planner,
    )


async def apply_history_reset(
    config: TalonConfig, saver: ConversationSaver, reset: HistoryReset
) -> None:
    """Erase one chat's history and move its conversations to fresh threads.

    Reset counters, and the Planner thread generation for the Home Conversation,
    are saved before deleting so an erased thread is never resumed. A failure
    restores whichever of them belongs to history that is still stored, and leaves
    undeleted sessions registered, so rerunning the same reset finishes the job.
    Hold the exclusive `host_lock` throughout.

    Args:
        config: Configuration naming the assistant home.
        saver: Conversation saver over the assistant's stores.
        reset: Reset returned by `plan_history_reset`.
    """
    previous_resets = _load_conversation_resets(config.conversation_state_path)
    previous_planner = load_planner_state(config.planner_state_path)
    roots = _conversation_roots(reset.scope["talon_history_channel"], reset.sessions)
    bumped = bumped_planner = False
    try:
        if roots:
            next_resets = {root: previous_resets.get(root, 0) + 1 for root in roots}
            _save_conversation_resets(
                config.conversation_state_path, {**previous_resets, **next_resets}
            )
            bumped = True
        if reset.clears_planner:
            save_planner_state(config.planner_state_path, _next_planner(previous_planner))
            bumped_planner = True
        await saver.clear_history(reset.scope)
        bumped = False
        if reset.clears_planner:
            await saver.clear_history(PLANNER_ARCHIVE_SCOPE)
    except BaseException:
        if bumped:
            _restore(_save_conversation_resets, config.conversation_state_path, previous_resets)
        if bumped_planner:
            _restore(save_planner_state, config.planner_state_path, previous_planner)
        raise


def _restore[T](save: Callable[[Path, T], None], path: Path, state: T) -> None:
    """Put back state saved before a reset that did not finish, logging any failure."""
    try:
        save(path, state)
    except Exception:
        logger.exception("Could not restore %s after a failed history reset", path.name)


def _next_planner(previous: PlannerState) -> PlannerState:
    """Start a new Planner thread and drop work recorded for the erased one."""
    return PlannerState(
        enabled=previous.enabled,
        home=previous.home,
        thread_generation=previous.thread_generation + 1,
        last_wake_at=previous.last_wake_at,
    )


def _conversation_roots(channel: str, sessions: Iterable[str]) -> set[str]:
    """Recover the conversation roots whose threads the sessions belong to."""
    roots = set()
    for session in sessions:
        root, separator, reset = session.rpartition(_RESET_THREAD_SEPARATOR)
        if not (separator and reset.isdigit()):
            root = session
        if root.startswith(f"{channel}:"):
            roots.add(root)
    return roots
