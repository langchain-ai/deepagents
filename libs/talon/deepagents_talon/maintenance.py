"""Offline operator maintenance for a stopped Talon host.

Talon is an experimental runtime and is subject to change or removal at any time.

Running hosts hold the assistant home's lock shared; maintenance holds it exclusively,
so neither starts while the other runs. The lock is local to the assistant home and
cannot see a host on another machine sharing remote checkpoint or history backends.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING

from deepagents_talon._files import open_regular
from deepagents_talon.host import (
    _RESET_THREAD_SEPARATOR,
    _load_conversation_state,
    _save_conversation_state,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from deepagents_talon.config import TalonConfig
    from deepagents_talon.history.checkpoints import ConversationSaver
    from deepagents_talon.history.records import ArchiveScope


class HostLockError(RuntimeError):
    """A host or a maintenance command already holds the assistant home."""


@contextmanager
def host_lock(config: TalonConfig, *, exclusive: bool) -> Generator[None]:
    """Hold the assistant home's lock, shared by hosts and exclusive for maintenance.

    Args:
        config: Configuration naming the assistant home.
        exclusive: Take the lock for maintenance rather than for a running host.

    Yields:
        None, with the lock held.

    Raises:
        HostLockError: A conflicting holder exists, or maintenance lacks POSIX locking.
    """
    if os.name != "posix":
        if exclusive:
            msg = "Offline maintenance requires POSIX file locking"
            raise HostLockError(msg)
        yield
        return
    import fcntl  # noqa: PLC0415  # Keep Talon importable on non-POSIX hosts.

    descriptor = os.open(config.home / "host.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = "Talon is running" if exclusive else "History maintenance is running"
            msg = f"{holder} for this assistant home; stop it and try again"
            raise HostLockError(msg) from None
        yield
    finally:
        os.close(descriptor)


def _was_planner_home(config: TalonConfig, scope: ArchiveScope) -> bool:
    """Older installs archived Home handoffs under a separate, private scope."""
    try:
        with open_regular(config.home / "planner.json", ValueError("Invalid planner state")) as f:
            home = json.load(f).get("home")
    except FileNotFoundError:
        return False
    return (
        isinstance(home, dict)
        and home.get("channel") == scope["talon_history_channel"]
        and (home.get("history_chat") or home.get("conversation_id")) == scope["talon_history_chat"]
    )


async def reset_history(config: TalonConfig, saver: ConversationSaver, scope: ArchiveScope) -> None:
    """Erase one chat's history, including its legacy Planner archive if applicable.

    Conversations move to fresh threads before anything is deleted, so
    no erased thread is resumed. A failure can leave a partial reset; rerun to finish.
    Hold the exclusive `host_lock` throughout.

    Args:
        config: Configuration naming the assistant home.
        saver: Conversation saver over the assistant's stores.
        scope: Archive scope of the target chat.
    """
    clear_planner = _was_planner_home(config, scope)
    channel = scope["talon_history_channel"]
    sessions = await saver.archive.sessions(scope)
    roots = {session.split(_RESET_THREAD_SEPARATOR)[0] for session in sessions}
    resets, privacy = _load_conversation_state(config.conversation_state_path)
    resets.update(
        {
            root: resets.get(root, 0) + 1
            for root in roots
            if root.startswith(f"{channel}:") and not privacy.get(root)
        }
    )
    _save_conversation_state(config.conversation_state_path, resets, privacy)
    await saver.clear_history(scope)
    if clear_planner:
        await saver.clear_history(
            {"talon_history_channel": "planner", "talon_history_chat": "planner"}
        )
