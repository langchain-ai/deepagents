"""Store only trusted completed-download events, scoped to one browser task."""

from __future__ import annotations

import os
import re
import stat
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, BinaryIO, Literal

if TYPE_CHECKING:
    from pathlib import Path

_GUID = re.compile(r"[a-f0-9-]{36}", re.ASCII)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_CHUNK = 64 * 1024


class TrialDownloads:
    """Copy verified files into an owned task directory without opening them in Chrome."""

    def __init__(self, destination: Path, *, limit: int = 8 * 1024 * 1024) -> None:
        """Create a new directory under the supervisor-owned task root."""
        destination.mkdir(mode=0o700)
        self._destination = destination
        self._limit = limit

    def fits(self, size: int) -> bool:
        """Check the same byte limit for progress, completion and the copy."""
        return 0 <= size <= self._limit

    def collect(
        self, staging_fd: int, guid: str, name: str, *, state: str, expected_bytes: int
    ) -> bool:
        """Accept only completed CDP GUID files from the supervisor's owned staging directory."""
        if state != "completed" or not self.fits(expected_bytes):
            return False
        if not _GUID.fullmatch(guid) or not _NAME.fullmatch(name) or name.endswith(".crdownload"):
            return False
        try:
            with os.fdopen(_open_regular(staging_fd, guid, expected_bytes), "rb") as source:
                return self._commit(source, name, expected_bytes)
        except OSError:
            return False

    def _commit(self, source: BinaryIO, name: str, expected_bytes: int) -> bool:
        with NamedTemporaryFile(dir=self._destination, delete_on_close=False) as output:
            remaining = expected_bytes
            while remaining:
                data = source.read(min(remaining, _CHUNK))
                if not data:
                    return False
                output.write(data)
                remaining -= len(data)
            if source.read(1):
                return False
            output.flush()
            os.link(output.name, self._destination / name)
            return True


class DownloadIntake:
    """Route one profile's trusted browser events using explicitly bound frame IDs."""

    def __init__(self, staging_fd: int) -> None:
        """Borrow the open directory until the supervisor finishes dispatching events."""
        self._staging_fd = staging_fd
        self._frames: dict[str, TrialDownloads] = {}
        self._pending: dict[str, tuple[TrialDownloads, str]] = {}
        self._seen: set[str] = set()

    def bind(self, frame_id: str, destination: TrialDownloads) -> bool:
        """Bind a frame once so a download cannot be reassigned during progress."""
        if frame_id in self._frames:
            return False
        self._frames[frame_id] = destination
        return True

    def begin(self, guid: str, frame_id: str, name: str) -> bool:
        """Accept only a bound frame and safe name; otherwise cancel the download."""
        task = self._frames.get(frame_id)
        if (
            task is None
            or not _GUID.fullmatch(guid)
            or guid in self._seen
            or not _NAME.fullmatch(name)
            or name.endswith(".crdownload")
        ):
            self._pending.pop(guid, None)
            return False
        self._seen.add(guid)
        self._pending[guid] = (task, name)
        return True

    def progress(
        self, guid: str, *, state: str, received: int
    ) -> Literal["pending", "stored", "discard", "cancel"]:
        """Request cancellation on overflow and copy only on a completed event."""
        pending = self._pending.get(guid)
        if pending is None:
            return "discard"
        task, name = pending
        if not task.fits(received):
            del self._pending[guid]
            return "cancel" if state == "inProgress" else "discard"
        if state == "inProgress":
            return "pending"
        del self._pending[guid]
        return (
            "stored"
            if task.collect(self._staging_fd, guid, name, state=state, expected_bytes=received)
            else "discard"
        )


def _open_regular(directory: int, guid: str, expected_bytes: int) -> int:
    fd = os.open(guid, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    try:
        info = os.fstat(fd)
    except BaseException:
        os.close(fd)
        raise
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != expected_bytes:
        os.close(fd)
        msg = "Not a complete regular download"
        raise OSError(msg)
    return fd
