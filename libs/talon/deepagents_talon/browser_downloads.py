"""Bound local Chrome staging and publish only complete, scoped downloads."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from collections.abc import Callable

_PRIVATE_MODE = 0o700
_MAX_VOLUME = 64 * 1024 * 1024
_MAX_INODES = 1024
_FILE_LIMIT = 8 * 1024 * 1024
_SCOPE_LIMIT = 16 * 1024 * 1024
_SCOPE_FILES = 32
_PENDING_LIMIT = 32
_NAME_LIMIT = 96
_CHUNK = 64 * 1024
_GUID = re.compile(r"[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}", re.ASCII)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", re.ASCII)
_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


def bounded_volume(path: Path) -> bool:
    """Accept only a private, exact Linux tmpfs mount with byte and inode ceilings."""
    try:
        info = path.lstat()
        if (
            not path.is_absolute()
            or path.resolve() != path
            or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) != _PRIVATE_MODE
        ):
            return False
        rows = Path("/proc/self/mountinfo").read_text().splitlines()
        mounts = [_mount(row) for row in rows]
        matching = [(kind, flags) for mount, kind, flags in mounts if mount == path]
        if matching != [("tmpfs", {"rw", "nosuid", "nodev", "noexec"})] or any(
            path in mount.parents for mount, _, _ in mounts
        ):
            return False
        size = os.statvfs(path)
        return 0 < size.f_blocks * size.f_frsize <= _MAX_VOLUME and 0 < size.f_files <= _MAX_INODES
    except OSError, ValueError, RuntimeError:
        return False


def _mount(row: str) -> tuple[Path, str, set[str]]:
    before, after = row.split(" - ", 1)
    fields = before.split()
    path = _MOUNT_ESCAPE.sub(lambda match: chr(int(match[1], 8)), fields[4])
    return (
        Path(path),
        after.split()[0],
        set(fields[5].split(",")) & {"rw", "nosuid", "nodev", "noexec"},
    )


def _directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        msg = "Download directory is not private."
        raise OSError(msg)


def _scope(root: Path, name: str) -> Path:
    return root / hashlib.sha256(name.encode()).hexdigest()


def main_root(volume: Path, profile: Path) -> Path:
    """Separate Main downloads by the trusted assistant profile."""
    return volume / ("main-" + hashlib.sha256(os.fsencode(profile)).hexdigest())


def main_downloads(root: Path | None, profile: Path, name: str) -> tuple[Path, ...]:
    """List only published Main files for the exact conversation."""
    if root is None or not bounded_volume(root):
        return ()
    folder = _scope(main_root(root, profile), name)
    try:
        if folder.resolve() != folder:
            return ()
        files = [item for item in folder.iterdir() if _NAME.fullmatch(item.name)]
        return tuple(sorted(item for item in files if stat.S_ISREG(item.lstat().st_mode)))
    except OSError:
        return ()


@dataclass(frozen=True, slots=True)
class _Binding:
    folder: Path
    epoch: Callable[[], int | None]


class BrowserDownloads:
    """Route trusted browser events without exposing the staging directory to tools."""

    def __init__(self, stage: Path, main: Path | None) -> None:
        """Create private directories on the validated volume."""
        self._incoming = stage / "incoming"
        _directory(self._incoming)
        self._root = main if main is not None else stage / "public"
        _directory(self._root)
        self._frames: dict[str, _Binding] = {}
        self._pending: dict[str, tuple[_Binding, str, int]] = {}

    @property
    def incoming(self) -> Path:
        """Return the private Chrome staging path."""
        return self._incoming

    def bind(self, frame: str, scope: str, epoch: Callable[[], int | None]) -> None:
        """Bind an exact root frame to a trusted conversation or disposable task."""
        folder = _scope(self._root, scope)
        self._frames[frame] = _Binding(folder, epoch)

    def unbind(self, frame: str) -> tuple[str, ...]:
        """Revoke the frame and return its outstanding GUIDs for cancellation."""
        binding = self._frames.pop(frame, None)
        guids = tuple(guid for guid, item in self._pending.items() if item[0] is binding)
        for guid in guids:
            del self._pending[guid]
        return guids

    def begin(self, frame: str, guid: str, name: str) -> bool:
        """Accept only eligible root frames, safe names, and bounded pending entries."""
        if (
            not _GUID.fullmatch(guid)
            or len(name) > _NAME_LIMIT
            or not _NAME.fullmatch(name)
            or name.lower().endswith(".crdownload")
        ):
            return False
        if guid in self._pending or len(self._pending) >= _PENDING_LIMIT:
            return False
        binding = self._frames.get(frame)
        if binding is None or (epoch := binding.epoch()) is None:
            return False
        self._pending[guid] = binding, name, epoch
        return True

    def progress(self, guid: str, state: str, received: int, total: int) -> bool:
        """Publish on completion only; return whether Chrome should cancel."""
        item = self._pending.get(guid)
        valid = (
            item is not None
            and item[0].epoch() == item[2]
            and 0 <= received <= _FILE_LIMIT
            and 0 <= total <= _FILE_LIMIT
        )
        if state == "inProgress" and valid:
            return False
        self._pending.pop(guid, None)
        if state == "inProgress":
            return True
        try:
            if state == "completed" and valid and item is not None and total in (0, received):
                _collect(self._incoming / guid, item[0].folder, item[1], received)
        finally:
            self._discard(guid)
        return False

    def _discard(self, guid: str) -> None:
        if _GUID.fullmatch(guid):
            for suffix in ("", ".crdownload"):
                with suppress(OSError):
                    (self._incoming / (guid + suffix)).unlink(missing_ok=True)


def _collect(source: Path, folder: Path, name: str, expected: int) -> None:
    with suppress(OSError):
        _directory(folder)
        entries = [item.lstat() for item in folder.iterdir()]
        if (
            len(entries) >= _SCOPE_FILES
            or sum(info.st_size for info in entries) + expected > _SCOPE_LIMIT
        ):
            return
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb", buffering=0) as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size == expected:
                _publish(stream, folder, name, expected)


def _publish(stream: BinaryIO, folder: Path, name: str, remaining: int) -> None:
    with NamedTemporaryFile(dir=folder, prefix=".partial-", delete_on_close=False) as output:
        while remaining:
            data = stream.read(min(remaining, _CHUNK))
            if not data:
                return
            output.write(data)
            remaining -= len(data)
        if stream.read(1):
            return
        output.flush()
        stem, suffix = Path(name).stem, Path(name).suffix
        for index in range(_SCOPE_FILES + 1):
            candidate = name if not index else f"{stem}-{index}{suffix}"
            try:
                os.link(output.name, folder / candidate)
            except FileExistsError:
                continue
            else:
                return
