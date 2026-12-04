"""Private filesystem primitives for Talon's local state and media."""

from __future__ import annotations

import errno
import json
import os
import stat
import tempfile
import time
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping
    from typing import BinaryIO, TextIO

_LOCK_TIMEOUT_SECONDS = 5.0
_LOCK_POLL_SECONDS = 0.05


def open_regular(path: Path, error: ValueError, *, max_size: int | None = None) -> BinaryIO:
    """Open a regular file without following its final component or blocking on a FIFO."""
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    stream = _open_binary(descriptor, "rb")
    try:
        info = os.fstat(stream.fileno())
    except BaseException:
        stream.close()
        raise
    if not stat.S_ISREG(info.st_mode) or (max_size is not None and info.st_size > max_size):
        stream.close()
        raise error
    return stream


def read_bounded(stream: BinaryIO, limit: int, error: ValueError) -> bytes:
    """Reject a file that exceeds the limit, even if it grew after the stat."""
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise error
    return raw


@contextmanager
def open_private_writer(path: Path, *, exclusive: bool) -> Generator[BinaryIO]:
    """Create a private output or atomically replace an existing regular file."""
    if exclusive:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with _open_binary(descriptor, "wb") as stream:
            yield stream
        return

    # Readers may still hold the old inode open. Write new content to a private sibling.
    descriptor, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with _open_binary(descriptor, "wb") as stream:
            yield stream
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(mode):
                code = errno.ELOOP if stat.S_ISLNK(mode) else errno.EINVAL
                raise OSError(code, os.strerror(code), path)
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def ensure_private_directory(path: Path) -> None:
    """Create a private directory and set its mode without following a final symlink."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchmod(descriptor, 0o700)
    finally:
        os.close(descriptor)


def atomic_write(
    path: Path,
    data: bytes | Callable[[TextIO], object],
    *,
    prefix: str,
    suffix: str = "",
    publish: Callable[[Path, Path], object] | None = None,
) -> None:
    """Write and sync a private sibling before publishing it atomically."""
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=suffix)
    temporary = Path(name)
    try:
        _write_synced(descriptor, data)
        if publish is None:
            temporary.replace(path)
        else:
            publish(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_synced(descriptor: int, data: bytes | Callable[[TextIO], object]) -> None:
    with ExitStack() as stack:
        if isinstance(data, bytes):
            binary = stack.enter_context(_open_binary(descriptor, "wb"))
            stream = binary
            binary.write(data)
        else:
            with _close_on_error(descriptor):
                text = os.fdopen(descriptor, "w", encoding="utf-8")
            stream = stack.enter_context(text)
            data(text)
        stream.flush()
        os.fsync(stream.fileno())


def _open_binary(descriptor: int, mode: Literal["rb", "wb"]) -> BinaryIO:
    with _close_on_error(descriptor):
        return os.fdopen(descriptor, mode)


@contextmanager
def _close_on_error(descriptor: int) -> Generator[None]:
    try:
        yield
    except BaseException:
        with suppress(OSError):
            os.close(descriptor)
        raise


def atomic_write_private_json(
    path: Path, data: Mapping[str, object], *, prefix: str, sort_keys: bool = False
) -> None:
    """Write JSON atomically with mode 0o600 even under a restrictive umask."""

    def write(stream: TextIO) -> None:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(data, stream, sort_keys=sort_keys)

    atomic_write(path, write, prefix=prefix)


def replace_non_symlink(temporary: Path, path: Path, *, error: ValueError) -> None:
    """Publish the staged file unless the destination is a symlink."""
    if path.is_symlink():
        raise error
    temporary.replace(path)


def fsync_directory(path: Path) -> None:
    """Sync directory metadata when the directory can be opened."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def locked_path(path: Path, *, timeout: float | None = None) -> Generator[None]:
    """Hold an exclusive lock for `path` while the block runs.

    The lock is a sidecar `.lock` file beside `path`, so readers that only open
    the target are unaffected. Acquisition is non-blocking with a bounded retry:
    a stale holder surfaces as a timeout the caller can report, rather than
    wedging a tool call or a worker thread with nothing shown to anyone.

    Args:
        path: File the lock protects.
        timeout: Seconds to keep retrying before giving up. Defaults to
            `_LOCK_TIMEOUT_SECONDS`, read at call time.

    Yields:
        None, with the lock held.

    Raises:
        TimeoutError: Another holder still had the lock when `timeout` elapsed.
    """
    require_posix()
    import fcntl  # noqa: PLC0415  # Keep Talon importable on non-POSIX hosts.

    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor = os.open(
        path.with_name(path.name + ".lock"),
        os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
        0o600,
    )
    with _open_binary(descriptor, "rb") as lock:
        deadline = time.monotonic() + (_LOCK_TIMEOUT_SECONDS if timeout is None else timeout)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    msg = f"Timed out waiting for the lock on {path}"
                    raise TimeoutError(msg) from None
                time.sleep(_LOCK_POLL_SECONDS)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def require_posix() -> None:
    """Keep the original MCP settings error on non-POSIX hosts."""
    if os.name != "posix":
        msg = "MCP configuration management requires POSIX file locking"
        raise OSError(msg)
