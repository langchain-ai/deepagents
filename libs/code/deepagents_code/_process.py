"""Process cleanup shared by hooks and shell commands."""

from __future__ import annotations

import asyncio
import ctypes
import ntpath
from contextlib import suppress
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asyncio.subprocess import Process

_TASKKILL_WAIT_TIMEOUT = 2.0


async def terminate_windows_tree(process: Process) -> None:
    """Kill a Windows process and everything it started.

    Killing only the root is not enough for a shell command: `cmd.exe` exits
    while the program it launched keeps running. Falls back to killing the root
    alone when `taskkill` is unavailable or fails. Does not reap `process`.

    Args:
        process: Root of the tree to kill.
    """
    if process.pid is None:
        return
    taskkill_path = _windows_taskkill_path()
    taskkill = None
    if taskkill_path is not None:
        with suppress(OSError):
            taskkill = await asyncio.create_subprocess_exec(
                taskkill_path,
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
    if taskkill is not None:
        try:
            returncode = await asyncio.wait_for(
                taskkill.wait(),
                timeout=_TASKKILL_WAIT_TIMEOUT,
            )
        except TimeoutError:
            with suppress(OSError):
                taskkill.kill()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(
                    taskkill.wait(),
                    timeout=_TASKKILL_WAIT_TIMEOUT,
                )
        else:
            if returncode == 0:
                return
    if process.returncode is None:
        with suppress(OSError):
            process.kill()


def _windows_taskkill_path() -> str | None:
    try:
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            return None
        kernel32 = win_dll("kernel32", use_last_error=True)
        get_system_directory = kernel32.GetSystemDirectoryW
        get_system_directory.argtypes = [ctypes.c_wchar_p, ctypes.c_uint]
        get_system_directory.restype = ctypes.c_uint
        size = 260
        while True:
            buffer = ctypes.create_unicode_buffer(size)
            length = get_system_directory(buffer, size)
            if length == 0:
                return None
            if length < size:
                return ntpath.join(buffer.value, "taskkill.exe")
            size = length + 1
    except AttributeError, OSError, TypeError, ValueError:
        return None
