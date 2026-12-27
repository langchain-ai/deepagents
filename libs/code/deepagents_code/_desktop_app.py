"""Hand a link to a desktop app installed on this machine."""

from __future__ import annotations

import asyncio
import logging
import sys

logger = logging.getLogger(__name__)

_OPEN = "/usr/bin/open"
"""macOS's launcher, by full path so a `PATH` entry cannot stand in for it."""

_PATIENCE = 5.0
"""Seconds to wait for macOS to find the app and pass it the link."""


def supported() -> bool:
    """Say whether this machine can hand a link to a chosen desktop app.

    Returns:
        `True` on macOS, the only system with a launcher that takes both an app
            and a link.
    """
    return sys.platform == "darwin"


async def open_link(bundle: str, url: str) -> bool:
    """Ask macOS to open a link in one app, starting the app if needed.

    Args:
        bundle: The app's bundle identifier.
        url: The link to hand over.

    Returns:
        Whether macOS found the app and passed it the link.
    """
    try:
        launcher = await asyncio.create_subprocess_exec(
            _OPEN,
            "-b",
            bundle,
            url,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        logger.warning("Could not run %s", _OPEN, exc_info=True)
        return False
    try:
        return await asyncio.wait_for(launcher.wait(), timeout=_PATIENCE) == 0
    except TimeoutError:
        launcher.kill()
        await launcher.wait()
        return False
