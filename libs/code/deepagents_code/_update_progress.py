"""Live progress line for the startup auto-update install.

The install runs `uv tool install` before the TUI starts. On a slow connection it
can take tens of seconds, during which the terminal used to print nothing after
`Updating dcode ...`. This module turns uv's output lines into a single
self-replacing status line: a spinner, the current phase, and a download bar
measured in the wheel sizes uv announces.
"""

from __future__ import annotations

import re
import threading
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from rich.console import Console
    from rich.text import Text

    from deepagents_code.config import Glyphs

UpgradePhase = Literal["resolving", "preparing", "downloading", "installing"]

_PHASE_LABELS: dict[UpgradePhase, str] = {
    "resolving": "Resolving",
    "preparing": "Preparing",
    "downloading": "Downloading",
    "installing": "Installing",
}

_DOWNLOADING = re.compile(r"^\s*Downloading (\S+) \(([\d.]+)\s?(B|KiB|MiB|GiB)\)")
_DOWNLOADED = re.compile(r"^\s*Downloaded (\S+)\s*$")
_MIB_PER_UNIT = {"B": 1 / (1024 * 1024), "KiB": 1 / 1024, "MiB": 1.0, "GiB": 1024.0}

_BAR_WIDTH = 20
_REFRESH_PER_SECOND = 10
"""Matches the 0.1s cadence of the TUI's `LoadingWidget` spinner."""


class UpgradeProgress:
    """Install phase and download totals parsed from uv's output lines.

    Only large wheels get `Downloading <name> (<size>)` lines from uv, but those
    dominate install time, so the byte total tracks the wait well. Unrecognized
    lines are ignored, so other installers simply leave the phase at
    `resolving`.
    """

    def __init__(self) -> None:
        """Start in the resolving phase with no downloads."""
        self.phase: UpgradePhase = "resolving"
        self._sizes: dict[str, float] = {}
        self._done: set[str] = set()

    def feed(self, line: str) -> None:
        """Advance state from one line of installer output."""
        if match := _DOWNLOADING.match(line):
            self.phase = "downloading"
            self._sizes[match[1]] = float(match[2]) * _MIB_PER_UNIT[match[3]]
        elif match := _DOWNLOADED.match(line):
            self._done.add(match[1])
        elif line.startswith("Resolved "):
            # A migration can run more than one uv command; each starts over.
            self.phase = "preparing"
            self._sizes.clear()
            self._done.clear()
        elif line.startswith(("Prepared ", "Uninstalled ", "Installed ")):
            self.phase = "installing"

    @property
    def mib_total(self) -> float:
        """Total size of the announced downloads, in MiB."""
        return sum(self._sizes.values())

    @property
    def mib_done(self) -> float:
        """Size of the announced downloads that finished, in MiB."""
        return sum(size for name, size in self._sizes.items() if name in self._done)


def render_progress_line(
    progress: UpgradeProgress, *, frame: str, elapsed: float, glyphs: Glyphs
) -> Text:
    """Render the status line for the current install state.

    Args:
        progress: Parsed install state.
        frame: Spinner frame to show.
        elapsed: Seconds since the install started.
        glyphs: Charset-appropriate glyphs.

    Returns:
        A single line such as
            `⠹ Downloading ━━━━━━━━━━──────────  24.8/33.7 MiB · 12s`.
    """
    from rich.text import Text

    from deepagents_code import theme
    from deepagents_code.formatting import format_duration

    line = Text.assemble((frame, theme.SPINNER), " ", _PHASE_LABELS[progress.phase])
    total = progress.mib_total
    if progress.phase == "downloading" and total > 0:
        done = progress.mib_done
        filled = min(_BAR_WIDTH, int(done / total * _BAR_WIDTH))
        line.append(" ")
        line.append(glyphs.box_horizontal_heavy * filled, style=theme.SPINNER)
        line.append(glyphs.box_horizontal * (_BAR_WIDTH - filled), style="dim")
        line.append(f"  {done:.1f}/{total:.1f} MiB", style="dim")
    else:
        line.append(glyphs.ellipsis)
    line.append(
        f" {glyphs.separator} {format_duration(int(elapsed))}",
        style="dim",
    )
    return line


@contextmanager
def upgrade_progress_line(
    console: Console,
) -> Iterator[Callable[[str], None] | None]:
    """Show a live progress line while the install runs.

    The line is transient: it is erased on exit, so the caller's existing
    success/failure output follows `Update log: ...` exactly as before. Messages
    printed through *console* meanwhile land above the line.

    Args:
        console: Console the auto-update writes to.

    Yields:
        A callback to pass as `perform_upgrade(progress=...)`, or `None` when
            *console* is not an interactive terminal, so redirected output keeps
            its plain lines.
    """
    if not console.is_terminal or console.is_dumb_terminal:
        yield None
        return

    from rich.live import Live

    from deepagents_code.config import get_glyphs
    from deepagents_code.tui.widgets.loading import Spinner

    progress = UpgradeProgress()
    spinner = Spinner()
    glyphs = get_glyphs()
    # `Live` renders on its own thread while the install feeds lines here.
    lock = threading.Lock()
    start = time.monotonic()

    def on_line(line: str) -> None:
        with lock:
            progress.feed(line)

    def render() -> Text:
        with lock:
            return render_progress_line(
                progress,
                frame=spinner.next_frame(),
                elapsed=time.monotonic() - start,
                glyphs=glyphs,
            )

    with Live(
        console=console,
        get_renderable=render,
        refresh_per_second=_REFRESH_PER_SECOND,
        transient=True,
    ):
        yield on_line
