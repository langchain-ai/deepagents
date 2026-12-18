# /// script
# requires-python = ">=3.11"
# dependencies = ["pyte==0.8.2"]
# ///
"""Measure TUI flicker and lag by recording dcode's terminal output.

Screen recordings are slow to review and hide frames that last only a few
milliseconds. This script instead runs dcode in a pseudo-terminal, saves every
write with a timestamp, and then rebuilds what the terminal showed after each
paint.

Two subcommands:

    # Record startup, then switch to another thread with the /threads picker.
    uv run scripts/record_frames.py record out.jsonl --switch-to <THREAD_ID> \
        -- dcode -r <OTHER_THREAD_ID>

    # Print one line per distinct visible state, timed from the switch.
    uv run scripts/record_frames.py replay out.jsonl

    # Print the full screen for every state between two timestamps (seconds).
    uv run scripts/record_frames.py replay out.jsonl --dump 4.0 5.0

Without `--switch-to`, `record` captures startup only. Compare two builds by
recording each with the same arguments and diffing the `replay` output.

Textual ends each paint with a synchronized-output marker, so a frame is the
screen at each marker. A display refreshes about every 8 ms, and only the last
frame in each refresh is ever visible, so `replay` keeps one frame per 1/120 s.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import sys
import termios
import time
from pathlib import Path

import pyte  # ty: ignore[unresolved-import]  # installed by `uv run` from the script header

SYNC_START = b"\x1b[?2026h"
SYNC_END = b"\x1b[?2026l"
SYNC_MARKERS = re.compile(rb"(\x1b\[\?2026[hl])")
TICK = 1 / 120
THREAD_RE = re.compile(r"thread:\s+([0-9a-f]{8})")


class Session:
    """A dcode process attached to a pseudo-terminal, with a write log."""

    def __init__(self, command: list[str], cwd: str, cols: int, rows: int) -> None:
        """Start `command` in `cwd` on a `cols` x `rows` terminal."""
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor")
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                os.chdir(cwd)
                os.execvpe(command[0], command, env)
            finally:
                os._exit(127)
        size = struct.pack("HHHH", rows, cols, 0, 0)
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, size)
        os.kill(self.pid, signal.SIGWINCH)
        self.start = time.monotonic()
        self.events: list[dict] = [{"kind": "size", "cols": cols, "rows": rows}]
        self.output = bytearray()

    def now(self) -> float:  # noqa: D102
        return time.monotonic() - self.start

    def pump(self, seconds: float) -> None:
        """Read output for `seconds`, logging each write."""
        end = time.monotonic() + seconds
        while (remaining := end - time.monotonic()) > 0:
            ready, _, _ = select.select([self.fd], [], [], min(remaining, 0.05))
            if not ready:
                continue
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                return
            if not data:
                return
            self.events.append({"t": self.now(), "kind": "out", "data": data.hex()})
            self.output.extend(data)

    def send(self, keys: str, label: str) -> None:
        """Write `keys` to the terminal and log them under `label`."""
        self.events.append({"t": self.now(), "kind": "key", "label": label})
        with contextlib.suppress(OSError):  # The process already exited.
            os.write(self.fd, keys.encode())

    def type(self, text: str, delay: float) -> None:
        """Type `text` one key at a time, reading output between keys."""
        for char in text:
            self.send(char, "type")
            self.pump(delay)

    def wait_for(self, needle: bytes, timeout: float) -> bool:
        """Read output until `needle` appears.

        Returns:
            Whether `needle` appeared before `timeout` seconds passed.
        """
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.pump(0.1)
            if needle in self.output[-200_000:]:
                return True
        return False

    def close(self) -> None:
        """Quit with two ctrl-d presses, then terminate if still running."""
        for _ in range(2):
            self.send("\x04", "ctrl-d")
            self.pump(1.5)
        with contextlib.suppress(ProcessLookupError):
            os.kill(self.pid, signal.SIGTERM)


def record(args: argparse.Namespace) -> None:
    """Run the `record` subcommand."""
    if not args.command:
        sys.exit("record: pass the dcode command after `--`")
    session = Session(args.command, args.cwd, args.cols, args.rows)
    # The banner shows the MCP tool count once startup finishes. Keys sent
    # before then can be dropped, so a timeout makes the recording unreliable.
    if not session.wait_for(b" tools", args.startup_timeout):
        print(
            "record: MCP tool count never appeared; keys may have been dropped",
            file=sys.stderr,
        )
    session.pump(args.settle)
    if args.switch_to:
        session.type("/threads", 0.02)
        session.pump(0.3)
        session.send("\r", "open-picker")
        session.pump(2)
        session.type(args.switch_to[:8], 0.03)
        session.pump(1.5)
        session.send("\r", "enter")
        session.pump(args.after)
    session.close()
    with Path(args.out).open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(event) + "\n" for event in session.events)
    print(f"wrote {len(session.events)} events to {args.out}", file=sys.stderr)


def load_frames(path: str) -> tuple[list[tuple[float, list[str]]], list]:
    """Rebuild the visible screen after each paint, one per display refresh.

    Returns:
        The distinct `(time, screen lines)` frames, and the `(time, label)` keys.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    size = next(event for event in events if event["kind"] == "size")
    screen = pyte.Screen(size["cols"], size["rows"])
    stream = pyte.ByteStream(screen)
    per_tick: dict[int, tuple[float, list[str]]] = {}
    keys: list[tuple[float, str]] = []
    in_sync = False
    pending = b""
    for event in events:
        if event["kind"] == "key":
            keys.append((event["t"], event["label"]))
        if event["kind"] != "out":
            continue
        data = pending + bytes.fromhex(event["data"])
        pending = b""
        last_escape = data.rfind(b"\x1b")
        if last_escape >= 0 and SYNC_END[:-1].startswith(data[last_escape:]):
            data, pending = data[:last_escape], data[last_escape:]
        t = event["t"]
        for part in filter(None, SYNC_MARKERS.split(data)):
            if part == SYNC_START:
                in_sync = True
                continue
            if part == SYNC_END:
                in_sync = False
            else:
                stream.feed(part)
            if not in_sync:
                per_tick[int(t / TICK)] = (t, list(screen.display))
    distinct: list[tuple[float, list[str]]] = []
    for t, lines in (per_tick[tick] for tick in sorted(per_tick)):
        if not distinct or distinct[-1][1] != lines:
            distinct.append((t, lines))
    return distinct, keys


def describe(lines: list[str]) -> str:
    """Summarize the screen elements that usually flicker during a switch.

    Returns:
        One line of `name=value` flags plus the first non-blank body line.
    """
    text = "\n".join(lines)
    body = [line.strip(" │") for line in lines[3:-4]]
    nonblank = [line for line in body if line.strip()]
    thread = THREAD_RE.search(text)
    if "loading…" in text:
        mcp = "load"
    elif " tools" in text:
        mcp = "count"
    else:
        mcp = "-"

    def flag(*needles: str) -> str:
        return "Y" if any(needle in text for needle in needles) else "-"

    fields = [
        f"rows={len(nonblank):2d}",
        f"banner={flag('tracing:')}",
        f"thread={thread.group(1) if thread else '--------'}",
        f"mcp={mcp}",
        f"cache_bar={flag('Prompt cache expired at')}",
        f"spinner={flag('Loading thread')}",
        f"resumed={flag('Resumed thread:')}",
        f"previous={flag('Previous thread:')}",
    ]
    first = next((line.strip()[:50] for line in nonblank), "")
    return " ".join(fields) + f" | {first}"


def replay(args: argparse.Namespace) -> None:
    """Run the `replay` subcommand."""
    frames, keys = load_frames(args.recording)
    if args.dump:
        t0, t1 = args.dump
        for t, lines in frames:
            if t0 <= t <= t1:
                print(f"===== t={t:.3f}")
                print("\n".join(line.rstrip() for line in lines))
        return
    switch = next((t for t, label in keys if label == "enter"), None)
    if switch is None:
        print(f"{len(frames)} distinct frames; times are from launch")
    else:
        print(f"switch at {switch:.3f}s; {len(frames)} distinct frames")
    previous = None
    for t, lines in frames:
        summary = describe(lines)
        if summary == previous:
            continue
        previous = summary
        if switch is not None and t >= switch - 0.05:
            stamp = f"{(t - switch) * 1000:+7.0f}ms"
        else:
            stamp = f"{t:7.2f}s "
        print(f"{stamp} {summary}")


def main() -> None:  # noqa: D103
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)

    rec = sub.add_parser("record", help="run dcode in a PTY and log its output")
    rec.add_argument("out", help="path of the JSONL recording to write")
    rec.add_argument("--switch-to", help="thread ID to open with /threads")
    rec.add_argument("--cwd", default=".", help="directory to run dcode in")
    rec.add_argument("--cols", type=int, default=140)
    rec.add_argument("--rows", type=int, default=45)
    rec.add_argument("--startup-timeout", type=float, default=60.0)
    rec.add_argument(
        "--settle", type=float, default=3.0, help="seconds to wait after startup"
    )
    rec.add_argument(
        "--after", type=float, default=8.0, help="seconds to record after a switch"
    )
    rec.set_defaults(func=record)

    rep = sub.add_parser("replay", help="print the visible states in a recording")
    rep.add_argument("recording")
    rep.add_argument(
        "--dump", nargs=2, type=float, metavar=("T0", "T1"), help="print full screens"
    )
    rep.set_defaults(func=replay)

    # Split on `--` by hand: argparse.REMAINDER would also swallow options
    # that come after the positional `out`.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1 :]
    args.func(args)


if __name__ == "__main__":
    main()
