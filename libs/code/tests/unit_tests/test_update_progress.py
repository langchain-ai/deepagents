"""Tests for the startup auto-update progress line."""

from __future__ import annotations

import io

import pytest
from rich.console import Console

from deepagents_code._update_progress import (
    UpgradeProgress,
    render_progress_line,
    upgrade_progress_line,
)
from deepagents_code.config import ASCII_GLYPHS, UNICODE_GLYPHS

# Trimmed from a real `uv tool install -U` log.
UV_OUTPUT = """\
Resolved 173 packages in 1.03s
Downloading cryptography (3.8MiB)
Downloading langgraph-api-core-bin (14.9MiB)
Downloading tiny (512KiB)
 Downloaded tiny
 Downloaded cryptography
 Downloaded langgraph-api-core-bin
Prepared 60 packages in 18.48s
Uninstalled 60 packages in 1.01s
 - packaging==26.3
 + packaging==26.4
Installed 60 packages in 176ms
Installed 2 executables: dcode, deepagents-code
""".splitlines()


def _feed_until(progress: UpgradeProgress, stop: str) -> None:
    for line in UV_OUTPUT:
        progress.feed(line)
        if line == stop:
            return


class TestUpgradeProgress:
    def test_starts_resolving(self) -> None:
        assert UpgradeProgress().phase == "resolving"

    def test_resolved_without_downloads_is_preparing(self) -> None:
        progress = UpgradeProgress()
        progress.feed(UV_OUTPUT[0])
        assert progress.phase == "preparing"
        assert progress.mib_total == 0

    def test_tracks_download_bytes(self) -> None:
        progress = UpgradeProgress()
        _feed_until(progress, " Downloaded cryptography")
        assert progress.phase == "downloading"
        assert progress.mib_total == pytest.approx(3.8 + 14.9 + 0.5)
        assert progress.mib_done == pytest.approx(3.8 + 0.5)

    def test_install_phase_after_prepared(self) -> None:
        progress = UpgradeProgress()
        for line in UV_OUTPUT:
            progress.feed(line)
        assert progress.phase == "installing"
        assert progress.mib_done == pytest.approx(progress.mib_total)

    def test_resolved_resets_downloads_for_next_command(self) -> None:
        progress = UpgradeProgress()
        _feed_until(progress, " Downloaded tiny")
        progress.feed("Resolved 10 packages in 0.2s")
        assert progress.phase == "preparing"
        assert progress.mib_total == 0

    def test_ignores_unrecognized_lines(self) -> None:
        progress = UpgradeProgress()
        progress.feed("Collecting deepagents-code")
        progress.feed("warning: something [bold]odd[/bold]")
        assert progress.phase == "resolving"


class TestRenderProgressLine:
    def test_download_bar(self) -> None:
        progress = UpgradeProgress()
        _feed_until(progress, " Downloaded cryptography")
        line = render_progress_line(
            progress, frame="⠹", elapsed=12.7, glyphs=UNICODE_GLYPHS
        )
        # 4.3 of 19.2 MiB fills 4 of 20 cells.
        assert line.plain == f"⠹ Downloading {'━' * 4}{'─' * 16}  4.3/19.2 MiB · 12s"

    def test_ascii_glyphs(self) -> None:
        progress = UpgradeProgress()
        _feed_until(progress, " Downloaded cryptography")
        line = render_progress_line(
            progress, frame="(-)", elapsed=3, glyphs=ASCII_GLYPHS
        )
        assert line.plain == f"(-) Downloading {'=' * 4}{'-' * 16}  4.3/19.2 MiB | 3s"
        assert line.plain.isascii()

    def test_non_download_phase_shows_label_only(self) -> None:
        progress = UpgradeProgress()
        for line in UV_OUTPUT:
            progress.feed(line)
        line = render_progress_line(
            progress, frame="⠋", elapsed=21.4, glyphs=UNICODE_GLYPHS
        )
        assert line.plain == "⠋ Installing… · 21s"


class TestUpgradeProgressLine:
    def test_non_terminal_yields_no_callback(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=False)
        with upgrade_progress_line(console) as on_progress:
            assert on_progress is None
        assert buffer.getvalue() == ""

    def test_terminal_line_is_transient(self) -> None:
        buffer = io.StringIO()
        console = Console(file=buffer, force_terminal=True, width=80)
        with upgrade_progress_line(console) as on_progress:
            assert on_progress is not None
            for line in UV_OUTPUT:
                on_progress(line)
            console.print("notice above the line")
        output = buffer.getvalue()
        notice_at = output.index("notice above the line")
        # `Live` also redraws on a background timer, so a frame may land before
        # the notice. What matters is that the line is redrawn below it.
        assert notice_at < output.rindex("Installing")
        # Transient: the final frame is erased (cursor up + clear line).
        assert output.endswith("\x1b[1A\x1b[2K")

    def test_stderr_writes_through_lazy_console_proxy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Startup passes the lazy `config.console`; `Live` wraps stderr in it."""
        import sys

        from deepagents_code import config

        buffer = io.StringIO()
        real = Console(file=buffer, force_terminal=True, width=80)
        monkeypatch.setattr(config, "_console_instance", real)
        with upgrade_progress_line(config.console) as on_progress:
            assert on_progress is not None
            print("stderr notice", file=sys.stderr)  # noqa: T201
        assert "stderr notice" in buffer.getvalue()
