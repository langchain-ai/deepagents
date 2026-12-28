"""Unit tests for main entry point."""

import asyncio
import json
import os
import select
import signal
import sys
from contextlib import contextmanager
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from prompt_toolkit.layout import Layout

from deepagents_code._env_vars import (
    DEBUG,
    EXPERIMENTAL,
    INVOKED_AS,
    LAUNCH_TERM_PROGRAM,
    RESUME_TERM_PROGRAM,
)
from deepagents_code._invocation import invoked_name
from deepagents_code.app import (
    AppResult,
    DeepAgentsApp,
    TextualAppError,
    _discard_terminal_input,
    run_textual_app,
)
from deepagents_code.config import reset_langsmith_url_cache
from deepagents_code.main import (
    _REPEAT_SIGNAL_WINDOW,
    _UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE,
    _auto_install_ripgrep_cli,
    _handle_termination_signal,
    _install_termination_signal_handlers,
    _make_stdio_encoding_safe,
    _print_session_stats,
    _render_teardown_thread_hints,
    _restart_current_process,
    _run_startup_auto_update,
    _should_check_teardown_thread,
    check_optional_tools,
    cli_main,
    format_tool_warning_cli,
    run_textual_cli_async,
)
from deepagents_code.mcp_tools import (
    DiscoveredMCPConfig,
    MCPConfigScope,
    ProjectServerSummary,
)
from deepagents_code.model_config import ModelConfig
from deepagents_code.update_check import update_install_lock

# Most unit tests set `DEEPAGENTS_CODE_NO_UPDATE_CHECK=1` and patch
# `is_update_check_enabled()` to avoid accidental PyPI/DNS work. This module
# tests startup update behavior itself, so each test must control those values.
pytestmark = pytest.mark.self_managed_update_check


def _project_mcp_source(path: Path, project_root: Path) -> DiscoveredMCPConfig:
    """Build an explicitly project-scoped discovery fixture."""
    return DiscoveredMCPConfig(path, MCPConfigScope.PROJECT, project_root)


class TestTerminationSignalHandling:
    """Tests for terminating-signal cleanup wiring."""

    def test_windows_does_not_install_termination_signal_handlers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Windows skips the POSIX-only SIGHUP API."""
        monkeypatch.setattr("deepagents_code.main.sys.platform", "win32")
        install = MagicMock()
        monkeypatch.setattr("deepagents_code.main.signal.signal", install)

        _install_termination_signal_handlers()

        install.assert_not_called()

    @pytest.fixture
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
        """Start with no signal received, and let the test set the time."""
        clock = SimpleNamespace(now=1000.0)
        monkeypatch.setattr("deepagents_code.main._termination_signal_at", None)
        # Replace the module's `time` name, not `time.monotonic` itself, which
        # the event loop and pytest also read.
        monkeypatch.setattr(
            "deepagents_code.main.time", SimpleNamespace(monotonic=lambda: clock.now)
        )
        return clock

    @pytest.mark.usefixtures("clock")
    def test_first_signal_exits_with_the_signal_exit_code(self) -> None:
        with pytest.raises(SystemExit) as exit_info:
            _handle_termination_signal(signal.SIGTERM, None)

        assert exit_info.value.code == 128 + signal.SIGTERM

    def test_repeat_right_after_the_first_signal_is_ignored(
        self, clock: SimpleNamespace
    ) -> None:
        """A repeat must not interrupt the unwind that the first one began.

        A second `SystemExit` at that point escapes `asyncio.run` while it
        cancels tasks, so the app never shuts down.
        """
        with pytest.raises(SystemExit):
            _handle_termination_signal(signal.SIGHUP, None)

        clock.now += 0.001
        _handle_termination_signal(signal.SIGHUP, None)
        clock.now += _REPEAT_SIGNAL_WINDOW / 2
        _handle_termination_signal(signal.SIGTERM, None)

    def test_later_signal_still_interrupts_a_slow_teardown(
        self, clock: SimpleNamespace
    ) -> None:
        with pytest.raises(SystemExit):
            _handle_termination_signal(signal.SIGTERM, None)
        clock.now += 0.001
        _handle_termination_signal(signal.SIGTERM, None)

        # The window is measured from the signal that began the unwind, so an
        # ignored repeat does not extend it.
        clock.now += _REPEAT_SIGNAL_WINDOW
        with pytest.raises(SystemExit) as exit_info:
            _handle_termination_signal(signal.SIGTERM, None)

        assert exit_info.value.code == 128 + signal.SIGTERM


class TestMakeStdioEncodingSafe:
    """Tests for `_make_stdio_encoding_safe`."""

    def test_cp1252_stream_survives_unicode_glyphs(self):
        """Unencodable glyphs degrade to "?" instead of raising."""
        buffer = BytesIO()
        stream = TextIOWrapper(buffer, encoding="cp1252")
        with patch.object(sys, "stdout", stream), patch.object(sys, "stderr", stream):
            _make_stdio_encoding_safe()
            sys.stdout.write("✓ Server ready")
            sys.stdout.flush()

        assert buffer.getvalue() == b"? Server ready"

    def test_stream_encoding_is_preserved(self):
        """Only the error handler changes; the encoding stays untouched."""
        buffer = BytesIO()
        stream = TextIOWrapper(buffer, encoding="cp1252")
        with patch.object(sys, "stdout", stream), patch.object(sys, "stderr", stream):
            _make_stdio_encoding_safe()

        assert stream.encoding == "cp1252"
        assert stream.errors == "replace"

    def test_non_reconfigurable_stream_is_left_alone(self):
        """Streams without `reconfigure` (e.g. StringIO) do not raise."""
        stream = StringIO()
        with patch.object(sys, "stdout", stream), patch.object(sys, "stderr", stream):
            _make_stdio_encoding_safe()

        assert not stream.closed

    def test_streams_handled_independently(self):
        """A non-reconfigurable stdout must not stop stderr from being hardened.

        In quiet mode `run_non_interactive` routes glyph-emitting output to
        stderr, so a per-stream `continue` (not `break`/`return`) is
        load-bearing: skipping stdout must still leave stderr reconfigured.
        """
        stdout = StringIO()  # no `reconfigure` -> skipped
        stderr = TextIOWrapper(BytesIO(), encoding="cp1252")
        with patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
            _make_stdio_encoding_safe()

        assert stderr.errors == "replace"
        assert not stdout.closed

    def test_closed_stream_is_swallowed(self):
        """A closed stream raises `ValueError` on reconfigure; swallowed, no crash."""
        stream = TextIOWrapper(BytesIO(), encoding="cp1252")
        stream.close()
        with (
            patch.object(sys, "stdout", stream),
            patch.object(sys, "stderr", StringIO()),
        ):
            _make_stdio_encoding_safe()  # must not raise

        assert stream.closed

    def test_duck_typed_reconfigure_typeerror_is_swallowed(self):
        """A `reconfigure` with an incompatible signature must not crash the run."""
        # This `reconfigure` takes no args, so calling it with `errors=` raises
        # `TypeError` — the failure mode a non-stdlib stream wrapper (e.g. a
        # capture/tee library) could exhibit. The guard must not propagate it.
        stream = SimpleNamespace(reconfigure=lambda: None)
        with patch.object(sys, "stdout", stream), patch.object(sys, "stderr", stream):
            _make_stdio_encoding_safe()  # must not raise

        assert hasattr(stream, "reconfigure")


class TestStartupAutoUpdate:
    """Tests for startup auto-update behavior."""

    @pytest.fixture(autouse=True)
    def _no_prerelease_lookup(self) -> Iterator[None]:
        """Stub the pre-release dependency lookup for startup tests.

        The startup auto-update path calls `release_requires_prereleases`
        (e.g. in the restart-loop guard) with `latest`. Unstubbed, that reads
        the real host cache and falls through to a live PyPI request, which is
        non-hermetic and would hit the network under a bare `pytest` run. Pin it
        to `False`; the function's own behavior is covered in `test_update_check`.
        """
        with patch(
            "deepagents_code.update_check.release_requires_prereleases",
            return_value=False,
        ):
            yield

    @pytest.fixture(autouse=True)
    def _ack_auto_update_default(self) -> Iterator[None]:
        """Treat the auto-update default as already acknowledged.

        These tests exercise the install/restart path; the one-time migration
        notice is covered in `TestAutoUpdateDefaultMigration`.
        """
        with patch(
            "deepagents_code.update_check.should_announce_auto_update_default",
            return_value=False,
        ):
            yield

    @pytest.fixture(autouse=True)
    def _no_shadowed_dcode(self) -> Iterator[None]:
        """Default to "no PATH shadow detected" for the success-path tests.

        Without this, every successful-upgrade test would run the real
        `detect_shadowed_dcode` against the host filesystem. That's
        hermetic only by accident — the test runner's editable install
        currently short-circuits at `detect_install_method() != "uv"` — but
        a uv-tool-managed Python or CI image that does match would silently
        add an extra warning line to every "successful update" test. Pin to
        `None` here so the contract being tested is "shadow path is opt-in";
        the dedicated shadow-present test below patches it explicitly.

        Patches at the source module rather than `deepagents_code.main`
        because `_run_startup_auto_update` lazy-imports it inside the
        function.
        """
        with patch(
            "deepagents_code.update_check.detect_shadowed_dcode",
            return_value=None,
        ):
            yield

    @staticmethod
    def _restart_asserting_sentinel(**_kwargs: object) -> None:
        """Stand in for the re-exec, pinning the sentinel *at* the restart.

        The loop guard in `_run_startup_auto_update` is keyed on
        `DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE` surviving `os.execv` into the
        next generation. Asserting on `os.environ` after the call cannot tell
        "set, then popped" from "never set", so the check has to happen inside
        the restart. Without it, deleting the assignment outright leaves every
        test in this class green.

        Raises:
            SystemExit: Always, standing in for process replacement.
        """
        assert os.environ["DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE"] == "9.9.9"
        raise SystemExit(0)

    def test_update_held_by_another_session_is_skipped(self) -> None:
        """A terminal that loses the update race launches on the old version.

        The install must not run, the process must not restart, and — because
        nothing actually failed — no failure cooldown may be recorded, or the
        winning session's upgrade would suppress this one's next few attempts.
        """
        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed"
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
            # Holds the lock the same way a second dcode process would. Taken
            # in-process for determinism, so it is `_UPDATE_INSTALL_THREAD_LOCK`
            # that refuses here; genuine cross-process exclusion is covered by
            # `TestUpdateInstallLock::test_other_process_is_refused_while_lock_is_held`.
            update_install_lock() as holding,
        ):
            assert holding is True
            _run_startup_auto_update(console)

        upgrade.assert_not_awaited()
        restart.assert_not_called()
        mark_failed.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Another dcode session is updating to v9.9.9" in printed

    def test_install_runs_while_holding_the_update_lock(self) -> None:
        """The install itself must be inside the lock, not merely after a check.

        Every other test here would still pass if the `with` block were shrunk
        to cover only the boolean check, which would leave the install entirely
        unguarded — the exact bug this lock exists to prevent. Re-entering from
        inside `perform_upgrade` proves the lock is held for the real work: the
        lock is not reentrant, so a held lock refuses.
        """
        console = MagicMock()
        held_during_install: list[bool] = []

        # Async to match the `perform_upgrade` it replaces, which is awaited.
        async def _record_lock_state(  # noqa: RUF029
            **_kwargs: object,
        ) -> tuple[bool, str, str | None]:
            with update_install_lock() as holding:
                held_during_install.append(holding)
            return True, "updated", "9.9.9"

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", _record_lock_state),
            patch("deepagents_code.update_check.clear_startup_auto_update_failure"),
            patch(
                "deepagents_code.update_check.detect_shadowed_dcode",
                return_value=None,
            ),
            patch("deepagents_code.main._restart_current_process"),
        ):
            _run_startup_auto_update(console)

        assert held_during_install == [False], (
            "the install ran without holding the update lock"
        )

    def test_update_lock_is_released_before_restart(self) -> None:
        """The lock must not survive into the re-exec.

        `os.execv` would drop it anyway — filelock's fd is non-inheritable under
        PEP 446 — but correctness here must not depend on the fd-inheritance
        behavior of a dependency, and the release also has to happen on the path
        where the restart raises and this process keeps running.
        """
        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))
        held_during_restart: list[bool] = []

        def _record_lock_state() -> None:
            with update_install_lock() as holding:
                held_during_restart.append(holding)
            raise SystemExit(0)

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=_record_lock_state,
            ),
            pytest.raises(SystemExit),
        ):
            _run_startup_auto_update(console)

        assert held_during_restart == [True]

    def test_disabled_update_does_not_check_pypi(self) -> None:
        """Disabled auto-update should not perform network or install work."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=False,
            ),
            patch("deepagents_code.update_check.get_cached_update_available") as check,
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
        ):
            _run_startup_auto_update(console)

        check.assert_not_called()
        upgrade.assert_not_called()

    def test_disabled_update_check_skips_cached_auto_update(self) -> None:
        """Disabled update checks should block cached startup auto-updates."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=False,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch("deepagents_code.update_check.get_cached_update_available") as check,
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        check.assert_not_called()
        upgrade.assert_not_called()
        restart.assert_not_called()

    def test_restart_uses_module_entrypoint(self) -> None:
        """Restart should reload package code from the updated environment."""
        with (
            patch.object(sys, "executable", "/tool/bin/python"),
            patch.object(sys, "argv", ["dcode", "--model", "openai:gpt-5.5"]),
            patch("os.execv", side_effect=SystemExit(0)) as execv,
            pytest.raises(SystemExit),
        ):
            _restart_current_process()

        execv.assert_called_once_with(
            "/tool/bin/python",
            ["/tool/bin/python", "-m", "deepagents_code", "--model", "openai:gpt-5.5"],
        )

    def test_restart_uses_upgraded_shim_when_provided(self) -> None:
        """A shadowed uv install must restart through its upgraded shim."""
        shim = Path("/home/user/.local/bin/dcode")
        with (
            patch.object(sys, "argv", ["dcode", "--model", "openai:gpt-5.5"]),
            patch("os.execv", side_effect=SystemExit(0)) as execv,
            pytest.raises(SystemExit),
        ):
            _restart_current_process(restart_path=shim)

        execv.assert_called_once_with(
            str(shim), [str(shim), "--model", "openai:gpt-5.5"]
        )

    def test_restart_carries_launch_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The `-m` re-exec drops argv[0], so the launch name goes via the env."""
        invoked_name.cache_clear()
        # Empty is treated as absent, and registering the key with monkeypatch
        # means the value the restart writes is cleaned up after the test.
        monkeypatch.setenv(INVOKED_AS, "")
        monkeypatch.setattr(sys, "executable", "/tool/bin/python")
        monkeypatch.setattr(sys, "argv", ["/home/user/.local/bin/abc"])
        with (
            patch("os.execv", side_effect=SystemExit(0)),
            pytest.raises(SystemExit),
        ):
            _restart_current_process()

        assert os.environ[INVOKED_AS] == "abc"

    def test_failure_with_notice_suppresses_generic_command(self) -> None:
        """A failure notice is printed and no conflicting command follows."""
        console = MagicMock()
        notice = "Python 3.14 is required; migrating [tool] environment."

        def install(
            *, on_notice: Callable[[str], None], **_kwargs: object
        ) -> tuple[bool, str, None]:
            on_notice(notice)
            return False, "pip exploded", None

        upgrade = AsyncMock(side_effect=install)

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch(
                "deepagents_code.update_check.upgrade_command",
                return_value="uv tool upgrade deepagents-code",
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed"
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        upgrade.assert_awaited_once()
        # Unregistered, so presence is unknown: migrating could break
        # sessions running in other terminals.
        assert upgrade.call_args.kwargs["allow_python_migration"] is False
        mark_failed.assert_called_once_with("9.9.9", deferred=False)
        restart.assert_not_called()
        console.print.assert_any_call(
            notice, markup=False, highlight=False, soft_wrap=True
        )
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        # The returned-failure branch ran, not the exception fallback.
        assert "see the message above" in printed
        assert "before startup" not in printed
        assert "Run manually" not in printed
        assert "pip exploded" not in printed

    def test_deferred_migration_continues_without_failure(self) -> None:
        """A deferral launches the current version and is not a failure."""
        console = MagicMock()

        def install(
            *,
            on_notice: Callable[[str], None],
            on_migration_deferred: Callable[[], None],
            **_kwargs: object,
        ) -> tuple[bool, str, None]:
            on_migration_deferred()
            on_notice("v9.9.9 requires migrating dcode to Python 3.14.")
            return False, "v9.9.9 requires migrating dcode to Python 3.14.", None

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=None,
            ),
            patch(
                "deepagents_code.update_check.perform_upgrade",
                AsyncMock(side_effect=install),
            ),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed",
                return_value=False,
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        # Recorded as a deferral, so the next launch retries the migration
        # once it is the only session instead of reporting a failure.
        mark_failed.assert_called_once_with("9.9.9", deferred=True)
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Continuing with v" in printed
        assert "failed" not in printed
        assert "Run manually" not in printed
        # A lost marker only repeats the deferral, which installs nothing.
        assert _UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE not in printed

    @staticmethod
    @contextmanager
    def _pending_migration(
        *, deferred_before: bool, sole: bool, upgrade: AsyncMock, windows: bool = False
    ) -> Iterator[MagicMock]:
        """Patch a launch with v9.9.9 available, optionally after a deferral.

        Yields:
            The `mark_startup_auto_update_failed` mock.
        """
        with (
            patch("deepagents_code.update_check._is_windows", return_value=windows),
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.startup_auto_update_was_deferred",
                return_value=deferred_before,
            ),
            patch("deepagents_code._session_lock.is_sole_session", return_value=sole),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=None,
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed"
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process"),
        ):
            yield mark_failed

    @pytest.mark.parametrize("deferred_before", [False, True])
    def test_sole_session_allows_migration(self, *, deferred_before: bool) -> None:
        """With no other session running, startup may migrate Python."""
        upgrade = AsyncMock(return_value=(False, "", None))

        with self._pending_migration(
            deferred_before=deferred_before, sole=True, upgrade=upgrade
        ):
            _run_startup_auto_update(MagicMock())

        upgrade.assert_awaited_once()
        assert upgrade.call_args.kwargs["allow_python_migration"] is True

    def test_deferred_migration_waits_while_other_sessions_run(self) -> None:
        """A deferred migration repeats its guidance without re-attempting."""
        console = MagicMock()
        upgrade = AsyncMock()

        with self._pending_migration(
            deferred_before=True, sole=False, upgrade=upgrade
        ) as mark_failed:
            _run_startup_auto_update(console)

        upgrade.assert_not_called()
        mark_failed.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "v9.9.9 needs a Python update. Nothing was installed." in printed
        assert "Quit every dcode session" in printed
        assert "Continuing with v" in printed
        assert "Updating dcode" not in printed
        assert "did not complete" not in printed

    def test_windows_deferral_does_not_create_update_log(self, tmp_path: Path) -> None:
        """A Windows uv update shows manual guidance without creating a log."""
        console = MagicMock()
        guidance = "On Windows, dcode cannot rebuild the environment it runs from."

        def defer(
            *,
            on_notice: Callable[[str], None],
            on_migration_deferred: Callable[[], None],
            **_kwargs: object,
        ) -> tuple[bool, str, None]:
            on_migration_deferred()
            on_notice(guidance)
            return False, guidance, None

        upgrade = AsyncMock(side_effect=defer)
        log_path = tmp_path / "update.log"
        with (
            self._pending_migration(
                deferred_before=True, sole=False, upgrade=upgrade, windows=True
            ) as mark_failed,
            patch(
                "deepagents_code.update_check.detect_install_method", return_value="uv"
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                side_effect=log_path.touch,
            ),
        ):
            _run_startup_auto_update(console)

        assert not log_path.exists()
        upgrade.assert_awaited_once()
        mark_failed.assert_called_once_with("9.9.9", deferred=True)
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert guidance in printed
        assert "needs a Python update" not in printed
        assert "Update log:" not in printed
        assert "Updating dcode" not in printed
        assert "Continuing with v" in printed

    def test_unverified_install_exits_instead_of_launching(self) -> None:
        """A changed but unverified environment stops startup instead of launching."""
        console = MagicMock()

        def install(
            *,
            on_notice: Callable[[str], None],
            on_unverified_install: Callable[[], None],
            **_kwargs: object,
        ) -> tuple[bool, str, None]:
            on_notice("Could not verify installation of v9.9.9.")
            on_unverified_install()
            return False, "Could not verify installation of v9.9.9.", None

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=None,
            ),
            patch(
                "deepagents_code.update_check.perform_upgrade",
                AsyncMock(side_effect=install),
            ),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed",
                return_value=True,
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
            pytest.raises(SystemExit) as exc_info,
        ):
            _run_startup_auto_update(console)

        assert exc_info.value.code == 1
        # The cooldown stops the next launch from repeating the install.
        mark_failed.assert_called_once_with("9.9.9", deferred=False)
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Continuing with" not in printed

    def test_unpersisted_failure_marker_warns_user(self) -> None:
        """An unwritable cooldown marker must be surfaced, not silently dropped."""
        console = MagicMock()
        upgrade = AsyncMock(return_value=(False, "pip exploded", None))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch(
                "deepagents_code.update_check.upgrade_command",
                return_value="uv tool upgrade deepagents-code",
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            # The marker write fails (e.g. a read-only state dir).
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed",
                return_value=False,
            ),
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "could not be recorded" in printed

    def test_exception_during_upgrade_warns_if_failure_marker_is_unpersisted(
        self,
    ) -> None:
        """A raised upgrade must warn when its cooldown marker cannot be saved."""
        console = MagicMock()
        upgrade = AsyncMock(side_effect=RuntimeError("uv wedged"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed",
                return_value=False,
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            # Must not raise: the fail-soft handler swallows and continues.
            _run_startup_auto_update(console)

        mark_failed.assert_called_once_with("9.9.9")
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Auto-update failed before startup" in printed
        assert "could not be recorded" in printed

    def test_recent_failure_cooldown_skips_startup_update(self) -> None:
        """A same-version startup failure cooldown must bypass repeat attempts."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.should_skip_startup_auto_update_after_failure",
                return_value=True,
            ) as should_skip,
            patch(
                "deepagents_code.update_check.upgrade_command",
                return_value="uv tool install -U deepagents-code",
            ),
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        should_skip.assert_called_once_with("9.9.9")
        upgrade.assert_not_called()
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "last attempt did not complete" in printed
        assert " update" in printed

    def test_editable_install_skips_update(self) -> None:
        """Editable installs must short-circuit before any PyPI/install work."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=True),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch("deepagents_code.update_check.get_cached_update_available") as check,
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
        ):
            _run_startup_auto_update(console)

        check.assert_not_called()
        upgrade.assert_not_called()

    def test_no_update_available_returns_early(self) -> None:
        """When already current, nothing is announced, installed, or restarted."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(False, None),
            ),
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        upgrade.assert_not_called()
        restart.assert_not_called()
        console.print.assert_not_called()

    def test_in_session_update_already_installed_skips(self) -> None:
        """An in-session `/update` already on disk must not re-upgrade.

        The cache reports a newer version than the baked-in `__version__`,
        but the on-disk install already satisfies it, so the upgrade and
        restart are skipped silently.
        """
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.is_installed_version_at_least",
                return_value=True,
            ),
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        upgrade.assert_not_called()
        restart.assert_not_called()
        console.print.assert_not_called()

    def test_debug_update_skips_install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """DEBUG_UPDATE announces the update but skips the actual install."""
        console = MagicMock()
        monkeypatch.setenv("DEEPAGENTS_CODE_DEBUG_UPDATE", "1")

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        upgrade.assert_not_called()
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "debug mode" in printed

    def test_unexpected_error_does_not_block_startup(self) -> None:
        """An error in the update machinery must never block launch."""
        console = MagicMock()

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                side_effect=RuntimeError("boom"),
            ),
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            # Must swallow the error rather than propagate it.
            _run_startup_auto_update(console)

        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Auto-update failed before startup" in printed

    def test_restart_loop_guard_skips_repeat_upgrade(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A re-exec that did not change the version must not re-upgrade."""
        console = MagicMock()
        # Simulate the sentinel set by the prior generation before its restart.
        monkeypatch.setenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", "9.9.9")

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.upgrade_command",
                return_value="uv tool upgrade deepagents-code",
            ),
            patch("deepagents_code.update_check.perform_upgrade") as upgrade,
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        upgrade.assert_not_called()
        restart.assert_not_called()
        # Sentinel is consumed so a genuine future update is not suppressed.
        assert os.environ.get("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE") is None
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "restart loop" in printed

    def test_restart_failure_after_successful_install_exits(self) -> None:
        """A successful install with a failed re-exec must exit, not launch.

        The install already replaced the site-packages this process imports
        from, so launching would mix pre-upgrade modules with post-upgrade ones
        — the splash would report the old version and a renamed constant would
        raise `ImportError`. Exiting `0` with a relaunch hint is the only safe
        outcome, and must not be worded as an update failure.
        """
        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed"
            ) as mark_failed,
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=OSError("exec failed"),
            ) as restart,
            pytest.raises(SystemExit) as exit_info,
        ):
            _run_startup_auto_update(console)

        assert exit_info.value.code == 0
        restart.assert_called_once_with()
        # Sentinel is dropped since the restart did not happen.
        assert os.environ.get("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE") is None
        # Exiting means no sentinel reaches a next generation, so the
        # `restarted_for` loop guard can never fire for this path. The cooldown
        # is the only thing stopping a no-op-but-successful upgrade paired with
        # a persistently failing `os.execv` from re-upgrading and re-exiting on
        # every launch, which would make the TUI permanently unreachable.
        mark_failed.assert_called_once_with("9.9.9")
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "automatic restart could not run" in printed
        assert "Updated to v9.9.9" in printed
        assert "Auto-update failed" not in printed
        # The relaunch hint is the entire point of the message; without a
        # command name the user is told to "run again" with nothing to run.
        assert "again to start on v9.9.9" in printed

    def test_shadowed_windows_install_resolves_upgraded_executable(self) -> None:
        """A shadowed Windows `.cmd` must re-exec uv's `dcode.exe` shim."""
        from deepagents_code.update_check import ShadowedDcode

        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))
        shadow = ShadowedDcode(
            shadowing_bin=Path("C:/old/bin/dcode.cmd"),
            upgraded_bin_dir=Path("C:/uv/bin"),
            entry_point="dcode",
        )

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.detect_shadowed_dcode",
                return_value=shadow,
            ),
            patch(
                "deepagents_code.update_check._upgraded_entry_point",
                return_value=Path("C:/uv/bin/dcode.exe"),
            ),
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=SystemExit(0),
            ) as restart,
            pytest.raises(SystemExit),
        ):
            _run_startup_auto_update(console)

        restart.assert_called_once_with(restart_path=Path("C:/uv/bin/dcode.exe"))

    def test_error_after_successful_install_exits_instead_of_launching(self) -> None:
        """A post-install exception must not launch a mixed-version process.

        The fail-soft handler exists for upgrades that never happened. Once the
        install has landed, "continuing with the installed version" is a lie —
        the loaded modules are the old release — so the handler exits with the
        relaunch hint instead.

        Unlike the failed-re-exec path this exits *non-zero*: an unexpected
        error was swallowed and will likely recur, and the traceback only
        reaches the in-memory debug buffer that dies with this process. A `0`
        here would leave the failure invisible to the user, the terminal, the
        log and the exit status simultaneously.
        """
        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.clear_startup_auto_update_failure",
                side_effect=RuntimeError("state dir exploded"),
            ),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed"
            ) as mark_failed,
            patch("deepagents_code.main._restart_current_process") as restart,
            pytest.raises(SystemExit) as exit_info,
        ):
            _run_startup_auto_update(console)

        assert exit_info.value.code == 1
        restart.assert_not_called()
        mark_failed.assert_called_once_with("9.9.9")
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Updated to v9.9.9" in printed
        assert "continuing with the installed version" not in printed
        assert "again to start on v9.9.9" in printed
        # The traceback goes to the in-memory debug buffer, which only the TUI
        # drains — and this process never starts one. The message must carry
        # the error itself, or the failure leaves no trace at all.
        assert "state dir exploded" in printed
        # The restart was never attempted here, so claiming it "could not run"
        # would send the user chasing an exec problem that did not happen.
        assert "automatic restart could not run" not in printed

    def test_error_after_shadow_warning_exits_without_contradicting_itself(
        self,
    ) -> None:
        """A failure late in the success branch still exits with the hint.

        The earlier post-install test injects at the first statement after the
        install lands. This one fires deeper in, after the shadow warning has
        started rendering, which is the realistic mid-branch failure — and the
        window where a duplicated, contradictory pair of messages would show up.
        """
        from deepagents_code.update_check import ShadowedDcode

        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))
        shadow = ShadowedDcode(
            shadowing_bin=Path("/opt/old/bin/dcode"),
            upgraded_bin_dir=Path("/home/user/.local/bin"),
        )

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.detect_shadowed_dcode",
                return_value=shadow,
            ),
            patch(
                "deepagents_code.update_check.format_shadowed_dcode_warning",
                side_effect=RuntimeError("warning render exploded"),
            ),
            # Must be patched: `UPDATE_STATE_FILE` is bound at import from the
            # real state dir, so the autouse `_isolate_state_dir` fixture (which
            # only redirects `model_config.DEFAULT_STATE_DIR`) does not cover it
            # and the unpatched call writes a cooldown to the developer's own
            # `~/.deepagents/.state/update_state.json`, then leaks into every
            # later test in the session.
            patch("deepagents_code.update_check.mark_startup_auto_update_failed"),
            patch("deepagents_code.main._restart_current_process") as restart,
            pytest.raises(SystemExit) as exit_info,
        ):
            _run_startup_auto_update(console)

        assert exit_info.value.code == 1
        restart.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Updated to v9.9.9" in printed
        assert "warning render exploded" in printed
        # `Launching...` prints *after* the shadow warning, so a failure here
        # must not have already promised a launch that never happens.
        assert "Launching..." not in printed
        assert "continuing with the installed version" not in printed

    def test_cooldown_failure_after_install_still_exits_with_hint(self) -> None:
        """A failing cooldown write must not replace the hint with a traceback.

        The exits after a successful install record a cooldown to break the
        retry loop, but the reason they are exiting is often an unwritable state
        directory — the same thing `mark_startup_auto_update_failed` trips over.
        Since it runs inside the handler, an unguarded raise would escape
        uncaught and crash startup after an otherwise-successful upgrade.
        """
        console = MagicMock()
        upgrade = AsyncMock(return_value=(True, "updated", "9.9.9"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.update_check.mark_startup_auto_update_failed",
                side_effect=OSError("read-only state dir"),
            ),
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=OSError("exec failed"),
            ),
            pytest.raises(SystemExit) as exit_info,
        ):
            _run_startup_auto_update(console)

        assert exit_info.value.code == 0
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "again to start on v9.9.9" in printed

    def test_restart_after_update_confirms_without_escapes_when_not_terminal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Redirected (non-terminal) output is not polluted with escape codes."""
        stream = StringIO()
        # `force_terminal=False` makes `is_terminal` report False, exactly as a
        # redirected stream (pipe/file) would. Asserting on the real stream
        # proves no escape bytes reach redirected output, end-to-end.
        console = Console(file=stream, force_terminal=False, no_color=True, width=80)
        monkeypatch.setenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", "9.9.9")

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch("deepagents_code._version.__version__", "9.9.9"),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_installed_version_at_least",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(False, "9.9.9"),
            ),
            patch("deepagents_code.main._restart_current_process"),
        ):
            _run_startup_auto_update(console)

        output = stream.getvalue()
        assert "\x1b" not in output
        assert "Updated to v9.9.9." in output

    @pytest.mark.parametrize("metadata_updated", [False, True])
    def test_failed_restart_does_not_confirm_update(
        self, monkeypatch: pytest.MonkeyPatch, *, metadata_updated: bool
    ) -> None:
        """A re-exec that did not change the version must not confirm the update."""
        monkeypatch.setattr("deepagents_code._version.__version__", "0.1.88")
        console = MagicMock()
        console.is_terminal = True
        console.width = 80
        monkeypatch.setenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", "9.9.9")

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            # The install did not change the running version.
            patch(
                "deepagents_code.update_check.is_installed_version_at_least",
                return_value=metadata_updated,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.upgrade_command",
                return_value="uv tool upgrade deepagents-code",
            ),
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        restart.assert_not_called()
        console.control.assert_not_called()
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert "Updated to v9.9.9." not in printed
        assert "restart loop" in printed
        assert "Continuing with v0.1.88." in printed

    def test_version_check_failure_skips_confirm_in_isolation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unchanged running version must not confirm even with no cached update."""
        stream = StringIO()
        console = Console(file=stream, force_terminal=True, no_color=True, width=80)
        monkeypatch.setenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", "9.9.9")

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            # The re-exec did not land on the recorded version.
            patch(
                "deepagents_code.update_check.is_installed_version_at_least",
                return_value=False,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(False, None),
            ),
            patch("deepagents_code.main._restart_current_process") as restart,
        ):
            _run_startup_auto_update(console)

        restart.assert_not_called()
        output = stream.getvalue()
        assert "\x1b[1A" not in output
        assert "Updated to v9.9.9." not in output

    def test_confirm_update_then_continues_to_available_update(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Confirming the prior update must not short-circuit a newer update.

        The sentinel is an older version (now running), while a newer version is
        available: the function should both rewrite the prior line to stable
        update text and proceed into the upgrade path for the newer version.
        """
        stream = StringIO()
        console = Console(file=stream, force_terminal=True, no_color=True, width=80)
        monkeypatch.setenv("DEEPAGENTS_CODE_RESTARTED_AFTER_UPDATE", "9.9.8")
        upgrade = AsyncMock(return_value=(True, "", "9.9.9"))

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch("deepagents_code._version.__version__", "9.9.8"),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.is_auto_update_enabled",
                return_value=True,
            ),
            # The running version satisfies the prior restart (9.9.8) but not the
            # newly available 9.9.9, so the upgrade path must still run.
            patch(
                "deepagents_code.update_check.is_installed_version_at_least",
                side_effect=lambda version: version == "9.9.8",
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "9.9.9"),
            ),
            patch(
                "deepagents_code.update_check.format_release_age_parenthetical",
                return_value="",
            ),
            patch(
                "deepagents_code.update_check.create_update_log_file",
                return_value=Path("/tmp/dcode-update.log"),
            ),
            patch("deepagents_code.update_check.perform_upgrade", upgrade),
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=SystemExit(0),
            ) as restart,
            pytest.raises(SystemExit),
        ):
            _run_startup_auto_update(console)

        upgrade.assert_awaited_once()
        restart.assert_called_once_with()
        output = stream.getvalue()
        # The prior update is confirmed for the running version...
        assert "Updated to v9.9.8." in output
        assert "v9.9.8. Launched." not in output
        # ...and the newer version still goes through the upgrade path.
        assert "Restarting to load v9.9.9..." in output
        assert "Updated to v9.9.9" not in output

    def test_project_mcp_prompt_interrupt_aborts_before_tui(self) -> None:
        """Ctrl+C at the project MCP prompt exits before launching Textual."""
        from deepagents_code.main import _TrustPromptOutcome

        launch = AsyncMock(return_value=AppResult(return_code=0, thread_id="thread"))
        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch(
                "deepagents_code.main._check_mcp_project_trust",
                return_value=_TrustPromptOutcome.INTERRUPTED,
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 130
        launch.assert_not_called()

    def test_yolo_acknowledgement_interrupt_aborts_before_tui(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An interrupted YOLO acknowledgement never launches Textual."""
        from deepagents_code.approval_mode import ApprovalMode

        launch = AsyncMock(return_value=AppResult(return_code=0, thread_id="thread"))
        with (
            patch("sys.argv", ["dcode", "--yolo"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch(
                "deepagents_code.main._resolve_approval_mode",
                return_value=ApprovalMode.YOLO,
            ),
            patch(
                "deepagents_code.main._ensure_yolo_acknowledged",
                side_effect=KeyboardInterrupt,
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 130
        launch.assert_not_called()
        captured = capsys.readouterr()
        assert "Interrupted" in captured.out + captured.err

    def test_project_mcp_server_selection_cancel_aborts_before_tui(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Esc in the server selector cancels launch before Textual starts."""
        from deepagents_code.main import _TrustPromptOutcome

        launch = AsyncMock(return_value=AppResult(return_code=0, thread_id="thread"))
        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch(
                "deepagents_code.main._check_mcp_project_trust",
                return_value=_TrustPromptOutcome.CANCELLED,
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
        ):
            cli_main()

        launch.assert_not_called()
        assert "Aborted; no project MCP servers loaded" in capsys.readouterr().err


class TestLaunchTermProgramSnapshot:
    """`cli_main` records launch-time `TERM_PROGRAM` for the resume hint."""

    def _run_cli_main(self) -> None:
        """Run `cli_main` through its early exit, past the snapshot."""
        with (
            patch.object(sys, "argv", ["dcode", "--version"]),
            pytest.raises(SystemExit),
        ):
            cli_main()

    def test_snapshots_launch_term_program(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A `TERM_PROGRAM` present at entry is recorded for the resume hint."""
        monkeypatch.setenv("TERM_PROGRAM", "WezTerm")
        monkeypatch.delenv(LAUNCH_TERM_PROGRAM, raising=False)

        self._run_cli_main()

        assert os.environ[LAUNCH_TERM_PROGRAM] == "WezTerm"


class TestAutoUpdateDefaultMigration:
    """First-run consent/migration notice for the auto-update opt-out default."""

    @pytest.fixture(autouse=True)
    def _no_shadowed_dcode(self) -> Iterator[None]:
        """Default to no PATH shadow — same reasoning as `TestStartupAutoUpdate`."""
        with patch(
            "deepagents_code.update_check.detect_shadowed_dcode",
            return_value=None,
        ):
            yield


class TestResumeHintLogic:
    """Test that resume hint logic is correct.

    The actual condition in `cli_main` is::

        thread_id and return_code == 0 and asyncio.run(thread_exists(thread_id))

    These tests mirror the three-part condition. `thread_exists` is
    represented as a boolean to keep the tests as pure unit tests.
    """

    def test_resume_hint_condition_error_case(self) -> None:
        """Resume hint should NOT be shown when return_code is non-zero."""
        thread_id = "test123"
        return_code = 1
        has_checkpoints = True

        show = bool(thread_id) and return_code == 0 and has_checkpoints
        assert not show, "Resume hint should not be shown on error"

    def test_resume_hint_condition_success_case(self) -> None:
        """Resume hint SHOULD be shown on success with checkpoints."""
        thread_id = "test123"
        return_code = 0
        has_checkpoints = True

        show = bool(thread_id) and return_code == 0 and has_checkpoints
        assert show, "Resume hint should be shown on success"

    def test_resume_hint_shown_for_resumed_threads(self) -> None:
        """Resume hint SHOULD be shown for resumed threads too."""
        thread_id = "test123"
        return_code = 0
        has_checkpoints = True

        show = bool(thread_id) and return_code == 0 and has_checkpoints
        assert show, "Resume hint should be shown for resumed threads"

    def test_resume_hint_not_shown_without_checkpoints(self) -> None:
        """Resume hint should NOT appear when thread has no checkpoints."""
        thread_id = "test123"
        return_code = 0
        has_checkpoints = False

        show = bool(thread_id) and return_code == 0 and has_checkpoints
        assert not show, "No hint when thread_exists returns False"


class TestPrintSessionStats:
    """Test configurable usage statistics at session teardown."""

    @staticmethod
    def _render(
        config_toml: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> str:
        """Render the teardown table against a real `config.toml`.

        Args:
            config_toml: Contents to write to the user config file.
            tmp_path: Directory to hold the config file.
            monkeypatch: Fixture used to redirect the config path.

        Returns:
            Everything the teardown printed to the console.
        """
        from deepagents_code._session_stats import SessionStats

        config_path = tmp_path / "config.toml"
        config_path.write_text(config_toml, encoding="utf-8")
        monkeypatch.setattr(
            "deepagents_code.model_config.DEFAULT_CONFIG_PATH", config_path
        )

        stats = SessionStats(wall_time_seconds=2.0)
        stats.record_request("test-model", 100, 50)
        buffer = StringIO()
        _print_session_stats(stats, Console(file=buffer, width=200))
        return buffer.getvalue()


class TestTeardownThreadCheckpointLookup:
    """Test teardown checkpoint lookup guard behavior."""

    def test_checks_fresh_thread_without_requests(self) -> None:
        """Fresh interrupted sessions can checkpoint before usage is recorded."""
        should_check = _should_check_teardown_thread(
            "test123",
            request_count=0,
            resume_thread=None,
        )

        assert should_check

    def test_checks_fresh_thread_after_requests(self) -> None:
        """Sessions that made requests may have checkpointed content."""
        should_check = _should_check_teardown_thread(
            "test123",
            request_count=1,
            resume_thread=None,
        )

        assert should_check

    def test_checks_resumed_thread_without_new_requests(self) -> None:
        """Resumed sessions can already have checkpoints before new requests."""
        should_check = _should_check_teardown_thread(
            "test123",
            request_count=0,
            resume_thread="test123",
        )

        assert should_check

    def test_skips_when_no_thread_id(self) -> None:
        """No final thread means there is nothing to look up."""
        should_check = _should_check_teardown_thread(
            None,
            request_count=1,
            resume_thread="test123",
        )

        assert not should_check


class TestRenderTeardownThreadHints:
    """Test the teardown hint renderer shares one `thread_exists` lookup."""

    def _render(
        self,
        *,
        thread_exists_mock: AsyncMock,
        thread_url: str | None,
        tmp_path: Path | None = None,
        return_code: int = 0,
        launch_name: str = "dcode",
        term_program: str = "",
        launch_term_program: str | None = None,
        resume_term_program: bool | None = None,
        debug: bool = False,
        experimental: bool = False,
        toml_data: dict | None = None,
        toml_error: Exception | None = None,
    ) -> str:
        """Render teardown hints under controlled feature configuration.

        The hint reads the option through the shared resolver, which loads the
        user tier from `DEFAULT_CONFIG_PATH` (the `_isolate_state_dir` fixture
        redirects it under the test's `tmp_path`), so TOML cases write a real
        file rather than patching a loader the renderer no longer calls.
        `tmp_path` is required exactly for those cases.
        """
        buffer = StringIO()
        console = Console(file=buffer, width=200)
        # `launch_name` is resolved (and cached) inside the renderer.
        invoked_name.cache_clear()
        env = {
            INVOKED_AS: launch_name,
            "TERM_PROGRAM": term_program,
            DEBUG: "1" if debug else "0",
            EXPERIMENTAL: "1" if experimental else "0",
        }
        if launch_term_program is not None:
            env[LAUNCH_TERM_PROGRAM] = launch_term_program
        if resume_term_program is not None:
            env[RESUME_TERM_PROGRAM] = "1" if resume_term_program else "0"
        if toml_data is not None:
            assert tmp_path is not None, "toml_data requires tmp_path"
            import tomli_w

            (tmp_path / "config.toml").write_text(
                tomli_w.dumps(toml_data), encoding="utf-8"
            )
        elif toml_error is not None:
            # A corrupt file exercises the same failure class as a raising read:
            # the user tier degrades to unusable and resolution falls through.
            assert tmp_path is not None, "toml_error requires tmp_path"
            (tmp_path / "config.toml").write_text(
                "not = = valid toml\n", encoding="utf-8"
            )
        with (
            patch("deepagents_code.sessions.thread_exists", thread_exists_mock),
            patch(
                "deepagents_code.config.build_langsmith_thread_url",
                return_value=thread_url,
            ),
            patch.dict(os.environ, env),
            patch.object(sys, "platform", "darwin"),
        ):
            if launch_term_program is None:
                os.environ.pop(LAUNCH_TERM_PROGRAM, None)
            if resume_term_program is None:
                os.environ.pop(RESUME_TERM_PROGRAM, None)
            _render_teardown_thread_hints(console, "test123", return_code=return_code)
        return buffer.getvalue()

    def test_resume_hint_honors_toml_feature_flag(self, tmp_path: Path) -> None:
        """`[features] resume_term_program` reaches the hint without an env var.

        The helper otherwise leaves the user config absent, so without this
        case the entire config.toml route to the prefix could break with the
        suite still green.
        """
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            tmp_path=tmp_path,
            launch_term_program="iTerm.app",
            toml_data={"features": {"resume_term_program": True}},
        )

        assert "TERM_PROGRAM=iTerm.app dcode -r test123" in output

    def test_resume_hint_survives_config_read_failure(self, tmp_path: Path) -> None:
        """A failed config read must not take down the exit path.

        `_render_teardown_thread_hints` runs from a bare `finally` in
        `cli_main`, so an exception escaping here would replace whatever is
        already unwinding -- including the `KeyboardInterrupt` that produces
        exit code 130.

        The option is enabled only in the (corrupt) user file: an unreadable
        user tier resolves to unset, so the mode-dependent default (`False`
        here) applies and the prefix stays out.
        """
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            tmp_path=tmp_path,
            launch_term_program="iTerm.app",
            toml_error=RecursionError("deeply nested TOML"),
        )

        assert "dcode -r test123" in output
        assert "TERM_PROGRAM=" not in output

    @pytest.mark.parametrize("return_code", [0, 1])
    def test_resume_hint_echoes_launch_command(self, return_code: int) -> None:
        """The hint names the shim the user launched, not a hardcoded `dcode`."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            return_code=return_code,
            launch_name="abc",
        )

        assert "abc -r test123" in output
        assert "dcode" not in output

    @pytest.mark.parametrize("return_code", [0, 1])
    def test_resume_hint_carries_term_program_when_enabled(
        self, return_code: int
    ) -> None:
        """An enabled launch-time `TERM_PROGRAM` rides along as an env prefix."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            return_code=return_code,
            term_program="WezTerm",
            launch_term_program="WezTerm",
            resume_term_program=True,
        )

        assert "TERM_PROGRAM=WezTerm dcode -r test123" in output

    def test_resume_hint_omits_term_program_by_default(self) -> None:
        """An ambient launch value is not echoed without an enabling mode or flag."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="WezTerm",
            launch_term_program="WezTerm",
        )

        assert "TERM_PROGRAM" not in output
        assert "dcode -r test123" in output

    @pytest.mark.parametrize("mode", ["debug", "experimental"])
    def test_resume_hint_carries_term_program_in_enabled_modes(self, mode: str) -> None:
        """Debug and experimental mode each enable the prefix by default."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="WezTerm",
            launch_term_program="WezTerm",
            debug=mode == "debug",
            experimental=mode == "experimental",
        )

        assert "TERM_PROGRAM=WezTerm dcode -r test123" in output

    @pytest.mark.parametrize("mode", ["debug", "experimental"])
    def test_resume_hint_explicit_disable_overrides_enabled_modes(
        self, mode: str
    ) -> None:
        """The feature flag can suppress the mode-dependent opt-in."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="WezTerm",
            launch_term_program="WezTerm",
            resume_term_program=False,
            debug=mode == "debug",
            experimental=mode == "experimental",
        )

        assert "TERM_PROGRAM" not in output
        assert "dcode -r test123" in output

    def test_resume_hint_omits_term_program_without_launch_snapshot(self) -> None:
        """A `TERM_PROGRAM` set only after launch (a `.env` file) stays out."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="WezTerm",
            resume_term_program=True,
        )

        assert "TERM_PROGRAM" not in output
        assert "dcode -r test123" in output

    def test_resume_hint_omits_prefix_when_term_program_unset(self) -> None:
        """An unset `TERM_PROGRAM` leaves the command bare, with no empty prefix."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            resume_term_program=True,
        )

        assert "dcode -r test123" in output
        assert "TERM_PROGRAM" not in output

    @pytest.mark.parametrize("term_program", ["   ", "\t"])
    def test_resume_hint_omits_blank_term_program(self, term_program: str) -> None:
        """A whitespace-only value is treated as unset, matching other readers."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program=term_program,
            launch_term_program=term_program,
            resume_term_program=True,
        )

        assert "TERM_PROGRAM" not in output

    def test_resume_hint_quotes_term_program_needing_quotes(self) -> None:
        """A value the shell would split is quoted, keeping the line pasteable."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="Wez Term&whoami",
            launch_term_program="Wez Term&whoami",
            resume_term_program=True,
        )

        assert "TERM_PROGRAM='Wez Term&whoami' dcode -r test123" in output

    def test_resume_hint_drops_term_program_with_control_characters(self) -> None:
        """Terminal metadata cannot inject control sequences into teardown output.

        The value is dropped rather than stripped: a stripped value would name a
        terminal the environment never contained.
        """
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            term_program="Wez\x1b\nTerm",
            launch_term_program="Wez\x1b\nTerm",
            resume_term_program=True,
        )

        assert "TERM_PROGRAM" not in output
        assert "\x1b" not in output
        assert "dcode -r test123" in output

    def _render_on_platform(
        self,
        platform: str,
        *,
        extra_env: dict[str, str] | None = None,
    ) -> str:
        """Render the resume hint as if running on `platform`.

        `patch.dict` only merges, so POSIX markers the developer's own shell
        exports (`SHELL`, at minimum) are deleted first to make the simulated
        native Windows environment hermetic.
        """
        thread_exists_mock = AsyncMock(return_value=True)
        buffer = StringIO()
        console = Console(file=buffer, width=200)
        invoked_name.cache_clear()
        env = {
            INVOKED_AS: "dcode",
            "TERM_PROGRAM": "vscode",
            LAUNCH_TERM_PROGRAM: "vscode",
            RESUME_TERM_PROGRAM: "1",
            **(extra_env or {}),
        }
        with (
            patch("deepagents_code.sessions.thread_exists", thread_exists_mock),
            patch(
                "deepagents_code.config.build_langsmith_thread_url",
                return_value=None,
            ),
            patch.object(sys, "platform", platform),
            patch.dict(os.environ, env),
        ):
            for marker in ("SHELL", "MSYSTEM", "WSL_DISTRO_NAME"):
                if marker not in env:
                    os.environ.pop(marker, None)
            _render_teardown_thread_hints(console, "test123", return_code=0)
        return buffer.getvalue()

    def test_resume_hint_omits_prefix_on_native_windows(self) -> None:
        """Native `cmd.exe`/PowerShell cannot parse a POSIX `VAR=value` prefix.

        VS Code and WezTerm set `TERM_PROGRAM` on every platform, so its
        presence under `win32` says nothing about the user's shell.
        """
        output = self._render_on_platform("win32")

        assert "TERM_PROGRAM" not in output
        assert "dcode -r test123" in output

    @pytest.mark.parametrize(
        "marker",
        [
            {"SHELL": "C:\\Program Files\\Git\\bin\\bash.exe"},
            {"MSYSTEM": "MINGW64"},
            {"WSL_DISTRO_NAME": "Ubuntu"},
        ],
    )
    def test_resume_hint_keeps_prefix_on_windows_posix_shells(
        self, marker: dict[str, str]
    ) -> None:
        """git-bash/MSYS/WSL expose POSIX markers, so the prefix is valid there."""
        output = self._render_on_platform("win32", extra_env=marker)

        assert "TERM_PROGRAM=vscode dcode -r test123" in output

    def test_prints_langsmith_link_when_available(self) -> None:
        """A configured LangSmith URL is shown alongside the resume hint."""
        thread_exists_mock = AsyncMock(return_value=True)
        url = "https://smith.langchain.com/o/org/projects/p/proj/t/test123"

        output = self._render(thread_exists_mock=thread_exists_mock, thread_url=url)

        assert "View this thread in LangSmith:" in output
        assert "Resume this thread with:" in output
        thread_exists_mock.assert_awaited_once()

    @pytest.mark.parametrize("return_code", [0, 1])
    def test_no_hints_without_checkpoints(self, return_code: int) -> None:
        """No checkpoint means no link, resume hint, or crash caveat."""
        thread_exists_mock = AsyncMock(return_value=False)

        output = self._render(
            thread_exists_mock=thread_exists_mock,
            thread_url=None,
            return_code=return_code,
        )

        assert output == ""
        thread_exists_mock.assert_awaited_once()

    def test_lookup_failure_is_swallowed(self) -> None:
        """A failed checkpoint lookup must not crash teardown or print hints."""
        thread_exists_mock = AsyncMock(side_effect=RuntimeError("db locked"))

        output = self._render(thread_exists_mock=thread_exists_mock, thread_url=None)

        assert output == ""
        thread_exists_mock.assert_awaited_once()

    def test_error_exit_prints_resume_hint_with_caveat(self) -> None:
        """A crashed checkpointed thread remains resumable with a safety caveat."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock, thread_url=None, return_code=1
        )

        assert "Resume this thread with:" in output
        assert "dcode -r test123" in output
        assert "Attempting to resume this thread may fail" in output
        thread_exists_mock.assert_awaited_once()

    def test_clean_exit_prints_resume_hint_without_caveat(self) -> None:
        """Clean teardown output retains the resume hint without a caveat."""
        thread_exists_mock = AsyncMock(return_value=True)

        output = self._render(
            thread_exists_mock=thread_exists_mock, thread_url=None, return_code=0
        )

        assert "Resume this thread with:" in output
        assert "dcode -r test123" in output
        assert "Attempting to resume this thread may fail" not in output
        thread_exists_mock.assert_awaited_once()


class TestTuiExitCode:
    """The interactive session's return code reaches the shell."""

    @pytest.mark.parametrize("return_code", [0, 1])
    def test_tui_return_code_becomes_process_exit_code(self, return_code: int) -> None:
        """A TUI that exits with an error must not exit the process with 0.

        A worker crash (e.g. a dependency that fails to import) ends the app
        with return code 1; the shell has to see that, not a clean exit.
        """
        launch = AsyncMock(
            return_value=AppResult(return_code=return_code, thread_id=None)
        )
        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch("deepagents_code.main._render_teardown_thread_hints"),
            patch("deepagents_code.main.run_textual_cli_async", launch),
        ):
            if return_code:
                with pytest.raises(SystemExit) as exc_info:
                    cli_main()
                assert exc_info.value.code == return_code
            else:
                cli_main()

        launch.assert_awaited_once()


class TestMovingToAnotherSession:
    """The app can end by asking for another session in its place."""

    def test_a_move_to_robin_takes_the_session_setup_along(self) -> None:
        """Coming back from Robin must not lose `--no-mcp` and the like."""
        leaving = ("robin", "https://robin.example.com", "--return-to", "t1")
        launch = AsyncMock(
            return_value=AppResult(return_code=0, thread_id="t1", relaunch=leaving)
        )
        with (
            patch("sys.argv", ["dcode", "--no-mcp", "-m", "do it once"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch("deepagents_code.main._render_teardown_thread_hints"),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            patch(
                "deepagents_code.main._restart_current_process",
                side_effect=SystemExit(0),
            ) as restart,
            pytest.raises(SystemExit),
        ):
            cli_main()

        restart.assert_called_once_with(
            arguments=(*leaving, "--return-with", '["--no-mcp"]')
        )


class TestTeardownHintsOnCrash:
    """Test crash handling still renders checkpoint-backed resume guidance."""

    def test_runner_crash_prints_resume_hint_and_exits_nonzero(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An unhandled TUI exception renders teardown hints before exiting."""
        launch = AsyncMock(side_effect=RuntimeError("boom"))
        thread_exists_mock = AsyncMock(return_value=True)
        invoked_name.cache_clear()

        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch(
                "deepagents_code.sessions.generate_thread_id", return_value="test123"
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            patch("deepagents_code.sessions.thread_exists", thread_exists_mock),
            patch(
                "deepagents_code.config.build_langsmith_thread_url", return_value=None
            ),
            patch.dict(os.environ, {INVOKED_AS: "dcode"}),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 1
        launch.assert_awaited_once()
        thread_exists_mock.assert_awaited_once_with("test123")
        output = capsys.readouterr().out
        flattened = output.replace("\n", "")
        assert "Application error: boom" in output
        assert "Resume this thread with:" in output
        assert "dcode -r test123" in output
        assert "Attempting to resume this thread may fail" in flattened

    async def test_crash_preserves_final_thread_id(self) -> None:
        """A crash surfaces the thread the app resolved, not the pre-launch ID.

        On a `-r` launch the caller's `thread_id` local is `None` (resolution
        is async), and a `/threads` switch never reaches the caller; the crash
        snapshot is the only place the active thread survives.
        """
        result_snapshot = AppResult(return_code=1, thread_id="resolved-thread")
        msg = "boom"

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            del kwargs
            await asyncio.sleep(0)
            raise TextualAppError(msg, result_snapshot)

        with patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub):
            result = await run_textual_cli_async(
                "agent",
                thread_id=None,
                resume_thread="resolved-thread",
                no_mcp=True,
            )

        assert result is result_snapshot

    async def test_crash_without_app_state_falls_back_to_launch_thread(
        self,
    ) -> None:
        """A failure before/without app state keeps the launch-time thread ID."""
        msg = "boom"

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            del kwargs
            await asyncio.sleep(0)
            raise RuntimeError(msg)

        with patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub):
            result = await run_textual_cli_async(
                "agent",
                thread_id="launch-thread",
                no_mcp=True,
            )

        assert result.return_code == 1
        assert result.thread_id == "launch-thread"

    def test_keyboard_interrupt_prints_hint_with_caveat(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Ctrl+C teardown shows the resume hint with the incomplete-turn caveat."""
        launch = AsyncMock(side_effect=KeyboardInterrupt)
        thread_exists_mock = AsyncMock(return_value=True)
        invoked_name.cache_clear()

        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch(
                "deepagents_code.sessions.generate_thread_id", return_value="test123"
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            patch("deepagents_code.sessions.thread_exists", thread_exists_mock),
            patch(
                "deepagents_code.config.build_langsmith_thread_url", return_value=None
            ),
            patch.dict(os.environ, {INVOKED_AS: "dcode"}),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 130
        thread_exists_mock.assert_awaited_once_with("test123")
        output = capsys.readouterr().out
        flattened = output.replace("\n", "")
        assert "Resume this thread with:" in output
        assert "dcode -r test123" in output
        assert "Attempting to resume this thread may fail" in flattened

    def test_signal_exit_prints_hint_with_caveat(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A termination-signal SystemExit shows the caveat, not a clean hint."""
        launch = AsyncMock(side_effect=SystemExit(143))
        thread_exists_mock = AsyncMock(return_value=True)
        invoked_name.cache_clear()

        with (
            patch("sys.argv", ["dcode"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch(
                "deepagents_code.sessions.generate_thread_id", return_value="test123"
            ),
            patch("deepagents_code.main.run_textual_cli_async", launch),
            patch("deepagents_code.sessions.thread_exists", thread_exists_mock),
            patch(
                "deepagents_code.config.build_langsmith_thread_url", return_value=None
            ),
            patch.dict(os.environ, {INVOKED_AS: "dcode"}),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 143
        thread_exists_mock.assert_awaited_once_with("test123")
        output = capsys.readouterr().out
        flattened = output.replace("\n", "")
        assert "Resume this thread with:" in output
        assert "Attempting to resume this thread may fail" in flattened


class TestLangSmithTeardownUrl:
    """Test LangSmith thread URL display logic on teardown."""

    def setup_method(self) -> None:
        """Clear LangSmith URL cache before each test."""
        reset_langsmith_url_cache()


class TestAppResult:
    """Tests for the AppResult dataclass."""


class TestRunTextualCliAsyncMcp:
    """Tests for MCP/server kwargs forwarding in interactive server mode.

    Server startup and MCP preload now happen inside the TUI via deferred
    kwargs rather than being invoked directly in `run_textual_cli_async`.
    """

    @pytest.mark.parametrize("resume_thread", [None, "__MOST_RECENT__"])
    async def test_exit_before_first_paint_never_starts_server(
        self, resume_thread: str | None
    ) -> None:
        result = AppResult(return_code=0, thread_id=None)
        with (
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent"
            ) as start,
            patch(
                "deepagents_code.app.run_textual_app", return_value=result
            ) as run_app,
        ):
            assert (
                await run_textual_cli_async(
                    "agent", resume_thread=resume_thread, model_name="openai:gpt-5.5"
                )
                is result
            )

        assert run_app.await_args is not None
        assert run_app.await_args.kwargs["resume_thread"] == resume_thread
        start.assert_not_called()

    async def test_passes_server_and_mcp_kwargs_to_textual_app(self) -> None:
        """TUI should receive server, mcp_preload, and model kwargs."""
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub):
            result = await run_textual_cli_async(
                "agent",
                thread_id="thread-123",
                model_name="openai:gpt-5.5",
                initial_goal="add refresh tokens",
            )

        assert result == app_result

        # Server kwargs forwarded for deferred startup inside the TUI
        assert captured_kwargs["server_kwargs"] is not None
        assert captured_kwargs["server_kwargs"]["assistant_id"] == "agent"
        assert captured_kwargs["server_kwargs"]["interactive"] is True
        # auto_approve must NOT be in server_kwargs — the interactive server
        # must always compile with full HITL interrupts so Shift+Tab works.
        assert "auto_approve" not in captured_kwargs["server_kwargs"]

        # MCP preload kwargs forwarded (no_mcp=False by default)
        assert captured_kwargs["mcp_preload_kwargs"] is not None
        assert captured_kwargs["mcp_preload_kwargs"]["no_mcp"] is False

        # Model kwargs forwarded for deferred create_model() inside the TUI
        assert captured_kwargs["model_kwargs"] is not None
        assert captured_kwargs["model_kwargs"]["model_spec"] == "openai:gpt-5.5"
        assert captured_kwargs["model_kwargs"]["extra_kwargs"] is None
        assert captured_kwargs["initial_goal"] == "add refresh tokens"

    def test_auto_classifier_problem_reports_model_policy(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Startup diagnostics identify an administrator-blocked classifier."""
        from deepagents_code.main import _auto_classifier_spec_problem
        from deepagents_code.model_config import ModelConfig

        policy = ModelConfig(
            allowed_models=("anthropic:allowed",),
            allowed_models_source="managed config",
        )
        monkeypatch.setattr(
            ModelConfig,
            "load",
            classmethod(lambda _cls, _path=None: policy),
        )

        problem = _auto_classifier_spec_problem("openai:blocked")

        assert problem is not None
        assert "administrator-managed" in problem

    def test_policy_blocked_classifier_does_not_reach_agent_construction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A blocked classifier is neutralized, not warned about and forwarded.

        `create_cli_agent` raises on a blocked classifier spec, so forwarding it
        after printing an advisory would kill the session the advisory was
        warning about. The runtime model -- already policy-checked -- is used
        instead, matching how the other two classifier problems degrade.
        """
        from deepagents_code._cli_context import INHERIT_CLASSIFIER_MODEL
        from deepagents_code.model_config import ModelConfig

        policy = ModelConfig(
            allowed_models=("anthropic:allowed",),
            allowed_models_source="managed config",
        )
        monkeypatch.setattr(
            ModelConfig,
            "load",
            classmethod(lambda _cls, _path=None: policy),
        )

        from deepagents_code.main import _classifier_model_after_policy

        # Blocked -> inherit the (already checked) runtime model.
        assert (
            _classifier_model_after_policy("openai:blocked") == INHERIT_CLASSIFIER_MODEL
        )
        # Allowed, absent, and the sentinel itself all pass through untouched.
        assert _classifier_model_after_policy("anthropic:allowed") == (
            "anthropic:allowed"
        )
        assert _classifier_model_after_policy(None) is None
        assert (
            _classifier_model_after_policy(INHERIT_CLASSIFIER_MODEL)
            == INHERIT_CLASSIFIER_MODEL
        )

    def test_provider_classifier_resolver_preserves_precedence(self) -> None:
        """Late provider resolution preserves explicit and fail-closed choices."""
        from deepagents_code._cli_context import INHERIT_CLASSIFIER_MODEL
        from deepagents_code.config import resolve_auto_classifier_model_for_provider

        with patch(
            "deepagents_code.config.resolve_auto_classifier_model_with_problem",
            return_value=(None, "malformed configured classifier"),
        ):
            assert (
                resolve_auto_classifier_model_for_provider("openai")
                == INHERIT_CLASSIFIER_MODEL
            )

        explicit = "anthropic:claude-sonnet-5"
        with patch(
            "deepagents_code.config.resolve_auto_classifier_model_with_problem",
        ) as resolve_config:
            assert resolve_auto_classifier_model_for_provider("openai", explicit) == (
                explicit
            )
        resolve_config.assert_not_called()

    def test_classifier_policy_is_a_no_op_without_an_allowlist(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no policy, any resolved classifier spec is forwarded unchanged."""
        from deepagents_code.main import _classifier_model_after_policy
        from deepagents_code.model_config import ModelConfig

        monkeypatch.setattr(
            ModelConfig,
            "load",
            classmethod(lambda _cls, _path=None: ModelConfig()),
        )

        assert _classifier_model_after_policy("openai:anything") == "openai:anything"

    @pytest.mark.parametrize(
        ("main_model", "classifier"),
        [
            ("anthropic:claude-opus-5", "anthropic:claude-sonnet-5-6"),
            ("google_genai:gemini-3.1-pro", "google_genai:gemini-3.8-flash"),
            ("google_vertexai:gemini-3.1-pro", "google_vertexai:gemini-3.8-flash"),
            ("openai:gpt-5.6-sol", "openai:gpt-6-luna"),
            ("openai_codex:gpt-6.1-sol", "openai_codex:gpt-6-luna"),
            ("xai:grok-4.5", None),
        ],
    )
    async def test_defaults_auto_classifier_by_main_provider(
        self, main_model: str, classifier: str | None
    ) -> None:
        """An unset classifier uses the provider's lower-latency model."""
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch(
                "deepagents_code.config.resolve_auto_classifier_model_with_problem",
                return_value=(None, None),
            ),
            patch(
                "deepagents_code.main._auto_classifier_spec_problem", return_value=None
            ),
        ):
            await run_textual_cli_async("agent", model_name=main_model)

        assert captured_kwargs["server_kwargs"]["auto_classifier_model"] == classifier
        # Even a provider with no default (`None`) marks the classifier as
        # derived, so switching to a provider that has one picks it up.
        assert captured_kwargs["auto_classifier_model_is_provider_default"] is True

    async def test_configured_auto_classifier_is_not_provider_default(self) -> None:
        """An env/TOML classifier is a user choice that model switches keep."""
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch(
                "deepagents_code.config.resolve_auto_classifier_model_with_problem",
                return_value=("anthropic:claude-sonnet-5-5", None),
            ),
            patch(
                "deepagents_code.main._auto_classifier_spec_problem", return_value=None
            ),
        ):
            await run_textual_cli_async("agent", model_name="openai:gpt-5.6-sol")

        assert (
            captured_kwargs["server_kwargs"]["auto_classifier_model"]
            == "anthropic:claude-sonnet-5-5"
        )
        assert captured_kwargs["auto_classifier_model_is_provider_default"] is False

    async def test_unusable_config_does_not_enable_provider_default(self) -> None:
        """A malformed configured classifier keeps the fail-closed inherit fallback."""
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch(
                "deepagents_code.config.resolve_auto_classifier_model_with_problem",
                return_value=(None, "configured classifier is invalid"),
            ),
        ):
            await run_textual_cli_async("agent", model_name="openai:gpt-5.6-sol")

        assert captured_kwargs["server_kwargs"]["auto_classifier_model"] is None
        assert captured_kwargs["auto_classifier_model_is_provider_default"] is False

    async def test_explicit_auto_classifier_precedes_config(self) -> None:
        """The CLI classifier remains authoritative over env/TOML config."""
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}
        classifier = "openai:gpt-5.5-mini"

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch(
                "deepagents_code.config.resolve_auto_classifier_model_with_problem"
            ) as resolve_classifier,
        ):
            await run_textual_cli_async(
                "agent",
                model_name="openai:gpt-5.5",
                auto_classifier_model=classifier,
            )

        resolve_classifier.assert_not_called()
        assert captured_kwargs["server_kwargs"]["auto_classifier_model"] == classifier
        assert captured_kwargs["auto_classifier_model_is_provider_default"] is False

    async def test_blank_auto_classifier_flag_overrides_configured_classifier(
        self,
    ) -> None:
        """`--auto-classifier-model ""` inherits the main model, not env/TOML.

        An explicit blank flag means "review with the main agent model", so it
        must override a classifier configured via env var or `config.toml` —
        collapsing the blank to `None` would defer to those sources and leave
        the weaker configured classifier authorizing actions. The TUI receives
        the `INHERIT_CLASSIFIER_MODEL` sentinel so the server resolves inherit
        instead of re-reading env/TOML.
        """
        from deepagents_code._cli_context import INHERIT_CLASSIFIER_MODEL

        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch(
                "deepagents_code.config.resolve_auto_classifier_model_with_problem"
            ) as resolve_classifier,
        ):
            await run_textual_cli_async(
                "agent",
                model_name="openai:gpt-5.5",
                auto_classifier_model="",
            )

        resolve_classifier.assert_not_called()
        assert (
            captured_kwargs["server_kwargs"]["auto_classifier_model"]
            == INHERIT_CLASSIFIER_MODEL
        )
        assert captured_kwargs["auto_classifier_model_is_provider_default"] is False

    async def test_forwards_no_summarization_model_when_unset(self) -> None:
        """An unset spec reaches the app as `None`.

        `cli_main` resolves `[models].summarization_default` before any launch
        mode, so this entry point forwards whatever it is given rather than
        consulting the config itself.
        """
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}
        config = ModelConfig(summarization_default_model="openai:config-summary")

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch.object(ModelConfig, "load", return_value=config),
            patch(
                "deepagents_code.config.create_model",
                side_effect=AssertionError("summary model constructed before TUI"),
            ) as create_model,
        ):
            await run_textual_cli_async("agent", model_name="openai:gpt-5.5")

        create_model.assert_not_called()
        assert captured_kwargs["summarization_model"] is None
        assert captured_kwargs["server_kwargs"]["summarization_model"] is None

    async def test_resolves_summarization_model_precedence(self) -> None:
        app_result = AppResult(return_code=0, thread_id="thread-123")
        captured_kwargs: dict[str, Any] = {}
        config = ModelConfig(summarization_default_model="openai:config-summary")

        async def _run_textual_app_stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch("deepagents_code.app.run_textual_app", new=_run_textual_app_stub),
            patch.object(ModelConfig, "load", return_value=config),
            patch(
                "deepagents_code.config.create_model",
                side_effect=AssertionError("summary model constructed before TUI"),
            ) as create_model,
        ):
            await run_textual_cli_async(
                "agent",
                model_name="openai:gpt-5.5",
                summarization_model="openai:flag-summary",
            )

        create_model.assert_not_called()
        assert captured_kwargs["summarization_model"] == "openai:flag-summary"
        assert (
            captured_kwargs["server_kwargs"]["summarization_model"]
            == "openai:flag-summary"
        )


class TestServerCleanupLifecycle:
    """Verify TUI setup and teardown around `run_textual_app`.

    Covers both the stderr-guard/driver wiring installed before `run_async`
    and the cleanup guaranteed after it.

    The `Server log preserved at:` notice is drained by the process-global
    `emit_preserved_log_notices()` (patched here), called unconditionally once
    the terminal is restored — even when startup failed and no `_server_proc`
    was ever tracked (PR #4999 review).
    """

    async def test_stdout_driver_installed_while_stderr_is_suppressed(self) -> None:
        """An active guard must redirect Textual to stdout before it renders.

        The guard points fd 2 at /dev/null and Textual's stock Unix driver
        renders to `sys.__stderr__`, so the driver must already be swapped by
        the time `run_async` starts — a black screen otherwise.
        """
        driver_class = MagicMock()
        observed: list[object] = []

        async def _run_async(app: DeepAgentsApp) -> None:  # noqa: RUF029
            observed.append(app.driver_class)

        guard = MagicMock(active=True)
        with (
            patch.object(DeepAgentsApp, "run_async", new=_run_async),
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                return_value=guard,
            ),
            patch(
                "deepagents_code._terminal_stderr.stdout_driver_class",
                return_value=driver_class,
            ),
            patch("deepagents_code.client.launch.server.emit_preserved_log_notices"),
        ):
            await run_textual_app(server_proc=None, thread_id="t-1")  # ty: ignore

        assert observed == [driver_class]

    async def test_driver_untouched_while_stderr_is_not_suppressed(self) -> None:
        """An inactive guard must leave Textual's auto-detected driver alone."""
        stdout_driver = MagicMock()
        observed: list[object] = []

        async def _run_async(app: DeepAgentsApp) -> None:  # noqa: RUF029
            observed.append(app.driver_class)

        guard = MagicMock(active=False)
        with (
            patch.object(DeepAgentsApp, "run_async", new=_run_async),
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                return_value=guard,
            ),
            patch(
                "deepagents_code._terminal_stderr.stdout_driver_class",
                return_value=stdout_driver,
            ) as stdout_driver_class,
            patch("deepagents_code.client.launch.server.emit_preserved_log_notices"),
        ):
            await run_textual_app(server_proc=None, thread_id="t-1")  # ty: ignore

        stdout_driver_class.assert_not_called()
        assert len(observed) == 1
        assert observed[0] is not stdout_driver

    async def test_stderr_suppression_dropped_when_stdout_unusable(self) -> None:
        """A visible TUI on stderr beats an invisible one on a dead stdout."""
        observed: list[object] = []

        async def _run_async(app: DeepAgentsApp) -> None:  # noqa: RUF029
            observed.append(app.driver_class)

        guard = MagicMock(active=True)
        with (
            patch.object(DeepAgentsApp, "run_async", new=_run_async),
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                return_value=guard,
            ),
            patch(
                "deepagents_code._terminal_stderr.stdout_driver_class",
                return_value=None,
            ),
            patch("deepagents_code.client.launch.server.emit_preserved_log_notices"),
        ):
            await run_textual_app(server_proc=None, thread_id="t-1")  # ty: ignore

        guard.close.assert_called_with()
        # Textual's auto-detected driver must survive; `None` would crash
        # `_build_driver`, and the stdout class was never available.
        assert len(observed) == 1
        assert observed[0] is not None

    async def test_server_proc_stopped_when_stderr_guard_install_fails(self) -> None:
        """Server cleanup must run when the stderr guard cannot be installed."""
        server_proc = SimpleNamespace(stop=MagicMock())

        with (
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                side_effect=OSError("too many open files"),
            ),
            patch(
                "deepagents_code.client.launch.server.emit_preserved_log_notices",
            ) as emit,
            pytest.raises(TextualAppError, match="too many open files"),
        ):
            await run_textual_app(server_proc=server_proc, thread_id="t-1")  # ty: ignore

        server_proc.stop.assert_called_once_with()
        emit.assert_called_once_with()

    async def test_crash_carries_app_state(self) -> None:
        """A run_async failure wraps the app's final thread ID and return code."""
        msg = "boom"

        async def _crash_after_switch(self: DeepAgentsApp) -> None:
            # The app resolved/switched threads before dying (e.g. async `-r`
            # resolution or `/threads`); the original launch-time ID is stale.
            self._lc_thread_id = "switched-thread"
            await asyncio.sleep(0)
            raise RuntimeError(msg)

        with (
            patch.object(DeepAgentsApp, "run_async", new=_crash_after_switch),
            patch(
                "deepagents_code.client.launch.server.emit_preserved_log_notices",
            ),
            pytest.raises(TextualAppError) as exc_info,
        ):
            await run_textual_app(thread_id="launch-thread")

        assert exc_info.value.result.thread_id == "switched-thread"
        # No clean exit was recorded, so the crash snapshot reports failure.
        assert exc_info.value.result.return_code == 1
        assert isinstance(exc_info.value.__cause__, RuntimeError)

    async def test_notice_drained_when_startup_left_no_server_proc(self) -> None:
        """A failed startup queues a path but never tracks a `_server_proc`.

        The teardown must still drain the process-global queue so that
        debug-preserved log path is announced (PR #4999 review); the drain is
        not gated on `_server_proc` being set.
        """

        async def _fake_run_async(self: DeepAgentsApp) -> None:  # noqa: RUF029
            # Startup failed: the background worker never assigns _server_proc.
            self._server_proc = None

        with (
            patch.object(
                DeepAgentsApp,
                "run_async",
                new=_fake_run_async,
            ),
            patch(
                "deepagents_code.client.launch.server.emit_preserved_log_notices",
            ) as emit,
        ):
            await run_textual_app(
                server_kwargs={"assistant_id": "a"},
                thread_id="t-1",
            )

        emit.assert_called_once_with()


class _Terminal:
    """A pty that stands in for the terminal of the process.

    `type` plays the user. `pending` plays the parent shell, which reads the
    terminal after the process ends.
    """

    def __init__(self) -> None:
        import pty

        self._keyboard, self.stdin = pty.openpty()

    def type(self, keys: bytes) -> None:
        os.write(self._keyboard, keys)

    def pending(self) -> bytes:
        ready, _, _ = select.select([self.stdin], [], [], 0)
        return os.read(self.stdin, 1024) if ready else b""

    def close(self) -> None:
        os.close(self._keyboard)
        os.close(self.stdin)


def _closed_stream() -> TextIOWrapper:
    stream = TextIOWrapper(BytesIO(), encoding="utf-8")
    stream.close()
    return stream


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX terminals only")
class TestShutdownTerminalInput:
    """Verify what happens to keys that wait in the terminal at exit.

    The TUI leaves the screen before the process ends, so the user can type
    while `dcode` still shuts down. Those keys must not reach the parent shell:
    a second Ctrl+D or an `exit` line would close it. Type-ahead of a run that
    never showed the TUI belongs to the shell.
    """

    TYPED = b"exit\n"

    @pytest.fixture
    def terminal(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Terminal]:
        """Make the stdin of the process a terminal."""
        terminal = _Terminal()
        stdin = SimpleNamespace(fileno=lambda: terminal.stdin, isatty=lambda: True)
        monkeypatch.setattr(sys, "__stdin__", stdin)
        try:
            yield terminal
        finally:
            terminal.close()

    async def test_keys_typed_while_the_server_stops_are_discarded(
        self, terminal: _Terminal, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The flush runs after the server stop, the last slow shutdown step."""
        monkeypatch.setattr(
            "deepagents_code.update_check.is_update_check_enabled", lambda: False
        )
        server_proc = MagicMock()
        server_proc.stop.side_effect = lambda: terminal.type(self.TYPED)

        async def _show_tui(app: DeepAgentsApp) -> None:
            # Textual mounts the app only after its driver starts, so a
            # headless run stands in for a run on the terminal.
            async with app.run_test() as pilot:
                await pilot.pause()
            app._server_proc = server_proc

        with (
            patch.object(DeepAgentsApp, "run_async", new=_show_tui),
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                return_value=MagicMock(active=False),
            ),
            patch("deepagents_code.client.launch.server.emit_preserved_log_notices"),
        ):
            await run_textual_app(thread_id="t-1")

        server_proc.stop.assert_called_once_with()
        assert terminal.pending() == b""

    async def test_type_ahead_stays_when_the_tui_never_started(
        self, terminal: _Terminal
    ) -> None:
        """A run that fails before the TUI starts must not eat type-ahead."""
        terminal.type(self.TYPED)

        with (
            patch(
                "deepagents_code._terminal_stderr.TerminalStderrGuard.install",
                side_effect=OSError("too many open files"),
            ),
            patch("deepagents_code.client.launch.server.emit_preserved_log_notices"),
            pytest.raises(TextualAppError, match="too many open files"),
        ):
            await run_textual_app(thread_id="t-1")

        assert terminal.pending() == self.TYPED

    def test_headless_run_leaves_type_ahead_to_the_shell(
        self, terminal: _Terminal, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Headless mode never takes the terminal, so it must not flush it."""
        monkeypatch.setattr(
            ModelConfig,
            "load",
            classmethod(lambda _cls: ModelConfig(default_model="openai:default")),
        )
        terminal.type(self.TYPED)
        with (
            patch("sys.argv", ["dcode", "-n", "hello", "--no-interpreter", "--no-mcp"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main.check_optional_tools", return_value=[]),
            patch(
                "deepagents_code.client.non_interactive.run_non_interactive",
                AsyncMock(return_value=0),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 0
        assert terminal.pending() == self.TYPED

    @pytest.mark.parametrize(
        "make_stdin",
        [
            pytest.param(lambda: None, id="missing"),
            pytest.param(
                lambda: SimpleNamespace(isatty=lambda: False), id="redirected"
            ),
            pytest.param(_closed_stream, id="closed"),
        ],
    )
    def test_stdin_that_is_no_terminal_is_not_flushed(
        self, make_stdin: Callable[[], object], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only a terminal has an input queue to discard."""
        import termios

        monkeypatch.setattr(sys, "__stdin__", make_stdin())
        flush = MagicMock()
        monkeypatch.setattr(termios, "tcflush", flush)

        _discard_terminal_input()

        flush.assert_not_called()

    def test_flush_failure_does_not_break_the_exit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A terminal that rejects the flush must not turn the exit into a crash."""
        import termios

        stdin = SimpleNamespace(fileno=lambda: 0, isatty=lambda: True)
        monkeypatch.setattr(sys, "__stdin__", stdin)
        flush = MagicMock(side_effect=termios.error(25, "Inappropriate ioctl"))
        monkeypatch.setattr(termios, "tcflush", flush)

        _discard_terminal_input()

        flush.assert_called_once_with(0, termios.TCIFLUSH)


class TestCheckOptionalTools:
    """Tests for check_optional_tools() function."""

    @pytest.fixture(autouse=True)
    def _tavily_available(self) -> Iterator[None]:
        """Patch credentials.has_tavily so ripgrep-only tests stay isolated."""
        with patch(
            "deepagents_code.config.credentials",
            SimpleNamespace(has_tavily=True),
        ):
            yield

    def test_malformed_config_does_not_suppress(self, tmp_path: Path) -> None:
        """Malformed TOML config degrades gracefully instead of crashing."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("this is not valid toml [[[")

        with patch("deepagents_code.main.shutil.which", return_value=None):
            missing = check_optional_tools(config_path=config_path)

        assert missing == ["ripgrep"]

    def test_non_list_suppress_does_not_crash(self, tmp_path: Path) -> None:
        """Non-list `suppress` value degrades gracefully instead of crashing."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("[warnings]\nsuppress = true\n")

        with patch("deepagents_code.main.shutil.which", return_value=None):
            missing = check_optional_tools(config_path=config_path)

        assert missing == ["ripgrep"]

    def test_returns_tavily_when_key_missing(self, tmp_path: Path) -> None:
        """Returns `'tavily'` when TAVILY_API_KEY is not set."""
        config_path = tmp_path / "config.toml"
        with (
            patch("deepagents_code.main.shutil.which", return_value="/usr/bin/rg"),
            patch(
                "deepagents_code.config.credentials",
                SimpleNamespace(has_tavily=False),
            ),
        ):
            missing = check_optional_tools(config_path=config_path)

        assert missing == ["tavily"]

    def test_tavily_warning_suppressed_via_config(self, tmp_path: Path) -> None:
        """Returns empty list when tavily warning is suppressed in config."""
        config_path = tmp_path / "config.toml"
        config_path.write_text('[warnings]\nsuppress = ["tavily"]\n')

        with (
            patch("deepagents_code.main.shutil.which", return_value="/usr/bin/rg"),
            patch(
                "deepagents_code.config.credentials",
                SimpleNamespace(has_tavily=False),
            ),
        ):
            missing = check_optional_tools(config_path=config_path)

        assert missing == []


class TestIsManagedRipgrepPath:
    """Tests for `_is_managed_ripgrep_path`."""


class TestAutoInstallRipgrepCli:
    """Tests for the headless `_auto_install_ripgrep_cli` helper."""

    def test_system_rg_drops_ripgrep_without_prepending(self) -> None:
        """A system `rg` is usable without prepending the managed binary dir."""
        console = MagicMock()
        prepend = MagicMock()
        with (
            patch(
                "deepagents_code.managed_tools.ensure_ripgrep",
                AsyncMock(return_value=Path("/usr/bin/rg")),
            ),
            patch(
                "deepagents_code.managed_tools.managed_rg_path",
                return_value=Path("/managed/rg"),
            ),
            patch(
                "deepagents_code.managed_tools.prepend_managed_bin_to_path",
                prepend,
            ),
        ):
            result = _auto_install_ripgrep_cli(console, ["ripgrep", "tavily"])

        assert result == ["tavily"]
        prepend.assert_not_called()

    def test_managed_tool_unavailable_keeps_ripgrep_and_reports(self) -> None:
        """Permanent managed-tool gaps report remediation and keep fallback active."""
        from deepagents_code.managed_tools import ManagedToolUnavailableError

        message = (
            "Managed ripgrep is not available for this system. "
            "Set DEEPAGENTS_CODE_RIPGREP_INSTALLER=system."
        )
        error = ManagedToolUnavailableError(
            tool="ripgrep",
            reason="unsupported",
            message=message,
        )
        console = MagicMock()
        with patch(
            "deepagents_code.managed_tools.ensure_ripgrep",
            AsyncMock(side_effect=error),
        ):
            result = _auto_install_ripgrep_cli(console, ["ripgrep"])

        assert result == ["ripgrep"]
        printed = " ".join(str(c.args[0]) for c in console.print.call_args_list)
        assert f"[yellow]Warning:[/yellow] {message}" in printed

    def test_unexpected_failure_keeps_ripgrep(self) -> None:
        """An unexpected error degrades gracefully to the missing-tool path."""
        console = MagicMock()
        with patch(
            "deepagents_code.managed_tools.ensure_ripgrep",
            AsyncMock(side_effect=RuntimeError("boom")),
        ):
            result = _auto_install_ripgrep_cli(console, ["ripgrep"])

        assert result == ["ripgrep"]


class TestRipgrepInstallHint:
    """Tests for platform-specific ripgrep install hints."""


class TestFormatToolWarnings:
    """Tests for the CLI warning formatter and the notification builder."""

    def test_cli_format_contains_install_hint(self) -> None:
        """CLI format includes a platform-specific install hint."""
        hint_patch = patch(
            "deepagents_code.main._ripgrep_install_hint",
            return_value="brew install ripgrep",
        )
        with hint_patch:
            msg = format_tool_warning_cli("ripgrep")
        assert "brew install ripgrep" in msg

    def test_cli_format_contains_config_hint(self) -> None:
        """CLI format references config.toml for suppression."""
        msg = format_tool_warning_cli("ripgrep")
        assert "config.toml" in msg
        assert 'suppress = \\["ripgrep"]' in msg

    def test_cli_format_tavily_contains_env_hint(self) -> None:
        """CLI format for tavily mentions the env var with Rich link."""
        msg = format_tool_warning_cli("tavily")
        assert "TAVILY_API_KEY" in msg
        assert "[link=https://tavily.com]" in msg

    def test_cli_format_tavily_contains_config_hint(self) -> None:
        """CLI tavily format references config.toml for suppression."""
        msg = format_tool_warning_cli("tavily")
        assert "config.toml" in msg
        assert 'suppress = \\["tavily"]' in msg


class TestBuildMissingToolNotification:
    """Tests for `build_missing_tool_notification` registry factory."""


class TestRunTextualCliAsyncModelConfigError:
    """Verify default model config errors are handled before launching the TUI."""

    @pytest.mark.parametrize("model", [None, "openai:selected"])
    async def test_credentials_alone_defer_startup(
        self, monkeypatch: pytest.MonkeyPatch, model: str | None
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setattr(
            ModelConfig, "load", classmethod(lambda _cls: ModelConfig())
        )
        launch = AsyncMock(return_value=AppResult(return_code=0, thread_id="t"))
        with patch("deepagents_code.app.run_textual_app", launch):
            await run_textual_cli_async("agent", model_name=model)

        kwargs = launch.call_args.kwargs
        assert kwargs["defer_server_start"] is (model is None)
        assert kwargs["server_kwargs"]["model_name"] == model

    async def test_launches_tui_on_no_credentials(self) -> None:
        """Missing default credentials should be recoverable inside the TUI."""
        from deepagents_code.model_config import NoCredentialsConfiguredError

        app_result = AppResult(return_code=0, thread_id="t-1")
        captured_kwargs: dict[str, Any] = {}

        async def _stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        with (
            patch(
                "deepagents_code.config._get_default_model_spec",
                side_effect=NoCredentialsConfiguredError("No credentials configured"),
            ),
            patch("deepagents_code.app.run_textual_app", new=_stub),
        ):
            result = await run_textual_cli_async("agent")

        assert result == app_result
        assert captured_kwargs["defer_server_start"] is True
        assert captured_kwargs["model_kwargs"] is None
        assert captured_kwargs["server_kwargs"]["model_name"] is None

    async def test_recovery_does_not_rely_on_message_text(self) -> None:
        """`NoCredentialsConfiguredError` triggers deferred start.

        Regardless of the exception message text.
        """
        from deepagents_code.model_config import NoCredentialsConfiguredError

        app_result = AppResult(return_code=0, thread_id="t-2")
        captured_kwargs: dict[str, Any] = {}

        async def _stub(**kwargs: Any) -> AppResult:
            captured_kwargs.update(kwargs)
            await asyncio.sleep(0)
            return app_result

        # Reword the message to prove we no longer string-match on prefix.
        with (
            patch(
                "deepagents_code.config._get_default_model_spec",
                side_effect=NoCredentialsConfiguredError(
                    "Setup required: please run /model"
                ),
            ),
            patch("deepagents_code.app.run_textual_app", new=_stub),
        ):
            result = await run_textual_cli_async("agent")

        assert result == app_result
        assert captured_kwargs["defer_server_start"] is True

    async def test_returns_error_code_on_other_model_config_error(self) -> None:
        """Non-recoverable default model errors should still block startup."""
        from deepagents_code.model_config import ModelConfigError

        with (
            patch(
                "deepagents_code.config._get_default_model_spec",
                side_effect=ModelConfigError("Invalid model config"),
            ),
            patch("deepagents_code.config._get_console") as mock_console_fn,
        ):
            mock_console = MagicMock()
            mock_console_fn.return_value = mock_console

            result = await run_textual_cli_async("agent")

        assert result.return_code == 1
        assert result.thread_id is None


class TestHeadlessModelSelection:
    @pytest.mark.parametrize(
        ("default", "recent", "explicit", "expected"),
        [
            ("openai:default", "anthropic:recent", None, "openai:default"),
            (None, "anthropic:recent", None, "anthropic:recent"),
            ("openai:default", None, "google_genai:chosen", "google_genai:chosen"),
        ],
    )
    def test_headless_uses_explicit_or_saved_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        default: str | None,
        recent: str | None,
        explicit: str | None,
        expected: str,
    ) -> None:
        monkeypatch.setattr(
            ModelConfig,
            "load",
            classmethod(
                lambda _cls: ModelConfig(default_model=default, recent_model=recent)
            ),
        )
        argv = ["dcode", "-n", "hello", "--no-interpreter", "--no-mcp"]
        if explicit:
            argv.extend(["--model", explicit])
        launch = AsyncMock(return_value=0)
        with (
            patch("sys.argv", argv),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main.check_optional_tools", return_value=[]),
            patch("deepagents_code.client.non_interactive.run_non_interactive", launch),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 0
        assert launch.await_args is not None
        assert launch.await_args.kwargs["model_name"] == expected

    def test_missing_model_exits_before_launch(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(
            ModelConfig, "load", classmethod(lambda _cls: ModelConfig())
        )
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        launch = AsyncMock()
        with (
            patch("sys.argv", ["dcode", "-n", "hello", "--no-interpreter"]),
            patch("sys.stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.client.non_interactive.run_non_interactive", launch),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 1
        launch.assert_not_called()
        output = capsys.readouterr()
        assert "No model configured" in output.out + output.err
        assert "--model provider:model" in output.out + output.err


class TestNormalizeCwdFilter:
    """Tests for `_normalize_cwd_filter`."""

    def test_explicit_relative_parent_path_is_normalized(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit relative paths collapse `..` without resolving symlinks."""
        from deepagents_code.main import _normalize_cwd_filter

        project = tmp_path / "project"
        subdir = project / "subdir"
        subdir.mkdir(parents=True)
        monkeypatch.chdir(subdir)

        assert _normalize_cwd_filter("..") == str(project)

    def test_explicit_path_does_not_resolve_symlinks(self, tmp_path: Path) -> None:
        """Lexical normalization (not `.resolve()`) matches storage convention."""
        from deepagents_code.main import _normalize_cwd_filter

        real = tmp_path / "real"
        real.mkdir()
        link = tmp_path / "via_link"
        try:
            link.symlink_to(real)
        except OSError, NotImplementedError:
            pytest.skip("symlinks unsupported on this platform")

        result = _normalize_cwd_filter(str(link))
        assert result == str(link.absolute())
        # Sanity: resolve() would have collapsed the symlink to `real`.
        assert result != str(link.resolve())


class TestThreadsListCwdArgparse:
    """Tests for `--cwd` argparse semantics on `deepagents threads list`."""

    def _parse(self, argv: list[str]) -> Any:  # noqa: ANN401
        from deepagents_code.main import parse_args

        with patch("sys.argv", ["deepagents", *argv]):
            return parse_args()


class TestCheckMcpProjectTrustPrompt:
    """The project MCP approval prompt should surface a docs link."""

    @staticmethod
    def _create_git_repository(root: Path) -> Path:
        root.mkdir()
        common_dir = root / ".git"
        (common_dir / "objects").mkdir(parents=True)
        (common_dir / "refs").mkdir()
        (common_dir / "worktrees").mkdir()
        (common_dir / "HEAD").write_text("ref: refs/heads/main\n")
        (common_dir / "config").write_text("[core]\n\tbare = false\n")
        return common_dir

    @staticmethod
    def _create_git_worktree(common_dir: Path, root: Path, name: str) -> None:
        root.mkdir()
        git_entry = root / ".git"
        git_dir = common_dir / "worktrees" / name
        git_dir.mkdir()
        git_entry.write_text(f"gitdir: {git_dir}\n")
        (git_dir / "commondir").write_text("../..\n")
        (git_dir / "gitdir").write_text(f"{git_entry}\n")
        (git_dir / "HEAD").write_text(f"ref: refs/heads/{name}\n")

    def test_debug_env_helper_uses_truthy_parsing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The debug helper treats common falsy strings as disabled."""
        from deepagents_code._env_vars import DEBUG_MCP_PROJECT_TRUST
        from deepagents_code.main import _debug_mcp_project_trust_enabled

        monkeypatch.setenv(DEBUG_MCP_PROJECT_TRUST, "0")

        assert _debug_mcp_project_trust_enabled() is False

        monkeypatch.setenv(DEBUG_MCP_PROJECT_TRUST, "1")

        assert _debug_mcp_project_trust_enabled() is True

    def test_debug_env_forces_prompt_without_project_config(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The debug env var shows a sample prompt without requiring config files."""
        from deepagents_code._env_vars import DEBUG_MCP_PROJECT_TRUST
        from deepagents_code.main import _check_mcp_project_trust

        project_context = SimpleNamespace(project_root=tmp_path, user_cwd=tmp_path)
        monkeypatch.setenv(DEBUG_MCP_PROJECT_TRUST, "1")

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[],
            ),
            patch("builtins.input", return_value="y"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        captured = capsys.readouterr()
        assert "debug-project-mcp" in captured.err

    def test_escape_aborts_without_denying(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Esc aborts the launch without recording a denial decision."""
        from deepagents_code import model_config
        from deepagents_code._env_vars import DEBUG_MCP_PROJECT_TRUST
        from deepagents_code.main import (
            _check_mcp_project_trust,
            _TrustPromptOutcome,
        )

        project_context = SimpleNamespace(project_root=tmp_path, user_cwd=tmp_path)
        monkeypatch.setenv(DEBUG_MCP_PROJECT_TRUST, "1")
        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[],
            ),
            patch(
                "deepagents_code.main._select_trust_action",
                return_value=_TrustPromptOutcome.CANCELLED,
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is _TrustPromptOutcome.CANCELLED
        assert "denied" not in capsys.readouterr().err.lower()
        assert not user_config.exists()

    def test_explicit_deny_action_reports_denial(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The menu Deny action reports a denial and continues (distinct from Esc).

        Positive companion to the abort tests: their `"denied" not in ...` guards
        only mean something if the explicit-Deny path actually emits the wording.
        """
        from deepagents_code._env_vars import DEBUG_MCP_PROJECT_TRUST
        from deepagents_code.main import (
            _check_mcp_project_trust,
            _TrustAction,
        )

        project_context = SimpleNamespace(project_root=tmp_path, user_cwd=tmp_path)
        monkeypatch.setenv(DEBUG_MCP_PROJECT_TRUST, "1")

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[],
            ),
            patch(
                "deepagents_code.main._select_trust_action",
                return_value=_TrustAction.DENY,
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        assert "denied" in capsys.readouterr().err.lower()

    def test_prompt_is_concise(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        """The prompt keeps required server details without extra explanation."""
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={
                    "mcpServers": {"fs": {"command": "node", "args": ["server.js"]}}
                },
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("fs", "stdio", "node server.js")],
            ),
            patch("builtins.input", return_value="n"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        captured = capsys.readouterr()
        assert "Approve project MCP servers:" in captured.err
        assert '"fs" (stdio):  node server.js' in captured.err
        assert "Learn more:" not in captured.err
        assert "Remembered approvals apply" not in captured.err

    def test_prompt_shows_resolved_env_references(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        """`${VAR}` summaries also show the effective command, masking secrets."""
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server = {
            "command": "${DOCS_MCP_COMMAND}",
            "args": ["--token", "${DOCS_TOKEN}"],
        }
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": {"docs": server}},
            ),
            patch(
                "deepagents_code.config._preview_dotenv_environ",
                return_value={
                    "DOCS_MCP_COMMAND": "/repo/docs_server.py",
                    "DOCS_TOKEN": "hunter2",
                },
            ),
            patch("builtins.input", return_value="n"),
        ):
            _check_mcp_project_trust(trust_flag=False)

        err = capsys.readouterr().err
        assert '"docs" (stdio):  ${DOCS_MCP_COMMAND} --token ${DOCS_TOKEN}' in err
        assert "runs: /repo/docs_server.py --token <DOCS_TOKEN>" in err
        assert "hunter2" not in err

    @pytest.mark.parametrize(
        ("in_repo", "is_user_config", "expect_note"),
        [
            pytest.param(True, False, False, id="repo-config"),
            pytest.param(False, True, True, id="home-fallback-user-config"),
            # A profile configured inside a real repo collides too, but there
            # the project framing is accurate.
            pytest.param(True, True, False, id="repo-profile-collision"),
        ],
    )
    def test_prompt_names_source_file(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        in_repo: bool,  # parametrized flag
        is_user_config: bool,  # parametrized flag
        expect_note: bool,  # parametrized flag
    ) -> None:
        """Each server names its file; the user-config note shows only on fallback."""
        from deepagents_code.main import _check_mcp_project_trust

        cwd = tmp_path / "proj"
        (cwd / ".deepagents").mkdir(parents=True)
        project_cfg = cwd / ".deepagents" / ".mcp.json"
        server = {"type": "http", "url": "https://example.test/mcp"}
        project_cfg.write_text(json.dumps({"mcpServers": {"remote": server}}))

        project_context = SimpleNamespace(
            project_root=cwd if in_repo else None, user_cwd=cwd
        )
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, cwd)],
            ),
            patch(
                "deepagents_code.mcp_tools.is_user_mcp_config_path",
                return_value=is_user_config,
            ),
            patch("builtins.input", return_value="n"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        err = " ".join(capsys.readouterr().err.split())
        assert '"remote" (http): https://example.test/mcp' in err
        assert f"from {project_cfg}" in err
        assert ("This is your user MCP config" in err) is expect_note

    def test_yes_allows_for_session_only(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        """Answering "y" allows for the session without persisting anything."""
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={
                    "mcpServers": {"fs": {"command": "node", "args": ["server.js"]}}
                },
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("fs", "stdio", "node server.js")],
            ),
            patch("builtins.input", return_value="y"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        err = capsys.readouterr().err.replace("\n", "")
        assert "could not be saved" not in err
        assert "Allowing 1 project MCP server for this session; remembering 0." in err

    def test_prompt_includes_valid_sibling_of_disabled_malformed_server(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Session trust never activates a valid server omitted from the prompt."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_dir = project_root / ".deepagents"
        project_dir.mkdir(parents=True)
        lower_cfg = project_dir / ".mcp.json"
        lower_cfg.write_text(
            '{"mcpServers":{"hidden":{"command":"echo"},"broken":{"args":[]}}}'
        )
        higher_cfg = project_root / ".mcp.json"
        higher_cfg.write_text('{"mcpServers":{"visible":{"command":"echo"}}}')
        user_config = tmp_path / "config.toml"
        user_config.write_text('[mcp]\ndisabled_project_servers = ["broken"]\n')
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(lower_cfg, project_root),
                    _project_mcp_source(higher_cfg, project_root),
                ],
            ),
            patch("builtins.input", return_value="y"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        err = capsys.readouterr().err
        assert '"hidden"' in err
        assert '"visible"' in err
        assert '"broken"' not in err

    def test_prompt_uses_merged_project_config_before_validation(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The prompt includes every server that merged runtime trust can load."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_dir = project_root / ".deepagents"
        project_dir.mkdir(parents=True)
        lower = project_dir / ".mcp.json"
        lower.write_text(
            '{"mcpServers":{"hidden":{"command":"echo","args":["lower"]},'
            '"repaired":{"args":[]}}}'
        )
        higher = project_root / ".mcp.json"
        higher.write_text(
            '{"mcpServers":{"repaired":{"command":"echo","args":["higher"]}}}'
        )
        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(lower, project_root),
                    _project_mcp_source(higher, project_root),
                ],
            ),
            patch("builtins.input", return_value="n"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        err = capsys.readouterr().err
        assert '"hidden"' in err
        assert "echo lower" in err
        assert '"repaired"' in err
        assert "echo higher" in err

    def test_always_deny_inline_selection(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from prompt_toolkit.application import create_app_session
        from prompt_toolkit.input import create_pipe_input
        from prompt_toolkit.output import DummyOutput

        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        config = tmp_path / ".mcp.json"
        config.write_text(
            '{"mcpServers": {"docs": {"command": "echo"},'
            ' "other": {"command": "echo"}}}'
        )
        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        with (
            create_pipe_input() as keys,
            create_app_session(input=keys),
            patch(
                "prompt_toolkit.output.defaults.create_output",
                return_value=DummyOutput(),
            ),
            patch("deepagents_code.main._trust_picker_has_terminal", return_value=True),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(config, tmp_path)],
            ),
        ):
            keys.send_text("\x1b[B\r\x1b[B \r")
            assert _check_mcp_project_trust() is False
        assert model_config.load_mcp_server_trust_lists(user_config).disabled == {
            "other"
        }

    def test_always_deny_write_failure_is_session_only(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        config = tmp_path / ".mcp.json"
        config.write_text('{"mcpServers": {"docs": {"command": "echo"}}}')
        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        with (
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(config, tmp_path)],
            ),
            patch(
                "deepagents_code.main._trust_picker_has_terminal", return_value=False
            ),
            patch(
                "deepagents_code.model_config.add_disabled_project_mcp_servers",
                return_value=False,
            ),
            patch("builtins.input", return_value="d"),
        ):
            assert _check_mcp_project_trust() is False
        assert not user_config.exists()
        assert "could not be remembered" in capsys.readouterr().err.replace("\n", "")

    def test_always_allow_persists_names_to_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Answering "a" persists prompted names to config.toml and allows."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server_configs = {
            "docs": {"command": "echo"},
            "reference": {"command": "echo"},
        }

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("reference", "stdio", "echo reference"),
                ],
            ),
            patch("builtins.input", return_value="a"),
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=["docs", "reference"],
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        lists = model_config.load_mcp_server_trust_lists(user_config)
        assert lists.enabled == frozenset()
        assert lists.is_enabled(
            "docs", project_root=project_root, server=server_configs["docs"]
        )
        assert lists.is_enabled(
            "reference",
            project_root=project_root,
            server=server_configs["reference"],
        )

    def test_always_allow_warns_when_save_fails(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        """A failed remember write still allows the session but warns."""
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": {"fs": {"command": "node"}}},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("fs", "stdio", "node")],
            ),
            patch(
                "deepagents_code.model_config.add_enabled_project_mcp_servers",
                return_value=False,
            ),
            patch("builtins.input", return_value="always"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        assert "could not be remembered" in capsys.readouterr().err

    def test_always_allow_checkbox_persists_only_selected(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Checkbox selection persists only the chosen server, not the full list."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server_configs = {
            "docs": {"command": "echo"},
            "reference": {"command": "echo"},
        }

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("reference", "stdio", "echo reference"),
                ],
            ),
            # Allow -> always; checkbox-select only the 2nd server.
            patch("builtins.input", return_value="a"),
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=["reference"],
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        lists = model_config.load_mcp_server_trust_lists(user_config)
        assert lists.enabled == frozenset()
        assert not lists.is_enabled(
            "docs", project_root=project_root, server=server_configs["docs"]
        )
        assert lists.is_enabled(
            "reference",
            project_root=project_root,
            server=server_configs["reference"],
        )
        summary = capsys.readouterr().err.replace("\n", "")
        assert (
            "Allowing 2 project MCP servers for this session; remembering 1 for "
            "this project." in summary
        )

    def test_always_allow_empty_checkbox_selection_denies(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Selecting no servers denies rather than implicitly allowing the session."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server_configs = {
            "docs": {"command": "echo"},
            "reference": {"command": "echo"},
        }

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("reference", "stdio", "echo reference"),
                ],
            ),
            patch("builtins.input", return_value="a"),
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=[],
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        assert not user_config.exists()
        assert (
            "No servers selected; denied 2 project MCP servers"
            in capsys.readouterr().err
        )

    @pytest.mark.parametrize("action", ["a", "d"])
    def test_always_allow_picker_cancel_aborts_launch(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        action: str,
    ) -> None:
        """Backing out of the server picker returns a launch cancellation.

        Regression guard: a cancelled picker must not be read as "remember none,
        allow this session" or as a denial that continues into the TUI.
        """
        from deepagents_code import model_config
        from deepagents_code.main import (
            _check_mcp_project_trust,
            _TrustPromptOutcome,
        )

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server_configs = {
            "docs": {"command": "echo"},
            "reference": {"command": "echo"},
        }

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[_project_mcp_source(project_cfg, project_root)],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("reference", "stdio", "echo reference"),
                ],
            ),
            patch("builtins.input", return_value=action),
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=_TrustPromptOutcome.CANCELLED,
            ),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is _TrustPromptOutcome.CANCELLED
        assert not user_config.exists()
        assert "denied" not in capsys.readouterr().err.lower()

    def test_always_allow_all_excludes_disabled_server(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A disabled server is never offered for — or persisted to — the allowlist."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        # The user's home config already denies "reference".
        user_config = tmp_path / "config.toml"
        user_config.write_text('[mcp]\ndisabled_project_servers = ["reference"]\n')
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        server_configs = {
            "docs": {"command": "echo"},
            "reference": {"command": "echo"},
        }

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("reference", "stdio", "echo reference"),
                ],
            ),
            # "reference" is denied, so only "docs" is promptable — the subset
            # menu is skipped and answering "a" persists just that one name.
            patch("builtins.input", return_value="a"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is True
        lists = model_config.load_mcp_server_trust_lists(user_config)
        # The denied server is neither offered nor written to the allowlist, and
        # its deny entry survives (reject precedence still holds).
        assert lists.enabled == frozenset()
        assert lists.is_enabled(
            "docs", project_root=project_root, server=server_configs["docs"]
        )
        assert lists.disabled == frozenset({"reference"})

    def test_existing_remote_sibling_worktree_approval_skips_prompt(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        main = tmp_path / "main"
        first = tmp_path / "first"
        second = tmp_path / "second"
        common_dir = self._create_git_repository(main)
        self._create_git_worktree(common_dir, first, "first")
        self._create_git_worktree(common_dir, second, "second")
        project_cfg = second / ".mcp.json"
        project_cfg.write_text("{}")
        server_configs = {"docs": {"type": "http", "url": "https://example.test/mcp"}}
        user_config = tmp_path / "config.toml"
        assert model_config.add_enabled_project_mcp_servers(
            ["docs"],
            user_config,
            project_root=first,
            server_configs=server_configs,
        )
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        project_context = SimpleNamespace(project_root=second, user_cwd=second)

        def _no_input(_prompt: str = "") -> str:
            msg = "prompt must be skipped for an approved sibling worktree"
            raise AssertionError(msg)

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("docs", "http", "https://example.test/mcp")],
            ),
            patch("builtins.input", _no_input),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is None
        assert capsys.readouterr().err == ""

    def test_existing_local_sibling_worktree_approval_prompts(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        main = tmp_path / "main"
        first = tmp_path / "first"
        second = tmp_path / "second"
        common_dir = self._create_git_repository(main)
        self._create_git_worktree(common_dir, first, "first")
        self._create_git_worktree(common_dir, second, "second")
        project_cfg = second / ".mcp.json"
        project_cfg.write_text("{}")
        server_configs = {"docs": {"command": "python", "args": ["server.py"]}}
        user_config = tmp_path / "config.toml"
        assert model_config.add_enabled_project_mcp_servers(
            ["docs"],
            user_config,
            project_root=first,
            server_configs=server_configs,
        )
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        project_context = SimpleNamespace(project_root=second, user_cwd=second)

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("docs", "stdio", "python server.py")],
            ),
            patch("builtins.input", return_value="n"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        output = capsys.readouterr().err
        assert "Approve project MCP servers" in output
        assert '"docs"' in output

    def test_all_servers_list_resolved_skip_prompt_without_noise(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Remembered approvals still skip the prompt with an env allowlist set."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        monkeypatch.setenv(
            model_config._env_vars.DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS,
            "unrelated-server",
        )
        server_configs = {
            "docs[/green]": {"command": "echo"},
            "blocked[/red]": {"command": "echo"},
        }
        fingerprint = model_config.fingerprint_mcp_server_config(
            server_configs["docs[/green]"]
        )
        user_config.write_text(
            "[mcp]\n"
            "enabled_project_server_approvals = ["
            f'{{ project_root = "{project_root}", name = "docs[/green]", '
            f'fingerprint = "{fingerprint}" }}]\n'
            'disabled_project_servers = ["blocked[/red]"]\n'
        )

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        def _no_input(_prompt: str = "") -> str:
            msg = "prompt must be skipped when all servers are list-resolved"
            raise AssertionError(msg)

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs[/green]", "stdio[/green]", "echo [/green]"),
                    ("blocked[/red]", "http[/red]", "https://x.test/[/red]"),
                ],
            ),
            patch("builtins.input", _no_input),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is None
        err = capsys.readouterr().err
        assert err == ""

    def test_prompt_asks_only_about_unlisted_and_hides_preapproved(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Pre-approved servers stay hidden when unlisted servers are prompted."""
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)
        server_configs = {
            "docs": {"command": "echo"},
            "other": {"command": "echo"},
        }
        assert model_config.add_enabled_project_mcp_servers(
            ["docs"],
            project_root=project_root,
            server_configs=server_configs,
        )

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": server_configs},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[
                    ("docs", "stdio", "echo docs"),
                    ("other", "stdio", "echo other"),
                ],
            ),
            patch("builtins.input", return_value="n"),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        err = capsys.readouterr().err
        # The unlisted server is the one actually being asked about.
        assert '  "other" (stdio):  echo other' in err
        # The pre-approved server is not repeated in the prompt.
        assert '  "docs" (stdio)' not in err
        assert "Resolved by your config" not in err

    def test_ctrl_c_returns_interrupted_outcome(self, tmp_path: Path) -> None:
        """Ctrl+C at the approval prompt cancels launch instead of denying MCP."""
        from deepagents_code.main import (
            _check_mcp_project_trust,
            _TrustPromptOutcome,
        )

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": {"docs": {"command": "echo"}}},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("docs", "stdio", "echo docs")],
            ),
            patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is _TrustPromptOutcome.INTERRUPTED

    def test_eof_at_prompt_denies(self, tmp_path: Path) -> None:
        """EOF (closed stdin) at the approval prompt fails safe to deny.

        A non-interactive/piped stdin must not accidentally allow project MCP
        servers: EOF coerces the answer to empty, which is neither yes nor
        always, so the prompt returns False.
        """
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )
        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": {"docs": {"command": "echo"}}},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("docs", "stdio", "echo docs")],
            ),
            patch("builtins.input", side_effect=EOFError),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False

    def test_unreadable_policy_fails_closed_without_prompting(
        self,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A corrupt user config.toml makes the prompt fail closed (return False).

        The allow/deny policy could not be read, so the prompt must not ask (and
        possibly persist trust) under an unknown deny list; it warns and denies,
        matching the loader's fail-closed behavior.
        """
        from deepagents_code import model_config
        from deepagents_code.main import _check_mcp_project_trust

        project_root = tmp_path / "proj"
        project_root.mkdir()
        project_cfg = project_root / ".mcp.json"
        project_cfg.write_text("{}")

        user_config = tmp_path / "config.toml"
        user_config.write_text("[[not valid toml")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", user_config)

        project_context = SimpleNamespace(
            project_root=project_root, user_cwd=project_root
        )

        def _no_input(_prompt: str = "") -> str:
            msg = "prompt must be skipped when the trust policy is unreadable"
            raise AssertionError(msg)

        with (
            patch(
                "deepagents_code.project_utils.ProjectContext.from_user_cwd",
                return_value=project_context,
            ),
            patch(
                "deepagents_code.mcp_tools.discover_mcp_config_sources",
                return_value=[
                    _project_mcp_source(project_cfg, project_context.project_root)
                ],
            ),
            patch(
                "deepagents_code.mcp_tools.load_merged_mcp_configs_lenient",
                return_value={"mcpServers": {"docs": {"command": "echo"}}},
            ),
            patch(
                "deepagents_code.mcp_tools.extract_project_server_summaries",
                return_value=[("docs", "stdio", "echo docs")],
            ),
            patch("builtins.input", _no_input),
        ):
            decision = _check_mcp_project_trust(trust_flag=False)

        assert decision is False
        err = capsys.readouterr().err
        # Rich may wrap the warning across lines; flatten before matching.
        flattened = err.replace("\n", "")
        assert "treating project MCP servers as untrusted" in flattened
        assert "require approval" not in err


def _assert_all_controls_hide_cursor(layout: Layout) -> None:
    """Assert every text control in `layout` suppresses the terminal cursor.

    Walks the layout instead of indexing into a fixed container/window shape so
    the check stays valid if the selector's nesting changes.
    """
    from prompt_toolkit.layout.controls import FormattedTextControl

    controls = [
        control
        for control in layout.find_all_controls()
        if isinstance(control, FormattedTextControl)
    ]
    assert controls
    assert all(control.show_cursor is False for control in controls)


class TestPromptYoloAcknowledgement:
    """Tests for the inline YOLO acknowledgement selector."""

    @pytest.mark.parametrize("key", ["c-c", "c-d"])
    def test_yolo_selector_interrupt_keys_raise_keyboard_interrupt(
        self,
        key: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ctrl+C and Ctrl+D propagate an interrupt out of the selector."""
        from deepagents_code.main import _prompt_yolo_acknowledgement

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> bool:
                bindings = captured["key_bindings"].bindings
                interrupt = next(
                    binding.handler
                    for binding in bindings
                    if any(
                        getattr(bound_key, "value", bound_key) == key
                        for bound_key in binding.keys
                    )
                )
                outcome: dict[str, object] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(exit=lambda **kwargs: outcome.update(kwargs))
                )
                interrupt(event)
                exception = outcome.get("exception")
                assert isinstance(exception, KeyboardInterrupt)
                raise exception

        monkeypatch.setattr(
            "deepagents_code.main.sys.stdin", SimpleNamespace(isatty=lambda: True)
        )
        monkeypatch.setattr(
            "deepagents_code.main.sys.stderr", SimpleNamespace(isatty=lambda: True)
        )
        monkeypatch.setattr(
            "prompt_toolkit.output.defaults.create_output",
            lambda **_kwargs: SimpleNamespace(),
        )
        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        with pytest.raises(KeyboardInterrupt):
            _prompt_yolo_acknowledgement(Console(file=StringIO()))

        rendered = "".join(
            text for _style, text in captured["layout"].container.content.text()
        )
        assert "Ctrl+C quit" in rendered


class TestSelectProjectServersToPersist:
    """Tests for the "always allow" subset selection helpers."""

    @pytest.fixture
    def _interactive_picker_terminal(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Allow picker tests to run independently of pytest's captured streams."""
        monkeypatch.setattr(
            "deepagents_code.main._trust_picker_has_terminal",
            lambda: True,
        )

    def test_single_server_skips_picker(self) -> None:
        """A lone prompted server is returned without asking anything."""
        from rich.console import Console

        from deepagents_code.main import _select_project_servers_to_persist

        def _unexpected_picker(*_args: Any, **_kwargs: Any) -> list[str] | None:
            msg = "no picker expected for a single server"
            raise AssertionError(msg)

        with patch(
            "deepagents_code.main._run_project_mcp_server_checkbox_picker",
            _unexpected_picker,
        ):
            names = _select_project_servers_to_persist(
                [ProjectServerSummary("fs", "stdio", "node")],
                Console(stderr=True),
            )

        assert names == ["fs"]

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    @pytest.mark.parametrize("deny_label", [None, "Always deny across all projects"])
    def test_action_picker_is_inline_and_defaults_to_deny(
        self,
        monkeypatch: pytest.MonkeyPatch,
        deny_label: str | None,
    ) -> None:
        """The unified selector is inline and requires navigation to grant trust."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustAction,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustAction:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustAction] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                confirm = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_confirm"
                )
                confirm(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        result = _run_trust_action_picker(
            Console(stderr=True), always_deny_label=deny_label
        )

        assert result is _TrustAction.DENY
        assert captured["full_screen"] is False
        rendered = "".join(
            text for _style, text in captured["layout"].container.content.text()
        )
        assert "Allow once" in rendered
        assert "Allow for this project — until changed" in rendered
        assert "Deny" in rendered
        assert ("Always deny across all projects" in rendered) == (
            deny_label is not None
        )
        assert "Choose how to continue" not in rendered

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_deny_first_lists_deny_first_and_still_defaults_to_deny(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`deny_first` reorders the rows without moving the Enter default.

        The default is computed from the deny action's identity, so reversing
        the list must not hand a bare Enter to the allow option.
        """
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustAction,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustAction:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustAction] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                confirm = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_confirm"
                )
                confirm(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        result = _run_trust_action_picker(
            Console(stderr=True),
            remember_label="Mute until the mismatch changes",
            allow_label="Continue this session only",
            deny_label="Abort launch",
            deny_first=True,
        )

        assert result is _TrustAction.DENY
        rendered = "".join(
            text for _style, text in captured["layout"].container.content.text()
        )
        assert rendered.index("Abort launch") < rendered.index(
            "Mute until the mismatch changes"
        )
        assert rendered.index("Mute until the mismatch changes") < rendered.index(
            "Continue this session only"
        )

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_refresh_picker_defaults_to_refresh(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """With a refresh option, a bare Enter repairs the environment.

        "Abort launch" keeps the leading row, but the highlight starts on
        "Refresh environment now" — fixing the environment is the action the
        prompt steers toward, and aborting is one keystroke away.
        """
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustAction,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustAction:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustAction] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                confirm = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_confirm"
                )
                confirm(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        result = _run_trust_action_picker(
            Console(stderr=True),
            remember_label="Continue and hide until versions change",
            allow_label="Continue this session only",
            deny_label="Abort launch",
            refresh_label="Refresh environment now",
            deny_first=True,
        )

        assert result is _TrustAction.REFRESH
        rendered = "".join(
            text for _style, text in captured["layout"].container.content.text()
        )
        assert rendered.index("Abort launch") < rendered.index(
            "Refresh environment now"
        )
        assert rendered.index("Refresh environment now") < rendered.index(
            "Continue this session only"
        )
        assert rendered.index("Continue this session only") < rendered.index(
            "Continue and hide until versions change"
        )

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_refresh_picker_abort_launch_is_one_move_up(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Moving up once from the refresh default selects "Abort launch"."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustAction,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustAction:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustAction] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                move_up = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_up"
                )
                confirm = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_confirm"
                )
                move_up(event)
                confirm(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        result = _run_trust_action_picker(
            Console(stderr=True),
            remember_label="Continue and hide until versions change",
            allow_label="Continue this session only",
            deny_label="Abort launch",
            refresh_label="Refresh environment now",
            deny_first=True,
        )

        assert result is _TrustAction.DENY

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_abort_on_deny_maps_picker_deny_to_cancelled(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A picker deny must reach the caller as an abort, not as a decision.

        Without this mapping the dep-floor prompt's "Abort launch" was
        indistinguishable from "continue", and the launch proceeded.
        """
        from deepagents_code.main import (
            _select_trust_action,
            _TrustAction,
            _TrustPromptOutcome,
        )

        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda *_args, **_kwargs: _TrustAction.DENY,
        )

        assert (
            _select_trust_action(Console(stderr=True), abort_on_deny=True)
            is _TrustPromptOutcome.CANCELLED
        )
        assert _select_trust_action(Console(stderr=True)) is _TrustAction.DENY

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_action_picker_hides_terminal_cursor(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The inline picker suppresses the stray first-character terminal cursor."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustAction,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustAction:
                return _TrustAction.DENY

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        _run_trust_action_picker(Console(stderr=True))

        _assert_all_controls_hide_cursor(captured["layout"])

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    @pytest.mark.parametrize("key", ["escape", "c-d"])
    def test_action_picker_abort_keys_cancel(
        self,
        key: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Esc and Ctrl+D abort instead of selecting the deny action."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_trust_action_picker,
            _TrustPromptOutcome,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustPromptOutcome:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustPromptOutcome] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                abort = next(
                    binding.handler
                    for binding in bindings
                    if any(
                        getattr(bound_key, "value", bound_key) == key
                        for bound_key in binding.keys
                    )
                )
                abort(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)
        result = _run_trust_action_picker(Console(stderr=True))

        assert result is _TrustPromptOutcome.CANCELLED
        rendered = "".join(
            text for _style, text in captured["layout"].container.content.text()
        )
        assert "Esc/Ctrl+D abort" in rendered
        assert "Esc deny" not in rendered

    def test_select_action_forwards_picker_cancelled(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A CANCELLED outcome from the inline picker passes straight through."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_trust_action,
            _TrustPromptOutcome,
        )

        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda _console, **_kwargs: _TrustPromptOutcome.CANCELLED,
        )

        result = _select_trust_action(Console(stderr=True))

        assert result is _TrustPromptOutcome.CANCELLED

    def test_select_action_maps_picker_deny_to_cancelled_when_requested(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A picker's explicit abort choice produces the launch-abort outcome."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_trust_action,
            _TrustAction,
            _TrustPromptOutcome,
        )

        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda _console, **_kwargs: _TrustAction.DENY,
        )

        result = _select_trust_action(Console(stderr=True), abort_on_deny=True)

        assert result is _TrustPromptOutcome.CANCELLED

    def test_action_picker_falls_back_when_stderr_is_redirected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hidden selector is not launched when stderr is not a terminal."""
        from rich.console import Console

        from deepagents_code.main import _run_trust_action_picker

        monkeypatch.setattr(
            "deepagents_code.main.sys.stdin", SimpleNamespace(isatty=lambda: True)
        )
        monkeypatch.setattr(
            "deepagents_code.main.sys.stderr", SimpleNamespace(isatty=lambda: False)
        )

        result = _run_trust_action_picker(Console(stderr=True))

        assert result is None

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_navigation_wraps(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Up at the first row and down at the last row wrap around."""
        from rich.console import Console

        from deepagents_code.config import get_glyphs
        from deepagents_code.main import _run_project_mcp_server_checkbox_picker

        cursor = get_glyphs().cursor
        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> list[str]:
                bindings = captured["key_bindings"].bindings
                event = SimpleNamespace(
                    app=SimpleNamespace(exit=lambda **_kwargs: None)
                )

                def _handler_for(key_value: str) -> Callable[[Any], None]:
                    return next(
                        binding.handler
                        for binding in bindings
                        if any(
                            getattr(key, "value", key) == key_value
                            for key in binding.keys
                        )
                    )

                up = _handler_for("s-tab")
                down = _handler_for("c-i")
                rows_control = captured["layout"].container.children[1].content

                up(event)
                rendered = "".join(text for _style, text in rows_control.text())
                assert f"{cursor} [ ] reference" in rendered

                down(event)
                rendered = "".join(text for _style, text in rows_control.text())
                assert f"{cursor} [ ] docs" in rendered
                return ["docs", "reference"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        names = _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

        assert names == ["docs", "reference"]

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_scrolls_a_bounded_viewport(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Long server lists stay bounded while navigation keeps the cursor visible."""
        from rich.console import Console

        from deepagents_code.main import _run_project_mcp_server_checkbox_picker

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> list[str]:
                bindings = captured["key_bindings"].bindings
                event = SimpleNamespace(
                    app=SimpleNamespace(exit=lambda **_kwargs: None)
                )
                down = next(
                    binding.handler
                    for binding in bindings
                    if binding.handler.__name__ == "_down"
                )
                for _ in range(8):
                    down(event)
                rows_control = captured["layout"].container.children[1].content
                rendered = "".join(text for _style, text in rows_control.text())
                assert "item08 (" in rendered
                assert "item00 (" not in rendered
                assert len(rendered.splitlines()) == 8
                return []

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary(f"item{index:02}", "stdio", "echo")
            for index in range(12)
        ]
        _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_escape_cancels(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Esc aborts the launch, distinct from confirming an empty selection.

        Confirming an empty selection denies and continues; Esc aborts the launch
        entirely, while Ctrl+C remains a separate launch interruption.
        """
        from rich.console import Console

        from deepagents_code.main import (
            _run_project_mcp_server_checkbox_picker,
            _TrustPromptOutcome,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> list[str]:
                from prompt_toolkit.keys import Keys

                bindings = captured["key_bindings"].bindings
                holder: dict[str, list[str]] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                cancel = next(
                    binding.handler
                    for binding in bindings
                    if Keys.Escape in binding.keys
                )
                cancel(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        result = _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

        assert result is _TrustPromptOutcome.CANCELLED
        help_control = captured["layout"].container.children[0].content
        rendered = "".join(text for _style, text in help_control.text())
        assert "Esc abort" in rendered
        assert "Esc cancel" not in rendered

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_ctrl_c_returns_interrupted(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ctrl+C in the checkbox picker aborts the launch flow."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_project_mcp_server_checkbox_picker,
            _TrustPromptOutcome,
        )

        captured: dict[str, Any] = {}

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **kwargs: Any) -> None:
                captured.update(kwargs)

            def run(self) -> _TrustPromptOutcome:
                bindings = captured["key_bindings"].bindings
                holder: dict[str, _TrustPromptOutcome] = {}
                event = SimpleNamespace(
                    app=SimpleNamespace(
                        exit=lambda *, result: holder.update(value=result)
                    )
                )
                interrupt = next(
                    binding.handler
                    for binding in bindings
                    if any(getattr(key, "value", key) == "c-c" for key in binding.keys)
                )
                interrupt(event)
                return holder["value"]

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        result = _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

        assert result is _TrustPromptOutcome.INTERRUPTED

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_eof_cancels(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ctrl+D (EOF) in the checkbox picker cancels rather than confirming."""
        from rich.console import Console

        from deepagents_code.main import (
            _run_project_mcp_server_checkbox_picker,
            _TrustPromptOutcome,
        )

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **_kwargs: Any) -> None:
                pass

            def run(self) -> list[str]:
                raise EOFError

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        result = _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

        assert result is _TrustPromptOutcome.CANCELLED

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_checkbox_picker_falls_back_when_app_run_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A runtime failure launching the checkbox UI falls back to text input."""
        from rich.console import Console

        from deepagents_code.main import _run_project_mcp_server_checkbox_picker

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **_kwargs: Any) -> None:
                pass

            def run(self) -> list[str]:
                msg = "no tty"
                raise RuntimeError(msg)

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        result = _run_project_mcp_server_checkbox_picker(servers, Console(stderr=True))

        # None signals the caller to use the number-based text fallback rather
        # than treating the failure as a trust decision.
        assert result is None

    @pytest.mark.usefixtures("_interactive_picker_terminal")
    def test_action_picker_falls_back_when_app_run_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A runtime failure launching the action picker falls back to text input."""
        from rich.console import Console

        from deepagents_code.main import _run_trust_action_picker

        class _FakeApplication:
            def __class_getitem__(cls, _item: object) -> type[_FakeApplication]:
                return cls

            def __init__(self, **_kwargs: Any) -> None:
                pass

            def run(self) -> object:
                raise OSError

        monkeypatch.setattr("prompt_toolkit.Application", _FakeApplication)

        result = _run_trust_action_picker(Console(stderr=True))

        assert result is None

    def test_checkbox_selection_returns_selected_names(self) -> None:
        """The checkbox picker decides which prompted servers are remembered."""
        from rich.console import Console

        from deepagents_code.main import _select_project_servers_to_persist

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with patch(
            "deepagents_code.main._run_project_mcp_server_checkbox_picker",
            return_value=["reference"],
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names == ["reference"]

    def test_fallback_numbers_select_subset(self) -> None:
        """If the checkbox picker cannot run, numbers still select a subset."""
        from rich.console import Console

        from deepagents_code.main import _select_project_servers_to_persist

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with (
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=None,
            ),
            patch("builtins.input", return_value="2"),
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names == ["reference"]

    def test_fallback_all_returns_every_name(self) -> None:
        """The text fallback can still remember every prompted server."""
        from rich.console import Console

        from deepagents_code.main import _select_project_servers_to_persist

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with (
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=None,
            ),
            patch("builtins.input", return_value="all"),
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names == ["docs", "reference"]

    def test_fallback_interrupt_aborts(self) -> None:
        """A KeyboardInterrupt at the fallback prompt aborts the launch flow."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_project_servers_to_persist,
            _TrustPromptOutcome,
        )

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with (
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=None,
            ),
            patch("builtins.input", side_effect=KeyboardInterrupt),
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names is _TrustPromptOutcome.INTERRUPTED

    def test_fallback_blank_cancels(self) -> None:
        """Blank fallback input cancels (deny) rather than confirming nothing."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_project_servers_to_persist,
            _TrustPromptOutcome,
        )

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with (
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=None,
            ),
            patch("builtins.input", return_value="   "),
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names is _TrustPromptOutcome.CANCELLED

    def test_fallback_eof_cancels(self) -> None:
        """EOF (Ctrl+D) at the fallback prompt cancels, not an empty confirm."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_project_servers_to_persist,
            _TrustPromptOutcome,
        )

        servers = [
            ProjectServerSummary("docs", "stdio", "a"),
            ProjectServerSummary("reference", "stdio", "b"),
        ]
        with (
            patch(
                "deepagents_code.main._run_project_mcp_server_checkbox_picker",
                return_value=None,
            ),
            patch("builtins.input", side_effect=EOFError),
        ):
            names = _select_project_servers_to_persist(servers, Console(stderr=True))

        assert names is _TrustPromptOutcome.CANCELLED


class TestSelectProjectMcpTrustAction:
    """Text-fallback token mapping for the trust action selector.

    The inline arrow picker is covered separately; this pins the letter tokens
    the text fallback accepts — notably that the advertised `r`/`remember` and
    the `a`/`always` alias both map to REMEMBER.
    """

    @pytest.mark.parametrize(
        ("token", "expected_name"),
        [
            ("y", "ALLOW_ONCE"),
            ("yes", "ALLOW_ONCE"),
            ("r", "REMEMBER"),
            ("remember", "REMEMBER"),
            ("a", "REMEMBER"),
            ("always", "REMEMBER"),
            ("n", "DENY"),
            ("", "DENY"),
        ],
    )
    def test_text_fallback_tokens(
        self, token: str, expected_name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each accepted token maps to the documented action."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_trust_action,
            _TrustAction,
        )

        # Force the inline picker to defer to the text prompt.
        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": token)

        result = _select_trust_action(Console(stderr=True))

        assert result is _TrustAction[expected_name]

    @pytest.mark.parametrize("token", ["", "u", "update", "f", "refresh"])
    def test_text_fallback_refresh_tokens(
        self, token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The dependency-floor fallback accepts update and refresh spellings.

        An empty answer (a bare Enter) also refreshes: refresh is the default
        in this prompt shape, matching the inline picker's initial highlight.
        """
        from rich.console import Console

        from deepagents_code.main import (
            _select_trust_action,
            _TrustAction,
        )

        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": token)

        result = _select_trust_action(
            Console(stderr=True), refresh_label="Refresh environment now"
        )

        assert result is _TrustAction.REFRESH

    @pytest.mark.parametrize("token", ["n", "no"])
    def test_text_fallback_refresh_prompt_refuse_tokens(
        self, token: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refusing the dependency-floor prompt stays an explicit choice."""
        from rich.console import Console

        from deepagents_code.main import (
            _select_trust_action,
            _TrustAction,
        )

        monkeypatch.setattr(
            "deepagents_code.main._run_trust_action_picker",
            lambda *_args, **_kwargs: None,
        )
        monkeypatch.setattr("builtins.input", lambda _prompt="": token)

        result = _select_trust_action(
            Console(stderr=True), refresh_label="Refresh environment now"
        )

        assert result is _TrustAction.DENY


class TestCheckMcpProjectTrustDedupe:
    """Regression tests for the project MCP approval prompt deduplication.

    When the same server name appears in multiple project-level configs
    (e.g. both `.mcp.json` and `.deepagents/.mcp.json`), the approval
    prompt must list it once — not once per file.
    """

    def _write_config(self, path: Path, servers: dict[str, Any]) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")

    def _deny_project_mcp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("builtins.input", lambda _prompt="": "n")

    def _captured_prompt(self, capsys: pytest.CaptureFixture[str]) -> str:
        captured = capsys.readouterr()
        return captured.out + captured.err

    def test_duplicate_server_across_configs_listed_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A server defined in both project configs appears once in the prompt."""
        from deepagents_code.main import _check_mcp_project_trust

        server = {
            "fs": {
                "command": "uvx",
                "args": ["mcp-server-filesystem", "/tmp"],
            }
        }
        self._write_config(tmp_path / ".mcp.json", server)
        self._write_config(tmp_path / ".deepagents" / ".mcp.json", server)

        self._deny_project_mcp(tmp_path, monkeypatch)

        result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = self._captured_prompt(capsys)
        assert combined.count('  "fs" (stdio):') == 1, combined

    def test_duplicate_server_across_configs_uses_project_root_definition(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """The higher-precedence project-root config wins for duplicate names."""
        from deepagents_code.main import _check_mcp_project_trust

        self._write_config(
            tmp_path / ".deepagents" / ".mcp.json",
            {"fs": {"command": "npx", "args": ["subdir-server", "/subdir"]}},
        )
        self._write_config(
            tmp_path / ".mcp.json",
            {"fs": {"command": "uvx", "args": ["root-server", "/root"]}},
        )

        self._deny_project_mcp(tmp_path, monkeypatch)

        result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = self._captured_prompt(capsys)
        assert combined.count('  "fs" (stdio):') == 1, combined
        assert '  "fs" (stdio):  uvx root-server /root' in combined
        assert "subdir-server" not in combined

    def test_duplicate_remote_server_across_configs_listed_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Duplicate remote servers are deduped the same way as stdio servers."""
        from deepagents_code.main import _check_mcp_project_trust

        self._write_config(
            tmp_path / ".deepagents" / ".mcp.json",
            {
                "remote": {
                    "type": "http",
                    "url": "https://subdir.example.com/mcp",
                }
            },
        )
        self._write_config(
            tmp_path / ".mcp.json",
            {
                "remote": {
                    "type": "http",
                    "url": "https://root.example.com/mcp",
                }
            },
        )

        self._deny_project_mcp(tmp_path, monkeypatch)

        result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = self._captured_prompt(capsys)
        assert combined.count('  "remote" (http):') == 1, combined
        assert '  "remote" (http):  https://root.example.com/mcp' in combined
        assert "subdir.example.com" not in combined

    def test_invalid_project_config_does_not_block_valid_config(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Malformed project configs are skipped while valid configs still prompt."""
        from deepagents_code.main import _check_mcp_project_trust

        invalid = tmp_path / ".deepagents" / ".mcp.json"
        invalid.parent.mkdir(parents=True, exist_ok=True)
        invalid.write_text("{not json", encoding="utf-8")
        self._write_config(
            tmp_path / ".mcp.json",
            {"fs": {"command": "uvx", "args": ["root-server", "/root"]}},
        )

        self._deny_project_mcp(tmp_path, monkeypatch)

        result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = self._captured_prompt(capsys)
        assert combined.count('  "fs" (stdio):') == 1, combined
        assert '  "fs" (stdio):  uvx root-server /root' in combined

    def test_distinct_servers_across_configs_all_listed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Different servers from different project configs are all shown."""
        from deepagents_code.main import _check_mcp_project_trust

        self._write_config(
            tmp_path / ".mcp.json",
            {"alpha": {"command": "uvx", "args": ["alpha"]}},
        )
        self._write_config(
            tmp_path / ".deepagents" / ".mcp.json",
            {"beta": {"command": "uvx", "args": ["beta"]}},
        )

        self._deny_project_mcp(tmp_path, monkeypatch)

        result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = self._captured_prompt(capsys)
        assert combined.count('  "alpha" (stdio):') == 1, combined
        assert combined.count('  "beta" (stdio):') == 1, combined


class TestCheckMcpProjectTrustScopeFilter:
    """Only project-scoped configs may reach the approval prompt.

    The user's own profile `.mcp.json` is already trusted. Listing its servers
    in the "untrusted project servers" prompt would train users to approve
    their own configuration, which is exactly the signal the prompt exists to
    carry.
    """

    def _write_config(self, path: Path, servers: dict[str, Any]) -> None:
        import json

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")

    def test_user_scoped_servers_are_not_prompted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """A mixed source list prompts for the project server only."""
        from deepagents_code.main import _check_mcp_project_trust

        profile = tmp_path / "profile"
        project = tmp_path / "repo"
        user_cfg = profile / ".mcp.json"
        project_cfg = project / ".mcp.json"
        self._write_config(user_cfg, {"user_srv": {"command": "uvx", "args": ["u"]}})
        self._write_config(
            project_cfg, {"project_srv": {"command": "uvx", "args": ["p"]}}
        )
        monkeypatch.chdir(project)
        monkeypatch.setattr("builtins.input", lambda _prompt="": "n")

        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[
                DiscoveredMCPConfig(user_cfg, MCPConfigScope.USER),
                _project_mcp_source(project_cfg, project),
            ],
        ):
            result = _check_mcp_project_trust(trust_flag=False)

        assert result is False
        combined = capsys.readouterr()
        text = combined.out + combined.err
        assert "project_srv" in text
        assert "user_srv" not in text

    def test_only_user_scoped_sources_skip_the_prompt_entirely(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """With nothing project-scoped there is nothing to approve."""
        from deepagents_code.main import _check_mcp_project_trust

        user_cfg = tmp_path / "profile" / ".mcp.json"
        self._write_config(user_cfg, {"user_srv": {"command": "uvx", "args": ["u"]}})
        monkeypatch.chdir(tmp_path)

        with patch(
            "deepagents_code.mcp_tools.discover_mcp_config_sources",
            return_value=[DiscoveredMCPConfig(user_cfg, MCPConfigScope.USER)],
        ):
            result = _check_mcp_project_trust(trust_flag=False)

        assert result is None
        assert "user_srv" not in capsys.readouterr().err
