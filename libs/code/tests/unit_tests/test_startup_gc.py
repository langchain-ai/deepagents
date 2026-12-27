"""Tests for the collector pause that covers `dcode` startup."""

from __future__ import annotations

import gc
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_code._startup_gc import pause_startup_gc, resume_startup_gc
from deepagents_code.app import AppResult, DeepAgentsApp
from deepagents_code.main import cli_main

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@pytest.fixture(autouse=True)
def _collector_restored() -> Iterator[None]:
    """Start with the collector on, and keep each test's changes to itself.

    The collector switch is process-wide, so a test that left it off would
    change every later test in the same worker.
    """
    was_enabled = gc.isenabled()
    gc.enable()
    yield
    resume_startup_gc()
    if was_enabled:
        gc.enable()
    else:
        gc.disable()


def _collector_probe(seen: list[bool], result: object = 0) -> Callable[..., object]:
    """Build a stand-in that records whether the collector is on when it runs.

    Returns:
        A callable that returns `result`, or raises it when it is an exception.
    """

    def stand_in(*_args: object, **_kwargs: object) -> object:
        seen.append(gc.isenabled())
        if isinstance(result, BaseException):
            raise result
        return result

    return stand_in


class TestPauseAndResume:
    """The pause owner turns the collector off, and back on only once."""

    def test_collector_is_off_between_pause_and_resume(self) -> None:
        pause_startup_gc()
        assert not gc.isenabled()

        resume_startup_gc()
        assert gc.isenabled()

    def test_repeated_resume_leaves_a_later_disable_alone(self) -> None:
        """Only the first resume acts, so later collector control is untouched."""
        pause_startup_gc()
        resume_startup_gc()
        gc.disable()

        resume_startup_gc()

        assert not gc.isenabled()

    def test_collector_disabled_by_the_host_stays_off(self) -> None:
        """A process that runs without the collector must not get it back."""
        gc.disable()

        pause_startup_gc()
        resume_startup_gc()

        assert not gc.isenabled()


class TestCliMainWithoutTui:
    """A launch with no first frame ends the pause by itself."""

    @pytest.mark.parametrize(
        "argv",
        [["--version"], ["--help"], ["--no-such-flag"]],
        ids=["version", "help", "argument-error"],
    )
    def test_early_exit_leaves_collector_on(self, argv: list[str]) -> None:
        with (
            patch.object(sys, "argv", ["dcode", *argv]),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            pytest.raises(SystemExit),
        ):
            cli_main()

        assert gc.isenabled()

    @pytest.mark.parametrize(
        ("argv", "runner", "asynchronous"),
        [
            (["doctor"], "deepagents_code.doctor.run_doctor_command", False),
            (
                ["--uninstall", "ollama"],
                "deepagents_code.client.commands.extras.run_uninstall_request",
                False,
            ),
            (
                ["-n", "task", "--model", "openai:test-model", "--no-mcp"],
                "deepagents_code.client.non_interactive.run_non_interactive",
                True,
            ),
            (["--acp"], "deepagents_code.main._run_acp_cli_async", True),
        ],
        ids=["subcommand", "management-flag", "headless", "acp"],
    )
    def test_mode_runs_with_collector_on(
        self, argv: list[str], runner: str, asynchronous: bool
    ) -> None:
        """Long-running work never starts while the collector is paused."""
        seen: list[bool] = []
        with (
            patch.object(sys, "argv", ["dcode", *argv]),
            patch.object(sys, "stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main.check_optional_tools", return_value=[]),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch(
                runner,
                new_callable=AsyncMock if asynchronous else MagicMock,
                side_effect=_collector_probe(seen),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 0
        assert seen == [True]
        assert gc.isenabled()

    def test_piped_stdin_headless_run_has_collector_on(self) -> None:
        """Stdin can turn a launch headless after the arguments are parsed."""
        seen: list[bool] = []
        stdin = MagicMock()
        stdin.isatty.return_value = False
        stdin.read.return_value = "piped task"
        with (
            patch.object(
                sys, "argv", ["dcode", "--model", "openai:test-model", "--no-mcp"]
            ),
            patch.object(sys, "stdin", stdin),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main.check_optional_tools", return_value=[]),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            # Skip the `/dev/tty` reopen; the real code tolerates its failure.
            patch("os.open", side_effect=OSError("No tty in test sandbox")),
            patch(
                "deepagents_code.client.non_interactive.run_non_interactive",
                new_callable=AsyncMock,
                side_effect=_collector_probe(seen),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 0
        assert seen == [True]
        assert gc.isenabled()


class TestCliMainTuiLaunch:
    """A TUI launch stays paused until the app or `cli_main` ends the pause."""

    def _launch_tui(self, launch: Callable[..., object]) -> None:
        """Run `cli_main` up to the TUI, with `launch` in place of the app."""
        with (
            patch.object(sys, "argv", ["dcode"]),
            patch.object(sys, "stdin", SimpleNamespace(isatty=lambda: True)),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._run_startup_auto_update"),
            patch("deepagents_code.main._resolve_agent_arg", return_value="agent"),
            patch(
                "deepagents_code.main._resolve_interpreter_enabled", return_value=False
            ),
            patch("deepagents_code.main._check_mcp_project_trust", return_value=None),
            patch("deepagents_code.main._check_project_hooks_trust", return_value=None),
            patch("deepagents_code.main._render_teardown_thread_hints"),
            patch(
                "deepagents_code.main.run_textual_cli_async",
                new_callable=AsyncMock,
                side_effect=launch,
            ),
        ):
            cli_main()

    @pytest.mark.parametrize(
        ("failure", "code"),
        [(RuntimeError("boom"), 1), (KeyboardInterrupt(), 130), (SystemExit(143), 143)],
        ids=["crash", "interrupt", "termination-signal"],
    )
    def test_exit_before_first_frame_leaves_collector_on(
        self, failure: BaseException, code: int
    ) -> None:
        seen: list[bool] = []

        with pytest.raises(SystemExit) as exc_info:
            self._launch_tui(_collector_probe(seen, failure))

        assert exc_info.value.code == code
        assert seen == [False]
        assert gc.isenabled()

    def test_app_that_never_paints_leaves_collector_on(self) -> None:
        """The app can return before its first frame, without an error."""
        seen: list[bool] = []
        result = AppResult(return_code=0, thread_id=None)

        self._launch_tui(_collector_probe(seen, result))

        assert seen == [False]
        assert gc.isenabled()

    @pytest.mark.parametrize(
        ("argv", "expected_enabled"),
        [
            (["robin", "https://robin.example.com"], False),
            (["robin", "https://robin.example.com", "--sign-out"], True),
        ],
        ids=["robin-chat", "robin-sign-out"],
    )
    def test_robin_launch_keeps_collector_paused_only_when_opening_tui(
        self, argv: list[str], expected_enabled: bool
    ) -> None:
        seen: list[bool] = []
        with (
            patch.object(sys, "argv", ["dcode", *argv]),
            patch("deepagents_code.main._install_termination_signal_handlers"),
            patch("deepagents_code.main._require_managed_config_or_exit"),
            patch("deepagents_code.main._check_editable_deps", return_value=True),
            patch(
                "deepagents_code.client.commands.robin.run_robin_command",
                side_effect=_collector_probe(seen),
            ),
            pytest.raises(SystemExit) as exc_info,
        ):
            cli_main()

        assert exc_info.value.code == 0
        assert seen == [expected_enabled]
        assert gc.isenabled()


async def test_app_ends_pause_after_first_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pause covers mount, and the app ends it once the frame is out."""
    app = DeepAgentsApp()
    monkeypatch.setattr(app, "_prewarm_deferred_imports", MagicMock())
    monkeypatch.setattr(app, "_install_deferred_langsmith_redaction", AsyncMock())
    monkeypatch.setattr(app, "_refresh_git_branch", AsyncMock())
    monkeypatch.setattr(app, "_post_paint_init", AsyncMock())
    mount = DeepAgentsApp.on_mount
    paused_after_mount: list[bool] = []

    async def mount_with_probe(self: DeepAgentsApp) -> None:
        await mount(self)
        paused_after_mount.append(not gc.isenabled())

    monkeypatch.setattr(DeepAgentsApp, "on_mount", mount_with_probe)
    pause_startup_gc()
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._await_prewarm_imports()

        assert paused_after_mount == [True]
        assert gc.isenabled()
