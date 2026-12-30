"""Main entry point and loop."""

# ruff: noqa: E402
import argparse
import asyncio
import contextlib
import importlib.util
import logging
import os
import shutil
import signal
import sys
import time
import traceback
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from deepagents import FsToolName
    from deepagents_acp.server import AgentSessionContext
    from langchain_core.runnables import RunnableConfig
    from langgraph.pregel import Pregel
    from prompt_toolkit.key_binding.key_processor import KeyPressEvent
    from rich.console import Console

    from deepagents_code._dep_floor_check import _FloorViolation
    from deepagents_code.app import AppResult
    from deepagents_code.approval_mode import ApprovalMode
    from deepagents_code.claude_sessions import ClaudeSession
    from deepagents_code.client.headless_resume import ResumeRequest
    from deepagents_code.config import Glyphs
    from deepagents_code.configuration.resolver import ConfigResolver
    from deepagents_code.configuration.types import ProviderStatus
    from deepagents_code.hooks.trust import WorkspaceTrust
    from deepagents_code.mcp_tools import ProjectServerSummary
    from deepagents_code.notifications import PendingNotification
    from deepagents_code.program_status import ProgramStatusReporter
    from deepagents_code.thread_ownership import ThreadLease

from deepagents_code._env_vars import LAUNCH_TERM_PROGRAM
from deepagents_code._paths import PATHS, get_deepagents_home
from deepagents_code._version import __version__
from deepagents_code.goal_state_limits import RUBRIC_CHAR_LIMIT, validate_rubric

logger = logging.getLogger(__name__)

_SANDBOX_DEFAULT_SENTINEL = "\x00default"
"""Marker stored by `--sandbox` with no value, resolved to `[sandboxes].default`."""

_UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE = (
    "\n[yellow]Note:[/yellow] this failure could not be recorded, so dcode will "
    "retry this update on the next launch until the state directory becomes writable."
)
_UNPERSISTED_AUTO_UPDATE_DEFERRAL_NOTE = (
    "\n[yellow]Note:[/yellow] this deferral could not be recorded, so dcode will "
    "announce this update again on the next launch until the state directory "
    "becomes writable."
)


class _TrustAction(Enum):
    """Actions available in the shared pre-TUI decision picker.

    Project trust prompts use allow-once / remember / deny. The editable
    dependency-floor prompt also offers an explicit environment refresh.
    """

    ALLOW_ONCE = "allow_once"
    REMEMBER = "remember"
    DENY = "deny"
    ALWAYS_DENY = "always_deny"
    REFRESH = "refresh"


class _TrustPromptOutcome(Enum):
    """Trust-prompt results that are not decisions about the subject.

    Subject-neutral so hook and MCP prompts can report the same abort paths.
    """

    INTERRUPTED = "interrupted"
    """The user pressed Ctrl+C; the caller aborts the run (exit 130)."""

    CANCELLED = "cancelled"
    """The user backed out of the trust prompt (Esc in the action or remember
    picker, or blank/EOF in the text fallback); the caller aborts the launch."""


_PROJECT_MCP_PICKER_VISIBLE_ROWS = 8


_REPEAT_SIGNAL_WINDOW = 1.0
"""Seconds in which another terminating signal counts as the same request.

A process manager often signals both a process and its process group, so one
request to stop can arrive twice within a millisecond.
"""

_termination_signal_at: float | None = None
"""`time.monotonic()` of the last terminating signal that began an unwind."""


def _handle_termination_signal(signum: int, _frame: object) -> None:
    """Unwind dcode on a terminating signal so owned resources are cleaned up.

    A repeat within `_REPEAT_SIGNAL_WINDOW` of the signal that began the unwind
    is ignored. A second `SystemExit` that soon would land while `asyncio.run`
    cancels its tasks. It escapes that step, and the event loop closes before
    the app has shut down: Textual's input thread is never stopped, and the
    terminal is never restored. A later signal still interrupts, so a teardown
    that hangs can be stopped.

    Args:
        signum: Received signal number.
        _frame: Interrupted stack frame, unused.

    Raises:
        SystemExit: Using the conventional signal-derived exit code, unless
            the signal repeats one that just began the unwind.

    Note:
        The `SystemExit` is raised at an arbitrary point in the main thread, so
        it can interrupt server teardown mid-escalation (e.g. between SIGTERM and
        SIGKILL). This is safe because teardown is re-entrant: the process-group
        `except` clauses catch only `ProcessLookupError`/`OSError` (never a
        `BaseException` like `SystemExit`), and the app's cleanup `finally` block
        re-invokes `stop()` as the exception unwinds, resuming the teardown.
    """
    global _termination_signal_at  # noqa: PLW0603  # Module-level state requires global statement
    now = time.monotonic()
    if (
        _termination_signal_at is not None
        and now - _termination_signal_at < _REPEAT_SIGNAL_WINDOW
    ):
        return
    _termination_signal_at = now
    raise SystemExit(128 + signum)


def _start_headless_program_status() -> ProgramStatusReporter:
    """Report a headless run as `working` with `OSC 7501`.

    The run's final `done` or `error` must outlive the process, so the
    reporter does not clear at exit; terminals drop `working` on their own.

    Returns:
        The reporter for the run's final report.
    """
    from deepagents_code.config_manifest import load_bool_display_preference
    from deepagents_code.program_status import (
        ProgramState,
        ProgramStatus,
        ProgramStatusReporter,
    )

    enabled = load_bool_display_preference("display.terminal_status", fallback=True)
    reporter = ProgramStatusReporter(enabled=enabled, clear_on_exit=False)
    reporter.report(ProgramStatus(ProgramState.WORKING))
    return reporter


def _install_termination_signal_handlers() -> None:
    """Install graceful terminating-signal handling on POSIX."""
    if sys.platform != "win32":
        for signum in (signal.SIGHUP, signal.SIGTERM, signal.SIGQUIT):
            signal.signal(signum, _handle_termination_signal)


def _make_stdio_encoding_safe() -> None:
    """Prevent `UnicodeEncodeError` from killing a command mid-output.

    Output redirected to a pipe or file is encoded with the locale encoding,
    which on Windows is the ANSI code page (e.g. cp1252) unless UTF-8 mode is
    on. Its default error handler raises on any character that encoding lacks,
    so the first one, whether a glyph or text such as a thread name or skill
    description, crashes the command. Reconfiguring the streams with
    `errors="replace"` degrades unencodable characters to "?" instead. The
    stream encoding itself is left untouched.
    """
    for stream in (sys.stdout, sys.stderr):
        # Streams replaced by non-reconfigurable objects (e.g. a plain
        # StringIO or a captured buffer) are left as-is.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except ValueError, OSError, TypeError:
            # Closed, detached, or otherwise non-reconfigurable stream (a
            # duck-typed `reconfigure` with a different signature raises
            # `TypeError`) — leave it as-is. This is a best-effort hardening
            # step; it must never itself crash the command.
            logger.debug(
                "Could not reconfigure %s error handler",
                getattr(stream, "name", stream),
                exc_info=True,
            )
            continue


def build_version_text() -> str:
    """Build the plain-text output for the `--version` CLI flag.

    Includes the CLI and SDK versions and any installed optional
    dependencies. For editable installs it also reports the source path and
    the resolved versions of the core LangChain-ecosystem dependencies.

    Reports the same version facts as the `/version` slash command, in the
    same section order (versions, editable path, update status, core dependencies,
    optional dependencies). Release-age suffixes stay omitted so `--version`
    remains offline; update status comes only from the fresh local cache.

    Returns:
        Multi-line version string suitable for stdout.
    """
    from deepagents_code.extras_info import (
        collect_version_report,
        format_cli_version_annotation,
        format_sdk_version_annotation,
    )

    report = collect_version_report()
    cli_annotation = format_cli_version_annotation(report.cli)
    if report.sdk.status == "resolved":
        sdk_version = report.display_sdk_version
        sdk_annotation = format_sdk_version_annotation(report)
    else:
        sdk_version = "unknown"
        sdk_annotation = ""

    text = (
        f"deepagents-code {__version__}{cli_annotation}\n"
        f"deepagents (SDK) {sdk_version}{sdk_annotation}"
    )

    editable = False
    vcs_source: str | None = None
    try:
        from deepagents_code.config import (
            _get_editable_install_path,
            _get_vcs_install_source,
            _is_editable_install,
        )

        editable = _is_editable_install()
        if editable:
            path = _get_editable_install_path()
            text += f"\nEditable install: {path}" if path else "\nEditable install"
        else:
            vcs_source = _get_vcs_install_source()
            if vcs_source is not None:
                text += f"\nInstalled from {vcs_source}"
    except Exception:
        logger.warning("Unexpected error detecting editable install", exc_info=True)

    try:
        from deepagents_code.update_check import (
            cached_release_requires_prereleases,
            get_cached_update_available,
            is_update_check_enabled,
            upgrade_command,
        )

        # A release cannot be installed over a version-control install, so the
        # cached release is not offered: its command would replace the source.
        if not editable and vcs_source is None and is_update_check_enabled():
            available, latest = get_cached_update_available()
            if available and latest:
                needs_prereleases = cached_release_requires_prereleases(latest)
                if needs_prereleases is not None:
                    command = upgrade_command(
                        include_prereleases=True if needs_prereleases else None,
                        version=latest if needs_prereleases else None,
                    )
                    text = f"{text}\n\nUpdate available: v{latest}. Run: {command}"
                else:
                    text = f"{text}\n\nUpdate available: v{latest}."
    except Exception:
        logger.debug("Failed to read cached update status", exc_info=True)

    # Core dependencies precede optional dependencies to match the section
    # order of the `/version` slash command (see `_handle_version_command`).
    if editable:
        try:
            from deepagents_code.extras_info import format_core_dependencies_plain

            core_text = format_core_dependencies_plain()
        except Exception:
            logger.warning("Failed to collect core dependency versions", exc_info=True)
            core_text = ""
        if core_text:
            text = f"{text}\n\n{core_text}"

    try:
        from deepagents_code.extras_info import (
            format_extras_status_plain,
            get_extras_status,
        )

        extras_text = format_extras_status_plain(get_extras_status())
    except Exception:
        logger.warning("Unexpected error collecting optional deps", exc_info=True)
        extras_text = ""
    if extras_text:
        text = f"{text}\n\n{extras_text}"

    return text


def _restart_current_process(
    *, restart_path: Path | None = None, arguments: Sequence[str] | None = None
) -> NoReturn:
    """Replace the current process with a fresh `deepagents_code` invocation.

    Propagates `OSError` from `os.execv` when the process cannot be replaced
    (e.g. the target is missing, not executable, or the mount is `noexec`). It
    is not listed under `Raises:` because it is not raised explicitly here, but
    callers depend on it: the startup auto-update treats both it and the
    `RuntimeError` below as "the upgrade landed but is not loaded".

    Args:
        restart_path: The upgraded console-script shim to execute. When omitted,
            re-executes the current interpreter's `deepagents_code` module.
        arguments: Command-line arguments for the new process. When omitted, it
            gets the ones this process was started with.

    Raises:
        RuntimeError: If process replacement unexpectedly returns.
    """
    from deepagents_code._env_vars import INVOKED_AS
    from deepagents_code._invocation import invoked_name

    passed = sys.argv[1:] if arguments is None else list(arguments)
    if restart_path is None:
        executable = sys.executable
        argv = [executable, "-m", "deepagents_code", *passed]
    else:
        # The PATH winner can be a shim into another uv tool environment.
        # `perform_upgrade` updates uv's configured shim, not necessarily the
        # interpreter that launched this process, so restart through that shim.
        executable = str(restart_path)
        argv = [executable, *passed]
    # `-m` discards argv[0], so the launch name would be lost across the exec
    # and post-update resume hints would fall back to `dcode`. Hand it to the
    # next generation explicitly.
    os.environ[INVOKED_AS] = invoked_name()
    # Re-exec the trusted current interpreter or uv-managed shim with the
    # user's own argv verbatim, or with arguments dcode built itself to move
    # between sessions. Nothing goes through a shell, so S606's concern
    # (untrusted/unsanitized args to a spawned executable) does not apply.
    os.execv(executable, argv)  # noqa: S606
    msg = "os.execv returned unexpectedly"
    raise RuntimeError(msg)


def _terminal_row_count(console: Console, text: str) -> int:
    """Return how many terminal rows Rich renders for `text`.

    Args:
        console: The Rich console whose current width determines wrapping.
        text: The string to measure, rendered with no markup.

    Returns:
        The number of visual rows Rich wraps `text` into, at least 1.
    """
    from rich.text import Text

    return max(1, len(console.render_lines(Text(text), console.options)))


def _should_check_teardown_thread(
    thread_id: str | None,
    *,
    request_count: int,
    resume_thread: str | None,
) -> bool:
    """Return whether teardown should query for checkpointed thread content.

    Any session that owns a thread may have persisted a checkpoint, so the only
    gate is whether a thread exists. `request_count` and `resume_thread` are
    accepted and ignored: an interrupted first turn can checkpoint before any
    usage metadata is recorded, so they are not a reliable proxy. They remain in
    the signature so callers need not change if the gate later grows selective.
    """
    del request_count, resume_thread
    return bool(thread_id)


def _resume_term_program() -> str | None:
    """Return the `TERM_PROGRAM` value to echo in the resume hint, if any.

    Gated on `features.resume_term_program` (off unless the user opts in, on by
    default in debug or experimental mode), so this resolves the option through
    the shared config resolver. The value comes from `LAUNCH_TERM_PROGRAM` --
    the snapshot `cli_main` takes at process entry -- so a `TERM_PROGRAM` that
    only appears later, from a project or global `.env` file, never reaches the
    hint.

    Returns:
        The printable launch-time value when the feature is enabled, else `None`.
        A value carrying control characters is dropped rather than stripped:
        stripping would both write raw escape sequences into teardown output and
        name a terminal the environment never actually contained. Native Windows
        shells also return `None` because they cannot parse the POSIX
        `VAR=value` prefix. POSIX markers (`SHELL` from git-bash/MSYS,
        `MSYSTEM`, `WSL_DISTRO_NAME`) restore the prefix there.
    """
    from deepagents_code.config_manifest import _emit_ranked_diagnostics, get_option
    from deepagents_code.configuration.resolver import get_config_resolver

    option = get_option("features.resume_term_program")
    if option is None:
        # Unreachable unless the manifest key is renamed without updating this
        # literal; log so that mismatch surfaces instead of silently defaulting.
        logger.warning(
            "Unknown config option %r; omitting TERM_PROGRAM from the resume hint",
            "features.resume_term_program",
        )
        return None
    resolved = get_config_resolver().get(option)
    _emit_ranked_diagnostics(option, resolved)
    if not resolved.value:
        return None

    raw = os.environ.get(LAUNCH_TERM_PROGRAM, "").strip()
    if not raw or not raw.isprintable():
        return None
    if sys.platform == "win32" and not any(
        os.environ.get(marker) for marker in ("SHELL", "MSYSTEM", "WSL_DISTRO_NAME")
    ):
        return None
    return raw


def _render_teardown_thread_hints(
    console: Console,
    thread_id: str,
    *,
    return_code: int,
) -> None:
    """Print the LangSmith link and resume hint for a checkpointed thread.

    Both hints share a single `thread_exists` lookup to avoid spinning up a
    second event loop and aiosqlite connection during teardown. Every failure is
    logged at debug and swallowed: teardown convenience output must never crash
    the exit path.

    Args:
        console: Console to print the hints to.
        thread_id: Thread whose checkpoints back the hints.
        return_code: Process exit code; failed sessions add a resume safety caveat.
    """
    import shlex

    from rich.style import Style
    from rich.text import Text

    from deepagents_code._invocation import invoked_name
    from deepagents_code.config import build_langsmith_thread_url
    from deepagents_code.sessions import thread_exists

    try:
        thread_has_checkpoints = asyncio.run(thread_exists(thread_id))
    except Exception:
        logger.debug(
            "Could not check thread existence on teardown",
            exc_info=True,
        )
        return

    if not thread_has_checkpoints:
        return

    try:
        thread_url = build_langsmith_thread_url(thread_id)
        if thread_url:
            console.print()
            ls_hint = Text("View this thread in LangSmith: ", style="dim")
            ls_hint.append(thread_url, style=Style(dim=True, link=thread_url))
            console.print(ls_hint)
    except Exception:
        logger.debug(
            "Could not display LangSmith thread URL on teardown",
            exc_info=True,
        )

    console.print()
    console.print("[dim]Resume this thread with:[/dim]")
    # Echo the command the user actually launched (a shim or the
    # `deepagents-code` alias), not a hardcoded `dcode` they may not have.
    resume_command = shlex.join([invoked_name(), "-r", str(thread_id)])
    # A shell alias that exports `TERM_PROGRAM` (to select a theme, say) is
    # invisible to `invoked_name`, since an alias does not change `argv[0]`, so
    # the bare command would resume without it. Carrying the launch-time value
    # as an env prefix keeps the line pasteable as-is. Guarded because this
    # reads `config.toml`: unlike the rest of this function, it can raise, and
    # an exception here would replace whatever is already unwinding.
    try:
        term_program = _resume_term_program()
    except Exception:
        logger.debug(
            "Could not resolve resume TERM_PROGRAM on teardown",
            exc_info=True,
        )
        term_program = None
    if term_program is not None:
        resume_command = f"TERM_PROGRAM={shlex.quote(term_program)} {resume_command}"
    console.print(Text(resume_command, style="cyan"))

    if return_code != 0:
        console.print(
            "[dim]Note: the session exited with a non-zero status. Attempting "
            "to resume this thread may fail.[/dim]"
        )


def _confirm_update_after_restart(console: Console, version: str) -> None:
    """Confirm the running update, replacing the restart status on terminals."""
    if console.is_terminal:
        from rich.control import Control
        from rich.segment import ControlType

        launch_status = f"Restarting to load v{version}..."
        launch_rows = _terminal_row_count(console, launch_status)
        for _ in range(launch_rows):
            console.control(
                Control(
                    (ControlType.CURSOR_UP, 1),
                    (ControlType.CURSOR_MOVE_TO_COLUMN, 0),
                    (ControlType.ERASE_IN_LINE, 2),
                )
            )
    console.print(f"[green]Updated to v{version}.[/green]", highlight=False)


def _session_lock_unavailable_note() -> str:
    """Explain a migration deferral that quitting other sessions cannot fix.

    Returns:
        A line ending in a newline, or an empty string when the session lock
            works and the deferral notice alone is accurate.
    """
    from deepagents_code._session_lock import (
        SESSION_LOCK_FILE,
        session_lock_unavailable,
    )

    if not session_lock_unavailable():
        return ""
    return (
        f"dcode could not lock {SESSION_LOCK_FILE}, so it cannot tell whether "
        "other sessions are running and will not migrate on its own. Run "
        "`dcode update` instead.\n"
    )


def _mark_startup_auto_update_failed_safe(version: str) -> None:
    """Record the auto-update cooldown for *version*, never raising.

    Used by the paths that exit after a successful install, where the reason for
    exiting can itself be an unwritable state directory — exactly what
    `mark_startup_auto_update_failed` would trip over. A raise here would replace
    the relaunch hint with an uncaught traceback, so the cooldown is best-effort:
    it exists to break a retry loop, not to gate correctness.

    Args:
        version: Version whose upgrade should not be retried immediately.
    """
    from deepagents_code.update_check import mark_startup_auto_update_failed

    try:
        mark_startup_auto_update_failed(version)
    except Exception:
        logger.warning("Could not record auto-update cooldown", exc_info=True)


def _exit_after_unrestartable_update(
    console: Console,
    version: str,
    *,
    cause: BaseException | None = None,
) -> NoReturn:
    """Report an installed-but-not-reloaded update and exit instead of launching.

    Reached only when the startup auto-update installed *successfully* and the
    re-exec that would load it did not happen — either because `os.execv` failed
    (`cause` is `None`), or because an error after the install aborted the path
    before the restart was reached (`cause` is that error). The install already
    replaced the site-packages this process imports from, so launching now would
    build the TUI out of the new code while keeping every already-imported module
    (`_version` among them) on the old release. Exiting with a relaunch hint is
    the only honest outcome.

    Exit code follows whether anything actually broke. Without a `cause` the
    install worked and the user need only run the command again, so this exits
    `0`; a wrapper script should not see that as a failure. With a `cause` an
    unexpected error was swallowed and will very likely recur next launch, so
    exiting `0` would leave the failure invisible to the user, the terminal, the
    log *and* the exit status at once — that path exits `1`.

    Args:
        console: Console to print the notice to.
        version: Version that was installed but is not loaded in this process.
        cause: Error that prevented the restart from being attempted, when the
            caller has one. Summarized in the notice, since this process is
            about to exit and the buffered traceback dies with it.

    Raises:
        SystemExit: Always, to stop the launch.
    """
    # Both are `sys.modules` cache hits by the time this runs — `_debug` from
    # the package `__init__`, `_invocation` from `cli_main` — so neither pulls
    # post-upgrade code into this mixed-version process. Anything imported here
    # must keep that property; a fresh import could load the new release and
    # raise the very `ImportError` this exit exists to avoid.
    from rich.markup import escape

    from deepagents_code._debug import installed_debug_log_path
    from deepagents_code._invocation import invoked_name

    if cause is None:
        detail = (
            "The automatic restart could not run, so this session would keep "
            "using the previous version."
        )
    else:
        detail = (
            "The install succeeded, but an error afterwards stopped the restart, "
            f"so this session would keep using the previous version: "
            f"{escape(str(cause) or type(cause).__name__)}"
        )
    console.print(
        f"[green]Updated to v{version}.[/green] {detail} Run "
        f"[cyan]{invoked_name()}[/cyan] again to start on v{version}.",
        highlight=False,
        markup=True,
    )
    if cause is not None:
        # The traceback went to the in-memory debug buffer, which is drained by
        # the TUI's Debug Console — and this process never starts one. Point at
        # the file log if one is attached, and at how to get one if not.
        log_path = installed_debug_log_path()
        console.print(
            f"Full error: {log_path}"
            if log_path is not None
            else "For the full error, re-run with DEEPAGENTS_CODE_DEBUG=1.",
            highlight=False,
            markup=False,
            style="dim",
        )
    raise SystemExit(0 if cause is None else 1)


def _exit_after_unverified_update(console: Console, *, persisted: bool) -> NoReturn:
    """Exit after uv reported success but the install could not be verified.

    The installed files may no longer match the code this process has loaded,
    so launching could mix releases. The failure notice is already printed.

    Args:
        console: Console to print the notice to.
        persisted: Whether the startup cooldown marker was saved.

    Raises:
        SystemExit: Always, to stop the launch.
    """
    from deepagents_code._invocation import invoked_name

    message = (
        "The installed files may have changed, so this session cannot start on "
        f"the previous version. Run [cyan]{invoked_name()}[/cyan] again; if it "
        "fails to start, rerun the installer named above."
    )
    if not persisted:
        message += _UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE
    console.print(message, markup=True, highlight=False)
    raise SystemExit(1)


def _run_startup_auto_update(console: Console) -> None:
    """Apply enabled auto-updates before the TUI and server start.

    On a successful upgrade the process is *always* re-exec'd so the new version
    is loaded, and the process exits rather than launching when the re-exec
    cannot happen. Continuing in-process is not fail-soft once the install has
    landed: the upgrade rewrote the site-packages this process imports from, and
    because startup deliberately defers most imports, the TUI would be loaded
    from the new code while already-imported modules (including `_version`,
    which the splash reads) stay on the old release. That mixed-version process
    reports the pre-upgrade version at best and raises `ImportError` on a
    renamed constant at worst.

    A *failed* install stays fail-soft: the installed version is launched and
    the error is surfaced, never blocking startup.

    Raises:
        SystemExit: Raised after a successful install that could not re-exec, so
            the user relaunches instead of running a mixed-version process —
            with code `0` when only the re-exec failed and `1` when an error
            after the install caused it. Also re-raised rather than suppressed
            by the fail-soft handler, so a process-exit request is never
            swallowed (the `os.execv` re-exec is simulated this way under test).
    """
    from packaging.version import Version
    from rich.markup import escape

    from deepagents_code._env_vars import DEBUG_UPDATE, RESTARTED_AFTER_UPDATE
    from deepagents_code._update_progress import upgrade_progress_line
    from deepagents_code._version import __version__ as cli_version
    from deepagents_code.config import _is_editable_install
    from deepagents_code.update_check import (
        _is_windows,
        clear_startup_auto_update_failure,
        create_update_log_file,
        detect_install_method,
        detect_shadowed_dcode_safe,
        format_log_follow_command,
        format_release_age_parenthetical,
        format_shadowed_dcode_warning,
        get_cached_update_available,
        is_auto_update_enabled,
        is_installed_version_at_least,
        is_update_check_enabled,
        mark_auto_update_default_acknowledged,
        mark_startup_auto_update_failed,
        migration_deferral_message,
        perform_upgrade,
        release_requires_prereleases,
        should_announce_auto_update_default,
        should_skip_startup_auto_update_after_failure,
        startup_auto_update_was_deferred,
        update_install_lock,
        upgrade_command,
    )

    # Set to the target version while an upgrade attempt is in flight, and
    # cleared on success. If `perform_upgrade` *raises* instead of returning a
    # failure, the fail-soft handler below records the cooldown from this so the
    # same broken target is not retried — and re-stalled — on every launch.
    pending_failure_version: str | None = None
    # Set once the install has landed. From that point the on-disk code no
    # longer matches the modules this process already imported, so the fail-soft
    # handler must exit instead of launching a mixed-version TUI.
    installed_version: str | None = None
    try:
        if (
            _is_editable_install()
            or not is_update_check_enabled()
            or not is_auto_update_enabled()
        ):
            return
        # Consume the re-exec sentinel recorded before the previous restart.
        restarted_for = os.environ.pop(RESTARTED_AFTER_UPDATE, None)
        if restarted_for is not None and Version(cli_version) >= Version(restarted_for):
            # The re-exec landed on the upgraded version, so the prior
            # "Restarting..." line can be replaced with a stable completed status.
            try:
                _confirm_update_after_restart(console, restarted_for)
            except Exception:
                # The upgrade already succeeded; this rewrite is purely
                # cosmetic. Swallow rendering glitches with their own guard so
                # the outer fail-soft handler does not misreport a successful
                # upgrade as "Auto-update failed". The prior "Restarting..."
                # line simply stays.
                logger.debug("Post-restart update confirmation failed", exc_info=True)
        available, latest = get_cached_update_available()
        if not available or latest is None:
            return
        if restarted_for == latest and Version(cli_version) < Version(latest):
            # Already restarted after upgrading to this version, yet it still
            # reports as available: the install did not change the running
            # version. Bail out instead of upgrading and restarting forever
            # (this runs before the TUI, so there is no in-app way to stop it).
            update_needs_prereleases = release_requires_prereleases(latest)
            cmd = upgrade_command(
                include_prereleases=True if update_needs_prereleases else None,
                version=latest if update_needs_prereleases else None,
            )
            console.print(
                f"[bold yellow]Warning:[/bold yellow] v{latest} still reports as "
                "available after an automatic update; skipping auto-update to "
                f"avoid a restart loop. Update manually: [cyan]{cmd}[/cyan]\n"
                f"Continuing with v{cli_version}.",
                highlight=False,
            )
            return
        if is_installed_version_at_least(latest):
            return
        # A deferred migration is retried as soon as no other session is
        # running; the install lock section decides between migrating and
        # repeating the deferral.
        retrying_deferral = startup_auto_update_was_deferred(latest)
        if should_skip_startup_auto_update_after_failure(latest):
            # A same-version upgrade failed recently; retrying it here would
            # very likely fail again and re-stall every launch (this runs
            # before the TUI). Skip for the cooldown window and point at
            # `dcode update`.
            from deepagents_code._invocation import invoked_name

            console.print(
                f"[bold yellow]Warning:[/bold yellow] Skipping automatic update to "
                f"v{latest}; the last attempt did not complete. Run "
                f"[cyan]{invoked_name()} update[/cyan] to retry.\n"
                f"Continuing with v{cli_version}.",
                highlight=False,
            )
            return
        windows_uv = _is_windows() and detect_install_method() == "uv"
        if not windows_uv and should_announce_auto_update_default():
            # First-run consent/migration: auto-update is on only because of the
            # opt-out default, not an explicit choice. Announce it once and skip
            # this install so the user can opt out before anything runs.
            #
            # Mark *before* printing so a `console.print` failure cannot leave
            # the notice un-acknowledged and re-firing forever. The inverse risk
            # (mark succeeds, print fails, user never sees it) requires a broken
            # console and is the lesser evil versus an unbounded re-nag.
            acknowledged = mark_auto_update_default_acknowledged()
            message = (
                "[bold]dcode now updates automatically by default.[/bold] "
                f"v{latest} will be installed on the next launch.\n"
                "To opt out, set [cyan][update].auto_update = false[/cyan] in "
                "config.toml or [cyan]DEEPAGENTS_CODE_AUTO_UPDATE=0[/cyan] "
                "(or run [cyan]dcode --auto-update[/cyan] to toggle it off now).\n"
                f"Continuing with v{cli_version} for now."
            )
            if not acknowledged:
                # The acknowledgement could not be persisted (e.g. a read-only
                # state dir). Without this note the identical notice would
                # reappear every launch with no explanation.
                message += (
                    "\n[yellow]Note:[/yellow] this acknowledgement could not be "
                    "saved, so this message may appear again until you opt out "
                    "or the state directory becomes writable."
                )
            console.print(message, highlight=False)
            return
        # Everything below installs into the shared tool environment, so only
        # the process holding the cross-process lock may proceed.
        #
        # The lock is scoped to the install and released before the re-exec
        # below. `os.execv` would in fact drop it on its own — filelock opens
        # its lock file with `os.open`, and PEP 446 makes that fd
        # non-inheritable, so exec closes it — but relying on that would make
        # correctness here hinge on the fd-inheritance behavior of a dependency
        # we do not control. Releasing explicitly also covers the path where
        # `_restart_current_process` raises and this process keeps running.
        with update_install_lock() as holding_update_lock:
            if not holding_update_lock:
                console.print(
                    f"Another dcode session is updating to v{latest}; "
                    f"continuing with v{cli_version}.",
                    style="dim",
                    highlight=False,
                )
                return
            # A migration rebuilds the shared tool environment, which would
            # break dcode sessions running in other terminals, so it only runs
            # here when no other session was found at this check.
            from deepagents_code._session_lock import is_sole_session

            sole_session = is_sole_session()
            # Windows defers every uv install, not only migrations, so there
            # `perform_upgrade` picks which deferral guidance to repeat.
            if retrying_deferral and not sole_session and not _is_windows():
                # Repeat the deferral without re-fetching the release's Python
                # requirement or announcing an update that will not happen.
                console.print(
                    f"{migration_deferral_message(latest)}\n"
                    f"{_session_lock_unavailable_note()}"
                    f"Continuing with v{cli_version}.",
                    markup=False,
                    highlight=False,
                )
                return
            if not windows_uv:
                release_age = format_release_age_parenthetical(latest)
                console.print(
                    f"Updating dcode from v{cli_version} to v{latest}{release_age}..."
                )
            if os.environ.get(DEBUG_UPDATE):
                console.print("Skipped update install (debug mode).", style="dim")
                return
            log_path = None if windows_uv else create_update_log_file()
            if log_path is not None:
                console.print(
                    f"Update log: {format_log_follow_command(log_path)}",
                    style="dim",
                    highlight=False,
                    markup=False,
                )
            pending_failure_version = latest
            notices: list[str] = []
            deferred: list[bool] = []
            unverified: list[bool] = []

            def show_notice(message: str) -> None:
                notices.append(message)
                # A notice can name a command to paste, so keep it on one line.
                console.print(message, markup=False, highlight=False, soft_wrap=True)

            with upgrade_progress_line(console) as on_progress:
                success, output, _installed = asyncio.run(
                    perform_upgrade(
                        progress=on_progress,
                        on_notice=show_notice,
                        log_path=log_path,
                        target_version=latest,
                        allow_python_migration=sole_session,
                        on_migration_deferred=lambda: deferred.append(True),
                        on_unverified_install=lambda: unverified.append(True),
                    )
                )
        if success:
            pending_failure_version = None
            installed_version = latest
            clear_startup_auto_update_failure(latest)
            # A stale PATH winner can be backed by a different uv tool
            # environment than this process. In that case restart through the
            # shim uv just upgraded, rather than this process's interpreter.
            # Warn before the restart so the notice lands above the
            # `Restarting...` line that `_confirm_update_after_restart` rewrites.
            # Use the never-raises wrapper so a detector defect can't crash
            # startup after an otherwise-successful upgrade.
            shadow = detect_shadowed_dcode_safe()
            if shadow is not None:
                # The warning embeds filesystem paths from `shutil.which`,
                # which can legally contain `[` (macOS/Linux). With
                # `markup=True` those would be parsed as Rich style tags,
                # so escape the warning before interpolation; the sibling
                # auto-update failure branch at the bottom of this function
                # escapes its uv output the same way.
                warning = format_shadowed_dcode_warning(shadow)
                console.print(
                    f"[bold yellow]Warning:[/bold yellow] {escape(warning)}",
                    highlight=False,
                    markup=True,
                )
            console.print(
                f"Restarting to load v{latest}...",
                highlight=False,
            )
            # Record the target version so the re-exec'd process can detect a
            # no-op upgrade and break the loop (see the `restarted_for` guard).
            os.environ[RESTARTED_AFTER_UPDATE] = latest
            try:
                if shadow is None:
                    _restart_current_process()
                else:
                    _restart_current_process(restart_path=shadow.upgraded_bin)
            except OSError, RuntimeError:
                # Upgrade succeeded but the re-exec did not happen (`os.execv`
                # raised, or returned unexpectedly). Drop the sentinel and stop:
                # this process can no longer launch safely, since the install
                # replaced the code it imports from.
                os.environ.pop(RESTARTED_AFTER_UPDATE, None)
                logger.warning("Restart after update failed", exc_info=True)
                # Exiting instead of re-exec'ing means the `restarted_for`
                # sentinel never reaches a next generation, so the restart-loop
                # guard cannot fire. Record the cooldown so a *successful but
                # no-op* upgrade paired with a persistently failing `os.execv`
                # can't re-upgrade and re-exit on every launch, leaving the TUI
                # permanently unreachable.
                _mark_startup_auto_update_failed_safe(latest)
                _exit_after_unrestartable_update(console, latest)
            return
        persisted = mark_startup_auto_update_failed(latest, deferred=bool(deferred))
        if unverified:
            _exit_after_unverified_update(console, persisted=persisted)
        if deferred:
            # Nothing failed: the notice above explains how to update.
            note = escape(_session_lock_unavailable_note())
            message = f"{note}Continuing with v{cli_version}."
        elif notices:
            # The notice above carries its own recovery steps; a generic
            # command here would contradict them.
            log_line = f"Log: {escape(str(log_path))}\n" if log_path else ""
            message = (
                "[bold red]Auto-update failed; see the message above.[/bold red]\n"
                f"{log_line}Continuing with v{cli_version}."
            )
        else:
            update_needs_prereleases = release_requires_prereleases(latest)
            cmd = upgrade_command(
                include_prereleases=True if update_needs_prereleases else None,
                version=latest if update_needs_prereleases else None,
            )
            detail = f": {escape(output[:200])}" if output else ""
            message = (
                f"[bold red]Auto-update failed{detail}[/bold red]\n"
                f"Run manually: [cyan]{cmd}[/cyan]\n"
                f"Continuing with v{cli_version}."
            )
        if not persisted:
            # The marker could not be saved (e.g. a read-only state dir), so
            # this same upgrade would otherwise be retried on every launch.
            # Surface it rather than silently re-stalling, the way the
            # consent-announce path surfaces its un-persisted state.
            message += (
                _UNPERSISTED_AUTO_UPDATE_DEFERRAL_NOTE
                if deferred
                else _UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE
            )
        console.print(message, markup=True, highlight=False)
    except SystemExit:
        # Process replacement (and test doubles that simulate it), plus the
        # deliberate post-install exit raised by
        # `_exit_after_unrestartable_update`, must not be swallowed by the
        # fail-soft handler below.
        raise
    except Exception as exc:
        logger.warning("Startup auto-update failed", exc_info=True)
        if installed_version is not None:
            # The install landed and something after it raised, so this process
            # is already mixed-version. Exit rather than describe the successful
            # install as a failure and launch anyway. Record the cooldown for
            # the same reason the re-exec failure path does: no sentinel reaches
            # a next generation, so the restart-loop guard cannot cover this.
            _mark_startup_auto_update_failed_safe(installed_version)
            _exit_after_unrestartable_update(console, installed_version, cause=exc)
        message = (
            "[bold yellow]Warning:[/bold yellow] Auto-update failed before startup; "
            "continuing with the installed version."
        )
        if pending_failure_version is not None:
            # An exception escaped the upgrade attempt itself (not a returned
            # failure), so the returned-failure branch never marked it. Record
            # the cooldown here so the same target is not retried every launch.
            persisted = mark_startup_auto_update_failed(pending_failure_version)
            if not persisted:
                message += _UNPERSISTED_AUTO_UPDATE_FAILURE_NOTE
        console.print(message, markup=True, highlight=False)


def _reject_reserved_agent_arg(name: str) -> None:
    """Exit with a CLI-level message when `-a` names an app-owned directory.

    Agent profiles are siblings of directories the app owns under the profile
    root, so `get_agent_dir` rejects those names. It is called from several
    places downstream of launch, so the failure is not attributable to the flag
    that caused it. Reject the name here, at the point of entry, instead.

    Note:
        Exits the process with status 2 (argparse's usage-error status) when
        `name` is reserved.
    """
    from deepagents_code._reserved_names import (
        is_reserved_agent_dir_name,
        reserved_agent_dir_names,
    )

    reserved = reserved_agent_dir_names()
    if not is_reserved_agent_dir_name(name):
        return
    from deepagents_code.config import console

    console.print(
        f"[bold red]Error:[/bold red] Agent name {name!r} is reserved for "
        f"dcode's own state.",
        markup=True,
        highlight=False,
    )
    console.print(
        f"Reserved names: {', '.join(sorted(reserved))}.",
        markup=False,
        highlight=False,
    )
    sys.exit(2)


def _resolve_agent_arg(args: argparse.Namespace) -> str:
    """Resolve the final agent identifier from parsed CLI args.

    Precedence, highest first:

    1. Explicit `-a <name>` (stored as `args.agent` by argparse).
    2. `-r <thread>` is present → use `DEFAULT_AGENT_NAME`. The real agent is
        inferred later by `_resolve_resume_thread` via thread metadata
        (`get_thread_agent`), so we must NOT pre-seed a stored agent here or
        it would suppress that inference.
    3. `[agents].default` from config — the user's intentional sticky
        default (set via Ctrl+S in the `/agents` picker).
    4. `[agents].recent` from config — the most recently switched-to agent.
    5. `DEFAULT_AGENT_NAME` as the final fallback.

    Both `default` and `recent` are gated by `_recent_agent_is_valid` so a
    stale entry pointing at a deleted or app-owned directory is ignored.

    Extracted from the `cli_main` body so it's unit-testable without
    constructing the full arg tree.

    Args:
        args: Parsed argparse namespace from `parse_args()`.

    Returns:
        The agent identifier to hand downstream.
    """
    from deepagents_code._constants import DEFAULT_AGENT_NAME

    if args.agent is not None:
        _reject_reserved_agent_arg(args.agent)
        return args.agent
    if getattr(args, "resume_thread", None) is not None:
        return DEFAULT_AGENT_NAME

    from deepagents_code.model_config import load_default_agent, load_recent_agent

    default = load_default_agent()
    if default and _recent_agent_is_valid(default):
        return default

    recent = load_recent_agent()
    if recent and _recent_agent_is_valid(recent):
        return recent
    return DEFAULT_AGENT_NAME


def _normalize_cwd_filter(cwd: str | None) -> str | None:
    """Normalize the `threads list --cwd` filter for metadata matching.

    Storage uses `str(Path.cwd())` (absolute, no symlink resolution — see
    `build_run_metadata`). We mirror that here with lexical normalization
    rather than `.resolve()` so a user invoking from a symlinked path doesn't
    get an empty result set due to symlink normalization.

    Args:
        cwd: Parsed `--cwd` value. An empty string means the flag was passed
            without a value and should use the current working directory.

    Returns:
        Absolute path string for filtering, or `None` when no filter was
        requested. Returns `None` if the current working directory cannot
        be determined (bare `--cwd` only).
    """
    if cwd is None:
        return None
    if cwd == "":  # noqa: PLC1901
        try:
            return str(Path.cwd())
        except OSError:
            logger.warning(
                "Could not determine working directory for --cwd; "
                "no cwd filter will be applied",
                exc_info=True,
            )
            return None
    return os.path.normpath(str(Path(cwd).expanduser().absolute()))


def _parse_interpreter_tools_flag(
    raw: str | None,
) -> str | list[str] | None:
    """Parse the `--interpreter-tools` argument into the PTC option shape.

    Args:
        raw: Argparse value: `None` (flag absent), `"safe"`, `"all"`, or a
            comma-separated list of tool names.

    Returns:
        `None` when the flag is absent, the literal string `"safe"`/`"all"`,
        or a list of trimmed tool names. The list may contain `"safe"` as an
        expandable preset (e.g. `"safe,task"` → `["safe", "task"]`).

        Calls `sys.exit(2)` when the value is empty, contains only blank
        tokens, or includes `"all"` inside a list — the CLI treats those as
        usage errors.
    """
    from deepagents_code.configuration.provider import parse_interpreter_tools
    from deepagents_code.configuration.types import Invalid

    if raw is None:
        return None
    parsed = parse_interpreter_tools(raw)
    if isinstance(parsed, Invalid):
        sys.stderr.write(f"Error: --interpreter-tools {parsed.reason}.\n")
        sys.exit(2)
    return parsed


# Aliased from the dependency-free `_constants` module (see its docstring for
# why the set is hardcoded, how the drift guard pins it, and why importing it
# here keeps the arg-parsing hot path free of a `deepagents` import).
from deepagents_code._constants import FS_TOOL_NAMES as _FS_TOOL_NAMES


def _parse_allow_fs_tools_flag(
    raw: str | None,
) -> list[FsToolName] | None:
    """Parse `--allow-fs-tools` into `FilesystemMiddleware`'s `tools` shape.

    Args:
        raw: Argparse value: `None` (flag absent), `"all"`, or a
            comma-separated list of filesystem tool names.

    Returns:
        `None` when the flag is absent *or* the value is `"all"` (both mean
            "leave the SDK default filesystem middleware in place — all tools"),
            or a list of trimmed, lower-cased tool names.

            Tool names are matched case-insensitively
            (like the `"all"` sentinel), so `READ_FILE` and `read_file`
            are equivalent.

            Calls `sys.exit(2)` when the value is empty, contains only blank
            tokens, combines the `"all"` sentinel with other tool names,
            includes an unknown tool name, or is an explicit list that
            omits `"read_file"` — `FilesystemMiddleware` requires it.
    """
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        sys.stderr.write(
            "Error: --allow-fs-tools requires a value: 'all', or a "
            "comma-separated list of filesystem tool names.\n"
        )
        sys.exit(2)
    normalized = text.lower()
    if normalized == "all":
        # `"all"` collapses to `None`: both mean "all filesystem tools". `None`
        # leaves the SDK's own default `FilesystemMiddleware` untouched, which is
        # strictly safer than reinstalling a hand-built unrestricted instance
        # (that would have to re-derive descriptions/permissions and could drift
        # from the SDK default). Only an explicit sub-list installs a
        # replacement middleware.
        return None
    # Lower-case each token so tool names are case-insensitive, matching the
    # `"all"` sentinel above. SDK `FsToolName` members are all lower-case.
    names = [token.strip().lower() for token in text.split(",") if token.strip()]
    if not names:
        sys.stderr.write(
            "Error: --allow-fs-tools list must contain at least one "
            "non-empty tool name.\n"
        )
        sys.exit(2)
    if "all" in names:  # `names` are already lower-cased above.
        sys.stderr.write(
            "Error: --allow-fs-tools 'all' cannot be combined with other tool "
            "names; pass 'all' on its own.\n"
        )
        sys.exit(2)
    unknown = [name for name in names if name not in _FS_TOOL_NAMES]
    if unknown:
        sys.stderr.write(
            f"Error: --allow-fs-tools has unknown tool name(s): "
            f"{', '.join(unknown)}. Valid names: "
            f"{', '.join(sorted(_FS_TOOL_NAMES))}.\n"
        )
        sys.exit(2)
    if "read_file" not in names:
        sys.stderr.write(
            "Error: --allow-fs-tools list must include 'read_file'; it is "
            "required by FilesystemMiddleware.\n"
        )
        sys.exit(2)
    return cast("list[FsToolName]", names)


def _resolver_for_args(args: argparse.Namespace) -> ConfigResolver:
    """Return the shared resolver after installing parsed CLI state if needed."""
    from deepagents_code.configuration.provider import CliProvider
    from deepagents_code.configuration.resolver import (
        CLI_RANK,
        get_config_resolver,
        installed_cli_provider,
    )

    resolver = get_config_resolver()
    if CLI_RANK not in resolver.provider_statuses():
        # Prefer the installed snapshot. `args` is mutated after
        # `_install_cli_provider` runs -- managed exceptions rewrite `model`
        # and `sandbox`, stdin piping sets `non_interactive_message`, the
        # headless path clears the approval flags -- so rebuilding from `args`
        # here yields a provider that compares unequal to the installed one and
        # raises `ValueError` out of `get_config_resolver`.
        resolver = get_config_resolver(
            cli_provider=installed_cli_provider() or CliProvider(args)
        )
    return resolver


def _resolve_thread_list_display_options(
    args: argparse.Namespace,
) -> tuple[str, bool]:
    """Resolve thread display flags through the ranked configuration chain.

    Returns:
        The effective sort key and relative-time state.

    Raises:
        RuntimeError: If either option is missing from the manifest.
    """
    from deepagents_code.config_manifest import _emit_ranked_diagnostics, get_option

    sort_option = get_option("threads.sort_order")
    relative_option = get_option("threads.relative_time")
    if sort_option is None or relative_option is None:
        msg = "thread display options are missing from the configuration manifest"
        raise RuntimeError(msg)

    resolver = _resolver_for_args(args)
    sort_order = resolver.get(sort_option)
    relative_time = resolver.get(relative_option)
    _emit_ranked_diagnostics(sort_option, sort_order)
    _emit_ranked_diagnostics(relative_option, relative_time)
    sort_by = "created" if sort_order.value == "created_at" else "updated"
    return sort_by, bool(relative_time.value)


def _resolve_headless_show_reasoning() -> bool:
    """Resolve whether headless output shows provider-visible reasoning.

    Headless output is often piped or parsed, so reasoning stays off unless
    `--show-reasoning`, the env var, or config turns it on.

    Returns:
        The resolved preference, defaulting to `False`.
    """
    from deepagents_code.config_manifest import load_bool_display_preference

    return load_bool_display_preference(
        "display.show_reasoning", fallback=True, default=False
    )


def _install_cli_provider(args: argparse.Namespace) -> None:
    """Install parsed arguments into the shared resolution chain.

    Uses the deferred install: building the full resolver here would import
    `deepagents_code.model_config` and read both TOML snapshots, which the
    help-only fast paths (`dcode help`, bare command groups) must not pay
    before they return.
    """
    from deepagents_code.configuration.provider import CliProvider
    from deepagents_code.configuration.resolver import install_cli_provider

    install_cli_provider(CliProvider(args))


def _resolve_interpreter_enabled(
    args: argparse.Namespace, *, strict: bool = True
) -> bool:
    """Return the resolver-backed interpreter state for these CLI args.

    Managed policy and an explicit CLI flag are deliberate, invocation-scoped
    choices, so they outrank the remote-sandbox default. A remote sandbox
    cannot host the interpreter, so an enabling choice from either tier is
    unsatisfiable: under `strict` it exits `1` with an actionable message
    instead of letting a `ValueError` surface from deep inside agent
    construction, and otherwise it warns and reports the interpreter absent.

    Both tiers are honored because `interpreter.enable_interpreter` is an
    `ENFORCED_MANAGED_KEYS` member. Honoring the CLI tier alone left a policy
    hole: a managed `true` became `false` whenever `--sandbox` named a remote
    backend.

    The environment and `config.toml` tiers are ambient preferences rather than
    choices about this run, so `--sandbox` still wins over them. Letting them
    through would turn the redundant-but-harmless `enable_interpreter = true`
    into a launch failure for every remote-sandbox run.

    Managed and CLI decisions are inspected separately so conflicts with a
    remote sandbox can name the deciding tier. When neither decides, the same
    resolved value already contains the environment, user-file, and default
    tiers.

    Args:
        args: Parsed CLI arguments.
        strict: Whether an unsatisfiable choice stops the process. Read-only
            callers such as `dcode tools` pass `False` and get `False`, which
            is what the catalog would actually contain; only a launch has
            something to abort.

    Returns:
        Whether the JS interpreter is enabled for this invocation.

    Raises:
        RuntimeError: If the manifest is missing the option, which is a
            programming error rather than a runtime condition. Defaulting to
            `True` here would enable JS execution for an enforced key.
    """
    from deepagents_code.config_manifest import _emit_ranked_diagnostics, get_option
    from deepagents_code.configuration.resolver import CLI_RANK, MANAGED_RANK

    option = get_option("interpreter.enable_interpreter")
    if option is None:
        msg = (
            "manifest option 'interpreter.enable_interpreter' is missing; "
            "refusing to enable the interpreter without managed-policy input"
        )
        raise RuntimeError(msg)
    resolved = _resolver_for_args(args).get(option)
    _emit_ranked_diagnostics(option, resolved)
    sandbox = getattr(args, "sandbox", None)
    remote_sandbox = bool(sandbox) and sandbox != "none"
    deciding_rank = next(
        (rank for rank in resolved.ranks if rank in {MANAGED_RANK, CLI_RANK}), None
    )
    if deciding_rank is not None:
        enabled = bool(resolved.value)
        if enabled and remote_sandbox:
            if not strict:
                # Same explanation, no abort: a listing that silently drops the
                # interpreter reads as "policy disabled it", which is the one
                # conclusion a user debugging a missing tool must not draw.
                conflict = _interpreter_sandbox_conflict(sandbox, deciding_rank)
                sys.stderr.write(f"Warning: {conflict}\n")
                return False
            _exit_interpreter_conflicts_with_sandbox(sandbox, deciding_rank)
        return enabled
    if remote_sandbox:
        return False
    return bool(resolved.value)


def _exit_interpreter_conflicts_with_sandbox(
    sandbox_type: str, deciding_rank: int
) -> NoReturn:
    """Abort the launch when the interpreter cannot run under a remote sandbox.

    Always exits `1`: the two settings cannot both be honored, and the user
    must drop one of them.

    Args:
        sandbox_type: The remote sandbox backend the user selected.
        deciding_rank: The provider rank that enabled the interpreter.
    """
    from rich.markup import escape

    from deepagents_code.config import console

    console.print(
        "[bold red]Error:[/bold red] "
        f"{escape(_interpreter_sandbox_conflict(sandbox_type, deciding_rank))}"
    )
    sys.exit(1)


def _interpreter_sandbox_conflict(sandbox_type: str, deciding_rank: int) -> str:
    """Describe the interpreter/sandbox conflict and how to resolve it.

    Shared so the launch abort and the `dcode tools` warning cannot drift into
    telling the user two different things about one conflict.

    Args:
        sandbox_type: The remote sandbox backend in effect.
        deciding_rank: The provider rank that enabled the interpreter.

    Returns:
        Plain-text explanation with the remedy for the deciding tier.
    """
    from deepagents_code.configuration.resolver import MANAGED_RANK

    if deciding_rank == MANAGED_RANK:
        remedy = (
            "Managed policy requires the JS interpreter, so this sandbox "
            "cannot be used. Drop --sandbox or ask your administrator to "
            "unset interpreter.enable_interpreter."
        )
    else:
        remedy = "Drop --sandbox or drop --interpreter."
    return (
        "the JS interpreter is not supported with the "
        f"{sandbox_type} sandbox in this release. {remedy}"
    )


def _resolve_approval_mode(args: argparse.Namespace) -> ApprovalMode:
    """Resolve the startup mode through the shared provider chain.

    When no explicit mode resolves, restore the app-managed recent mode through
    `load_startup_mode`. That path also applies the Auto notice gate and queues
    the explanation shown when a remembered Auto mode cannot be restored.

    Returns:
        Typed effective approval mode.
    """
    from deepagents_code.approval_mode import coerce_approval_mode
    from deepagents_code.config_manifest import _emit_ranked_diagnostics, get_option
    from deepagents_code.configuration.resolver import DEFAULT_RANK

    option = get_option("startup.mode")
    if option is None:
        return coerce_approval_mode("manual")
    resolved = _resolver_for_args(args).get(option)
    _emit_ranked_diagnostics(option, resolved)
    if resolved.ranks == (DEFAULT_RANK,):
        from deepagents_code.model_config import load_startup_mode

        return coerce_approval_mode(load_startup_mode())
    return coerce_approval_mode(resolved.value)


def _resolved_recursion_limit(args: argparse.Namespace) -> int | None:
    """Resolve an explicit CLI limit for the server-process boundary.

    A normal TUI or headless launch builds the agent in a fresh server process,
    where the parent's in-memory CLI provider does not exist. Resolve the full
    managed/CLI/env/TOML chain here when the flag was supplied so the effective
    value survives serialization. With no flag, keep deferring to the build
    process so its ordinary configuration sources remain authoritative.

    Returns:
        The effective explicit limit, or `None` when the flag was absent or
            every configured tier was rejected. `positive_int` on the flag makes
            the latter unreachable today, but `resolve_recursion_limit` can
            return `None` with the flag present.
    """
    if getattr(args, "recursion_limit", None) is None:
        return None
    from deepagents_code.config_manifest import resolve_recursion_limit

    return resolve_recursion_limit()


def _prompt_yolo_acknowledgement(console: Console) -> bool:
    """Show an inline fail-closed selector for unrestricted execution.

    Args:
        console: Rich console used for warning and fallback text.

    Returns:
        Whether the user explicitly accepted the warning.
    """
    console.print()
    console.print(
        "[bold red]YOLO mode: the agent acts on its own, with no approval "
        "prompts.[/bold red]"
    )
    console.print(
        "It can run commands, change files, and use tools on your machine "
        "without asking you first."
    )
    console.print('[dim]Not sure? Pick "Use Manual" below.[/dim]')
    console.print()
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        return False
    try:
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout
        from prompt_toolkit.layout.containers import Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.output.defaults import create_output
        from prompt_toolkit.styles import Style

        from deepagents_code.config import get_glyphs

        choices = [(False, "Use Manual"), (True, "Acknowledge and enable YOLO")]
        selected_index = 0
        glyphs = get_glyphs()

        def rows() -> FormattedText:
            fragments: list[tuple[str, str]] = [
                (
                    "class:prompt.help",
                    (
                        f"{glyphs.arrow_up}/{glyphs.arrow_down}/Tab move "
                        f"{glyphs.separator} "
                        f"Enter select {glyphs.separator} Esc Manual "
                        f"{glyphs.separator} Ctrl+C quit\n"
                    ),
                )
            ]
            for index, (_value, label) in enumerate(choices):
                active = index == selected_index
                cursor = glyphs.cursor if active else " "
                style = "class:item.current" if active else "class:item"
                suffix = "\n" if index < len(choices) - 1 else ""
                fragments.append((style, f"{cursor} {label}{suffix}"))
            return FormattedText(fragments)

        bindings = KeyBindings()

        @bindings.add("up")
        @bindings.add("s-tab")
        def move_up(_event: KeyPressEvent) -> None:
            nonlocal selected_index
            selected_index = (selected_index - 1) % len(choices)

        @bindings.add("down")
        @bindings.add("tab")
        def move_down(_event: KeyPressEvent) -> None:
            nonlocal selected_index
            selected_index = (selected_index + 1) % len(choices)

        @bindings.add("enter")
        def choose(event: KeyPressEvent) -> None:
            event.app.exit(result=choices[selected_index][0])

        @bindings.add("escape")
        def decline(event: KeyPressEvent) -> None:
            event.app.exit(result=False)

        @bindings.add("c-c")
        @bindings.add("c-d")
        def abort(event: KeyPressEvent) -> None:
            # Quit the launch entirely rather than falling back to Manual; the
            # top-level KeyboardInterrupt handler prints "Interrupted" and exits
            # without starting the TUI.
            event.app.exit(exception=KeyboardInterrupt())

        app: Application[bool] = Application(
            layout=Layout(
                Window(
                    FormattedTextControl(rows, show_cursor=False),
                    height=len(choices) + 1,
                    dont_extend_height=True,
                )
            ),
            key_bindings=bindings,
            style=Style.from_dict(
                {"prompt.help": "ansibrightblack", "item.current": "reverse"}
            ),
            full_screen=False,
            erase_when_done=True,
            output=create_output(stdout=sys.stderr),
        )
        return bool(app.run())
    except EOFError, OSError, RuntimeError, ImportError:
        logger.debug("YOLO acknowledgement selector unavailable", exc_info=True)
        return False
    # A KeyboardInterrupt (Ctrl+C/Ctrl+D) deliberately propagates so the launch
    # aborts instead of falling back to Manual and starting the TUI.


def _ensure_yolo_acknowledged(console: Console) -> bool:
    """Ensure the current local YOLO policy has been accepted and persisted.

    Args:
        console: Console used for the acknowledgement UI.

    Returns:
        `True` only when an existing or newly persisted acknowledgement exists.
    """
    from deepagents_code.approval_mode import (
        has_yolo_acknowledgement,
        save_yolo_acknowledgement,
    )

    if has_yolo_acknowledgement():
        return True
    if not _prompt_yolo_acknowledgement(console):
        return False
    if save_yolo_acknowledgement():
        return True
    console.print(
        "[yellow]YOLO acknowledgement could not be saved; using Manual.[/yellow]"
    )
    return False


def _warn_if_interpreter_disabled_by_sandbox(args: argparse.Namespace) -> None:
    """Warn that a remote sandbox suppressed the otherwise-default interpreter.

    With `js_eval` on by default in local mode, a `--sandbox` run silently drops
    it (the middleware is unsupported under a remote sandbox). This prints to
    stderr on the non-interactive (`-n`) path; the interactive TUI surfaces the
    same advisory as a startup notification (see
    `DeepAgentsApp._notify_interpreter_disabled_by_sandbox`).

    Keyed on the raw `args.interpreter` tri-state so an explicit
    `--no-interpreter` opt-out stays silent (the predicate only fires for the
    unset default).

    Raises:
        RuntimeError: If the interpreter option is absent from the manifest.
    """
    from deepagents_code._server_config import _interpreter_suppressed_by_sandbox
    from deepagents_code.config_manifest import get_option

    option = get_option("interpreter.enable_interpreter")
    if option is None:
        msg = "interpreter.enable_interpreter is missing from the config manifest"
        raise RuntimeError(msg)
    local_default = bool(_resolver_for_args(args).get(option).value)

    if not _interpreter_suppressed_by_sandbox(
        enable_interpreter=args.interpreter,
        sandbox_type=args.sandbox,
        local_default=local_default,
    ):
        return
    from rich.console import Console as _Console

    _Console(stderr=True).print(
        "[yellow]Warning:[/yellow] JS interpreter (`js_eval`) is unavailable "
        "under a remote sandbox; it runs in local mode only."
    )


def _resolve_rubric_text(rubric: str | None) -> str | None:
    """Resolve the rubric from `--rubric` into one string.

    `--rubric` accepts literal text, or `@path` to read a file. File paths
    may be absolute, relative to the `dcode` process working directory, or
    `~`-expanded home paths.

    Args:
        rubric: Value of `--rubric` (literal text or `@path`), or `None`.

    Returns:
        The resolved rubric text, or `None` when the flag was not supplied.

    Raises:
        ValueError: If the rubric is empty, exceeds `RUBRIC_CHAR_LIMIT`, or a
            referenced file is missing, unreadable, or empty. The size case is
            a `GoalStateSizeError`, whose message names the limit and the
            excess.
    """
    if rubric is None:
        return None

    # An `@`-prefixed value is always read as a file path. The path may be
    # absolute, relative to the `dcode` process working directory, or `~`-based.
    # There is no way to pass a literal rubric that begins with `@` (put such
    # text in a file).
    if rubric.startswith("@"):
        path = rubric[1:]
        try:
            text = Path(path).expanduser().read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            # `UnicodeError` (e.g. `UnicodeDecodeError`) subclasses `ValueError`,
            # not `OSError`. Catch it here so a binary/non-UTF-8 file yields the
            # framed "Could not read rubric file" message instead of a raw codec
            # error.
            msg = f"Could not read rubric file {path!r}: {exc}."
            raise ValueError(msg) from exc
        if not text.strip():
            msg = f"Rubric file {path!r} is empty."
            raise ValueError(msg)
        resolved = text.strip()
        validate_rubric(resolved)
        return resolved

    if not rubric.strip():
        msg = "--rubric must not be empty."
        raise ValueError(msg)
    resolved = rubric.strip()
    validate_rubric(resolved)
    return resolved


# The standalone `validate_rubric` above is sufficient here, unlike `/rubric next`,
# which additionally runs the combined notice check via `_next_rubric_size_error`.
# That check exists because an in-session one-shot rubric is embedded in the notice
# beside an actionable goal's objective and status note, and the pair can exceed
# `GOAL_NOTICE_TEXT_CHAR_LIMIT` even when each fits alone. `--rubric` cannot reach
# that state: it requires `-n` and is rejected with `-r`, so it always runs on a
# fresh thread with no checkpointed goal. `--goal` is rejected alongside `--rubric`
# and is interactive-only, so no goal objective can be set on this path either.
# Add the combined check here before allowing `--rubric` with `-r`.


def _headless_resume_request(args: argparse.Namespace) -> ResumeRequest | None:
    """Build the resume request for `-r <ID>` in non-interactive mode.

    Bare `-r` is rejected earlier in `cli_main`, so the value is a thread ID.

    Returns:
        The request, or `None` when the run starts a new thread.
    """
    if args.resume_thread is None:
        return None
    from deepagents_code.client.headless_resume import ResumeRequest

    return ResumeRequest(
        thread_id=args.resume_thread,
        adopt_agent=args.agent is None,
        adopt_model=args.model is None,
    )


def _warn_if_interpreter_tools_without_interpreter(
    args: argparse.Namespace, *, enable_interpreter: bool
) -> None:
    """Warn that `--interpreter-tools` is a no-op without the interpreter.

    This drives the non-interactive (`-n`) path and prints to stderr. The
    interactive TUI surfaces the same advisory as a startup notification (see
    `DeepAgentsApp._notify_interpreter_tools_without_interpreter`).

    Attributes are accessed directly (not via `getattr` defaults) so an argparse
    `dest` rename fails loudly in tests rather than silently disabling the warning.
    """
    if args.interpreter_tools is None:
        return
    if enable_interpreter:
        return
    from rich.console import Console as _Console

    _Console(stderr=True).print(
        "[yellow]Warning:[/yellow] --interpreter-tools has no effect "
        "when the interpreter is disabled."
    )


def _recent_agent_is_valid(name: str) -> bool:
    """Return whether `name` is a usable agent in the selected profile.

    Used to guard against a stale `[agents].recent` entry pointing at an agent
    the user has since deleted, or at a name the app owns — in either case we
    silently fall back to the hard-coded default instead of failing at server
    start.

    The path comes from the lightweight immutable launch snapshot rather than
    `settings`, which is intentionally imported *after* argparse in `cli_main`
    (per the startup-hot-path guidance there).

    `is_dir()` is wrapped in `try/except OSError` so permission errors on the
    profile root (symlink loops, EACCES) don't crash the launch — we
    treat them the same as "not valid" and fall back to the default.
    """
    from deepagents_code._reserved_names import is_reserved_agent_dir_name

    if is_reserved_agent_dir_name(name):
        # `bin/` and `plugins/` are real directories under the profile root, so
        # the `is_dir()` check below would accept them and the launch would
        # then fail in `get_agent_dir`. A stale entry must fall back, never
        # break every launch. On case-insensitive filesystems the check also
        # catches a differently cased stale entry such as `Plugins`.
        logger.warning(
            "Stored agent %r names an app-owned directory; falling back to default",
            name,
        )
        return False
    try:
        return (get_deepagents_home() / name).is_dir()
    except OSError:
        logger.warning(
            "Could not validate recent agent %r; falling back to default",
            name,
            exc_info=True,
        )
        return False


def check_cli_dependencies() -> None:
    """Check if optional dependencies are installed."""
    missing = []

    if importlib.util.find_spec("requests") is None:
        missing.append("requests")

    if importlib.util.find_spec("dotenv") is None:
        missing.append("python-dotenv")

    if importlib.util.find_spec("tavily") is None:
        missing.append("tavily-python")

    if importlib.util.find_spec("textual") is None:
        missing.append("textual")

    if missing:
        print("\nMissing required dependencies!")  # noqa: T201  # App output for missing dependencies
        print("\nThe following packages are required to use dcode:")  # noqa: T201  # App output for missing dependencies
        for pkg in missing:
            print(f"  - {pkg}")  # noqa: T201  # CLI output for missing dependencies
        print("\nReinstall dcode with the recommended installer:")  # noqa: T201  # CLI output for missing dependencies
        print("  curl -LsSf https://langch.in/dcode | bash")  # noqa: T201  # CLI output for missing dependencies
        print("\nOr install the tool directly via uv:")  # noqa: T201  # CLI output for missing dependencies
        print("  uv tool install -U deepagents-code")  # noqa: T201  # CLI output for missing dependencies
        sys.exit(1)


_RIPGREP_URL = "https://github.com/BurntSushi/ripgrep#installation"
"""Fallback installation URL when no platform package manager is detected."""


def _rich_path_display(path: Path) -> str:
    """Return an effective path escaped for Rich markup."""
    from rich.markup import escape

    return escape(PATHS.display(path))


def _profile_permission_hint() -> str:
    """Return the shared "check permissions" remediation for the profile root."""
    return f"Check permissions for {_rich_path_display(PATHS.profile.root)}"


def _configured_profile_notice() -> str | None:
    """Return a launch notice naming a non-default profile, if one is selected.

    A mistyped or stale `DEEPAGENTS_HOME` resolves to an empty directory, which
    is indistinguishable from a first run: no credentials, no MCP tokens, no
    config. Naming the profile, and saying whether it already existed,
    identifies the cause. Without it the launch looks like data loss.

    `classify_path` reports three states and each gets its own line. An
    unreadable root is a permission problem, not a wrong profile, so it must
    not be described as a new empty profile. `_reject_degenerate_root` normally
    stops that root at capture time, but permissions can change after it.

    Returns:
        A Rich-markup line, or `None` when the default profile is in use.
    """
    from deepagents_code._paths import PathState, classify_path

    if PATHS.uses_default_profile:
        return None
    root = _rich_path_display(PATHS.profile.root)
    state = classify_path(PATHS.profile.root)
    if state is PathState.EXISTS:
        return f"[dim]Using profile {root} (DEEPAGENTS_HOME)[/dim]"
    if state is PathState.UNREADABLE:
        return (
            f"[yellow]Note:[/yellow] the profile at {root} (DEEPAGENTS_HOME) "
            "exists but cannot be read. Check the permissions on it and on its "
            "parent directories."
        )
    return (
        f"[yellow]Note:[/yellow] creating a new empty profile at {root} "
        "(DEEPAGENTS_HOME). Existing settings and credentials live in a "
        "different profile."
    )


def _print_configured_profile_notice() -> None:
    """Print the configured-profile notice to stderr, if there is one.

    Wrapped in its own error handling rather than sharing the optional-tools
    `try`: a failure here must not be reported as "tool availability check
    skipped", and must not stop the tool warnings from printing.
    """
    try:
        notice = _configured_profile_notice()
    except Exception:
        # Nothing to fall back to: there is no notice text yet. Log and move
        # on rather than failing a launch over a diagnostic line.
        logger.warning("Could not build the profile notice", exc_info=True)
        return
    if notice is None:
        return
    try:
        from rich.console import Console as _Console

        _Console(stderr=True).print(notice)
    except Exception:
        logger.warning("Could not print the profile notice", exc_info=True)
        # The point of the notice is that a silent wrong profile looks like
        # lost settings, so fall back to plain stderr rather than dropping it.
        # Strip the markup from the notice already computed instead of writing
        # a different sentence: the "creating a new empty profile" case is the
        # one that matters most, and a fixed "Using profile" line would state
        # the opposite of it.
        with contextlib.suppress(Exception):
            from rich.markup import render

            sys.stderr.write(f"{render(notice).plain}\n")


def _suppress_hint_cli(key: str) -> str:
    """Return a configured-path suppression hint for non-interactive output.

    Args:
        key: Warning key to place in the example TOML.

    Returns:
        Rich-safe instructions for editing the effective user config.
    """
    config_path = _rich_path_display(PATHS.profile.config_file)
    return f'To suppress, edit {config_path}:\n\\[warnings]\nsuppress = \\["{key}"]'


def _ripgrep_install_hint() -> str:
    """Return a platform-specific install command for ripgrep.

    Falls back to the GitHub URL when the platform isn't recognized.
    """
    plat = sys.platform
    if plat == "darwin":
        if shutil.which("brew"):
            return "brew install ripgrep"
        if shutil.which("port"):
            return "sudo port install ripgrep"
    elif plat == "linux":
        if shutil.which("apt-get"):
            return "sudo apt-get install ripgrep"
        if shutil.which("dnf"):
            return "sudo dnf install ripgrep"
        if shutil.which("pacman"):
            return "sudo pacman -S ripgrep"
        if shutil.which("zypper"):
            return "sudo zypper install ripgrep"
        if shutil.which("apk"):
            return "sudo apk add ripgrep"
        if shutil.which("nix-env"):
            return "nix-env -iA nixpkgs.ripgrep"
    elif plat == "win32":
        if shutil.which("choco"):
            return "choco install ripgrep"
        if shutil.which("scoop"):
            return "scoop install ripgrep"
        if shutil.which("winget"):
            return "winget install BurntSushi.ripgrep"
    # Cross-platform fallbacks
    if shutil.which("cargo"):
        return "cargo install ripgrep"
    if shutil.which("conda"):
        return "conda install -c conda-forge ripgrep"
    return _RIPGREP_URL


def _is_managed_ripgrep_path(path: str | None) -> bool:
    """Return whether `path` points at the managed `rg` binary."""
    if path is None:
        return False

    from deepagents_code.managed_tools import managed_rg_path

    managed = managed_rg_path()
    return os.path.normcase(str(Path(path).resolve())) == os.path.normcase(
        str(managed.resolve())
    )


def _should_ensure_managed_ripgrep() -> bool:
    """Return whether startup should validate or install managed ripgrep."""
    rg_path = shutil.which("rg")
    return rg_path is None or _is_managed_ripgrep_path(rg_path)


def check_optional_tools(*, config_path: Path | None = None) -> list[str]:
    """Check for recommended external tools and return missing tool names.

    Skips tools that the user has suppressed via
    `[warnings].suppress` in `config.toml`.

    Args:
        config_path: Path to config file.

            Defaults to `~/.deepagents/config.toml`.

    Returns:
        List of missing tool names (e.g. `["ripgrep"]`).
    """
    from deepagents_code.model_config import is_warning_suppressed

    missing: list[str] = []
    if _should_ensure_managed_ripgrep() and not is_warning_suppressed(
        "ripgrep", config_path
    ):
        missing.append("ripgrep")

    from deepagents_code.config import credentials

    if not credentials.has_tavily and not is_warning_suppressed("tavily", config_path):
        missing.append("tavily")

    return missing


def _auto_install_ripgrep_cli(
    warn_console: Console, missing_tools: list[str]
) -> list[str]:
    """Attempt the one-shot managed `rg` install for the headless CLI path.

    Mirrors the interactive `DeepAgentsApp._ensure_managed_ripgrep` flow for
    the non-interactive launch, where there is no Textual app to surface
    notices through. A checksum mismatch is reported loudly and a generic
    failure as a warning; both leave `"ripgrep"` in the returned list so the
    caller still prints the standard missing-tool notice and the slow Python
    fallback is used.

    Args:
        warn_console: `rich` console bound to stderr for user-facing notices.
        missing_tools: Tool names reported missing by `check_optional_tools`.

    Returns:
        `missing_tools` with `"ripgrep"` removed once a usable `rg` is
        resolved — the managed binary (with `BIN_DIR` prepended to `PATH`) or a
        system `rg` already on `PATH` — otherwise the list unchanged.
    """
    from deepagents_code.managed_tools import (
        ChecksumMismatchError,
        ManagedToolUnavailableError,
        ensure_ripgrep,
        managed_rg_path,
        prepend_managed_bin_to_path,
    )

    try:
        installed = asyncio.run(
            ensure_ripgrep(
                on_download=lambda: warn_console.print("Installing ripgrep...")
            )
        )
    except ChecksumMismatchError:
        logger.exception(
            "ripgrep auto-install aborted: SHA-256 mismatch on downloaded archive"
        )
        warn_console.print(
            "[bold red]Error:[/bold red] ripgrep auto-install aborted: downloaded "
            "archive failed SHA-256 verification. Refusing to install."
        )
        return missing_tools
    except ManagedToolUnavailableError as exc:
        logger.info("ripgrep auto-install unavailable: %s", exc.reason)
        warn_console.print(f"[yellow]Warning:[/yellow] {exc.message}")
        return missing_tools
    except Exception:
        logger.warning("ripgrep auto-install failed unexpectedly", exc_info=True)
        warn_console.print(
            "[yellow]Warning:[/yellow] ripgrep auto-install failed unexpectedly "
            "— see logs."
        )
        return missing_tools

    if installed is None:
        return missing_tools

    if installed == managed_rg_path():
        prepend_managed_bin_to_path()
    return [tool for tool in missing_tools if tool != "ripgrep"]


def build_missing_tool_notification(tool: str) -> PendingNotification:
    """Build a `PendingNotification` for a missing optional tool.

    The returned entry carries the install hint (or URL) in a typed payload so
    the notification center action handler can copy it / open it without
    re-running platform detection.

    Args:
        tool: Name of the missing tool (e.g. `"ripgrep"`, `"tavily"`).

    Returns:
        A registry entry ready for `NotificationRegistry.add`.
    """
    # Deferred import: keeps `--version` and other hot-path commands off the
    # `deepagents_code.notifications` -> `dataclasses`/`logging` chain.
    from deepagents_code.notifications import (
        ActionId,
        MissingDepPayload,
        NotificationAction,
        PendingNotification,
    )

    suppress_action = NotificationAction(
        ActionId.SUPPRESS, "Don't show notification again"
    )
    if tool == "ripgrep":
        hint = _ripgrep_install_hint()
        if hint.startswith("http"):
            actions: tuple[NotificationAction, ...] = (
                NotificationAction(
                    ActionId.OPEN_WEBSITE, "Open installation guide", primary=True
                ),
                suppress_action,
            )
            payload = MissingDepPayload(tool="ripgrep", url=hint)
        else:
            actions = (
                NotificationAction(
                    ActionId.COPY_INSTALL, "Copy install command", primary=True
                ),
                NotificationAction(ActionId.OPEN_WEBSITE, "Open installation guide"),
                suppress_action,
            )
            payload = MissingDepPayload(
                tool="ripgrep", install_command=hint, url=_RIPGREP_URL
            )
        body = (
            "ripgrep is not installed; the grep tool will use a slower fallback.\n\n"
            f"Install: {hint}"
        )
        return PendingNotification(
            key="dep:ripgrep",
            title="ripgrep is not installed",
            body=body,
            actions=actions,
            payload=payload,
        )
    if tool == "tavily":
        return PendingNotification(
            key="dep:tavily",
            title="Web search disabled",
            body=("Add a Tavily API key to enable web search."),
            actions=(
                NotificationAction(
                    ActionId.ENTER_API_KEY, "Enter API key", primary=True
                ),
                NotificationAction(ActionId.OPEN_WEBSITE, "Open tavily.com"),
                suppress_action,
            ),
            payload=MissingDepPayload(tool="tavily", url="https://tavily.com"),
        )
    logger.warning("No install hint configured for tool %r", tool)
    return PendingNotification(
        key=f"dep:{tool}",
        title=f"{tool} is not installed",
        body=f"{tool} is not installed.",
        actions=(
            NotificationAction(
                ActionId.SUPPRESS, "Don't show notification again", primary=True
            ),
        ),
        payload=MissingDepPayload(tool=tool),
    )


def format_tool_warning_cli(tool: str) -> str:
    """Format a missing-tool warning for non-interactive console output.

    Args:
        tool: Name of the missing tool.

    Returns:
        Warning string suitable for `console.print`.
    """
    if tool == "ripgrep":
        hint = _ripgrep_install_hint()
        if hint.startswith("http"):
            hint = f"[link={hint}]{hint}[/link]"
        suppress = _suppress_hint_cli("ripgrep")
        return (
            "ripgrep is not installed; the grep tool will use a slower fallback.\n"
            f"Install: {hint}\n\n"
            f"{suppress}\n"
        )
    if tool == "tavily":
        url = "https://tavily.com"
        suppress = _suppress_hint_cli("tavily")
        return (
            "Web search is disabled \u2014 TAVILY_API_KEY is not set.\n"
            f"Get a key at [link={url}]{url}[/link]\n\n"
            f"{suppress}\n"
        )
    return f"{tool} is not installed."


_HELP_SPECS: dict[str, tuple[str | None, str]] = {
    "help": (None, "show_help"),
    "agents": ("agents_command", "show_agents_help"),
    "skills": ("skills_command", "show_skills_help"),
    "plugin": ("plugin_command", "show_plugins_help"),
    "plugins": ("plugin_command", "show_plugins_help"),
    "threads": ("threads_command", "show_threads_help"),
    "mcp": ("mcp_command", "show_mcp_help"),
    "auth": ("auth_command", "show_auth_help"),
    "tools": ("tools_command", "show_tools_help"),
}
"""Maps top-level command names to their startup-fast-path help dispatch.

Each value is `(subcommand_dest, ui_help_fn_name)`:

- `subcommand_dest` is the argparse `dest=` for the group's sub-subparsers,
    or `None` for leaf commands like `help`. When non-`None` and the parsed
    namespace has a value at that attribute, a real subcommand was given and
    the fast path declines.
- `ui_help_fn_name` is the attribute on `deepagents_code.ui` invoked to
    render the help screen.

Command groups whose bare invocation performs an action instead belong in
`_BARE_ACTION_GROUPS`. The drift test in
`tests/unit_tests/test_startup_fast_paths.py` requires every group to be in
exactly one collection.
"""

_BARE_ACTION_GROUPS = frozenset({"config"})
"""Command groups that perform their primary action without a subcommand."""


def _show_bare_command_group_help(args: argparse.Namespace) -> bool:
    """Render help for `help` and bare command groups before the heavy bootstrap.

    Short-circuits before `console`/`settings` are imported so help-only
    invocations stay snappy. Command groups in `_BARE_ACTION_GROUPS` bypass
    this path because their bare invocation has useful behavior.

    Args:
        args: Namespace from `parse_args()`. Only `command` and the per-group
            `<group>_command` attributes are read; both may be absent.

    Returns:
        `True` when help was rendered and the caller should exit; `False`
            when the command requires the full runtime path.
    """
    command = getattr(args, "command", None)
    if not isinstance(command, str) or command in _BARE_ACTION_GROUPS:
        return False
    spec = _HELP_SPECS.get(command)
    if spec is None:
        return False

    command_attr, help_fn_name = spec
    if command_attr is not None and getattr(args, command_attr, None) is not None:
        return False

    from deepagents_code import ui

    # 2-arg `getattr` is intentional: a missing/renamed `show_*_help` in
    # `ui.py` is a developer bug and should raise `AttributeError` loudly
    # rather than fall through to a silent no-op.
    getattr(ui, help_fn_name)()
    return True


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser without parsing `sys.argv`.

    Kept separate from `parse_args` so code that needs to inspect the command
    tree, such as `dcode completion`, can do so without consuming arguments or
    importing the runtime.

    Returns:
        The fully populated parser.
    """
    from deepagents_code._constants import DEFAULT_AGENT_NAME, DEFAULT_THREAD_LIMIT
    from deepagents_code.client.commands.auth import setup_auth_parser
    from deepagents_code.client.commands.config import setup_config_parser
    from deepagents_code.client.commands.mcp import setup_mcp_parsers
    from deepagents_code.completion import SHELLS, program_arg
    from deepagents_code.output import add_json_output_arg
    from deepagents_code.skills import setup_skills_parser

    # Factory that builds an argparse Action whose __call__ invokes the
    # supplied *help_fn* instead of argparse's default help text.  Each
    # subcommand can pass its own Rich-formatted help screen so that
    # `deepagents <subcommand> -h` shows context-specific help.
    def _make_help_action(
        help_fn: Callable[[], None],
    ) -> type[argparse.Action]:
        """Create an argparse Action that displays *help_fn* and exits.

        argparse requires a *class* (not a callable) for custom actions.
        This factory uses a closure: the returned `_ShowHelp` class captures
        *help_fn* from the enclosing scope so that each subcommand can wire `-h`
        to its own Rich help screen.

        Args:
            help_fn: Callable that prints help text to the console.

        Returns:
            An argparse Action class wired to the given help function.
        """

        class _ShowHelp(argparse.Action):
            def __init__(
                self,
                option_strings: list[str],
                dest: str = argparse.SUPPRESS,
                default: str = argparse.SUPPRESS,
                **kwargs: Any,
            ) -> None:
                super().__init__(
                    option_strings=option_strings,
                    dest=dest,
                    default=default,
                    nargs=0,
                    **kwargs,
                )

            def __call__(
                self,
                parser: argparse.ArgumentParser,
                namespace: argparse.Namespace,  # noqa: ARG002  # Required by argparse Action interface
                values: str | Sequence[Any] | None,  # noqa: ARG002  # Required by argparse Action interface
                option_string: str | None = None,  # noqa: ARG002  # Required by argparse Action interface
            ) -> None:
                with contextlib.suppress(BrokenPipeError):
                    help_fn()
                parser.exit()

        return _ShowHelp

    # Lazy wrapper: defers `ui` import until the help action fires (i.e.,
    # only when the user passes `-h`). This avoids pulling in Rich and config at
    # parse time for the common non-help path.
    def _lazy_help(fn_name: str) -> Callable[[], None]:
        def _show() -> None:
            from deepagents_code import ui

            getattr(ui, fn_name)()

        return _show

    def help_parent(help_fn: Callable[[], None]) -> list[argparse.ArgumentParser]:
        parent = argparse.ArgumentParser(add_help=False)
        parent.add_argument("-h", "--help", action=_make_help_action(help_fn))
        return [parent]

    parser = argparse.ArgumentParser(
        description=("Deep Agents - AI Coding Assistant"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=False,
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    subparsers.add_parser(
        "help",
        help="Show help information",
        add_help=False,
        parents=help_parent(_lazy_help("show_help")),
    )

    robin_parser = subparsers.add_parser(
        "robin", help="Chat with Robin in the cloud (experimental)"
    )
    robin_parser.add_argument(
        "backend",
        nargs="?",
        help="Trusted HTTPS Robin URL, with optional path prefix (default: last used)",
    )
    # Set by `/robin` inside a session, so `/local` can lead back to it.
    robin_parser.add_argument("--return-to", help=argparse.SUPPRESS)
    robin_parser.add_argument("--return-with", help=argparse.SUPPRESS)
    robin_target = robin_parser.add_mutually_exclusive_group()
    robin_target.add_argument("--repo", help="GitHub owner/repo for a new thread")
    robin_target.add_argument(
        "--thread", help="Resume an existing Robin thread by UUID"
    )
    robin_target.add_argument(
        "--sign-out",
        action="store_true",
        help="End the remembered Robin sign-in for this deployment",
    )

    agents_parser = subparsers.add_parser(
        "agents",
        help="Manage agents",
        add_help=False,
        parents=help_parent(_lazy_help("show_agents_help")),
    )
    add_json_output_arg(agents_parser)
    agents_sub = agents_parser.add_subparsers(dest="agents_command")

    agents_list = agents_sub.add_parser(
        "list",
        aliases=["ls"],
        help="List all agents",
        add_help=False,
        parents=help_parent(_lazy_help("show_list_help")),
    )
    add_json_output_arg(agents_list)

    agents_reset = agents_sub.add_parser(
        "reset",
        help="Reset an agent's prompt to default",
        add_help=False,
        parents=help_parent(_lazy_help("show_reset_help")),
    )
    add_json_output_arg(agents_reset)
    agents_reset.add_argument("--agent", required=True, help="Name of agent to reset")
    agents_reset.add_argument(
        "--target", dest="source_agent", help="Copy prompt from another agent"
    )
    agents_reset.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without making changes",
    )

    setup_skills_parser(
        subparsers,
        make_help_action=_make_help_action,
        add_output_args=add_json_output_arg,
    )

    setup_mcp_parsers(
        subparsers,
        make_help_action=_make_help_action,
    )

    from deepagents_code.client.commands.plugin import setup_plugin_parser

    setup_plugin_parser(
        subparsers,
        make_help_action=_make_help_action,
        add_output_args=add_json_output_arg,
    )

    setup_config_parser(
        subparsers,
        make_help_action=_make_help_action,
        add_output_args=add_json_output_arg,
    )

    setup_auth_parser(
        subparsers,
        make_help_action=_make_help_action,
    )

    threads_parser = subparsers.add_parser(
        "threads",
        help="Manage conversation threads",
        add_help=False,
        parents=help_parent(_lazy_help("show_threads_help")),
    )
    add_json_output_arg(threads_parser)
    threads_sub = threads_parser.add_subparsers(dest="threads_command")

    threads_list = threads_sub.add_parser(
        "list",
        aliases=["ls"],
        help="List threads",
        add_help=False,
        parents=help_parent(_lazy_help("show_threads_list_help")),
    )
    add_json_output_arg(threads_list)
    threads_list.add_argument(
        "--agent", default=None, help="Filter by agent name (default: show all)"
    )
    threads_list.add_argument(
        "-n",
        "--limit",
        type=int,
        default=None,
        help=f"Max number of threads to display (default: {DEFAULT_THREAD_LIMIT})",
    )
    threads_list.add_argument(
        "--sort",
        choices=["created", "updated"],
        default=None,
        help="Sort threads by timestamp (default: from config, or updated)",
    )
    threads_list.add_argument(
        "--branch",
        default=None,
        help="Filter by git branch name",
    )
    threads_list.add_argument(
        "--cwd",
        nargs="?",
        const="",
        default=None,
        help=(
            "Filter by working directory. With no value, uses the current "
            "directory; pass a path to filter by that directory instead."
        ),
    )
    threads_list.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Show all columns (branch, created, prompt)",
    )
    threads_list.add_argument(
        "-r",
        "--relative",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show timestamps as relative time (default: from config)",
    )
    threads_delete = threads_sub.add_parser(
        "delete",
        help="Delete a thread",
        add_help=False,
        parents=help_parent(_lazy_help("show_threads_delete_help")),
    )
    add_json_output_arg(threads_delete)
    threads_delete.add_argument("thread_id", help="Thread ID to delete")
    threads_delete.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without making changes",
    )

    update_parser = subparsers.add_parser(
        "update",
        help="Check for and install updates",
        add_help=False,
        parents=help_parent(_lazy_help("show_update_help")),
    )
    update_parser.add_argument(
        "--prerelease",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Include alpha/beta/rc releases when checking for updates",
    )
    add_json_output_arg(update_parser)

    doctor_parser = subparsers.add_parser(
        "doctor",
        help="Print install health and diagnostics",
        add_help=False,
        parents=help_parent(_lazy_help("show_doctor_help")),
    )
    add_json_output_arg(doctor_parser)

    tools_parser = subparsers.add_parser(
        "tools",
        help="Manage managed external tools (e.g. ripgrep)",
        add_help=False,
        parents=help_parent(_lazy_help("show_tools_help")),
    )
    add_json_output_arg(tools_parser)
    tools_sub = tools_parser.add_subparsers(dest="tools_command")

    tools_install = tools_sub.add_parser(
        "install",
        help="Install or repair the managed ripgrep binary",
        add_help=False,
        parents=help_parent(_lazy_help("show_tools_install_help")),
    )
    add_json_output_arg(tools_install)

    tools_list = tools_sub.add_parser(
        "list",
        help="List the tools available to the agent",
        add_help=False,
        parents=help_parent(_lazy_help("show_tools_list_help")),
    )
    add_json_output_arg(tools_list)

    install_parser = subparsers.add_parser(
        "install",
        help="Install an optional extra (e.g. daytona, fireworks)",
        add_help=False,
        parents=help_parent(_lazy_help("show_install_help")),
    )
    install_parser.add_argument(
        "install_target",
        nargs="?",
        default=None,
        metavar="NAME",
        help="Extra name, or package name when --package is set",
    )
    install_parser.add_argument(
        "--package",
        dest="install_package",
        action="store_true",
        help=(
            "Treat NAME as a package added via `uv --with` "
            "(for a custom provider package), not a deepagents-code extra"
        ),
    )
    install_parser.add_argument(
        "--yes",
        dest="install_yes",
        action="store_true",
        help="Skip interactive confirmation prompts",
    )

    uninstall_parser = subparsers.add_parser(
        "uninstall",
        help="Remove an installed optional extra",
        add_help=False,
        parents=help_parent(_lazy_help("show_uninstall_help")),
    )
    uninstall_parser.add_argument(
        "uninstall_target",
        nargs="?",
        default=None,
        metavar="NAME",
        help="Installed optional extra to remove",
    )

    completion_parser = subparsers.add_parser(
        "completion",
        help="Generate shell completion scripts",
        add_help=False,
        parents=help_parent(_lazy_help("show_completion_help")),
    )
    completion_parser.add_argument(
        "shell",
        nargs="?",
        default=None,
        choices=SHELLS,
        help="Shell to generate a completion script for",
    )
    completion_parser.add_argument(
        "--prog",
        action="append",
        metavar="NAME",
        type=program_arg,
        help=(
            "Command name the script completes (repeatable; "
            "default: dcode and deepagents-code)"
        ),
    )

    # Default interactive mode — argument order here determines the
    # usage line printed by argparse; keep in sync with ui.show_help().
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument(
        "-r",
        "--resume",
        dest="resume_thread",
        nargs="?",
        const="__MOST_RECENT__",
        default=None,
        metavar="ID",
        help=(
            "Resume thread: -r for most recent, -r <ID> for specific thread "
            "(-n requires <ID>)"
        ),
    )

    resume_group.add_argument(
        "--resume-claude",
        nargs="?",
        const="",
        metavar="ID",
        help="Import a Claude Code session; omit ID to browse recent sessions",
    )

    parser.add_argument(
        "-a",
        "--agent",
        default=None,
        metavar="NAME",
        help=(
            "Agent to use. "
            "If omitted, falls back to [agents].default, then "
            "[agents].recent, then "
            f"the '{DEFAULT_AGENT_NAME}' built-in default."
        ),
    )

    parser.add_argument(
        "-M",
        "--model",
        metavar="MODEL",
        help="Model to use (e.g., claude-opus-4-7, gpt-5.5). "
        "Provider is auto-detected from model name.",
    )

    parser.add_argument(
        "--model-params",
        metavar="JSON",
        help="Extra kwargs to pass to the model as a JSON string "
        '(e.g., \'{"temperature": 0.7, "max_tokens": 4096}\'). '
        "These take priority, overriding config file values.",
    )

    parser.add_argument(
        "--summarization-model",
        metavar="MODEL",
        help="Model to use for context-compaction summaries. Falls back to "
        "[models].summarization_default, then the main agent model.",
    )

    from deepagents_code.ui import non_negative_int, positive_int, shell_allow_list_arg

    parser.add_argument(
        "--max-retries",
        type=non_negative_int,
        default=None,
        metavar="N",
        help=(
            "Retries after a failed model request; 0 disables them. "
            "Overrides [retries] in config.toml."
        ),
    )

    parser.add_argument(
        "--profile-override",
        metavar="JSON",
        help="Override model profile fields as a JSON string "
        "(e.g., '{\"max_input_tokens\": 4096}'). "
        "Merged on top of config file profile overrides.",
    )

    parser.add_argument(
        "--auto-classifier-model",
        dest="auto_classifier_model",
        metavar="MODEL",
        help="Model the Auto approval classifier reviews actions with "
        "(e.g. anthropic:claude-sonnet-5-6). Local TUI or ACP only. Defaults to "
        "DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL, then [models].auto_classifier, "
        "then a provider-specific model or the main agent model. A weaker model "
        "weakens Auto's review.",
    )

    parser.add_argument(
        "--default-model",
        metavar="MODEL",
        nargs="?",
        const="__SHOW__",
        default=None,
        help="Set the default model for future launches "
        "(e.g., anthropic:claude-opus-4-6). "
        "Use --default-model with no argument to show the current default. "
        "Use --clear-default-model to remove it.",
    )

    parser.add_argument(
        "--clear-default-model",
        action="store_true",
        help="Clear the default model, falling back to recent model "
        "or environment auto-detection.",
    )

    parser.add_argument(
        "-m",
        "--message",
        dest="initial_prompt",
        metavar="TEXT",
        help="Initial prompt to auto-submit when session starts",
    )

    parser.add_argument(
        "-s",
        "--skill",
        dest="initial_skill",
        metavar="NAME",
        help="Invoke a skill when the interactive session starts",
    )

    parser.add_argument(
        "--startup-cmd",
        dest="startup_cmd",
        metavar="CMD",
        help="Shell command to run at startup, before the first prompt "
        "(output shown, non-zero exit warns but does not abort)",
    )

    parser.add_argument(
        "-n",
        "--non-interactive",
        dest="non_interactive_message",
        metavar="TEXT",
        help="Run one task and exit; no human tool approvals. "
        "Can change files and access the network. "
        "Shell off unless a shell allow-list is configured",
    )

    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Clean output for piping — only the agent's response "
        "goes to stdout. Requires -n or piped stdin.",
    )

    parser.add_argument(
        "--no-stream",
        dest="no_stream",
        action="store_true",
        help="Buffer the full response and write it to stdout at once "
        "instead of streaming token-by-token. Requires -n or piped stdin.",
    )

    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        default=None,
        help=("Show provider-visible reasoning (on in the TUI, off in headless mode)."),
    )

    parser.add_argument(
        "--max-turns",
        dest="max_turns",
        type=positive_int,
        metavar="N",
        help="Maximum number of agentic turns before stopping (must be >= 1). "
        "Overrides the internal safety default. Useful for CI/CD pipelines "
        "to prevent runaway agents. Requires -n or piped stdin.",
    )

    parser.add_argument(
        "--timeout",
        dest="timeout",
        type=positive_int,
        metavar="SECONDS",
        help="Hard wall-clock timeout in seconds. The agent is cancelled and "
        "the process exits with code 124 if the timeout is reached. "
        "Complements --max-turns (turn count) with a time-based limit; both "
        "use exit code 124 on expiry. Requires -n or piped stdin.",
    )

    parser.add_argument(
        "--goal",
        dest="goal",
        metavar="TEXT",
        help="Goal objective to turn into acceptance criteria. Opens a review "
        "prompt on interactive launch, then runs the accepted goal as the first "
        "task.",
    )
    parser.add_argument(
        "--rubric",
        dest="rubric",
        metavar="TEXT|@PATH",
        help="Acceptance criteria the agent self-evaluates against, looping "
        "until satisfied. Accepts literal text or '@path' to read a file "
        "(relative to the current working directory; '~' supported). "
        f"Limited to {RUBRIC_CHAR_LIMIT:,} characters. "
        "Requires -n or piped stdin.",
    )
    parser.add_argument(
        "--rubric-model",
        dest="rubric_model",
        metavar="MODEL",
        help="Model the rubric grader uses (e.g. anthropic:claude-sonnet-4-6). "
        "Defaults to the main agent model.",
    )
    parser.add_argument(
        "--rubric-max-iterations",
        dest="rubric_max_iterations",
        type=positive_int,
        metavar="N",
        help="Override grader iterations per rubric attempt before stopping "
        "(must be >= 1; defaults to the SDK setting).",
    )
    parser.add_argument(
        "--recursion-limit",
        dest="recursion_limit",
        type=positive_int,
        metavar="N",
        help="Override the main agent's LangGraph recursion_limit (graph step "
        "budget; must be >= 1). Overrides DEEPAGENTS_CODE_RECURSION_LIMIT and "
        "[runtime].recursion_limit.",
    )

    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read input from stdin explicitly (instead of auto-detection)",
    )

    add_json_output_arg(parser, default="text")

    approval_group = parser.add_mutually_exclusive_group()
    approval_group.add_argument(
        "-y",
        "--auto-approve",
        action="store_true",
        default=None,
        help=(
            "Enable classifier-backed Auto mode in the local TUI or ACP server; "
            "ignored with a warning in headless mode."
        ),
    )
    approval_group.add_argument(
        "--yolo",
        action="store_true",
        help=(
            "Run gated actions without review after the one-time local risk "
            "acknowledgement (interactive TUI or ACP mode); ignored with a "
            "warning in headless mode."
        ),
    )

    parser.add_argument(
        "--sandbox",
        nargs="?",
        const=_SANDBOX_DEFAULT_SENTINEL,
        default="none",
        metavar="TYPE",
        help=(
            "Remote sandbox for code execution (default: none - local only). "
            "Built-ins: agentcore, daytona, langsmith, modal, openshell, runloop, "
            "vercel. "
            "Third-party and config-declared providers are also accepted. "
            "Pass --sandbox with no value to use [sandboxes].default from "
            "config (keep the bare form last on the command line so a "
            "following subcommand isn't read as its value). langsmith is "
            "bundled; others require installing an extra or package."
        ),
    )

    parser.add_argument(
        "--sandbox-id",
        metavar="ID",
        help="Existing sandbox ID to attach to",
    )

    parser.add_argument(
        "--sandbox-snapshot-name",
        metavar="NAME",
        help="Snapshot (langsmith, daytona) or blueprint (runloop) name "
        "to use or create",
    )

    parser.add_argument(
        "--sandbox-setup",
        metavar="PATH",
        help="Path to setup script to run in sandbox after creation",
    )
    parser.add_argument(
        "-S",
        "--shell-allow-list",
        type=shell_allow_list_arg,
        metavar="LIST",
        help="Comma-separated list of shell commands to auto-approve, "
        "'recommended' for safe defaults, or 'all' to allow any command. "
        "Applies to both -n and interactive modes. Managed config overrides it.",
    )
    parser.add_argument(
        "--mcp-config",
        help="Path to MCP servers JSON configuration file (Claude Desktop format). "
        "Merged on top of auto-discovered configs (highest precedence). "
        "Run `dcode mcp config` to see discovery paths.",
    )
    parser.add_argument(
        "--no-tracing",
        action="store_true",
        help="Disable LangSmith agent tracing for this session (keep local history)",
    )
    parser.add_argument(
        "--no-mcp",
        action="store_true",
        help="Disable all MCP tool loading (skip auto-discovery and explicit config)",
    )
    parser.add_argument(
        "--trust-project-mcp",
        action="store_true",
        help="Trust project-level MCP configs with stdio and remote servers "
        "(skip interactive approval prompt)",
    )
    parser.add_argument(
        "--trust-project-hooks",
        action="store_true",
        help="Trust project-level `.deepagents/hooks.json` command handlers "
        "(required for headless/CI runs that should load repository hooks)",
    )
    parser.add_argument(
        "--trust-project-extensions",
        action="store_true",
        help="Trust project-level `.deepagents/extensions/` Python extensions "
        "(requires DEEPAGENTS_CODE_EXPERIMENTAL=1)",
    )
    parser.add_argument(
        "-e",
        "--extension",
        action="append",
        default=[],
        metavar="PATH",
        help="Load an extension file or directory for this run; requires "
        "DEEPAGENTS_CODE_EXPERIMENTAL=1 (repeatable)",
    )
    parser.add_argument(
        "--interpreter",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable the JS interpreter (`js_eval`) middleware on the main agent. "
        "Enabled by default when not using a sandbox; use --no-interpreter to disable.",
    )
    parser.add_argument(
        "--interpreter-tools",
        dest="interpreter_tools",
        metavar="VALUE",
        help="PTC allowlist for `js_eval`: comma-separated tool names, the 'safe' "
        "preset (default), or read-only MCP selectors (e.g. 'safe,mcp:slack/read_*'). "
        "The standalone 'all' preset is deprecated.",
    )
    parser.add_argument(
        "--allow-fs-tools",
        dest="allow_fs_tools",
        metavar="LIST",
        help="Allowlist of filesystem tools to expose to the agent: 'all', or "
        "a comma-separated list of tool names (ls, read_file, write_file, "
        "edit_file, delete, glob, grep, execute). 'read_file' must be "
        "included in an explicit list. Note 'execute' is the shell tool: "
        "omitting it from the list removes shell access even if shell is "
        "otherwise enabled. Default is 'all'.",
    )

    parser.add_argument(
        "--update",
        action="store_true",
        help="Check for and install updates, then exit",
    )
    parser.add_argument(
        "--prerelease",
        action="store_true",
        help="With --update, include alpha/beta/rc releases",
    )
    parser.add_argument(
        "--auto-update",
        action="store_true",
        help="Toggle automatic updates on or off, then exit",
    )
    extra_group = parser.add_mutually_exclusive_group()
    extra_group.add_argument(
        "--install",
        metavar="NAME",
        help=(
            "Alias for `install NAME`. Install an optional extra "
            "(e.g. daytona, fireworks), then exit"
        ),
    )
    extra_group.add_argument(
        "--uninstall",
        metavar="NAME",
        help=(
            "Alias for `uninstall NAME`. Remove an installed optional extra, then exit"
        ),
    )
    parser.add_argument(
        "--package",
        action="store_true",
        help=(
            "With --install or `install`, treat NAME as a package added via "
            "`uv --with` (for a custom provider package), not a "
            "deepagents-code extra"
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help=("Skip interactive confirmation prompts (e.g., for --install / install)"),
    )
    parser.add_argument(
        "--acp",
        action="store_true",
        help="Run as an ACP server over stdio instead of launching the Textual UI",
    )

    # `parse_args` runs on every invocation; keep the import-heavy metadata
    # scan off the hot path unless the user explicitly asked for --version.
    if any(arg in {"-v", "--version"} for arg in sys.argv[1:]):
        version_text = build_version_text()
    else:
        # Never surfaced: argparse only emits `version=` when the flag is
        # actually passed, which takes the `build_version_text()` branch above.
        # This placeholder only exists because `version=` requires a value.
        version_text = f"deepagents-code {__version__}"
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=version_text,
    )
    parser.add_argument(
        "-h",
        "--help",
        action=_make_help_action(_lazy_help("show_help")),
    )

    return parser


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.

    Returns:
        Parsed arguments namespace.
    """
    from deepagents_code._env_vars import EXPERIMENTAL, is_env_truthy

    parser = build_parser()
    args = parser.parse_args()
    if args.resume_claude is not None:
        if not _is_session_launch(args) or getattr(args, "acp", False):
            parser.error("--resume-claude requires an interactive or headless chat")
        if not args.resume_claude and args.non_interactive_message:
            parser.error("--resume-claude requires a session ID with -n")
    if args.package and (args.uninstall is not None or args.command == "uninstall"):
        parser.error("--package cannot be used with uninstall")

    if (
        getattr(args, "trust_project_extensions", False)
        or getattr(args, "extension", ())
    ) and not is_env_truthy(EXPERIMENTAL):
        parser.error(
            "--extension and --trust-project-extensions require "
            "DEEPAGENTS_CODE_EXPERIMENTAL=1"
        )
    # `--auto-classifier-model ""` yields the empty string, not `None`. Keep it
    # distinct from an absent flag (just trimmed): an explicit blank is the
    # "inherit the main agent model" instruction and must override a classifier
    # configured via env var or `config.toml`, which collapsing it to `None`
    # here would silently re-enable.
    if getattr(args, "auto_classifier_model", None) is not None:
        args.auto_classifier_model = args.auto_classifier_model.strip()
    _resolve_and_validate_sandbox(args, parser)
    return args


def _resolve_and_validate_sandbox(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Resolve `--sandbox` against the registry and validate related flags.

    Handles the bare `--sandbox` form (resolve `[sandboxes].default`), unknown
    providers (with install/config guidance), and the `--sandbox-snapshot-name`
    / `--sandbox-id` flags whose support is driven by provider metadata. Calls
    `parser.error` (which exits) on invalid input.

    Because `--sandbox` takes an optional value (`nargs="?"`), placing it
    immediately before a subcommand (e.g. `dcode --sandbox agents`) makes
    argparse consume the subcommand as the flag's value. Pass an explicit
    provider (`--sandbox daytona`) or keep the bare form last on the command
    line.

    Args:
        args: Parsed namespace; `args.sandbox` is normalized in place.
        parser: The parser, used to emit errors.
    """
    if args.sandbox in {"none", None}:
        if args.sandbox_snapshot_name is not None:
            parser.error("--sandbox-snapshot-name requires a --sandbox provider")
        if args.sandbox_id is not None:
            parser.error("--sandbox-id requires a --sandbox provider")
        return

    from deepagents_code.integrations.sandbox_registry import SandboxRegistry

    registry = SandboxRegistry.load()
    config_display = PATHS.display(PATHS.profile.config_file)

    def _config_note() -> str:
        """Build a breadcrumb when the config file failed to parse.

        Returns:
            A note to append to an error message, or an empty string when the
            config parsed cleanly.
        """
        if registry.config_error:
            return (
                f"\n\nNote: {config_display} could not be used "
                f"({registry.config_error}); any providers or default it "
                "declares were ignored."
            )
        return ""

    if args.sandbox == _SANDBOX_DEFAULT_SENTINEL:
        default = registry.default
        if not default:
            parser.error(
                "--sandbox was given with no value but no [sandboxes].default "
                f"is configured in {config_display}. Pass a provider "
                "name explicitly or set [sandboxes].default." + _config_note()
            )
        args.sandbox = default

    if not registry.is_available(args.sandbox):
        available = ", ".join(registry.available_providers())
        parser.error(
            f"Unknown sandbox provider '{args.sandbox}'.\n"
            f"Available providers: {available}.\n\n"
            "If this is a third-party provider, install the package that "
            "publishes it and re-run:\n"
            "  /install <package-name> --package\n"
            f"or declare [sandboxes.providers.{args.sandbox}] in "
            f"{config_display}." + _config_note()
        )

    metadata = registry.get_metadata(args.sandbox)
    if args.sandbox_snapshot_name is not None and (
        metadata is None or not metadata.supports_snapshot_name
    ):
        parser.error(
            f"--sandbox-snapshot-name is not supported by provider '{args.sandbox}'"
        )
    if (
        args.sandbox_id is not None
        and metadata is not None
        and not metadata.supports_sandbox_id
    ):
        parser.error(f"--sandbox-id is not supported by provider '{args.sandbox}'")


def _classifier_model_after_policy(spec: str | None) -> str | None:
    """Downgrade a policy-blocked classifier spec to "inherit the runtime model".

    The other problems `_auto_classifier_spec_problem` detects are advisory:
    launch proceeds and the Auto middleware fails closed per-action. A blocked
    spec is different -- `create_cli_agent` raises on it -- so forwarding it
    after printing a warning would kill the session the warning was about. The
    runtime model has already been checked against the same policy, making it a
    safe fallback.

    Args:
        spec: The resolved classifier spec, the inherit sentinel, or `None`.

    Returns:
        `spec` unchanged when it is usable, otherwise `INHERIT_CLASSIFIER_MODEL`.
    """
    from deepagents_code._cli_context import INHERIT_CLASSIFIER_MODEL
    from deepagents_code.model_config import ModelConfig

    if spec is None or spec == INHERIT_CLASSIFIER_MODEL:
        return spec
    # Canonicalize for the same reason `_auto_classifier_spec_problem` does, and
    # so this decision cannot disagree with the warning the user just saw.
    if ModelConfig.load().policy_error(spec, canonicalize=True) is None:
        return spec
    return INHERIT_CLASSIFIER_MODEL


def _auto_classifier_spec_problem(spec: str) -> str | None:
    """Return why a configured Auto classifier spec looks unusable, if it does.

    `/auto model` validates by constructing the model and refuses a spec it
    cannot build. The startup surfaces — `--auto-classifier-model`, the env var,
    `[models].auto_classifier` — reached the middleware unchecked, so a typo was
    announced as the active reviewer and only surfaced as a denied tool call
    mid-turn.

    This is the cheap half of what the slash command does: check the spec
    against `models.allowed`, then parse it and check the provider's
    credentials. It deliberately does not call `create_model`, which would pull
    LangChain onto the launch path (see `AGENTS.md`), so it catches the three
    common mistakes — a policy-blocked model, an unknown provider, and a
    missing credential — and leaves the rest to the middleware's fail-closed
    path. The policy check runs first: it is the only one whose failure the
    caller must act on rather than merely report, because a blocked classifier
    would otherwise abort agent construction.

    Args:
        spec: Resolved `provider:model` specification.

    Returns:
        A one-line problem description, or `None` when the spec looks usable.
    """
    from deepagents_code.config import detect_provider
    from deepagents_code.model_config import (
        ModelConfig,
        ModelSpec,
        get_provider_auth_status,
    )

    # `canonicalize` keeps this in step with `create_model`: a bare name whose
    # provider can be inferred must not be reported as blocked here when
    # construction would infer the same provider and allow it.
    blocked = ModelConfig.load().policy_error(spec, canonicalize=True)
    if blocked is not None:
        return str(blocked)

    parsed = ModelSpec.try_parse(spec)
    provider = parsed.provider if parsed else detect_provider(spec)
    if not provider:
        return (
            f"Auto classifier model {spec!r} has no recognizable provider; "
            "Auto will deny gated actions until it is fixed. Use "
            "provider:model, e.g. anthropic:claude-haiku-4-5."
        )
    try:
        status = get_provider_auth_status(provider)
    except Exception:
        # Advisory check only — a probe failure must never block startup.
        logger.debug("Auto classifier provider auth probe failed", exc_info=True)
        return None
    if status.blocks_start:
        env_var = f" Set {status.env_var}." if status.env_var else ""
        return (
            f"Auto classifier model {spec!r} has no credentials for provider "
            f"{provider!r}; Auto will deny gated actions until it is "
            f"fixed.{env_var}"
        )
    return None


def _resolve_summarization_model(spec: str | None) -> str | None:
    """Resolve the invocation override before entering a supported launch mode.

    Deliberately does not build the model: an invalid spec surfaces at the
    first compaction rather than at launch, which keeps `create_model`'s
    provider imports off the pre-first-paint path. `_LazySummaryModel` degrades
    to the main model and logs, so a bad spec cannot wedge the session.

    Args:
        spec: The `--summarization-model` value, or `None` when unset. A blank
            string overrides the configured default with "use the main model".

    Returns:
        The explicit spec, configured default, or `None` to reuse the main model.
    """
    if spec is not None:
        return spec
    from deepagents_code.model_config import ModelConfig

    return ModelConfig.load().summarization_default_model


async def run_textual_cli_async(
    assistant_id: str,
    *,
    approval_mode: ApprovalMode | str = "manual",
    auto_approve: bool | None = None,
    sandbox_type: str = "none",  # str (not None) to match argparse choices
    sandbox_id: str | None = None,
    sandbox_snapshot_name: str | None = None,
    sandbox_setup: str | None = None,
    model_name: str | None = None,
    model_params: dict[str, Any] | None = None,
    summarization_model: str | None = None,
    cli_max_retries: int | None = None,
    profile_override: dict[str, Any] | None = None,
    thread_id: str | None = None,
    resume_thread: str | None = None,
    initial_prompt: str | None = None,
    initial_skill: str | None = None,
    initial_goal: str | None = None,
    startup_cmd: str | None = None,
    mcp_config_path: str | None = None,
    no_mcp: bool = False,
    trust_project_mcp: bool | None = None,
    hook_trust: WorkspaceTrust | None = None,
    trust_project_extensions: bool = False,
    extension_paths: tuple[str, ...] = (),
    enable_interpreter: bool | None = None,
    interpreter_arg: bool | None = None,
    interpreter_ptc: str | list[str] | None = None,
    interpreter_ptc_acknowledge_unsafe: bool = False,
    allow_fs_tools: list[FsToolName] | None = None,
    auto_classifier_model: str | None = None,
    recursion_limit: int | None = None,
) -> AppResult:
    """Run the Textual TUI interface (async version).

    Starts a LangGraph server in a subprocess and connects the TUI to it via the
    `langgraph-sdk` client.

    Args:
        assistant_id: Agent identifier for memory storage.
        approval_mode: Initial `manual`, `auto`, or `yolo` mode.
        auto_approve: Compatibility input for callers using the previous Boolean
            API. `True` maps to unrestricted `yolo`.
        sandbox_type: Type of sandbox
            ("none", "agentcore", "modal", "runloop", "daytona", "langsmith")
        sandbox_id: Optional existing sandbox ID to reuse.
        sandbox_snapshot_name: Snapshot (langsmith, daytona) or blueprint
            (runloop) name.
        sandbox_setup: Optional path to setup script to run in the sandbox
            after creation.
        model_name: Optional model name to use
        model_params: Extra kwargs from `--model-params` to pass to the model.

            These override config file values.
        summarization_model: Model spec used only for context-compaction
            summaries, already resolved by `_resolve_summarization_model`.

            `None` reuses the effective main agent model, as does the blank
            string a valueless `--summarization-model` produces.
        cli_max_retries: Explicit `--max-retries` value.
        profile_override: Extra profile fields from `--profile-override`.

            Merged on top of config file profile overrides.
        thread_id: Thread ID for the session.

            `None` when `resume_thread` is provided (the TUI resolves the final
            ID asynchronously).
        resume_thread: Raw resume intent from `-r` flag.

            `'__MOST_RECENT__'` for bare `-r`, a thread ID string for `-r <id>`,
            or `None` for new sessions.

            Resolved asynchronously inside the TUI.
        initial_prompt: Optional prompt to auto-submit when session starts
        initial_skill: Optional skill name to invoke when the session starts.
        initial_goal: Optional goal objective to draft criteria for when the
            session starts.
        startup_cmd: Shell command to run at startup before the first prompt.

            Output is rendered in the transcript; non-zero exits warn but
            do not abort the session.
        mcp_config_path: Optional path to MCP servers JSON configuration file.

            Merged on top of auto-discovered configs (highest precedence).
        no_mcp: Disable all MCP tool loading.
        trust_project_mcp: Controls project-level server trust (stdio and
            remote alike).

            `True` to allow, `False` to deny, `None` to fall back to the
            user's per-server scoped approvals (equivalent to `False` for the
            whole-config decision).
        hook_trust: Policy deciding which workspaces may run project-scoped hook
            commands. `None` consults only the persisted trust store.
        trust_project_extensions: Allow project-authored Python extensions for
            this session.
        extension_paths: Explicit one-run extension files or directories.
        enable_interpreter: Enable `CodeInterpreterMiddleware` (`js_eval`) on
            the main agent. `None` defers to the sandbox-aware/config default.
        interpreter_arg: The raw `--interpreter`/`--no-interpreter` tri-state,
            forwarded so the app can tell an explicit opt-out from a
            sandbox-suppressed default when surfacing the disabled-by-sandbox
            advisory.
        interpreter_ptc: Invocation-scoped PTC allowlist override for `js_eval`.
        interpreter_ptc_acknowledge_unsafe: Explicit acknowledgement for
            `interpreter_ptc="all"` outside of `auto_approve`.
        allow_fs_tools: Allowlist for `FilesystemMiddleware`'s `tools` param,
            from `--allow-fs-tools`.

            `None` leaves the SDK default (all tools).
        auto_classifier_model: Model spec the Auto approval classifier reviews
            with, from `--auto-classifier-model`.

            `None` resolves from env / `config.toml`, then to the lightweight
            default for the main model's provider. Providers without a default
            reuse the main agent model. A blank string means the flag was
            explicitly supplied with no value: it overrides any configured or
            provider default so reviews inherit the main agent model.
        recursion_limit: Explicit main-agent `recursion_limit`; `None` resolves
            from runtime configuration at agent-build time.

    Returns:
        An `AppResult` with the return code and final thread ID.
    """
    from rich.text import Text

    from deepagents_code.approval_mode import ApprovalMode, coerce_approval_mode
    from deepagents_code.config import (
        _get_default_model_spec,
        default_auto_classifier_model,
        detect_provider,
        resolve_auto_classifier_model_with_problem,
        runtime_state,
    )
    from deepagents_code.model_config import (
        ModelConfigError,
        ModelSpec,
        NoCredentialsConfiguredError,
        NoModelConfiguredError,
    )
    from deepagents_code.onboarding import should_run_onboarding

    resolved_approval_mode = coerce_approval_mode(approval_mode)
    if auto_approve is not None:
        resolved_approval_mode = (
            ApprovalMode.YOLO if auto_approve else ApprovalMode.MANUAL
        )

    # Resolve display-name cheaply (<1ms, no langchain) so the status
    # bar can show the model on first paint. The expensive create_model()
    # (~560ms) is deferred to a background worker.

    defer_server_start = False
    try:
        resolved_spec = model_name or _get_default_model_spec()
    except NoCredentialsConfiguredError, NoModelConfiguredError:
        resolved_spec = ""
        defer_server_start = True
    except ModelConfigError as e:
        from rich.markup import escape

        from deepagents_code.config import console

        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}", highlight=False)
        from deepagents_code.app import AppResult

        return AppResult(return_code=1, thread_id=None)

    if resolved_spec:
        parsed = ModelSpec.try_parse(resolved_spec)
        if parsed:
            runtime_state.model_provider = parsed.provider
            runtime_state.model_name = parsed.model
        else:
            runtime_state.model_name = resolved_spec
            runtime_state.model_provider = detect_provider(resolved_spec) or ""
    else:
        runtime_state.model_provider = ""
        runtime_state.model_name = ""

    # Distinguish "flag absent" from "flag explicitly blank": `--auto-classifier-
    # model ""` is the "inherit the main agent model" instruction and overrides
    # any env / `config.toml` classifier, while an absent flag defers to those
    # sources. Map the explicit blank to `INHERIT_CLASSIFIER_MODEL`, the sentinel
    # the server and Auto middleware already understand as inherit, so the
    # override survives the trip to the agent server (a bare `""` would collapse
    # to `None` in `ServerConfig.from_env` and silently re-enable a configured
    # classifier there).
    from deepagents_code._cli_context import INHERIT_CLASSIFIER_MODEL

    flag_supplied = auto_classifier_model is not None
    flag_classifier_model = (auto_classifier_model or "").strip() or None
    auto_classifier_problem: str | None = None
    # True only when nothing named a classifier, so the spec below comes from
    # the main provider's default table. The app re-derives it on `/model`
    # switches instead of keeping the old provider's default.
    auto_classifier_is_provider_default = False
    if flag_classifier_model is not None:
        resolved_auto_classifier_model = flag_classifier_model
    elif flag_supplied:
        resolved_auto_classifier_model = INHERIT_CLASSIFIER_MODEL
    else:
        (
            resolved_auto_classifier_model,
            auto_classifier_problem,
        ) = resolve_auto_classifier_model_with_problem()
        if resolved_auto_classifier_model is None and auto_classifier_problem is None:
            auto_classifier_is_provider_default = True
            resolved_auto_classifier_model = default_auto_classifier_model(
                runtime_state.model_provider
            )
    if (
        resolved_auto_classifier_model is not None
        and resolved_auto_classifier_model != INHERIT_CLASSIFIER_MODEL
    ):
        auto_classifier_problem = _auto_classifier_spec_problem(
            resolved_auto_classifier_model
        )
    if auto_classifier_problem is not None:
        from rich.console import Console as _WarnConsole
        from rich.markup import escape

        _WarnConsole(stderr=True).print(
            f"[bold yellow]Warning:[/bold yellow] {escape(auto_classifier_problem)}"
        )
        resolved_auto_classifier_model = _classifier_model_after_policy(
            resolved_auto_classifier_model
        )

    model_kwargs: dict[str, Any] | None = None
    if not defer_server_start:
        model_kwargs = {
            "model_spec": model_name or resolved_spec,
            "extra_kwargs": model_params,
            "profile_overrides": profile_override,
            "cli_max_retries": cli_max_retries,
        }

    # Build kwargs for deferred server startup. Approval mode remains a live
    # per-thread Store record, so graph construction is independent of startup mode.
    server_kwargs: dict[str, Any] = {
        "assistant_id": assistant_id,
        "model_name": model_name or resolved_spec or None,
        "summarization_model": summarization_model,
        "model_params": model_params,
        "cli_max_retries": cli_max_retries,
        "profile_overrides": profile_override,
        "sandbox_type": sandbox_type,
        "sandbox_id": sandbox_id,
        "sandbox_snapshot_name": sandbox_snapshot_name,
        "sandbox_setup": sandbox_setup,
        "enable_ask_user": True,
        "enable_interpreter": enable_interpreter,
        "interpreter_ptc": interpreter_ptc,
        "interpreter_ptc_acknowledge_unsafe": interpreter_ptc_acknowledge_unsafe,
        "allow_fs_tools": allow_fs_tools,
        "auto_classifier_model": resolved_auto_classifier_model,
        "mcp_config_path": mcp_config_path,
        "no_mcp": no_mcp,
        "trust_project_mcp": trust_project_mcp,
        "trust_project_extensions": trust_project_extensions,
        "extension_paths": extension_paths,
        "interactive": True,
        "recursion_limit": recursion_limit,
    }

    mcp_preload_kwargs: dict[str, Any] | None = None
    if not no_mcp:
        mcp_preload_kwargs = {
            "mcp_config_path": mcp_config_path,
            "no_mcp": no_mcp,
            "trust_project_mcp": trust_project_mcp,
        }

    launch_cwd = Path.cwd()
    try:
        from deepagents_code.app import run_textual_app

        result = await run_textual_app(
            assistant_id=assistant_id,
            backend=None,
            approval_mode=resolved_approval_mode,
            cwd=launch_cwd,
            thread_id=thread_id,
            resume_thread=resume_thread,
            initial_prompt=initial_prompt,
            initial_skill=initial_skill,
            initial_goal=initial_goal,
            startup_cmd=startup_cmd,
            launch_init=should_run_onboarding(),
            profile_override=profile_override,
            summarization_model=summarization_model,
            server_kwargs=server_kwargs,
            mcp_preload_kwargs=mcp_preload_kwargs,
            model_kwargs=model_kwargs,
            model_explicitly_set=model_name is not None,
            auto_classifier_model_is_provider_default=(
                auto_classifier_is_provider_default
            ),
            interpreter_arg=interpreter_arg,
            defer_server_start=defer_server_start,
            hook_trust=hook_trust,
        )
    except Exception as e:
        logger.debug("App error", exc_info=True)
        from deepagents_code.app import AppResult, TextualAppError
        from deepagents_code.config import console

        error_text = Text("Application error: ", style="red")
        error_text.append(str(e))
        console.print(error_text)
        if logger.isEnabledFor(logging.DEBUG):
            console.print(Text(traceback.format_exc(), style="dim"))
        # The app resolves resume intent and `/threads` switches asynchronously,
        # so the crashed session's final thread ID only exists on the exception.
        # Returning its snapshot lets the caller's teardown print a resume hint
        # for the thread that was actually active when the session died.
        if isinstance(e, TextualAppError):
            return e.result
        return AppResult(return_code=1, thread_id=thread_id)

    return result


def _owned_acp_server_class(
    server_cls: type[Any], leases: dict[str, ThreadLease]
) -> type[Any]:
    """Build the ownership-aware ACP adapter.

    Returns:
        An adapter reserving sessions before restoration and checkpoint writes.
    """
    from deepagents_code.thread_ownership import (
        OWNER_KEY,
        ThreadOwnershipError,
        try_acquire,
    )

    class OwnedAgentServer(server_cls):
        def _session_config(self, session_id: str) -> RunnableConfig:
            config = super()._session_config(session_id)
            lease = leases.get(session_id)
            if lease is None:
                lease = try_acquire(session_id)
                if lease is None:
                    msg = f"Thread {session_id} is open elsewhere."
                    raise ThreadOwnershipError(msg)
                leases[session_id] = lease
            config["configurable"][OWNER_KEY] = lease.token
            return config

        def _forget_session(self, session_id: str) -> None:
            super()._forget_session(session_id)
            if lease := leases.pop(session_id, None):
                lease.release()

    return OwnedAgentServer


async def _run_acp_cli_async(
    assistant_id: str,
    *,
    run_acp_agent: Callable[[Any], Any],
    agent_server_cls: type[Any],
    model_name: str | None = None,
    model_params: dict[str, Any] | None = None,
    summarization_model: str | None = None,
    cli_max_retries: int | None = None,
    profile_override: dict[str, Any] | None = None,
    mcp_config_path: str | None = None,
    no_mcp: bool = False,
    trust_project_mcp: bool | None = None,
    allow_fs_tools: list[FsToolName] | None = None,
    recursion_limit: int | None = None,
    auto: bool = False,
    yolo: bool = False,
    auto_classifier_model: str | None = None,
) -> int:
    """Run ACP server mode and return a process exit code.

    Args:
        assistant_id: Agent identifier to initialize.
        run_acp_agent: ACP server runner function.
        agent_server_cls: ACP server class constructor.
        model_name: Optional model name to use.
        model_params: Extra kwargs from `--model-params` to pass to the model.
        summarization_model: Model spec used only for context-compaction summaries.
        cli_max_retries: Explicit `--max-retries` value.
        profile_override: Extra profile fields from `--profile-override`.
        mcp_config_path: Optional path to MCP servers JSON configuration file.
        no_mcp: Disable all MCP tool loading.
        trust_project_mcp: Controls project-level server trust (stdio and
            remote alike).
        allow_fs_tools: Allowlist for `FilesystemMiddleware`'s `tools` param,
            from `--allow-fs-tools`.

            `None` leaves the SDK default (all tools).
        recursion_limit: Explicit main-agent `recursion_limit`; `None` resolves
            from runtime configuration at agent-build time.
        auto: Enable classifier-backed approval routing.
        yolo: Disable approval prompts for this ACP server.
        auto_classifier_model: Optional model for Auto approval classification.

    Returns:
        Exit code for ACP mode.
    """
    from deepagents_code.agent import create_cli_agent, load_async_subagents
    from deepagents_code.config import (
        create_model,
        credentials,
        is_memory_auto_save_enabled,
        resolve_auto_classifier_model_for_provider,
    )
    from deepagents_code.config_manifest import is_provider_package_installed
    from deepagents_code.model_config import (
        RECOMMENDED_MODELS,
        ModelConfig,
        ModelConfigError,
        ModelNotAllowedError,
        get_available_models,
        save_recent_model,
        touch_recent_model,
    )
    from deepagents_code.plugins.adapters.mcp import discover_plugin_mcp_configs
    from deepagents_code.project_utils import ProjectContext
    from deepagents_code.tools import fetch_url, web_search

    try:
        model_result = create_model(
            model_name,
            extra_kwargs=model_params,
            profile_overrides=profile_override,
            cli_max_retries=cli_max_retries,
        )
    except ModelConfigError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        sys.stderr.flush()
        return 1
    model_result.apply_to_runtime_state()

    try:
        project_context = ProjectContext.from_user_cwd(Path.cwd())
    except OSError, RuntimeError:
        logger.warning("Could not determine working directory for ACP MCP loading")
        project_context = None
    project_dir = (
        project_context.project_root or project_context.user_cwd
        if project_context is not None
        else None
    )

    # Persist the resolved model so [models].recent is always populated.
    resolved_spec = f"{model_result.provider}:{model_result.model_name}"
    # Best-effort persistence. `resolved_spec` came out of `create_model`, so
    # it already passed the policy gate; a refusal here means the config changed
    # mid-session, which must not take down a session that is already running.
    with contextlib.suppress(ModelNotAllowedError):
        save_recent_model(resolved_spec)
    touch_recent_model(resolved_spec)

    config = ModelConfig.load()
    by_provider = {
        provider: names.copy() for provider, names in get_available_models().items()
    }
    for spec in RECOMMENDED_MODELS:
        if not config.is_model_allowed(spec):
            continue
        provider, _, name = spec.partition(":")
        if provider in by_provider or (
            config.is_provider_enabled(provider)
            and is_provider_package_installed(provider)
        ):
            by_provider.setdefault(provider, []).append(name)
    models = [
        {"value": spec, "name": spec}
        for spec in dict.fromkeys(
            [
                resolved_spec,
                *(
                    f"{provider}:{model}"
                    for provider, available in by_provider.items()
                    for model in available
                ),
            ]
        )
    ]

    tools: list[Any] = [fetch_url]
    if credentials.has_tavily:
        tools.append(web_search)

    mcp_session_manager = None
    mcp_server_info = None
    try:
        from deepagents_code.mcp_tools import resolve_and_load_mcp_tools

        (
            mcp_tools,
            mcp_session_manager,
            mcp_server_info,
        ) = await resolve_and_load_mcp_tools(
            explicit_config_path=mcp_config_path,
            no_mcp=no_mcp,
            trust_project_mcp=trust_project_mcp,
            project_context=project_context,
            additional_configs=(
                discover_plugin_mcp_configs(project_dir=project_dir)
                if not no_mcp
                else ()
            ),
        )
        tools.extend(mcp_tools)
    except FileNotFoundError as exc:
        msg = f"Error: MCP config file not found: {exc}\n"
        sys.stderr.write(msg)
        sys.stderr.flush()
        return 1
    except RuntimeError as exc:
        msg = f"Error: Failed to load MCP tools: {exc}\n"
        sys.stderr.write(msg)
        sys.stderr.flush()
        return 1

    async_subagents = load_async_subagents() or None
    exit_code = 0
    try:
        from deepagents_code.sessions import get_checkpointer

        async with get_checkpointer() as checkpointer:
            await checkpointer.setup()
            from langgraph.store.memory import InMemoryStore

            store = InMemoryStore() if auto else None

            def build_agent(
                context: AgentSessionContext,
            ) -> Pregel[Any, Any, Any, Any]:
                selected_model = context.model or resolved_spec
                session_model = (
                    model_result
                    if selected_model == resolved_spec
                    else create_model(
                        selected_model,
                        extra_kwargs=model_params,
                        profile_overrides=profile_override,
                        cli_max_retries=cli_max_retries,
                    )
                )
                session_model.apply_to_runtime_state()
                classifier_model = resolve_auto_classifier_model_for_provider(
                    session_model.provider,
                    auto_classifier_model,
                )
                agent_graph, _backend = create_cli_agent(
                    model=session_model.model,
                    assistant_id=assistant_id,
                    tools=tools,
                    mcp_tools=mcp_tools,
                    mcp_server_info=mcp_server_info,
                    checkpointer=checkpointer,
                    async_subagents=async_subagents,
                    fs_tools=allow_fs_tools,
                    recursion_limit=recursion_limit,
                    auto_approve=yolo,
                    auto_mode_enabled=auto,
                    auto_classifier_model=classifier_model,
                    memory_auto_save=is_memory_auto_save_enabled(),
                    store=store,
                    cwd=context.cwd,
                    project_context=ProjectContext.from_user_cwd(Path(context.cwd)),
                    model_retries=session_model.model_retries,
                    cli_max_retries=session_model.cli_max_retries,
                    summarization_model=summarization_model,
                )
                return agent_graph

            if auto:
                from deepagents_code.acp import AgentServerACP

                server_cls = AgentServerACP
                server_kwargs = {"store": cast("Any", store)}
            else:
                server_cls = agent_server_cls
                server_kwargs = {}
            leases: dict[str, ThreadLease] = {}
            server = _owned_acp_server_class(server_cls, leases)(
                build_agent,
                models=models,
                load_sessions=True,
                **server_kwargs,
            )
            try:
                await run_acp_agent(server)
            finally:
                for lease in leases.values():
                    lease.release()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        sys.stderr.write(f"Error: ACP server failed: {exc}\n")
        sys.stderr.flush()
        logger.exception("ACP server crashed")
        exit_code = 1
    finally:
        if mcp_session_manager is not None:
            try:
                await mcp_session_manager.cleanup()
            except Exception:
                logger.warning("MCP session cleanup failed", exc_info=True)
    return exit_code


def _is_session_launch(args: argparse.Namespace) -> bool:
    """Return whether these arguments start an agent session.

    Subcommands and the management flags (`--update`, `--install`,
    `--default-model` and the rest) exit without one, so piped stdin is their
    input rather than a prompt. A new flag that exits before the session starts
    belongs here too.

    Returns:
        `True` for interactive and headless launches.
    """
    if getattr(args, "command", None) is not None:
        return False
    return not (
        args.update
        or args.install
        or args.uninstall is not None
        or args.auto_update
        or args.clear_default_model
        or args.default_model is not None
    )


def _select_claude_session(session_id: str) -> ClaudeSession | None:
    """Enter the imported session's workspace before project config loads.

    Returns:
        The chosen session, or `None` on cancellation.
    """
    from rich.console import Console

    from deepagents_code.claude_sessions import ClaudeSessionError, select_session

    stderr = Console(stderr=True)
    if not session_id and not _trust_picker_has_terminal():
        stderr.print(
            "--resume-claude needs a session ID without a terminal.", style="red"
        )
        sys.exit(2)
    try:
        session = select_session(session_id, stderr)
        if session is not None:
            os.chdir(session.cwd)
    except (OSError, ClaudeSessionError) as exc:
        stderr.print(str(exc), style="red", markup=False)
        sys.exit(1)
    return session


def _seed_claude_resume(args: argparse.Namespace, session: ClaudeSession) -> str:
    """Convert a selected import into an ordinary dcode resume request.

    Returns:
        The dcode thread ID.
    """
    import sqlite3

    from rich.console import Console

    from deepagents_code.claude_sessions import ClaudeSessionError, import_session
    from deepagents_code.thread_ownership import ThreadOwnershipError

    try:
        return asyncio.run(
            import_session(
                session,
                agent_name=_resolve_agent_arg(args),
                cwd=str(session.cwd.resolve()),
            )
        )
    except (OSError, sqlite3.Error, ClaudeSessionError, ThreadOwnershipError) as exc:
        Console(stderr=True).print(
            f"Claude Code import failed: {exc}", style="red", markup=False
        )
        sys.exit(1)


def _may_open_tui(args: argparse.Namespace) -> bool:
    """Return whether these arguments can still lead to the interactive TUI.

    `True` is not final: `apply_stdin_pipe` turns a session launch headless
    when stdin is a pipe. A new launch mode that never opens the TUI belongs
    here too, or it runs with the collector paused until `cli_main` exits.

    Returns:
        `False` for ACP mode, `-n`, and launches that start no session.
    """
    if getattr(args, "command", None) == "robin":
        return not getattr(args, "sign_out", False)
    return (
        not getattr(args, "acp", False)
        and _is_session_launch(args)
        and not args.non_interactive_message
    )


def _read_piped_text(max_bytes: int) -> str | None:
    """Read piped stdin as text, preferring UTF-8 over the stdin encoding.

    On Windows `sys.stdin` decodes with the ANSI code page (e.g. cp1252), which
    garbles or rejects the UTF-8 that files and most tools produce. Input that
    is not valid UTF-8 still uses that encoding, for legacy programs.

    Args:
        max_bytes: Largest input to accept.

    Returns:
        The piped text with LF line endings, or `None` when it is too large.
    """
    import io

    if not isinstance(sys.stdin, io.TextIOWrapper):
        # A replaced stdin (e.g. `StringIO`) already holds text.
        text = sys.stdin.read(max_bytes + 1)
        return text if len(text) <= max_bytes else None

    data = bytes(sys.stdin.buffer.read(max_bytes + 1))
    if len(data) > max_bytes:
        return None
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode(sys.stdin.encoding)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def apply_stdin_pipe(args: argparse.Namespace) -> None:
    r"""Read piped stdin and merge it into the parsed CLI arguments.

    When stdin is not a TTY (i.e. input is piped), reads all available text
    and applies it to the argument namespace. If stdin is a TTY or the piped
    input is empty/whitespace-only, the function returns without modifying
    `args`. Leading and trailing whitespace is stripped from piped input.

    - If `non_interactive_message` is already set (`-n`), prepends the
        piped text to it (the CLI still runs non-interactively):

        ```bash
        cat context.txt | dcode -n "summarize this"
        # non_interactive_message = "{contents of context.txt}\n\nsummarize this"
        ```

    - If `initial_prompt` is already set (`-m`, but not `-n`), prepends
        the piped text to it (the CLI still runs interactively):

        ```bash
        cat error.log | dcode -m "explain this"
        # initial_prompt = "{contents of error.log}\n\nexplain this"
        ```

    - If `initial_skill` is already set (`--skill`, but not `-n`/`-m`) and the
        pipe was auto-detected (no explicit `--stdin`), stores the piped text in
        `initial_prompt` so the skill receives it as the seed for the
        interactive TUI:

        ```bash
        cat diff.txt | dcode --skill code-review
        # initial_prompt = "{contents of diff.txt}"
        ```

        When `--stdin` is passed explicitly, this convenience is skipped: the
        piped text falls through to `non_interactive_message` so the skill runs
        headless (see below):

        ```bash
        cat diff.txt | dcode --skill code-review --stdin
        # non_interactive_message = "{contents of diff.txt}"
        ```

    - Otherwise, sets `non_interactive_message` to the piped text, causing
        the CLI to run non-interactively with it as the prompt:

        ```bash
        echo "fix the typo in README.md" | dcode
        # non_interactive_message = "fix the typo in README.md"
        ```

    Args:
        args: The parsed argument namespace (mutated in place).
    """
    from deepagents_code.config import console

    explicit_stdin = args.stdin

    if sys.stdin is None:
        if explicit_stdin:
            console.print(
                "[bold red]Error:[/bold red] --stdin was passed but stdin "
                "is not available."
            )
            sys.exit(1)
        return

    try:
        is_tty = sys.stdin.isatty()
    except ValueError, OSError:
        if explicit_stdin:
            console.print(
                "[bold red]Error:[/bold red] --stdin was passed but stdin "
                "state could not be determined."
            )
            sys.exit(1)
        return

    if is_tty:
        if explicit_stdin:
            console.print(
                "[bold red]Error:[/bold red] --stdin was passed but stdin "
                "is a terminal. Pipe input or use -n instead.\n"
                "  cat prompt.txt | dcode --stdin -q"
            )
            sys.exit(1)
        return

    max_stdin_bytes = 10 * 1024 * 1024  # 10 MiB

    try:
        stdin_text = _read_piped_text(max_stdin_bytes)
    except UnicodeDecodeError:
        msg = "Could not read piped input — ensure the input is valid text"
        console.print(f"[bold red]Error:[/bold red] {msg}")
        sys.exit(1)
    except (OSError, ValueError) as exc:
        from rich.markup import escape

        console.print(
            f"[bold red]Error:[/bold red] Failed to read piped input: "
            f"{escape(str(exc))}"
        )
        sys.exit(1)

    if stdin_text is None:
        msg = (
            f"Piped input exceeds {max_stdin_bytes // (1024 * 1024)} MiB limit. "
            "Consider writing the content to a file and referencing it instead."
        )
        console.print(f"[bold red]Error:[/bold red] {msg}")
        sys.exit(1)

    stdin_text = stdin_text.strip()

    if not stdin_text:
        return

    # Priority: -n message > -m prompt > --skill (no -m, no explicit --stdin)
    # > fallback to -n.
    # The initial_prompt branch uses `is not None` (not truthiness) so that
    # `-m ""` is distinguished from "no -m at all", allowing stdin to land
    # in initial_prompt even when the explicit value is empty.  The --skill
    # branch only fires when -m was NOT provided; when both -m and --skill
    # are set, stdin merges with the -m value (previous branch).
    #
    # The --skill -> interactive `initial_prompt` routing applies only to
    # auto-detected pipes (no explicit `--stdin`), where seeding an interactive
    # TUI is a deliberate convenience.  When the user passes `--stdin`
    # explicitly, that signals non-interactive intent, so we skip this branch
    # and fall through to `non_interactive_message` (headless), which also
    # supports `--skill`.
    if args.non_interactive_message:
        args.non_interactive_message = f"{stdin_text}\n\n{args.non_interactive_message}"
    elif args.initial_prompt is not None:
        if args.initial_prompt:
            args.initial_prompt = f"{stdin_text}\n\n{args.initial_prompt}"
        else:
            args.initial_prompt = stdin_text
    elif getattr(args, "initial_skill", None) and not explicit_stdin:
        args.initial_prompt = stdin_text
    else:
        args.non_interactive_message = stdin_text

    # Restore stdin from the real terminal so the interactive Textual app
    # (used by the -m path) can read keyboard/mouse input normally.
    # Textual's driver reads from file descriptor 0 directly (not sys.stdin),
    # so we must replace the underlying fd with the controlling terminal.
    tty_path = "CONIN$" if sys.platform == "win32" else "/dev/tty"
    try:
        tty_fd = os.open(tty_path, os.O_RDONLY)
    except OSError:
        # No controlling terminal (CI, Docker, headless). Non-interactive
        # path still works; interactive -m path will fail later with a
        # clear "not a terminal" error from Textual.
        return

    try:
        os.dup2(tty_fd, 0)
        os.close(tty_fd)
        sys.stdin = open(0, encoding="utf-8", closefd=False)  # noqa: SIM115  # fd 0 requires open() for TTY restoration
    except OSError:
        console.print(
            "[yellow]Warning:[/yellow] TTY restoration failed. "
            "Interactive mode (-m) may not work correctly."
        )
        logger.warning(
            "TTY restoration failed after opening %s",
            tty_path,
            exc_info=True,
        )
        try:
            os.close(tty_fd)
        except OSError:
            logger.warning(
                "Failed to close TTY fd %d during cleanup",
                tty_fd,
                exc_info=True,
            )


def _print_session_stats(stats: Any, console: Any) -> None:  # noqa: ANN401
    """Print the session usage stats table on TUI exit, unless it is disabled.

    Gated by `[ui].show_usage_stats`, so this may print nothing. The payload
    type guard stays ahead of that lookup: `stats` is typed `Any`, and a caller
    passing something other than `SessionStats` should not trigger config I/O
    to decide to print nothing.

    That guard is unreachable as long as callers respect
    `AppResult.session_stats`'s declared type — a dataclass annotation, not
    runtime enforcement, which is exactly what `stats: Any` lets slip. If it
    fires, something upstream is broken rather than merely disabled, so it
    warns instead of returning silently: that keeps the two otherwise
    indistinguishable empty outputs apart.

    An exception escaping `usage_table_enabled` here would be caught by the
    top-level handler that rewrites a clean exit into `1` plus a traceback,
    which is why that call fails open.

    Args:
        stats: The cumulative session stats from the Textual app.
        console: Rich console for output.
    """
    from deepagents_code._session_stats import (
        SessionStats,
        print_usage_table,
        usage_table_enabled,
    )

    if not isinstance(stats, SessionStats):
        logger.warning(
            "Skipping session stats table: expected SessionStats, got %s",
            type(stats).__name__,
        )
        return
    if not usage_table_enabled():
        return
    print_usage_table(stats, stats.wall_time_seconds, console)


def _debug_mcp_project_trust_enabled() -> bool:
    """Return whether the project MCP approval prompt debug path is enabled."""
    from deepagents_code._env_vars import DEBUG_MCP_PROJECT_TRUST, is_env_truthy

    return is_env_truthy(DEBUG_MCP_PROJECT_TRUST)


def _parse_server_number_selection(raw: str, count: int) -> list[int]:
    """Parse a `1,3`-style selection into unique, in-range 1-based indices.

    Accepts comma- and/or whitespace-separated tokens. Non-integer or
    out-of-range tokens are ignored; the result preserves input order and
    drops duplicates.

    Args:
        raw: The user's raw selection input.
        count: The number of choices (valid indices are `1..count`).

    Returns:
        The selected 1-based indices.
    """
    selected: list[int] = []
    for token in raw.replace(",", " ").split():
        try:
            index = int(token)
        except ValueError:
            continue
        if 1 <= index <= count and index not in selected:
            selected.append(index)
    return selected


def _format_project_mcp_checkbox_rows(
    prompt_servers: Sequence[ProjectServerSummary],
    selected_names: set[str],
    selected_index: int,
    glyphs: Glyphs,
) -> list[tuple[str, str]]:
    """Format rows for the inline project MCP checkbox picker.

    Args:
        prompt_servers: The `(name, kind, summary)` rows being asked about.
        selected_names: Server names that are currently checked.
        selected_index: Zero-based cursor row.
        glyphs: Terminal-appropriate glyphs.

    Returns:
        Prompt-toolkit formatted text fragments, one per visible server row.
    """
    rows: list[tuple[str, str]] = []
    for index, (name, kind, summary) in enumerate(prompt_servers):
        active = index == selected_index
        checked = name in selected_names
        cursor = glyphs.cursor if active else " "
        box = "[x]" if checked else "[ ]"
        style = "class:item.current" if active else "class:item"
        suffix = "\n" if index < len(prompt_servers) - 1 else ""
        rows.append((style, f"{cursor} {box} {name} ({kind}): {summary}{suffix}"))
    return rows


def _trust_picker_has_terminal() -> bool:
    """Return whether the inline trust pickers have interactive input and output."""
    return sys.stdin.isatty() and sys.stderr.isatty()


def _run_trust_action_picker(
    console: Console,
    *,
    remember_label: str = "Allow for this project — until changed",
    allow_label: str = "Allow once",
    deny_label: str = "Deny",
    refresh_label: str | None = None,
    always_deny_label: str | None = None,
    deny_first: bool = False,
) -> _TrustAction | _TrustPromptOutcome | None:
    """Show the inline decision picker shared by pre-TUI prompts.

    Subject-agnostic: callers describe the decision before calling and supply
    labels that match what each action does. Trust prompts omit `refresh_label`
    and keep their existing choices unless persistent denial is offered.

    Args:
        console: Console to print fallback notices to (stderr).
        remember_label: Label for the persistent-trust option. Set this to match
            what the caller actually persists, since scope differs by subject.
        allow_label: Label for the session-scoped allow option.
        deny_label: Label for the refuse option.
        refresh_label: Label for an explicit environment refresh, when offered.
        always_deny_label: Label for persistent denial, when offered.
        deny_first: When `True`, list the deny option first; callers whose
            "deny" reads as a safe default (e.g. aborting a launch) put it in
            the leading position. When a refresh option is offered, the picker
            starts highlighted on it rather than on deny: fixing the
            environment is the action the prompt is steering toward, and deny
            is still one keystroke away. Without a refresh option the picker
            starts highlighted on deny in either ordering, so a bare Enter
            refuses.

    Returns:
        The chosen action, `CANCELLED` for Esc or Ctrl+D, `INTERRUPTED` for
        Ctrl+C, or `None` when the inline picker cannot run and the caller should
        use the text fallback.
    """
    if not _trust_picker_has_terminal():
        return None

    try:
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout
        from prompt_toolkit.layout.containers import Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.output.defaults import create_output
        from prompt_toolkit.styles import Style
    except ImportError:
        logger.debug("Trust action picker unavailable", exc_info=True)
        console.print(
            "[dim]Interactive selector unavailable; falling back to text input.[/dim]",
            highlight=False,
        )
        return None

    from deepagents_code.config import get_glyphs

    glyphs = get_glyphs()
    actions = [
        (_TrustAction.ALLOW_ONCE, allow_label),
        (_TrustAction.REMEMBER, remember_label),
        (_TrustAction.DENY, deny_label),
    ]
    if refresh_label is not None:
        actions = (
            [
                (_TrustAction.DENY, deny_label),
                (_TrustAction.REFRESH, refresh_label),
                (_TrustAction.ALLOW_ONCE, allow_label),
                (_TrustAction.REMEMBER, remember_label),
            ]
            if deny_first
            else [
                (_TrustAction.ALLOW_ONCE, allow_label),
                (_TrustAction.REMEMBER, remember_label),
                (_TrustAction.REFRESH, refresh_label),
                (_TrustAction.DENY, deny_label),
            ]
        )
    elif deny_first:
        actions.reverse()
    if always_deny_label is not None:
        actions.append((_TrustAction.ALWAYS_DENY, always_deny_label))
    # Highlight the default action by identity, not position: `deny_first`
    # moves the deny option to the front, so a positional index would silently
    # default to "allow" for exactly the callers that asked for a safer
    # ordering. When a refresh option exists it is the default instead, so a
    # bare Enter repairs the environment; a deny-only list still defaults to
    # refusing.
    default_action = (
        _TrustAction.REFRESH if refresh_label is not None else _TrustAction.DENY
    )
    selected_index = next(
        index for index, (action, _) in enumerate(actions) if action is default_action
    )

    def _rows() -> FormattedText:
        rows: list[tuple[str, str]] = [
            (
                "class:prompt.help",
                (
                    f"{glyphs.arrow_up}/{glyphs.arrow_down}/Tab move "
                    f"{glyphs.separator} "
                    f"Enter select {glyphs.separator} Esc/Ctrl+D abort\n"
                ),
            ),
        ]
        for index, (_action, label) in enumerate(actions):
            active = index == selected_index
            cursor = glyphs.cursor if active else " "
            style = "class:item.current" if active else "class:item"
            suffix = "\n" if index < len(actions) - 1 else ""
            rows.append((style, f"{cursor} {label}{suffix}"))
        return FormattedText(rows)

    key_bindings = KeyBindings()

    @key_bindings.add("up")
    @key_bindings.add("s-tab")
    @key_bindings.add("k")
    def _up(_event: KeyPressEvent) -> None:
        nonlocal selected_index
        selected_index = (selected_index - 1) % len(actions)

    @key_bindings.add("down")
    @key_bindings.add("tab")
    @key_bindings.add("j")
    def _down(_event: KeyPressEvent) -> None:
        nonlocal selected_index
        selected_index = (selected_index + 1) % len(actions)

    @key_bindings.add("enter")
    def _confirm(event: KeyPressEvent) -> None:
        event.app.exit(result=actions[selected_index][0])

    @key_bindings.add("escape")
    @key_bindings.add("c-d")
    def _abort(event: KeyPressEvent) -> None:
        event.app.exit(result=_TrustPromptOutcome.CANCELLED)

    @key_bindings.add("c-c")
    def _interrupt(event: KeyPressEvent) -> None:
        event.app.exit(result=_TrustPromptOutcome.INTERRUPTED)

    app: Application[_TrustAction | _TrustPromptOutcome] = Application(
        layout=Layout(
            Window(
                FormattedTextControl(_rows, show_cursor=False),
                height=len(actions) + 1,
                dont_extend_height=True,
            )
        ),
        key_bindings=key_bindings,
        style=Style.from_dict(
            {
                "prompt.help": "ansibrightblack",
                "item.current": "reverse",
            }
        ),
        full_screen=False,
        erase_when_done=True,
        output=create_output(stdout=sys.stderr),
    )
    try:
        return app.run()
    except RuntimeError, OSError:
        logger.debug("Trust action picker failed", exc_info=True)
        console.print(
            "[dim]Interactive selector unavailable; falling back to text input.[/dim]",
            highlight=False,
        )
        return None
    except KeyboardInterrupt:
        return _TrustPromptOutcome.INTERRUPTED
    except EOFError:
        return None


def prompt_for_dep_floor_mismatch(
    console: Console,
    violations: Sequence[_FloorViolation],
) -> _TrustAction | _TrustPromptOutcome:
    """Block on a refresh / continue / mute / abort picker for stale dependencies.

    Lives here (not in `_dep_floor_check`) beside the other pre-TUI trust
    prompts so the picker implementation is shared. The prompt prints to
    stderr and runs before the Textual alternate screen mounts, so it stays
    visible.

    Args:
        console: Console printing to stderr.
        violations: The detected below-floor dependencies.

    Returns:
        `REFRESH` to update the active environment, `ALLOW_ONCE` to continue
        this session, `REMEMBER` to mute this exact mismatch for this checkout,
        `CANCELLED` to abort the launch (chosen "Abort launch", Esc, or Ctrl+D —
        `abort_on_deny` collapses all three into one outcome, so `DENY` is never
        returned), or `INTERRUPTED` on Ctrl+C.
    """
    console.print()
    console.print(
        "[bold yellow]This editable dcode install is behind the checkout's "
        "dependency floors:[/bold yellow]",
        highlight=False,
    )
    from rich.markup import escape

    from deepagents_code._dep_floor_check import refresh_command

    for v in violations:
        console.print(f"  - {escape(v.describe())}", highlight=False)
    refresh = refresh_command()
    console.print(
        f"\nRefresh the active environment:\n  {escape(refresh)}",
        highlight=False,
        soft_wrap=True,
    )
    console.print(
        "[yellow]\nRunning stale source against older dependencies can break "
        "behavior in hard-to-diagnose ways.[/yellow]",
        highlight=False,
    )
    console.print()
    return _select_trust_action(
        console,
        remember_label="Continue and hide until versions change",
        allow_label="Continue this session only",
        deny_label="Abort launch",
        refresh_label="Refresh environment now",
        deny_first=True,
        abort_on_deny=True,
    )


def _select_trust_action(
    console: Console,
    *,
    remember_label: str = "Allow for this project — until changed",
    allow_label: str = "Allow once",
    deny_label: str = "Deny",
    refresh_label: str | None = None,
    always_deny_label: str | None = None,
    deny_first: bool = False,
    abort_on_deny: bool = False,
) -> _TrustAction | _TrustPromptOutcome:
    """Choose an action for a project trust or dependency-floor prompt.

    Falls back to a text prompt when the inline picker cannot run. Every failure
    mode resolves to a decision the caller can act on without knowing which
    input path produced it: an unavailable picker degrades to text, and EOF on
    the text prompt denies rather than aborting, so a non-interactive launch
    fails closed instead of hanging.

    Args:
        console: Console used by the text fallback.
        remember_label: Label for the persistent-trust option forwarded to the
            inline picker.
        allow_label: Label for the session-scoped allow option.
        deny_label: Label for the refuse option.
        refresh_label: Label for an explicit environment refresh, when offered.
        always_deny_label: Label for persistent denial, when offered.
        deny_first: Forwarded to the picker to list the deny option first.
        abort_on_deny: When `True`, a deny answer is reported as `CANCELLED`
            on every input path (picker, typed answer, and EOF), so prompts
            whose refuse option aborts the launch report exactly one outcome
            and callers cannot mistake a deny for a decision to proceed.

    Returns:
        The selected trust action, `CANCELLED` when the user presses Esc or
        Ctrl+D (or denies with `abort_on_deny`), or `INTERRUPTED` when the
        user presses Ctrl+C.
    """
    from deepagents_code.config import get_glyphs

    separator = f" {get_glyphs().separator} "
    selected = _run_trust_action_picker(
        console,
        remember_label=remember_label,
        allow_label=allow_label,
        deny_label=deny_label,
        refresh_label=refresh_label,
        always_deny_label=always_deny_label,
        deny_first=deny_first,
    )
    if selected is not None:
        if selected is _TrustAction.DENY and abort_on_deny:
            return _TrustPromptOutcome.CANCELLED
        return selected

    # Mirror the caller's labels: for the dep-floor prompt the choices are
    # refresh / continue / mute / abort, and a hardcoded "allow once / deny" would
    # misdescribe what the default does. Both lines go to stderr, where the
    # rest of the prompt already went; passing the question to `input()`
    # instead would split it onto stdout, so `dcode 2>log` would show a bare
    # question with all of its context redirected away.
    if refresh_label is None:
        choices = separator.join(
            (f"{allow_label} [y]", f"{remember_label} [r]", f"{deny_label} [N]")
        )
        prompt = "Choose [y/r/N]: "
    elif deny_first:
        # Deny keeps its leading position, but the refresh — not the deny —
        # is the default: the uppercase [U] mirrors the picker's initial
        # highlight so a bare Enter repairs the environment.
        choices = separator.join(
            (
                f"{deny_label} [n]",
                f"{refresh_label} [U]",
                f"{allow_label} [y]",
                f"{remember_label} [r]",
            )
        )
        prompt = "Choose [n/U/y/r]: "
    else:
        choices = separator.join(
            (
                f"{allow_label} [y]",
                f"{remember_label} [r]",
                f"{refresh_label} [u]",
                f"{deny_label} [N]",
            )
        )
        prompt = "Choose [y/r/u/N]: "
    if always_deny_label is not None:
        choices += f"{separator}{always_deny_label} [d]"
        prompt = prompt.replace("]: ", "/d]: ")
    console.print(f"[dim]{choices}[/dim]", highlight=False)
    console.print(prompt, end="", highlight=False)
    try:
        answer = input().strip().lower()
    except KeyboardInterrupt:
        return _TrustPromptOutcome.INTERRUPTED
    except EOFError:
        return _TrustPromptOutcome.CANCELLED if abort_on_deny else _TrustAction.DENY
    if always_deny_label is not None and answer in {"d", "always deny"}:
        return _TrustAction.ALWAYS_DENY
    if answer in {"y", "yes"}:
        return _TrustAction.ALLOW_ONCE
    if answer in {"r", "remember", "a", "always"}:
        return _TrustAction.REMEMBER
    # The refresh is the default in this prompt shape, so an empty answer
    # selects it; anything else (including an explicit "n") refuses.
    if refresh_label is not None and answer in {"", "u", "update", "f", "refresh"}:
        return _TrustAction.REFRESH
    return _TrustPromptOutcome.CANCELLED if abort_on_deny else _TrustAction.DENY


def _run_project_mcp_server_checkbox_picker(
    prompt_servers: Sequence[ProjectServerSummary],
    console: Console,
    *,
    deny: bool = False,
) -> list[str] | _TrustPromptOutcome | None:
    """Select project MCP servers for persistent approval or denial.

    Args:
        prompt_servers: The `(name, kind, summary)` rows being asked about.
        console: Console to print fallback notices to (stderr).
        deny: Select names to deny across all projects rather than approve.

    Returns:
        Selected server names. Empty means the user confirmed no selections;
        `CANCELLED` means the user backed out (Esc or Ctrl+D) to abort the launch;
        `INTERRUPTED` means the user pressed Ctrl+C; `None` means the checkbox UI
        could not run and the caller should fall back to a simpler prompt.
    """
    if not _trust_picker_has_terminal():
        return None

    try:
        from prompt_toolkit import Application
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
        from prompt_toolkit.layout import Layout
        from prompt_toolkit.layout.containers import HSplit, Window
        from prompt_toolkit.layout.controls import FormattedTextControl
        from prompt_toolkit.output.defaults import create_output
        from prompt_toolkit.styles import Style
    except ImportError:
        logger.debug("Project MCP checkbox picker unavailable", exc_info=True)
        console.print(
            "[dim]Checkbox picker unavailable; falling back to number selection.[/dim]",
            highlight=False,
        )
        return None

    from deepagents_code.config import get_glyphs

    scope = (
        "Denied names are blocked across all projects, even with --trust-project-mcp.\n"
        if deny
        else "Remembered servers are trusted only for this project while "
        "their definitions stay unchanged.\n"
    )
    title = (
        "Choose server names to always deny" if deny else "Choose servers to remember"
    )
    names = [name for name, _kind, _summary in prompt_servers]
    selected_names: set[str] = set()
    selected_index = 0
    visible_count = min(len(names), _PROJECT_MCP_PICKER_VISIBLE_ROWS)
    glyphs = get_glyphs()

    def _selected_names() -> list[str]:
        return [name for name in names if name in selected_names]

    def _help_text() -> FormattedText:
        return FormattedText(
            [
                ("class:prompt.title", f"{title}\n"),
                (
                    "class:prompt.help",
                    (
                        scope
                        + f"{selected_index + 1} of {len(names)} {glyphs.separator} "
                        f"{len(selected_names)} selected\n"
                        f"{glyphs.arrow_up}/{glyphs.arrow_down}/Tab move "
                        f"{glyphs.separator} "
                        f"Space toggle {glyphs.separator} a select all "
                        f"{glyphs.separator} c clear {glyphs.separator} "
                        f"Enter confirm {glyphs.separator} "
                        "Esc abort\n"
                    ),
                ),
            ]
        )

    def _rows() -> FormattedText:
        start = min(
            max(0, selected_index - visible_count + 1),
            len(prompt_servers) - visible_count,
        )
        visible_servers = prompt_servers[start : start + visible_count]
        return FormattedText(
            _format_project_mcp_checkbox_rows(
                visible_servers,
                selected_names,
                selected_index - start,
                glyphs,
            )
        )

    key_bindings = KeyBindings()

    @key_bindings.add("up")
    @key_bindings.add("s-tab")
    @key_bindings.add("k")
    def _up(_event: KeyPressEvent) -> None:
        nonlocal selected_index
        selected_index = (selected_index - 1) % len(names)

    @key_bindings.add("down")
    @key_bindings.add("tab")
    @key_bindings.add("j")
    def _down(_event: KeyPressEvent) -> None:
        nonlocal selected_index
        selected_index = (selected_index + 1) % len(names)

    @key_bindings.add(" ")
    def _toggle(_event: KeyPressEvent) -> None:
        name = names[selected_index]
        if name in selected_names:
            selected_names.remove(name)
        else:
            selected_names.add(name)

    @key_bindings.add("a")
    def _select_all(_event: KeyPressEvent) -> None:
        selected_names.update(names)

    @key_bindings.add("c")
    def _clear(_event: KeyPressEvent) -> None:
        selected_names.clear()

    @key_bindings.add("enter")
    def _confirm(event: KeyPressEvent) -> None:
        event.app.exit(result=_selected_names())

    @key_bindings.add("escape")
    def _cancel(event: KeyPressEvent) -> None:
        event.app.exit(result=_TrustPromptOutcome.CANCELLED)

    @key_bindings.add("c-c")
    def _interrupt(event: KeyPressEvent) -> None:
        event.app.exit(result=_TrustPromptOutcome.INTERRUPTED)

    app: Application[list[str] | _TrustPromptOutcome] = Application(
        layout=Layout(
            HSplit(
                [
                    Window(
                        FormattedTextControl(_help_text, show_cursor=False),
                        height=4,
                        dont_extend_height=True,
                    ),
                    Window(
                        FormattedTextControl(_rows, show_cursor=False),
                        height=visible_count,
                        dont_extend_height=True,
                    ),
                ]
            )
        ),
        key_bindings=key_bindings,
        style=Style.from_dict(
            {
                "prompt.title": "bold",
                "prompt.help": "ansibrightblack",
                "item.current": "reverse",
            }
        ),
        full_screen=False,
        erase_when_done=True,
        output=create_output(stdout=sys.stderr),
    )
    try:
        return app.run()
    except RuntimeError, OSError:
        logger.debug("Project MCP checkbox picker failed", exc_info=True)
        console.print(
            "[dim]Checkbox picker unavailable; falling back to number selection.[/dim]",
            highlight=False,
        )
        return None
    except KeyboardInterrupt:
        return _TrustPromptOutcome.INTERRUPTED
    except EOFError:
        # Ctrl+D backs out of the picker, same as Esc: cancel rather than
        # silently confirm an empty selection.
        return _TrustPromptOutcome.CANCELLED


def _select_project_servers_with_numbers(
    prompt_servers: Sequence[ProjectServerSummary],
    console: Console,
    *,
    deny: bool = False,
) -> list[str] | _TrustPromptOutcome:
    """Select project MCP servers by number for persistent approval or denial.

    Args:
        prompt_servers: The `(name, kind, summary)` rows being asked about.
        console: Console to print the fallback selection UI to (stderr).
        deny: Select names to deny across all projects rather than approve.

    Returns:
        The chosen server names. Empty when the user makes no valid selection;
        `CANCELLED` when the user leaves the input blank or sends EOF; and
        `INTERRUPTED` when the user presses Ctrl+C.
    """
    from rich.markup import escape

    names = [name for name, _kind, _summary in prompt_servers]
    console.print()
    for index, (name, kind, summary) in enumerate(prompt_servers, start=1):
        console.print(
            f'  [bold]{index}.[/bold] "{escape(name)}" ({escape(kind)}):  '
            f"{escape(summary)}",
            highlight=False,
        )
    try:
        action = "always deny across all projects" if deny else "remember"
        raw = input(f"Enter numbers to {action} (e.g. 1,3), 'all', or blank to abort: ")
    except KeyboardInterrupt:
        return _TrustPromptOutcome.INTERRUPTED
    except EOFError:
        return _TrustPromptOutcome.CANCELLED
    if not raw.strip():
        return _TrustPromptOutcome.CANCELLED
    if raw.strip().lower() in {"a", "all"}:
        return names
    return [
        names[index - 1] for index in _parse_server_number_selection(raw, len(names))
    ]


def _select_project_servers_to_persist(
    prompt_servers: Sequence[ProjectServerSummary],
    console: Console,
    *,
    deny: bool = False,
) -> list[str] | _TrustPromptOutcome:
    """Choose project MCP servers for persistent approval or denial.

    Multiple prompted servers use an arrow-key checkbox picker. A single
    prompted server skips the picker because there is nothing to choose between.

    Args:
        prompt_servers: The `(name, kind, summary)` rows being asked about.
        console: Console to print the fallback selection UI to (stderr).
        deny: Select names to deny across all projects rather than approve.

    Returns:
        The chosen server names. Empty when the user confirms no servers or
        makes no valid fallback selection. `CANCELLED` means the user backed out
        and the caller should abort the launch. `INTERRUPTED` means the user
        pressed Ctrl+C.
    """
    names = [name for name, _kind, _summary in prompt_servers]
    if len(names) <= 1:
        return names

    selected = _run_project_mcp_server_checkbox_picker(
        prompt_servers, console, deny=deny
    )
    if selected is not None:
        return selected
    return _select_project_servers_with_numbers(prompt_servers, console, deny=deny)


def _check_mcp_project_trust(
    *, trust_flag: bool = False
) -> (
    bool
    | Literal[
        _TrustPromptOutcome.INTERRUPTED,
        _TrustPromptOutcome.CANCELLED,
    ]
    | None
):
    """Check whether project-level MCP servers should be trusted.

    Both stdio and remote (http/sse) project entries require approval —
    remote entries from an attacker-controlled `.mcp.json` can SSRF or
    exfiltrate environment variables via `${VAR}` interpolation in their
    `headers`, so they are gated identically to stdio commands.

    When the project has no servers in project-level configs, returns
    `None` (no gate needed). When `--trust-project-mcp` was passed,
    returns `True`. Otherwise it shows an inline action selector for unresolved
    servers: allow once, remember selected servers, deny for this session, or
    always deny selected names across all projects. Remembered approvals
    are scoped to this project and each exact server definition. The remember
    picker starts with nothing selected; Esc or Ctrl+D in either picker aborts
    the launch, and no server loads without an explicit allow action.

    Servers already resolved by the user's scoped approvals, the
    `DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS` env allowlist, or the
    `disabled_project_servers` list are not prompted for (approved ones load when
    the project/fingerprint still matches; env-enabled ones load by name; disabled
    ones never load).
    `None` is returned when that leaves nothing to decide. If the user's own
    allow/deny policy cannot be read, returns `False` (fail closed) rather than
    prompting under an unknown deny list.

    Args:
        trust_flag: Whether `--trust-project-mcp` was passed.

    Returns:
        `True` to allow project servers, `False` to deny (including when the
            user's trust policy could not be read), `None` when there are no
            project servers whose fate this prompt decides, `INTERRUPTED` when
            the user presses Ctrl+C, or `CANCELLED` when the user presses Esc or
            Ctrl+D to abort the launch.
    """
    from deepagents_code.mcp_tools import (
        MCPConfigSources,
        ProjectServerSummary,
        discover_mcp_config_sources,
        extract_project_server_summaries,
        is_user_mcp_config_path,
        load_merged_mcp_configs_lenient,
        resolve_mcp_server_sources,
    )
    from deepagents_code.project_utils import ProjectContext

    debug_prompt = _debug_mcp_project_trust_enabled()

    try:
        project_context = ProjectContext.from_user_cwd(Path.cwd())
        config_sources = discover_mcp_config_sources(project_context=project_context)
    except OSError, RuntimeError:
        logger.debug(
            "Could not discover MCP configs for project trust check",
            exc_info=True,
        )
        return None

    project_configs = MCPConfigSources.from_sources(config_sources).project_paths
    if not project_configs and not debug_prompt:
        return None

    # Read the user's allow/deny policy before parsing project configs. Session
    # approval grants whole-config trust, so the prompt must be built from the
    # same server set the runtime would retain under that decision: explicitly
    # disabled entries are removed before they can invalidate a sibling.
    from deepagents_code.model_config import load_mcp_server_trust_lists

    trust_lists = load_mcp_server_trust_lists()

    # Resolve precedence before per-server validation, matching the runtime
    # loader. Otherwise one malformed lower-precedence definition can hide its
    # valid siblings from this prompt even when a higher-precedence config
    # replaces the malformed entry and runtime would activate those siblings.
    merged_config = load_merged_mcp_configs_lenient(
        project_configs, disabled_servers=trust_lists.disabled
    ) or {"mcpServers": {}}
    all_servers = extract_project_server_summaries(merged_config)
    raw_server_configs = merged_config.get("mcpServers", {})
    server_configs = raw_server_configs if isinstance(raw_server_configs, dict) else {}
    project_root = project_context.project_root or project_context.user_cwd

    if not all_servers and debug_prompt:
        all_servers = [
            ProjectServerSummary(
                "debug-project-mcp",
                "stdio",
                "uvx deepagents-debug-mcp --sample-project-server",
            )
        ]

    if not all_servers:
        return None

    if trust_flag:
        return True

    # Partition by the user's own allow/deny policy (read only from home config,
    # never the repo — the same boundary the loader enforces). Scoped approvals
    # load only while the project root and server fingerprint match; disabled
    # names never load. The prompt asks only about unresolved servers.
    from types import MappingProxyType

    from rich.console import Console as _Console
    from rich.markup import escape

    from deepagents_code.config import _preview_dotenv_environ, use_environment
    from deepagents_code.mcp_config import preview_env_interpolation

    # Fingerprints cover `${VAR}` values after interpolation, so check and save
    # approvals under the same project dotenv snapshot the server builds from
    # the same workspace path before activating MCP servers.
    mcp_environ = MappingProxyType(
        _preview_dotenv_environ(start_path=project_context.user_cwd)
    )

    prompt_console = _Console(stderr=True)
    prompt_servers: list[ProjectServerSummary] = []
    for summary_row in all_servers:
        name, _kind, _summary = summary_row
        # Disabled first: reject precedence (a name in both lists is disabled).
        if name in trust_lists.disabled:
            continue
        with use_environment(mcp_environ):
            enabled = trust_lists.is_enabled(
                name,
                project_root=project_root,
                server=server_configs.get(name, {}),
            )
        if enabled:
            continue
        prompt_servers.append(summary_row)

    if trust_lists.read_error is not None:
        # The user's allow/deny policy could not be read. Fail closed here too
        # (matching the loader, which forces the config untrusted) instead of
        # prompting and possibly persisting an allow-list entry under an unknown
        # deny list. Any env-enabled names still load — the loader re-applies the
        # lists downstream — but nothing is approved via this prompt.
        prompt_console.print(
            f"[yellow]Warning: {escape(trust_lists.read_error)}; treating "
            "project MCP servers as untrusted.[/yellow]",
            highlight=False,
            soft_wrap=True,
        )
        return False

    if not prompt_servers:
        return None

    prompt_console.print()
    prompt_console.print("[bold yellow]Approve project MCP servers:[/bold yellow]")
    server_sources = resolve_mcp_server_sources(project_configs)
    for name, kind, summary in prompt_servers:
        prompt_console.print(
            f'  [bold]"{escape(name)}"[/bold] ({escape(kind)}):  {escape(summary)}'
        )
        if "${" in summary:
            # Show what the `${VAR}` references resolve to under the same
            # snapshot the approval fingerprint binds, so the user approves the
            # effective command or endpoint rather than placeholder text.
            with use_environment(mcp_environ):
                effective = preview_env_interpolation(summary)
            if effective != summary:
                verb = "runs" if kind == "stdio" else "connects to"
                prompt_console.print(
                    f"    [dim]{verb}: {escape(effective)}[/dim]",
                    highlight=False,
                    soft_wrap=True,
                )
        source = server_sources.get(name)
        if source is not None:
            prompt_console.print(
                f"    [dim]from {escape(PATHS.display(source))}[/dim]",
                highlight=False,
                soft_wrap=True,
            )
    # Outside a git repository the project root falls back to the working
    # directory, so starting from home makes the user config a project
    # candidate too. Discovery keeps it at project scope on purpose; say why.
    # A profile configured inside a real repo collides the same way, but there
    # the project framing is accurate, so the note is limited to the fallback.
    if project_context.project_root is None and any(
        is_user_mcp_config_path(server_sources[name])
        for name, _kind, _summary in prompt_servers
        if name in server_sources
    ):
        prompt_console.print(
            "  [dim]This is your user MCP config. It is gated as a project "
            f"config because {escape(PATHS.display(project_root))} is not in a "
            "git repository; start inside a repository to load it without "
            "approval.[/dim]",
            highlight=False,
            soft_wrap=True,
        )
    prompt_console.print()

    server_count = len(prompt_servers)
    noun = "server" if server_count == 1 else "servers"
    action = _select_trust_action(
        prompt_console,
        deny_label="Deny for this session",
        always_deny_label="Always deny selected names — across all projects",
    )
    if action is _TrustPromptOutcome.INTERRUPTED:
        return _TrustPromptOutcome.INTERRUPTED
    if action is _TrustPromptOutcome.CANCELLED:
        return _TrustPromptOutcome.CANCELLED
    if action is _TrustAction.DENY:
        prompt_console.print(
            f"[dim]Denied {server_count} project MCP {noun}.[/dim]",
            highlight=False,
        )
        return False
    if action is _TrustAction.ALLOW_ONCE:
        prompt_console.print(
            f"[dim]Allowing {server_count} project MCP {noun} for this "
            "session; remembering 0.[/dim]",
            highlight=False,
        )
        return True

    from deepagents_code.model_config import add_enabled_project_mcp_servers

    deny = action is _TrustAction.ALWAYS_DENY
    names = _select_project_servers_to_persist(
        prompt_servers, prompt_console, deny=deny
    )
    if names is _TrustPromptOutcome.INTERRUPTED:
        return _TrustPromptOutcome.INTERRUPTED
    if names is _TrustPromptOutcome.CANCELLED:
        return _TrustPromptOutcome.CANCELLED
    if not names:
        prompt_console.print(
            f"[dim]No servers selected; denied {server_count} project MCP "
            f"{noun}.[/dim]",
            highlight=False,
        )
        return False

    if deny:
        from deepagents_code.model_config import add_disabled_project_mcp_servers

        saved = debug_prompt or add_disabled_project_mcp_servers(names)
        if not saved:
            prompt_console.print(
                "[yellow]Denied for this session, but the choice could not be "
                "remembered — you'll be asked again next time.[/yellow]",
                highlight=False,
            )
        prompt_console.print(
            f"[dim]Denied {server_count} project MCP {noun} for this session; "
            f"always denying {len(names) if saved else 0} selected names across "
            "all projects. To undo, edit mcp.disabled_project_servers in "
            "~/.deepagents/config.toml.[/dim]",
            highlight=False,
        )
        return False

    with use_environment(mcp_environ):
        saved = debug_prompt or add_enabled_project_mcp_servers(
            names,
            project_root=project_root,
            server_configs=server_configs,
        )
    remembered_count = len(names) if saved else 0
    if not saved:
        prompt_console.print(
            "[yellow]Approved for this session, but the choice could not be "
            "remembered — you'll be asked again next time.[/yellow]",
            highlight=False,
        )
    prompt_console.print(
        f"[dim]Allowing {server_count} project MCP {noun} for this session; "
        f"remembering {remembered_count} for this project.[/dim]",
        highlight=False,
    )
    return True


_PROJECT_HOOKS_REMEMBER_LABEL = "Always allow hooks in this project"


def _check_project_hooks_trust(
    *,
    trust_flag: bool = False,
) -> WorkspaceTrust | _TrustPromptOutcome:
    """Resolve interactive trust for project-scoped hook commands.

    Returns a policy rather than a Boolean so the decision keeps its scope: the
    grant applies to the launch workspace, and directories the session later
    moves into are re-resolved against the persisted trust store.

    Args:
        trust_flag: Whether the CLI explicitly trusted project hooks.

    Returns:
        The trust policy to run the session under, `INTERRUPTED` when the user
        presses Ctrl+C, or `CANCELLED` when the user presses Esc or Ctrl+D to
        abort startup.
    """
    from rich.console import Console

    from deepagents_code.hooks.trust import (
        WorkspaceTrust,
        is_project_hooks_trusted,
        project_hooks_path,
        trust_project_hooks,
    )
    from deepagents_code.project_utils import ProjectContext

    try:
        context = ProjectContext.from_user_cwd(Path.cwd())
        project_root = context.project_root or context.user_cwd
        config_path = project_hooks_path(project_root)
        if not config_path.is_file():
            return WorkspaceTrust.none()

        from deepagents_code.hooks.loading import user_hooks_path

        if config_path.resolve(strict=False) == user_hooks_path().resolve(strict=False):
            # Running from the user config's parent makes the user hooks path
            # look project-scoped. It needs no trust decision and must not be
            # granted project trust under the wrong provenance.
            return WorkspaceTrust.none()
    except OSError:
        logger.warning("Could not inspect project hooks configuration", exc_info=True)
        return WorkspaceTrust.none()

    granted = WorkspaceTrust.for_session(project_root, granted=True)
    if trust_flag or is_project_hooks_trusted(project_root):
        return granted

    from rich.markup import escape

    prompt_console = Console(stderr=True)
    prompt_console.print()
    prompt_console.print(
        "[bold yellow]Project hooks can run arbitrary shell commands on your "
        "machine.[/bold yellow]",
        highlight=False,
    )
    prompt_console.print(f"Hooks file: {escape(str(config_path))}", highlight=False)
    prompt_console.print(
        "Only trust projects you control. Allow once runs this file as it is "
        f'now; always allow trusts "{escape(str(project_root))}" for future '
        "sessions and future edits.",
        style="yellow",
        highlight=False,
    )
    action = _select_trust_action(
        prompt_console,
        remember_label=_PROJECT_HOOKS_REMEMBER_LABEL,
    )
    if action is _TrustPromptOutcome.INTERRUPTED:
        return action
    if action is _TrustPromptOutcome.CANCELLED:
        return action
    if action is _TrustAction.ALLOW_ONCE:
        prompt_console.print(
            "[dim]Allowing project hooks for this session.[/dim]",
            highlight=False,
        )
        return granted
    if action is _TrustAction.REMEMBER:
        if not trust_project_hooks(project_root):
            prompt_console.print(
                "[yellow]Project hook trust could not be remembered; "
                "allowing this session only.[/yellow]",
                highlight=False,
            )
        else:
            prompt_console.print(
                f'[dim]Hooks for "{escape(str(project_root))}" will run without '
                "asking from now on.[/dim]",
                highlight=False,
            )
        return granted
    prompt_console.print(
        "[dim]Project hooks skipped.[/dim]",
        highlight=False,
    )
    return WorkspaceTrust.none()


def _check_project_extensions_trust(
    *,
    trust_flag: bool = False,
) -> bool | _TrustPromptOutcome:
    """Resolve interactive trust for project-authored Python extensions.

    Args:
        trust_flag: Whether the CLI explicitly trusted project extensions.

    Returns:
        Whether project extensions may load, `INTERRUPTED` on Ctrl+C, or
            `CANCELLED` when startup is aborted.
    """
    from deepagents_code._env_vars import EXPERIMENTAL, is_env_truthy

    if not is_env_truthy(EXPERIMENTAL):
        return False
    from rich.console import Console

    from deepagents_code.extensions.discovery import project_extensions_dir
    from deepagents_code.extensions.settings import (
        TrustPolicy,
        load_extension_settings,
    )
    from deepagents_code.extensions.trust import (
        is_project_extensions_trusted,
        trust_project_extensions,
    )
    from deepagents_code.project_utils import ProjectContext

    settings = load_extension_settings()
    if not settings.enabled or settings.trust is TrustPolicy.NEVER:
        return False

    try:
        context = ProjectContext.from_user_cwd(Path.cwd())
        project_root = context.project_root or context.user_cwd
        extensions_dir = project_extensions_dir(project_root)
        if not extensions_dir.is_dir():
            return False
    except OSError:
        logger.warning("Could not inspect project extensions", exc_info=True)
        return False

    if (
        trust_flag
        or settings.trust is TrustPolicy.ALWAYS
        or is_project_extensions_trusted(project_root)
    ):
        return True

    from rich.markup import escape

    console = Console(stderr=True)
    console.print()
    console.print(
        "[bold yellow]Project extensions run arbitrary Python in this "
        "session.[/bold yellow]",
        highlight=False,
    )
    console.print(
        f"Extensions directory: {escape(str(extensions_dir))}", highlight=False
    )
    console.print(
        "Only trust projects you control. Allow once loads these files as they "
        f'are now; always allow trusts "{escape(str(project_root))}" for future '
        "sessions and future edits.",
        style="yellow",
        highlight=False,
    )
    action = _select_trust_action(
        console,
        remember_label="Always allow extensions in this project",
    )
    if action in {
        _TrustPromptOutcome.INTERRUPTED,
        _TrustPromptOutcome.CANCELLED,
    }:
        return action
    if action is _TrustAction.ALLOW_ONCE:
        console.print(
            "[dim]Allowing project extensions for this session.[/dim]",
            highlight=False,
        )
        return True
    if action is _TrustAction.REMEMBER:
        if not trust_project_extensions(project_root):
            console.print(
                "[yellow]Extension trust could not be remembered; allowing "
                "this session only.[/yellow]",
                highlight=False,
            )
        return True
    console.print("[dim]Project extensions skipped.[/dim]", highlight=False)
    return False


def _verify_interpreter_or_exit() -> None:
    """Run the interpreter pre-flight check; print and exit on failure.

    Called before spawning the langgraph dev server subprocess so a missing
    `langchain-quickjs` dependency surfaces a one-line, actionable hint instead
    of an opaque "Server process exited with code N" downstream. Gated on the
    resolved interpreter state (`_resolve_interpreter_enabled`), not the
    `--interpreter` flag alone, since the interpreter is now on by default.
    """
    from deepagents_code.extras_info import verify_interpreter_deps

    try:
        verify_interpreter_deps()
    except ImportError as exc:
        from rich.markup import escape

        from deepagents_code.config import console

        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        sys.exit(1)


def _config_provider_statuses() -> Mapping[int, ProviderStatus]:
    """Return shared provider health without resolving an option."""
    from deepagents_code.configuration.resolver import get_config_resolver

    return get_config_resolver().provider_statuses()


def _print_retry_config_warnings(warnings: list[str]) -> None:
    """Print `[retries]` diagnostics to stderr, before any branch can exit."""
    if not warnings:
        return
    from rich.console import Console as _Console
    from rich.text import Text as _Text

    stderr_console = _Console(stderr=True)
    for warning in warnings:
        stderr_console.print(
            _Text.assemble(("Warning:", "bold yellow"), " ", warning),
            soft_wrap=True,
            highlight=False,
        )


def _startup_model_provider(args: argparse.Namespace) -> str | None:
    """Return the provider this run will build, without importing langchain.

    Used only to scope startup diagnostics, so an unresolvable spec is not an
    error here: the launch path reports it with far better context.

    Returns:
        The effective provider name, or `None` when it cannot be resolved yet.
    """
    from deepagents_code.config import _get_default_model_spec, detect_provider
    from deepagents_code.model_config import ModelSpec

    try:
        spec = getattr(args, "model", None) or _get_default_model_spec()
    except Exception:  # noqa: BLE001  # diagnostics only; the launch path reports
        return None
    if not spec:
        return None
    parsed = ModelSpec.try_parse(spec)
    return parsed.provider if parsed else detect_provider(spec)


def _apply_managed_runtime_exceptions(args: argparse.Namespace) -> None:
    """Force managed values into `args` for consumers that bypass the resolver.

    These are exceptions to the rule that policy is read through the ranked
    chain: a handful of launch-orchestration values must reach `args` itself,
    because their downstream consumer reads the namespace rather than the
    resolver.

    Also the enforcement point for `ENFORCED_MANAGED_KEYS`: a managed value
    this process cannot actually enforce stops the launch via
    `managed_policy_violations` and `sys.exit(78)`, rather than starting with
    policy silently unapplied.

    Args:
        args: Parsed CLI arguments, mutated in place.

    Raises:
        AssertionError: If managed policy is unusable or the resolver has no
            managed provider, meaning the startup health gate did not run first.
    """
    from deepagents_code.configuration.resolver import MANAGED_RANK
    from deepagents_code.configuration.service import (
        get_managed_snapshot,
        managed_policy_violations,
        resolve_managed_option,
    )
    from deepagents_code.configuration.types import Found, Invalid, Unset

    snapshot = get_managed_snapshot()
    if MANAGED_RANK not in _config_provider_statuses():
        msg = "shared resolver has no managed provider"
        raise AssertionError(msg)
    if not snapshot.status.usable:
        # `_require_managed_config_or_exit` ran ~35 lines earlier in `cli_main`,
        # so this is unreachable. Assert it rather than inferring health from an
        # empty table: an unusable snapshot carries `{}`, so the `if not
        # managed_data: return` below would read "no policy to apply" and leave
        # every user flag in force — the exact fail-open this function prevents.
        # The ordering is a cross-module invariant with nothing else enforcing it.
        msg = (
            "managed policy is unusable when runtime policy is applied; the "
            f"startup gate must run first (health: {snapshot.status.health.value})"
        )
        raise AssertionError(msg)
    managed_data = snapshot.data
    if not managed_data:
        return

    managed_results: dict[str, object] = {}

    def managed_result(key: str) -> object:
        """Return the managed tier's typed provider result for `key`."""
        if key not in managed_results:
            resolved = resolve_managed_option(
                key,
                managed_data,
                status=snapshot.status,
            )
            managed_results[key] = (
                resolved.tier_health.get(MANAGED_RANK, Unset())
                if resolved is not None
                else Unset()
            )
        return managed_results[key]

    def declared(key: str) -> bool:
        """Return whether managed policy sets `key`, valid or not."""
        return isinstance(managed_result(key), (Found, Invalid))

    def managed_value(key: str) -> tuple[bool, object]:
        """Resolve one key against managed policy alone.

        Returns:
            Whether managed policy decided the value, and the value.
        """
        result = managed_result(key)
        return (True, result.value) if isinstance(result, Found) else (False, None)

    violations = managed_policy_violations(managed_data, status=snapshot.status)
    if violations:
        sys.stderr.write(
            "Error: managed config rejects "
            f"{', '.join(violations)}. "
            "Ask your administrator to correct the value.\n"
        )
        sys.stderr.flush()
        sys.exit(78)

    # `models.auto_classifier` is cleared rather than assigned: with the flag
    # unset, `build_server_config` falls through to
    # `resolve_auto_classifier_model_with_problem`, which resolves the managed
    # tier first. Assigning the managed spec onto the flag made the server name
    # a flag the user never passed, and `--auto-classifier-model` without
    # `--auto-approve` exits 2 in ACP mode — the same failure the
    # `startup.mode` block below avoids.
    if declared("models.auto_classifier") and hasattr(args, "auto_classifier_model"):
        args.auto_classifier_model = None

    model_found, model = managed_value("models.default")
    if model_found and hasattr(args, "model"):
        args.model = model

    if declared("interpreter.ptc") and hasattr(args, "interpreter_tools"):
        args.interpreter_tools = None

    _apply_managed_sandbox(args, managed_value("sandboxes.default"))


def _apply_managed_sandbox(
    args: argparse.Namespace, resolved: tuple[bool, object]
) -> None:
    """Pin the sandbox backend when the launch already uses a sandbox.

    `sandboxes.default` names the backend a bare `--sandbox` selects; omitting
    the flag runs unsandboxed. Assigning it unconditionally would force every
    launch into a sandbox, which the key does not mean, so a launch that asked
    for no sandbox is left alone. A bare `--sandbox` needs no assignment here
    either: `SandboxRegistry.load` reads merged managed config, so
    `registry.default` already carries the managed value.

    The value is checked against the registry first. `parse_args` validates
    `--sandbox`, but it runs before managed policy is applied, so an
    unavailable managed name would otherwise skip `is_available` and reach the
    sandbox factory instead of producing a curated error.

    A launch that bypasses a named managed backend prints a note. The key does
    not force containment, and an administrator who read it as if it did would
    otherwise see an unsandboxed launch with no diagnostic at all.
    """
    found, value = resolved
    # `--sandbox` defaults to the string `"none"`, so an omitted flag never
    # leaves `args.sandbox` as `None`. Both spellings mean "no sandbox" to
    # `_resolve_and_validate_sandbox`, and this must match it: checking only
    # `None` forces a sandbox onto a launch that asked for none.
    if not found:
        return
    if getattr(args, "sandbox", None) in {None, "none"}:
        # Policy named a backend and this launch is not using one. That is the
        # documented meaning of the key, but an administrator who set it
        # believing it forces containment would otherwise get an unsandboxed
        # launch, exit 0, and a green `dcode doctor` row.
        if isinstance(value, str) and value not in {"", "none"}:
            sys.stderr.write(
                f"Note: managed config sets [sandboxes].default to '{value}', "
                "which names the backend for a sandboxed launch. This launch "
                "asked for no sandbox, so it runs on the host. Pass --sandbox "
                "to use the managed backend.\n"
            )
            sys.stderr.flush()
        return
    if not isinstance(value, str) or not value:
        return
    if value != "none":
        from deepagents_code.integrations.sandbox_registry import SandboxRegistry

        registry = SandboxRegistry.load()
        if not registry.is_available(value):
            available = ", ".join(registry.available_providers())
            sys.stderr.write(
                f"Error: managed config sets [sandboxes].default to '{value}', "
                "which is not available on this machine.\n"
                f"Available providers: {available}.\n"
                "Ask your administrator to correct the value.\n"
            )
            sys.stderr.flush()
            sys.exit(78)
    args.sandbox = value


def _require_managed_config_or_exit() -> None:
    """Fail an agent launch when present managed policy cannot be enforced."""
    from deepagents_code.configuration.service import (
        ManagedConfigError,
        require_healthy_managed_config,
    )

    try:
        require_healthy_managed_config(refresh=True)
    except ManagedConfigError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        sys.stderr.flush()
        sys.exit(78)


def _skip_final_gc() -> None:
    """Exclude the current heap from the interpreter's final GC passes.

    A finished run leaves a large heap, and the full GC passes of interpreter
    shutdown walk all of it, which adds roughly 0.1s to 0.3s to every exit.
    Freezing moves the heap into the permanent generation, which those passes
    skip. `atexit` handlers, non-daemon thread joins and the standard stream
    flush still run.

    Call this last, and only after the event loop has shut down completely.
    The collector never examines the frozen objects again, so shutdown skips
    each finalizer that only a GC pass would run: a `__del__` may not run, and
    a coroutine that is still suspended may never reach its `finally` blocks.
    """
    import gc

    gc.freeze()


def _check_editable_deps(*, interactive: bool) -> bool:
    """Warn or offer an interactive refresh before starting a session.

    Args:
        interactive: Whether this launch is intended to open a chat UI.

    Returns:
        `False` if the user chose to abort; `True` if startup should continue.

    Raises:
        SystemExit: With code 130 if the user pressed Ctrl+C.
    """
    from deepagents_code import _dep_floor_check

    if not interactive or not _trust_picker_has_terminal():
        _dep_floor_check.warn_if_editable_deps_stale()
        return True

    outcome = _dep_floor_check.prompt_if_editable_deps_stale()
    if outcome is _TrustPromptOutcome.INTERRUPTED:
        raise SystemExit(130)
    if outcome is _TrustPromptOutcome.CANCELLED:
        from rich.console import Console

        Console(stderr=True).print(
            "[dim]Aborted; refresh the environment and relaunch.[/dim]",
            highlight=False,
        )
        return False
    return True


def cli_main() -> None:
    """Entry point for console script.

    Raises:
        SystemExit: On shutdown, with the session's exit code (0 on success,
            1 on error, 128+signum when a terminating signal unwound the
            process).
        KeyboardInterrupt: Re-raised out of the TUI teardown block so the
            outer handler can print the interruption notice and exit 130.
    """
    # Every command can print text the stdout encoding lacks, so this runs
    # before the first write, including the `--version` fast path below.
    _make_stdio_encoding_safe()

    # Fix for gRPC fork issue on macOS
    # https://github.com/grpc/grpc/issues/37642
    if sys.platform == "darwin":
        os.environ["GRPC_ENABLE_FORK_SUPPORT"] = "0"

    # Snapshot `TERM_PROGRAM` before settings bootstrap loads any `.env` file,
    # so the resume hint echoes the variable only when the launch environment
    # (inline prefix, terminal export, or shell alias) supplied it. The app
    # itself never sets `TERM_PROGRAM`, and the update re-exec inherits this
    # sentinel, so a set value here always marks an explicit launch value.
    if "TERM_PROGRAM" in os.environ and LAUNCH_TERM_PROGRAM not in os.environ:
        os.environ[LAUNCH_TERM_PROGRAM] = os.environ["TERM_PROGRAM"]

    # Note: LANGSMITH_PROJECT override is handled lazily by config.py's
    # _ensure_bootstrap() (triggered on first access of `settings`).
    # This ensures agent traces use DEEPAGENTS_CODE_LANGSMITH_PROJECT while
    # shell commands use the user's original LANGSMITH_PROJECT.

    # Fast path: print version without loading heavy dependencies
    if len(sys.argv) == 2 and sys.argv[1] in {"-v", "--version"}:  # noqa: PLR2004  # argv length check for fast-path
        print(build_version_text())  # noqa: T201  # Version output
        sys.exit(0)

    # Note shim/alias launches for the Debug Console only; never prints.
    from deepagents_code._invocation import log_nonstandard_invoked_name

    log_nonstandard_invoked_name()

    # ACP mode does not require Textual, so skip UI dependency checks when
    # the flag is present in raw argv.
    if "--acp" not in sys.argv[1:]:
        check_cli_dependencies()

    # The app-owned server runs in a detached session so terminal job-control
    # signals do not suspend or kill it. Replace terminating signals' immediate
    # default behavior with an exception so the app/server cleanup finally
    # blocks run when dcode's process group is stopped.
    _install_termination_signal_handlers()

    from deepagents_code._startup_gc import pause_startup_gc, resume_startup_gc

    try:
        # Startup allocates long-lived objects and almost no cyclic garbage, so
        # a collection before the first frame scans them and frees almost
        # nothing. The TUI resumes collection after that frame, and the
        # `finally` below resumes it on every other way out.
        pause_startup_gc()
        args = parse_args()
        if not _may_open_tui(args):
            # No first frame will end the pause, so end it here.
            resume_startup_gc()
        if getattr(args, "no_tracing", False):
            os.environ["DEEPAGENTS_CODE_LANGSMITH_TRACING"] = "false"
        _install_cli_provider(args)
        explicit_approval_flag = (
            "--yolo"
            if getattr(args, "yolo", False)
            else "--auto-approve"
            if getattr(args, "auto_approve", False)
            else None
        )
        allow_fs_tools = _parse_allow_fs_tools_flag(
            getattr(args, "allow_fs_tools", None)
        )

        if _show_bare_command_group_help(args):
            return

        # Keep self-contained commands that do not need global settings here, before
        # state migration and settings bootstrap. If a future command only reads
        # local files or delegates bootstrap to specific subcommands, dispatch it here
        # so lightweight diagnostic paths stay fast.
        # Use `getattr` because this fast-path block is for optional top-level
        # subcommands only. ACP/root-mode invocations may not define `command`,
        # and should fall through to the later handlers instead of raising here.
        command = getattr(args, "command", None)
        if command not in {None, "robin"}:
            _check_editable_deps(interactive=False)

        if command == "config":
            from deepagents_code.client.commands.config import run_config_command

            sys.exit(run_config_command(args))

        if command == "auth" and getattr(args, "auth_command", None) == "path":
            from deepagents_code.client.commands.auth import run_auth_command

            sys.exit(run_auth_command(args))

        if command == "doctor":
            from deepagents_code.doctor import run_doctor_command

            sys.exit(run_doctor_command(args))

        if command == "completion":
            from deepagents_code.completion import run_completion_command

            sys.exit(run_completion_command(args))

        # Every remaining command can read or act on managed policy, so none
        # may run while that policy is unenforceable. `config`, `doctor`, and
        # `auth path` returned above because they are the tools for diagnosing
        # a broken managed file. Gating them would leave an administrator no way
        # to see what is wrong. `help` and `completion` read no policy.
        if command != "help":
            _require_managed_config_or_exit()

        if command == "robin":
            if not _check_editable_deps(interactive=not args.sign_out):
                return

            from deepagents_code.config import defer_langsmith_secret_redaction

            # Robin runs and traces remotely; deferring keeps `robin_enabled()`
            # bootstrap from importing `langsmith` before the TUI opens.
            defer_langsmith_secret_redaction()

            from deepagents_code.client.commands.robin import run_robin_command

            sys.exit(
                run_robin_command(
                    args.backend,
                    thread=args.thread,
                    repo=args.repo,
                    sign_out=args.sign_out,
                    return_to=args.return_to,
                    return_with=args.return_with,
                )
            )

        if command == "tools":
            from deepagents_code.client.commands.tools import run_tools_command

            sys.exit(run_tools_command(args))

        if command == "install":
            from deepagents_code.client.commands.extras import run_install_command

            sys.exit(run_install_command(args))

        if command == "uninstall":
            from deepagents_code.client.commands.extras import run_uninstall_command

            sys.exit(run_uninstall_command(args))

        claude_session = None
        if (claude_id := getattr(args, "resume_claude", None)) is not None:
            claude_session = _select_claude_session(claude_id)
            if claude_session is None:
                return

        # Best-effort, idempotent migration. Placed after parse_args and the
        # bare-help fast path so --help / --version / `deepagents <group>`
        # exit before any I/O. Wrapped broadly so an unexpected non-OSError
        # (e.g., RuntimeError from `Path.home()` when $HOME is unset on a CI
        # runner) cannot crash startup — state migration has zero functional
        # value vs. failing-soft.
        try:
            from deepagents_code.state_migration import migrate_legacy_state

            migrate_legacy_state()
        except Exception:
            logger.warning(
                "Legacy state migration failed unexpectedly; continuing.",
                exc_info=True,
            )

        # Initialize credentials AFTER arg parsing and after the bare-help
        # fast path so neither argparse's `--help`/`-h` exit nor
        # `deepagents <group>` pays the credentials bootstrap cost. The explicit
        # accessor triggers `_ensure_bootstrap()` (dotenv loading), and
        # commands dispatched below — notably `auth status` — resolve
        # credentials from the environment expecting `.env` to be loaded.
        from deepagents_code.config import (
            _get_credentials,
            _is_editable_install,
            console,
            defer_langsmith_secret_redaction,
        )

        # A launch that can open the TUI installs the redacting LangSmith client
        # on a worker thread after first paint, not before it. Nothing in this
        # process traces before then: `create_model` installs it first if a
        # model is needed earlier. The agent runs in the server process, which
        # installs its own client.
        if (
            command is None
            and not getattr(args, "acp", False)
            and not args.non_interactive_message
        ):
            defer_langsmith_secret_redaction()

        _get_credentials()

        # Mark this install as in use before anything can migrate it, so a
        # concurrent launch's auto-update does not rebuild the environment out
        # from under this process. Editable installs never auto-update, so
        # nothing reads their registration.
        if not _is_editable_install():
            from deepagents_code._session_lock import hold_session_lock

            hold_session_lock()

        if command is None:
            # The health gate already ran above, for every command, so the
            # violation check inside cannot fire. Kept as defense in depth: it
            # is the only thing standing between a future entry point that
            # forgets the gate and a launch that silently ignores policy.
            _apply_managed_runtime_exceptions(args)

        if command == "auth":
            from deepagents_code.client.commands.auth import run_auth_command

            sys.exit(run_auth_command(args))

        from deepagents_code.config import parse_json_object_flag

        try:
            model_params = parse_json_object_flag(
                getattr(args, "model_params", None), "--model-params"
            )
        except ValueError as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            sys.exit(1)

        from deepagents_code.config import collect_retry_config_startup

        # Scoped to the provider this run will actually build: `create_model`
        # forces that provider's retry kwarg and forwards every other kwarg
        # untouched, so a registry-wide set would report an override that never
        # happens.
        retry_config_warnings, forced_retry_params = collect_retry_config_startup(
            _startup_model_provider(args),
            model_params if isinstance(model_params, dict) else None,
        )
        # Reported here rather than beside the TUI launch: every later branch
        # can exit first -- ACP does -- and `_read_retry_config` only logs into
        # the debug buffer, which the user never sees.
        _print_retry_config_warnings(retry_config_warnings)

        # dcode's model-node middleware owns the retry budget, so `create_model`
        # forces the provider's own retry kwarg to its disable value. A
        # `--model-params` retry count is therefore always overridden. Say so
        # here: the override is logged into the debug buffer, which the user
        # never sees, and a silently ignored explicit flag reads as a bug.
        if isinstance(model_params, dict):
            supplied = sorted(forced_retry_params & set(model_params))
            if supplied:
                from rich.console import Console as _Console
                from rich.text import Text as _Text

                # Assembled rather than markup: the remediation names the
                # `[retries]` table, which Rich would parse as a style tag and
                # drop -- deleting the fix the warning exists to deliver.
                _Console(stderr=True).print(
                    _Text.assemble(
                        ("Warning:", "bold yellow"),
                        f" --model-params {', '.join(supplied)} is ignored; "
                        "dcode owns the retry budget. Use --max-retries or "
                        "[retries].max_retries in config.toml instead.",
                    ),
                    soft_wrap=True,
                    highlight=False,
                )

        max_retries = getattr(args, "max_retries", None)

        # Resolved once here rather than per launch mode, so every mode below
        # receives the same already-resolved spec.
        resolved_summarization_model = _resolve_summarization_model(
            getattr(args, "summarization_model", None)
        )

        try:
            profile_override = parse_json_object_flag(
                getattr(args, "profile_override", None), "--profile-override"
            )
        except ValueError as e:
            console.print(f"[bold red]Error:[/bold red] {e}")
            sys.exit(1)

        if getattr(args, "acp", False):
            # Raw flags are not authoritative here: an explicit `--yolo` or
            # `--auto-approve` outranks the lower tiers, but managed
            # `startup.mode` still revokes them, so every approval decision in
            # this branch reads the resolved mode rather than `args`.
            from deepagents_code.approval_mode import ApprovalMode

            approval_mode = _resolve_approval_mode(args)
            if approval_mode is ApprovalMode.YOLO:
                from deepagents_code.approval_mode import has_yolo_acknowledgement

                if not has_yolo_acknowledgement():
                    sys.stderr.write(
                        "Error: acknowledge YOLO in the interactive TUI before "
                        "using it in ACP mode.\n"
                    )
                    sys.exit(2)
            # Only Auto installs `AutoModeHITLMiddleware`, the sole consumer of
            # the classifier model: `_run_acp_cli_async` receives
            # `auto=approval_mode is ApprovalMode.AUTO`, and `create_cli_agent`
            # skips the middleware when `auto_mode_enabled` is false. Accepting
            # the flag in YOLO would launch with the model silently unused.
            if getattr(args, "auto_classifier_model", None) is not None and (
                approval_mode is not ApprovalMode.AUTO
            ):
                sys.stderr.write(
                    "Error: --auto-classifier-model requires Auto "
                    "mode in ACP mode (--auto-approve or "
                    '[startup].mode = "auto").\n'
                )
                sys.exit(2)
            assistant_id = _resolve_agent_arg(args)
            try:
                from acp import run_agent as run_acp_agent
                from deepagents_acp.server import AgentServerACP
            except ImportError as exc:
                from deepagents_code.update_check import upgrade_command

                msg = (
                    f"ACP dependencies not available: {exc}\n"
                    "This usually means an incompatible deepagents-acp or "
                    "agent-client-protocol version is installed. "
                    f"Upgrade with: {upgrade_command()}\n"
                )
                sys.stderr.write(msg)
                sys.stderr.flush()
                sys.exit(1)

            if getattr(args, "no_mcp", False) and getattr(args, "mcp_config", None):
                msg = (
                    "Error: --no-mcp and --mcp-config are mutually exclusive."
                    " Use one or the other.\n"
                    "  dcode --mcp-config path/to/config.json\n"
                    "  dcode --no-mcp\n"
                )
                sys.stderr.write(msg)
                sys.stderr.flush()
                sys.exit(2)

            exit_code = asyncio.run(
                _run_acp_cli_async(
                    assistant_id=assistant_id,
                    run_acp_agent=run_acp_agent,
                    agent_server_cls=AgentServerACP,
                    model_name=getattr(args, "model", None),
                    model_params=model_params,
                    summarization_model=resolved_summarization_model,
                    cli_max_retries=max_retries,
                    profile_override=profile_override,
                    mcp_config_path=getattr(args, "mcp_config", None),
                    no_mcp=getattr(args, "no_mcp", False),
                    trust_project_mcp=getattr(args, "trust_project_mcp", False),
                    allow_fs_tools=allow_fs_tools,
                    recursion_limit=_resolved_recursion_limit(args),
                    auto=approval_mode is ApprovalMode.AUTO,
                    yolo=approval_mode is ApprovalMode.YOLO,
                    auto_classifier_model=getattr(args, "auto_classifier_model", None),
                )
            )
            sys.exit(exit_code)

        # Only a session takes piped stdin as its prompt. Everything else leaves
        # it alone, so a pipe that stays open cannot stall a subcommand and a
        # subcommand's own prompt reads the piped answer.
        if _is_session_launch(args):
            apply_stdin_pipe(args)
        if args.non_interactive_message:
            # Piped stdin turned this launch headless. It gets no prewarm
            # thread, so install the redacting client now, as bootstrap would.
            from deepagents_code.config import ensure_langsmith_secret_redaction

            ensure_langsmith_secret_redaction()
            # It also gets no first frame to end the collector pause.
            resume_startup_gc()

        # Wait for `apply_stdin_pipe` to settle headless mode. Some piped
        # launches (e.g. `cat x | dcode -m ...`) still open the TUI but cannot
        # answer the picker, so `_check_editable_deps` warns instead.
        # Subcommands were checked earlier; ACP exits above.
        if command is None and not _check_editable_deps(
            interactive=not args.non_interactive_message
        ):
            return

        # Checked *before* the approval-flag warning below, so a run that
        # exits here does not first print a warning about `--auto-approve`
        # being ignored — the exit is the outcome, and the warning would only
        # add noise. Both flags are final by now: `args.sandbox` comes from
        # `parse_args` and `apply_stdin_pipe` has settled
        # `non_interactive_message`.
        #
        # Auto approval mode (and therefore its classifier) requires the
        # interactive TUI *and* no sandbox — `agent.create_cli_agent` disables
        # Auto for either. Accepting the flag in those runs would silently do
        # nothing to a setting that governs action authorization.
        if getattr(args, "auto_classifier_model", None) is not None and (
            args.non_interactive_message or args.sandbox not in {"none", None}
        ):
            from rich.console import Console as _Console

            unavailable_because = (
                "a sandbox is in use"
                if not args.non_interactive_message
                else "it runs headlessly"
            )
            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --auto-classifier-model is only "
                "supported in the interactive TUI, where Auto approval mode "
                f"runs; {unavailable_because}.\n"
                "  dcode --auto-classifier-model anthropic:claude-haiku-4-5"
            )
            sys.exit(2)

        # Warned here, before any session output could bury the message:
        # `apply_stdin_pipe` has finalized `non_interactive_message` (the same
        # predicate that selects the headless branch below), so this fires on
        # both the `-n` and piped-stdin paths while leaving interactive
        # launches untouched. `explicit_approval_flag` was captured at parse
        # time, so only a flag the user actually typed warns.
        #
        # The two assignments below no longer drive anything. Headless never
        # consults an approval mode -- `run_non_interactive` takes no
        # auto/yolo parameters -- and `CliProvider` snapshotted `vars(args)`
        # at `_install_cli_provider`, so mutating the namespace cannot change
        # what the resolver reports. They are kept as a belt-and-braces guard
        # for any future consumer that reads `args` directly; the warning
        # above, not this clearing, is what the user sees.
        if explicit_approval_flag is not None and args.non_interactive_message:
            from rich.console import Console as _Console

            # `soft_wrap` keeps the message on one line. Rich otherwise hard
            # wraps at width 80 off a TTY, and the break moves with the flag
            # name — leaving no substring a CI job can grep for both spellings.
            # With the pre-existing `sys.exit(2)` gone, this text is the only
            # signal that the requested mode was dropped. Deliberately not also
            # logged: the always-on buffer handler installed on the package
            # logger in `__init__` swallows a `logger.warning` entirely, so a
            # log call would add nothing a user could see.
            _Console(stderr=True).print(
                f"[bold yellow]Warning:[/bold yellow] {explicit_approval_flag} has "
                "no effect in headless mode; ignoring it. Shell access is "
                "governed by --shell-allow-list, and MCP routing is fail-closed.",
                soft_wrap=True,
            )
            args.auto_approve = False
            args.yolo = False

        if getattr(args, "no_mcp", False) and getattr(args, "mcp_config", None):
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --no-mcp and --mcp-config "
                "are mutually exclusive. Use one or the other.\n"
                "  dcode --mcp-config path/to/config.json\n"
                "  dcode --no-mcp"
            )
            sys.exit(2)

        if (
            getattr(args, "initial_skill", None)
            and not args.non_interactive_message
            and (args.quiet or args.no_stream)
        ):
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --skill requires "
                "--non-interactive (-n) when combined with --quiet or "
                "--no-stream.\n"
                "  dcode --skill code-review -m 'review this patch'\n"
                "  dcode --skill code-review -n 'review this patch'"
            )
            sys.exit(2)

        max_turns_set = getattr(args, "max_turns", None) is not None
        if max_turns_set and not args.non_interactive_message:
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --max-turns requires "
                "--non-interactive (-n) or piped stdin\n"
                "  dcode -n 'refactor auth module' --max-turns 5"
            )
            sys.exit(2)

        timeout_set = getattr(args, "timeout", None) is not None
        if timeout_set and not args.non_interactive_message:
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --timeout requires "
                "--non-interactive (-n) or piped stdin\n"
                "  dcode -n 'run the test suite' --timeout 120"
            )
            sys.exit(2)

        # `--goal` conflicts with every rubric flag, not just `--rubric`.
        # `--rubric-model`/`--rubric-max-iterations` also require `-n` (see the
        # non-interactive guard below), so without this check `--goal
        # --rubric-model X` would slip past here and hit a contradictory "add
        # -n" error — and adding `-n` then trips the interactive-only `--goal`
        # guard. Reject the combination up front instead.
        if getattr(args, "goal", None) is not None and any(
            getattr(args, attr, None) is not None
            for attr in ("rubric", "rubric_model", "rubric_max_iterations")
        ):
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --goal is mutually exclusive with "
                "--rubric/--rubric-model/--rubric-max-iterations. Use --goal to "
                "generate criteria interactively, or --rubric (with -n) to "
                "provide them directly."
            )
            sys.exit(2)

        goal_text = getattr(args, "goal", None)
        if goal_text is not None and not goal_text.strip():
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --goal must not be empty."
            )
            sys.exit(2)
        if goal_text is not None and args.non_interactive_message:
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --goal is only supported in "
                "interactive mode for now.\n"
                "  dcode --goal 'add OAuth refresh handling'"
            )
            sys.exit(2)
        if goal_text is not None and (
            getattr(args, "initial_prompt", None) is not None
            or getattr(args, "initial_skill", None)
        ):
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --goal cannot be combined with "
                "-m/--message or --skill.\n"
                "  dcode --goal 'add OAuth refresh handling'"
            )
            sys.exit(2)

        non_interactive_rubric_set = any(
            getattr(args, attr, None) is not None
            for attr in (
                "rubric",
                "rubric_model",
                "rubric_max_iterations",
            )
        )
        if non_interactive_rubric_set and not args.non_interactive_message:
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --rubric/--rubric-model/"
                "--rubric-max-iterations require "
                "--non-interactive (-n) or piped stdin\n"
                "  dcode -n 'implement X' --rubric 'tests pass'"
            )
            sys.exit(2)

        resume_thread = getattr(args, "resume_thread", None)
        if resume_thread == "__MOST_RECENT__" and args.non_interactive_message:
            from rich.console import Console as _Console

            from deepagents_code._invocation import invoked_name

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] -r needs a thread ID with "
                "--non-interactive (-n) or piped stdin\n"
                f"  {invoked_name()} -r <ID> -n 'continue the refactor'"
            )
            sys.exit(2)
        if (resume_thread is not None or claude_session is not None) and getattr(
            args, "rubric", None
        ) is not None:
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --rubric cannot be combined with "
                "a resume flag in non-interactive mode yet. Resume without --rubric."
            )
            sys.exit(2)

        if (args.quiet or args.no_stream) and not args.non_interactive_message:
            # Print to stderr (not the module-level stdout console) and exit
            # with code 2 to match the POSIX convention for usage errors, as
            # argparse's parser.error() would.
            from rich.console import Console as _Console

            flags = []
            if args.quiet:
                flags.append("--quiet")
            if args.no_stream:
                flags.append("--no-stream")
            flag = " and ".join(flags)
            _Console(stderr=True).print(
                f"[bold red]Error:[/bold red] {flag} requires "
                "--non-interactive (-n) or piped stdin\n"
                "  dcode -n 'summarize README.md' --quiet"
            )
            sys.exit(2)

        if args.prerelease and not (args.update or args.command == "update"):
            from rich.console import Console as _Console

            _Console(stderr=True).print(
                "[bold red]Error:[/bold red] --prerelease requires --update "
                "or the update subcommand"
            )
            sys.exit(2)

        if claude_session is not None:
            args.resume_thread = _seed_claude_resume(args, claude_session)

        # Handle --update flag or `update` subcommand (headless, no session)
        if args.update or args.command == "update":
            try:
                from rich.markup import escape

                from deepagents_code._env_vars import DEBUG_UPDATE
                from deepagents_code._version import __version__ as cli_version
                from deepagents_code.config import (
                    _get_vcs_install_source,
                    _is_editable_install,
                )
                from deepagents_code.update_check import (
                    _PRERELEASE_UNSUPPORTED_MESSAGE,
                    create_update_log_file,
                    format_age_suffix,
                    format_installed_age_suffix,
                    format_log_follow_command,
                    format_release_age_parenthetical,
                    get_cached_update_available,
                    is_update_available,
                    perform_upgrade,
                    prerelease_upgrade_supported,
                    release_requires_prereleases,
                    update_install_lock,
                    upgrade_command,
                    vcs_install_update_message,
                )

                if _is_editable_install():
                    age_suffix = format_age_suffix(cli_version)
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] "
                        "Updates are not available for editable installs. "
                        f"Currently on v{cli_version}{age_suffix}."
                    )
                    sys.exit(0)

                vcs_source = _get_vcs_install_source()
                if vcs_source is not None:
                    age_suffix = format_age_suffix(cli_version)
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] "
                        f"{escape(vcs_install_update_message(vcs_source))}\n"
                        f"Currently on v{cli_version}{age_suffix}.",
                        highlight=False,
                    )
                    sys.exit(0)

                include_prereleases = True if args.prerelease else None

                # Refuse pre-release upgrades the install method can't honor
                # before promising an upgrade or hitting PyPI.
                if args.prerelease:
                    supported, reason = prerelease_upgrade_supported()
                    if not supported:
                        console.print(
                            "[bold red]Error:[/bold red] "
                            f"{reason or _PRERELEASE_UNSUPPORTED_MESSAGE}"
                        )
                        sys.exit(1)

                available, latest = (
                    get_cached_update_available()
                    if include_prereleases is None
                    else (False, None)
                )
                if not available:
                    console.print("Checking for updates...", style="dim")
                    available, latest = is_update_available(
                        bypass_cache=True,
                        include_prereleases=include_prereleases,
                    )
                if latest is None:
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] Could not "
                        "determine the latest version. Check your network "
                        "and try again."
                    )
                    sys.exit(1)
                if not available:
                    age_suffix = format_age_suffix(cli_version)
                    console.print(
                        f"Already on the latest version (v{cli_version}{age_suffix})."
                    )
                    sys.exit(0)

                upgrade_include_prereleases = include_prereleases
                pin_upgrade_version: str | None = None
                if include_prereleases is None and release_requires_prereleases(latest):
                    upgrade_include_prereleases = True
                    pin_upgrade_version = latest
                if upgrade_include_prereleases is True:
                    supported, reason = prerelease_upgrade_supported()
                    if not supported:
                        console.print(
                            "[bold red]Error:[/bold red] "
                            f"{reason or _PRERELEASE_UNSUPPORTED_MESSAGE}"
                        )
                        sys.exit(1)

                # The install mutates the shared tool environment, so an
                # explicit headless update must use the same cross-process
                # guard as startup and in-session updates.
                with update_install_lock() as holding_update_lock:
                    if not holding_update_lock:
                        console.print(
                            "Another dcode session is currently updating. "
                            "Try again after it finishes.",
                            style="dim",
                        )
                        sys.exit(1)
                    release_age = format_release_age_parenthetical(latest)
                    installed_age = format_installed_age_suffix(cli_version)
                    console.print(
                        f"Update available: v{latest}{release_age}. "
                        f"Currently installed: {cli_version}{installed_age}. "
                        "Upgrading..."
                    )
                    if os.environ.get(DEBUG_UPDATE):
                        console.print(
                            "Skipped update install (debug mode).", style="dim"
                        )
                        sys.exit(0)
                    log_path = create_update_log_file()
                    if log_path is not None:
                        console.print(
                            f"Update log: {format_log_follow_command(log_path)}",
                            style="dim",
                            highlight=False,
                            markup=False,
                        )
                    notices: list[str] = []
                    deferred: list[bool] = []

                    def show_notice(message: str) -> None:
                        notices.append(message)
                        # A notice can name a command to paste, so keep it on
                        # one line.
                        console.print(
                            message, markup=False, highlight=False, soft_wrap=True
                        )

                    success, output, _installed = asyncio.run(
                        perform_upgrade(
                            on_notice=show_notice,
                            log_path=log_path,
                            include_prereleases=include_prereleases,
                            target_version=latest,
                            on_migration_deferred=lambda: deferred.append(True),
                        )
                    )
                if success:
                    console.print(f"[green]Updated to v{latest}.[/green]")
                elif deferred:
                    # Windows: the notice names the command to run outside
                    # dcode, and nothing ran, so there is no log to show.
                    sys.exit(1)
                elif notices:
                    # The notice carries its own recovery steps; a generic
                    # command here would contradict them.
                    log_line = f"\nLog: {escape(str(log_path))}" if log_path else ""
                    console.print(
                        "[bold red]Update failed; see the message above."
                        f"[/bold red]{log_line}"
                    )
                    sys.exit(1)
                else:
                    cmd = upgrade_command(
                        include_prereleases=upgrade_include_prereleases,
                        version=pin_upgrade_version,
                    )
                    detail = f": {escape(output[:200])}" if output else ""
                    console.print(
                        f"[bold red]Auto-update failed{detail}[/bold red]\n"
                        f"Run manually: [cyan]{cmd}[/cyan]"
                    )
                    sys.exit(1)
                sys.exit(0)
            except Exception:
                logger.warning("--update failed", exc_info=True)
                # Preserve the user's pre-release intent in the manual fallback:
                # a `--prerelease` request that crashes unexpectedly must not
                # suggest a stable-only command, which would silently downgrade
                # the channel. Both are module-level string constants, so this
                # import can't fail inside the last-resort handler.
                from deepagents_code.update_check import (
                    _UV_PRERELEASE_UPGRADE_COMMAND,
                    FALLBACK_UPGRADE_COMMAND,
                )

                manual_cmd = (
                    _UV_PRERELEASE_UPGRADE_COMMAND
                    if args.prerelease
                    else FALLBACK_UPGRADE_COMMAND
                )
                console.print(
                    "[bold red]Error:[/bold red] Update failed.\n"
                    f"Run manually: [cyan]{manual_cmd}[/cyan]"
                )
                sys.exit(1)

        if args.uninstall is not None:
            from deepagents_code.client.commands.extras import run_uninstall_request

            sys.exit(run_uninstall_request(name=args.uninstall))

        if args.package and not args.install:
            console.print(
                "[bold red]Error:[/bold red] --package requires "
                "`dcode install <package> --package` "
                "(or the `--install <package>` alias).",
            )
            sys.exit(2)

        # Handle --install <name> [--package] flag (headless, no session).
        # Alias for `dcode install`. Always exits.
        if args.install:
            from deepagents_code.client.commands.extras import run_install_request

            sys.exit(
                run_install_request(
                    name=args.install,
                    package=bool(args.package),
                    yes=bool(args.yes),
                )
            )

        # Handle --auto-update flag (headless toggle: reads current state
        # and inverts it, no session)
        if args.auto_update:
            try:
                from rich.markup import escape

                from deepagents_code.config import (
                    _get_vcs_install_source,
                    _is_editable_install,
                )
                from deepagents_code.update_check import (
                    is_auto_update_enabled,
                    set_auto_update,
                    vcs_install_auto_update_message,
                )

                if _is_editable_install():
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] "
                        "Auto-updates are not available for editable installs."
                    )
                    sys.exit(1)

                vcs_source = _get_vcs_install_source()
                if vcs_source is not None:
                    console.print(
                        "[bold yellow]Warning:[/bold yellow] "
                        f"{escape(vcs_install_auto_update_message(vcs_source))}",
                        highlight=False,
                    )
                    sys.exit(1)

                currently_enabled = is_auto_update_enabled()
                new_state = not currently_enabled
                set_auto_update(new_state)
                effective_state = is_auto_update_enabled()
                if effective_state != new_state:
                    from deepagents_code._env_vars import AUTO_UPDATE
                    from deepagents_code.configuration.service import (
                        managed_config_status,
                    )
                    from deepagents_code.update_check import _managed_update_value

                    # Managed config is only one of the layers that outrank the
                    # saved preference. Naming it for an env-var override would
                    # send the user to an administrator who set no policy. A
                    # managed file that cannot be parsed also forces the setting
                    # off, so name the parse failure rather than blaming policy
                    # the administrator may never have written.
                    managed_decides, _ = _managed_update_value("auto_update")
                    if managed_decides and not managed_config_status().usable:
                        blame = "a managed config file that could not be read"
                    elif managed_decides:
                        blame = "managed config"
                    elif os.environ.get(AUTO_UPDATE) is not None:
                        blame = AUTO_UPDATE
                    else:
                        blame = "a higher-precedence config source"
                    effective_label = "enabled" if effective_state else "disabled"
                    console.print(
                        "Preference saved, but auto-updates remain "
                        f"{effective_label} due to {blame}."
                    )
                else:
                    label = "enabled" if new_state else "disabled"
                    console.print(f"Auto-updates {label}.")
            except OSError:
                logger.warning("--auto-update failed: filesystem error", exc_info=True)
                console.print(
                    "[bold red]Error:[/bold red] Failed to toggle auto-updates. "
                    + _profile_permission_hint()
                )
                sys.exit(1)
            except Exception:
                logger.warning("--auto-update failed", exc_info=True)
                console.print(
                    "[bold red]Error:[/bold red] Failed to toggle auto-updates."
                )
                sys.exit(1)
            sys.exit(0)

        # Handle --default-model / --clear-default-model (headless, no session)
        if args.clear_default_model:
            from deepagents_code.model_config import clear_default_model

            if clear_default_model():
                console.print("Default model cleared.")
            else:
                console.print(
                    "[bold red]Error:[/bold red] Could not clear default model. "
                    + _profile_permission_hint()
                )
                sys.exit(1)
            sys.exit(0)

        if args.default_model is not None:
            from deepagents_code.model_config import (
                ModelConfig,
                save_default_model,
            )

            if args.default_model == "__SHOW__":
                config = ModelConfig.load()
                if config.default_model:
                    console.print(f"Default model: {config.default_model}")
                    # Reporting a stored value the next launch will skip is
                    # worse than reporting nothing, so say so here.
                    if not config.is_model_allowed(config.default_model):
                        console.print(
                            "[bold yellow]Warning:[/bold yellow] this value is "
                            "outside models.allowed and will be ignored."
                        )
                else:
                    console.print("No default model set.")
                sys.exit(0)

            model_spec = args.default_model
            # Auto-detect provider for bare model names
            from deepagents_code.config import detect_provider
            from deepagents_code.model_config import ModelSpec

            parsed = ModelSpec.try_parse(model_spec)
            if not parsed:
                provider = detect_provider(model_spec)
                if provider:
                    model_spec = f"{provider}:{model_spec}"

            from deepagents_code.model_config import ModelNotAllowedError

            try:
                saved = save_default_model(model_spec)
            except ModelNotAllowedError as exc:
                # A policy refusal is not an I/O problem; sending the user to
                # check directory permissions would be actively misleading.
                console.print(f"[bold red]Error:[/bold red] {exc}")
                sys.exit(1)
            if saved:
                console.print(f"Default model set to {model_spec}")
            else:
                console.print(
                    "[bold red]Error:[/bold red] Could not save default model. "
                    + _profile_permission_hint()
                )
                sys.exit(1)
            sys.exit(0)

        output_format = getattr(args, "output_format", "text")

        if args.command == "help":
            from deepagents_code.ui import show_help

            show_help()
        elif args.command == "agents":
            from deepagents_code.agent import list_agents, reset_agent
            from deepagents_code.ui import show_agents_help

            # "ls" is an argparse alias for "list"
            if args.agents_command in {"list", "ls"}:
                list_agents(output_format=output_format)
            elif args.agents_command == "reset":
                reset_agent(
                    args.agent,
                    args.source_agent,
                    dry_run=args.dry_run,
                    output_format=output_format,
                )
            else:
                show_agents_help()
        elif args.command == "skills":
            from deepagents_code.skills import execute_skills_command

            execute_skills_command(args)
        elif args.command in {"plugin", "plugins"}:
            from deepagents_code.plugins.commands_cli import execute_plugin_command

            execute_plugin_command(args)
        elif args.command == "mcp":
            from deepagents_code.client.commands.mcp import (
                run_mcp_config,
                run_mcp_login,
                run_mcp_login_list,
            )
            from deepagents_code.ui import show_mcp_help

            if args.mcp_command == "login":
                config_path = args.config_path or args.mcp_config
                if config_path and not args.config_path:
                    print(  # noqa: T201
                        f"Using --mcp-config from top-level: {config_path}",
                        file=sys.stderr,
                    )
                command = (
                    run_mcp_login(
                        server=args.server,
                        config_path=config_path,
                    )
                    if args.server is not None
                    else run_mcp_login_list(config_path=config_path)
                )
                sys.exit(asyncio.run(command))
            if args.mcp_command == "config":
                sys.exit(run_mcp_config())
            show_mcp_help()
        elif args.command == "threads":
            from deepagents_code.sessions import (
                delete_thread_command,
                list_threads_command,
            )
            from deepagents_code.ui import show_threads_help

            # "ls" is an argparse alias for "list" — argparse stores the
            # alias as-is in the namespace, so we must match both values.
            if args.threads_command in {"list", "ls"}:
                raw_cwd = getattr(args, "cwd", None)
                cwd_filter = _normalize_cwd_filter(raw_cwd)
                sort_by, relative = _resolve_thread_list_display_options(args)
                # Warn (but still query) when the user passed an explicit
                # `--cwd <path>` that does not exist on disk — otherwise a
                # typo would silently return "No threads found" with no hint.
                # Skip the check for the bare-flag (empty string) form, where
                # the path was generated from `Path.cwd()` and is known to
                # exist.
                if (
                    raw_cwd not in {None, ""}
                    and cwd_filter is not None
                    and not Path(cwd_filter).exists()
                ):
                    print(  # noqa: T201
                        f"Warning: --cwd path {cwd_filter!r} does not exist; "
                        "filtering by stored metadata anyway.",
                        file=sys.stderr,
                    )
                asyncio.run(
                    list_threads_command(
                        agent_name=getattr(args, "agent", None),
                        limit=getattr(args, "limit", None),
                        sort_by=sort_by,
                        branch=getattr(args, "branch", None),
                        cwd=cwd_filter,
                        verbose=getattr(args, "verbose", False),
                        relative=relative,
                        output_format=output_format,
                    )
                )
            elif args.threads_command == "delete":
                asyncio.run(
                    delete_thread_command(
                        args.thread_id,
                        dry_run=args.dry_run,
                        output_format=output_format,
                    )
                )
            else:
                # No subcommand provided, show threads help screen
                show_threads_help()
        elif args.non_interactive_message:
            from deepagents_code.config import _get_default_model_spec
            from deepagents_code.model_config import ModelConfigError

            try:
                if args.resume_thread is None:
                    args.model = (
                        getattr(args, "model", None) or _get_default_model_spec()
                    )
            except ModelConfigError as exc:
                console.print(str(exc), style="bold red", markup=False)
                sys.exit(1)
            _print_configured_profile_notice()
            # Resolve recent-agent fallback only for actual session launches.
            assistant_id = _resolve_agent_arg(args)
            # Check for optional tools before running agent (stderr so
            # --quiet piped output stays clean)
            try:
                from rich.console import Console as _Console
            except ImportError:
                logger.warning(
                    "Could not import rich.console; skipping tool warnings",
                    exc_info=True,
                )
            else:
                warn_console = None
                try:
                    warn_console = _Console(stderr=True)
                    missing_tools = check_optional_tools()
                    if _should_ensure_managed_ripgrep():
                        missing_tools = _auto_install_ripgrep_cli(
                            warn_console, missing_tools
                        )
                    for tool in missing_tools:
                        warn_console.print(
                            f"[yellow]Warning:[/yellow] {format_tool_warning_cli(tool)}"
                        )
                except Exception:
                    logger.warning(
                        "Optional-tools check failed unexpectedly", exc_info=True
                    )
                    # A swallowed failure here must not be fully silent: surface
                    # one stderr line so a degraded grep is at least signposted.
                    if warn_console is not None:
                        with contextlib.suppress(Exception):
                            warn_console.print(
                                "[dim]Tool availability check skipped — see logs.[/dim]"
                            )
            # Validate sandbox provider deps before spawning server subprocess
            if args.sandbox and args.sandbox != "none":
                from deepagents_code.integrations.sandbox_factory import (
                    verify_sandbox_deps,
                )

                try:
                    verify_sandbox_deps(args.sandbox)
                except ImportError as exc:
                    from rich.markup import escape

                    console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
                    sys.exit(1)

            enable_interpreter = _resolve_interpreter_enabled(args)
            if enable_interpreter:
                _verify_interpreter_or_exit()

            # Non-interactive mode - execute single task and exit
            from deepagents_code.client.non_interactive import run_non_interactive

            interpreter_ptc = _parse_interpreter_tools_flag(
                getattr(args, "interpreter_tools", None)
            )
            _warn_if_interpreter_tools_without_interpreter(
                args, enable_interpreter=enable_interpreter
            )
            _warn_if_interpreter_disabled_by_sandbox(args)

            try:
                rubric_text = _resolve_rubric_text(getattr(args, "rubric", None))
            except ValueError as exc:
                from rich.console import Console as _Console

                _Console(stderr=True).print(f"[bold red]Error:[/bold red] {exc}")
                sys.exit(2)

            timeout = getattr(args, "timeout", None)
            program_status = _start_headless_program_status()
            exit_code: int | None = None
            failure = ""
            interrupted = False
            try:
                exit_code = asyncio.run(
                    asyncio.wait_for(
                        run_non_interactive(
                            message=args.non_interactive_message,
                            assistant_id=assistant_id,
                            model_name=getattr(args, "model", None),
                            model_params=model_params,
                            summarization_model=resolved_summarization_model,
                            cli_max_retries=max_retries,
                            profile_override=profile_override,
                            sandbox_type=args.sandbox,
                            sandbox_id=args.sandbox_id,
                            sandbox_snapshot_name=args.sandbox_snapshot_name,
                            sandbox_setup=getattr(args, "sandbox_setup", None),
                            initial_skill=getattr(args, "initial_skill", None),
                            startup_cmd=getattr(args, "startup_cmd", None),
                            quiet=args.quiet,
                            stream=not args.no_stream,
                            show_reasoning=_resolve_headless_show_reasoning(),
                            mcp_config_path=getattr(args, "mcp_config", None),
                            no_mcp=getattr(args, "no_mcp", False),
                            trust_project_mcp=getattr(args, "trust_project_mcp", False),
                            trust_project_hooks=getattr(
                                args, "trust_project_hooks", False
                            ),
                            trust_project_extensions=getattr(
                                args, "trust_project_extensions", False
                            ),
                            extension_paths=tuple(getattr(args, "extension", ())),
                            enable_interpreter=enable_interpreter,
                            interpreter_ptc=interpreter_ptc,
                            allow_fs_tools=allow_fs_tools,
                            max_turns=getattr(args, "max_turns", None),
                            timeout_seconds=timeout,
                            rubric=rubric_text,
                            rubric_model=getattr(args, "rubric_model", None),
                            rubric_max_iterations=getattr(
                                args, "rubric_max_iterations", None
                            ),
                            recursion_limit=_resolved_recursion_limit(args),
                            resume=_headless_resume_request(args),
                        ),
                        timeout=timeout,
                    )
                )
            except TimeoutError:
                # `asyncio.wait_for` raises `asyncio.TimeoutError`, an alias
                # of the builtin.
                from rich.console import Console as _Console

                _Console(stderr=True).print(
                    f"[bold red]Error:[/bold red] agent timed out after "
                    f"{timeout}s. Retry with a larger --timeout, or use "
                    "--max-turns for a turn-count limit."
                )
                exit_code = 124
                failure = f"Timed out after {timeout}s"
            except KeyboardInterrupt:
                # `asyncio.run` re-raises `KeyboardInterrupt` past the inner
                # `run_non_interactive` handler when the signal hits during
                # `wait_for`; mirror its exit code 130 here so Ctrl-C is a
                # quiet exit instead of a traceback.
                exit_code = 130
                interrupted = True
            except Exception as exc:
                # An unexpected crash exits 1 with a traceback; report it as
                # `error` instead of clearing. A signal's `SystemExit` is not
                # caught here, so it still clears. Only the type is reported:
                # the message can hold paths or data meant for the log.
                exit_code = 1
                failure = f"Crashed with {type(exc).__name__}"
                raise
            finally:
                from deepagents_code.program_status import exit_status

                program_status.report(exit_status(exit_code, reason=failure))
            # `asyncio.run` returned or timed out, so the event loop is fully
            # shut down: the run has stopped the server, drained the hooks and
            # released the thread lease. An interrupt keeps the full shutdown,
            # because a repeated Ctrl+C can abandon the run mid-teardown and
            # its `finally` blocks then run only when the interpreter finalizes
            # the coroutine. A crash or a terminating signal never gets here.
            if not interrupted:
                _skip_final_gc()
            sys.exit(exit_code)
        else:
            _print_configured_profile_notice()
            resume_thread = args.resume_thread  # "__MOST_RECENT__", "<id>", or None
            if resume_thread is None:
                # A normal (non-resume) launch runs the update path and resets
                # the resume grace period, so a later resume-only stretch starts
                # a fresh deferral window rather than inheriting a stale one.
                from deepagents_code.update_check import (
                    clear_resume_auto_update_deferral,
                )

                clear_resume_auto_update_deferral()
                _run_startup_auto_update(console)
            else:
                # Keep immediate resume launches uninterrupted, but do not let
                # a resume-only workflow bypass startup updates indefinitely.
                from deepagents_code.update_check import (
                    should_defer_startup_auto_update_for_resume,
                )

                if not should_defer_startup_auto_update_for_resume():
                    _run_startup_auto_update(console)
            # Resolve recent-agent fallback only for actual session launches.
            assistant_id = _resolve_agent_arg(args)
            # Interactive mode - handle thread resume
            from rich.text import Text

            from deepagents_code.sessions import generate_thread_id

            # Instead of resolving thread_id here with synchronous asyncio.run()
            # DB calls, pass the raw resume request to the TUI and let it
            # resolve asynchronously during startup.
            thread_id = None if resume_thread else generate_thread_id()

            # Validate sandbox provider deps before spawning server subprocess
            if args.sandbox and args.sandbox != "none":
                from deepagents_code.integrations.sandbox_factory import (
                    verify_sandbox_deps,
                )

                try:
                    verify_sandbox_deps(args.sandbox)
                except ImportError as exc:
                    from rich.markup import escape

                    console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
                    sys.exit(1)

            enable_interpreter = _resolve_interpreter_enabled(args)
            if enable_interpreter:
                _verify_interpreter_or_exit()

            # Check project MCP trust before launching TUI
            mcp_trust_decision = _check_mcp_project_trust(
                trust_flag=getattr(args, "trust_project_mcp", False),
            )
            if _debug_mcp_project_trust_enabled():
                sys.exit(0)
            if mcp_trust_decision is _TrustPromptOutcome.INTERRUPTED:
                sys.exit(130)
            if mcp_trust_decision is _TrustPromptOutcome.CANCELLED:
                from rich.console import Console as _Console

                _Console(stderr=True).print(
                    "[dim]Aborted; no project MCP servers loaded.[/dim]",
                    highlight=False,
                )
                return

            hook_trust = _check_project_hooks_trust(
                trust_flag=getattr(args, "trust_project_hooks", False),
            )
            if hook_trust is _TrustPromptOutcome.INTERRUPTED:
                sys.exit(130)
            if hook_trust is _TrustPromptOutcome.CANCELLED:
                from rich.console import Console as _Console

                _Console(stderr=True).print(
                    "[dim]Aborted; project hooks not loaded.[/dim]",
                    highlight=False,
                )
                return

            extensions_trust = _check_project_extensions_trust(
                trust_flag=getattr(args, "trust_project_extensions", False),
            )
            if extensions_trust is _TrustPromptOutcome.INTERRUPTED:
                sys.exit(130)
            if extensions_trust is _TrustPromptOutcome.CANCELLED:
                from rich.console import Console as _Console

                _Console(stderr=True).print(
                    "[dim]Aborted; project extensions not loaded.[/dim]",
                    highlight=False,
                )
                return

            # Run Textual TUI
            return_code = 0
            request_count = 0
            try:
                interpreter_ptc = _parse_interpreter_tools_flag(
                    getattr(args, "interpreter_tools", None)
                )
                # A stderr warning here would be clobbered by the alternate
                # screen the moment the TUI launches; the app surfaces the
                # advisory as a startup notification instead (see
                # `DeepAgentsApp._notify_interpreter_tools_without_interpreter`).

                from deepagents_code.approval_mode import ApprovalMode

                approval_mode = _resolve_approval_mode(args)
                if (
                    approval_mode is ApprovalMode.AUTO
                    and args.sandbox
                    and args.sandbox != "none"
                ):
                    console.print(
                        "[yellow]Auto is unavailable with a sandbox. "
                        "Using Manual.[/yellow]"
                    )
                    approval_mode = ApprovalMode.MANUAL
                if approval_mode is ApprovalMode.YOLO and not _ensure_yolo_acknowledged(
                    console
                ):
                    console.print(
                        "[yellow]YOLO was not enabled; using Manual.[/yellow]"
                    )
                    approval_mode = ApprovalMode.MANUAL

                result = asyncio.run(
                    run_textual_cli_async(
                        assistant_id=assistant_id,
                        approval_mode=approval_mode,
                        sandbox_type=args.sandbox,
                        sandbox_id=args.sandbox_id,
                        sandbox_snapshot_name=args.sandbox_snapshot_name,
                        sandbox_setup=getattr(args, "sandbox_setup", None),
                        model_name=getattr(args, "model", None),
                        model_params=model_params,
                        summarization_model=resolved_summarization_model,
                        cli_max_retries=max_retries,
                        profile_override=profile_override,
                        thread_id=thread_id,
                        resume_thread=resume_thread,
                        initial_prompt=getattr(args, "initial_prompt", None),
                        initial_skill=getattr(args, "initial_skill", None),
                        initial_goal=getattr(args, "goal", None),
                        startup_cmd=getattr(args, "startup_cmd", None),
                        mcp_config_path=getattr(args, "mcp_config", None),
                        no_mcp=getattr(args, "no_mcp", False),
                        trust_project_mcp=mcp_trust_decision,
                        hook_trust=hook_trust,
                        trust_project_extensions=bool(extensions_trust),
                        extension_paths=tuple(getattr(args, "extension", ())),
                        enable_interpreter=enable_interpreter,
                        interpreter_arg=args.interpreter,
                        interpreter_ptc=interpreter_ptc,
                        allow_fs_tools=allow_fs_tools,
                        auto_classifier_model=getattr(
                            args, "auto_classifier_model", None
                        ),
                        recursion_limit=_resolved_recursion_limit(args),
                    )
                )
                return_code = result.return_code
                # The user may have switched threads via /threads during the
                # session; use the final thread ID for teardown messages.
                thread_id = result.thread_id or thread_id
                request_count = result.session_stats.request_count
                _print_session_stats(result.session_stats, console)
            except Exception as e:  # noqa: BLE001  # Top-level error handler for the application
                return_code = 1
                error_msg = Text("\nApplication error: ", style="red")
                error_msg.append(str(e))
                console.print(error_msg)
                console.print(Text(traceback.format_exc(), style="dim"))
                sys.exit(1)
            except KeyboardInterrupt:
                # Ctrl+C; the outer handler prints "Interrupted" and exits 130.
                # Mark non-zero so the teardown hint carries the safety caveat.
                return_code = 130
                raise
            except SystemExit as e:
                # The termination-signal handler raises SystemExit(128+signum);
                # forward non-zero codes so the teardown hint adds the caveat.
                if isinstance(e.code, int) and e.code != 0:
                    return_code = e.code
                raise
            finally:
                # Show LangSmith thread link and resume hint for threads with
                # checkpointed content. The `thread_id is not None` check narrows the
                # type to `str` for the helper; `_should_check_teardown_thread` gates
                # whether the teardown lookup runs at all.
                if thread_id is not None and _should_check_teardown_thread(
                    thread_id,
                    request_count=request_count,
                    resume_thread=args.resume_thread,
                ):
                    _render_teardown_thread_hints(
                        console, thread_id, return_code=return_code
                    )

            # Warn about available update on exit
            try:
                if result.update_available[0]:
                    from deepagents_code._version import __version__ as cli_version
                    from deepagents_code.update_check import (
                        format_installed_age_suffix,
                        format_release_age_parenthetical,
                        is_auto_update_enabled,
                        is_installed_version_at_least,
                        mark_update_notified,
                        should_notify_update,
                        upgrade_command,
                    )

                    latest = result.update_available[1]
                    if (
                        latest
                        and not is_installed_version_at_least(latest)
                        and should_notify_update(latest)
                    ):
                        console.print()
                        release_age = format_release_age_parenthetical(latest)
                        installed_age = format_installed_age_suffix(cli_version)
                        update_msg = Text(
                            f"Update available: v{latest}", style="yellow bold"
                        )
                        update_msg.append(
                            f"{release_age}. "
                            f"Currently installed: {cli_version}{installed_age}.",
                            style="dim",
                        )
                        console.print(update_msg)
                        cmd_hint = Text("Run: ", style="dim")
                        cmd_hint.append(upgrade_command(), style="cyan")
                        console.print(cmd_hint)
                        if not is_auto_update_enabled():
                            auto_hint = Text("Enable auto-updates: ", style="dim")
                            auto_hint.append("dcode --auto-update", style="cyan")
                            console.print(auto_hint)
                        mark_update_notified(latest)
            except Exception:
                logger.warning("Failed to display exit update banner", exc_info=True)

            relaunch = result.relaunch
            # Replacing the process is not something to do on a loose value:
            # only arguments the app built itself, as a tuple, count.
            if isinstance(relaunch, tuple) and not return_code:
                # The person asked to move to another session (`/robin`).
                # Everything about this one is printed, so start the next in
                # its place. A move to Robin takes this session's setup
                # along, so coming back does not quietly lose the sandbox it
                # ran in or the tools it was kept from.
                from deepagents_code.client.robin_switch import carrying, setup_of

                relaunch = carrying(relaunch, setup_of(args))
                try:
                    _restart_current_process(arguments=relaunch)
                except (OSError, RuntimeError) as exc:
                    console.print(
                        Text(f"Could not start the next session: {exc}", style="red")
                    )
                    sys.exit(1)

            # The app returned normally and all exit output is printed, so
            # nothing durable remains to run.
            _skip_final_gc()
            if return_code:
                # A crash inside the TUI (e.g. a dependency that fails to
                # import) must not look like a clean exit to the shell.
                sys.exit(return_code)
    except KeyboardInterrupt:
        # Suppress the traceback while preserving the conventional SIGINT status.
        # `console` may not be bound if Ctrl+C arrives during config import.
        try:
            console.print("\n\n[yellow]Interrupted[/yellow]")
        except NameError:
            sys.stderr.write("\n\nInterrupted\n")
        sys.exit(130)
    finally:
        # An exit before the first frame gets here with the collector paused.
        resume_startup_gc()


if __name__ == "__main__":
    cli_main()
