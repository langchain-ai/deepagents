"""Tests for non-interactive mode HITL decision logic."""

import asyncio
import io
import logging
import os
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, Mock, call, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from rich.console import Console

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator, Sequence

    from langchain_core.runnables import RunnableConfig
from typing import cast

from rich.style import Style

from deepagents_code._tool_stream import ToolCallBuffer
from deepagents_code._tracing import RESUME_TRACE_TAG
from deepagents_code.approval_mode import ApprovalMode
from deepagents_code.client.headless_resume import (
    ResumeError,
    ResumeRequest,
    ResumeTarget,
)
from deepagents_code.client.non_interactive import (
    HITLIterationLimitError,
    StreamState,
    ThreadUrlLookupState,
    _build_non_interactive_header,
    _ConsoleSpinner,
    _end_headless_session,
    _make_hitl_decision,
    _process_ai_message,
    _process_hitl_interrupts,
    _process_message_chunk,
    _process_rubric_event,
    _process_stream_chunk,
    _record_usage_from_message,
    _run_agent_loop,
    _run_startup_command,
    _start_langsmith_thread_url_lookup,
    _stream_agent,
    run_non_interactive,
)
from deepagents_code.config import (
    ASCII_GLYPHS,
    SHELL_ALLOW_ALL,
    get_glyphs,
    runtime_state,
)
from deepagents_code.file_ops import (
    DiffOutcome,
    FileOperationRecord,
    FileOpTracker,
)
from deepagents_code.hooks.client_lifecycle import (
    ClientHookService,
    ClientHookStopError,
)
from deepagents_code.hooks.manager import HookSessionIdentity, HooksManager
from deepagents_code.hooks.models.domain import (
    HookEvent,
    PermissionEffect,
    PermissionRequestDecision,
    SessionEndCause,
    SessionEndDecision,
    SessionStartDecision,
    UserPromptSubmitDecision,
)
from deepagents_code.hooks.transcript import TranscriptRecorder, TranscriptStore
from deepagents_code.model_metadata import ModelMetadata
from deepagents_code.model_retry import RETRY_BOUNDARY_LINE
from deepagents_code.thread_ownership import ensure_owned, held_lease
from deepagents_code.tool_display import format_tool_message_content


def _headless_agent() -> MagicMock:
    """Return a remote-agent double with server-resolved startup metadata."""
    agent = MagicMock()
    agent.aget_model_metadata = AsyncMock(
        return_value=ModelMetadata("test-model", "test")
    )
    return agent


@pytest.fixture(autouse=True)
def _restore_runtime_state() -> Iterator[None]:
    """Keep process-wide model metadata isolated between tests."""
    previous = (
        runtime_state.model_name,
        runtime_state.model_provider,
        runtime_state.model_context_limit,
        runtime_state.model_unsupported_modalities,
    )
    yield
    (
        runtime_state.model_name,
        runtime_state.model_provider,
        runtime_state.model_context_limit,
        runtime_state.model_unsupported_modalities,
    ) = previous


@pytest.fixture
def console() -> Console:
    """Console that captures output."""
    return Console(quiet=True)


def test_mixed_id_usage_counts_once_in_headless_stats(console: Console) -> None:
    state = StreamState(thread_id="thread-1")
    event = {
        "type": "model_usage",
        "version": 1,
        "request_id": "child-1",
        "invocation_id": "child-run",
        "usage_metadata": {
            "input_tokens": 1_000,
            "output_tokens": 100,
            "total_tokens": 1_100,
        },
        "model_name": "gpt-5.5",
        "provider": "openai",
        "thread_id": "thread-1",
        "scope": "tools:task",
    }

    message = AIMessageChunk(
        content="",
        id="lc_run--child-run",
        usage_metadata={
            "input_tokens": 1_000,
            "output_tokens": 100,
            "total_tokens": 1_100,
        },
    )
    deliveries = [
        (("tools:task",), "messages", (message, {})),
        (("tools:task",), "custom", event),
    ]
    for delivery in deliveries:
        _process_stream_chunk(
            delivery, state, console, FileOpTracker(assistant_id="assistant")
        )

    assert state.stats.request_count == 1
    assert state.stats.per_kind["subagent"].request_count == 1


class TestMakeHitlDecision:
    """Tests for _make_hitl_decision()."""

    def test_shell_without_allow_list_rejected(self, console: Console) -> None:
        """Shell commands should be rejected when no allow-list is configured."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = None
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "rm -rf /"}}, console
            )
            assert result["type"] == "reject"
            assert "not permitted" in result["message"]

    def test_shell_allowed_command_approved(self, console: Console) -> None:
        """Shell commands in the allow-list should be approved."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls", "cat", "grep"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "ls -la"}}, console
            )
            assert result == {"type": "approve"}

    def test_shell_disallowed_command_rejected(self, console: Console) -> None:
        """Shell commands not in the allow-list should be rejected."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls", "cat", "grep"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "rm -rf /"}}, console
            )
            assert result["type"] == "reject"
            assert "rm -rf /" in result["message"]
            assert "not in the allow-list" in result["message"]

    def test_shell_rejected_message_includes_allowed_commands(
        self, console: Console
    ) -> None:
        """Rejection message should list the allowed commands."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls", "cat"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "whoami"}}, console
            )
            assert "ls" in result["message"]
            assert "cat" in result["message"]

    def test_shell_piped_command_allowed(self, console: Console) -> None:
        """Piped shell commands where all segments are allowed should pass."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls", "grep"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "ls | grep test"}}, console
            )
            assert result == {"type": "approve"}

    def test_shell_piped_command_with_disallowed_segment(
        self, console: Console
    ) -> None:
        """Piped commands with a disallowed segment should be rejected."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "ls | rm file"}}, console
            )
            assert result["type"] == "reject"

    def test_shell_dangerous_pattern_rejected(self, console: Console) -> None:
        """Dangerous patterns rejected even if base command is allowed."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "ls $(whoami)"}}, console
            )
            assert result["type"] == "reject"

    def test_shell_with_allow_all_approved(self, console: Console) -> None:
        """Shell commands should be approved when SHELL_ALLOW_ALL is set."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = SHELL_ALLOW_ALL
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "rm -rf /"}}, console
            )
            assert result == {"type": "approve"}

    def test_execute_tool_gated_by_allow_list(self, console: Console) -> None:
        """The `execute` shell tool is gated by the allow-list."""
        with patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list"
        ) as mock_settings:
            mock_settings.return_value = ["ls"]
            result = _make_hitl_decision(
                {"name": "execute", "args": {"command": "rm -rf /"}}, console
            )
            assert result["type"] == "reject"


class TestBuildNonInteractiveHeader:
    """Tests for _build_non_interactive_header()."""

    def test_includes_agent_id(self) -> None:
        """Header should contain the agent identifier."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            header = _build_non_interactive_header("my-agent", "abc123")
        assert "Agent: my-agent" in header.plain
        # Non-default agent should not have "(default)" label
        assert "(default)" not in header.plain

    def test_default_agent_label(self) -> None:
        """Header should show '(default)' for the default agent name."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            header = _build_non_interactive_header("agent", "abc123")
        assert "Agent: agent (default)" in header.plain

    def test_includes_model_name(self) -> None:
        """Header should display model name when available."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = "gpt-5"
            header = _build_non_interactive_header("agent", "abc123")
        assert "Model: gpt-5" in header.plain

    def test_omits_model_when_none(self) -> None:
        """Header should not include model section when model_name is None."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            header = _build_non_interactive_header("agent", "abc123")
        assert "Model:" not in header.plain

    def test_includes_thread_id(self) -> None:
        """Header should contain the thread ID."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            header = _build_non_interactive_header("agent", "deadbeef")
        assert "Thread: deadbeef" in header.plain

    def test_thread_clickable_when_url_available(self) -> None:
        """Thread ID should be a hyperlink when LangSmith URL is available."""
        url = "https://smith.langchain.com/o/org/projects/p/proj/t/abc123"
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            with patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=url,
            ):
                header = _build_non_interactive_header(
                    "agent",
                    "abc123",
                    include_thread_link=True,
                )
        # Find the span containing the thread ID and verify it has a link
        for start, end, style in header._spans:
            text = header.plain[start:end]
            if text == "abc123" and isinstance(style, Style) and style.link:
                assert style.link == url
                break
        else:
            pytest.fail("Thread ID span with hyperlink not found")

    def test_default_header_does_not_lookup_langsmith(self) -> None:
        """Header should skip LangSmith lookup unless explicitly enabled."""
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = None
            with patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
            ) as mock_build_url:
                _build_non_interactive_header("agent", "abc123")

        mock_build_url.assert_not_called()


class TestSandboxTypeForwarding:
    """Test that sandbox_type is forwarded to start_server_and_get_agent."""

    async def test_sandbox_type_passed_to_server(self) -> None:
        """run_non_interactive should forward sandbox_type to the server."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.non_interactive.owned_sandbox",
            ) as mock_owned_sandbox,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_owned_sandbox.return_value.__aenter__.return_value = "owned-sandbox"
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="test task",
                sandbox_type="modal",
                profile_override={"max_input_tokens": 32_000},
            )

        _, kwargs = mock_start_server.call_args
        assert kwargs["sandbox_id"] == "owned-sandbox"
        assert kwargs["sandbox_type"] == "modal"
        assert kwargs["profile_overrides"] == {"max_input_tokens": 32_000}
        assert kwargs["enable_interpreter"] is None

    async def test_permission_hooks_override_headless_yolo_bypass(self) -> None:
        """Permission hooks force client resolution while retaining YOLO context."""
        runtime = MagicMock()
        runtime.configured_events.return_value = frozenset(
            {HookEvent.PERMISSION_REQUEST}
        )
        mock_agent = _headless_agent()
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.hooks.runtime.HooksRuntime.create",
                return_value=runtime,
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new_callable=AsyncMock,
            ) as mock_loop,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_settings.return_value = SHELL_ALLOW_ALL
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="test task", summarization_model="openai:summary-model"
            )

        _, server_kwargs = mock_start_server.call_args
        assert server_kwargs["auto_approve"] is False
        assert server_kwargs["interrupt_shell_only"] is False
        _, loop_kwargs = mock_loop.call_args
        assert loop_kwargs["hooks"].has_handlers(HookEvent.PERMISSION_REQUEST)
        assert loop_kwargs["approval_mode"] is ApprovalMode.YOLO
        assert loop_kwargs["prompt_id"] is not None
        assert loop_kwargs["summarization_model"] == "openai:summary-model"

    async def test_sandbox_snapshot_name_passed_to_server(self) -> None:
        """`sandbox_snapshot_name` must reach `start_server_and_get_agent`."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.non_interactive.owned_sandbox",
            ) as mock_owned_sandbox,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_owned_sandbox.return_value.__aenter__.return_value = "owned-sandbox"
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="test task",
                sandbox_type="langsmith",
                sandbox_snapshot_name="my-snap",
            )

        _, kwargs = mock_start_server.call_args
        assert kwargs["sandbox_id"] == "owned-sandbox"
        assert kwargs["sandbox_snapshot_name"] == "my-snap"


class TestAllowFsToolsForwarding:
    """`allow_fs_tools` must survive the run_non_interactive plumbing.

    `start_server_and_get_agent` is mocked but `server_session` is not, so this
    pins the middle hops (`run_non_interactive` -> `server_session` ->
    `start_server_and_get_agent`) where a dropped kwarg would silently disable
    the filesystem allowlist for every `-n` server session with a green suite.
    """

    async def test_allow_fs_tools_passed_to_server(self) -> None:
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="test task",
                allow_fs_tools=["ls", "read_file"],
            )

        _, kwargs = mock_start_server.call_args
        assert kwargs["allow_fs_tools"] == ["ls", "read_file"]


class TestQuietMode:
    """Tests for --quiet flag in run_non_interactive."""

    async def test_quiet_stdout_contains_only_agent_text(self) -> None:
        """In quiet mode, stdout should have only agent text."""
        # Build a fake AI message with a text block followed by a tool-call block
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {"type": "text", "text": "Hello from agent"},
            {"type": "tool_call_chunk", "name": "read_file", "id": "tc1", "index": 0},
        ]
        stream_chunks = [
            # 3-tuple: (namespace, stream_mode, data)
            ("", "messages", (ai_msg, {})),
        ]

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter(stream_chunks))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch.object(sys, "stdout", stdout_buf),
            patch.object(sys, "stderr", stderr_buf),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=True)

        stdout = stdout_buf.getvalue()
        stderr = stderr_buf.getvalue()

        # Agent response text goes to stdout
        assert "Hello from agent" in stdout
        # Diagnostic messages should NOT be on stdout
        assert "Calling tool" not in stdout
        assert "Task completed" not in stdout
        assert "Running task" not in stdout
        # Quiet mode suppresses diagnostics on stderr too.
        assert "Calling tool" not in stderr
        assert "read_file" not in stderr
        assert "Task completed" not in stderr
        assert "Running task" not in stderr

    async def test_post_answer_reasoning_preserves_stdout_newline(self) -> None:
        """A stderr separator must not mark stdout's text line as closed."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {"type": "text", "text": "answer"},
            {"type": "reasoning", "reasoning": "thinking"},
        ]
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(
            return_value=_async_iter([("", "messages", (ai_msg, {}))])
        )
        stdout = io.StringIO()
        stderr = io.StringIO()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, MagicMock(), None),
            ),
            patch.object(sys, "stdout", stdout),
            patch.object(sys, "stderr", stderr),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="test",
                quiet=True,
                show_reasoning=True,
            )

        assert stdout.getvalue() == "answer\n"
        assert stderr.getvalue() == "Thread: test-thread\n\nReasoning:\nthinking\n"


class TestQuietFileOpNotification:
    """The file-operation (📝) notification honors quiet mode."""

    @staticmethod
    def _run(
        *,
        quiet: bool,
        diff_outcome: DiffOutcome = "shown",
        after_read_error: str | None = None,
        tool_succeeded: bool = True,
    ) -> str:
        """Drive a file-op `ToolMessage` chunk and return captured stderr.

        Builds a real `FileOperationRecord` rather than a stand-in: the parity
        this class asserts is between `-p` and the TUI reading the same type,
        and a `SimpleNamespace` would keep passing after a field was renamed
        out from under both.
        """
        record = FileOperationRecord(
            tool_name="delete",
            display_path="src/foo.py",
            physical_path=None,
            tool_call_id="tc1",
            status="success",
            tool_succeeded=tool_succeeded,
            diff="--- a\n+++ b" if diff_outcome == "shown" else None,
            diff_outcome=diff_outcome,
            after_read_error=after_read_error,
        )
        tracker = MagicMock()
        tracker.complete_with_message.return_value = record

        stderr_buf = io.StringIO()
        console = Console(file=stderr_buf, width=200)
        state = StreamState(quiet=quiet, stream=True, spinner=None)

        _process_message_chunk(
            (ToolMessage(content="ok", tool_call_id="tc1"), {}),
            state,
            console,
            tracker,
        )
        return stderr_buf.getvalue()

    def test_a_lost_pre_image_is_reported_without_a_diff(self) -> None:
        """Headless output must not stay silent about a change it cannot verify.

        A `delete` whose pre-image was lost produces no diff, so gating the
        notification on `record.diff` printed nothing at all — leaving `-p` and
        CI users with no signal that the file's contents were never read.
        """
        output = self._run(quiet=False, diff_outcome="untrusted_before")

        assert "foo.py" in output
        assert "prior contents could not be read" in output

    def test_quiet_keeps_the_caveat_but_drops_the_path_line(self) -> None:
        """Quiet suppresses diagnostics; an unverifiable change is not one.

        `--quiet` exists to keep stdout clean for `-p`, and it already routes
        this console to stderr — so the caveat cannot pollute the result either
        way. Dropping it here would leave a change that could not be verified
        stated nowhere at all, which is the mode CI reads.
        """
        output = self._run(quiet=True, diff_outcome="untrusted_before")

        assert "prior contents could not be read" in output
        assert "foo.py" not in output

    @pytest.mark.parametrize(
        ("diff_outcome", "after_read_error", "expected"),
        [
            ("untrusted_before", None, "prior contents could not be read"),
            ("unreadable_after", "permission_denied", "permission_denied"),
            ("terminators_only", None, "confined to line terminators"),
        ],
    )
    def test_every_unshowable_outcome_reaches_headless_output(
        self,
        diff_outcome: DiffOutcome,
        after_read_error: str | None,
        expected: str,
    ) -> None:
        """`-p` is the surface CI reads, so no outcome may go unstated there.

        Only `untrusted_before` was covered, leaving the other two free to
        print an unqualified path — a change reported as routine when it could
        not be verified.
        """
        output = self._run(
            quiet=False,
            diff_outcome=diff_outcome,
            after_read_error=after_read_error,
        )

        assert expected in output

    def test_a_failed_tool_gets_no_success_caveat(self) -> None:
        """A caveat describes what a *successful* call could not show.

        With the pre-image lost and the tool then failing, the outcome survives
        into the caveat, which would print "The `delete` call succeeded" beside
        an operation that did not — and a CI consumer parsing `-p` would record
        a successful write.
        """
        output = self._run(
            quiet=False, diff_outcome="untrusted_before", tool_succeeded=False
        )

        assert "succeeded" not in output


class TestNoStreamMode:
    """Tests for --no-stream flag in run_non_interactive."""

    async def test_no_stream_buffers_output(self) -> None:
        """In no-stream mode, stdout should receive text only after completion."""
        # Build two text chunks to verify buffering vs streaming
        ai_msg1 = MagicMock(spec=AIMessage)
        ai_msg1.content_blocks = [{"type": "text", "text": "Hello "}]
        ai_msg2 = MagicMock(spec=AIMessage)
        ai_msg2.content_blocks = [{"type": "text", "text": "world"}]

        stream_chunks = [
            ("", "messages", (ai_msg1, {})),
            ("", "messages", (ai_msg2, {})),
        ]

        stdout_writes: list[str] = []

        class TrackingStringIO(io.StringIO):
            """StringIO that records each write call separately."""

            def write(self, s: str) -> int:
                stdout_writes.append(s)
                return super().write(s)

        stdout_buf = TrackingStringIO()

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter(stream_chunks))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch.object(sys, "stdout", stdout_buf),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=True, stream=False)

        stdout = stdout_buf.getvalue()
        assert "Hello world" in stdout

        # Verify the text was NOT written incrementally — the first
        # text write should contain the full concatenated response
        text_writes = [w for w in stdout_writes if w != "\n"]
        assert len(text_writes) == 1
        assert text_writes[0] == "Hello world"

    async def test_stream_mode_writes_incrementally(self) -> None:
        """Default stream mode should write text chunks as they arrive."""
        ai_msg1 = MagicMock(spec=AIMessage)
        ai_msg1.content_blocks = [{"type": "text", "text": "Hello "}]
        ai_msg2 = MagicMock(spec=AIMessage)
        ai_msg2.content_blocks = [{"type": "text", "text": "world"}]

        stream_chunks = [
            ("", "messages", (ai_msg1, {})),
            ("", "messages", (ai_msg2, {})),
        ]

        stdout_writes: list[str] = []

        class TrackingStringIO(io.StringIO):
            """StringIO that records each write call separately."""

            def write(self, s: str) -> int:
                stdout_writes.append(s)
                return super().write(s)

        stdout_buf = TrackingStringIO()

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter(stream_chunks))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch.object(sys, "stdout", stdout_buf),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=True, stream=True)

        stdout = stdout_buf.getvalue()
        assert "Hello world" in stdout

        # Verify text was written incrementally (two separate writes)
        text_writes = [w for w in stdout_writes if w != "\n"]
        assert len(text_writes) == 2
        assert text_writes[0] == "Hello "
        assert text_writes[1] == "world"


class TestFastFollowLangsmithLink:
    """Tests for best-effort fast-follow LangSmith link output."""

    async def test_prints_link_when_lookup_ready(self) -> None:
        """Should print LangSmith link before completion when ready."""
        mock_console = MagicMock(spec=Console)
        ready_state = ThreadUrlLookupState()
        ready_state.done.set()
        ready_state.url = (
            "https://smith.langchain.com/o/org/projects/p/proj/t/test-thread"
        )

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.Console",
                return_value=mock_console,
            ),
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._start_langsmith_thread_url_lookup",
                return_value=ready_state,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=False)

        printed = [
            str(call.args[0]) for call in mock_console.print.call_args_list if call.args
        ]
        assert any("View in LangSmith:" in line for line in printed)

    async def test_skips_link_when_lookup_not_ready(self) -> None:
        """Should not wait for or print link when lookup is still in flight."""
        mock_console = MagicMock(spec=Console)
        pending_state = ThreadUrlLookupState()
        pending_state.url = (
            "https://smith.langchain.com/o/org/projects/p/proj/t/test-thread"
        )

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.Console",
                return_value=mock_console,
            ),
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._start_langsmith_thread_url_lookup",
                return_value=pending_state,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=False)

        printed = [
            str(call.args[0]) for call in mock_console.print.call_args_list if call.args
        ]
        assert not any("View in LangSmith:" in line for line in printed)

    async def test_quiet_mode_skips_thread_url_lookup(self) -> None:
        """Should not start LangSmith URL lookup when quiet=True."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.Console",
                return_value=MagicMock(spec=Console),
            ),
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._start_langsmith_thread_url_lookup",
            ) as mock_lookup,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test", quiet=True)

        mock_lookup.assert_not_called()


class TestStartLangsmithThreadUrlLookup:
    """Tests for _start_langsmith_thread_url_lookup."""


class TestShellAllowListDecisionLogic:
    """Tests for shell allow-list → auto_approve / interrupt_shell_only."""

    @pytest.mark.parametrize(
        (
            "shell_allow_list",
            "expected_auto",
            "expected_shell_only",
            "expected_allow_list",
        ),
        [
            pytest.param(
                None,
                True,
                False,
                None,
                id="no-allow-list-auto-approves",
            ),
            pytest.param(
                ["ls", "cat"],
                False,
                True,
                ["ls", "cat"],
                id="restrictive-list-interrupts-shell-only",
            ),
            pytest.param(
                SHELL_ALLOW_ALL,
                True,
                False,
                None,
                id="allow-all-auto-approves",
            ),
        ],
    )
    async def test_shell_auto_approve_branches(
        self,
        shell_allow_list: list[str] | None,
        expected_auto: bool,
        expected_shell_only: bool,
        expected_allow_list: list[str] | None,
    ) -> None:
        """Verify start_server_and_get_agent receives correct flags."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_settings.return_value = shell_allow_list
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="test task")

        _, kwargs = mock_start_server.call_args
        assert kwargs["auto_approve"] is expected_auto
        assert kwargs["interrupt_shell_only"] is expected_shell_only
        assert kwargs["shell_allow_list"] == expected_allow_list

        # The resolved auto-approve value must also reach the trace metadata
        # (dcode_auto_approve), not only the server session — guards against the
        # trace label silently diverging from the server's approval mode.
        _, astream_kwargs = mock_agent.astream.call_args
        stream_metadata = astream_kwargs["config"]["metadata"]
        if expected_auto:
            assert stream_metadata["dcode_auto_approve"] is True
        else:
            assert "dcode_auto_approve" not in stream_metadata


class TestNonInteractivePrompt:
    """Tests that run_non_interactive passes interactive=False."""

    async def test_passes_interactive_false(self) -> None:
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ) as mock_start_server,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="do the thing")

        _, kwargs = mock_start_server.call_args
        assert kwargs["interactive"] is False

    async def test_initial_skill_pins_instructions_and_keeps_metadata(self) -> None:
        """Headless execution leaves reading the skill to the server."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch("deepagents_code.skills.load.load_skill_content") as mock_load,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(
                message="review this patch",
                initial_skill="code-review",
                quiet=True,
            )

        mock_load.assert_not_called()
        stream_input = mock_agent.astream.call_args.args[0]
        user_msg = stream_input["messages"][0]
        assert stream_input["pinned_skills"] == ["code-review"]
        assert "I'm invoking the skill `code-review`." in user_msg["content"]
        assert "**User request:** review this patch" in user_msg["content"]
        assert user_msg["additional_kwargs"]["__skill"]["name"] == "code-review"
        assert user_msg["additional_kwargs"]["__skill"]["args"] == "review this patch"

    async def test_skill_trust_request_is_denied_on_resume(self) -> None:
        """Headless mode cannot ask, so it resumes a trust request with a deny."""
        from langgraph.types import Command, Interrupt

        from deepagents_code.client.non_interactive import _process_interrupts

        inputs: list[object] = []

        async def staged_stream(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            stream_input: object,
            _config: object,
            state: StreamState,
            console: Console,
            _file_op_tracker: object,
            _context: object,
        ) -> None:
            inputs.append(stream_input)
            if len(inputs) == 1:
                request = {"type": "skill_trust", "skill": "review", "directory": "/x"}
                _process_interrupts(
                    {"__interrupt__": [Interrupt(value=request, id="trust-1")]},
                    state,
                    console,
                )

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
        ):
            await _run_agent_loop(
                MagicMock(),
                "run a skill",
                {"configurable": {"thread_id": "t"}},
                Console(quiet=True),
                MagicMock(),
                quiet=True,
            )

        resume = inputs[1]
        assert isinstance(resume, Command)
        assert resume.resume == {"trust-1": {"approved": False}}


def _make_interrupt_chunk(interrupt_id: str = "i1") -> tuple:
    """Return a stream chunk that triggers one HITL interrupt.

    The interrupt value is a dict that would normally need to pass the
    HITLRequest Pydantic validator. Tests that call this helper must also
    patch `_HITL_REQUEST_ADAPTER.validate_python` to pass-through so that
    validation is bypassed and `state.interrupt_occurred` is set correctly.
    """
    interrupt = MagicMock()
    interrupt.id = interrupt_id
    interrupt.value = {
        "action_requests": [{"name": "read_file", "args": {"path": "/tmp/f"}}]
    }
    return ("", "updates", {"__interrupt__": [interrupt]})


def _make_looping_agent() -> MagicMock:
    """Return a mock agent whose astream always yields one interrupt chunk."""
    chunk = _make_interrupt_chunk()
    mock_agent = _headless_agent()
    mock_agent.astream = MagicMock(side_effect=lambda *_, **__: _async_iter([chunk]))
    return mock_agent


class TestApprovalRequestValidation:
    """`_process_interrupts` checks approval requests against `HITLRequest`.

    These tests use the real validator. The loop tests replace it.
    """

    @staticmethod
    def _process(value: object) -> StreamState:
        from langgraph.types import Interrupt

        from deepagents_code.client.non_interactive import _process_interrupts

        state = StreamState()
        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ):
            _process_interrupts(
                {"__interrupt__": [Interrupt(value=value, id="i1")]},
                state,
                Console(quiet=True),
            )
        return state

    def test_valid_request_waits_for_a_decision(self) -> None:
        request = {
            "action_requests": [{"name": "execute", "args": {"command": "ls"}}],
            "review_configs": [
                {"action_name": "execute", "allowed_decisions": ["approve", "reject"]}
            ],
        }

        state = self._process(request)

        assert state.pending_interrupts == {"i1": request}
        assert state.interrupt_occurred
        assert state.hitl_response == {}

    def test_malformed_request_is_rejected(self) -> None:
        state = self._process({"action_requests": "not a list"})

        assert state.pending_interrupts == {}
        assert state.hitl_response == {
            "i1": {"decisions": [{"type": "reject", "message": "Malformed interrupt"}]}
        }


@pytest.fixture
def lifecycle_runtime(tmp_path: Path) -> MagicMock:
    """Minimal hook runtime shared by lifecycle loop tests."""
    runtime = MagicMock()
    runtime.cwd = tmp_path
    runtime.snapshot_id = "snapshot"
    runtime.configured_server_events.return_value = ()
    return runtime


def _manager(runtime: MagicMock) -> HooksManager:
    """Wrap a stub runtime in a coordinator with fixed headless identity."""
    return HooksManager.adopting(
        runtime,
        identity=lambda: HookSessionIdentity(
            thread_id="t1",
            approval_mode=ApprovalMode.MANUAL,
        ),
    )


async def test_headless_session_end_timeout_is_bounded_and_at_most_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A slow Hooks v2 `SessionEnd` cannot stall or fire twice on exit."""
    calls = 0
    cancelled = asyncio.Event()

    async def invoke(_invocation: object) -> SessionEndDecision:
        nonlocal calls
        calls += 1
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return SessionEndDecision(event=HookEvent.SESSION_END)

    runtime = MagicMock()
    runtime.cwd = Path.cwd()
    runtime.configured_events.return_value = frozenset({HookEvent.SESSION_END})
    runtime.invoke = invoke
    state = StreamState(hooks=_manager(runtime))
    loop = asyncio.get_running_loop()

    with caplog.at_level(
        logging.WARNING,
        logger="deepagents_code.client.non_interactive",
    ):
        started = loop.time()
        await _end_headless_session(
            state,
            SessionEndCause.PROMPT_INPUT_EXIT,
            timeout_seconds=0.01,
        )
        elapsed = loop.time() - started
        await _end_headless_session(
            state,
            SessionEndCause.PROMPT_INPUT_EXIT,
            timeout_seconds=0.01,
        )

    assert elapsed < 0.5
    assert cancelled.is_set()
    assert calls == 1
    assert state.session_end_fired
    assert any(
        record.levelno == logging.WARNING
        and "SessionEnd hook drain did not finish" in record.message
        for record in caplog.records
    )


async def test_headless_compact_permission_uses_live_context() -> None:
    """`compact_conversation` is gated by `PermissionRequest`, not `PreCompact`.

    The manager must project the session identity read at call time, so a mode
    switch mid-run reaches the handler rather than a stale snapshot.
    """
    approval_mode = ApprovalMode.MANUAL
    runtime = MagicMock()
    runtime.configured_events.return_value = frozenset({HookEvent.PERMISSION_REQUEST})
    hooks = HooksManager.adopting(
        runtime,
        identity=lambda: HookSessionIdentity(
            thread_id="t1",
            approval_mode=approval_mode,
            prompt_id="00000000-0000-4000-8000-000000000001",
        ),
    )
    state = StreamState(hooks=hooks)
    state.pending_interrupts["interrupt-1"] = {
        "action_requests": [{"name": "compact_conversation", "args": {}}],
        "review_configs": [],
    }
    permission_request = AsyncMock(
        return_value=PermissionRequestDecision(
            event=HookEvent.PERMISSION_REQUEST,
            permission=PermissionEffect(behavior="allow"),
        )
    )
    pre_compact = AsyncMock()

    # Switch modes after the manager is built: the handler must see AUTO.
    approval_mode = ApprovalMode.AUTO
    with (
        patch.object(ClientHookService, "permission_request", permission_request),
        patch.object(ClientHookService, "pre_compact", pre_compact),
    ):
        await _process_hitl_interrupts(state, Console(quiet=True))

    awaited = permission_request.await_args
    assert awaited is not None
    assert awaited.args[0].approval_mode is ApprovalMode.AUTO
    assert awaited.args[1].name == "compact_conversation"
    pre_compact.assert_not_awaited()
    assert state.hitl_response["interrupt-1"]["decisions"] == [{"type": "approve"}]


async def _stream_stopped_by(error: BaseException) -> AsyncIterator[object]:
    """Create an agent stream that ends with `error` before its first chunk."""
    await asyncio.sleep(0)
    raise error
    yield  # Makes this function an async generator.


def _agent_stopped_by(error: BaseException) -> MagicMock:
    """Return a remote-agent double whose stream ends with `error`."""
    agent = _headless_agent()
    agent.astream = MagicMock(side_effect=lambda *_, **__: _stream_stopped_by(error))
    agent.acancel_active_runs = AsyncMock(return_value=True)
    return agent


class _OpenStream:
    """Agent stream that gives chunks and does not end: the run stays active."""

    def __aiter__(self) -> _OpenStream:
        return self

    async def __anext__(self) -> object:
        await asyncio.sleep(0)
        return ("", "updates", {})


class TestInterruptedRunEndsOnServer:
    """A headless client that leaves its stream asks the server to end the run.

    The server stores a run when the run ends, so a run that the server stop
    kills leaves nothing to resume.
    """

    async def _run(self, agent: MagicMock, config: RunnableConfig) -> None:
        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
        ):
            await _run_agent_loop(
                agent,
                "task",
                config,
                Console(quiet=True),
                MagicMock(),
                quiet=True,
            )

    @pytest.mark.parametrize(
        "stop",
        [
            asyncio.CancelledError(),
            KeyboardInterrupt(),
            SystemExit(143),
            ClientHookStopError("stopped by hook"),
            BrokenPipeError("output closed"),
            RuntimeError("connection lost"),
        ],
        ids=[
            "cancelled",
            "keyboard-interrupt",
            "termination-signal",
            "hook-stop",
            "closed-output",
            "transport-error",
        ],
    )
    async def test_client_that_leaves_the_stream_asks_the_server_to_end_the_run(
        self, stop: BaseException
    ) -> None:
        agent = _agent_stopped_by(stop)
        config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}

        with pytest.raises(type(stop)):
            await self._run(agent, config)

        agent.acancel_active_runs.assert_awaited_once_with(config)

    async def test_client_error_in_the_middle_of_the_stream_ends_the_run(self) -> None:
        """The server run is still active when chunk processing fails."""
        agent = _headless_agent()
        agent.astream = MagicMock(side_effect=lambda *_, **__: _OpenStream())
        agent.acancel_active_runs = AsyncMock(return_value=True)
        config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive._process_stream_chunk",
                side_effect=BrokenPipeError("output closed"),
            ),
            pytest.raises(BrokenPipeError),
        ):
            await self._run(agent, config)

        agent.acancel_active_runs.assert_awaited_once_with(config)

    async def test_server_that_does_not_answer_cannot_block_the_exit(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def never_answers(_config: object) -> bool:
            await asyncio.Event().wait()
            return True

        agent = _agent_stopped_by(asyncio.CancelledError())
        agent.acancel_active_runs = never_answers
        config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive."
                "_INTERRUPTED_RUN_END_WAIT_SECONDS",
                0.01,
            ),
            caplog.at_level(
                logging.WARNING, logger="deepagents_code.client.non_interactive"
            ),
        ):
            async with asyncio.timeout(5) as guard:
                with pytest.raises(asyncio.CancelledError):
                    await self._run(agent, config)

        assert not guard.expired()
        assert any(
            "not confirmed as ended" in record.message for record in caplog.records
        )


async def test_only_the_run_that_starts_from_the_prompt_defers_checkpoints() -> None:
    """A run that resumes from an approval stores each step.

    A server stop after the approved tool call must not return the thread to
    the pending approval, because the next approval would run the tool again.
    """
    rounds = [[_make_interrupt_chunk()], []]
    agent = _headless_agent()
    agent.astream = MagicMock(side_effect=lambda *_, **__: _async_iter(rounds.pop(0)))
    file_op_tracker = MagicMock()
    file_op_tracker.complete_with_message.return_value = None
    config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

    with (
        patch(
            "deepagents_code.client.non_interactive.dispatch_hook",
            new_callable=AsyncMock,
        ),
        patch("deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"),
        patch(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            return_value=None,
        ),
        patch(
            "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
        ) as mock_adapter,
    ):
        runtime_state.model_name = ""
        mock_adapter.validate_python.side_effect = lambda v: v
        await _run_agent_loop(
            agent, "task", config, Console(quiet=True), file_op_tracker, quiet=True
        )

    modes = [
        (type(call.args[0]).__name__, call.kwargs["durability"])
        for call in agent.astream.call_args_list
    ]
    assert modes == [("dict", "exit"), ("Command", "async")]


class TestMaxTurns:
    """Tests for max_turns parameter in _run_agent_loop."""

    async def test_user_prompt_stop_ends_headless_session_once(
        self,
        lifecycle_runtime: MagicMock,
    ) -> None:
        runtime = lifecycle_runtime
        runtime.configured_events.return_value = frozenset(
            {
                HookEvent.SESSION_START,
                HookEvent.USER_PROMPT_SUBMIT,
                HookEvent.SESSION_END,
            }
        )
        runtime.invoke = AsyncMock(
            side_effect=[
                SessionStartDecision(event=HookEvent.SESSION_START),
                UserPromptSubmitDecision(
                    event=HookEvent.USER_PROMPT_SUBMIT,
                    continue_processing=False,
                    stop_reason="blocked",
                ),
                SessionEndDecision(event=HookEvent.SESSION_END),
            ]
        )
        agent = MagicMock()

        with pytest.raises(ClientHookStopError, match="blocked"):
            await _run_agent_loop(
                agent,
                "secret",
                {"configurable": {"thread_id": "t1"}},
                Console(quiet=True),
                MagicMock(),
                quiet=True,
                hooks=_manager(runtime),
            )

        events = [call.args[0].event.event for call in runtime.invoke.await_args_list]
        assert events == [
            HookEvent.SESSION_START,
            HookEvent.USER_PROMPT_SUBMIT,
            HookEvent.SESSION_END,
        ]
        agent.astream.assert_not_called()

    async def test_suppressed_prompt_does_not_pin_skill(
        self,
        lifecycle_runtime: MagicMock,
    ) -> None:
        """A hook that drops the prompt also drops the skill it requested."""
        runtime = lifecycle_runtime
        runtime.configured_events.return_value = frozenset(
            {HookEvent.SESSION_START, HookEvent.USER_PROMPT_SUBMIT}
        )
        runtime.invoke = AsyncMock(
            side_effect=[
                SessionStartDecision(event=HookEvent.SESSION_START),
                UserPromptSubmitDecision(
                    event=HookEvent.USER_PROMPT_SUBMIT,
                    context=["Replacement context"],
                    suppress_original_prompt=True,
                ),
            ]
        )
        agent = _headless_agent()
        agent.astream = MagicMock(return_value=_async_iter([]))

        await _run_agent_loop(
            agent,
            "I'm invoking the skill `code-review`.",
            {"configurable": {"thread_id": "t1"}},
            Console(quiet=True),
            MagicMock(),
            quiet=True,
            hooks=_manager(runtime),
            skill_name="code-review",
        )

        stream_input = agent.astream.call_args.args[0]
        assert "pinned_skills" not in stream_input
        assert stream_input["messages"] == [
            {"role": "system", "content": "Replacement context"}
        ]

    @pytest.mark.parametrize(
        "summary_chunk",
        [
            (
                (),
                "messages",
                (
                    AIMessage(id="summary", content="summary"),
                    {"lc_source": "summarization"},
                ),
            ),
            ((), "custom", {"type": "summarization_started"}),
        ],
        ids=["streamed-summary", "nostream-start-event"],
    )
    async def test_compact_session_start_uses_active_model_before_continuation(
        self,
        lifecycle_runtime: MagicMock,
        summary_chunk: tuple[object, ...],
    ) -> None:
        runtime = lifecycle_runtime
        runtime.configured_events.return_value = frozenset(
            {HookEvent.SESSION_START, HookEvent.PRE_COMPACT}
        )
        runtime.invoke = AsyncMock(
            side_effect=[
                SessionStartDecision(event=HookEvent.SESSION_START),
                SessionStartDecision(event=HookEvent.SESSION_START),
            ]
        )
        chunks = [
            summary_chunk,
            (
                (),
                "messages",
                (AIMessage(id="answer", content="continued"), {}),
            ),
        ]
        agent = MagicMock()
        agent.astream = MagicMock(return_value=_async_iter(chunks))

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"),
        ):
            runtime_state.model_name = "test:model"
            runtime_state.model_provider = "test"
            await _run_agent_loop(
                agent,
                "question",
                {"configurable": {"thread_id": "t1"}},
                Console(quiet=True),
                MagicMock(),
                quiet=True,
                hooks=_manager(runtime),
            )

        invocations = [call.args[0] for call in runtime.invoke.await_args_list]
        assert [invocation.event.event for invocation in invocations] == [
            HookEvent.SESSION_START,
            HookEvent.SESSION_START,
        ]
        assert invocations[-1].event.model == "test:model"

    async def test_run_agent_loop_defaults_project_hooks_untrusted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Headless mode does not load project hooks without explicit trust."""
        monkeypatch.chdir(tmp_path)
        project_hooks = tmp_path / ".deepagents"
        project_hooks.mkdir()
        (project_hooks / "hooks.json").write_text(
            '{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo x"}]}]}}',
            encoding="utf-8",
        )
        agent = MagicMock()
        agent.astream = MagicMock(return_value=_async_iter([]))
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook",
            new_callable=AsyncMock,
        ):
            await _run_agent_loop(
                agent,
                "task",
                config,
                console,
                file_op_tracker,
                quiet=True,
            )

        _, kwargs = agent.astream.call_args
        # Untrusted workspaces omit project Stop handlers from the gate.
        assert "Stop" not in (kwargs["context"].get("hooks_server_events") or [])

    async def test_run_agent_loop_trusts_project_hooks_when_opted_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`--trust-project-hooks` loads repository hook handlers."""
        monkeypatch.chdir(tmp_path)
        project_hooks = tmp_path / ".deepagents"
        project_hooks.mkdir()
        (project_hooks / "hooks.json").write_text(
            '{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo x"}]}]}}',
            encoding="utf-8",
        )
        agent = MagicMock()
        agent.astream = MagicMock(return_value=_async_iter([]))
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook",
            new_callable=AsyncMock,
        ):
            await _run_agent_loop(
                agent,
                "task",
                config,
                console,
                file_op_tracker,
                quiet=True,
                trust_project_hooks=True,
            )

        _, kwargs = agent.astream.call_args
        assert "Stop" in (kwargs["context"].get("hooks_server_events") or [])

    async def test_run_agent_loop_ignores_persisted_project_hook_trust(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Trust remembered interactively must not opt a headless run in.

        The operator of a `dcode -n` run may never have seen the interactive
        prompt, so only the explicit flag may enable repository hooks.
        """
        from deepagents_code.hooks import trust as trust_module

        monkeypatch.chdir(tmp_path)
        project_hooks = tmp_path / ".deepagents"
        project_hooks.mkdir()
        (project_hooks / "hooks.json").write_text(
            '{"hooks":{"Stop":[{"hooks":[{"type":"command","command":"echo x"}]}]}}',
            encoding="utf-8",
        )
        store = tmp_path / "state" / "hooks_trust.json"
        monkeypatch.setattr(trust_module, "_default_store_path", lambda: store)
        assert trust_module.trust_project_hooks(tmp_path, store_path=store)

        agent = MagicMock()
        agent.astream = MagicMock(return_value=_async_iter([]))
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook",
            new_callable=AsyncMock,
        ):
            await _run_agent_loop(
                agent,
                "task",
                config,
                Console(quiet=True),
                MagicMock(),
                quiet=True,
            )

        _, kwargs = agent.astream.call_args
        assert "Stop" not in (kwargs["context"].get("hooks_server_events") or [])

    async def test_raises_after_user_limit(self) -> None:
        """HITLIterationLimitError is raised after max_turns HITL iterations."""
        agent = _make_looping_agent()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
            ) as mock_adapter,
        ):
            mock_settings.return_value = None
            runtime_state.model_name = ""
            mock_adapter.validate_python.side_effect = lambda v: v
            with pytest.raises(HITLIterationLimitError) as exc_info:
                await _run_agent_loop(
                    agent,
                    "task",
                    config,
                    console,
                    file_op_tracker,
                    quiet=True,
                    max_turns=1,
                )
        assert "--max-turns 1" in str(exc_info.value)

    async def test_error_message_names_user_flag(self) -> None:
        """Error message references --max-turns and tells the user how to fix it."""
        agent = _make_looping_agent()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
            ) as mock_adapter,
        ):
            mock_settings.return_value = None
            runtime_state.model_name = ""
            mock_adapter.validate_python.side_effect = lambda v: v
            with pytest.raises(HITLIterationLimitError) as exc_info:
                await _run_agent_loop(
                    agent,
                    "task",
                    config,
                    console,
                    file_op_tracker,
                    quiet=True,
                    max_turns=2,
                )
        msg = str(exc_info.value)
        assert "--max-turns 2" in msg
        assert "Increase --max-turns" in msg

    async def test_no_max_turns_uses_internal_default(self) -> None:
        """Omitting max_turns falls back to the internal safety default."""
        agent = _make_looping_agent()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
            ) as mock_adapter,
            patch("deepagents_code.client.non_interactive._MAX_HITL_ITERATIONS", 1),
        ):
            mock_settings.return_value = None
            runtime_state.model_name = ""
            mock_adapter.validate_python.side_effect = lambda v: v
            with pytest.raises(HITLIterationLimitError) as exc_info:
                await _run_agent_loop(
                    agent,
                    "task",
                    config,
                    console,
                    file_op_tracker,
                    quiet=True,
                    max_turns=None,
                )
        msg = str(exc_info.value)
        assert "internal safety default of 1" in msg

    async def test_max_turns_forwarded_from_run_non_interactive(self) -> None:
        """run_non_interactive passes max_turns through to _run_agent_loop."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new_callable=AsyncMock,
            ) as mock_loop,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            await run_non_interactive(message="task", max_turns=7)

        _, kwargs = mock_loop.call_args
        assert kwargs.get("max_turns") == 7

    async def test_honors_full_user_budget_before_raising(self) -> None:
        """With max_turns=N, exactly N agentic turns run before the guard trips.

        Pins the counting semantics: the initial stream is turn 1, each HITL
        resume adds one more turn, and the guard trips on the (N+1)-th call.
        Flipping the check from `>=` to `>` would allow N+1 astream calls.
        """
        agent = _make_looping_agent()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
            ) as mock_adapter,
        ):
            mock_settings.return_value = None
            runtime_state.model_name = ""
            mock_adapter.validate_python.side_effect = lambda v: v
            with pytest.raises(HITLIterationLimitError):
                await _run_agent_loop(
                    agent,
                    "task",
                    config,
                    console,
                    file_op_tracker,
                    quiet=True,
                    max_turns=3,
                )
        assert agent.astream.call_count == 3  # 1 initial + 2 HITL resumes = 3 turns

    async def test_tags_every_resume_round_but_not_the_initial_run(self) -> None:
        """Headless resumes carry the resume marker; the turn's first run does not.

        The tag is what lets LangSmith fold a headless approval turn's sibling
        root runs back together, and long auto-approval CI runs are where that
        matters most. Also pins that the base config is never tagged in place --
        reassigning instead of deriving would leak the marker onto the next
        turn's initial run.
        """
        agent = _make_looping_agent()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive._HITL_REQUEST_ADAPTER"
            ) as mock_adapter,
        ):
            mock_settings.return_value = None
            runtime_state.model_name = ""
            mock_adapter.validate_python.side_effect = lambda v: v
            with pytest.raises(HITLIterationLimitError):
                await _run_agent_loop(
                    agent,
                    "task",
                    config,
                    console,
                    file_op_tracker,
                    quiet=True,
                    max_turns=3,
                )

        configs = [call.kwargs["config"] for call in agent.astream.call_args_list]
        assert len(configs) == 3
        assert RESUME_TRACE_TAG not in configs[0].get("tags", [])
        for resume_config in configs[1:]:
            assert RESUME_TRACE_TAG in resume_config["tags"]
            assert resume_config["configurable"] == config["configurable"]
        assert "tags" not in config

    async def test_limit_hit_returns_exit_code_124(self) -> None:
        """run_non_interactive returns 124 when --max-turns is exhausted.

        A dedicated exit code (matching GNU `timeout`) lets CI distinguish
        budget exhaustion from generic failures, which still return 1.
        """
        looping_agent = _make_looping_agent()
        mock_server_proc = MagicMock()

        async def fake_run_agent_loop(*_args: Any, **_kwargs: Any) -> None:  # noqa: RUF029
            msg = "Exceeded 1 agentic turns (--max-turns 1)."
            raise HITLIterationLimitError(msg)

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new=fake_run_agent_loop,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(looping_agent, mock_server_proc, None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            result = await run_non_interactive(message="task", max_turns=1)

        assert result == 124


class TestRunStartupCommand:
    """Tests for `_run_startup_command` (`--startup-cmd`)."""

    async def test_uses_project_langsmith_environment_when_launch_value_absent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Headless startup commands receive project values, not dcode values."""
        import json

        import deepagents_code.config as config_mod

        (tmp_path / ".env").write_text("LANGSMITH_API_KEY=project-key\n")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(
            config_mod,
            "_GLOBAL_DOTENV_PATH",
            tmp_path / "missing-global.env",
        )
        launch = dict.fromkeys(config_mod._USER_LANGSMITH_ENV_VARS)
        carrier = json.dumps({"launch": launch, "user": dict(launch)})
        monkeypatch.setenv("LANGSMITH_API_KEY", "dcode-key")
        monkeypatch.setenv("DEEPAGENTS_CODE_LANGSMITH_API_KEY", "prefixed-key")
        monkeypatch.setenv(config_mod._USER_LANGSMITH_ENV_CARRIER, carrier)
        monkeypatch.setenv("STARTUP_TEST_UNRELATED", "preserved")
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(return_value=(b"startup-output\n", b""))
        mock_proc.returncode = 0
        mock_proc.pid = 12345
        buf = io.StringIO()
        console = Console(file=buf, width=200, highlight=False)

        with patch(
            "asyncio.create_subprocess_shell",
            return_value=mock_proc,
        ) as create_shell:
            await _run_startup_command("echo startup-output", console, quiet=False)

        child_env = create_shell.call_args.kwargs["env"]
        assert child_env["LANGSMITH_API_KEY"] == "project-key"
        assert child_env["STARTUP_TEST_UNRELATED"] == "preserved"
        assert config_mod._USER_LANGSMITH_ENV_CARRIER not in child_env
        assert not any(
            key.startswith("DEEPAGENTS_CODE_LANGSMITH_") for key in child_env
        )
        assert os.environ["LANGSMITH_API_KEY"] == "dcode-key"
        assert "startup-output" in buf.getvalue()

    async def test_cancellation_kills_process_group_on_posix(self) -> None:
        """Outer cancellation should still clean up the startup process group."""
        buf = io.StringIO()
        console = Console(file=buf, width=200, highlight=False)

        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(side_effect=asyncio.CancelledError())
        mock_proc.wait = AsyncMock()
        mock_proc.returncode = None
        mock_proc.pid = 12345
        mock_proc.kill = MagicMock()

        with (
            patch("asyncio.create_subprocess_shell", return_value=mock_proc),
            patch.object(sys, "platform", "darwin"),
            patch("os.getpgid", return_value=12345),
            patch("os.killpg") as mock_killpg,
            pytest.raises(asyncio.CancelledError),
        ):
            await _run_startup_command("sleep 999", console, quiet=False)

        mock_killpg.assert_called_once_with(12345, signal.SIGTERM)
        mock_proc.kill.assert_not_called()
        assert "timed out" not in buf.getvalue()

    async def test_timeout_escalates_to_sigkill_when_sigterm_ignored(self) -> None:
        """If SIGTERM + 5s wait also times out, SIGKILL must follow."""
        buf = io.StringIO()
        console = Console(file=buf, width=200, highlight=False)

        # First `communicate` raises TimeoutError (hit 60s limit).
        # First `wait` raises TimeoutError (hit 5s post-SIGTERM grace).
        # Second `wait` returns normally (post-SIGKILL reap).
        mock_proc = AsyncMock()
        mock_proc.communicate = AsyncMock(side_effect=TimeoutError())
        mock_proc.wait = AsyncMock(side_effect=[TimeoutError(), None])
        mock_proc.returncode = None
        mock_proc.pid = 12345
        mock_proc.kill = MagicMock()

        with (
            patch("asyncio.create_subprocess_shell", return_value=mock_proc),
            patch.object(sys, "platform", "darwin"),
            patch("os.getpgid", return_value=12345),
            patch("os.killpg") as mock_killpg,
        ):
            await _run_startup_command("sleep 999", console, quiet=False)

        assert mock_killpg.call_args_list == [
            call(12345, signal.SIGTERM),
            call(12345, signal.SIGKILL),
        ]
        mock_proc.kill.assert_not_called()
        assert "timed out" in buf.getvalue()


class TestRecordUsageFromMessageStats:
    """`_record_usage_from_message` threads the active provider into usage stats.

    Guards the wiring between `runtime_state.model_provider` and
    `SessionStats.record_request` — the per-model API is unit-tested in
    isolation elsewhere, but these confirm the call site actually forwards the
    configured provider.
    """

    def test_records_provider_from_settings(self) -> None:
        """Split input/output usage records the configured provider."""
        state = StreamState()
        message = AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
        )
        with (
            patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"),
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.42),
        ):
            runtime_state.model_name = "gpt-5.5"
            runtime_state.model_provider = "openai"
            _record_usage_from_message(message, state)

        model_stats = state.stats.per_model["openai", "gpt-5.5"]
        assert model_stats.input_tokens == 100
        assert model_stats.output_tokens == 50
        assert model_stats.cost_usd == pytest.approx(0.42)
        assert state.stats.total_cost_usd == pytest.approx(0.42)

    def test_records_provider_on_total_only_fallback(self) -> None:
        """Total-only usage (no split) still forwards the provider."""
        state = StreamState()
        message = AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 150,
            },
        )
        with patch("deepagents_code.client.non_interactive._resolve_shell_allow_list"):
            runtime_state.model_name = "gpt-5.5"
            runtime_state.model_provider = "openai"
            _record_usage_from_message(message, state)

        assert state.stats.per_model["openai", "gpt-5.5"].input_tokens == 150

    async def test_resume_replay_records_message_usage_once(self) -> None:
        """A completed message replayed after HITL counts as one request."""
        message = AIMessage(
            content="",
            id="request-1",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 50,
                "total_tokens": 150,
            },
            response_metadata={
                "model_name": "gpt-5.5",
                "model_provider": "openai",
            },
        )
        calls = 0
        captured_state: StreamState | None = None

        async def staged_stream(  # noqa: RUF029  # replaces the async stream seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            console: Console,
            file_op_tracker: FileOpTracker,
            _context: object,
        ) -> None:
            nonlocal calls, captured_state
            calls += 1
            captured_state = state
            _process_message_chunk((message, {}), state, console, file_op_tracker)
            if calls == 1:
                state.interrupt_occurred = True

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.25),
        ):
            await _run_agent_loop(
                MagicMock(),
                "run a command",
                {"configurable": {"thread_id": "t"}},
                Console(quiet=True),
                MagicMock(),
                quiet=True,
            )

        assert calls == 2
        assert captured_state is not None
        assert captured_state.stats.request_count == 1
        assert captured_state.stats.input_tokens == 100
        assert captured_state.stats.output_tokens == 50
        assert captured_state.stats.total_cost_usd == pytest.approx(0.25)


async def _async_iter(items: Sequence[object]) -> AsyncIterator[object]:  # noqa: RUF029
    """Create an async iterator from a list for testing."""
    for item in items:
        yield item


# ---------------------------------------------------------------------------
# tool.use / tool.result hook dispatch
# ---------------------------------------------------------------------------


class TestProcessAIMessageHooks:
    """Tests for tool.use hook dispatch in _process_ai_message."""

    def test_tool_use_dispatched_with_direct_args_in_quiet_mode(self) -> None:
        """tool.use fires with parsed args even when quiet mode suppresses output."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call",
                "name": "read_file",
                "id": "call-1",
                "index": 0,
                "args": {"path": "foo.py"},
            }
        ]
        state = StreamState(quiet=True)
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        mock_dispatch.assert_any_call(
            "tool.use",
            {
                "tool_name": "read_file",
                "tool_id": "call-1",
                "tool_args": {"path": "foo.py"},
            },
        )

    def test_tool_use_dispatched_after_split_args_complete(self) -> None:
        """tool.use waits for later args chunks before dispatching."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "execute",
                "id": "call-1",
                "index": 0,
                "args": '{"command": "uv run',
            },
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": None,
                "index": 0,
                "args": ' pytest"}',
            },
        ]
        state = StreamState(quiet=True)
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        mock_dispatch.assert_called_once_with(
            "tool.use",
            {
                "tool_name": "execute",
                "tool_id": "call-1",
                "tool_args": {"command": "uv run pytest"},
            },
        )

    def test_tool_use_waits_when_empty_chunk_precedes_real_args(self) -> None:
        """An empty first args chunk must not clobber later real args."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "write_file",
                "id": "call-1",
                "index": 0,
                "args": "",
            },
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": None,
                "index": 0,
                "args": '{"file_path": "notes.txt", ',
            },
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": None,
                "index": 0,
                "args": '"content": "hello"}',
            },
        ]
        state = StreamState(quiet=True)
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        mock_dispatch.assert_called_once_with(
            "tool.use",
            {
                "tool_name": "write_file",
                "tool_id": "call-1",
                "tool_args": {"file_path": "notes.txt", "content": "hello"},
            },
        )

    def test_tool_use_not_dispatched_when_no_name(self) -> None:
        """tool.use must not fire while a chunk has complete args but no name.

        Isolates the name guard: the args parse cleanly (so `parsed_args` is not
        `None`), leaving the missing name as the only thing blocking dispatch.
        """
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": "call-1",
                "index": 0,
                "args": {"path": "foo.py"},
            }
        ]
        state = StreamState()
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert not tool_use_calls

    def test_tool_use_not_dispatched_without_id(self) -> None:
        """tool.use waits for a tool id so tool.result can be correlated.

        Mirrors the interactive surface, which only dispatches once the id is
        known. Here the args parse cleanly and the name is present, leaving the
        missing id as the only thing blocking dispatch.
        """
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": None,
                "index": 0,
                "args": '{"path": "foo.py"}',
            }
        ]
        state = StreamState()
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert not tool_use_calls

    def test_tool_use_not_dispatched_for_text_blocks(self) -> None:
        """tool.use must not fire when the block is a text chunk, not a tool call."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [{"type": "text", "text": "hello"}]
        state = StreamState()
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        mock_dispatch.assert_not_called()

    def test_tool_use_dispatched_once_per_tool_call(self) -> None:
        """With two different tool calls, tool.use fires once each."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": "call-1",
                "index": 0,
                "args": {"path": "foo.py"},
            },
            {
                "type": "tool_call_chunk",
                "name": "write_file",
                "id": "call-2",
                "index": 1,
                "args": {"path": "bar.py", "content": "hello"},
            },
        ]
        state = StreamState()
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert len(tool_use_calls) == 2
        names = {c[0][1]["tool_name"] for c in tool_use_calls}
        assert names == {"read_file", "write_file"}

    def test_reused_tool_call_index_dispatches_for_later_turns(self) -> None:
        """A completed index-0 call must not suppress the next index-0 call."""
        first_msg = MagicMock(spec=AIMessage)
        first_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": "call-1",
                "index": 0,
                "args": {"path": "foo.py"},
            }
        ]
        second_msg = MagicMock(spec=AIMessage)
        second_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "write_file",
                "id": "call-2",
                "index": 0,
                "args": {"path": "bar.py", "content": "hello"},
            }
        ]
        state = StreamState()
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(first_msg, state, console)
            _process_ai_message(second_msg, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert tool_use_calls == [
            call(
                "tool.use",
                {
                    "tool_name": "read_file",
                    "tool_id": "call-1",
                    "tool_args": {"path": "foo.py"},
                },
            ),
            call(
                "tool.use",
                {
                    "tool_name": "write_file",
                    "tool_id": "call-2",
                    "tool_args": {"path": "bar.py", "content": "hello"},
                },
            ),
        ]
        assert state.tool_call_buffers == {}

    def test_redelivered_completed_tool_call_displays_once(self) -> None:
        """A redelivered completed call must not print another call line."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": "call-1",
                "index": 0,
                "args": {"path": "foo.py"},
            }
        ]
        state = StreamState()
        stream = io.StringIO()
        console = Console(file=stream, force_terminal=False, color_system=None)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(ai_msg, state, console)
            _process_ai_message(ai_msg, state, console)

        assert stream.getvalue().count("Calling tool: read_file") == 1
        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert len(tool_use_calls) == 1
        assert state.tool_call_buffers == {}
        assert state.displayed_tool_call_ids == {"call-1"}

        tool_msg = ToolMessage(
            content="ok",
            tool_call_id="call-1",
            name="read_file",
            status="success",
        )
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        _process_message_chunk((tool_msg, {}), state, console, file_op_tracker)

        assert state.displayed_tool_call_ids == set()

    def test_reused_index_after_malformed_dispatches_new_tool_use(self) -> None:
        """A reused streaming index after a malformed call still fires tool.use.

        Regression for the silent-drop bug: a malformed-complete call retained at
        index 0 (its args never parse, so its own tool.use is correctly skipped)
        must not poison a later well-formed call that reuses index 0 in a new
        message. The differing tool id resets the buffer so the second call's
        args parse and dispatch.
        """
        malformed = MagicMock(spec=AIMessage)
        malformed.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": "call-a",
                "index": 0,
                "args": "{bad json}",
            }
        ]
        good = MagicMock(spec=AIMessage)
        good.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": "call-b",
                "index": 0,
                "args": '{"path": "x.py"}',
            },
            {
                "type": "tool_call_chunk",
                "name": "write_file",
                "id": None,
                "index": 0,
                "args": "",
            },
        ]
        state = StreamState(quiet=True)
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(malformed, state, console)
            _process_ai_message(good, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert tool_use_calls == [
            call(
                "tool.use",
                {
                    "tool_name": "write_file",
                    "tool_id": "call-b",
                    "tool_args": {"path": "x.py"},
                },
            )
        ]

    def test_reused_index_with_delayed_id_dispatches_under_new_id(self) -> None:
        """A retained stale id must not claim the next call's parsed args.

        Regression for delayed-id providers: the new call's name and args can
        arrive on a reused index before its id. The stale id from the retained
        malformed call must be cleared until the replacement id arrives.
        """
        malformed = MagicMock(spec=AIMessage)
        malformed.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "read_file",
                "id": "call-a",
                "index": 0,
                "args": "{bad json}",
            }
        ]
        good = MagicMock(spec=AIMessage)
        good.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "write_file",
                "id": None,
                "index": 0,
                "args": '{"path": "x.py"}',
            },
            {
                "type": "tool_call_chunk",
                "name": None,
                "id": "call-b",
                "index": 0,
                "args": "",
            },
        ]
        state = StreamState(quiet=True)
        console = Console(quiet=True)

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_ai_message(malformed, state, console)
            _process_ai_message(good, state, console)

        tool_use_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.use"
        ]
        assert tool_use_calls == [
            call(
                "tool.use",
                {
                    "tool_name": "write_file",
                    "tool_id": "call-b",
                    "tool_args": {"path": "x.py"},
                },
            )
        ]


class TestProcessMessageChunkHooks:
    """Tests for tool.result hook dispatch in _process_message_chunk."""

    def test_tool_result_dispatched_for_error_status(self) -> None:
        """tool.error and tool.result fire when a tool call failed."""
        from langchain_core.messages import ToolMessage

        tool_msg = ToolMessage(
            content="Permission denied",
            tool_call_id="call-2",
            name="write_file",
            status="error",
        )
        state = StreamState()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_message_chunk((tool_msg, {}), state, console, file_op_tracker)

        assert mock_dispatch.call_args_list == [
            call("tool.error", {"tool_names": ["write_file"]}),
            call(
                "tool.result",
                {
                    "tool_name": "write_file",
                    "tool_id": "call-2",
                    "tool_args": {},
                    "tool_status": "error",
                    "tool_output": "Permission denied",
                },
            ),
        ]

    def test_tool_output_uses_formatter_for_structured_content(self) -> None:
        """tool_output is the formatted content, not a raw list repr.

        Regression guard for cross-surface parity: list/structured ToolMessage
        content (e.g. multimodal or MCP content blocks) must be run through the
        same formatter the interactive surface uses, so the two emit identical
        `tool_output` rather than extracted text here vs. a Python list repr.
        """
        from langchain_core.messages import ToolMessage

        content: list[Any] = [
            {"type": "text", "text": "line one"},
            {"type": "text", "text": "line two"},
        ]
        tool_msg = ToolMessage(
            content=content,
            tool_call_id="call-1",
            name="read_file",
            status="success",
        )
        state = StreamState()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_message_chunk((tool_msg, {}), state, console, file_op_tracker)

        payload = mock_dispatch.call_args[0][1]
        assert payload["tool_output"] == format_tool_message_content(tool_msg.content)
        # The raw list repr is what this surface used to emit; guard against it.
        assert payload["tool_output"] != str(tool_msg.content)

    def test_tool_result_not_dispatched_for_ai_message(self) -> None:
        """tool.result must not fire when the message is an AIMessage."""
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = []
        state = StreamState()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_message_chunk((ai_msg, {}), state, console, file_op_tracker)

        tool_result_calls = [
            c for c in mock_dispatch.call_args_list if c[0][0] == "tool.result"
        ]
        assert not tool_result_calls

    def test_unexpected_status_fails_closed_to_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An unexpected `ToolMessage.status` is logged and treated as error.

        Fail-closed so an audit hook is never told a non-successful tool
        succeeded; `tool.error` fires alongside the error `tool.result`.
        """
        tool_msg = MagicMock(spec=ToolMessage)
        tool_msg.tool_call_id = "call-9"
        tool_msg.name = "execute"
        tool_msg.status = "cancelled"
        tool_msg.content = "stopped"
        state = StreamState()
        console = Console(quiet=True)
        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with (
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ) as mock_dispatch,
            caplog.at_level("WARNING", logger="deepagents_code._tool_stream"),
        ):
            _process_message_chunk((tool_msg, {}), state, console, file_op_tracker)

        assert mock_dispatch.call_args_list == [
            call("tool.error", {"tool_names": ["execute"]}),
            call(
                "tool.result",
                {
                    "tool_name": "execute",
                    "tool_id": "call-9",
                    "tool_args": {},
                    "tool_status": "error",
                    "tool_output": "stopped",
                },
            ),
        ]
        assert any("Unexpected ToolMessage.status" in r.message for r in caplog.records)


class TestOrphanedToolResultHooks:
    """`_dispatch_orphaned_tool_result_hooks` closes tool.use with no result.

    Headless parity for the aborted-stream case: a `tool.use` whose `ToolMessage`
    never arrives (e.g. a provider error mid-tool) must still be closed with a
    terminal `tool.error`/`tool.result`, matching the TUI's cleanup paths.
    """

    async def test_run_agent_loop_logs_unemitted_buffers_at_stream_end(
        self, caplog
    ) -> None:
        """Both end-of-stream diagnostics fire for buffers that never emitted.

        Drives the real `_run_agent_loop` finally block: a buffer whose args never
        parse and one whose args parse but carry no id are left in
        `state.tool_call_buffers` at a clean stream end. Pins that the shared
        `count_unemitted_tool_calls` counts are wired to the correct log lines —
        a swap of the two counts, a deleted branch, or a garbled message fails
        here, none of which the helper-level unit test can catch.
        """

        async def seed(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            _console: object,
            _file_op_tracker: object,
            _context: object,
        ) -> None:
            unparsed = ToolCallBuffer()
            unparsed.ingest(name="f", tool_id="t1", args='{"a": ')  # never closes
            idless_parsed = ToolCallBuffer()
            idless_parsed.ingest(name="g", tool_id=None, args='{"b": 2}')
            state.tool_call_buffers["k1"] = unparsed
            state.tool_call_buffers["k2"] = idless_parsed

        with (
            patch("deepagents_code.client.non_interactive._stream_agent", new=seed),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            caplog.at_level("INFO", logger="deepagents_code.client.non_interactive"),
        ):
            await _run_agent_loop(
                MagicMock(),
                "hi",
                {"configurable": {"thread_id": "t"}},
                Console(quiet=True),
                MagicMock(),
                quiet=True,
            )

        assert any("arguments never parsed" in r.message for r in caplog.records)
        assert any("carried no tool-call id" in r.message for r in caplog.records)


class TestRunAgentLoopHITLReject:
    """Headless HITL reject closes the tool.use through the full resume cycle.

    The parity contract's headless reject route is "a rejection arrives as a
    synthetic `ToolMessage` handled by the normal result path." This drives that
    end-to-end through `_run_agent_loop`'s interrupt -> `Command(resume=...)` ->
    resumed-stream cycle, not just the `_process_message_chunk` unit, so the
    documented cross-surface guarantee is exercised as a loop.
    """

    async def test_resumed_reject_closes_tool_use_with_correlated_args(self) -> None:
        """Turn 1 fires tool.use; the resumed reject closes it with real args."""
        ai_chunk = MagicMock(spec=AIMessage)
        ai_chunk.content_blocks = [
            {
                "type": "tool_call_chunk",
                "name": "execute",
                "id": "call-1",
                "index": 0,
                "args": '{"command": "rm -rf /"}',
            }
        ]
        reject_msg = ToolMessage(
            content="Tool rejected by user",
            tool_call_id="call-1",
            name="execute",
            status="error",
        )
        calls = {"n": 0}

        async def staged_stream(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            console: Console,
            file_op_tracker: FileOpTracker,
            _context: object,
        ) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                # Turn 1: the model emits a tool call — the real gating fires
                # tool.use and records it in-flight — then the turn pauses on a
                # HITL interrupt.
                _process_ai_message(ai_chunk, state, console)
                state.interrupt_occurred = True
            else:
                # Resumed turn: the rejection streams back as a synthetic error
                # ToolMessage on the normal result path.
                _process_message_chunk(
                    (reject_msg, {}), state, console, file_op_tracker
                )

        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ) as mock_dispatch,
        ):
            await _run_agent_loop(
                MagicMock(),
                "run a command",
                {"configurable": {"thread_id": "t"}},
                Console(quiet=True),
                file_op_tracker,
                quiet=True,
            )

        events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
        # Exactly one tool.use, with the correlated args.
        use_payloads = [p for e, p in events if e == "tool.use"]
        assert use_payloads == [
            {
                "tool_name": "execute",
                "tool_id": "call-1",
                "tool_args": {"command": "rm -rf /"},
            }
        ]
        # The reject closes the tool.use: a co-fired tool.error plus an error
        # tool.result that carries the correlated args, not the uncorrelated
        # `{}` fallback, proving the resume drained the in-flight record.
        assert ("tool.error", {"tool_names": ["execute"]}) in events
        result_payloads = [p for e, p in events if e == "tool.result"]
        assert result_payloads == [
            {
                "tool_name": "execute",
                "tool_id": "call-1",
                "tool_args": {"command": "rm -rf /"},
                "tool_status": "error",
                "tool_output": "Tool rejected by user",
            }
        ]


class TestDrainWiring:
    """`run_non_interactive` awaits `drain_pending_hooks` in its `finally`.

    This is the headless half of the feature's guarantee that the final
    `tool.result` is not cancelled when `asyncio.run` tears the loop down. The
    drain must run on both the success and error return paths without replacing
    the computed exit code.
    """

    async def test_drains_pending_hooks_on_success(self) -> None:
        """The success path (exit 0) still awaits the drain."""
        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch(
                "deepagents_code.client.non_interactive.drain_pending_hooks",
                new_callable=AsyncMock,
            ) as mock_drain,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            result = await run_non_interactive(message="test", quiet=True)

        assert result == 0
        mock_drain.assert_awaited_once()

    async def test_drains_pending_hooks_on_error_and_preserves_exit_code(self) -> None:
        """An error return (exit 1) still awaits the drain, exit code intact."""
        mock_agent = _headless_agent()
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new_callable=AsyncMock,
                side_effect=OSError("boom"),
            ),
            patch(
                "deepagents_code.client.non_interactive.drain_pending_hooks",
                new_callable=AsyncMock,
            ) as mock_drain,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            result = await run_non_interactive(message="test", quiet=True)

        assert result == 1
        mock_drain.assert_awaited_once()

    async def test_drains_pending_hooks_on_keyboard_interrupt_130(self) -> None:
        """A Ctrl-C (exit 130) still awaits the drain, exit code intact.

        The unconditional `finally` drain must run on the KeyboardInterrupt path,
        not only success/OSError, so the final `tool.result` is not dropped when a
        user interrupts a headless run.
        """
        mock_agent = _headless_agent()
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new_callable=AsyncMock,
                side_effect=KeyboardInterrupt,
            ),
            patch(
                "deepagents_code.client.non_interactive.drain_pending_hooks",
                new_callable=AsyncMock,
            ) as mock_drain,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            result = await run_non_interactive(message="test", quiet=True)

        assert result == 130
        mock_drain.assert_awaited_once()

    async def test_drains_pending_hooks_on_iteration_limit_124(self) -> None:
        """A turn-budget hit (exit 124) still awaits the drain, exit code intact."""
        mock_agent = _headless_agent()
        mock_server_proc = MagicMock()

        with (
            patch(
                "deepagents_code.client.non_interactive.generate_thread_id",
                return_value="test-thread",
            ),
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.non_interactive.build_langsmith_thread_url",
                return_value=None,
            ),
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, mock_server_proc, None),
            ),
            patch(
                "deepagents_code.client.non_interactive._run_agent_loop",
                new_callable=AsyncMock,
                side_effect=HITLIterationLimitError("Exceeded 1 agentic turns."),
            ),
            patch(
                "deepagents_code.client.non_interactive.drain_pending_hooks",
                new_callable=AsyncMock,
            ) as mock_drain,
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            result = await run_non_interactive(message="test", quiet=True)

        assert result == 124
        mock_drain.assert_awaited_once()


class TestHeadlessUsageStats:
    """Test `[ui].show_usage_stats` gating in headless runs."""

    @staticmethod
    async def _run_headless(
        config_toml: str,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        quiet: bool = False,
    ) -> tuple[int, str]:
        """Run a headless session and report what teardown printed.

        Args:
            config_toml: Contents to write to the user config file.
            tmp_path: Directory to hold the config file.
            monkeypatch: Fixture used to redirect the config path.
            quiet: Whether to run as `dcode -x --quiet`.

        Returns:
            How many times the teardown rendered the usage table, and
            everything it passed to `console.print`. The second half is what
            distinguishes "the table was suppressed" from "teardown stopped
            early", which a count alone cannot.

        Raises:
            AssertionError: If the run did not reach teardown, which would let a
                zero count mean "never got there" rather than "suppressed".
        """
        config_path = tmp_path / "config.toml"
        config_path.write_text(config_toml, encoding="utf-8")
        monkeypatch.setattr(
            "deepagents_code.model_config.DEFAULT_CONFIG_PATH", config_path
        )

        mock_agent = _headless_agent()
        mock_agent.astream = MagicMock(return_value=_async_iter([]))
        mock_console = MagicMock(spec=Console)

        with (
            patch(
                "deepagents_code.client.non_interactive.Console",
                return_value=mock_console,
            ),
            patch(
                "deepagents_code.client.non_interactive.print_usage_table"
            ) as mock_table,
            patch(
                "deepagents_code.client.non_interactive._resolve_shell_allow_list"
            ) as mock_settings,
            patch(
                "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
                new_callable=AsyncMock,
                return_value=(mock_agent, MagicMock(), None),
            ),
        ):
            mock_settings.return_value = None
            mock_settings.has_tavily = False
            runtime_state.model_name = None

            return_code = await run_non_interactive(message="test", quiet=quiet)

        assert return_code == 0, (
            "run must reach teardown for the count to mean anything"
        )
        printed = "".join(
            str(call.args[0]) for call in mock_console.print.call_args_list if call.args
        )
        return mock_table.call_count, printed

    async def test_quiet_suppresses_the_table_even_when_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`--quiet` wins over an explicit opt-in.

        The gate is nested inside the `if not quiet:` block that also holds the
        completion line and the trace link. Hoisting it out would print a table
        in the middle of output a caller asked to keep clean, with every other
        test in this class still green.
        """
        count, printed = await self._run_headless(
            "[ui]\nshow_usage_stats = true\n", tmp_path, monkeypatch, quiet=True
        )
        assert count == 0
        # `--quiet` drops the completion line too, so its absence here is the
        # expected outcome rather than a broken teardown.
        assert "Task completed" not in printed


def test_ascii_headless_status_uses_ascii_glyphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = io.StringIO()
    console = Console(file=output, force_terminal=False, color_system=None)
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive.get_glyphs", lambda: ASCII_GLYPHS
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive.is_ascii_mode", lambda: True
    )

    _process_rubric_event(
        {"type": "rubric_evaluation_start", "iteration": 0},
        StreamState(thread_id="thread-1"),
        console,
    )
    spinner = _ConsoleSpinner._build_spinner("Working...")

    assert output.getvalue().isascii()
    assert ASCII_GLYPHS.hourglass in output.getvalue()
    assert spinner.frames == list(ASCII_GLYPHS.spinner_frames)


def test_reasoning_after_streamed_text_starts_on_a_new_terminal_line(
    console: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = io.StringIO()
    monkeypatch.setattr(sys, "stdout", terminal)
    monkeypatch.setattr(sys, "stderr", terminal)
    state = StreamState(show_reasoning=True)

    _process_ai_message(
        AIMessage(
            content=[
                {"type": "text", "text": "answer"},
                {"type": "reasoning", "reasoning": "follow-up"},
            ]
        ),
        state,
        console,
    )

    assert terminal.getvalue() == "answer\nReasoning:\nfollow-up"


async def test_reasoning_only_stream_ends_with_newline(
    console: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    class ReasoningOnlyAgent:
        async def astream(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[object]:
            yield (
                (),
                "messages",
                (AIMessage(content=[{"type": "reasoning", "reasoning": "solo"}]), {}),
            )

    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    state = StreamState(show_reasoning=True)

    await _stream_agent(
        ReasoningOnlyAgent(),
        {"messages": []},
        {},
        state,
        console,
        FileOpTracker(assistant_id="assistant"),
        {},
    )

    assert stderr.getvalue() == "Reasoning:\nsolo\n"
    assert state.reasoning_active is False


def test_reasoning_separator_stays_out_of_streamed_stdout(
    console: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    state = StreamState(show_reasoning=True)

    _process_ai_message(
        AIMessage(
            content=[
                {"type": "text", "text": "first"},
                {"type": "reasoning", "reasoning": "thinking"},
                {"type": "text", "text": "second"},
            ]
        ),
        state,
        console,
    )

    assert stdout.getvalue() == "firstsecond"
    assert stderr.getvalue() == "\nReasoning:\nthinking\n"


def test_visible_reasoning_defaults_off(
    console: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)

    _process_ai_message(
        AIMessage(content=[{"type": "reasoning", "reasoning": "hidden"}]),
        StreamState(),
        console,
    )

    assert stderr.getvalue() == ""


def test_visible_reasoning_is_opt_in_and_stays_out_of_final_answer(
    console: Console, monkeypatch: pytest.MonkeyPatch
) -> None:
    stdout = io.StringIO()
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    state = StreamState(show_reasoning=True)
    message = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "first"},
            {"type": "reasoning", "reasoning": " "},
            {"type": "reasoning", "reasoning": "second"},
            {"type": "reasoning", "reasoning": "\n"},
            {"type": "text", "text": "answer"},
            {"type": "reasoning", "reasoning": "third"},
            {"type": "non_standard", "value": {"type": "redacted_thinking"}},
            {"type": "tool_call", "name": "search", "args": {}, "id": None},
        ]
    )

    _process_ai_message(message, state, console)

    assert stdout.getvalue() == "answer\n"
    assert stderr.getvalue() == "Reasoning:\nfirst second\n\n\nReasoning:\nthird\n"
    assert state.reasoning_active is False
    assert state.full_response == ["answer"]


class TestRunAgentLoopRetryTeardown:
    """End-to-end reconciliation through `_run_agent_loop`."""

    async def test_clean_teardown_commits_attempt_with_lost_completion(
        self, tmp_path: Path
    ) -> None:
        """A successful stream preserves output when its completion event is lost."""
        transcripts = TranscriptStore(tmp_path / "transcripts")
        recorder = TranscriptRecorder(transcripts, "thread-1")

        async def staged_stream(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            console: Console,
            file_op_tracker: FileOpTracker,
            _context: object,
        ) -> None:
            state.transcript = recorder
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="start")),
                state,
                console,
                file_op_tracker,
            )
            _process_stream_chunk(
                ((), "messages", (AIMessage(id="m-1", content="kept"), {})),
                state,
                console,
                file_op_tracker,
            )

        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
        ):
            await _run_agent_loop(
                MagicMock(),
                "task",
                {"configurable": {"thread_id": "thread-1"}},
                Console(quiet=True),
                file_op_tracker,
                quiet=True,
            )

        assert recorder._attempts == {}
        main = transcripts.materialize("thread-1").path.read_text(encoding="utf-8")
        assert '"content":"kept"' in main

    async def test_no_stream_run_flushes_completed_tool_status_before_text(
        self,
    ) -> None:
        """A full no-stream run prints staged tool status ahead of the text."""
        stdout_buf = io.StringIO()
        console_output = io.StringIO()
        console = Console(file=console_output, force_terminal=False, color_system=None)

        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {"type": "text", "text": "done"},
            {
                "type": "tool_call",
                "name": "read_file",
                "id": "call-1",
                "index": 0,
                "args": {"path": "a.py"},
            },
        ]

        async def staged_stream(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            stream_console: Console,
            _file_op_tracker: FileOpTracker,
            _context: object,
        ) -> None:
            tracker = FileOpTracker(assistant_id="assistant")
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="start")),
                state,
                stream_console,
                tracker,
            )
            with patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ):
                _process_stream_chunk(
                    ((), "messages", (ai_msg, {})), state, stream_console, tracker
                )
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="complete")),
                state,
                stream_console,
                tracker,
            )

        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch.object(sys, "stdout", stdout_buf),
        ):
            await _run_agent_loop(
                MagicMock(),
                "task",
                {"configurable": {"thread_id": "t"}},
                console,
                file_op_tracker,
                quiet=False,
                stream=False,
            )

        # The completed attempt's status flushed at completion; the buffered
        # text flushed at end of run on stdout.
        assert (
            f"{get_glyphs().tool} Calling tool: read_file" in console_output.getvalue()
        )
        assert "done" in stdout_buf.getvalue()

    async def test_terminal_teardown_drops_uncommitted_transcript_scopes(
        self, tmp_path: Path
    ) -> None:
        """An attempt that never completes leaves no transcript records."""
        transcripts = TranscriptStore(tmp_path / "transcripts")
        recorder = TranscriptRecorder(transcripts, "thread-1")

        async def staged_stream(  # noqa: RUF029  # replaces the async _stream_agent seam
            _agent: object,
            _stream_input: object,
            _config: object,
            state: StreamState,
            console: Console,
            file_op_tracker: FileOpTracker,
            _context: object,
        ) -> None:
            state.transcript = recorder
            # An attempt opens, streams one message, then the stream aborts
            # (a terminal provider error after the retry budget is spent).
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="start")),
                state,
                console,
                file_op_tracker,
            )
            ai_msg = MagicMock(spec=AIMessage)
            ai_msg.content_blocks = [{"type": "text", "text": "partial"}]
            _process_stream_chunk(
                ((), "messages", (ai_msg, {})), state, console, file_op_tracker
            )
            abort = "stream aborted"
            raise RuntimeError(abort)

        file_op_tracker = MagicMock()
        file_op_tracker.complete_with_message.return_value = None

        with (
            patch(
                "deepagents_code.client.non_interactive._stream_agent",
                new=staged_stream,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
            ),
            pytest.raises(RuntimeError, match="stream aborted"),
        ):
            await _run_agent_loop(
                MagicMock(),
                "task",
                {"configurable": {"thread_id": "thread-1"}},
                Console(quiet=True),
                file_op_tracker,
                quiet=True,
            )

        # drop_uncommitted ran: the aborted attempt's staged message is gone.
        assert recorder._attempts == {}
        assert recorder._chunks == {}
        assert (
            transcripts.materialize("thread-1").path.read_text(encoding="utf-8") == ""
        )


class TestAttemptLifecycle:
    """Headless reconciliation of model_attempt/model_retry lifecycle events."""

    def test_attempt_lifecycle_stages_and_commits_root_transcript(
        self, tmp_path: Path
    ) -> None:
        """Messages inside a start/complete pair append once, on completion."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path)
        tracker = FileOpTracker(assistant_id="assistant")
        store = cast(
            "TranscriptStore", cast("TranscriptRecorder", state.transcript).runtime
        )

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "messages", (AIMessage(id="m-1", content="hi"), {})),
            state,
            console,
            tracker,
        )
        # Still staged: nothing materialized before the attempt completes.
        assert store.materialize("thread-1").path.read_text(encoding="utf-8") == ""
        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="complete")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="complete")),
            state,
            console,
            tracker,
        )

        assert state.active_attempts == {}
        materialized = store.materialize("thread-1")
        records = [
            line
            for line in materialized.path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(records) == 1
        assert "hi" in records[0]

    def test_correlated_root_retry_settles_tools_and_truncates_no_stream(
        self, tmp_path: Path
    ) -> None:
        """A known failed attempt discards staged transcript/tool data."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")
        store = cast(
            "TranscriptStore", cast("TranscriptRecorder", state.transcript).runtime
        )

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {"type": "text", "text": "partial "},
            {
                "type": "tool_call",
                "name": "execute",
                "id": "call-x",
                "index": 0,
                "args": {"command": "ls"},
            },
        ]
        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_stream_chunk(
                ((), "messages", (ai_msg, {})), state, console, tracker
            )
            # tool.use fired; the status line is staged, not printed.
            assert any(c[0][0] == "tool.use" for c in mock_dispatch.call_args_list)
            assert state.pending_tool_status_lines == [
                f"{get_glyphs().tool} Calling tool: execute"
            ]
            assert state.tool_call_buffers == {}  # parsed buffer popped
            assert "call-x" in state.in_flight_tool_calls

            _process_stream_chunk(
                (
                    (),
                    "custom",
                    _retry_event("call-1", 0, output_may_have_started=True),
                ),
                state,
                console,
                tracker,
            )

            events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
            assert ("tool.error", {"tool_names": ["execute"]}) in events
            assert (
                "tool.result",
                {
                    "tool_name": "execute",
                    "tool_id": "call-x",
                    "tool_args": {"command": "ls"},
                    "tool_status": "error",
                    "tool_output": "Model response interrupted before tool execution",
                },
            ) in events

        # Buffered text truncated to the attempt offset; staged status dropped.
        assert state.full_response == []
        assert state.pending_tool_status_lines == []
        assert state.in_flight_tool_calls == {}
        # Retired, not monotonic: the replay is a new call, so a provider that
        # reuses `call-x` must be able to fire a fresh `tool.use` for it rather
        # than have it suppressed while the tool really runs.
        assert state.emitted_tool_use_ids == set()
        assert state.displayed_tool_call_ids == set()
        assert state.active_attempts == {}
        # No retry boundary in --no-stream; the retry status still printed.
        printed = output.getvalue()
        assert "Retrying model request 1/5" in printed
        assert "incomplete" not in printed
        # The staged failed message never reached the transcript.
        assert store.materialize("thread-1").path.read_text(encoding="utf-8") == ""

    def test_duplicate_lifecycle_events_are_idempotent(self, tmp_path: Path) -> None:
        """Duplicate start/complete events neither restage nor double-commit."""
        console = Console(quiet=True)
        state = self._lifecycle_state(tmp_path)
        tracker = FileOpTracker(assistant_id="assistant")
        store = cast(
            "TranscriptStore", cast("TranscriptRecorder", state.transcript).runtime
        )

        start = ((), "custom", _attempt_event("call-1", 0, phase="start"))
        _process_stream_chunk(start, state, console, tracker)
        _process_stream_chunk(start, state, console, tracker)
        scope = state.active_attempts[()]
        assert (scope.call_id, scope.attempt) == ("call-1", 0)

        _process_stream_chunk(
            ((), "messages", (AIMessage(id="m-1", content="hi"), {})),
            state,
            console,
            tracker,
        )
        complete = ((), "custom", _attempt_event("call-1", 0, phase="complete"))
        _process_stream_chunk(complete, state, console, tracker)
        _process_stream_chunk(complete, state, console, tracker)

        records = (
            store.materialize("thread-1").path.read_text(encoding="utf-8").splitlines()
        )
        assert len([line for line in records if line]) == 1

    def test_duplicate_retry_event_is_a_no_op(self, tmp_path: Path) -> None:
        """Reconciling without a scope match must stay idempotent.

        The first retry deletes the scope, so a redelivered copy no longer
        matches one — and reconciliation is deliberately not gated on a match.
        Identity is tracked instead, so the duplicate changes nothing.
        """
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [{"type": "text", "text": "partial"}]
        _process_stream_chunk(((), "messages", (ai_msg, {})), state, console, tracker)
        for _ in range(3):
            _process_stream_chunk(
                (
                    (),
                    "custom",
                    _retry_event("call-1", 0, output_may_have_started=True),
                ),
                state,
                console,
                tracker,
            )

        assert state.full_response == []
        assert state.settled_attempts == {((), "call-1", 0)}

    def test_legacy_pre_output_retry_preserves_prior_model_output(self) -> None:
        """An old server's retry cannot have emitted text from the failed call."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = StreamState(thread_id="thread-1", stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [{"type": "text", "text": "complete step"}]
        _process_stream_chunk(((), "messages", (ai_msg, {})), state, console, tracker)
        _process_stream_chunk(
            ((), "custom", _retry_event(None, None)), state, console, tracker
        )

        # Legacy retries predate post-output retry support, so this text belongs
        # to an earlier successful model step and must not receive a boundary.
        assert state.full_response == ["complete step"]
        assert "Retrying model request 1/5" in output.getvalue()

    def test_lost_retry_event_still_reconciles_the_superseded_attempt(
        self, tmp_path: Path
    ) -> None:
        """A start for a new attempt with no retry event in between.

        `_emit_stream_event` logs and swallows writer faults, so the retry event
        can be lost in flight. The superseded attempt must still be rolled back
        in full, not just have its transcript staging dropped.
        """
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {"type": "text", "text": "partial"},
            {
                "type": "tool_call",
                "name": "execute",
                "id": "call-x",
                "index": 0,
                "args": '{"command": "ls"}',
            },
        ]
        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_stream_chunk(
                ((), "messages", (ai_msg, {})), state, console, tracker
            )
            assert state.pending_tool_status_lines
            assert "call-x" in state.in_flight_tool_calls

            # Attempt 1 starts with no `model_retry` for attempt 0.
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 1, phase="start")),
                state,
                console,
                tracker,
            )
            events = [c[0][0] for c in mock_dispatch.call_args_list]

        # Reconciled exactly as the retry path would: text truncated, staged
        # status dropped, tool hooks closed.
        assert state.full_response == []
        assert state.pending_tool_status_lines == []
        assert state.in_flight_tool_calls == {}
        assert "tool.error" in events
        assert state.active_attempts[()].attempt == 1

    def test_malformed_attempt_event_is_ignored(self, tmp_path: Path) -> None:
        """A malformed model_attempt opens no scope; usage stays unscoped."""
        console = Console(quiet=True)
        state = self._lifecycle_state(tmp_path)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", {"type": "model_attempt", "phase": "bogus"}),
            state,
            console,
            tracker,
        )

        assert state.active_attempts == {}
        assert state.attempt_buffer_offsets == {}

    def test_nested_lifecycle_stages_without_root_mutation(
        self, tmp_path: Path
    ) -> None:
        """A nested retry reconciles only the nested transcript scope."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path)
        tracker = FileOpTracker(assistant_id="assistant")
        store = cast(
            "TranscriptStore", cast("TranscriptRecorder", state.transcript).runtime
        )
        ns = ("tools:task",)

        _process_stream_chunk(
            (ns, "custom", _attempt_event("call-n", 0, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            (
                ns,
                "messages",
                (
                    AIMessage(id="n-1", content="nested partial"),
                    {"dcode_subagent_id": "agent-1"},
                ),
            ),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            (
                ns,
                "custom",
                _retry_event("call-n", 0, output_may_have_started=True),
            ),
            state,
            console,
            tracker,
        )

        # Nested retry printed no root status/boundary and kept root buffers.
        assert output.getvalue() == ""
        assert state.full_response == []
        assert state.pending_tool_status_lines == []
        assert () not in state.active_attempts
        assert ns not in state.active_attempts
        # The failed nested attempt's staged message was discarded.
        assert (
            store.materialize("thread-1", agent_id="agent-1").path.read_text(
                encoding="utf-8"
            )
            == ""
        )

        # A fresh attempt of the same call stages and commits cleanly.
        _process_stream_chunk(
            (ns, "custom", _attempt_event("call-n", 1, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            (
                ns,
                "messages",
                (
                    AIMessage(id="n-2", content="nested final"),
                    {"dcode_subagent_id": "agent-1"},
                ),
            ),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            (ns, "custom", _attempt_event("call-n", 1, phase="complete")),
            state,
            console,
            tracker,
        )
        nested_records = store.materialize("thread-1", agent_id="agent-1").path
        assert "nested final" in nested_records.read_text(encoding="utf-8")

    def test_new_call_commits_attempt_with_lost_completion(
        self, tmp_path: Path
    ) -> None:
        """A different call preserves output when only completion was lost."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")
        store = cast(
            "TranscriptStore", cast("TranscriptRecorder", state.transcript).runtime
        )

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "messages", (AIMessage(id="m-1", content="first"), {})),
            state,
            console,
            tracker,
        )
        state.pending_tool_status_lines.append("Calling tool from first call")

        # The completion for call-1 is lost, then a distinct model call starts.
        _process_stream_chunk(
            ((), "custom", _attempt_event("call-2", 0, phase="start")),
            state,
            console,
            tracker,
        )

        assert state.full_response == ["first"]
        assert state.pending_tool_status_lines == []
        assert "Calling tool from first call" in output.getvalue()
        assert "first" in store.materialize("thread-1").path.read_text(encoding="utf-8")
        assert state.active_attempts[()].call_id == "call-2"

    def test_no_stream_tool_status_flushes_on_attempt_complete(
        self, tmp_path: Path
    ) -> None:
        """Buffered mode prints tool status only after its attempt completes."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [
            {
                "type": "tool_call",
                "name": "read_file",
                "id": "call-9",
                "index": 0,
                "args": {"path": "a.py"},
            }
        ]
        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ):
            _process_stream_chunk(
                ((), "messages", (ai_msg, {})), state, console, tracker
            )
        assert "Calling tool" not in output.getvalue()

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="complete")),
            state,
            console,
            tracker,
        )
        assert f"{get_glyphs().tool} Calling tool: read_file" in output.getvalue()
        assert state.pending_tool_status_lines == []

    def test_no_stream_truncation_keeps_earlier_model_steps(
        self, tmp_path: Path
    ) -> None:
        """Truncation cuts to the attempt offset, not to the whole buffer.

        Every other buffered-mode test starts the attempt with an empty
        `full_response`, so the recorded offset is always 0 and
        `del full_response[offset:]` is indistinguishable from `clear()`. A
        multi-step turn makes them differ: the first step's text must survive
        the second step's retry.
        """
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        # An earlier, already-completed model step.
        first = MagicMock(spec=AIMessage)
        first.content_blocks = [{"type": "text", "text": "KEEP-ME"}]
        _process_stream_chunk(((), "messages", (first, {})), state, console, tracker)

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-2", 0, phase="start")),
            state,
            console,
            tracker,
        )
        assert state.attempt_buffer_offsets[(), "call-2", 0] == 1
        second = MagicMock(spec=AIMessage)
        second.content_blocks = [{"type": "text", "text": "DROP-ME"}]
        _process_stream_chunk(((), "messages", (second, {})), state, console, tracker)
        _process_stream_chunk(
            ((), "custom", _retry_event("call-2", 0)), state, console, tracker
        )

        assert state.full_response == ["KEEP-ME"]

    def test_retry_boundary_printed_when_streaming(self, tmp_path: Path) -> None:
        """Streaming mode marks the supersession instead of truncating."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        stdout_buf = io.StringIO()
        state = self._lifecycle_state(tmp_path, stream=True)
        tracker = FileOpTracker(assistant_id="assistant")

        with patch.object(sys, "stdout", stdout_buf):
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="start")),
                state,
                console,
                tracker,
            )
            ai_msg = MagicMock(spec=AIMessage)
            ai_msg.content_blocks = [{"type": "text", "text": "partial"}]
            _process_stream_chunk(
                ((), "messages", (ai_msg, {})), state, console, tracker
            )
            _process_stream_chunk(
                (
                    (),
                    "custom",
                    _retry_event("call-1", 0, output_may_have_started=True),
                ),
                state,
                console,
                tracker,
            )

        # Streaming output is irreversible, so the text stays and an explicit
        # boundary separates it from the replay. The trailing newline terminates
        # the partial line: response text goes to raw stdout with no newline of
        # its own, so without it Rich welds the boundary onto the last sentence.
        assert stdout_buf.getvalue() == "partial\n"
        assert state.full_response == ["partial"]
        printed = output.getvalue()
        assert "the output above is incomplete" in printed
        # The status line comes after the boundary, so "the output above" refers
        # to the model's text rather than to the status line itself.
        assert printed.index("the output above is incomplete") < printed.index(
            "Retrying model request 1/5"
        )

    def test_retry_without_output_discards_buffered_text(self, tmp_path: Path) -> None:
        """Buffered mode discards failed text even when no output escaped."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [{"type": "text", "text": "partial"}]
        _process_stream_chunk(((), "messages", (ai_msg, {})), state, console, tracker)
        _process_stream_chunk(
            ((), "custom", _retry_event("call-1", 0, output_may_have_started=False)),
            state,
            console,
            tracker,
        )

        # No output escaped, so the failed attempt is silently discarded.
        assert state.full_response == []
        assert "incomplete" not in output.getvalue()

    def test_reused_id_from_incomplete_tool_buffer_displays_replay(
        self, tmp_path: Path
    ) -> None:
        """Discarded partial args do not suppress the replay's tool line."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        def _tool_call_message(args: str) -> MagicMock:
            msg = MagicMock(spec=AIMessage)
            msg.content_blocks = [
                {
                    "type": "tool_call_chunk",
                    "name": "execute",
                    "id": "call-x",
                    "index": 0,
                    "args": args,
                }
            ]
            return msg

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "messages", (_tool_call_message('{"command":'), {})),
            state,
            console,
            tracker,
        )
        assert state.displayed_tool_call_ids == {"call-x"}
        assert state.in_flight_tool_calls == {}

        _process_stream_chunk(
            ((), "custom", _retry_event("call-1", 0)), state, console, tracker
        )
        assert state.displayed_tool_call_ids == set()

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 1, phase="start")),
                state,
                console,
                tracker,
            )
            _process_stream_chunk(
                ((), "messages", (_tool_call_message('{"command":"ls"}'), {})),
                state,
                console,
                tracker,
            )
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 1, phase="complete")),
                state,
                console,
                tracker,
            )

        assert output.getvalue().count("Calling tool: execute") == 1
        uses = [
            call for call in mock_dispatch.call_args_list if call.args[0] == "tool.use"
        ]
        assert len(uses) == 1

    def test_reused_tool_id_after_retry_fires_one_terminal_each(
        self, tmp_path: Path
    ) -> None:
        """A replay reusing the tool-call id gets its own use/result pair.

        The settled ids are retired from the monotonic sets, so the replay is a
        genuinely new call: one `tool.use` and one real `tool.result`, rather
        than a suppressed `tool.use` and a second terminal event for the id
        that was already closed as interrupted.
        """
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        def _tool_call_message() -> MagicMock:
            msg = MagicMock(spec=AIMessage)
            msg.content_blocks = [
                {
                    "type": "tool_call",
                    "name": "execute",
                    "id": "call-x",
                    "index": 0,
                    "args": '{"command": "ls"}',
                }
            ]
            return msg

        with patch(
            "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 0, phase="start")),
                state,
                console,
                tracker,
            )
            _process_stream_chunk(
                ((), "messages", (_tool_call_message(), {})), state, console, tracker
            )
            _process_stream_chunk(
                ((), "custom", _retry_event("call-1", 0)), state, console, tracker
            )
            # The replay reuses the provider's tool-call id.
            _process_stream_chunk(
                ((), "custom", _attempt_event("call-1", 1, phase="start")),
                state,
                console,
                tracker,
            )
            _process_stream_chunk(
                ((), "messages", (_tool_call_message(), {})), state, console, tracker
            )
            _process_stream_chunk(
                (
                    (),
                    "messages",
                    (
                        ToolMessage(
                            content="listing", tool_call_id="call-x", name="execute"
                        ),
                        {},
                    ),
                ),
                state,
                console,
                tracker,
            )
            calls = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]

        uses = [payload for name, payload in calls if name == "tool.use"]
        results = [payload for name, payload in calls if name == "tool.result"]
        # Two attempts, so two `tool.use` — not one suppressed by a stale id.
        assert len(uses) == 2
        assert len(results) == 2
        assert results[0]["tool_status"] == "error"
        # The replay's real result carries its parsed args, not `{}`.
        assert results[1]["tool_status"] == "success"
        assert results[1]["tool_args"] == {"command": "ls"}

    def test_uncorrelated_retry_marks_the_buffer_it_cannot_truncate(
        self, tmp_path: Path
    ) -> None:
        """An unknown failed attempt has no offset, so it marks the seam."""
        output = io.StringIO()
        console = Console(file=output, force_terminal=False, color_system=None)
        state = self._lifecycle_state(tmp_path, stream=False)
        tracker = FileOpTracker(assistant_id="assistant")

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        ai_msg = MagicMock(spec=AIMessage)
        ai_msg.content_blocks = [{"type": "text", "text": "partial"}]
        _process_stream_chunk(((), "messages", (ai_msg, {})), state, console, tracker)
        # A retry naming a different failed attempt than the active one.
        _process_stream_chunk(
            ((), "custom", _retry_event("call-1", 7, output_may_have_started=True)),
            state,
            console,
            tracker,
        )

        # No scope match means no recorded offset, so the failed text cannot be
        # found and removed. Carry the boundary into the buffer rather than
        # splicing partial and replayed text together with no marker at all.
        assert state.full_response == ["partial", f"\n{RETRY_BOUNDARY_LINE}\n"]
        assert "Retrying model request 1/5" in output.getvalue()
        assert () in state.active_attempts  # scope untouched

    def test_unscoped_usage_deduplicates_replayed_messages(self) -> None:
        """Without a lifecycle scope, replayed messages still count only once."""
        console = Console(quiet=True)
        state = StreamState(thread_id="thread-1")
        tracker = FileOpTracker(assistant_id="assistant")
        msg = AIMessage(
            id="msg-1",
            content="",
            usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            response_metadata={"model_name": "m", "model_provider": "p"},
        )

        _process_stream_chunk(((), "messages", (msg, {})), state, console, tracker)

        _process_stream_chunk(((), "messages", (msg, {})), state, console, tracker)

        assert state.stats.request_count == 1
        assert state.stats.input_tokens == 1
        assert state.stats.output_tokens == 1

    def test_usage_is_scoped_per_attempt(self) -> None:
        """A retry reusing the provider message ID records both attempts."""
        console = Console(quiet=True)
        state = StreamState(thread_id="thread-1")
        tracker = FileOpTracker(assistant_id="assistant")

        def usage_message(msg_id: str, tokens: int) -> AIMessage:
            return AIMessage(
                id=msg_id,
                content="",
                usage_metadata={
                    "input_tokens": tokens,
                    "output_tokens": 1,
                    "total_tokens": tokens + 1,
                },
                response_metadata={
                    "model_name": "test-model",
                    "model_provider": "test",
                },
            )

        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 0, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "messages", (usage_message("msg-1", 10), {})), state, console, tracker
        )
        _process_stream_chunk(
            ((), "custom", _retry_event("call-1", 0)), state, console, tracker
        )
        _process_stream_chunk(
            ((), "custom", _attempt_event("call-1", 1, phase="start")),
            state,
            console,
            tracker,
        )
        _process_stream_chunk(
            ((), "messages", (usage_message("msg-1", 20), {})), state, console, tracker
        )

        # The same provider message ID under a new attempt scope counts again
        # rather than being deduped as a replay.
        assert state.stats.request_count == 2

    def _lifecycle_state(self, tmp_path: Path, **kwargs: Any) -> StreamState:
        transcripts = TranscriptStore(tmp_path / "transcripts")
        return StreamState(
            thread_id="thread-1",
            transcript=TranscriptRecorder(transcripts, "thread-1"),
            **kwargs,
        )


def _attempt_event(call_id: str, attempt: int, *, phase: str) -> dict[str, Any]:
    """Build a model_attempt custom-stream payload."""
    return {
        "type": "model_attempt",
        "phase": phase,
        "call_id": call_id,
        "attempt": attempt,
    }


def _retry_event(
    call_id: str | None,
    failed_attempt: int | None,
    *,
    output_may_have_started: bool = False,
) -> dict[str, Any]:
    """Build a model_retry custom-stream payload."""
    from deepagents_code.model_retry import build_retry_event

    if call_id is None:
        return build_retry_event(1, 5)
    return build_retry_event(
        1,
        5,
        call_id=call_id,
        failed_attempt=failed_attempt,
        output_may_have_started=output_may_have_started,
    )


@pytest.mark.parametrize("metadata_fails", [False, True])
async def test_headless_uses_server_metadata_before_inference(
    metadata_fails: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _headless_agent()
    metadata = ModelMetadata("remote-model", "remote-provider", 12345)
    agent.aget_model_metadata = AsyncMock(
        return_value=metadata,
        side_effect=RuntimeError("Metadata unavailable") if metadata_fails else None,
    )
    server = MagicMock()
    monkeypatch.setattr(
        "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
        AsyncMock(return_value=(agent, server, None)),
    )
    monkeypatch.setattr(
        "deepagents_code.config.create_model",
        Mock(
            side_effect=AssertionError("Headless client constructed a provider model")
        ),
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive._resolve_shell_allow_list", lambda: None
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive.generate_thread_id", lambda: "thread"
    )

    def run_loop(*_args: object, **_kwargs: object) -> None:
        assert runtime_state.model_name == "remote-model"
        assert runtime_state.model_provider == "remote-provider"
        assert runtime_state.model_context_limit == 12345

    run = AsyncMock(side_effect=run_loop)
    monkeypatch.setattr("deepagents_code.client.non_interactive._run_agent_loop", run)
    code = await run_non_interactive(message="test", quiet=True, no_mcp=True)
    assert code == (1 if metadata_fails else 0)
    assert run.await_count == (0 if metadata_fails else 1)
    server.stop.assert_called_once()


async def test_headless_reports_mcp_tools_from_the_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless output reads the server's MCP result instead of rediscovering."""
    from io import StringIO

    from rich.console import Console as RichConsole

    from deepagents_code.launch_status import LaunchStatus, LaunchStatusSnapshot
    from deepagents_code.mcp_tools import MCPServerInfo, MCPToolInfo

    status = LaunchStatus()
    status.mcp_finished(
        [
            MCPServerInfo(
                name="docs",
                transport="http",
                tools=(MCPToolInfo("search", ""), MCPToolInfo("fetch", "")),
            )
        ]
    )
    agent = _headless_agent()
    agent.aget_launch_status = AsyncMock(
        return_value=LaunchStatusSnapshot.from_payload(status.snapshot())
    )
    monkeypatch.setattr(
        "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
        AsyncMock(return_value=(agent, MagicMock(), None)),
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive._resolve_shell_allow_list", lambda: None
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive.generate_thread_id", lambda: "thread"
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive._run_agent_loop", AsyncMock()
    )
    output = StringIO()
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive.Console",
        lambda **_kwargs: RichConsole(file=output, width=200),
    )

    code = await run_non_interactive(message="test", no_mcp=False)

    assert code == 0
    agent.aget_launch_status.assert_awaited_once()
    assert "Loaded 2 MCP tools" in output.getvalue()


async def test_failed_agent_stack_import_crashes_and_stops_the_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failed agent stack import ends the run as a failed module import does.

    The agent stack loads after the server spawn, so a broken install fails
    with a server already running. The run must raise the original error, not
    print a one-line report, and must stop the server that it spawned.
    """
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    process = MagicMock()
    # The fake server runs until it receives the stop signal.
    process.poll.side_effect = lambda: 0 if process.send_signal.called else None
    spawn = Mock(return_value=process)
    launch = "deepagents_code.client.launch"
    monkeypatch.setattr(
        f"{launch}.server_manager.tempfile.mkdtemp", Mock(return_value=str(runtime))
    )
    monkeypatch.setattr(
        f"{launch}.server_manager._scaffold_workspace",
        lambda work_dir: (work_dir / "langgraph.json").write_text("{}"),
    )
    monkeypatch.setattr(f"{launch}.server._find_free_port", Mock(return_value=12345))
    monkeypatch.setattr(f"{launch}.server.subprocess.Popen", spawn)
    # The fake process has no real pid, so teardown must not look up a group.
    monkeypatch.setattr(
        f"{launch}.server.os.getpgid", Mock(side_effect=ProcessLookupError)
    )
    monkeypatch.setattr(f"{launch}.server.wait_for_server_healthy", AsyncMock())
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive._resolve_shell_allow_list", lambda: None
    )
    monkeypatch.setattr(
        "deepagents_code.client.non_interactive._AGENT_STACK_MODULES",
        ("deepagents_code.missing_dependency",),
    )

    with pytest.raises(ModuleNotFoundError, match="missing_dependency"):
        await run_non_interactive(message="test", quiet=True, no_mcp=True)

    spawn.assert_called_once()
    process.send_signal.assert_called_once_with(signal.SIGTERM)
    process.wait.assert_called()


class TestHeadlessResume:
    """`run_non_interactive(resume=...)` continues an existing thread or exits 1."""

    @pytest.fixture
    def start_server(self, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        monkeypatch.setattr(
            "deepagents_code.client.headless_resume.resume_launch_model",
            AsyncMock(return_value="openai:thread-model"),
        )
        agent = _headless_agent()
        agent.aensure_thread = AsyncMock()
        agent.aget_state = AsyncMock(return_value=SimpleNamespace(values={}))
        agent.aresolve_model = AsyncMock(
            return_value=ModelMetadata("thread-model", "openai", context_limit=999)
        )
        agent.astream = MagicMock(return_value=_async_iter([]))
        start = AsyncMock(return_value=(agent, MagicMock(), None))
        monkeypatch.setattr(
            "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
            start,
        )
        monkeypatch.setattr(
            "deepagents_code.client.non_interactive._resolve_shell_allow_list",
            lambda: None,
        )
        monkeypatch.setattr(
            "deepagents_code.client.non_interactive.build_langsmith_thread_url",
            lambda _thread_id: None,
        )
        monkeypatch.setattr("deepagents_code.thread_ownership.ensure_owned", Mock())
        monkeypatch.setattr(
            "deepagents_code.sessions.thread_exists", AsyncMock(return_value=True)
        )
        return start

    @staticmethod
    def _target(monkeypatch: pytest.MonkeyPatch, **overrides: object) -> AsyncMock:
        fields: dict[str, Any] = {
            "thread_id": "t-1",
            "agent_name": "coder",
            "cwd": None,
            **overrides,
        }
        resolve = AsyncMock(return_value=ResumeTarget(**fields))
        monkeypatch.setattr(
            "deepagents_code.client.headless_resume.resolve_resume_target", resolve
        )
        return resolve

    @staticmethod
    def _request(
        *, adopt_agent: bool = True, adopt_model: bool = True
    ) -> ResumeRequest:
        return ResumeRequest("t-1", adopt_agent=adopt_agent, adopt_model=adopt_model)

    async def _run(self, **kwargs: Any) -> tuple[int, str, str]:
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(sys, "stdout", stdout), patch.object(sys, "stderr", stderr):
            code = await run_non_interactive(
                message="next step", quiet=True, no_mcp=True, **kwargs
            )
        return code, stdout.getvalue(), stderr.getvalue()

    async def test_missing_thread_exits_before_server_start(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        monkeypatch.setattr(
            "deepagents_code.client.headless_resume.resolve_resume_target",
            AsyncMock(side_effect=ResumeError("Thread 't-1' not found.")),
        )

        code, stdout, stderr = await self._run(resume=self._request())

        assert code == 1
        assert "Thread 't-1' not found." in stderr
        assert "Thread: " not in stderr
        assert stdout == ""
        start_server.assert_not_awaited()

    async def test_cancelled_startup_command_leaves_thread_unreserved(
        self,
        monkeypatch: pytest.MonkeyPatch,
        start_server: AsyncMock,
        tmp_path: Path,
    ) -> None:
        db = tmp_path / "sessions.db"
        monkeypatch.setattr("deepagents_code.sessions.get_db_path", lambda: db)
        monkeypatch.setattr(
            "deepagents_code.thread_ownership.ensure_owned", ensure_owned
        )
        monkeypatch.setattr(
            "deepagents_code.client.non_interactive._run_startup_command",
            AsyncMock(side_effect=asyncio.CancelledError),
        )
        self._target(monkeypatch)

        with pytest.raises(asyncio.CancelledError):
            await self._run(resume=self._request(), startup_cmd="sleep 60")

        assert held_lease("t-1", db_path=db) is None
        start_server.assert_not_awaited()

    async def test_resumed_run_releases_its_reservation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        start_server: AsyncMock,
        tmp_path: Path,
    ) -> None:
        db = tmp_path / "sessions.db"
        monkeypatch.setattr("deepagents_code.sessions.get_db_path", lambda: db)
        monkeypatch.setattr(
            "deepagents_code.thread_ownership.ensure_owned", ensure_owned
        )
        self._target(monkeypatch)
        held_during_run: list[bool] = []
        start_server.side_effect = lambda **_kwargs: (
            held_during_run.append(held_lease("t-1", db_path=db) is not None),
            start_server.return_value,
        )[1]

        code, _stdout, _stderr = await self._run(resume=self._request())

        assert code == 0
        assert held_during_run == [True]
        assert held_lease("t-1", db_path=db) is None

    async def test_other_directory_exits_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
        start_server: AsyncMock,
        tmp_path: Path,
    ) -> None:
        origin, here = tmp_path / "origin", tmp_path / "here"
        origin.mkdir()
        here.mkdir()
        monkeypatch.chdir(here)
        self._target(monkeypatch, cwd=str(origin))

        code, _stdout, stderr = await self._run(resume=self._request())

        assert code == 1
        assert "Run from that directory" in stderr
        start_server.assert_not_awaited()

    async def test_resumed_turn_continues_thread_with_its_agent_and_model(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        self._target(monkeypatch)
        agent = start_server.return_value[0]
        agent.aget_state.return_value = SimpleNamespace(
            values={
                "_model_spec": "openai:thread-model",
                "_model_params": {"temperature": 0},
                "rubric": "criteria from an earlier run",
            }
        )
        session_start = AsyncMock(
            return_value=SimpleNamespace(ok=True, stop_reason=None)
        )
        monkeypatch.setattr(HooksManager, "on_session_start", session_start)

        code, _stdout, stderr = await self._run(
            resume=self._request(), profile_override={"max_input_tokens": 10}
        )

        assert code == 0
        assert stderr.startswith("Thread: t-1\n")
        assert start_server.call_args.kwargs["assistant_id"] == "coder"
        stream_input = agent.astream.call_args.args[0]
        kwargs = agent.astream.call_args.kwargs
        assert kwargs["config"]["configurable"]["thread_id"] == "t-1"
        assert stream_input["rubric"] is None
        assert kwargs["context"]["model"] == "openai:thread-model"
        assert kwargs["context"]["model_params"] == {"temperature": 0}
        assert kwargs["context"]["profile_overrides"] == {"max_input_tokens": 10}
        assert kwargs["context"]["model_context_limit"] == 999
        from deepagents_code.hooks.models.domain import SessionStartCause

        assert session_start.call_args.args[0] is SessionStartCause.RESUME

    async def test_explicit_agent_and_model_win(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        self._target(monkeypatch, agent_name="coder")
        agent = start_server.return_value[0]
        agent.aget_state.return_value = SimpleNamespace(
            values={"_model_spec": "openai:thread-model"}
        )

        code, _stdout, _stderr = await self._run(
            resume=self._request(adopt_agent=False, adopt_model=False),
            assistant_id="reviewer",
        )

        assert code == 0
        assert start_server.call_args.kwargs["assistant_id"] == "reviewer"
        agent.aresolve_model.assert_not_awaited()
        assert "model" not in agent.astream.call_args.kwargs["context"]

    async def test_server_starts_with_the_thread_model(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        self._target(monkeypatch)

        code, _stdout, _stderr = await self._run(resume=self._request())

        assert code == 0
        assert start_server.call_args.kwargs["model_name"] == "openai:thread-model"

    async def test_model_flag_wins_over_the_thread_model_at_server_start(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        self._target(monkeypatch)

        code, _stdout, _stderr = await self._run(
            resume=self._request(adopt_model=False), model_name="openai:flag-model"
        )

        assert code == 0
        assert start_server.call_args.kwargs["model_name"] == "openai:flag-model"

    async def test_missing_model_exits_before_server_start(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        from deepagents_code.model_config import NoModelConfiguredError

        self._target(monkeypatch)
        monkeypatch.setattr(
            "deepagents_code.client.headless_resume.resume_launch_model",
            AsyncMock(side_effect=NoModelConfiguredError("No model configured.")),
        )

        code, stdout, stderr = await self._run(resume=self._request())

        assert code == 1
        assert "No model configured." in stderr
        assert stdout == ""
        start_server.assert_not_awaited()

    async def test_unrestorable_model_warns_and_uses_launch_model(
        self, monkeypatch: pytest.MonkeyPatch, start_server: AsyncMock
    ) -> None:
        self._target(monkeypatch)
        agent = start_server.return_value[0]
        agent.aget_state.return_value = SimpleNamespace(
            values={"_model_spec": "gone:model"}
        )
        agent.aresolve_model.side_effect = RuntimeError("unknown provider")

        code, _stdout, stderr = await self._run(resume=self._request())

        assert code == 0
        assert "could not restore this thread's model gone:model" in stderr
        assert "model" not in agent.astream.call_args.kwargs["context"]
