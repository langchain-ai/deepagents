"""Unit tests for textual_adapter functions."""

import asyncio
from asyncio import Future
from time import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage,
    get_notification_metadata,
)
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import ValidationError
from rich.console import Console

from deepagents_code import config as config_module, file_ops as file_ops_module
from deepagents_code._ask_user_types import (
    ASK_USER_ANSWERED_NO_RESULT_SUMMARY,
    ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY,
    ASK_USER_ANSWERED_SUMMARY,
    ASK_USER_CANCELLED_SUMMARY,
    ASK_USER_FAILED_SUMMARY,
    AskUserWidgetResult,
    Question,
)
from deepagents_code._session_stats import SessionStats
from deepagents_code._tracing import RESUME_TRACE_TAG
from deepagents_code.approval_mode import (
    APPROVAL_MODE_NAMESPACE,
    ApprovalMode,
    approval_mode_key,
)
from deepagents_code.auto_mode import USER_PROMPT_METADATA_KEY
from deepagents_code.client.non_interactive import (
    StreamState,
    _process_ai_message,
    _process_message_chunk,
)
from deepagents_code.config import ASCII_GLYPHS, UNICODE_GLYPHS, build_stream_config
from deepagents_code.hooks.client_lifecycle import ClientHookStopError
from deepagents_code.hooks.manager import HooksManager, PromptOutcome
from deepagents_code.hooks.models.domain import (
    HookEvent,
    PermissionEffect,
    PermissionRequestDecision,
)
from deepagents_code.hooks.permissions import PermissionPlan, permission_hook_outcome
from deepagents_code.tui.textual_adapter import (
    RubricEvaluationEnd,
    TextualUIAdapter,
    _AutoModeReviewEvent,
    _build_interrupted_ai_message,
    _dispatch_tool_result_hook,
    _format_rubric_details,
    _format_rubric_event,
    _handle_interrupt_cleanup,
    _interrupt_owned_tool_rows,
    _is_renderable_auto_mode_event,
    _parse_auto_mode_review_event,
    _read_mentioned_file,
    _tool_call_ids_from_current_turn,
    execute_task_textual,
)
from deepagents_code.tui.widgets.messages import (
    AppMessage,
    AssistantMessage,
    DiffMessage,
    ReasoningMessage,
    RubricResultMessage,
    SummarizationMessage,
    ToolCallMessage,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Mapping
    from contextlib import AbstractContextManager
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig

    from deepagents_code.app import TextualSessionState


def _session_state(
    *,
    thread_id: str = "thread-1",
    approval_mode: ApprovalMode | str = "manual",
    auto_approve: bool | None = None,
) -> TextualSessionState:
    """Build real session state so the adapter sees its full contract."""
    from deepagents_code.app import TextualSessionState

    return TextualSessionState(
        approval_mode=approval_mode,
        auto_approve=auto_approve,
        thread_id=thread_id,
    )


def _handlers_for(*events: HookEvent) -> AbstractContextManager[object]:
    """Make every `HooksManager` report handlers for exactly `events`."""
    return patch.object(
        HooksManager,
        "has_handlers",
        lambda _self, event: event in events,
    )


async def _mock_mount(_widget: object) -> bool:
    """Mock mount function for tests.

    Returns:
        Always `True`; the real mount reports whether the widget reached the
        screen, and callers that skip a fallback on a successful mount need
        this fake to say it did.
    """
    await asyncio.sleep(0)
    return True


def _mock_approval() -> Future[object]:
    """Mock approval function for tests."""
    future: Future[object] = Future()
    return future


def _noop_status(_: str) -> None:
    """No-op status callback for tests."""


def _apply_state_updates(updates: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply captured updates using the graph's message reducer."""
    state: dict[str, Any] = {"messages": []}
    for update in updates:
        state["messages"] = add_messages(state["messages"], update.get("messages", []))
        if "_context_tokens" in update:
            state["_context_tokens"] = update["_context_tokens"]
    return state


class TestInterruptCleanup:
    """Tests for interrupt cleanup token handling."""

    async def test_interrupt_cleanup_keeps_answered_ask_user_a_success(self) -> None:
        """Cancelling with an answered `ask_user` tracked must not fail that row.

        Ctrl+C between "user submits answers" and "the `ToolMessage` arrives"
        sweeps the row like any other pending tool. All three behaviors here are
        implemented separately and each fails silently on its own: the recovery
        `AIMessage` must omit the tool call (a duplicate `tool_use` surfaces as an
        opaque provider 400 turns later), the terminal hook must report the
        success the user earned rather than "Turn cancelled" — `ask_user` results
        double as authorization records — and no `tool.error` may claim the
        question failed. The hook body still says the result never arrived, so an
        audit consumer is not told the prompt completed.
        """
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_active_message=MagicMock(),
        )
        questions = [{"question": "Deploy to prod?"}]
        ask_widget = _make_tool_widget(
            "ask_user",
            {"questions": questions},
            deferred_success_output=ASK_USER_ANSWERED_SUMMARY,
        )
        adapter._current_tool_messages = {"ask-1": ask_widget}
        saved: list[Any] = []

        async def _record_update(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            saved.append(values)

        agent = SimpleNamespace(aupdate_state=_record_update)

        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            await _handle_interrupt_cleanup(
                adapter=adapter,
                agent=agent,
                config={"configurable": {"thread_id": "t-1"}},  # ty: ignore
                pending_text_by_namespace={(): "working on it"},
                captured_input_tokens=0,
                captured_output_tokens=0,
                turn_stats=SessionStats(),
                start_time=0.0,
            )

        events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
        assert [p for e, p in events if e == "tool.result"] == [
            {
                "tool_name": "ask_user",
                "tool_id": "ask-1",
                "tool_args": {"questions": questions},
                "tool_status": "success",
                "tool_output": ASK_USER_ANSWERED_NO_RESULT_SUMMARY,
            }
        ]
        assert "tool.error" not in [e for e, _ in events]
        # The recovery AIMessage keeps the partial text but not the tool call.
        recovered = [
            m
            for values in saved
            for m in values.get("messages", [])
            if getattr(m, "tool_calls", None) is not None
        ]
        assert len(recovered) == 1
        assert recovered[0].tool_calls == []
        assert adapter._current_tool_messages == {}

    async def test_terminal_hooks_dispatched_before_state_writes(self) -> None:
        """Terminal hooks are scheduled before the (possibly slow) state writes.

        On an interactive quit the graceful-exit drain in `app.py` snapshots the
        in-flight hook tasks right after cancelling the worker. If the terminal
        hooks fired only *after* `aupdate_state`'s awaited remote writes, a slow
        checkpointer could push them past that snapshot and they would be
        cancelled at loop teardown — a silent audit gap. Pin that every hook
        dispatch precedes the first state write.
        """
        order: list[str] = []

        async def _record_update(*_: Any, **__: Any) -> None:
            # A real remote state write awaits; the yield also mirrors how a slow
            # checkpointer would interleave with the scheduled hook tasks.
            await asyncio.sleep(0)
            order.append("aupdate_state")

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_active_message=MagicMock(),
        )
        tool_widget = _make_tool_widget("execute", {"command": "sleep 100"})
        adapter._current_tool_messages = {"call-1": tool_widget}
        agent = SimpleNamespace(aupdate_state=_record_update)

        def _record_dispatch(event: str, _payload: dict[str, Any]) -> None:
            order.append(f"dispatch:{event}")

        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget",
            side_effect=_record_dispatch,
        ):
            await _handle_interrupt_cleanup(
                adapter=adapter,
                agent=agent,
                config={"configurable": {"thread_id": "t-1"}},  # ty: ignore
                pending_text_by_namespace={},
                captured_input_tokens=0,
                captured_output_tokens=0,
                turn_stats=SessionStats(),
                start_time=0.0,
            )

        assert "dispatch:tool.result" in order
        assert "aupdate_state" in order
        first_state_write = order.index("aupdate_state")
        assert all(
            order.index(item) < first_state_write
            for item in order
            if item.startswith("dispatch:")
        )

    async def test_interrupt_stops_active_assistant_streams(self) -> None:
        """Interrupted streaming messages should not leave flush timers running."""
        sync_message_content = MagicMock()
        assistant_msg = SimpleNamespace(
            id="asst-1",
            _content="partial response",
            stop_stream=AsyncMock(),
        )
        assistant_messages = {(): assistant_msg}

        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
            sync_message_content=sync_message_content,
        )
        agent = SimpleNamespace(aupdate_state=AsyncMock())

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "partial response"},
            assistant_message_by_namespace=assistant_messages,
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assistant_msg.stop_stream.assert_awaited_once_with()
        sync_message_content.assert_called_once_with("asst-1", "partial response")
        assert assistant_messages == {}

    async def test_persisted_tool_request_is_not_appended_again(self) -> None:
        """A checkpointed streamed tool call must not be duplicated by cleanup."""
        from langchain_core.messages import AIMessage, HumanMessage

        calls: list[str] = []
        persisted = AIMessage(
            content="",
            id="assistant-1",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "execute",
                    "args": {"command": "sleep 120", "timeout": 130},
                }
            ],
        )
        state = SimpleNamespace(
            values={"messages": [HumanMessage(content="Run execute"), persisted]}
        )

        def cancel_runs(_config: object) -> None:
            calls.append("cancel")

        def get_state(_config: object) -> object:
            calls.append("get_state")
            return state

        def update_state(_config: object, _values: dict[str, Any]) -> None:
            calls.append("update")

        agent = SimpleNamespace(
            acancel_active_runs=AsyncMock(side_effect=cancel_runs),
            aget_state=AsyncMock(side_effect=get_state),
            aupdate_state=AsyncMock(side_effect=update_state),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {
            "call-1": _make_tool_widget(
                "execute", {"command": "sleep 120", "timeout": 130}
            )
        }
        config: RunnableConfig = {"configurable": {"thread_id": "t-1"}}

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config=config,
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert calls == ["cancel", "get_state", "update"]
        agent.aupdate_state.assert_awaited_once()
        saved = agent.aupdate_state.await_args.args[1]["messages"]
        assert all(not isinstance(message, AIMessage) for message in saved)

    async def test_fully_persisted_assistant_output_is_not_appended_again(self) -> None:
        """Checkpointed text and tool calls require only the interruption notice."""
        from langchain_core.messages import AIMessage

        state = SimpleNamespace(
            values={
                "messages": [
                    AIMessage(
                        content="I will run that.",
                        tool_calls=[{"id": "call-1", "name": "execute", "args": {}}],
                    )
                ]
            }
        )
        agent = SimpleNamespace(
            aget_state=AsyncMock(return_value=state),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {
            "call-1": _make_tool_widget("execute", {"command": "sleep 120"})
        }

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "I will run that."},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        agent.aupdate_state.assert_awaited_once()
        saved = agent.aupdate_state.await_args.args[1]["messages"]
        assert all(not isinstance(message, AIMessage) for message in saved)

    async def test_repeated_text_from_new_invocation_is_preserved(self) -> None:
        """Matching earlier text does not suppress unsaved output from a later call."""
        from langchain_core.messages import AIMessage

        state = SimpleNamespace(
            values={
                "messages": [
                    AIMessage(content="Let me check."),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "call-1", "name": "execute", "args": {}}],
                    ),
                ]
            }
        )
        agent = SimpleNamespace(
            aget_state=AsyncMock(return_value=state),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {
            "call-1": _make_tool_widget("execute", {"command": "sleep 120"})
        }

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "Let me check."},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        saved = agent.aupdate_state.await_args.args[1]["messages"]
        recovered = next(message for message in saved if isinstance(message, AIMessage))
        assert recovered.content == "Let me check."
        assert recovered.tool_calls == []

    async def test_checkpoint_read_failure_preserves_unsaved_output(self) -> None:
        """An indeterminate checkpoint read must not discard partial output."""
        from langchain_core.messages import AIMessage

        agent = SimpleNamespace(
            aget_state=AsyncMock(side_effect=RuntimeError("read failed")),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {
            "call-1": _make_tool_widget("execute", {"command": "sleep 120"})
        }

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "partial explanation"},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        agent.aupdate_state.assert_awaited_once()
        recovered = agent.aupdate_state.await_args.args[1]["messages"][0]
        assert isinstance(recovered, AIMessage)
        assert recovered.content == "partial explanation"
        assert [call["id"] for call in recovered.tool_calls] == ["call-1"]

    async def test_partial_text_survives_when_tool_request_was_persisted(self) -> None:
        """Only the checkpointed tool call is removed from mixed partial output."""
        from langchain_core.messages import AIMessage

        state = SimpleNamespace(
            values={
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "call-1", "name": "execute", "args": {}}],
                    )
                ]
            }
        )
        agent = SimpleNamespace(
            aget_state=AsyncMock(return_value=state),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {
            "call-1": _make_tool_widget("execute", {"command": "sleep 120"})
        }

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "partial explanation"},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        recovered = agent.aupdate_state.await_args_list[0].args[1]["messages"][0]
        assert recovered.content == "partial explanation"
        assert recovered.tool_calls == []

    async def test_interrupt_cancels_active_remote_runs_before_state_writes(
        self,
    ) -> None:
        """Remote runs should be interrupted before recovery state is persisted."""
        calls: list[str] = []

        # Sync side effects are fine: the AsyncMock wrapping them is awaitable,
        # and recording into `calls` is enough to assert relative ordering.
        def cancel_runs(_config: object) -> None:
            calls.append("cancel")

        def update_state(_config: object, _values: dict[str, Any]) -> None:
            calls.append("update")

        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        agent = SimpleNamespace(
            acancel_active_runs=AsyncMock(side_effect=cancel_runs),
            aupdate_state=AsyncMock(side_effect=update_state),
        )
        config: RunnableConfig = {"configurable": {"thread_id": "t-1"}}

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config=config,
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        agent.acancel_active_runs.assert_awaited_once_with(config)
        assert calls == ["cancel", "update"]

    async def test_chat_cancel_retains_conversation_interruption_recovery(
        self,
    ) -> None:
        """Ordinary chat cancellation still records and displays interruption."""
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            mounted.append(widget)
            await asyncio.sleep(0)
            return True

        agent = SimpleNamespace(aupdate_state=AsyncMock())
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        with patch(
            "deepagents_code.tui.textual_adapter.get_glyphs",
            return_value=UNICODE_GLYPHS,
        ):
            await _handle_interrupt_cleanup(
                adapter=adapter,
                agent=agent,
                config={"configurable": {"thread_id": "t-1"}},
                pending_text_by_namespace={(): "partial answer"},
                captured_input_tokens=10,
                captured_output_tokens=5,
                turn_stats=SessionStats(),
                start_time=0.0,
            )

        assert any(
            isinstance(widget, AppMessage)
            and str(widget._content)
            == f"{UNICODE_GLYPHS.square_filled} Interrupted by user"
            for widget in mounted
        )
        assert len(agent.aupdate_state.await_args_list) == 1
        updates = [call.args[1] for call in agent.aupdate_state.await_args_list]
        saved = _apply_state_updates(updates)
        assert len(saved["messages"]) == 2
        assert isinstance(saved["messages"][0], AIMessage)
        assert saved["messages"][0].content == "partial answer"
        assert isinstance(saved["messages"][1], HumanMessage)
        assert saved["messages"][1].content == (
            "[SYSTEM] Task interrupted by user. Previous operation was cancelled."
        )
        assert get_notification_metadata(saved["messages"][1]) == {
            "source": "task_interrupted"
        }
        assert saved["_context_tokens"] == 15

    async def test_disabled_recovery_does_not_save_state(self) -> None:
        """Non-conversation interrupts do not persist recovery messages or tokens."""
        agent = SimpleNamespace(aupdate_state=AsyncMock())
        mount_message = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={(): "partial answer"},
            captured_input_tokens=10,
            captured_output_tokens=5,
            turn_stats=SessionStats(),
            start_time=0.0,
            recover_interrupted_turn=False,
        )

        agent.aupdate_state.assert_not_awaited()
        mount_message.assert_not_awaited()

    async def test_remote_run_cancel_failure_does_not_skip_state_writes(self) -> None:
        """Interrupt cleanup remains best-effort when remote cancel fails."""
        agent = SimpleNamespace(
            acancel_active_runs=AsyncMock(side_effect=RuntimeError("down")),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        agent.acancel_active_runs.assert_awaited_once()
        agent.aupdate_state.assert_awaited_once()

    async def test_a_hosting_service_that_was_not_told_to_stop_is_said(self) -> None:
        """The turn was just shown as interrupted, and the service works on."""
        from deepagents_code.client.hosted_agent import HostedError
        from deepagents_code.tui.widgets.messages import ErrorMessage

        agent = SimpleNamespace(
            acancel_active_runs=AsyncMock(
                side_effect=HostedError("Elsewhere could not be told to stop.")
            ),
            aupdate_state=AsyncMock(),
        )
        mount_message = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        said = [
            str(call.args[0]._content)
            for call in mount_message.await_args_list
            if isinstance(call.args[0], ErrorMessage)
        ]
        assert said == ["Elsewhere could not be told to stop."]
        # The rest of the cleanup still runs.
        agent.aupdate_state.assert_awaited_once()

    @pytest.mark.parametrize("hosted", [True, False])
    async def test_a_hosting_services_state_is_not_read_back_on_interrupt(
        self, hosted: bool
    ) -> None:
        """The service keeps its own record and takes no state write."""
        from deepagents_code.client.hosted_agent import HostedAgent

        class _Elsewhere(HostedAgent):
            label = "Elsewhere"
            thread_url = describe = AsyncMock(return_value=None)
            unavailable_reason = external_events = MagicMock(return_value=None)

        agent: Any = _Elsewhere() if hosted else SimpleNamespace()
        agent.aget_state = AsyncMock(return_value=None)
        agent.aupdate_state = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert agent.aget_state.await_count == (0 if hosted else 1)

    @pytest.mark.parametrize("detached", [True, False])
    async def test_detaching_hosted_agent_leaves_ongoing_widgets_untouched(
        self, monkeypatch: pytest.MonkeyPatch, detached: bool
    ) -> None:
        """Exiting a hosted session must not flip running widgets to terminated.

        When the app closes (`agent.detach()`), the cloud run keeps going so
        ongoing tool rows, reasoning streams, and the spinner stay as they are
        and no "Interrupted by user" notice is mounted, while pending tool hooks
        still receive a terminal detach event. An explicit Esc/Ctrl+C interrupt
        (`detached=False`) still marks ongoing tools rejected.
        """
        from deepagents_code.client.hosted_agent import HostedAgent

        class _Elsewhere(HostedAgent):
            label = "Elsewhere"
            thread_url = describe = AsyncMock(return_value=None)
            unavailable_reason = external_events = MagicMock(return_value=None)

        agent: Any = _Elsewhere()
        if detached:
            agent.detach()
        agent.acancel_active_runs = AsyncMock(return_value=None)
        agent.aget_state = AsyncMock(return_value=None)
        agent.aupdate_state = AsyncMock()

        dispatched_tool_hooks: list[tuple[list[str], str]] = []

        def _record_terminal_hooks(
            tool_messages: dict[str, Any], tool_output: str
        ) -> list[str]:
            ids = list(tool_messages)
            dispatched_tool_hooks.append((ids, tool_output))
            return ids

        monkeypatch.setattr(
            "deepagents_code.tui.textual_adapter._dispatch_terminal_tool_result_hooks",
            _record_terminal_hooks,
        )

        mount_message = AsyncMock()
        set_spinner = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
            set_active_message=MagicMock(),
        )
        tool_widget = MagicMock()
        tool_widget.deferred_success_output = None
        tool_widget.tool_name = "execute"
        tool_widget._tool_name = "execute"
        tool_widget.args = {"command": "pytest"}
        tool_widget._args = {"command": "pytest"}
        adapter._current_tool_messages["call-1"] = tool_widget

        assistant_msg = MagicMock()
        assistant_msg.stop_stream = AsyncMock()
        reasoning_msg = MagicMock()
        reasoning_msg.stop_stream = AsyncMock()
        assistant_by_ns: dict[tuple, Any] = {(): assistant_msg}
        reasoning_by_ns: dict[tuple, Any] = {(): reasoning_msg}

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            assistant_message_by_namespace=assistant_by_ns,
            reasoning_message_by_namespace=reasoning_by_ns,
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        # In both modes the agent still gets a chance to drop local stream tasks
        # (for a detached hosted agent, `acancel_active_runs` leaves the cloud
        # run alone) and tracked widgets are cleared so the `finally` backstop
        # does not mark them errored.
        agent.acancel_active_runs.assert_awaited_once()
        assert adapter._current_tool_messages == {}
        assert assistant_by_ns == {}
        assert reasoning_by_ns == {}
        agent.aget_state.assert_not_awaited()

        if detached:
            assert dispatched_tool_hooks == [
                (["call-1"], "App detached while hosted run continues")
            ]
            agent.aupdate_state.assert_not_awaited()
            mount_message.assert_not_awaited()
            set_spinner.assert_not_awaited()
            tool_widget.set_rejected.assert_not_called()
            tool_widget.set_error.assert_not_called()
            assistant_msg.stop_stream.assert_not_awaited()
            reasoning_msg.stop_stream.assert_not_awaited()
        else:
            assert dispatched_tool_hooks == [(["call-1"], "Turn cancelled")]
            mount_message.assert_awaited_once()
            set_spinner.assert_awaited_once_with(None)
            tool_widget.set_rejected.assert_called_once()
            assistant_msg.stop_stream.assert_awaited_once()
            reasoning_msg.stop_stream.assert_awaited_once()

    async def test_remote_run_cancel_value_error_propagates(self) -> None:
        """A `ValueError` (missing `thread_id`) propagates instead of warning.

        It is a contract bug rather than a transient remote failure, so it must
        surface and the recovery-state write must be skipped.
        """
        agent = SimpleNamespace(
            acancel_active_runs=AsyncMock(side_effect=ValueError("missing thread_id")),
            aupdate_state=AsyncMock(),
        )
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        with pytest.raises(ValueError, match="missing thread_id"):
            await _handle_interrupt_cleanup(
                adapter=adapter,
                agent=agent,
                config={"configurable": {"thread_id": "t-1"}},
                pending_text_by_namespace={},
                captured_input_tokens=0,
                captured_output_tokens=0,
                turn_stats=SessionStats(),
                start_time=0.0,
            )

        agent.acancel_active_runs.assert_awaited_once()
        # The re-raise short-circuits before the recovery-state write, which
        # is what distinguishes it from the swallowed-transient-failure path.
        agent.aupdate_state.assert_not_awaited()

    async def test_local_agent_without_cancel_method_still_writes_state(self) -> None:
        """Local agents lack `acancel_active_runs`; cleanup must skip it cleanly."""
        agent = SimpleNamespace(aupdate_state=AsyncMock())
        assert not hasattr(agent, "acancel_active_runs")
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        agent.aupdate_state.assert_awaited_once()

    async def test_disables_tracing_during_state_save(self) -> None:
        """Interrupt-cleanup `aupdate_state` calls must run with tracing disabled.

        Interrupt state writes (partial AI message + cancellation notice) are
        internal recovery mechanics. Surfacing them as standalone `UpdateState`
        runs in LangSmith would add noise unrelated to user-visible agent activity.
        """
        from langsmith import get_tracing_context

        captured: list[object] = []

        async def _capture(*_args: object, **_kwargs: object) -> None:  # noqa: RUF029
            captured.append(get_tracing_context().get("enabled"))

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert captured, "aupdate_state was never called"
        assert all(v is False for v in captured), (
            f"tracing was not disabled: {captured}"
        )

    async def test_disables_tracing_when_interrupted_msg_present(self) -> None:
        """The combined recovery write remains suppressed from LangSmith traces."""
        from langsmith import get_tracing_context

        captured: list[object] = []

        async def _capture(*_args: object, **_kwargs: object) -> None:  # noqa: RUF029
            captured.append(get_tracing_context().get("enabled"))

        tool_widget = _make_tool_widget("read_file", {"path": "notes.txt"})

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {"call-1": tool_widget}

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert len(captured) == 1, f"expected 1 aupdate_state call, got {len(captured)}"
        assert all(v is False for v in captured), (
            f"tracing was not disabled: {captured}"
        )


class TestInterruptCleanupTokenPersist:
    """`_context_tokens` rides on the cancellation `aupdate_state` write."""

    async def test_includes_context_tokens_in_cancellation_update(self) -> None:
        """The cancellation HumanMessage write carries the latest token count."""
        captured: list[dict[str, Any]] = []

        async def _capture(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            captured.append(values)

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=4321,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert len(captured) == 1
        saved = _apply_state_updates(captured)
        assert saved["_context_tokens"] == 4321
        assert len(saved["messages"]) == 1
        assert isinstance(saved["messages"][0], HumanMessage)
        assert saved["messages"][0].content == (
            "[SYSTEM] Task interrupted by user. Previous operation was cancelled."
        )

    async def test_omits_context_tokens_when_no_usage_captured(self) -> None:
        """Zero tokens means we never saw `usage_metadata`; preserve the prior value."""
        captured: list[dict[str, Any]] = []

        async def _capture(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            captured.append(values)

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert len(captured) == 1
        saved = _apply_state_updates(captured)
        assert "_context_tokens" not in saved
        assert len(saved["messages"]) == 1
        assert isinstance(saved["messages"][0], HumanMessage)

    async def test_includes_context_tokens_for_output_only_turn(self) -> None:
        """Output-only AI turns (no input usage) still persist a count."""
        captured: list[dict[str, Any]] = []

        async def _capture(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            captured.append(values)

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=0,
            captured_output_tokens=500,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert len(captured) == 1
        assert captured[0]["_context_tokens"] == 500

    async def test_remote_agent_interrupt_write_carries_context_tokens(self) -> None:
        """Remote agents are not skipped on the interrupt-cleanup write.

        Locks in the deletion of the old `_persist_context_tokens` `RemoteAgent`
        short-circuit so a future refactor cannot silently re-introduce it.
        """
        from deepagents_code.client.remote_client import RemoteAgent

        captured: list[dict[str, Any]] = []

        async def _capture(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            captured.append(values)

        agent = MagicMock(spec=RemoteAgent)
        agent.aupdate_state = AsyncMock(side_effect=_capture)
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=1234,
            captured_output_tokens=88,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert isinstance(agent, RemoteAgent)
        assert len(captured) == 1
        assert captured[0]["_context_tokens"] == 1322

    async def test_partial_ai_message_and_tokens_share_one_update(self) -> None:
        """Interrupted output, notice, and token count are saved atomically."""
        captured: list[dict[str, Any]] = []

        async def _capture(_config: object, values: dict[str, Any]) -> None:  # noqa: RUF029
            captured.append(values)

        tool_widget = _make_tool_widget("read_file", {"path": "notes.txt"})

        agent = SimpleNamespace(aupdate_state=AsyncMock(side_effect=_capture))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        adapter._current_tool_messages = {"call-1": tool_widget}

        await _handle_interrupt_cleanup(
            adapter=adapter,
            agent=agent,
            config={"configurable": {"thread_id": "t-1"}},
            pending_text_by_namespace={},
            captured_input_tokens=7777,
            captured_output_tokens=0,
            turn_stats=SessionStats(),
            start_time=0.0,
        )

        assert len(captured) == 1
        saved = _apply_state_updates(captured)
        assert saved["_context_tokens"] == 7777
        assert len(saved["messages"]) == 2
        assert isinstance(saved["messages"][0], AIMessage)
        assert saved["messages"][0].tool_calls == [
            {
                "name": "read_file",
                "args": {"path": "notes.txt"},
                "id": "call-1",
                "type": "tool_call",
            }
        ]
        assert isinstance(saved["messages"][1], HumanMessage)
        assert saved["messages"][1].content == (
            "[SYSTEM] Task interrupted by user. Previous operation was cancelled."
        )


class TestBuildStreamConfig:
    """Tests for `build_stream_config` metadata construction."""

    def setup_method(self) -> None:
        """Clear the git lookup caches between tests."""
        config_module._git_branch_cache.clear()
        config_module._repo_metadata_cache.clear()

    @pytest.fixture(autouse=True)
    def _hermetic_git(self) -> Generator[None]:
        """Stub git/repo lookups so tests don't read the host repo's real `.git`.

        These tests assert on the identity/turn keys, not on git attribution, so
        pinning the repo/commit lookups keeps them deterministic in exported
        checkouts (e.g. a CI tarball with no `.git`).
        """
        with (
            patch.object(config_module, "_get_repository_metadata", return_value=None),
            patch.object(config_module, "_get_git_commit_sha", return_value=None),
        ):
            yield

    def test_coding_agent_identity_block_present(self) -> None:
        """The coding-agent-v1 identity block is stamped on every config."""
        from deepagents_code._version import __version__

        metadata = build_stream_config("t-id", assistant_id=None)["metadata"]
        assert metadata["ls_agent_purpose"] == "coding"
        assert metadata["ls_integration"] == "deepagents-code"
        assert metadata["ls_agent_runtime"] == "Deep Agents Code"
        assert metadata["ls_trace_schema_version"] == "coding-agent-v1"
        assert metadata["ls_integration_version"] == __version__
        assert metadata["ls_agent_runtime_version"] == __version__

    def test_scope_restricted_keys_not_emitted(self) -> None:
        """approval_policy / ls_subagent_* are never stamped trace-wide."""
        metadata = build_stream_config(
            "t-scope", assistant_id="agent", turn_id="t", turn_number=1
        )["metadata"]
        assert "approval_policy" not in metadata
        assert "ls_subagent_id" not in metadata
        assert "ls_subagent_type" not in metadata

    def test_dcode_agent_fields_present(self) -> None:
        """Selected dcode agent metadata should be present."""
        config = build_stream_config("t-456", assistant_id="my-agent")
        assert "assistant_id" not in config["metadata"]
        assert config["metadata"]["dcode_agent_name"] == "my-agent"
        assert config["metadata"]["agent_name"] == "my-agent"
        assert "updated_at" in config["metadata"]
        assert "cwd" in config["metadata"]

    def test_no_dcode_agent_fields_when_none(self) -> None:
        """Selected dcode agent fields should be absent when unset."""
        config = build_stream_config("t-789", assistant_id=None)
        metadata = config["metadata"]
        assert "assistant_id" not in metadata
        assert "dcode_agent_name" not in metadata
        assert "agent_name" not in metadata
        assert "updated_at" not in metadata
        assert "cwd" in metadata

    def test_no_dcode_agent_fields_when_empty_string(self) -> None:
        """Empty-string `assistant_id` should be treated as absent."""
        config = build_stream_config("t-000", assistant_id="")
        metadata = config["metadata"]
        assert "assistant_id" not in metadata
        assert "dcode_agent_name" not in metadata
        assert "agent_name" not in metadata
        assert "updated_at" not in metadata
        assert "cwd" in metadata

    def test_sandbox_type_included_when_set(self) -> None:
        """Sandbox type should appear in metadata when provided."""
        config = build_stream_config("t-sb", assistant_id=None, sandbox_type="daytona")
        assert config["metadata"]["sandbox_type"] == "daytona"

    def test_versions_contains_cli_version(self) -> None:
        """CLI version should always be present in metadata.lc_versions."""
        from deepagents_code._version import __version__

        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch("deepagents_code.config._get_deepagents_version", return_value=None),
        ):
            config = build_stream_config("t-ver", assistant_id=None)
        assert config["metadata"]["editable"] is False
        assert config["metadata"]["lc_versions"] == {"deepagents-code": __version__}

    def test_versions_marks_editable_cli_version(self) -> None:
        """Editable dcode installs should be visible in metadata.lc_versions."""
        from deepagents_code._version import __version__

        with (
            patch("deepagents_code.config._is_editable_install", return_value=True),
            patch("deepagents_code.config._get_deepagents_version", return_value=None),
        ):
            config = build_stream_config("t-editable", assistant_id=None)
        assert config["metadata"]["editable"] is True
        assert config["metadata"]["lc_versions"] == {
            "deepagents-code": f"{__version__}+editable"
        }

    def test_get_deepagents_version_maps_status_to_value(self) -> None:
        """Only a `resolved` status yields a version; other statuses map to None.

        The guard keys on `status`, not on the version string, so a non-resolved
        status must drop even a non-`None` version the resolver flagged as
        untrustworthy.
        """
        from deepagents_code.config import _get_deepagents_version

        with patch(
            "deepagents_code.extras_info.resolve_sdk_version",
            return_value=("1.2.3", "error"),
        ):
            assert _get_deepagents_version() is None

        _get_deepagents_version.cache_clear()
        with patch(
            "deepagents_code.extras_info.resolve_sdk_version",
            return_value=("1.2.3", "resolved"),
        ):
            assert _get_deepagents_version() == "1.2.3"

    def test_sdk_version_resolved_once_across_turns(self) -> None:
        """Repeated stream configs reuse one SDK version lookup.

        `build_stream_config` runs on every turn, and the lookup scans installed
        distributions, so it must not repeat per turn.
        """
        with patch(
            "deepagents_code.extras_info.resolve_sdk_version",
            return_value=("1.2.3", "resolved"),
        ) as resolver:
            for turn in range(3):
                config = build_stream_config(f"t-{turn}", assistant_id=None)
                assert config["metadata"]["dcode_client_deepagents_version"] == "1.2.3"
        resolver.assert_called_once()

    def test_versions_editable_with_resolved_sdk_version(self) -> None:
        """Editable suffix and SDK diagnostic version are populated independently."""
        from deepagents_code._version import __version__

        with (
            patch("deepagents_code.config._is_editable_install", return_value=True),
            patch(
                "deepagents_code.extras_info.resolve_sdk_version",
                return_value=("1.2.3", "resolved"),
            ),
        ):
            config = build_stream_config("t-editable-sdk", assistant_id=None)
        assert config["metadata"]["lc_versions"] == {
            "deepagents-code": f"{__version__}+editable"
        }
        assert config["metadata"]["dcode_client_deepagents_version"] == "1.2.3"

    def test_experimental_included_when_enabled(self) -> None:
        """Experimental runs should be identifiable in trace metadata."""
        with patch.dict("os.environ", {"DEEPAGENTS_CODE_EXPERIMENTAL": "true"}):
            config = build_stream_config("t-experimental", assistant_id=None)
        assert config["metadata"]["dcode_experimental"] is True

    def test_auto_approve_included_when_active(self) -> None:
        """YOLO (auto-approve) runs should be identifiable in trace metadata."""
        config = build_stream_config("t-yolo", assistant_id=None, auto_approve=True)
        assert config["metadata"]["dcode_auto_approve"] is True

    def test_term_program_included_when_set(self) -> None:
        """The launch terminal should be identifiable in trace metadata."""
        with patch.dict("os.environ", {"TERM_PROGRAM": "iTerm.app"}):
            config = build_stream_config("t-term", assistant_id=None)
        assert config["metadata"]["dcode_term_program"] == "iTerm.app"

    def test_skill_name_absent_by_default(self) -> None:
        """Ordinary turns should not carry skill attribution."""
        config = build_stream_config("t-no-skill", assistant_id=None)
        assert "ls_skill_name" not in config["metadata"]

    def test_skill_name_included_when_invoked(self) -> None:
        """Skill invocations should be identifiable in trace metadata."""
        config = build_stream_config(
            "t-skill", assistant_id=None, skill_name="code-review"
        )
        assert config["metadata"]["ls_skill_name"] == "code-review"


class TestGetGitBranch:
    """Tests for `_get_git_branch` caching."""

    def setup_method(self) -> None:
        """Clear the git-branch cache between tests."""
        config_module._git_branch_cache.clear()


class TestGetGitCommitSha:
    """Tests for `_get_git_commit_sha` freshness."""


class TestGetGitBranchOSError:
    """Tests for _get_git_branch when Path.cwd() raises OSError."""

    def setup_method(self) -> None:
        """Clear the git-branch cache between tests."""
        config_module._git_branch_cache.clear()


class TestBuildStreamConfigOSError:
    """Tests for build_stream_config when Path.cwd() raises OSError."""

    def setup_method(self) -> None:
        """Clear the git lookup caches between tests."""
        config_module._git_branch_cache.clear()
        config_module._repo_metadata_cache.clear()


class TestIsSummarizationChunk:
    """Tests for `_is_summarization_chunk` detection."""


class TestIsAutoModeClassifierChunk:
    """Tests for internal Auto mode classifier chunk detection."""


class TestIsRenderableAutoModeEvent:
    """Tests for standalone Auto control-state notice filtering."""

    @pytest.mark.parametrize("event", ["fallback", "warning"])
    def test_accepts_control_state_notice(self, event: str) -> None:
        payload = {"type": "auto_mode", "event": event, "reason": "state changed"}

        assert _is_renderable_auto_mode_event(payload, is_main_agent=True) is True

    @pytest.mark.parametrize("event", ["denial", "unavailable"])
    def test_rejects_tool_outcome_event(self, event: str) -> None:
        payload = {"type": "auto_mode", "event": event, "reason": "tool was denied"}

        assert _is_renderable_auto_mode_event(payload, is_main_agent=True) is False


class TestParseAutoModeReviewEvent:
    """Tests for strict Auto classifier lifecycle event validation."""

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "type": "auto_mode",
                "event": "review_completed",
                "batch_id": "batch-1",
                "tool_call_ids": ["call-1"],
            },
            {
                "type": "auto_mode",
                "event": "review_completed",
                "batch_id": "batch-1",
                "tool_call_ids": ["call-1"],
                "approved_tool_call_ids": ["call-2"],
            },
            {
                "type": "auto_mode",
                "event": "review_completed",
                "batch_id": "batch-1",
                "tool_call_ids": ["call-1"],
                "approved_tool_call_ids": ["call-1", "call-1"],
            },
        ],
    )
    def test_recovers_the_batch_from_a_malformed_completion(
        self, payload: object
    ) -> None:
        """Dropping a completion would strand paused rows, so recover instead."""
        event = _parse_auto_mode_review_event(payload, is_main_agent=True)

        assert event is not None
        assert event.recovered
        assert event.batch_id == "batch-1"
        assert event.tool_call_ids == ()
        assert event.approved_tool_call_ids == ()


class TestAutoModeReviewLifecycle:
    """Tests for targeted classifier progress transitions."""

    @staticmethod
    def _event(payload: dict[str, object]) -> _AutoModeReviewEvent:
        event = _parse_auto_mode_review_event(payload, is_main_agent=True)
        assert event is not None
        return event

    async def test_a_row_from_the_message_stream_pauses_and_resumes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The two streams must interleave the way the feature assumes.

        Rows are created when a tool-call buffer flushes on the `messages`
        stream, while lifecycle events arrive on `custom`. Every other test
        pre-populates `_current_tool_messages`, so nothing else catches a row
        that does not exist yet when `review_started` lands — the pause would
        silently no-op with the suite still green.
        """
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        transitions: list[str] = []
        for name in ("pause_running", "set_running"):
            original = getattr(ToolCallMessage, name)

            def record(
                self: ToolCallMessage,
                _original: Callable[[ToolCallMessage], None] = original,
                _name: str = name,
            ) -> None:
                transitions.append(f"{_name}:{self._status}")
                _original(self)

            monkeypatch.setattr(ToolCallMessage, name, record)

        chunks = [
            _tool_chunk(name="delete", args='{"file_path": "a.py"}', chunk_id="t1"),
            (
                (),
                "custom",
                {
                    "type": "auto_mode",
                    "event": "review_started",
                    "batch_id": "batch-1",
                    "tool_call_ids": ["t1"],
                },
            ),
            (
                (),
                "custom",
                {
                    "type": "auto_mode",
                    "event": "review_completed",
                    "batch_id": "batch-1",
                    "tool_call_ids": ["t1"],
                    "approved_tool_call_ids": ["t1"],
                },
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
        )

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
            turn_stats=SessionStats(),
        )

        rows = [msg for msg in mounted if isinstance(msg, ToolCallMessage)]
        assert len(rows) == 1
        # The row is set running as it mounts, so the pause has something to
        # act on. A row that did not exist yet would drop both calls, and a
        # pause that arrived before the mount would return early.
        assert transitions == [
            "set_running:pending",
            "pause_running:running",
            "set_running:pending",
        ]

    @staticmethod
    def _adapter_with_rows(
        monkeypatch: pytest.MonkeyPatch,
        tool_call_ids: list[str],
        *,
        spinner: AsyncMock | None = None,
    ) -> tuple[TextualUIAdapter, dict[str, MagicMock]]:
        """Build an adapter whose rows record their pause/resume calls."""
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=spinner or AsyncMock(),
        )
        running_mocks: dict[str, MagicMock] = {}
        for tool_call_id in tool_call_ids:
            row = ToolCallMessage("delete", {"file_path": f"{tool_call_id}.py"})
            running_mocks[tool_call_id] = MagicMock()
            monkeypatch.setattr(row, "pause_running", MagicMock())
            monkeypatch.setattr(row, "set_running", running_mocks[tool_call_id])
            adapter._current_tool_messages[tool_call_id] = row
        return adapter, running_mocks


class TestFormatRubricEvent:
    """Tests for rubric custom-stream event formatting."""

    @pytest.fixture(autouse=True)
    def _pin_unicode_glyphs(self) -> Generator[None]:
        """Pin Unicode glyphs so literal assertions hold on any terminal.

        `_format_rubric_event` resolves glyphs via `get_glyphs()`, which depends
        on charset detection. Pinning keeps these assertions deterministic in
        CI; `test_ascii_mode_degrades_to_ascii_glyphs` covers the ASCII path.
        """
        with patch(
            "deepagents_code.tui.textual_adapter.get_glyphs",
            return_value=UNICODE_GLYPHS,
        ):
            yield

    def test_max_iterations_reached_event(self) -> None:
        """The summary stays concise while details preserve goal recovery guidance."""
        event = {
            "type": "rubric_evaluation_end",
            "result": "max_iterations_reached",
            "explanation": "coverage is still missing",
            "criteria": [
                {
                    "name": "tests pass",
                    "passed": False,
                    "gap": "integration test failed",
                },
                {"name": "docs updated", "passed": True},
            ],
        }

        assert _format_rubric_event(event) == (
            "⚠ Acceptance criteria not yet satisfied (iteration limit reached)"
        )
        details = _format_rubric_details(event, goal_active=True)
        assert "coverage is still missing" in details
        assert "tests pass" in details
        assert "integration test failed" in details
        assert "The goal remains active" in details
        assert "`/goal <objective>`" in details
        assert "`/goal clear`" in details

    def test_invalid_rubric_and_grader_failure_details_recommend_next_steps(
        self,
    ) -> None:
        """Each terminal failure class should provide the relevant recovery action."""
        invalid = _format_rubric_details(
            {
                "result": "failed",
                "explanation": "The criteria contradict each other.",
            }
        )
        grader_error = _format_rubric_details(
            {"result": "grader_error", "explanation": "Provider timeout."}
        )

        assert "Review or replace the rubric" in invalid
        assert "Retry the check, or choose a different grader model." in grader_error

    def test_unknown_result_uses_generic_next_step(self) -> None:
        """An unrecognized terminal verdict falls back to a generic recovery step."""
        details = _format_rubric_details({"result": "something_new"})

        assert "Next step\nReview the grader details before continuing." in details

    def test_active_goal_max_iterations_details_offer_goal_commands(self) -> None:
        """An unfinished goal that hit the limit should point at goal recovery."""
        details = _format_rubric_details(
            {"result": "max_iterations_reached"},
            goal_active=True,
        )

        assert "The goal remains active" in details
        assert "`/goal clear`" in details

    def test_details_report_the_full_pass_fail_accounting(self) -> None:
        """Both verdicts render so a partial evaluation is visible as partial."""
        details = _format_rubric_details(
            {
                "result": "needs_revision",
                "criteria": [
                    {"name": "Reports infeasibility", "passed": True},
                    {"name": "Lists 15 shops", "passed": False, "gap": "Only 5."},
                    {"name": "Two sources each", "passed": False},
                ],
            }
        )

        assert (
            "Unmet criteria\n- Lists 15 shops\n  Only 5.\n- Two sources each" in details
        )
        assert "Satisfied criteria\n- Reports infeasibility" in details
        # The satisfied list comes first so the panel reads as an accounting of
        # the whole rubric rather than a list of defects.
        assert details.index("Satisfied criteria") < details.index("Unmet criteria")

    def test_criterion_without_a_boolean_verdict_is_listed_in_neither_section(
        self,
    ) -> None:
        """A missing or non-boolean `passed` must not be guessed either way."""
        details = _format_rubric_details(
            {
                "result": "needs_revision",
                "criteria": [
                    {"name": "No verdict"},
                    {"name": "Null verdict", "passed": None},
                    {"name": "Truthy non-bool", "passed": 1},
                ],
            }
        )

        assert "Unmet criteria" not in details
        assert "Satisfied criteria" not in details

    def test_all_criteria_passing_still_renders_on_a_failure_verdict(self) -> None:
        """A downgraded verdict has passing criteria but no failing ones."""
        details = _format_rubric_details(
            {
                "result": "needs_revision",
                "unverified": True,
                "criteria": [{"name": "compiles", "passed": True}],
            }
        )

        assert "Unmet criteria" not in details
        assert "Satisfied criteria\n- compiles" in details
        assert "could not account for every criterion" in details
        # The next step must not deny the criteria the same panel just listed.
        assert "nothing was confirmed" not in details
        assert "the full rubric was not verified" in details

    def test_unverified_verdict_reads_as_a_verification_gap(self) -> None:
        """A downgraded `satisfied` has no failing criteria to address."""
        event = {
            "type": "rubric_evaluation_end",
            "result": "needs_revision",
            "unverified": True,
            "explanation": "Grading was incomplete.",
            "criteria": [{"name": "compiles", "passed": True}],
        }

        assert _format_rubric_event(event) == (
            "↻ Acceptance criteria could not be verified"
        )
        details = _format_rubric_details(event)
        assert "Unmet criteria" not in details
        assert "Address every unmet criterion" not in details
        assert "could not account for every criterion" in details

    def test_unverified_max_iterations_marks_the_limit_and_the_gap(self) -> None:
        """The iteration-limit verdict keeps its suffix when nothing was verified."""
        event = {
            "type": "rubric_evaluation_end",
            "result": "max_iterations_reached",
            "unverified": True,
        }

        assert _format_rubric_event(event) == (
            "⚠ Acceptance criteria could not be verified (iteration limit reached)"
        )

    def test_verified_revision_keeps_the_unmet_criteria_wording(self) -> None:
        """Without `unverified`, confirmed defects still drive the next step."""
        event = {
            "type": "rubric_evaluation_end",
            "result": "needs_revision",
            "unverified": False,
            "criteria": [{"name": "tests pass", "passed": False}],
        }

        assert _format_rubric_event(event) == "↻ Acceptance criteria not yet satisfied"
        assert "Address every unmet criterion" in _format_rubric_details(event)


class _FakeAgent:
    """Minimal async stream agent used for adapter execution tests."""

    def __init__(self, chunks: list[tuple]) -> None:
        self._chunks = chunks

    async def aput_store_item(
        self,
        _namespace: tuple[str, ...],
        _key: str,
        _value: dict[str, Any],
    ) -> None:
        """Acknowledge approval-mode persistence."""

    async def astream(self, *_: Any, **__: Any) -> AsyncIterator[tuple[Any, ...]]:
        """Yield preconfigured stream chunks."""
        for chunk in self._chunks:
            yield chunk


class _RaisingAgent:
    """Async stream agent that yields chunks then raises mid-stream.

    Models a provider/transport failure (or a cancellation) partway through a
    turn, exercising the non-clean-exit paths of `execute_task_textual` where the
    `else`-branch (clean end) code never runs.
    """

    def __init__(self, chunks: list[tuple], error: BaseException) -> None:
        self._chunks = chunks
        self._error = error

    async def aput_store_item(
        self,
        _namespace: tuple[str, ...],
        _key: str,
        _value: dict[str, Any],
    ) -> None:
        """Acknowledge approval-mode persistence."""

    async def astream(self, *_: Any, **__: Any) -> AsyncIterator[tuple[Any, ...]]:
        """Yield the preconfigured chunks, then raise the configured error."""
        for chunk in self._chunks:
            yield chunk
        raise self._error


class _SequencedAgent:
    """Agent test double that returns a different stream per call."""

    def __init__(self, streams_by_call: list[list[tuple[Any, ...]]]) -> None:
        self._streams_by_call = streams_by_call
        self.stream_inputs: list[dict | Command] = []
        self.contexts: list[Any] = []
        self.configs: list[Any] = []
        self.store_items: list[tuple[tuple[str, ...], str, dict[str, Any]]] = []

    async def aput_store_item(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
    ) -> None:
        """Record store writes requested by `execute_task_textual`."""
        self.store_items.append((namespace, key, value))

    async def astream(
        self,
        stream_input: dict | Command,
        *_: Any,
        context: object = None,
        config: object = None,
        **__: Any,
    ) -> AsyncIterator[tuple[Any, ...]]:
        """Yield chunks for this invocation and record stream inputs/context.

        `execute_task_textual` mutates a single `context` dict in place across
        stream iterations (production reads the value at each call), so snapshot
        a copy here to capture the per-iteration state rather than aliasing the
        final mutation.
        """
        self.stream_inputs.append(stream_input)
        self.contexts.append(dict(context) if isinstance(context, dict) else context)
        self.configs.append(config)
        chunks = self._streams_by_call.pop(0) if self._streams_by_call else []
        for chunk in chunks:
            yield chunk


class _FailingApprovalStoreAgent(_SequencedAgent):
    """Agent test double whose approval-mode store writes fail."""

    async def aput_store_item(
        self,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, Any],
    ) -> None:
        """Raise while preserving the production store-writer signature."""
        _ = (namespace, key, value)
        msg = "approval-mode store unavailable"
        raise RuntimeError(msg)


class TestExecuteTaskTextualStreamCompletion:
    """Report only clean stream endings to the app."""

    async def test_retry_event_ignores_untrusted_status_markup(self) -> None:
        """Retry spinner text is rebuilt instead of parsing event-provided markup."""
        statuses: list[str | None] = []

        async def set_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
        )
        event = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 5,
            "message": "[/tmp/x]",
        }

        with patch(
            "deepagents_code.tui.textual_adapter.get_glyphs",
            return_value=ASCII_GLYPHS,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent([((), "custom", event)]),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert "Retrying model request 1/5" in statuses
        assert all("[/tmp/x]" not in status for status in statuses if status)

    async def test_hook_stop_after_clean_stream_calls_completion_callback(self) -> None:
        mount_message = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        callback = MagicMock()
        adapter._on_stream_complete = callback

        stop = ClientHookStopError("intentional stop")
        with patch.object(HooksManager, "notify", side_effect=stop):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent([]),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        message = mount_message.await_args_list[0].args[0]
        assert str(message._content) == f"Operation stopped by hook: {stop}"
        callback.assert_called_once_with()
        assert adapter.stream_completed

    async def test_cancel_during_render_closes_the_suspended_turn(self) -> None:
        closed_by = None

        class Agent(_FakeAgent):
            async def astream(
                self, *_: Any, **__: Any
            ) -> AsyncIterator[tuple[Any, ...]]:
                nonlocal closed_by
                try:
                    yield (
                        (),
                        "custom",
                        {
                            "type": "model_retry",
                            "attempt": 1,
                            "max_retries": 5,
                        },
                    )
                finally:
                    closed_by = asyncio.current_task()

        rendering = asyncio.Event()

        async def set_spinner(status: str | None) -> None:
            if status and "Retrying" in status:
                rendering.set()
                await asyncio.Event().wait()

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
        )
        with patch(
            "deepagents_code.tui.textual_adapter._handle_interrupt_cleanup",
            new_callable=AsyncMock,
        ) as cleanup:
            turn = asyncio.create_task(
                execute_task_textual(
                    user_input="hello",
                    agent=Agent([]),
                    assistant_id="assistant",
                    session_state=_session_state(auto_approve=False),
                    adapter=adapter,
                )
            )
            try:
                await asyncio.wait_for(rendering.wait(), timeout=5)
            finally:
                turn.cancel()
                await turn
        cleanup.assert_awaited_once()
        assert closed_by is turn

    async def test_interrupted_stream_skips_completion_callback(self) -> None:
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        callback = MagicMock()
        adapter._on_stream_complete = callback

        with patch(
            "deepagents_code.tui.textual_adapter._handle_interrupt_cleanup",
            new_callable=AsyncMock,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_RaisingAgent([], asyncio.CancelledError()),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        callback.assert_not_called()
        assert not adapter.stream_completed


class TestExecuteTaskTextualTurnMarkers:
    """End-to-end: turn markers advance and reach the stream config metadata."""

    async def test_hosted_turn_keeps_thread_and_turn_ids_without_local_trace_data(
        self,
    ) -> None:
        from deepagents_code.app import TextualSessionState
        from deepagents_code.client.hosted_agent import HostedAgent

        class _Hosted(_SequencedAgent, HostedAgent):
            label = "Elsewhere"
            thread_url = describe = AsyncMock(return_value=None)
            unavailable_reason = external_events = MagicMock(return_value=None)

        session = TextualSessionState(thread_id="thread-1")
        agent = _Hosted([[]])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=session,
            adapter=adapter,
        )

        assert agent.configs == [{"configurable": {"thread_id": "thread-1"}}]
        assert agent.contexts[0]["turn_id"]
        assert session.turn_number == 1

    async def test_turn_markers_flow_into_stream_config_and_advance(self) -> None:
        """A real session state advances turn markers into each turn's config.

        Guards the full wiring (`advance_turn` -> `build_stream_config` ->
        `astream` config) that the per-piece unit tests don't exercise together:
        a dropped `advance_turn()` call or mis-passed turn tuple would still pass
        those, but not this.
        """
        from deepagents_code.app import TextualSessionState

        session_state = TextualSessionState(thread_id="thread-1", auto_approve=True)
        agent = _SequencedAgent([[], []])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        # Stub git lookups so the captured metadata is deterministic.
        with (
            patch.object(config_module, "_get_repository_metadata", return_value=None),
            patch.object(config_module, "_get_git_commit_sha", return_value=None),
        ):
            await execute_task_textual(
                user_input="first",
                agent=agent,
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )
            await execute_task_textual(
                user_input="second",
                agent=agent,
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )

        first_meta = agent.configs[0]["metadata"]
        second_meta = agent.configs[1]["metadata"]
        assert first_meta["turn_number"] == 1
        assert second_meta["turn_number"] == 2
        assert first_meta["turn_id"]
        assert second_meta["turn_id"]
        assert first_meta["turn_id"] != second_meta["turn_id"]
        assert agent.contexts[0]["turn_id"] == first_meta["turn_id"]
        assert agent.contexts[1]["turn_id"] == second_meta["turn_id"]
        # The session's auto-approve mode is labeled onto every turn's trace.
        assert first_meta["dcode_auto_approve"] is True
        assert second_meta["dcode_auto_approve"] is True
        # The session state itself reflects the latest turn.
        assert session_state.turn_number == 2

    async def test_auto_approve_absent_from_stream_config_when_disabled(self) -> None:
        """A manual-approval session must not label its trace as auto-approve.

        Complements the positive case above: guards the TUI call site
        (`bool(session_state.auto_approve)` -> `build_stream_config`) against
        wiring that would stamp `dcode_auto_approve` regardless of the mode.
        """
        from deepagents_code.app import TextualSessionState

        session_state = TextualSessionState(thread_id="thread-1", auto_approve=False)
        agent = _SequencedAgent([[]])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        # Stub git lookups so the captured metadata is deterministic.
        with (
            patch.object(config_module, "_get_repository_metadata", return_value=None),
            patch.object(config_module, "_get_git_commit_sha", return_value=None),
        ):
            await execute_task_textual(
                user_input="first",
                agent=agent,
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )

        assert "dcode_auto_approve" not in agent.configs[0]["metadata"]

    async def test_skill_name_reaches_stream_config(self) -> None:
        """The TUI should attribute a skill invocation to the streamed trace."""
        from deepagents_code.app import TextualSessionState

        session_state = TextualSessionState(thread_id="thread-1", auto_approve=False)
        agent = _SequencedAgent([[]])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="review this",
            agent=agent,
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
            skill_name="code-review",
        )

        assert agent.configs[0]["metadata"]["ls_skill_name"] == "code-review"
        assert agent.stream_inputs[0]["pinned_skills"] == ["code-review"]
        assert agent.stream_inputs[0]["messages"][0]["content"] == "review this"


class TestExecuteTaskTextualClientLifecycle:
    async def test_user_prompt_hook_applies_context_and_suppression_once(self) -> None:
        agent = _SequencedAgent([[]])
        on_user_prompt = AsyncMock(
            return_value=PromptOutcome(
                context=("replacement context",),
                suppress_original_prompt=True,
            )
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with (
            _handlers_for(HookEvent.USER_PROMPT_SUBMIT),
            patch.object(HooksManager, "on_user_prompt", on_user_prompt),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ) as legacy,
        ):
            await execute_task_textual(
                user_input="secret prompt",
                skill_name="code-review",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(),
                adapter=adapter,
            )

        on_user_prompt.assert_awaited_once()
        stream_input = agent.stream_inputs[0]
        assert isinstance(stream_input, dict)
        assert "pinned_skills" not in stream_input
        assert stream_input["messages"] == [
            {"role": "system", "content": "replacement context"}
        ]
        assert not any(
            call.args and call.args[0] in {"session.start", "user.prompt"}
            for call in legacy.await_args_list
        )


class TestExecuteTaskTextualAutoApproveInput:
    """Auto-approve must ride on run context, never a first-turn `Command`."""

    async def test_pre_enabled_auto_approve_uses_plain_dict_and_context(self) -> None:
        """A fresh turn sends a plain dict input; auto-approve rides on context.

        A first-turn `Command(update=...)` is rebuilt with `goto=None` by the
        LangGraph API server's `map_cmd`, crashing `_control_branch` on a fresh
        thread. The flag must travel via run context instead.
        """
        agent = _SequencedAgent([[]])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hi",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        stream_input = agent.stream_inputs[0]
        assert not isinstance(stream_input, Command)
        assert stream_input["goal_criteria_request"] is None
        user_message = stream_input["messages"][0]
        assert user_message["role"] == "user"
        assert user_message["content"] == "hi"
        metadata = user_message["additional_kwargs"][USER_PROMPT_METADATA_KEY]
        assert metadata["literal_user_text"] == "hi"
        assert metadata["referenced_paths"] == []
        assert agent.contexts[0]["auto_approve"] is True
        assert agent.contexts[0]["approval_mode"] == "yolo"
        assert agent.contexts[0]["thread_id"] == "thread-1"
        key = approval_mode_key("thread-1")
        assert agent.contexts[0]["approval_mode_key"] == key
        assert agent.store_items == [(APPROVAL_MODE_NAMESPACE, key, {"mode": "yolo"})]

    async def test_live_approval_write_failure_fails_closed_context(self) -> None:
        """A failed live-mode write must not reuse a stale approval key."""
        agent = _FailingApprovalStoreAgent([[]])
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state = _session_state(auto_approve=True)

        with pytest.raises(
            RuntimeError, match="Manual approval mode could not be persisted"
        ):
            await execute_task_textual(
                user_input="hi",
                agent=agent,
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )

        assert agent.stream_inputs == []
        assert agent.store_items == []
        assert session_state.approval_mode is ApprovalMode.MANUAL
        assert session_state.approval_mode_key is None

    @pytest.mark.parametrize("use_async_callback", [True, False])
    async def test_mid_turn_auto_approve_all_propagates_to_resume_context(
        self,
        use_async_callback: bool,
    ) -> None:
        """Choosing "auto-approve all" mid-turn flips the resuming stream's context.

        Iteration 1 interrupts for approval, the user picks `auto_approve_all`,
        and the per-iteration context refresh re-reads
        `session_state.auto_approve` so iteration 2 (the resume) carries
        `auto_approve=True`. Guards against hoisting the refresh out of the
        stream loop (which would leave the first-iteration value frozen and keep
        interrupting the rest of the turn).

        Because it is the one test that really drives two stream rounds through
        `execute_task_textual`, it also owns the TUI call site's resume-trace
        coverage: the initial round untagged, the resume tagged, and the turn
        grouping keys identical across both. Keep those assertions here unless
        they move to a test that also runs two rounds.

        Parametrized over an async and a sync `on_auto_approve_enabled` callback
        to cover the `Awaitable[None] | None` union the adapter awaits only when
        the result is non-`None`.
        """
        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "auto_approve_all"})
            return future

        callback_seen: list[bool] = []

        session_state = _session_state(approval_mode=ApprovalMode.MANUAL)
        on_auto_approve_enabled: Callable[[], Awaitable[bool] | bool]
        if use_async_callback:

            async def _async_callback() -> bool:
                await asyncio.sleep(0)
                callback_seen.append(True)
                session_state.approval_mode = ApprovalMode.AUTO
                return True

            on_auto_approve_enabled = _async_callback
        else:

            def _sync_callback() -> bool:
                callback_seen.append(True)
                session_state.approval_mode = ApprovalMode.AUTO
                return True

            on_auto_approve_enabled = _sync_callback

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
            on_auto_approve_enabled=on_auto_approve_enabled,
        )

        await execute_task_textual(
            user_input="hi",
            agent=agent,
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        # Two stream iterations: the initial turn and the resume after the
        # decision. The flag must flip between them, not stay frozen.
        assert len(agent.contexts) == 2
        initial_config, resume_config = agent.configs
        assert RESUME_TRACE_TAG not in initial_config.get("tags", [])
        assert RESUME_TRACE_TAG in resume_config["tags"]
        initial_metadata = initial_config["metadata"]
        resume_metadata = resume_config["metadata"]
        assert initial_metadata["thread_id"] == "thread-1"
        assert initial_metadata["turn_id"]
        assert initial_metadata["turn_number"] == 1
        assert resume_metadata["thread_id"] == initial_metadata["thread_id"]
        assert resume_metadata["turn_id"] == initial_metadata["turn_id"]
        assert resume_metadata["turn_number"] == initial_metadata["turn_number"]
        assert agent.contexts[0]["approval_mode"] == "manual"
        assert agent.contexts[1]["approval_mode"] == "auto"
        assert agent.contexts[0]["auto_approve"] is False
        assert agent.contexts[1]["auto_approve"] is True
        assert agent.contexts[0]["thread_id"] == "thread-1"
        assert agent.contexts[1]["thread_id"] == "thread-1"
        key = approval_mode_key("thread-1")
        assert agent.contexts[0]["approval_mode_key"] == key
        assert agent.contexts[1]["approval_mode_key"] == key
        assert agent.store_items == [
            (APPROVAL_MODE_NAMESPACE, key, {"mode": "manual"}),
            (APPROVAL_MODE_NAMESPACE, key, {"mode": "auto"}),
        ]
        assert callback_seen == [True]
        assert session_state.approval_mode is ApprovalMode.AUTO


class TestPluginReload:
    async def test_resumes_checkpoint_on_new_client_without_another_prompt(
        self,
    ) -> None:
        request = {"type": "plugin_reload", "plugin_id": "linear@official"}
        chunk = _hitl_interrupt_chunk(request)
        original = _SequencedAgent([[chunk]])
        replacement = _SequencedAgent([[chunk], []])
        reload_plugin = AsyncMock(return_value=(replacement, "Reloaded"))
        await execute_task_textual(
            user_input="post the rollout note",
            agent=original,
            assistant_id="assistant",
            session_state=_session_state(),
            adapter=TextualUIAdapter(
                mount_message=_mock_mount,
                update_status=_noop_status,
                request_approval=_mock_approval,
            ),
            request_reload=reload_plugin,
        )
        reload_plugin.assert_awaited_once_with("thread-1", "linear@official")
        assert len(original.stream_inputs) == 1
        resumed, duplicate = replacement.stream_inputs
        assert isinstance(resumed, Command)
        assert resumed.resume == {"interrupt-1": "Reloaded"}
        assert isinstance(duplicate, Command)
        assert isinstance(duplicate.resume, dict)
        assert "unavailable" in duplicate.resume["interrupt-1"]
        assert original.contexts[0]["turn_id"] == replacement.contexts[0]["turn_id"]
        assert replacement.configs[0]["configurable"]["thread_id"] == "thread-1"

    async def test_subagent_cannot_restart_the_parent(self) -> None:
        request = {"type": "plugin_reload", "plugin_id": "linear@official"}
        root = _hitl_interrupt_chunk(request)
        _, mode, data = root
        agent = _SequencedAgent([[(("tools:child",), mode, data), root], []])
        reload_plugin = AsyncMock()
        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(),
            adapter=TextualUIAdapter(
                mount_message=_mock_mount,
                update_status=_noop_status,
                request_approval=_mock_approval,
            ),
            request_reload=reload_plugin,
        )
        reload_plugin.assert_not_awaited()
        resumed = agent.stream_inputs[-1]
        assert isinstance(resumed, Command)
        assert isinstance(resumed.resume, dict)
        assert "unavailable" in resumed.resume["interrupt-1"]


def _ask_user_interrupt_chunk(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Build an updates-stream chunk containing one ask_user interrupt."""
    interrupt = SimpleNamespace(id="interrupt-1", value=payload)
    return ((), "updates", {"__interrupt__": [interrupt]})


def _hitl_interrupt_chunk(payload: dict[str, Any]) -> tuple[Any, ...]:
    """Build an updates-stream chunk containing one HITL interrupt."""
    interrupt = SimpleNamespace(id="interrupt-1", value=payload)
    return ((), "updates", {"__interrupt__": [interrupt]})


def _tool_chunk(
    *,
    name: str | None,
    args: str,
    chunk_id: str | None,
    index: int = 0,
) -> tuple[Any, ...]:
    """Build a `messages`-stream chunk carrying one streamed tool-call fragment."""
    from langchain_core.messages import AIMessageChunk

    message = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {
                "name": name,
                "args": args,
                "id": chunk_id,
                "index": index,
                "type": "tool_call_chunk",
            }
        ],
    )
    return ((), "messages", (message, {}))


def _usage_chunk(
    *,
    input_tokens: int,
    output_tokens: int,
    total_tokens: int | None = None,
    metadata: dict[str, Any] | None = None,
    message_id: str | None = None,
) -> tuple[Any, ...]:
    """Build a `messages`-stream chunk carrying only `usage_metadata`."""
    from langchain_core.messages import AIMessageChunk

    message = AIMessageChunk(
        content="",
        id=message_id,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": (
                total_tokens
                if total_tokens is not None
                else input_tokens + output_tokens
            ),
        },
    )
    return ((), "messages", (message, metadata or {}))


class TestExecuteTaskTextualUsageStats:
    """`execute_task_textual` forwards the active provider into usage stats.

    The per-model recording API is unit-tested directly elsewhere; this guards
    the call site actually reading `runtime_state.model_provider` and threading it
    through `record_request`.
    """

    async def test_replayed_usage_after_hitl_resume_is_not_counted_twice(
        self,
    ) -> None:
        """Each `astream` pass closes its ledger before the next resume."""
        usage = _usage_chunk(
            input_tokens=100,
            output_tokens=50,
            message_id="request-1",
        )
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    usage,
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    ),
                ],
                [usage],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=None,
        )

        with (
            patch("deepagents_code.config.runtime_state") as mock_runtime_state,
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.42),
        ):
            mock_runtime_state.model_name = "gpt-5.5"
            mock_runtime_state.model_provider = "openai"
            stats = await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert len(agent.stream_inputs) == 2
        assert stats.request_count == 1
        assert stats.input_tokens == 100
        assert stats.output_tokens == 50
        assert stats.total_cost_usd == pytest.approx(0.42)

    async def test_interrupt_persists_only_main_agent_context_tokens(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Interrupt recovery must not persist a larger hidden call's context."""
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        token_updates: list[tuple[int, bool]] = []
        adapter._on_tokens_update = lambda count, *, approximate=False: (
            token_updates.append((count, approximate))
        )
        main_usage = _usage_chunk(
            input_tokens=0,
            output_tokens=0,
            total_tokens=120,
        )
        hidden_usage = _usage_chunk(input_tokens=600, output_tokens=100)
        chunks = [
            main_usage,
            (
                ("tools:task:subagent",),
                hidden_usage[1],
                hidden_usage[2],
            ),
            _usage_chunk(
                input_tokens=0,
                output_tokens=0,
                total_tokens=1000,
                metadata={"lc_source": "summarization"},
            ),
        ]
        agent = _RaisingAgent(chunks, asyncio.CancelledError())
        update_state = AsyncMock()
        monkeypatch.setattr(agent, "aupdate_state", update_state, raising=False)
        turn_stats = SessionStats()

        with (
            patch("deepagents_code.config.runtime_state") as mock_runtime_state,
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.1),
        ):
            mock_runtime_state.model_name = "gpt-5.5"
            mock_runtime_state.model_provider = "openai"
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
                turn_stats=turn_stats,
            )

        assert turn_stats.request_count == 3
        assert turn_stats.input_tokens == 1720
        assert turn_stats.output_tokens == 100
        assert turn_stats.total_cost_usd == pytest.approx(0.3)
        assert update_state.await_count == 1
        assert update_state.await_args is not None
        cancellation_values = update_state.await_args.args[1]
        assert cancellation_values["_context_tokens"] == 120
        assert token_updates == [(120, False)]

    async def test_interrupt_persists_cumulative_incremental_usage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Gemini chunk deltas produce one cumulative context-token total."""
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=AsyncMock(),
            set_active_message=MagicMock(),
        )
        token_updates: list[tuple[int, bool]] = []
        adapter._on_tokens_update = lambda count, *, approximate=False: (
            token_updates.append((count, approximate))
        )
        chunks = [
            _usage_chunk(
                input_tokens=1_000,
                output_tokens=60,
                message_id="run-1",
            ),
            _usage_chunk(
                input_tokens=0,
                output_tokens=40,
                message_id="run-1",
            ),
        ]
        agent = _RaisingAgent(chunks, asyncio.CancelledError())
        update_state = AsyncMock()
        monkeypatch.setattr(agent, "aupdate_state", update_state, raising=False)
        turn_stats = SessionStats()

        with (
            patch("deepagents_code.config.runtime_state") as mock_runtime_state,
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.1),
        ):
            mock_runtime_state.model_name = "configured-model"
            mock_runtime_state.model_provider = "google_genai"
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
                turn_stats=turn_stats,
            )

        assert turn_stats.request_count == 1
        assert turn_stats.input_tokens == 1_000
        assert turn_stats.output_tokens == 100
        assert update_state.await_count == 1
        assert update_state.await_args is not None
        cancellation_values = update_state.await_args.args[1]
        assert cancellation_values["_context_tokens"] == 1_100
        assert token_updates == [(1_100, False)]


class TestSessionCostEvents:
    """The graph's absolute cost total drives the client display."""

    async def test_versioned_event_forwards_optional_breakdown(self) -> None:
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(return_value=True),
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        updates: list[tuple[float, Mapping[str, Any] | None]] = []

        def on_cost(
            total: float,
            /,
            *,
            thread_id: str = "",
            pricing_ok: bool | None = None,
            breakdown: Mapping[str, Any] | None = None,
        ) -> None:
            assert thread_id == "thread-1"
            assert pricing_ok is True
            updates.append((total, breakdown))

        adapter._on_session_cost = on_cost
        detail = {"version": 1, "input_tokens": 12}
        chunks = [
            (
                (),
                "custom",
                {
                    "type": "session_cost",
                    "version": 2,
                    "total": 0.00001,
                    "thread_id": "thread-1",
                    "pricing_ok": True,
                    "breakdown": detail,
                },
            )
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert updates == [(0.00001, detail)]

    async def test_nested_usage_updates_provisional_cost(self) -> None:
        async def mount_message(_: object) -> bool:
            await asyncio.sleep(0)
            return True

        updates: list[float] = []
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        adapter._on_usage_update = lambda: None

        def _record_provisional(
            cost_usd: float,
            /,
            *,
            request_id: str | None = None,  # noqa: ARG001  # Protocol conformance.
            is_correction: bool = False,  # noqa: ARG001  # Protocol conformance.
        ) -> None:
            updates.append(cost_usd)

        adapter._on_provisional_cost = _record_provisional
        chunks = [
            (
                ("tools:task",),
                "custom",
                {
                    "type": "model_usage",
                    "version": 1,
                    "request_id": "child-1",
                    "usage_metadata": {
                        "input_tokens": 1_000,
                        "output_tokens": 100,
                        "total_tokens": 1_100,
                    },
                    "model_name": "gpt-5.5",
                    "provider": "openai",
                    "thread_id": "thread-1",
                    "scope": "tools:task",
                },
            ),
            ((), "messages", (_text_message("Done."), {})),
        ]
        turn_stats = SessionStats()

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
            turn_stats=turn_stats,
        )

        assert len(updates) == 1
        assert updates[0] > 0
        assert turn_stats.per_kind["subagent"].request_count == 1

    async def test_mixed_id_usage_counts_once(self) -> None:
        """Mixed provider and fallback IDs still identify one nested request."""
        from langchain_core.messages import AIMessageChunk

        async def mount_message(_: object) -> bool:
            await asyncio.sleep(0)
            return True

        updates: list[float] = []
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        def _record_provisional(
            cost_usd: float,
            /,
            *,
            request_id: str | None = None,  # noqa: ARG001  # Protocol conformance.
            is_correction: bool = False,  # noqa: ARG001  # Protocol conformance.
        ) -> None:
            updates.append(cost_usd)

        adapter._on_provisional_cost = _record_provisional
        usage = {
            "input_tokens": 1_000,
            "output_tokens": 100,
            "total_tokens": 1_100,
        }
        chunks = [
            (
                ("tools:task",),
                "messages",
                (
                    AIMessageChunk(
                        content="",
                        id="lc_run--00000000-0000-0000-0000-000000000123",
                        usage_metadata=usage,
                    ),  # ty: ignore[invalid-argument-type]
                    {},
                ),
            ),
            (
                ("tools:task",),
                "custom",
                {
                    "type": "model_usage",
                    "version": 1,
                    "request_id": "resp_child",
                    "invocation_id": "00000000-0000-0000-0000-000000000123",
                    "usage_metadata": usage,
                    "model_name": "gpt-5.5",
                    "provider": "openai",
                    "thread_id": "thread-1",
                    "scope": "tools:task",
                },
            ),
            ((), "messages", (_text_message("Done."), {})),
        ]
        turn_stats = SessionStats()

        with (
            patch("deepagents_code.config.runtime_state") as mock_runtime_state,
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.42),
        ):
            mock_runtime_state.model_name = "gpt-5.5"
            mock_runtime_state.model_provider = "openai"
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
                turn_stats=turn_stats,
            )

        assert updates == [pytest.approx(0.42)]
        assert turn_stats.per_kind["subagent"].request_count == 1
        assert turn_stats.total_cost_usd == pytest.approx(0.42)

    async def test_a_completion_after_partial_chunks_reports_a_negative_delta(
        self,
    ) -> None:
        """A nested usage event correcting a chunk-built request flows on.

        The provisional callback receives a signed, request-keyed delta.
        """
        from langchain_core.messages import AIMessageChunk

        async def mount_message(_: object) -> bool:
            await asyncio.sleep(0)
            return True

        updates: list[tuple[float, str | None, bool]] = []
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        adapter._on_usage_update = lambda: None
        adapter._on_provisional_cost = (
            lambda cost_usd, /, *, request_id, is_correction: updates.append(
                (cost_usd, request_id, is_correction)
            )
        )
        partial = {
            "input_tokens": 1_000,
            "output_tokens": 100,
            "total_tokens": 1_100,
        }
        corrected = {
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
        }
        chunks = [
            (
                ("tools:task",),
                "messages",
                (
                    AIMessageChunk(  # ty: ignore[invalid-argument-type]
                        content="",
                        id="child-1",
                        usage_metadata=partial,
                        response_metadata={"model_provider": "openai"},
                    ),
                    {},
                ),
            ),
            (
                ("tools:task",),
                "custom",
                {
                    "type": "model_usage",
                    "version": 1,
                    "request_id": "child-1",
                    "usage_metadata": corrected,
                    "model_name": "real-model",
                    "provider": "openai",
                    "thread_id": "thread-1",
                    "scope": "tools:task",
                },
            ),
            ((), "messages", (_text_message("Done."), {})),
        ]
        turn_stats = SessionStats()

        def price(_usage: object, model: str, _provider: str = "") -> float | None:
            return 0.5 if model == "gpt-5.5" else 0.05

        with (
            patch("deepagents_code.config.runtime_state") as mock_runtime_state,
            patch("deepagents_code.cost_tracking.estimate_cost", price),
        ):
            mock_runtime_state.model_name = "gpt-5.5"
            mock_runtime_state.model_provider = "openai"
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
                turn_stats=turn_stats,
            )

        # The chunk is new spend; the completion only revises it, so the app
        # can tell a stale correction from real tokens.
        assert updates == [
            (pytest.approx(0.5), "child-1", False),
            (pytest.approx(-0.45), "child-1", True),
        ]
        assert turn_stats.request_count == 1
        assert turn_stats.total_cost_usd == pytest.approx(0.05)
        assert turn_stats.input_tokens == 100


class TestExecuteTaskTextualAutoModeClassifier:
    """Internal Auto mode model output stays out of the transcript."""

    class FakeAssistantMessage:
        """Minimal stand-in for the streaming assistant bubble widget."""

        def __init__(self, content: str = "", **kwargs: str | None) -> None:
            self.id = kwargs.get("id")
            self._content = content

        async def append_content(self, text: str) -> None:
            self._content += text

        async def stop_stream(self) -> None:
            pass

        async def write_initial_content(self) -> None:
            pass

    async def test_classifier_tool_call_chunk_is_not_rendered(self) -> None:
        """`with_structured_output` streams tool-call chunks; these stay hidden."""
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        chunks = [
            # Realistic on-the-wire shape: structured output arrives as a
            # tool-call chunk, not text. The metadata filter runs before the
            # content_blocks path, so it must be dropped regardless of shape.
            (
                (),
                "messages",
                (
                    _tool_call_message(
                        "AutoDecisionBatch", {"decisions": []}, "call-1"
                    ),
                    {"lc_source": "auto_mode_classifier"},
                ),
            ),
            ((), "messages", (_text_message("Done."), {})),
        ]
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.AssistantMessage",
            side_effect=self.FakeAssistantMessage,
        ):
            await execute_task_textual(
                user_input="edit the file",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(approval_mode=ApprovalMode.AUTO),
                adapter=adapter,
            )

        # Only the primary "Done." bubble is mounted — the classifier tool call
        # produces no widget of any kind (assistant text or tool card).
        messages = [
            widget
            for widget in mounted
            if isinstance(widget, self.FakeAssistantMessage)
        ]
        assert [message._content for message in messages] == ["Done."]

    async def test_classifier_chunk_mid_summarization_is_filtered(self) -> None:
        """A classifier chunk between summarization chunks stays hidden.

        Guards the placement of the classifier filter: it sits after the
        summarization filter and before the summarization-reset block, so a
        classifier chunk arriving while summarization is in progress is dropped
        without leaking into the transcript. Summarization still completes
        normally when a real chunk resumes.
        """
        mounted: list[object] = []
        statuses: list[str | None] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        chunks = [
            (
                (),
                "messages",
                (AIMessage(content="summary chunk"), {"lc_source": "summarization"}),
            ),
            (
                (),
                "messages",
                (
                    _text_message('{"decisions":[{"decision":"allow"}]}'),
                    {"lc_source": "auto_mode_classifier"},
                ),
            ),
            # A real chunk resumes and ends summarization.
            ((), "messages", (_text_message("Done."), {})),
        ]
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=record_spinner,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.AssistantMessage",
            side_effect=self.FakeAssistantMessage,
        ):
            await execute_task_textual(
                user_input="edit the file",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(approval_mode=ApprovalMode.AUTO),
                adapter=adapter,
            )

        # Neither the summarization chunk nor the classifier JSON is rendered.
        messages = [
            widget
            for widget in mounted
            if isinstance(widget, self.FakeAssistantMessage)
        ]
        assert [message._content for message in messages] == ["Done."]
        # Summarization still completes: exactly one notification, spinner
        # passes through "Offloading" and settles back on "Thinking".
        assert sum(isinstance(w, SummarizationMessage) for w in mounted) == 1
        assert "Offloading" in statuses
        assert statuses[-1] == "Thinking"

    async def test_nostream_summarization_start_event_shows_feedback(self) -> None:
        """A `nostream` summary streams no chunks, only a custom start event."""
        mounted: list[object] = []
        statuses: list[str | None] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        chunks = [
            ((), "custom", {"type": "summarization_started"}),
            ((), "messages", (_text_message("Done."), {})),
        ]
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=record_spinner,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.AssistantMessage",
            side_effect=self.FakeAssistantMessage,
        ):
            await execute_task_textual(
                user_input="edit the file",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(approval_mode=ApprovalMode.AUTO),
                adapter=adapter,
            )

        assert sum(isinstance(w, SummarizationMessage) for w in mounted) == 1
        assert "Offloading" in statuses
        assert statuses[-1] == "Thinking"


_READS_PER_EDIT = 2
"""How many times a tracked edit reads the file: pre-image, then read-back."""


class _PhasedRead:
    """Patch `_read_with_reason` so the two reads of an edit can differ.

    Failing one phase and not the other is the only way to exercise a lost
    pre-image separately from an unreadable result, and call order is what
    distinguishes them. That makes the call count load-bearing: a third read
    added anywhere in `file_ops` would shift every later call into the wrong
    branch, and the test would keep passing while silently exercising a
    different scenario. `assert_both_phases_ran` is what stops that.
    """

    def __init__(
        self,
        *,
        pre_image: Callable[[Path], tuple[str | None, str | None]] | None = None,
        read_back: Callable[[Path], tuple[str | None, str | None]] | None = None,
    ) -> None:
        """Override either phase; `None` leaves that phase reading for real."""
        self._real = file_ops_module._read_with_reason
        self._phases = (pre_image, read_back)
        self.count = 0

    def __call__(self, path: Path) -> tuple[str | None, str | None]:
        """Dispatch to the override for this phase, or the real read.

        Returns:
            The content and `None`, or `None` and a reason.
        """
        self.count += 1
        override = (
            self._phases[self.count - 1] if self.count <= len(self._phases) else None
        )
        return self._real(path) if override is None else override(path)

    def assert_both_phases_ran(self) -> None:
        """Fail if the read count no longer matches what the phases assume."""
        assert self.count == _READS_PER_EDIT, (
            f"expected {_READS_PER_EDIT} reads, saw {self.count} — the phase "
            "overrides no longer line up with the reads they target"
        )


class TestExecuteTaskTextualFileOpDiffs:
    """An `edit_file` row hides only after its diff takes over."""

    @staticmethod
    async def _run_delete(target: Path) -> list[object]:
        """Run a tracked `delete` and return the widgets it mounted.

        Returns:
            Every widget mounted during the turn, in order.
        """
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        args = {"file_path": str(target)}
        chunks = [
            ((), "messages", (_tool_call_message("delete", args, "del-1"), {})),
            (
                (),
                "messages",
                (ToolMessage(content="Deleted file", tool_call_id="del-1"), {}),
            ),
        ]
        await execute_task_textual(
            user_input="delete the file",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=TextualUIAdapter(
                mount_message=mount_message,
                update_status=_noop_status,
                request_approval=_mock_approval,
            ),
        )
        return mounted

    @staticmethod
    async def _run_edit(target: Path, new_string: str) -> list[object]:
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        args = {
            "file_path": str(target),
            "old_string": "value = 1",
            "new_string": new_string,
        }
        chunks = [
            ((), "messages", (_tool_call_message("edit_file", args, "tool-1"), {})),
            (
                (),
                "messages",
                (ToolMessage(content="Updated file", tool_call_id="tool-1"), {}),
            ),
        ]
        await execute_task_textual(
            user_input="edit the file",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=TextualUIAdapter(
                mount_message=mount_message,
                update_status=_noop_status,
                request_approval=_mock_approval,
            ),
        )
        return mounted

    @staticmethod
    async def _run_write(
        target: Path,
        content: str,
        *,
        show_diff_line_numbers: bool = True,
    ) -> list[object]:
        """Run a tracked `write_file` and return the widgets it mounted.

        Returns:
            Every widget mounted during the turn, in order.
        """
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        args = {"file_path": str(target), "content": content}
        chunks = [
            ((), "messages", (_tool_call_message("write_file", args, "w-1"), {})),
            (
                (),
                "messages",
                (ToolMessage(content="Wrote file", tool_call_id="w-1"), {}),
            ),
        ]
        await execute_task_textual(
            user_input="write the file",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=TextualUIAdapter(
                mount_message=mount_message,
                update_status=_noop_status,
                request_approval=_mock_approval,
                show_diff_line_numbers=show_diff_line_numbers,
            ),
        )
        return mounted

    async def test_a_write_file_caveat_is_kept_out_of_its_group(
        self, tmp_path: Path
    ) -> None:
        """A groupable tool's caveat must not be foldable.

        `write_file` and `delete` are not in `_TOOL_GROUP_EXCLUSIONS`, so their
        rows fold into a summary built from tool names alone. Without this flag
        the only statement that the change could not be shown is summarized away
        as `▸ Wrote 1 file`.
        """
        target = tmp_path / "a.py"
        target.write_text("value = 1\n", encoding="utf-8")

        read = _PhasedRead(pre_image=lambda _path: (None, "Permission denied"))
        with patch("deepagents_code.file_ops._read_with_reason", side_effect=read):
            mounted = await self._run_write(target, "value = 2\n")

        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        assert "prior contents could not be read" in (tool._output or "")
        assert tool.has_display_caveat is True

    async def test_delete_with_a_lost_pre_image_says_so(self, tmp_path: Path) -> None:
        """Destroying a large file must not render like destroying an empty one.

        A `delete` mounts no `DiffMessage` — its post-image is a synthesized
        empty string, so there is no diff — which means a caveat routed only
        through that widget never reaches the user. With the pre-image also
        lost, nothing at all would distinguish this from deleting an empty file,
        on the one operation where losing the record matters most.
        """
        target = tmp_path / "big.py"
        target.write_text("value = 1\n" * 5000, encoding="utf-8")

        with patch(
            "deepagents_code.file_ops._read_with_reason",
            return_value=(None, "Permission denied"),
        ):
            mounted = await self._run_delete(target)

        assert not any(isinstance(m, DiffMessage) for m in mounted)
        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        assert tool._status == "success"
        assert tool.display is True
        assert "prior contents could not be read" in tool._output
        assert "Deleted file" in tool._output, "the tool's own output was discarded"

    async def test_a_caveat_no_surface_carried_lands_in_the_transcript(
        self, tmp_path: Path
    ) -> None:
        """The last-resort note is the only thing left when the row is gone.

        A torn-down row leaves `_current_tool_messages` without the tool id, so
        nothing calls `set_success_with_caveat` and no widget carries the
        sentence. Every other test here keeps the row alive, so this fallback —
        including its warning — could be deleted with the suite green, and a
        destructive change whose contents could not be read would look routine.
        """
        target = tmp_path / "big.py"
        target.write_text("value = 1\n" * 5000, encoding="utf-8")

        mounted: list[object] = []
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,  # replaced below, once `mounted` exists
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        adapter._mount_message = mount_message
        args = {"file_path": str(target)}

        class _TearDownTheRowMidTurn(_FakeAgent):
            """Drop the row registry between the tool call and its result.

            The registry is populated *after* the row mounts, so a mount-time
            hook is too early to model this. Clearing here is what a screen
            swap or a Ctrl+D mid-stream leaves behind: the result arrives, its
            tool id resolves to no widget, and nothing calls
            `set_success_with_caveat`.
            """

            async def astream(
                self, *_: Any, **__: Any
            ) -> AsyncIterator[tuple[Any, ...]]:
                """Yield the call, tear the registry down, then the result."""
                for index, chunk in enumerate(self._chunks):
                    yield chunk
                    if index == 0:
                        adapter._current_tool_messages.clear()

        chunks = [
            ((), "messages", (_tool_call_message("delete", args, "del-1"), {})),
            (
                (),
                "messages",
                (ToolMessage(content="Deleted file", tool_call_id="del-1"), {}),
            ),
        ]
        with patch(
            "deepagents_code.file_ops._read_with_reason",
            return_value=(None, "Permission denied"),
        ):
            await execute_task_textual(
                user_input="delete the file",
                agent=_TearDownTheRowMidTurn(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=True),
                adapter=adapter,
            )

        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        assert tool.has_display_caveat is False, (
            "the row was still reachable, so the fallback was not exercised"
        )
        assert not any(isinstance(m, DiffMessage) for m in mounted)
        notes = [m for m in mounted if isinstance(m, AppMessage)]
        assert any(
            "prior contents could not be read" in str(n._content) for n in notes
        ), "no surface carried the caveat for a lost pre-image delete"

    async def test_unreadable_read_back_keeps_the_row_successful(
        self, tmp_path: Path
    ) -> None:
        """A display problem is not a tool failure.

        The write landed; only reading it back to build a diff did not. Marking
        the row "Error" makes a completed edit count toward every failure surface
        and invites a retry of something that already applied — and routing the
        caveat through `set_error` also overwrote the tool's own output with it.
        """
        target = tmp_path / "a.py"
        target.write_text("value = 1\n", encoding="utf-8")

        read = _PhasedRead(read_back=lambda _path: (None, "Permission denied"))
        with patch("deepagents_code.file_ops._read_with_reason", side_effect=read):
            mounted = await self._run_edit(target, "value = 2")
        read.assert_both_phases_ran()

        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        assert tool._status == "success"
        assert tool.display is True
        assert "Updated file" in tool._output, "the tool's own output was discarded"
        assert "could not be displayed" in tool._output
        assert "Permission denied" in tool._output, (
            "the caveat restates the problem instead of explaining it"
        )

    async def test_unreadable_pre_image_keeps_the_tool_row_visible(
        self, tmp_path: Path
    ) -> None:
        """Hiding the row would leave an untrustworthy diff as the only record.

        With no pre-image the diff cannot be believed, so the tool's own
        output — the one thing that does report what happened — must stay.
        """
        target = tmp_path / "a.py"
        target.write_text("value = 1\n", encoding="utf-8")

        # Fail only the pre-image read; the read-back must still succeed so
        # this exercises the before-side failure in isolation.
        read = _PhasedRead(pre_image=lambda _path: (None, "Permission denied"))
        with patch("deepagents_code.file_ops._read_with_reason", side_effect=read):
            mounted = await self._run_edit(target, "value = 2")
        read.assert_both_phases_ran()

        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        assert tool._status == "success"
        assert tool.display is True, "row hidden behind a diff that cannot be trusted"

        diffs = [m for m in mounted if isinstance(m, DiffMessage)]
        assert len(diffs) == 1
        assert diffs[0]._outcome == "untrusted_before"

    async def test_the_caveat_is_not_printed_twice_when_the_row_survives(
        self, tmp_path: Path
    ) -> None:
        """An `edit_file` row can never be folded, so both surfaces are visible.

        The diff mounts with a non-`shown` outcome and the row keeps its own
        copy of the same sentence, so without suppressing one the reader sees
        the identical caveat twice, adjacent.
        """
        target = tmp_path / "a.py"
        target.write_text("value = 1\n", encoding="utf-8")

        read = _PhasedRead(pre_image=lambda _path: (None, "Permission denied"))
        with patch("deepagents_code.file_ops._read_with_reason", side_effect=read):
            mounted = await self._run_edit(target, "value = 2")

        tool = next(m for m in mounted if isinstance(m, ToolCallMessage))
        diff = next(m for m in mounted if isinstance(m, DiffMessage))

        assert "prior contents could not be read" in (tool._output or "")
        assert diff.renders_caveat is False, "the row already states this"
        # The untrusted body must still be suppressed — `show_caveat` hides the
        # sentence, never the reason for it.
        assert diff._outcome == "untrusted_before"


class TestExecuteTaskTextualToolCallStreaming:
    """Tests for incremental tool-call argument accumulation."""

    async def test_dict_args_resolve_without_reparsing(self) -> None:
        """A complete `tool_call` block mounts with its dict args verbatim."""
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        chunks = [
            (
                (),
                "messages",
                (_tool_call_message("read_file", {"path": "a.py"}, "t1"), {}),
            ),
        ]

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        tool_msgs = [m for m in mounted if isinstance(m, ToolCallMessage)]
        assert len(tool_msgs) == 1
        assert tool_msgs[0]._args == {"path": "a.py"}

    async def test_interleaved_fragments_accumulate_per_tool(self) -> None:
        """Fragments for two concurrent tool calls accumulate independently.

        Each tool call carries a distinct stream index, so interleaved argument
        fragments must not bleed across buffers.
        """
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        # Two tools (index 0 and 1) with interleaved argument fragments.
        chunks = [
            _tool_chunk(name="read_file", args='{"path": ', chunk_id="t0", index=0),
            _tool_chunk(name="grep", args='{"pattern": ', chunk_id="t1", index=1),
            _tool_chunk(name=None, args='"a.py"}', chunk_id=None, index=0),
            _tool_chunk(name=None, args='"x"}', chunk_id=None, index=1),
        ]

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        tool_msgs = [m for m in mounted if isinstance(m, ToolCallMessage)]
        by_name = {m._tool_name: m._args for m in tool_msgs}
        assert by_name == {
            "read_file": {"path": "a.py"},
            "grep": {"pattern": "x"},
        }


class TestExecuteTaskTextualSummarizationFeedback:
    """Tests for summarization spinner and notification feedback."""

    async def test_mounts_summarization_notification_on_regular_chunk(self) -> None:
        """Notification should render when regular chunks resume after summarization."""
        statuses: list[str | None] = []
        mounted_widgets: list[object] = []

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted_widgets.append(widget)
            return True

        chunks = [
            (
                (),
                "messages",
                (AIMessage(content="summary chunk"), {"lc_source": "summarization"}),
            ),
            # Regular chunk from the actual model — signals summarization ended.
            ((), "messages", (HumanMessage(content="regular"), {})),
        ]

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=record_spinner,
        )

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert any(
            isinstance(widget, SummarizationMessage) for widget in mounted_widgets
        )


def _tool_call_message(
    name: str, args: dict[str, Any], tool_id: str
) -> SimpleNamespace:
    """Build a message-like object with content_blocks containing one tool call."""
    return SimpleNamespace(
        content_blocks=[
            {"type": "tool_call", "name": name, "args": args, "id": tool_id}
        ]
    )


def _text_message(text: str) -> SimpleNamespace:
    """Build a message-like object with content_blocks containing one text block."""
    return SimpleNamespace(content_blocks=[{"type": "text", "text": text}])


class TestCacheReconciliation:
    @pytest.mark.parametrize("detail", ["cache_read", "cache_creation"])
    @pytest.mark.parametrize("streamed_usage", [False, True])
    async def test_request_reconciles_before_output_finishes(
        self, detail: str, streamed_usage: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from datetime import UTC, datetime, timedelta

        from deepagents_code.app import DeepAgentsApp
        from deepagents_code.tui.widgets.status import StatusBar

        app = DeepAgentsApp()
        app._lc_thread_id = "cache-test"
        app._status_bar = StatusBar()
        now = datetime.now(UTC)
        app._status_bar.set_cache_timing(now - timedelta(seconds=280), ttl_seconds=300)
        toast = MagicMock()
        monkeypatch.setattr(app, "notify", toast)
        monkeypatch.setattr(type(app._hooks), "notify", AsyncMock())
        monkeypatch.setattr(app, "_refresh_cache_display", MagicMock())
        activity = {
            "requested_at": now.isoformat(),
            "model_spec": "anthropic:claude-sonnet-4-6",
            "endpoint": "default",
            "params": None,
        }
        start = {
            "type": "model_attempt",
            "phase": "start",
            "call_id": "call-1",
            "attempt": 0,
            "cache_activity": activity,
        }
        from langchain_core.messages import AIMessageChunk

        usage = AIMessageChunk(
            content="",
            usage_metadata={
                "input_tokens": 2000,
                "output_tokens": 0,
                "total_tokens": 2000,
                "input_token_details": {detail: 2000},
            },
        )

        class Agent(_FakeAgent):
            async def astream(self, *_: Any, **__: Any) -> AsyncIterator[tuple]:
                yield ((), "custom", start)
                assert app._cache_reconciliation_pending
                await app._notify_cache_expiring()
                toast.assert_not_called()
                yield ((), "messages", (_text_message("hello"), {}))
                assert app._cache_reconciliation_pending
                yield (
                    ("child",),
                    "messages",
                    (usage, {"dcode_cache_attempt": ["call-1", 0]}),
                )
                yield ((), "messages", (usage, {"dcode_cache_attempt": ["stale", 0]}))
                yield ((), "custom", {**start, "call_id": "stale", "phase": "complete"})
                assert app._cache_reconciliation_pending
                if streamed_usage:
                    yield (
                        (),
                        "messages",
                        (usage, {"dcode_cache_attempt": ["call-1", 0]}),
                    )
                else:
                    yield (
                        (),
                        "custom",
                        {
                            **start,
                            "phase": "complete",
                            "cache_read": detail == "cache_read",
                            "cache_write": detail == "cache_creation",
                        },
                    )
                assert not app._cache_reconciliation_pending
                assert app._status_bar is not None
                assert app._status_bar.cache_expires_at == now + timedelta(seconds=300)
                assert app._last_cache_use == activity
                assert (app._last_cache_write == activity) is (
                    detail == "cache_creation"
                )
                yield ((), "custom", start)
                yield ((), "messages", (_text_message("still streaming"), {}))
                assert not app._cache_reconciliation_pending
                with patch("deepagents_code.app.datetime") as clock:
                    clock.now.return_value = now + timedelta(seconds=280)
                    await app._notify_cache_expiring()
                toast.assert_called_once()

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_cache_reconciliation=app._on_cache_reconciliation,
        )
        await execute_task_textual(
            user_input="hi",
            agent=Agent([]),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )
        assert not app._cache_reconciliation_pending

    @pytest.mark.parametrize(
        "boundary", ["complete", "retry", "updates", "approval", "error", "cancel"]
    )
    async def test_no_usage_preserves_expiry_and_releases_suppression(
        self, boundary: str
    ) -> None:
        from contextlib import nullcontext
        from datetime import UTC, datetime, timedelta

        from deepagents_code.app import DeepAgentsApp
        from deepagents_code.tui.widgets.status import StatusBar

        app = DeepAgentsApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            app._status_bar = StatusBar()
            app._status_bar.set_cache_timing(
                datetime.now(UTC) - timedelta(minutes=6), ttl_seconds=300
            )
            app._agent_running = True
            app._cold_cache_suppressed_for_session = True
            banner = app.query_one("#cache-expired-banner")
            app._check_cache_expiry()
            assert banner.display
            expiry = app._status_bar.cache_expires_at
            start = {
                "type": "model_attempt",
                "phase": "start",
                "call_id": "call-1",
                "attempt": 0,
                "cache_activity": {
                    "requested_at": datetime.now(UTC).isoformat(),
                    "model_spec": "anthropic:claude-sonnet-4-6",
                    "endpoint": "default",
                    "params": None,
                },
            }

            class Agent(_FakeAgent):
                completed = False

                async def astream(self, *_: Any, **__: Any) -> AsyncIterator[tuple]:
                    if self.completed:
                        return
                    self.completed = True
                    yield ((), "custom", start)
                    assert app._cache_reconciliation_pending
                    assert not banner.display
                    if boundary == "error":
                        msg = "failed"
                        raise RuntimeError(msg)
                    if boundary == "cancel":
                        raise asyncio.CancelledError
                    if boundary == "complete":
                        yield ((), "custom", {**start, "phase": "complete"})
                    elif boundary == "retry":
                        yield (
                            (),
                            "custom",
                            {
                                "type": "model_retry",
                                "call_id": "call-1",
                                "failed_attempt": 0,
                                "output_may_have_started": False,
                                "attempt": 1,
                                "max_retries": 1,
                            },
                        )
                    elif boundary == "approval":
                        yield _hitl_interrupt_chunk(
                            {
                                "action_requests": [
                                    {"name": "execute", "args": {"command": "echo hi"}}
                                ],
                                "review_configs": [
                                    {
                                        "action_name": "execute",
                                        "allowed_decisions": ["approve"],
                                    }
                                ],
                            }
                        )
                    else:
                        yield ((), "updates", {"model": {"messages": []}})
                    assert not app._cache_reconciliation_pending
                    assert banner.display
                    assert app._status_bar is not None
                    assert app._status_bar.cache_expires_at == expiry
                    if boundary == "retry":
                        yield ((), "custom", {**start, "attempt": 1})
                        yield ((), "custom", {**start, "phase": "complete"})
                        assert app._cache_reconciliation_pending

            async def approval(*_: Any, **__: Any) -> asyncio.Future:
                await asyncio.sleep(0)
                assert not app._cache_reconciliation_pending
                future = asyncio.Future()
                future.set_result({"type": "approve"})
                return future

            adapter = TextualUIAdapter(
                mount_message=_mock_mount,
                update_status=_noop_status,
                request_approval=approval,
                on_cache_reconciliation=app._on_cache_reconciliation,
            )
            with (
                pytest.raises(RuntimeError, match="failed")
                if boundary == "error"
                else nullcontext()
            ):
                await execute_task_textual(
                    user_input="hi",
                    agent=Agent([]),
                    assistant_id="assistant",
                    session_state=_session_state(auto_approve=False),
                    adapter=adapter,
                )
            assert not app._cache_reconciliation_pending
            assert app._status_bar.cache_expires_at == expiry
            assert app._last_cache_use is None

            assert banner.display


class TestExecuteTaskTextualUserVisibleOutputStarted:
    """The callback fires once on the first output rendered for the user."""

    async def test_fires_once_on_first_streamed_text(self) -> None:
        """Streaming text triggers `on_user_visible_output_started` a single time."""
        user_visible_output_started = MagicMock()
        chunks = [
            ((), "messages", (_text_message("hello"), {})),
            ((), "messages", (_text_message(" world"), {})),
        ]

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_called_once_with()

    async def test_fires_once_across_text_then_tool_call(self) -> None:
        """Text followed by a tool call in one turn still fires exactly once."""
        user_visible_output_started = MagicMock()
        chunks = [
            ((), "messages", (_text_message("thinking"), {})),
            ((), "messages", (_tool_call_message("task", {"task": "a"}, "t-a"), {})),
        ]

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_called_once_with()

    async def test_fires_on_first_tool_call_without_text(self) -> None:
        """A turn that opens with a tool call still reports output started."""
        user_visible_output_started = MagicMock()
        chunks = [
            ((), "messages", (_tool_call_message("task", {"task": "a"}, "t-a"), {})),
        ]

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_called_once_with()

    async def test_fires_on_synthesized_ask_user_tool_call(self) -> None:
        """An updates-only `ask_user` row reports visible output after mounting."""
        user_visible_output_started = MagicMock()
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        questions: list[Question] = [{"question": "Name?", "type": "text"}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": questions,
                            "tool_call_id": "ask-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="Q: Name?\nA: Alice",
                                tool_call_id="ask-1",
                                name="ask_user",
                            ),
                            {},
                        ),
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        user_visible_output_started.assert_called_once_with()

    async def test_not_fired_when_no_output_is_produced(self) -> None:
        """A turn that streams no text or tool call never reports output."""
        user_visible_output_started = MagicMock()

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent([]),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_not_called()

    async def test_not_fired_for_subagent_output(self) -> None:
        """Text and tool calls hidden in a subagent namespace do not count."""
        user_visible_output_started = MagicMock()
        chunks = [
            (("subagent",), "messages", (_text_message("hidden"), {})),
            (
                ("subagent",),
                "messages",
                (_tool_call_message("read_file", {"path": "x"}, "t-a"), {}),
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_not_called()

    async def test_not_fired_for_hidden_summarization_output(self) -> None:
        """Hidden main-namespace summarization text does not count."""
        user_visible_output_started = MagicMock()
        chunks = [
            (
                (),
                "messages",
                (_text_message("hidden summary"), {"lc_source": "summarization"}),
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_not_called()

    async def test_not_fired_when_tool_widget_does_not_mount(self) -> None:
        """A tool call that never reaches the transcript does not count."""
        user_visible_output_started = MagicMock()

        async def fail_mount(_widget: object) -> bool:
            await asyncio.sleep(0)
            msg = "mount failed"
            raise RuntimeError(msg)

        adapter = TextualUIAdapter(
            mount_message=fail_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            on_user_visible_output_started=user_visible_output_started,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(
                [
                    (
                        (),
                        "messages",
                        (_tool_call_message("read_file", {"path": "x"}, "t-a"), {}),
                    )
                ]
            ),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        user_visible_output_started.assert_not_called()


class TestExecuteTaskTextualParallelToolSpinner:
    """Regression tests for #1796: premature spinner with parallel tools."""

    async def test_auto_executed_tool_shows_running_at_mount(self) -> None:
        """Auto-executed tools (no approval) spin immediately when mounted.

        Regression guard: read-only tools such as `grep`/`glob` previously sat
        visually idle from mount until their result arrived. The stream here
        ends right after the tool call (no result), so the row is observed in
        its mount-time state.
        """
        chunks = [
            (
                (),
                "messages",
                (_tool_call_message("grep", {"pattern": "foo"}, "tool-1"), {}),
            ),
        ]

        # Capture the widget at mount: the clean-completion orphan close clears
        # `_current_tool_messages` (hooks-only, so the widget keeps its state),
        # so read the mounted row directly rather than the post-turn tracking.
        mounted_tools: list[ToolCallMessage] = []

        async def capture_mount(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted_tools.append(widget)
            return True

        adapter = TextualUIAdapter(
            mount_message=capture_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="search",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        assert len(mounted_tools) == 1
        assert mounted_tools[0]._status == "running"

    async def test_spinner_recovers_with_untracked_tool_id(self) -> None:
        """Spinner still shows Thinking with an untracked tool_call_id."""
        statuses: list[str | None] = []

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        tc = _tool_call_message
        chunks = [
            ((), "messages", (tc("task", {"task": "a"}, "tool-a"), {})),
            # Result with a tool_call_id that was never dispatched
            (
                (),
                "messages",
                (
                    ToolMessage(
                        content="result a",
                        tool_call_id="tool-a",
                    ),
                    {},
                ),
            ),
            (
                (),
                "messages",
                (
                    ToolMessage(
                        content="unknown",
                        tool_call_id="tool-unknown",
                    ),
                    {},
                ),
            ),
        ]

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=record_spinner,
        )

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
        )

        # After the tracked tool completes, dict is empty so spinner should show.
        # The untracked ToolMessage should not break spinner recovery.
        thinking_calls = [i for i, s in enumerate(statuses) if s == "Thinking"]
        assert len(thinking_calls) >= 2, (
            f"Expected at least 2 Thinking calls; got {len(thinking_calls)}: {statuses}"
        )


class TestExecuteTaskTextualTextThenToolSpinner:
    """Regression tests: spinner must stay visible between text and tool call.

    When the assistant streams explanatory text and then emits a tool call,
    the model often pauses between finishing the text and producing the tool
    call. The spinner should remain visible during that pause rather than
    disappearing as soon as the first text chunk arrives.
    """

    async def test_spinner_distinguishes_model_wait_from_parallel_tools(self) -> None:
        """Show Working until both tools finish, without hiding the spinner."""
        statuses: list[str | None] = []
        result_statuses: list[str | None] = []

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        chunks = [
            ((), "messages", (_text_message("Now I'll call a tool..."), {})),
            ((), "messages", (_tool_call_message("ls", {"path": "."}, "tool-1"), {})),
            ((), "messages", (_tool_call_message("ls", {"path": "src"}, "tool-2"), {})),
            ((), "messages", (ToolMessage(content="ok", tool_call_id="tool-1"), {})),
            ((), "messages", (ToolMessage(content="ok", tool_call_id="tool-2"), {})),
        ]

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=record_spinner,
            on_tool_complete=lambda: result_statuses.append(statuses[-1]),
        )

        # Patch AssistantMessage so it doesn't require a real Textual DOM.
        fake_msg = AsyncMock()
        fake_msg.id = "asst-test"
        with patch(
            "deepagents_code.tui.textual_adapter.AssistantMessage",
            return_value=fake_msg,
        ):
            await execute_task_textual(
                user_input="hi",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=True),
                adapter=adapter,
            )

        assert statuses[0] == "Thinking"
        assert None not in statuses
        assert result_statuses == ["Working", "Thinking"]


class TestExecuteTaskTextualRubricRevisionStreaming:
    """Regression coverage for rubric-driven assistant reattempts."""

    async def test_rubric_feedback_starts_new_assistant_message(self) -> None:
        """A rubric-injected human turn must separate assistant attempts."""
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        class FakeAssistantMessage:
            def __init__(self, content: str = "", **kwargs: str | None) -> None:
                self.id = kwargs.get("id")
                self._content = content

            async def append_content(self, text: str) -> None:
                self._content += text

            async def stop_stream(self) -> None:
                pass

            async def write_initial_content(self) -> None:
                pass

        chunks = [
            ((), "messages", (_text_message("Hi Mason."), {})),
            (
                (),
                "messages",
                (
                    HumanMessage(
                        content="Please revise.",
                        name="rubric_grader",
                        additional_kwargs={"lc_source": "rubric_grader"},
                    ),
                    {},
                ),
            ),
            (
                (),
                "custom",
                {"type": "rubric_evaluation_start", "iteration": 0},
            ),
            (
                (),
                "custom",
                {
                    "type": "rubric_evaluation_end",
                    "result": "needs_revision",
                    "explanation": "say yellow",
                    "criteria": [],
                },
            ),
            ((), "messages", (_text_message("yellow yellow"), {})),
        ]
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.AssistantMessage",
                side_effect=FakeAssistantMessage,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.get_glyphs",
                return_value=UNICODE_GLYPHS,
            ),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=True),
                adapter=adapter,
            )

        assistant_messages = [
            widget for widget in mounted if isinstance(widget, FakeAssistantMessage)
        ]
        assert [msg._content for msg in assistant_messages] == [
            "Hi Mason.",
            "yellow yellow",
        ]

        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert [str(widget._content) for widget in app_messages] == [
            (
                f"{UNICODE_GLYPHS.hourglass} Checking acceptance criteria"
                f"{UNICODE_GLYPHS.ellipsis}"
            )
        ]
        rubric_messages = [
            widget for widget in mounted if isinstance(widget, RubricResultMessage)
        ]
        assert len(rubric_messages) == 1
        assert rubric_messages[0]._summary == (
            f"{UNICODE_GLYPHS.retry} Acceptance criteria not yet satisfied"
        )
        assert rubric_messages[0]._details == (
            "Explanation\nsay yellow\n\n"
            "Next step\nAddress every unmet criterion, then retry the check."
        )


class TestExecuteTaskTextualHITLShellSuppression:
    """Tests for shell-tool widget suppression during HITL approval."""

    async def _run_with_decision(
        self,
        *,
        tool_call_name: str,
        tool_call_id: str,
        approval_decision: dict[str, Any],
        extra_tool_calls: list[tuple[str, dict[str, Any], str]] | None = None,
    ) -> tuple[
        TextualUIAdapter,
        list[object],
        dict[str, tuple[bool, bool, str]],
    ]:
        """Drive a HITL flow and snapshot widget visibility during the await.

        Returns the adapter, the mounted widgets, and a mapping of
        `tool_call_id -> (display, _awaiting_approval, _status)` captured while
        the approval future is pending. The status entry locks in the pause
        behavior: tools start their spinner at mount but are reverted to
        `pending` while blocked on the approval decision.
        """
        mounted: list[object] = []
        snapshots: dict[str, tuple[bool, bool, str]] = {}

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        future: asyncio.Future[object] = asyncio.Future()

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            for tid, tool_msg in adapter._current_tool_messages.items():
                assert isinstance(tool_msg, ToolCallMessage)
                snapshots[tid] = (
                    bool(tool_msg.display),
                    tool_msg._awaiting_approval,
                    tool_msg._status,
                )
            future.set_result(approval_decision)
            return future

        message_chunks: list[tuple[Any, ...]] = [
            (
                (),
                "messages",
                (
                    _tool_call_message(
                        tool_call_name, {"command": "echo hi"}, tool_call_id
                    ),
                    {},
                ),
            )
        ]
        for name, args, tid in extra_tool_calls or []:
            message_chunks.append(
                ((), "messages", (_tool_call_message(name, args, tid), {}))
            )

        action_requests = [{"name": tool_call_name, "args": {"command": "echo hi"}}]
        for name, args, _tid in extra_tool_calls or []:
            action_requests.append({"name": name, "args": args})

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    *message_chunks,
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": req["name"],
                                    "allowed_decisions": ["approve", "reject"],
                                }
                                for req in action_requests
                            ],
                        }
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )
        return adapter, mounted, snapshots

    async def test_shell_tool_widget_suppressed_during_approval(self) -> None:
        """`execute` widget should be hidden during the await and restored after."""
        _adapter, mounted, snapshots = await self._run_with_decision(
            tool_call_name="execute",
            tool_call_id="tool-shell",
            approval_decision={"type": "approve"},
        )
        tool_rows = [w for w in mounted if isinstance(w, ToolCallMessage)]
        assert len(tool_rows) == 1
        # While the future was pending, the widget was hidden and its spinner
        # paused (reverted from the mount-time "running" to "pending").
        assert snapshots["tool-shell"] == (False, True, "pending")
        # After the finally block, it was restored and the spinner resumed
        # (the resumed stream is empty, so the row never reaches a result).
        assert tool_rows[0].display is True
        assert tool_rows[0]._awaiting_approval is False
        assert tool_rows[0]._status == "running"

    async def test_non_shell_tool_widget_not_suppressed(self) -> None:
        """`read_file` widget should stay visible — only shell tools are hidden."""
        _adapter, mounted, snapshots = await self._run_with_decision(
            tool_call_name="read_file",
            tool_call_id="tool-read",
            approval_decision={"type": "approve"},
        )
        tool_rows = [w for w in mounted if isinstance(w, ToolCallMessage)]
        assert len(tool_rows) == 1
        # Visible the whole time, never marked as awaiting approval, but the
        # spinner is paused to "pending" while the decision is outstanding.
        assert snapshots["tool-read"] == (True, False, "pending")
        assert tool_rows[0].display is True
        assert tool_rows[0]._awaiting_approval is False
        # Resumed to "running" after approval (resumed stream yields no result).
        assert tool_rows[0]._status == "running"

    async def test_batch_approval_keeps_all_widgets_visible(self) -> None:
        """Batched approvals (>1 request) must not hide any tool widget.

        The approval dialog only renders a per-tool command preview for
        single-tool approvals. For batches it shows just a count header,
        so suppressing the streamed rows would leave the user with no
        preview of what's being approved.
        """
        _adapter, _mounted, snapshots = await self._run_with_decision(
            tool_call_name="execute",
            tool_call_id="tool-shell",
            approval_decision={"type": "approve"},
            extra_tool_calls=[("read_file", {"path": "notes.txt"}, "tool-read")],
        )
        assert snapshots["tool-shell"] == (True, False, "pending")
        assert snapshots["tool-read"] == (True, False, "pending")

    async def test_batch_of_shell_tools_keeps_all_widgets_visible(self) -> None:
        """Multiple parallel `execute` calls: all rows stay visible.

        Regression guard: the batch approval dialog does not render
        per-tool commands, so hiding every `execute` row left users with
        only a generic "N Tool Calls Require Approval" header.
        """
        _adapter, _mounted, snapshots = await self._run_with_decision(
            tool_call_name="execute",
            tool_call_id="tool-shell-1",
            approval_decision={"type": "approve"},
            extra_tool_calls=[
                ("execute", {"command": "echo bye"}, "tool-shell-2"),
            ],
        )
        assert snapshots["tool-shell-1"] == (True, False, "pending")
        assert snapshots["tool-shell-2"] == (True, False, "pending")

    async def test_shell_widget_restored_when_approval_raises(self) -> None:
        """`finally` must restore the widget even if approval raises."""
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            msg = "boom"
            raise RuntimeError(msg)

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-shell"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "execute", "args": {"command": "echo hi"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        with pytest.raises(RuntimeError, match="boom"):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        tool_rows = [w for w in mounted if isinstance(w, ToolCallMessage)]
        assert len(tool_rows) == 1
        assert tool_rows[0].display is True
        assert tool_rows[0]._awaiting_approval is False


class TestInterruptOwnedToolRows:
    """`_interrupt_owned_tool_rows` scopes pause/resume to the right rows."""

    def test_matches_row_by_name_and_args(self) -> None:
        """An action request owns the tracked row with the same name and args."""
        execute_row = ToolCallMessage("execute", {"command": "echo hi"})
        task_row = ToolCallMessage("task", {"description": "research"})
        current = {"exec-1": execute_row, "task-1": task_row}

        owned = _interrupt_owned_tool_rows(
            [{"name": "execute", "args": {"command": "echo hi"}}], current
        )

        assert owned == [execute_row]

    def test_nested_child_request_owns_no_outer_task_row(self) -> None:
        """A subagent child tool (untracked) matches no outer `task` row.

        The child `fetch_url`/`execute` calls that interrupt live inside the
        subagent and are never tracked in `_current_tool_messages`; only the
        outer `task` rows are. So the child's action request must own nothing,
        leaving both task timers untouched.
        """
        task_one = ToolCallMessage("task", {"description": "a"})
        task_two = ToolCallMessage("task", {"description": "b"})
        current = {"task-1": task_one, "task-2": task_two}

        owned = _interrupt_owned_tool_rows(
            [{"name": "fetch_url", "args": {"url": "http://example.com"}}], current
        )

        assert owned == []

    def test_duplicate_calls_map_to_distinct_rows(self) -> None:
        """Two identical calls claim two distinct rows, not the same one twice."""
        first = ToolCallMessage("execute", {"command": "echo hi"})
        second = ToolCallMessage("execute", {"command": "echo hi"})
        current = {"exec-1": first, "exec-2": second}

        owned = _interrupt_owned_tool_rows(
            [
                {"name": "execute", "args": {"command": "echo hi"}},
                {"name": "execute", "args": {"command": "echo hi"}},
            ],
            current,
        )

        assert len(owned) == 2
        assert {id(row) for row in owned} == {id(first), id(second)}

    def test_mismatched_args_are_not_owned(self) -> None:
        """A same-named call with different args does not own the row."""
        execute_row = ToolCallMessage("execute", {"command": "echo hi"})
        current = {"exec-1": execute_row}

        owned = _interrupt_owned_tool_rows(
            [{"name": "execute", "args": {"command": "echo bye"}}], current
        )

        assert owned == []


class TestExecuteTaskTextualTaskTimerAcrossInterrupts:
    """A running `task` timer stays monotonic across nested subagent HITL.

    Regression guard for the bug where any interrupt paused *every* tracked
    tool row and each approval reset *every* row's start time — so an unrelated
    nested child approval restarted the outer `task` elapsed timer from zero.
    """

    @staticmethod
    def _task_chunk(tool_id: str, description: str) -> tuple[Any, ...]:
        """A main-agent `task` tool call that mounts and starts running."""
        return (
            (),
            "messages",
            (
                _tool_call_message(
                    "task",
                    {"description": description, "subagent_type": "general-purpose"},
                    tool_id,
                ),
                {},
            ),
        )

    @staticmethod
    def _child_interrupt_chunk(
        namespace: tuple[str, ...], tool_name: str, args: dict[str, Any]
    ) -> tuple[Any, ...]:
        """A HITL interrupt raised by a nested subagent's child tool call."""
        interrupt = SimpleNamespace(
            id=f"int-{tool_name}",
            value={
                "action_requests": [{"name": tool_name, "args": args}],
                "review_configs": [
                    {
                        "action_name": tool_name,
                        "allowed_decisions": ["approve", "reject"],
                    }
                ],
            },
        )
        return (namespace, "updates", {"__interrupt__": [interrupt]})

    async def test_outer_task_keeps_running_across_child_interrupt(self) -> None:
        """The outer `task` row is not paused when its child interrupts.

        The child `fetch_url` approval is unrelated to the `task` row, so at
        approval time (after the pause step) the task must still be `running`
        with an intact `_start_time`; before the fix the task was paused to
        `pending` with `_start_time` cleared.
        """
        snapshot: dict[str, Any] = {}

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            task_row = adapter._current_tool_messages["task-1"]
            assert isinstance(task_row, ToolCallMessage)
            snapshot["status"] = task_row._status
            snapshot["start_time"] = task_row._start_time
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "approve"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    self._task_chunk("task-1", "research the repo"),
                    self._child_interrupt_chunk(
                        ("task:task-1:0",),
                        "fetch_url",
                        {"url": "http://example.com"},
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert snapshot["status"] == "running"
        assert snapshot["start_time"] is not None

    async def test_only_interrupting_sibling_task_is_unaffected(self) -> None:
        """Two concurrent tasks: a child interrupt leaves *both* timers running.

        The interrupt belongs to `task-1`'s subagent, but its child tool call
        is untracked, so neither the interrupting task nor the quiet sibling
        `task-2` may be paused.
        """
        snapshot: dict[str, Any] = {}

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            first = adapter._current_tool_messages["task-1"]
            second = adapter._current_tool_messages["task-2"]
            assert isinstance(first, ToolCallMessage)
            assert isinstance(second, ToolCallMessage)
            snapshot["task-1"] = (first._status, first._start_time)
            snapshot["task-2"] = (second._status, second._start_time)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "approve"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    self._task_chunk("task-1", "task one"),
                    self._task_chunk("task-2", "task two"),
                    self._child_interrupt_chunk(
                        ("task:task-1:0",),
                        "execute",
                        {"command": "ls"},
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert snapshot["task-1"][0] == "running"
        assert snapshot["task-1"][1] is not None
        assert snapshot["task-2"][0] == "running"
        assert snapshot["task-2"][1] is not None

    async def test_tool_awaiting_own_approval_is_paused_then_resumed(self) -> None:
        """A main-agent tool blocked on its own approval still pauses.

        Requirement 4: a tool waiting for its *own* initial approval must not
        misleadingly show "Running...". Its action request owns its row, so it
        is paused to `pending` (start time cleared) during the await, then
        resumed to `running` on approval.
        """
        snapshot: dict[str, Any] = {}

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            row = adapter._current_tool_messages["exec-1"]
            assert isinstance(row, ToolCallMessage)
            snapshot["status"] = row._status
            snapshot["start_time"] = row._start_time
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "approve"})
            return future

        execute_row_holder: list[ToolCallMessage] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                execute_row_holder.append(widget)
            return True

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "exec-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "execute", "args": {"command": "echo hi"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        # Paused (not misleadingly "running") while awaiting its own approval.
        assert snapshot["status"] == "pending"
        assert snapshot["start_time"] is None
        # Resumed to running on approval; the empty resume stream leaves it there.
        assert execute_row_holder
        assert execute_row_holder[0]._status == "running"
        assert execute_row_holder[0]._start_time is not None

    async def test_main_checkpoint_pauses_and_resumes_ungated_sibling(self) -> None:
        """A main-agent checkpoint blocks every tool in its parallel batch."""
        snapshot: dict[str, tuple[str, float | None]] = {}
        rows: dict[str, ToolCallMessage] = {}

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                rows[widget.tool_name] = widget
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            for tool_id in ("exec-1", "read-1"):
                row = adapter._current_tool_messages[tool_id]
                assert isinstance(row, ToolCallMessage)
                snapshot[tool_id] = (row._status, row._start_time)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "approve"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "exec-1"
                            ),
                            {},
                        ),
                    ),
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "read_file", {"path": "notes.txt"}, "read-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "execute", "args": {"command": "echo hi"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert snapshot == {
            "exec-1": ("pending", None),
            "read-1": ("pending", None),
        }
        assert rows["execute"]._status == "running"
        assert rows["read_file"]._status == "running"

    async def test_main_reasoned_reject_resumes_ungated_sibling_task(self) -> None:
        """A resumed rejection does not poison an ungated sibling task row."""
        snapshot: dict[str, tuple[str, float | None]] = {}
        rows: dict[str, ToolCallMessage] = {}

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                rows[widget.tool_name] = widget
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            for tool_id in ("exec-1", "task-1"):
                row = adapter._current_tool_messages[tool_id]
                assert isinstance(row, ToolCallMessage)
                snapshot[tool_id] = (row._status, row._start_time)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "use another command"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "exec-1"
                            ),
                            {},
                        ),
                    ),
                    self._task_chunk("task-1", "research the repo"),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "execute", "args": {"command": "echo hi"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="Tool approval rejected",
                                name="execute",
                                tool_call_id="exec-1",
                                status="error",
                            ),
                            {},
                        ),
                    ),
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="research complete",
                                name="task",
                                tool_call_id="task-1",
                                status="success",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert snapshot == {
            "exec-1": ("pending", None),
            "task-1": ("pending", None),
        }
        assert rows["execute"]._status == "rejected"
        assert rows["task"]._status == "success"
        assert rows["task"]._duration is not None

    async def test_completed_task_duration_spans_full_execution(self) -> None:
        """A task's `Took …` covers full run time, not just post-approval.

        The nested interrupt+approval must not reset the task's `_start_time`;
        otherwise the completed duration would only measure the sliver since the
        last approval. A far-past start time injected at approval time survives
        to completion and yields a large duration — before the fix, the approval
        reset it and the duration collapsed to ~0.
        """
        task_row_holder: list[ToolCallMessage] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                task_row_holder.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            task_row = adapter._current_tool_messages["task-1"]
            assert isinstance(task_row, ToolCallMessage)
            # The task must still be running (not paused) here; pin a far-past
            # start so a preserved timer produces a large, checkable duration.
            assert task_row._status == "running"
            assert task_row._start_time is not None
            task_row._start_time = time() - 100.0
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "approve"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    self._task_chunk("task-1", "long research"),
                    self._child_interrupt_chunk(
                        ("task:task-1:0",),
                        "fetch_url",
                        {"url": "http://example.com"},
                    ),
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="subagent finished",
                                name="task",
                                tool_call_id="task-1",
                                status="success",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert task_row_holder
        task_row = task_row_holder[0]
        assert task_row._status == "success"
        assert task_row._duration is not None
        # Full span (~100s), not the near-zero interval since the approval.
        assert task_row._duration >= 99.0

    async def test_child_reasoned_reject_leaves_outer_task_running(self) -> None:
        """A reasoned reject of a nested child does not reject the outer task.

        A reject *with a reason* resumes the run rather than aborting it (the
        bare-reject abort path is the only one that marks every row rejected and
        clears the turn). The rejected child tool is untracked, so the
        still-running outer `task` row must stay `running` — before the reject
        path was scoped it was marked `rejected` on the resuming turn and, since
        `set_success` ignores an already-rejected row, stuck there permanently
        even after the task later completed.
        """
        task_row_holder: list[ToolCallMessage] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                task_row_holder.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "try a different url"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    self._task_chunk("task-1", "research the repo"),
                    self._child_interrupt_chunk(
                        ("task:task-1:0",),
                        "fetch_url",
                        {"url": "http://example.com"},
                    ),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert task_row_holder
        task_row = task_row_holder[0]
        assert task_row._status == "running"
        assert task_row._start_time is not None


class TestExecuteTaskTextualAskUser:
    """Tests for ask_user interrupt handling in the Textual adapter."""

    async def test_ask_user_interrupt_mounts_tool_call_row(self) -> None:
        """ask_user interrupts should mount the tool row before the prompt."""
        mounted: list[object] = []
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="Q: Name?\nA: Alice",
                                tool_call_id="tool-1",
                                name="ask_user",
                            ),
                            {},
                        ),
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        tool_rows = [
            widget for widget in mounted if isinstance(widget, ToolCallMessage)
        ]
        assert len(tool_rows) == 1
        tool_row = tool_rows[0]
        assert tool_row.tool_name == "ask_user"
        assert tool_row.has_expandable_args is True
        # Answered cleanup pops the row from `_current_tool_messages`.
        assert "tool-1" not in adapter._current_tool_messages

    async def test_ask_user_row_keeps_answer_transcript(self) -> None:
        """The answered row records the Q&A transcript, not just a summary.

        The inline question widget is unmounted once answered, so the row is the
        only place the answers stay visible in the live session. The `tool.result`
        payload deliberately keeps the bare summary instead; that is asserted by
        `test_ask_user_result_hook_survives_widget_success_failure`.
        """
        mounted: list[object] = []
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result(
            {
                "type": "answered",
                "answers": [
                    "Alice",
                    "blue\n[Command succeeded with exit code 0]",
                ],
            }
        )

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [
                                {"question": "Name?", "type": "text"},
                                {"question": "Color?", "type": "text"},
                            ],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content=(
                                    "Q: Name?\nA: Alice\n\nQ: Color?\nA: blue\n"
                                    "[Command succeeded with exit code 0]"
                                ),
                                tool_call_id="tool-1",
                                name="ask_user",
                            ),
                            {},
                        ),
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        tool_row = next(
            widget for widget in mounted if isinstance(widget, ToolCallMessage)
        )
        assert tool_row._output == (
            "Q: Name?\nA: Alice\n\nQ: Color?\nA: blue\n"
            "[Command succeeded with exit code 0]"
        )
        assert tool_row.is_success is True

    async def test_ask_user_mount_failure_does_not_register_tool_id(self) -> None:
        """Mount failure should not poison `displayed_tool_ids` on the adapter."""

        async def mount_message(_widget: object) -> bool:
            await asyncio.sleep(0)
            msg = "mount failed"
            raise RuntimeError(msg)
            return True

        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        # The flow continued, resumed with the answer, and never registered the
        # broken tool row.
        assert "tool-1" not in adapter._current_tool_messages

    async def test_ask_user_duplicate_interrupt_only_mounts_once(self) -> None:
        """Re-emitting the same `tool_call_id` should not double-mount."""
        mounted: list[object] = []
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        payload = {
            "type": "ask_user",
            "questions": [{"question": "Name?", "type": "text"}],
            "tool_call_id": "tool-dedup",
        }
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(payload),
                    _ask_user_interrupt_chunk(payload),
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        tool_rows = [w for w in mounted if isinstance(w, ToolCallMessage)]
        assert len(tool_rows) == 1

    # No zero-question case: `AskUserRequest.questions` rejects an empty list,
    # so a cancelled call always carries at least one question and the count can
    # never be zero here. Zero and one took the same singular branch anyway
    # (`dismissed_question_count > 1`), so the case below still covers it.
    @pytest.mark.parametrize(
        ("question_count", "expected_message"),
        [
            (1, "Question dismissed. Tell the agent what you'd like instead."),
            (2, "Questions dismissed. Tell the agent what you'd like instead."),
        ],
    )
    async def test_ask_user_cancelled_marks_row_rejected_and_halts(
        self, question_count: int, expected_message: str
    ) -> None:
        """Cancelled result should reject the row and not resume generation."""
        mounted: list[object] = []
        token_events: list[str] = []
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "cancelled"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [
                                {"question": f"Question {index}?", "type": "text"}
                                for index in range(1, question_count + 1)
                            ],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )
        adapter._on_tokens_pending = lambda: token_events.append("pending")
        adapter._on_tokens_show = lambda *, approximate=False: token_events.append(
            f"show:{approximate}"
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(agent.stream_inputs) == 1
        assert "tool-1" not in adapter._current_tool_messages
        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert len(app_messages) == 1
        assert str(app_messages[0]._content) == expected_message
        assert token_events == ["pending", "show:False"]
        assert not adapter.stream_completed

    async def test_dismissed_questions_accumulate_across_cancelled_calls(self) -> None:
        """Two dismissed calls of one question each read as plural.

        The subject counts questions across every cancelled call in the batch, not
        questions within one call, so two single-question prompts still say
        "Questions". Pins the accumulation: overwriting instead of adding would
        leave the count at 1 and silently read as singular.
        """
        mounted: list[object] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
            future.set_result({"type": "cancelled"})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "updates",
                        {
                            "__interrupt__": [
                                SimpleNamespace(
                                    id=f"interrupt-{index}",
                                    value={
                                        "type": "ask_user",
                                        "questions": [
                                            {
                                                "question": f"Deploy {index}?",
                                                "type": "text",
                                            }
                                        ],
                                        "tool_call_id": f"ask-{index}",
                                    },
                                )
                                for index in (1, 2)
                            ]
                        },
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert len(app_messages) == 1
        assert str(app_messages[0]._content) == (
            "Questions dismissed. Tell the agent what you'd like instead."
        )

    async def test_undelivered_banner_names_a_rejection_when_nothing_was_dismissed(
        self,
    ) -> None:
        """A later-iteration rejection discards earlier answers and says so.

        `pending_ask_user` resets each stream iteration, so a rejection in a second
        iteration enters the halt branch via `not pending_ask_user` while the first
        iteration's answered row is still awaiting its deferred result. Those
        answers are discarded exactly as a dismissal would discard them, but no
        question was dismissed — the banner must name the rejection instead.
        """
        mounted: list[object] = []
        approval: asyncio.Future[object] = asyncio.Future()
        approval.set_result({"type": "reject"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            return approval

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
            future.set_result({"type": "answered", "answers": ["Alice"]})
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "ask-1",
                        }
                    )
                ],
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "read_file", "args": {"path": "notes.txt"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "read_file",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert [str(widget._content) for widget in app_messages] == [
            (
                "Command rejected, so answers to the other question(s) in this "
                "batch were not sent. Tell the agent what you'd like instead."
            )
        ]

    async def test_hitl_rejection_restores_token_display_before_halt(self) -> None:
        """Rejected approval should restore tokens before returning early."""
        mounted: list[object] = []
        token_events: list[str] = []
        future: asyncio.Future[object] = asyncio.Future()
        future.set_result({"type": "reject"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "read_file", "args": {"path": "notes.txt"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "read_file",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )
        adapter._on_tokens_pending = lambda: token_events.append("pending")
        adapter._on_tokens_show = lambda *, approximate=False: token_events.append(
            f"show:{approximate}"
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(agent.stream_inputs) == 1
        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert len(app_messages) == 1
        assert "Command rejected" in str(app_messages[0]._content)
        assert token_events == ["pending", "show:False"]

    async def test_hitl_rejection_with_reason_resumes_agent(self) -> None:
        """Rejected approval with a reason should resume so the agent can react."""
        mounted: list[object] = []
        future: asyncio.Future[object] = asyncio.Future()
        future.set_result({"type": "reject", "message": "use a safer command"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {"name": "execute", "args": {"command": "rm file"}}
                            ],
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(agent.stream_inputs) == 2
        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        decisions = resume_payload["interrupt-1"]["decisions"]
        assert decisions == [
            {
                "type": "reject",
                "message": "use a safer command",
            }
        ]
        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert not any("Command rejected" in str(msg._content) for msg in app_messages)

    async def test_server_operation_bare_rejection_resumes_agent(self) -> None:
        """A criteria agent must receive a bare rejection and finish without context."""
        mounted: list[object] = []
        future: asyncio.Future[object] = asyncio.Future()
        future.set_result({"type": "reject"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            mounted.append(widget)
            return True

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": [
                                {
                                    "name": "fetch_url",
                                    "args": {"url": "https://example.com"},
                                }
                            ],
                            "review_configs": [
                                {
                                    "action_name": "fetch_url",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
        )
        request = {
            "messages": [],
            "goal_criteria_request": {
                "request_id": "request-1",
                "kind": "create",
                "objective": "ship it",
            },
        }

        await execute_task_textual(
            user_input="",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
            graph_input=request,
        )

        assert len(agent.stream_inputs) == 2
        assert agent.stream_inputs[0] == request
        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        assert resume_payload["interrupt-1"]["decisions"] == [{"type": "reject"}]
        app_messages = [widget for widget in mounted if isinstance(widget, AppMessage)]
        assert not any("Command rejected" in str(msg._content) for msg in app_messages)

    async def test_ask_user_invalid_answers_payload_marks_row_error(self) -> None:
        """Non-list answers should mark row as error and pop it."""
        mounted: list[ToolCallMessage] = []
        error_calls: list[str] = []
        future: asyncio.Future[object] = asyncio.Future()
        future.set_result({"type": "answered", "answers": "not-a-list"})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                original = widget.set_error

                def _capture(error: str) -> None:
                    error_calls.append(error)
                    original(error)

                widget.set_error = _capture  # ty: ignore
                mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[object] | None:
            await asyncio.sleep(0)
            return future

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            # This test intentionally returns a malformed widget payload.
            request_ask_user=cast("Any", request_ask_user),
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        assert resume_payload["interrupt-1"]["status"] == "error"
        assert (
            resume_payload["interrupt-1"]["error"] == "invalid ask_user answers payload"
        )
        assert len(mounted) == 1
        assert "invalid ask_user answers payload" in error_calls
        assert "tool-1" not in adapter._current_tool_messages

    async def test_ask_user_unsupported_marks_row_error(self) -> None:
        """When no callback is registered, the mounted row gets an error."""
        mounted: list[ToolCallMessage] = []
        error_calls: list[str] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                original = widget.set_error

                def _capture(error: str) -> None:
                    error_calls.append(error)
                    original(error)

                widget.set_error = _capture  # ty: ignore
                mounted.append(widget)
            return True

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=None,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(mounted) == 1
        assert "ask_user not supported by this UI" in error_calls
        assert "tool-1" not in adapter._current_tool_messages

    async def test_ask_user_unsupported_dispatches_terminal_hooks(self) -> None:
        """The unsupported-UI ask_user branch closes its tool.use.

        With no `request_ask_user` callback the ask_user cannot run, so the
        branch must emit `tool.error` + an error `tool.result` carrying the
        canned unsupported message — otherwise its `tool.use` is unterminated.
        """
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=None,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
        assert ("tool.error", {"tool_names": ["ask_user"]}) in events
        result_payloads = [p for e, p in events if e == "tool.result"]
        assert len(result_payloads) == 1
        assert result_payloads[0]["tool_name"] == "ask_user"
        assert result_payloads[0]["tool_id"] == "tool-1"
        assert result_payloads[0]["tool_status"] == "error"
        assert result_payloads[0]["tool_output"] == "ask_user not supported by this UI"

    async def test_request_ask_user_returning_none_is_reported_as_error(self) -> None:
        """A `None` callback result should resume with explicit error status."""

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return None

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(agent.stream_inputs) >= 2
        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        ask_user_resume = resume_payload["interrupt-1"]
        assert ask_user_resume["status"] == "error"
        assert ask_user_resume["error"] == "ask_user callback returned no response"
        assert ask_user_resume["answers"] == [""]

    async def test_request_ask_user_mount_error_is_not_treated_as_cancel(self) -> None:
        """UI mount failures should resume with explicit error status."""

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            msg = "boom"
            raise RuntimeError(msg)

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        ask_user_resume = resume_payload["interrupt-1"]
        assert ask_user_resume["status"] == "error"
        assert ask_user_resume["error"] == "failed to display ask_user prompt"
        assert ask_user_resume["answers"] == [""]

    async def test_request_ask_user_missing_callback_is_reported_as_error(self) -> None:
        """ask_user interrupts without a UI callback should resume with error."""
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=None,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        ask_user_resume = resume_payload["interrupt-1"]
        assert ask_user_resume["status"] == "error"
        assert ask_user_resume["error"] == "ask_user not supported by this UI"
        assert ask_user_resume["answers"] == [""]

    async def test_spinner_reappears_after_ask_user_resume(self) -> None:
        """Spinner should re-show Thinking on each astream iteration.

        Regression for a gap where the model was working on the resume
        payload after an ask_user response but no spinner was visible.
        """
        statuses: list[str | None] = []

        async def record_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return None

        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": [{"question": "Name?", "type": "text"}],
                            "tool_call_id": "tool-1",
                        }
                    )
                ],
                [],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
            set_spinner=record_spinner,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        # Two astream iterations (interrupt, then resume) -> expect
        # Thinking set before each, and nothing above that count since
        # no tool calls stream in this test.
        assert len(agent.stream_inputs) == 2
        thinking_count = sum(1 for s in statuses if s == "Thinking")
        assert thinking_count == 2, (
            f"Expected Thinking spinner on each iteration; got {statuses}"
        )

    async def test_invalid_ask_user_interrupt_payload_raises_validation_error(
        self,
    ) -> None:
        """Missing required ask_user keys should fail validation at ingestion."""
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            # Missing required keys: `questions` and `tool_call_id`.
                        }
                    )
                ]
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with pytest.raises(ValidationError):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )


# ---------------------------------------------------------------------------
# Helpers for dict-iteration safety tests
# ---------------------------------------------------------------------------


def _make_tool_widget(
    name: str = "tool",
    args: dict | None = None,
    *,
    deferred_success_output: str | None = None,
) -> MagicMock:
    """Create a MagicMock that mimics a ToolCallMessage widget.

    Sets the public `tool_name`/`args` properties *and* the private
    `_tool_name`/`_args` fields, because different consumers read different ones
    (`_dispatch_terminal_tool_result_hooks` the properties,
    `_build_interrupted_ai_message` the privates). Use this rather than assembling
    a double inline, so the deferral pair below cannot drift into the illegal
    combination.

    Args:
        name: Tool name the double reports.
        args: Tool args the double reports.
        deferred_success_output: Set to a summary to model an answered `ask_user`
            row still awaiting its `ToolMessage`.
    """
    widget = MagicMock()
    widget.tool_name = name
    widget.args = args or {}
    widget._tool_name = name
    widget._args = args or {}
    # Both deferral attributes must be set explicitly. Left unset, MagicMock
    # auto-creates a truthy attribute, which reads as "this row already
    # succeeded" and silently excludes the double from terminal-hook and
    # interrupted-state handling — a passing test that asserts nothing.
    # `MagicMock(spec=ToolCallMessage)` does *not* help: the attributes exist on
    # the real class, so spec still auto-creates them.
    widget.deferred_success_output = deferred_success_output
    widget.is_awaiting_deferred_result = deferred_success_output is not None
    return widget


class TestAskUserHookBodySanitization:
    """`tool.result` for `ask_user` can never carry the answer transcript.

    The per-call-site substitution is positional: it depends on a live entry in the
    turn-local `deferred_tool_result_hooks` dict. These tests pin the structural
    backstop in `_dispatch_tool_result_hook`, which holds for any branch — including
    a `ToolMessage` that arrives on a later turn, when no deferral entry survives.
    """

    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(ASK_USER_ANSWERED_SUMMARY, id="answered"),
            pytest.param(ASK_USER_ANSWERED_NO_RESULT_SUMMARY, id="no-result"),
            pytest.param(ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY, id="not-delivered"),
            pytest.param(ASK_USER_CANCELLED_SUMMARY, id="cancelled"),
            pytest.param(ASK_USER_FAILED_SUMMARY, id="failed"),
            # Widget-failure bodies are free text by design (see
            # `ASK_USER_FAILED_SUMMARY`'s docstring) and contain no user input, so
            # the guard must be a denylist of the transcript shape rather than an
            # allowlist of constants — otherwise it rewrites these.
            pytest.param("ask_user not supported by this UI", id="unsupported"),
            pytest.param("invalid ask_user answers payload", id="invalid-payload"),
        ],
    )
    def test_legitimate_bodies_pass_through(self, body: str) -> None:
        """Every body a real call site passes must survive unchanged.

        Guards against the backstop silently rewriting a legitimate body — which
        would break the hook contracts those constants document.
        """
        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
        ) as dispatch:
            _dispatch_tool_result_hook("ask_user", "ask-1", {}, "success", body)

        assert dispatch.call_args[0][1]["tool_output"] == body


class TestSetRunningDeferredGuard:
    """A spinner must never visibly un-answer an `ask_user` row.

    The `set_running` sweeps run *after* the `ask_user` resolution loop in the same
    `pending_interrupts` pass, and are not namespace scoped for the main agent, so a
    batch mixing a question with a gated or hook-resolved tool reaches the answered
    row.
    """


class _MutatingItemsDict(dict):  # noqa: FURB189  # must subclass dict to override C-level iteration
    """Dict whose `.items()` deletes another key mid-iteration.

    This deterministically reproduces the `RuntimeError: dictionary
    changed size during iteration` that occurs when async tool-result
    callbacks mutate `_current_tool_messages` while the HITL approval
    loop is iterating over it.

    We intentionally subclass `dict` (not `UserDict`) because we
    need to override the C-level iteration that triggers the error.
    """

    def items(self) -> Generator[tuple[str, Any]]:  # ty: ignore
        """Yield items while mutating the dict mid-iteration."""
        it = iter(dict.items(self))
        first = next(it)
        # Remove a *different* key while iteration is in progress.
        remaining = [k for k in self if k != first[0]]
        if remaining:
            del self[remaining[0]]
        yield first
        yield from it


class _MutatingValuesDict(dict):  # noqa: FURB189  # must subclass dict to override C-level iteration
    """Dict whose `.values()` deletes a key mid-iteration.

    We intentionally subclass `dict` (not `UserDict`) because we
    need to override the C-level iteration that triggers the error.
    """

    def values(self) -> Generator[Any]:  # ty: ignore
        """Yield values while mutating the dict mid-iteration."""
        it = iter(dict.values(self))
        first = next(it)
        # Remove the first key to trigger size-change error.
        first_key = next(iter(self))
        del self[first_key]
        yield first
        yield from it


class TestDictIterationSafety:
    """Regression tests for #956.

    Parallel tool calls can modify `adapter._current_tool_messages`
    while another coroutine iterates over it, raising
    `RuntimeError: dictionary changed size during iteration`.

    The fix wraps every iteration with `list()` so a snapshot is
    taken before the loop body runs.  These tests prove the fix is
    necessary and sufficient.
    """

    # -- Test A: bare iteration over a mutating dict raises ----

    def test_items_iteration_fails_without_list(self) -> None:
        """Iterating .items() on a concurrently-mutated dict raises."""
        d = _MutatingItemsDict(
            {f"id_{i}": _make_tool_widget(f"t{i}") for i in range(3)}
        )
        with pytest.raises(RuntimeError, match="changed size"):
            for _ in d.items():
                pass

    def test_values_iteration_fails_without_list(self) -> None:
        """Iterating .values() on a concurrently-mutated dict raises."""
        d = _MutatingValuesDict(
            {f"id_{i}": _make_tool_widget(f"t{i}") for i in range(3)}
        )
        with pytest.raises(RuntimeError, match="changed size"):
            for _ in d.values():
                pass

    # -- Test B: list() snapshot protects iteration ----

    # -- Test C: _build_interrupted_ai_message uses list() ----

    def test_build_interrupted_ai_message_safe(self) -> None:
        """_build_interrupted_ai_message correctly builds an AIMessage.

        Verifies the function reconstructs tool calls and content from
        the provided widget dict. The `list()` snapshot inside the
        production code protects against external async mutation at
        `await` boundaries, which cannot be deterministically simulated
        in a synchronous unit test.
        """
        widgets = {
            f"id_{i}": _make_tool_widget(f"tool_{i}", {"k": i}) for i in range(4)
        }
        pending_text: dict[tuple, str] = {(): "hello"}
        result = _build_interrupted_ai_message(pending_text, widgets)
        assert result is not None
        assert result.content == "hello"
        assert len(result.tool_calls) == 4
        names = {tc["name"] for tc in result.tool_calls}
        assert names == {"tool_0", "tool_1", "tool_2", "tool_3"}

    def test_current_turn_tool_ids_stop_at_user_boundary(self) -> None:
        """Repeated IDs from an earlier turn do not suppress new partial calls."""
        from langchain_core.messages import AIMessage, HumanMessage

        state = SimpleNamespace(
            values={
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "reused", "name": "execute", "args": {}}],
                    ),
                    HumanMessage(content="next turn"),
                    AIMessage(
                        content="",
                        tool_calls=[{"id": "current", "name": "execute", "args": {}}],
                    ),
                ]
            }
        )

        assert _tool_call_ids_from_current_turn(state) == {"current"}

    def test_serialized_checkpoint_tool_ids_are_supported(self) -> None:
        """Remote state snapshots remain serialized at this boundary."""
        state = SimpleNamespace(
            values={
                "messages": [
                    {"type": "human", "content": "run it"},
                    {
                        "type": "ai",
                        "content": "",
                        "tool_calls": [{"id": "call-1", "name": "execute", "args": {}}],
                    },
                ]
            }
        )

        assert _tool_call_ids_from_current_turn(state) == {"call-1"}

    def test_build_interrupted_ai_message_empty(self) -> None:
        """Returns None when there is no text and no tool calls."""
        result = _build_interrupted_ai_message({}, {})
        assert result is None

    def test_build_interrupted_ai_message_omits_deferred_rows(self) -> None:
        """A row awaiting its deferred result must not be re-added as a tool call.

        An answered `ask_user` stays tracked until its `ToolMessage` arrives, so a
        cancel in that window reaches here with the row present. The graph already
        owns that tool call in its checkpoint; adding it appends a second
        `tool_use` with no matching `tool_result`, which the provider rejects as
        an opaque 400 several turns later with nothing pointing back here.
        """
        widgets = {
            "id_0": _make_tool_widget("execute", {"command": "ls"}),
            "ask-1": _make_tool_widget(
                "ask_user",
                {"questions": [{"question": "Name?"}]},
                deferred_success_output=ASK_USER_ANSWERED_SUMMARY,
            ),
            "id_2": _make_tool_widget("read_file", {"path": "a.txt"}),
        }

        result = _build_interrupted_ai_message({(): "hi"}, widgets)

        assert result is not None
        assert [tc["id"] for tc in result.tool_calls] == ["id_0", "id_2"]

    def test_build_interrupted_ai_message_deferred_only_is_empty(self) -> None:
        """A lone deferred row leaves nothing to recover, so no AIMessage."""
        widgets = {
            "ask-1": _make_tool_widget(
                "ask_user",
                {"questions": [{"question": "Name?"}]},
                deferred_success_output=ASK_USER_ANSWERED_SUMMARY,
            )
        }

        assert _build_interrupted_ai_message({}, widgets) is None

    def test_settled_deferred_row_is_omitted_too(self) -> None:
        """A row that already fell back is skipped as well, not only an awaiting one.

        The hazard is that the graph *owns* this tool call: `defer_success` is only
        ever called after the `ask_user` interrupt fired, which happens after the
        model node commits, so the checkpoint already holds the `AIMessage` with
        this `tool_call`. Settling the row is a rendering event — it does not
        un-own the call. Appending it here would emit a second `tool_use` with no
        matching `tool_result`, which the provider rejects turns later as an opaque
        400.

        So the skip keys on `deferred_success_output`, not
        `is_awaiting_deferred_result`. A settled-but-still-tracked row is reachable:
        a permission hook returning `plan.interrupted` settles it via
        `set_rejected` without popping it, and the turn still resumes.
        """
        widget = _make_tool_widget(
            "ask_user",
            {"questions": [{"question": "Name?"}]},
            deferred_success_output=ASK_USER_ANSWERED_SUMMARY,
        )
        widget.is_awaiting_deferred_result = False

        result = _build_interrupted_ai_message({}, {"ask-1": widget})

        assert result is None


# ---------------------------------------------------------------------------
# tool.use / tool.result hook dispatch (textual path)
# ---------------------------------------------------------------------------


class TestToolHooksTextual:
    """Tests for tool.use and tool.result hook dispatch in execute_task_textual."""

    async def test_mount_failure_does_not_suppress_real_tool_result(self) -> None:
        """A widget mount failure still lets the real tool.result dispatch.

        tool.use fires when the tool call is parsed. If `_mount_message` raises,
        the pending call must stay tracked for correlation so the later real
        ToolMessage reports the actual status/output instead of being suppressed
        by a synthetic UI-mount error.
        """

        async def failing_mount(widget: object) -> bool:
            await asyncio.sleep(0)
            # Simulate a mount failure only for the tool row (assistant/other
            # widgets still mount), so the guard under test is exercised.
            if isinstance(widget, ToolCallMessage):
                msg = "mount boom"
                raise RuntimeError(msg)  # noqa: TRY004  # simulated failure, not a type guard
            return True

        chunks = [
            (
                (),
                "messages",
                (_tool_call_message("read_file", {"path": "foo.py"}, "call-1"), {}),
            ),
            # The real result still arrives after the mount failed; it must be
            # the authoritative terminal tool.result.
            (
                (),
                "messages",
                (ToolMessage(content="ok", tool_call_id="call-1"), {}),
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=failing_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
        assert (
            "tool.use",
            {
                "tool_name": "read_file",
                "tool_id": "call-1",
                "tool_args": {"path": "foo.py"},
            },
        ) in events
        assert ("tool.error", {"tool_names": ["read_file"]}) not in events
        result_payloads = [p for e, p in events if e == "tool.result"]
        assert result_payloads == [
            {
                "tool_name": "read_file",
                "tool_id": "call-1",
                "tool_args": {"path": "foo.py"},
                "tool_status": "success",
                "tool_output": "ok",
            }
        ]

    async def test_clean_completion_closes_unresulted_tool_use(self) -> None:
        """A tool.use with no ToolMessage is closed on a clean stream end.

        Parity with the headless orphan drain (`_dispatch_orphaned_tool_result_
        hooks`): a graph that ends the turn after emitting a tool call whose
        result never streams must still terminate the tool.use rather than
        leaving it dangling and the widget stuck "Running" across turns.
        """
        chunks = [
            (
                (),
                "messages",
                (_tool_call_message("read_file", {"path": "foo.py"}, "call-1"), {}),
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with patch(
            "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
        ) as mock_dispatch:
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        events = [(c[0][0], c[0][1]) for c in mock_dispatch.call_args_list]
        assert (
            "tool.use",
            {
                "tool_name": "read_file",
                "tool_id": "call-1",
                "tool_args": {"path": "foo.py"},
            },
        ) in events
        assert ("tool.error", {"tool_names": ["read_file"]}) in events
        result_payloads = [p for e, p in events if e == "tool.result"]
        assert result_payloads == [
            {
                "tool_name": "read_file",
                "tool_id": "call-1",
                "tool_args": {"path": "foo.py"},
                "tool_status": "error",
                "tool_output": "Stream ended before tool result",
            }
        ]
        # Tracking is cleared so the orphan can't leak into the next turn.
        assert adapter._current_tool_messages == {}

    async def test_auto_denied_tool_result_skips_uncorrelated_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A synthetic auto-mode denial does not log the uncorrelated warning.

        Covers the adapter branch given an already-marked message. A no-argument
        call such as `onepassword_authenticate` streams no args, so no widget
        mounts and its denial result arrives uncorrelated. The marker must
        suppress the warning while the tool.result hook still fires with empty
        args.

        That the marker reaches this point is covered separately by
        `test_policy_denial_marker_survives_server_round_trip`.
        """
        from deepagents_code.auto_mode import AUTO_DENIED_METADATA_KEY

        chunks = [
            (
                (),
                "messages",
                (
                    ToolMessage(
                        content="Auto denied [credential_access]: not authorized",
                        tool_call_id="call-1",
                        name="onepassword_authenticate",
                        status="error",
                        additional_kwargs={AUTO_DENIED_METADATA_KEY: True},
                    ),
                    {},
                ),
            ),
        ]
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        with (
            caplog.at_level("WARNING", logger="deepagents_code.tui.textual_adapter"),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        result_payloads = [
            c[0][1] for c in mock_dispatch.call_args_list if c[0][0] == "tool.result"
        ]
        assert len(result_payloads) == 1
        assert result_payloads[0]["tool_id"] == "call-1"
        assert result_payloads[0]["tool_args"] == {}
        assert not any(
            "call-1" in record.message
            and "no correlated" in record.message
            and record.levelname == "WARNING"
            for record in caplog.records
        )

    async def test_ask_user_interrupt_dispatches_tool_hooks(self) -> None:
        """ask_user interrupt rows emit tool.use and tool.result hooks."""
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        questions: list[Question] = [{"question": "Name?", "type": "text"}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": questions,
                            "tool_call_id": "ask-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="answered via middleware",
                                tool_call_id="ask-1",
                                name="ask_user",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        mock_dispatch_background.assert_any_call(
            "tool.use",
            {
                "tool_name": "ask_user",
                "tool_id": "ask-1",
                "tool_args": {"questions": questions},
            },
        )

        tool_result_calls = [
            c
            for c in mock_dispatch_background.call_args_list
            if c[0][0] == "tool.result"
        ]
        assert len(tool_result_calls) == 1
        assert tool_result_calls[0][0][1] == {
            "tool_name": "ask_user",
            "tool_id": "ask-1",
            "tool_args": {"questions": questions},
            "tool_status": "success",
            "tool_output": "User answered",
        }

    async def test_ask_user_result_hook_survives_widget_success_failure(
        self,
    ) -> None:
        """ask_user result hooks dispatch even if the row update fails."""
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": ["Alice"]})

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        async def mount_message(widget: object) -> bool:
            if isinstance(widget, ToolCallMessage) and widget.tool_name == "ask_user":

                def fail_success(_output: str) -> None:
                    msg = "row was unmounted"
                    raise RuntimeError(msg)

                widget.set_success = fail_success  # ty: ignore
            await asyncio.sleep(0)
            return True

        questions: list[Question] = [{"question": "Name?", "type": "text"}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": questions,
                            "tool_call_id": "ask-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="answered via middleware",
                                tool_call_id="ask-1",
                                name="ask_user",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        tool_result_calls = [
            c
            for c in mock_dispatch_background.call_args_list
            if c[0][0] == "tool.result"
        ]
        assert len(tool_result_calls) == 1
        # `tool_output` is the bare summary, never the transcript: user-typed
        # answers must not be forwarded to hook scripts. Compared against the
        # constant so rewording it fails here rather than silently widening the
        # payload.
        assert tool_result_calls[0][0][1] == {
            "tool_name": "ask_user",
            "tool_id": "ask-1",
            "tool_args": {"questions": questions},
            "tool_status": "success",
            "tool_output": ASK_USER_ANSWERED_SUMMARY,
        }

    async def test_yolo_permission_hook_can_reject_before_auto_approval(self) -> None:
        """YOLO still invokes configured permission hooks before resolution."""
        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [],
                        }
                    )
                ],
                [],
            ]
        )
        on_permission_request = AsyncMock(
            return_value=PermissionPlan(
                (
                    permission_hook_outcome(
                        PermissionRequestDecision(
                            event=HookEvent.PERMISSION_REQUEST,
                            permission=PermissionEffect(
                                behavior="deny",
                                reason="blocked by hook",
                            ),
                        )
                    ),
                )
            )
        )
        request_approval = AsyncMock()
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        with (
            _handlers_for(HookEvent.PERMISSION_REQUEST),
            patch.object(HooksManager, "on_permission_request", on_permission_request),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=True),
                adapter=adapter,
            )

        request_approval.assert_not_awaited()
        on_permission_request.assert_awaited_once()
        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        assert resume_payload["interrupt-1"]["decisions"] == [
            {"type": "reject", "message": "blocked by hook"}
        ]

    async def test_hitl_reasoned_reject_preserves_tool_args_for_result(self) -> None:
        """A reasoned HITL reject keeps args until the resumed ToolMessage."""
        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="Tool approval rejected",
                                tool_call_id="tool-1",
                                status="error",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "use another command"})
            return future

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert len(agent.stream_inputs) == 2
        tool_result_calls = [
            c
            for c in mock_dispatch_background.call_args_list
            if c[0][0] == "tool.result"
        ]
        assert len(tool_result_calls) == 1
        assert tool_result_calls[0][0][1] == {
            "tool_name": "execute",
            "tool_id": "tool-1",
            "tool_args": {"command": "echo hi"},
            "tool_status": "error",
            "tool_output": "Tool approval rejected",
        }

    async def test_hitl_reasoned_reject_keeps_row_rejected(self) -> None:
        """A reasoned reject that resumes must not flip the row to Error.

        The resumed synthetic reject `ToolMessage` fires the terminal hook via
        the mounted branch, which also calls `set_error`; the widget must keep
        its rejected state because `set_error`/`set_success` no-op once a row is
        terminal-rejected. Guards against the row flipping "Rejected" -> "Error".
        """
        mounted: list[ToolCallMessage] = []

        async def capture_mount(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted.append(widget)
            return True

        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content="Tool approval rejected",
                                tool_call_id="tool-1",
                                status="error",
                            ),
                            {},
                        ),
                    ),
                ],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "use another command"})
            return future

        adapter = TextualUIAdapter(
            mount_message=capture_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        assert len(agent.stream_inputs) == 2
        execute_widgets = [w for w in mounted if w.tool_name == "execute"]
        assert len(execute_widgets) == 1
        # Stayed rejected despite the resumed error ToolMessage driving set_error.
        assert execute_widgets[0]._status == "rejected"

    async def test_hitl_reasoned_reject_forwards_raw_reason(self) -> None:
        """The middleware receives the raw reason and the row renders it unchanged."""
        mounted: list[ToolCallMessage] = []

        async def capture_mount(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted.append(widget)
            return True

        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-1"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    ),
                ],
                [],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "use another command"})
            return future

        adapter = TextualUIAdapter(
            mount_message=capture_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        assert resume_payload["interrupt-1"]["decisions"] == [
            {"type": "reject", "message": "use another command"}
        ]
        execute_widgets = [w for w in mounted if w.tool_name == "execute"]
        assert len(execute_widgets) == 1
        assert execute_widgets[0]._reject_reason == "use another command"

    async def test_hitl_blank_reject_reason_stays_bare(self) -> None:
        """A whitespace-only reason must not synthesize an empty framed reason."""
        action_requests = [{"name": "execute", "args": {"command": "echo hi"}}]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                }
                            ],
                        }
                    )
                ],
                [],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject", "message": "   "})
            return future

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        await execute_task_textual(
            user_input="hello",
            agent=agent,
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )

        # A blank reason is a bare reject: the turn aborts instead of resuming,
        # so the upstream canned rejection wording is what the model would see.
        assert len(agent.stream_inputs) == 1

    async def test_hitl_bare_reject_dispatches_hooks_for_every_tool(self) -> None:
        """A batch bare-reject closes each pending tool's tool.use, per tool.

        `_dispatch_terminal_tool_result_hooks` loops over every mounted tool, so
        rejecting a parallel batch must emit one tool.error + one tool.result for
        each tool, each carrying its own id and args — not just the first.
        """
        action_requests = [
            {"name": "execute", "args": {"command": "echo hi"}},
            {"name": "write_file", "args": {"path": "foo.py"}},
        ]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "execute", {"command": "echo hi"}, "tool-1"
                            ),
                            {},
                        ),
                    ),
                    (
                        (),
                        "messages",
                        (
                            _tool_call_message(
                                "write_file", {"path": "foo.py"}, "tool-2"
                            ),
                            {},
                        ),
                    ),
                    _hitl_interrupt_chunk(
                        {
                            "action_requests": action_requests,
                            "review_configs": [
                                {
                                    "action_name": "execute",
                                    "allowed_decisions": ["approve", "reject"],
                                },
                                {
                                    "action_name": "write_file",
                                    "allowed_decisions": ["approve", "reject"],
                                },
                            ],
                        }
                    ),
                ],
                [],
            ]
        )

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject"})
            return future

        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=request_approval,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        calls = mock_dispatch_background.call_args_list
        results = {
            c[0][1]["tool_id"]: c[0][1] for c in calls if c[0][0] == "tool.result"
        }
        errors = sorted(
            c[0][1]["tool_names"][0] for c in calls if c[0][0] == "tool.error"
        )
        assert set(results) == {"tool-1", "tool-2"}
        assert results["tool-1"]["tool_args"] == {"command": "echo hi"}
        assert results["tool-1"]["tool_status"] == "error"
        assert results["tool-2"]["tool_args"] == {"path": "foo.py"}
        assert results["tool-2"]["tool_status"] == "error"
        assert errors == ["execute", "write_file"]

    @pytest.mark.parametrize(
        ("cancelled_question_count", "expected_subject"),
        [(1, "Question"), (2, "Questions")],
    )
    async def test_answered_ask_user_settles_when_a_sibling_is_cancelled(
        self,
        cancelled_question_count: int,
        expected_subject: str,
    ) -> None:
        """Cancelling one `ask_user` call reports an answered sibling as undelivered.

        Needs two parallel `ask_user` tool calls: a single widget cancels its whole
        prompt, never one question within it. `ASK_USER_TOOL_DESCRIPTION` tells the
        model to group questions into one call, so this is an edge case — but
        nothing enforces it, and the data loss below is silent without this.

        A cancel halts the turn by returning *before* `Command(resume=...)`, so the
        resume payload — including this row's answers — is discarded. The answers
        never reach the graph, and the inline widget is already unmounted, so they
        are unrecoverable.

        The row must therefore not spin for the rest of the session, and must not
        report the ordinary answered success either: `ask_user` results double as
        authorization records, and a `"success"` here would record an authorization
        that never took effect. It settles as an error carrying
        `ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY`, distinct from
        `ASK_USER_ANSWERED_NO_RESULT_SUMMARY` (answers delivered, tool never
        completed).

        The banner naming that loss is asserted here too, parametrized so the
        dismissed subject is exercised in both singular and plural: this is the
        only path that renders it inside the longer sentence.
        """
        mounted: list[ToolCallMessage] = []
        app_messages: list[AppMessage] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted.append(widget)
            elif isinstance(widget, AppMessage):
                app_messages.append(widget)
            return True

        results: list[AskUserWidgetResult] = [
            {"type": "answered", "answers": ["Alice"]},
            {"type": "cancelled"},
        ]

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
            future.set_result(results.pop(0))
            return future

        answered_qs: list[Question] = [{"question": "Name?", "type": "text"}]
        cancelled_qs: list[Question] = [
            {"question": f"Deploy {index}?", "type": "text"}
            for index in range(1, cancelled_question_count + 1)
        ]
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    (
                        (),
                        "updates",
                        {
                            "__interrupt__": [
                                SimpleNamespace(
                                    id="interrupt-1",
                                    value={
                                        "type": "ask_user",
                                        "questions": answered_qs,
                                        "tool_call_id": "ask-1",
                                    },
                                ),
                                SimpleNamespace(
                                    id="interrupt-2",
                                    value={
                                        "type": "ask_user",
                                        "questions": cancelled_qs,
                                        "tool_call_id": "ask-2",
                                    },
                                ),
                            ]
                        },
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        # The answered row reached a terminal state rather than staying pending,
        # and it reports the delivery failure rather than a success.
        answered_row = next(
            row for row in mounted if row._args["questions"] == answered_qs
        )
        assert answered_row.is_success is False
        assert answered_row._output == ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY
        # Nothing is left tracked to leak into the next turn's sweeps.
        assert adapter._current_tool_messages == {}
        # Its `tool.use` is closed by an error naming the discarded answers — never
        # by a success, and never carrying the answer text.
        payloads = {
            c[0][1]["tool_id"]: c[0][1]
            for c in mock_dispatch_background.call_args_list
            if c[0][0] == "tool.result"
        }
        assert payloads["ask-1"] == {
            "tool_name": "ask_user",
            "tool_id": "ask-1",
            "tool_args": {"questions": answered_qs},
            "tool_status": "error",
            "tool_output": ASK_USER_ANSWERED_NOT_DELIVERED_SUMMARY,
        }
        # Whole-payload equality above already excludes it, but assert explicitly:
        # the answer must not reach a hook script by any route.
        assert "Alice" not in str(mock_dispatch_background.call_args_list)
        assert payloads["ask-2"]["tool_status"] == "error"
        assert payloads["ask-2"]["tool_output"] == ASK_USER_CANCELLED_SUMMARY
        # The banner is the user's only signal that the answers are gone, so pin
        # it exactly — a dropped space in the implicit concatenation would show.
        assert len(app_messages) == 1
        assert str(app_messages[0]._content) == (
            f"{expected_subject} dismissed, so answers to the other question(s) "
            "in this batch were not sent. Tell the agent what you'd like instead."
        )

    @pytest.mark.parametrize(
        ("tool_status", "transcript"),
        [
            pytest.param("success", "Q: Name?\nA: Alice", id="success"),
            pytest.param(
                "error",
                "Q: Name?\nA: (error: expected 1 answer, got 0)",
                id="validation-error",
            ),
        ],
    )
    async def test_answered_ask_user_row_survives_a_co_occurring_reject(
        self,
        tool_status: Literal["success", "error"],
        transcript: str,
    ) -> None:
        """The reject sweep must preserve the authoritative ask_user result.

        Deferring the row's settlement to its streamed `ToolMessage` left it in
        `_current_tool_messages`, where every teardown sweep treats a tracked row
        as a failure. A bare reject in the same interrupt batch must leave that
        row tracked so either the transcript or the middleware's validation error
        can replace the provisional success.
        """
        mounted: list[ToolCallMessage] = []

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted.append(widget)
            return True

        questions: list[Question] = [{"question": "Name?", "type": "text"}]
        ask_interrupt = SimpleNamespace(
            id="ask-int",
            value={
                "type": "ask_user",
                "questions": questions,
                "tool_call_id": "ask-1",
            },
        )
        hitl_interrupt = SimpleNamespace(
            id="hitl-int",
            value={
                "action_requests": [
                    {"name": "execute", "args": {"command": "echo hi"}}
                ],
                "review_configs": [
                    {
                        "action_name": "execute",
                        "allowed_decisions": ["approve", "reject"],
                    }
                ],
            },
        )
        agent = _SequencedAgent(
            streams_by_call=[
                [((), "updates", {"__interrupt__": [ask_interrupt, hitl_interrupt]})],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content=transcript,
                                tool_call_id="ask-1",
                                name="ask_user",
                                status=tool_status,
                            ),
                            {},
                        ),
                    )
                ],
            ]
        )

        ask_future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        ask_future.set_result({"type": "answered", "answers": ["Alice"]})

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return ask_future

        async def request_approval(
            _action_requests: list[dict[str, Any]],
            _assistant_id: str | None,
        ) -> asyncio.Future[object]:
            await asyncio.sleep(0)
            future: asyncio.Future[object] = asyncio.Future()
            future.set_result({"type": "reject"})
            return future

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=request_approval,
            request_ask_user=request_ask_user,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch("deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        ask_row = next(row for row in mounted if row.tool_name == "ask_user")
        assert ask_row._status == tool_status
        assert ask_row._output == transcript
        assert ask_row.deferred_success_output is None

    @pytest.mark.parametrize("answers", [[], ["Alice", "blue"]])
    async def test_ask_user_uses_authoritative_mismatch_result(
        self, answers: list[str]
    ) -> None:
        """The streamed middleware result controls row and terminal hook status."""
        mounted: list[ToolCallMessage] = []
        future: asyncio.Future[AskUserWidgetResult] = asyncio.Future()
        future.set_result({"type": "answered", "answers": answers})

        async def mount_message(widget: object) -> bool:
            await asyncio.sleep(0)
            if isinstance(widget, ToolCallMessage):
                mounted.append(widget)
            return True

        async def request_ask_user(
            _questions: list[Question],
        ) -> asyncio.Future[AskUserWidgetResult] | None:
            await asyncio.sleep(0)
            return future

        questions: list[Question] = [{"question": "Name?", "type": "text"}]
        error = f"ask_user answer count mismatch (expected 1, got {len(answers)})"
        transcript = f"Q: Name?\nA: (error: {error})"
        agent = _SequencedAgent(
            streams_by_call=[
                [
                    _ask_user_interrupt_chunk(
                        {
                            "type": "ask_user",
                            "questions": questions,
                            "tool_call_id": "ask-1",
                        }
                    )
                ],
                [
                    (
                        (),
                        "messages",
                        (
                            ToolMessage(
                                content=transcript,
                                tool_call_id="ask-1",
                                name="ask_user",
                                status="error",
                            ),
                            {},
                        ),
                    )
                ],
            ]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            request_ask_user=request_ask_user,
        )

        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"
            ) as mock_dispatch_background,
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        resume_cmd = agent.stream_inputs[1]
        assert isinstance(resume_cmd, Command)
        resume_payload = cast("dict[str, dict[str, Any]]", resume_cmd.resume)
        assert resume_payload["interrupt-1"] == {"answers": answers}
        assert len(mounted) == 1
        assert mounted[0]._status == "error"
        assert mounted[0]._output == transcript
        assert "tool.error" in [
            call[0][0] for call in mock_dispatch_background.call_args_list
        ]
        result_payloads = [
            call[0][1]
            for call in mock_dispatch_background.call_args_list
            if call[0][0] == "tool.result"
        ]
        assert len(result_payloads) == 1
        assert result_payloads[0]["tool_status"] == "error"
        assert result_payloads[0]["tool_output"] == ASK_USER_FAILED_SUMMARY


# ---------------------------------------------------------------------------
# Cross-surface hook parity
# ---------------------------------------------------------------------------


def _normalize_hook_calls(
    calls: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, tuple[tuple[str, Any], ...]]]:
    """Turn captured (event, payload) calls into an order-independent form.

    Tool hooks are dispatched fire-and-forget and may be observed in any order
    (the parity contract only guarantees the *set* of events is identical across
    surfaces, not their arrival order), so sort by event + tool id/name and
    freeze each payload into a hashable, comparable tuple.
    """
    # Dict keys are unique, so tuples sort by key alone and the (possibly
    # non-comparable) values are never compared.
    frozen = [(event, tuple(sorted(payload.items()))) for event, payload in calls]
    return sorted(frozen, key=repr)


def _run_headless_surface(
    tool_call_blocks: list[dict[str, Any]],
    tool_message: ToolMessage | None,
) -> list[tuple[str, dict[str, Any]]]:
    """Drive the headless surface and capture its fire-and-forget hook calls.

    Feeds the tool-call blocks through `_process_ai_message` (as one streamed
    `AIMessage`) then the terminal `ToolMessage` through `_process_message_chunk`
    — the same functions the real `-p` runner uses.
    """
    calls: list[tuple[str, dict[str, Any]]] = []

    def _capture(event: str, payload: Any) -> None:  # noqa: ANN401
        calls.append((event, dict(payload)))

    state = StreamState(quiet=True)
    console = Console(quiet=True)
    file_op_tracker = MagicMock()
    file_op_tracker.complete_with_message.return_value = None

    ai_msg = MagicMock(spec=AIMessage)
    ai_msg.content_blocks = tool_call_blocks

    with patch(
        "deepagents_code.client.non_interactive.dispatch_hook_fire_and_forget",
        side_effect=_capture,
    ):
        _process_ai_message(ai_msg, state, console)
        if tool_message is not None:
            _process_message_chunk((tool_message, {}), state, console, file_op_tracker)
    return calls


async def _run_textual_surface(
    stream_chunks: list[tuple[Any, ...]],
) -> list[tuple[str, dict[str, Any]]]:
    """Drive the TUI surface and capture its fire-and-forget hook calls.

    Runs the equivalent `messages` stream through `execute_task_textual` — the
    same entrypoint the interactive REPL uses.
    """
    calls: list[tuple[str, dict[str, Any]]] = []

    def _capture(event: str, payload: Any) -> None:  # noqa: ANN401
        calls.append((event, dict(payload)))

    adapter = TextualUIAdapter(
        mount_message=_mock_mount,
        update_status=_noop_status,
        request_approval=_mock_approval,
    )
    with patch(
        "deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget",
        side_effect=_capture,
    ):
        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(stream_chunks),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
        )
    return calls


class TestCrossSurfaceHookParity:
    """The headless and TUI surfaces emit identical hook payload *sets*.

    The dispatch/gating/correlation layers are implemented separately in each
    surface and kept in sync by hand (see the parity contract in `_tool_stream`).
    These tests feed one scenario through both real surfaces and assert the
    emitted `tool.use`/`tool.result`/`tool.error` payloads match, so a future
    edit to one surface's gating that is not mirrored in the other fails loudly
    rather than shipping green.
    """

    async def test_structured_content_output_parity(self) -> None:
        """List/structured tool output formats identically across surfaces.

        `tool_output` for multimodal / MCP content-block results must run through
        the same formatter on both surfaces; a regression to a raw `str(list)`
        repr on either would break this parity (and this scenario is the one the
        four scalar-content cases can't catch).
        """
        from deepagents_code.tool_display import format_tool_message_content

        content: list[Any] = [
            {"type": "text", "text": "line one"},
            {"type": "text", "text": "line two"},
        ]
        headless = _run_headless_surface(
            [
                {
                    "type": "tool_call",
                    "name": "read_file",
                    "id": "call-1",
                    "index": 0,
                    "args": {"path": "foo.py"},
                }
            ],
            ToolMessage(
                content=content,
                tool_call_id="call-1",
                name="read_file",
                status="success",
            ),
        )
        textual = await _run_textual_surface(
            [
                (
                    (),
                    "messages",
                    (_tool_call_message("read_file", {"path": "foo.py"}, "call-1"), {}),
                ),
                (
                    (),
                    "messages",
                    (
                        ToolMessage(
                            content=content,
                            tool_call_id="call-1",
                            name="read_file",
                            status="success",
                        ),
                        {},
                    ),
                ),
            ]
        )
        assert _normalize_hook_calls(headless) == _normalize_hook_calls(textual)
        # Guard the specific divergence risk: the formatted output, not a list
        # repr. Both surfaces must equal the shared formatter's result.
        expected = format_tool_message_content(content)
        result_output = next(
            payload["tool_output"]
            for event, payload in headless
            if event == "tool.result"
        )
        assert result_output == expected
        assert result_output != str(content)

    async def test_errored_tool_call_parity(self) -> None:
        """An error result co-fires tool.error alongside tool.result on both."""
        blocks = [
            {
                "type": "tool_call",
                "name": "run_shell",
                "id": "call-9",
                "index": 0,
                "args": {"command": "false"},
            }
        ]
        headless = _run_headless_surface(
            blocks,
            ToolMessage(
                content="boom",
                tool_call_id="call-9",
                name="run_shell",
                status="error",
            ),
        )
        textual = await _run_textual_surface(
            [
                (
                    (),
                    "messages",
                    (
                        _tool_call_message("run_shell", {"command": "false"}, "call-9"),
                        {},
                    ),
                ),
                (
                    (),
                    "messages",
                    (
                        ToolMessage(
                            content="boom",
                            tool_call_id="call-9",
                            name="run_shell",
                            status="error",
                        ),
                        {},
                    ),
                ),
            ]
        )
        assert _normalize_hook_calls(headless) == _normalize_hook_calls(textual)
        events = sorted(event for event, _ in headless)
        assert events == ["tool.error", "tool.result", "tool.use"]


class TestTextualEndOfStreamDiagnostics:
    """The TUI logs both end-of-stream diagnostics for unemitted buffers."""

    async def test_logs_unparsed_and_idless_buffers_at_stream_end(self, caplog) -> None:
        """Buffers that never mounted are classified into the two log lines.

        Drives the real `execute_task_textual` to a clean stream end with two
        buffers left behind: one whose args never parse (with an id) and one
        whose args parse but carry no id. Both never mount a widget or fire a
        `tool.use`, so they survive to the diagnostic block. Pins that the shared
        `count_unemitted_tool_calls` counts are wired to the correct TUI log
        lines — a swapped count, deleted branch, or garbled message fails here,
        which the helper-level unit test cannot catch. Distinct chunk indices
        keep the two fragments in separate buffers.
        """
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        chunks = [
            # Args never close -> unparsed, no tool.use, buffer retained.
            _tool_chunk(name="f", args='{"a": ', chunk_id="t1", index=0),
            # Args parse but no id -> tool.use gated out, buffer retained.
            _tool_chunk(name="g", args='{"b": 2}', chunk_id=None, index=1),
        ]
        with (
            patch("deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"),
            caplog.at_level("INFO", logger="deepagents_code.tui.textual_adapter"),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert any("arguments never parsed" in r.message for r in caplog.records)
        assert any("carried no tool-call id" in r.message for r in caplog.records)

    async def test_logs_unemitted_buffer_on_midstream_error(self, caplog) -> None:
        """The diagnostic fires when the stream errors, not only on a clean end.

        The diagnostic lives in `execute_task_textual`'s `finally`, so a
        non-cancel mid-stream error (which skips the clean-end `else` branch)
        must still surface a buffered call whose args never parsed. Regression
        guard for the parity gap where this diagnostic previously ran only on the
        clean-end path and vanished on cancel/error.
        """
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        # Args never close -> unparsed, no tool.use, buffer retained to the exit.
        chunks = [_tool_chunk(name="f", args='{"a": ', chunk_id="t1", index=0)]
        with (
            patch("deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"),
            caplog.at_level("INFO", logger="deepagents_code.tui.textual_adapter"),
            pytest.raises(RuntimeError, match="boom"),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_RaisingAgent(chunks, RuntimeError("boom")),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert any("arguments never parsed" in r.message for r in caplog.records)

    async def test_logs_unemitted_buffer_on_cancel(self, caplog) -> None:
        """The diagnostic fires on a cancelled turn too (the other non-clean exit).

        Interrupt cleanup is patched out to isolate the assertion to the
        `finally` block: a `CancelledError` must still route through the diagnostic
        that was moved out of the clean-end branch.
        """
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        chunks = [_tool_chunk(name="f", args='{"a": ', chunk_id="t1", index=0)]
        cleanup = AsyncMock()
        with (
            patch("deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"),
            patch(
                "deepagents_code.tui.textual_adapter._handle_interrupt_cleanup",
                cleanup,
            ),
            caplog.at_level("INFO", logger="deepagents_code.tui.textual_adapter"),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_RaisingAgent(chunks, asyncio.CancelledError()),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

        assert any("arguments never parsed" in r.message for r in caplog.records)
        assert cleanup.await_args is not None
        assert cleanup.await_args.kwargs["recover_interrupted_turn"] is True

    async def test_criteria_cancel_disables_chat_interruption_recovery(self) -> None:
        """Criteria graph input selects operation cleanup, not chat recovery."""
        adapter = TextualUIAdapter(
            mount_message=_mock_mount,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        cleanup = AsyncMock()
        request = {
            "messages": [],
            "goal_criteria_request": {
                "request_id": "request-cancel",
                "kind": "create",
                "objective": "ship it",
            },
        }

        with patch(
            "deepagents_code.tui.textual_adapter._handle_interrupt_cleanup",
            cleanup,
        ):
            await execute_task_textual(
                user_input="",
                agent=_RaisingAgent([], asyncio.CancelledError()),
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
                graph_input=request,
            )

        assert cleanup.await_args is not None
        assert cleanup.await_args.kwargs["recover_interrupted_turn"] is False


class TestTextualNonCleanExitTerminalHooks:
    """A non-cancel mid-stream error terminates pending `tool.use` hooks itself.

    The "every `tool.use` is closed by a terminal event" guarantee must be owned
    by `execute_task_textual` rather than depending on the caller's
    `finalize_pending_tools_with_error`. These drive `execute_task_textual`
    directly (no `app.py` caller), so a terminal `tool.result`/`tool.error` for a
    pending tool can only come from the surface's own `finally` backstop.
    """


# ---------------------------------------------------------------------------
# _read_mentioned_file inline embedding
# ---------------------------------------------------------------------------


class TestReadMentionedFile:
    """Tests for `_read_mentioned_file` inline embedding."""

    def test_embeds_small_file_in_text_fence(self, tmp_path: Path) -> None:
        """A small mentioned file is embedded in a ```text fenced block."""
        target = tmp_path / "note.txt"
        target.write_text("alpha\nbeta", encoding="utf-8")

        snippet = _read_mentioned_file(target, max_embed_bytes=1024)

        assert "```text\nalpha\nbeta\n```" in snippet
        assert f"Path: `{target}`" in snippet


# ---------------------------------------------------------------------------
# Rubric custom-stream events (textual path)
# ---------------------------------------------------------------------------


class TestExecuteTaskTextualRubricEvents:
    """Rubric custom-stream events surface only for the main agent."""

    async def test_rubric_event_without_run_id_is_not_forwarded(self) -> None:
        """A verdict without correlation metadata cannot authorize completion."""
        callback = MagicMock()
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(
                [
                    (
                        (),
                        "custom",
                        {"type": "rubric_evaluation_end", "result": "satisfied"},
                    )
                ]
            ),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
            on_rubric_evaluation_end=callback,
        )

        callback.assert_not_called()

    async def test_rubric_event_with_blank_run_id_is_not_forwarded(self) -> None:
        """A whitespace-only run ID is treated as missing correlation metadata."""
        callback = MagicMock()
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(
                [
                    (
                        (),
                        "custom",
                        {
                            "type": "rubric_evaluation_end",
                            "result": "satisfied",
                            "grading_run_id": "   ",
                        },
                    )
                ]
            ),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
            on_rubric_evaluation_end=callback,
        )

        callback.assert_not_called()

    async def test_rubric_callback_failure_does_not_abort_stream(self) -> None:
        """Completion bookkeeping cannot break an otherwise successful turn."""
        callback = MagicMock(side_effect=RuntimeError("boom"))
        adapter = TextualUIAdapter(
            mount_message=AsyncMock(),
            update_status=_noop_status,
            request_approval=_mock_approval,
        )

        await execute_task_textual(
            user_input="hi",
            agent=_FakeAgent(
                [
                    (
                        (),
                        "custom",
                        {
                            "type": "rubric_evaluation_end",
                            "result": "satisfied",
                            "grading_run_id": "grade-current",
                        },
                    )
                ]
            ),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=False),
            adapter=adapter,
            on_rubric_evaluation_end=callback,
        )

        callback.assert_called_once_with(
            RubricEvaluationEnd("grade-current", "satisfied")
        )


async def test_reasoning_is_drained_when_the_stream_errors_mid_turn() -> None:
    """A mid-stream error must not lose reasoning the user already read.

    The store records the widget at mount time with empty content, so the
    `_sync_message_content` inside the drain is the only thing that ever writes
    the accumulated text back. Skip it and the row survives on screen but comes
    back blank the first time the transcript virtualizes.
    """
    mounted: list[object] = []
    sync_message_content = MagicMock()

    async def mount_message(widget: object) -> bool:
        mounted.append(widget)
        await asyncio.sleep(0)
        return True

    chunks = [
        (
            (),
            "messages",
            (
                SimpleNamespace(
                    content_blocks=[{"type": "reasoning", "reasoning": "half a "}]
                ),
                {},
            ),
        )
    ]
    adapter = TextualUIAdapter(
        mount_message=mount_message,
        update_status=_noop_status,
        request_approval=_mock_approval,
        sync_message_content=sync_message_content,
    )

    with pytest.raises(RuntimeError, match="boom"):
        await execute_task_textual(
            user_input="hi",
            agent=_RaisingAgent(chunks, RuntimeError("boom")),
            assistant_id="assistant",
            session_state=_session_state(auto_approve=True),
            adapter=adapter,
            show_reasoning=True,
        )

    reasoning = next(
        widget for widget in mounted if isinstance(widget, ReasoningMessage)
    )
    assert reasoning._streaming is False
    sync_message_content.assert_any_call(reasoning.id, "half a ")


@pytest.mark.parametrize(
    ("show_reasoning", "namespace"),
    [
        pytest.param(False, (), id="preference-off"),
        pytest.param(True, ("tools:task",), id="subagent-namespace"),
    ],
)
async def test_reasoning_is_not_rendered(
    show_reasoning: bool, namespace: tuple[str, ...]
) -> None:
    """Reasoning stays hidden when opted out, and for subagents either way.

    The subagent case is carried by the pre-existing `is_main_agent` gate, which
    drops every nested content block long before the reasoning branch. It is
    pinned here so a future reasoning path that runs ahead of that gate cannot
    start leaking subagent thoughts into the main transcript unnoticed.
    """
    mounted: list[object] = []

    async def mount_message(widget: object) -> bool:
        mounted.append(widget)
        await asyncio.sleep(0)
        return True

    chunks = [
        (
            namespace,
            "messages",
            (
                SimpleNamespace(
                    content_blocks=[
                        {"type": "reasoning", "reasoning": "hidden"},
                        {"type": "non_standard", "reasoning": "opaque"},
                    ]
                ),
                {},
            ),
        )
    ]
    adapter = TextualUIAdapter(
        mount_message=mount_message,
        update_status=_noop_status,
        request_approval=_mock_approval,
    )

    await execute_task_textual(
        user_input="hi",
        agent=_FakeAgent(chunks),
        assistant_id="assistant",
        session_state=_session_state(auto_approve=True),
        adapter=adapter,
        show_reasoning=show_reasoning,
    )

    assert not any(isinstance(widget, ReasoningMessage) for widget in mounted)


async def test_reasoning_streams_separately_and_collapses_before_answer() -> None:
    mounted: list[object] = []

    async def mount_message(widget: object) -> bool:
        mounted.append(widget)
        await asyncio.sleep(0)
        return True

    chunks = [
        (
            (),
            "messages",
            (
                SimpleNamespace(
                    content_blocks=[
                        {"type": "reasoning", "reasoning": "[bold]plain"},
                        {"type": "reasoning", "reasoning": " "},
                        {"type": "reasoning", "reasoning": "text[/bold]"},
                        {"type": "reasoning", "reasoning": "\n"},
                        {"type": "reasoning", "reasoning": "next line"},
                        {"type": "text", "text": "answer"},
                    ]
                ),
                {},
            ),
        )
    ]
    adapter = TextualUIAdapter(
        mount_message=mount_message,
        update_status=_noop_status,
        request_approval=_mock_approval,
    )

    await execute_task_textual(
        user_input="hi",
        agent=_FakeAgent(chunks),
        assistant_id="assistant",
        session_state=_session_state(auto_approve=True),
        adapter=adapter,
        show_reasoning=True,
    )

    reasoning = next(
        widget for widget in mounted if isinstance(widget, ReasoningMessage)
    )
    answer = next(widget for widget in mounted if isinstance(widget, AssistantMessage))
    assert reasoning._content == "[bold]plain text[/bold]\nnext line"
    assert reasoning._expanded is False
    assert reasoning._streaming is False
    assert answer._content == "answer"


class TestTruncatedReplyWarning:
    """A reply cut off after some output keeps its output and gets a warning."""

    @staticmethod
    async def _run(*messages: Any) -> list[object]:
        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent([((), "messages", (m, {})) for m in messages]),
            assistant_id="assistant",
            session_state=_session_state(),
            adapter=adapter,
        )
        return mounted

    @staticmethod
    def _warnings(mounted: list[object]) -> list[str]:
        return [
            str(widget._content)
            for widget in mounted
            if isinstance(widget, AppMessage) and "cut off" in str(widget._content)
        ]

    async def test_partial_reply_is_kept_and_warned_once(self) -> None:
        from langchain_core.messages import AIMessageChunk

        mounted = await self._run(
            AIMessageChunk(content="Partial answer", id="m-1"),
            AIMessageChunk(
                content="",
                id="m-1",
                chunk_position="last",
                response_metadata={"finish_reason": "length"},
            ),
        )

        assert self._warnings(mounted) == [
            "The reply was cut off: it reached its output token limit (length)."
        ]
        replies = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(replies) == 1
        assert mounted.index(replies[0]) < mounted.index(
            next(w for w in mounted if isinstance(w, AppMessage))
        )

    @pytest.mark.parametrize("args", ["{}", "]"])
    async def test_partial_tool_call_is_warned(self, args: str) -> None:
        from langchain_core.messages import AIMessageChunk

        mounted = await self._run(
            AIMessageChunk(
                content=[],
                id="m-1",
                tool_call_chunks=[
                    {"name": "ls", "args": args, "id": "call-1", "index": 0}
                ],
                chunk_position="last",
                response_metadata={"stop_reason": "max_tokens"},
            ),
        )

        assert self._warnings(mounted) == [
            "The reply was cut off: it reached its output token limit (max_tokens)."
        ]

    @pytest.mark.parametrize(
        "message",
        [
            pytest.param(
                {
                    "content": [],
                    "response_metadata": {
                        "status": "incomplete",
                        "incomplete_details": {"reason": "max_output_tokens"},
                    },
                },
                id="empty-truncated-reply-is-a-server-error",
            ),
            pytest.param(
                {"content": "Done.", "response_metadata": {"finish_reason": "stop"}},
                id="normal-reply",
            ),
        ],
    )
    async def test_no_warning(self, message: dict[str, Any]) -> None:
        from langchain_core.messages import AIMessageChunk

        mounted = await self._run(
            AIMessageChunk(id="m-1", chunk_position="last", **message)
        )

        assert self._warnings(mounted) == []


class TestModelRetryLifecycleReconciliation:
    """Streamed model-attempt lifecycle and retry reconciliation in the TUI."""

    async def test_clean_teardown_commits_attempt_with_lost_completion(
        self, tmp_path: Path
    ) -> None:
        """A successful stream preserves output when its completion event is lost."""
        from langchain_core.messages import AIMessageChunk

        mount_message, _mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-clean"
        )
        chunks = [
            _attempt_start("call-1", 0),
            (
                (),
                "messages",
                (AIMessageChunk(content="kept", id="m-1", chunk_position="last"), {}),
            ),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        main = runtime.transcripts.materialize("thread-clean").path.read_text()
        assert '"content":"kept"' in main

    async def test_lost_retry_event_still_reconciles_the_attempt(
        self, tmp_path: Path
    ) -> None:
        """A start for a new attempt with no retry event in between.

        `_emit_stream_event` logs and swallows writer faults, so the retry event
        can be lost. Reconciling only on a scope match would then let the replay
        stream into the same bubble with no seam.
        """
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, runtime = _retry_lifecycle_session_state(tmp_path, "thread-lost")
        chunks = [
            _attempt_start("call-1", 0),
            ((), "messages", (AIMessageChunk(content="partial", id="m-1"), {})),
            # No `model_retry` — attempt 1 simply starts.
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="final", id="m-2", chunk_position="last"), {}),
            ),
            _attempt_complete("call-1", 1),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 2
        assert "partial" not in str(assistant_widgets[1]._content)
        markers = [w for w in mounted if isinstance(w, AppMessage)]
        assert len(markers) == 1
        main = runtime.transcripts.materialize("thread-lost").path.read_text()
        assert "partial" not in main

    async def test_malformed_retry_keeps_legacy_spinner_only_behavior(
        self, tmp_path: Path
    ) -> None:
        """A malformed correlation falls back to status text, nothing else."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        statuses: list[str | None] = []

        async def set_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-malformed"
        )
        malformed_retry = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 5,
            "message": "boom",
            # Missing call_id while correlation fields are present: invalid.
            "failed_attempt": 0,
            "output_may_have_started": True,
        }
        chunks = [
            _attempt_start("call-1", 0),
            (
                (),
                "messages",
                (AIMessageChunk(content="kept", id="m-1", chunk_position="last"), {}),
            ),
            ((), "custom", malformed_retry),
            _attempt_complete("call-1", 0),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        # Prior spinner behavior retained, but no marker and no widget split.
        assert any("Retrying model request 1/5" in s for s in statuses if s)
        assert not [w for w in mounted if isinstance(w, AppMessage)]
        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 1
        # The malformed retry must not discard the attempt's staged records.
        main = runtime.transcripts.materialize("thread-malformed").path.read_text()
        assert '"content":"kept"' in main

    async def test_nested_retry_never_mutates_root_chat_or_marker(
        self, tmp_path: Path
    ) -> None:
        """Nested lifecycle events reconcile only usage scope, never the chat."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        statuses: list[str | None] = []

        async def set_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-nested"
        )
        nested_ns = ("tools:task",)
        retry_event = {
            "type": "model_retry",
            "attempt": 2,
            "max_retries": 3,
            "message": "nested retry",
            "call_id": "call-n",
            "failed_attempt": 0,
            "output_may_have_started": True,
        }
        chunks = [
            (
                nested_ns,
                "custom",
                {
                    "type": "model_attempt",
                    "phase": "start",
                    "call_id": "call-n",
                    "attempt": 0,
                },
            ),
            (
                nested_ns,
                "messages",
                (AIMessageChunk(content="sub text", id="sub-1"), {}),
            ),
            (nested_ns, "custom", retry_event),
            (
                (),
                "messages",
                (
                    AIMessageChunk(
                        content="root reply", id="m-1", chunk_position="last"
                    ),
                    {},
                ),
            ),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        assert not [w for w in mounted if isinstance(w, AppMessage)]
        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 1
        assert "root reply" in str(assistant_widgets[0]._content)
        assert all("Retrying" not in (s or "") for s in statuses)
        main = runtime.transcripts.materialize("thread-nested").path.read_text()
        assert '"content":"root reply"' in main

    async def test_new_call_commits_attempt_with_lost_completion(
        self, tmp_path: Path
    ) -> None:
        """A different call preserves the reply when only completion was lost."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-lost-complete"
        )
        chunks = [
            _attempt_start("call-1", 0),
            (
                (),
                "messages",
                (AIMessageChunk(content="first", id="m-1", chunk_position="last"), {}),
            ),
            # No completion for call-1; call-2 is a new model step, not a retry.
            _attempt_start("call-2", 0),
            (
                (),
                "messages",
                (
                    AIMessageChunk(content="second", id="m-2", chunk_position="last"),
                    {},
                ),
            ),
            _attempt_complete("call-2", 0),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        assert not [w for w in mounted if isinstance(w, AppMessage)]
        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 2
        main = runtime.transcripts.materialize("thread-lost-complete").path.read_text()
        assert '"content":"first"' in main
        assert '"content":"second"' in main

    async def test_post_output_retry_splits_widget_and_mounts_marker(
        self, tmp_path: Path
    ) -> None:
        """A retried attempt keeps its partial reply and starts a fresh bubble."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        statuses: list[str | None] = []

        async def set_spinner(status: str | None) -> None:
            await asyncio.sleep(0)
            statuses.append(status)

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            set_spinner=set_spinner,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-retry"
        )
        retry_event = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 3,
            "message": "ignored [markup]",
            "call_id": "call-1",
            "failed_attempt": 0,
            "output_may_have_started": True,
        }
        chunks = [
            _attempt_start("call-1", 0),
            ((), "messages", (AIMessageChunk(content="partial", id="m-1"), {})),
            ((), "custom", retry_event),
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="final", id="m-2", chunk_position="last"), {}),
            ),
            _attempt_complete("call-1", 1),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 2
        assert "partial" in str(assistant_widgets[0]._content)
        assert "final" in str(assistant_widgets[1]._content)
        assert "partial" not in str(assistant_widgets[1]._content)

        markers = [w for w in mounted if isinstance(w, AppMessage)]
        assert len(markers) == 1
        assert str(markers[0]._content) == (
            "Connection dropped; the partial response above is incomplete. "
            "Retrying 1/3."
        )
        # The marker sits between the finalized partial reply and the replay.
        assert mounted.index(markers[0]) > mounted.index(assistant_widgets[0])
        assert mounted.index(markers[0]) < mounted.index(assistant_widgets[1])
        assert any("Retrying model request 1/3" in s for s in statuses if s)

        main = runtime.transcripts.materialize("thread-retry").path.read_text()
        assert "partial" not in main
        assert '"content":"final"' in main

    async def test_pre_output_retry_discards_staging_without_marker(
        self, tmp_path: Path
    ) -> None:
        """A retry before visible output skips the marker and widget split."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-pre-output"
        )
        retry_event = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 2,
            "message": "n/a",
            "call_id": "call-1",
            "failed_attempt": 0,
            "output_may_have_started": False,
        }
        chunks = [
            _attempt_start("call-1", 0),
            ((), "custom", retry_event),
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="clean", id="m-2", chunk_position="last"), {}),
            ),
            _attempt_complete("call-1", 1),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        assert not [w for w in mounted if isinstance(w, AppMessage)]
        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 1
        main = runtime.transcripts.materialize("thread-pre-output").path.read_text()
        assert '"content":"clean"' in main

    async def test_retry_settles_tool_rows_idempotently(self, tmp_path: Path) -> None:
        """Retried attempt's parsed tool rows settle once, hooks and maps alike."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        synced_tool_states: list[tuple[str, str]] = []
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
            sync_tool_message=lambda widget: synced_tool_states.append(
                (widget._status, widget._output)
            ),
        )
        session_state, _runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-tools"
        )
        retry_event = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 3,
            "message": "n/a",
            "call_id": "call-1",
            "failed_attempt": 0,
            "output_may_have_started": True,
        }
        tool_chunk = AIMessageChunk(
            content="",
            id="m-1",
            tool_call_chunks=[
                {
                    "name": "read_file",
                    "args": '{"path": "a.py"}',
                    "id": "tc-1",
                    "index": 0,
                }
            ],
        )
        chunks = [
            _attempt_start("call-1", 0),
            ((), "messages", (tool_chunk, {})),
            ((), "custom", retry_event),
            # A duplicate retry for the already-settled attempt is a no-op.
            ((), "custom", dict(retry_event)),
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="done", id="m-2", chunk_position="last"), {}),
            ),
            _attempt_complete("call-1", 1),
        ]

        tool_results: list[tuple[str, str]] = []
        with patch(
            "deepagents_code.tui.textual_adapter._dispatch_tool_result_hook",
            side_effect=lambda name, _id, _args, status, _output: tool_results.append(
                (name, status)
            ),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )

        # Exactly one terminal settle for the interrupted tool call, despite
        # the duplicate retry event and the end-of-stream orphan sweep.
        assert tool_results == [("read_file", "error")]
        assert not adapter._current_tool_messages
        tool_widgets = [w for w in mounted if isinstance(w, ToolCallMessage)]
        assert len(tool_widgets) == 1
        assert tool_widgets[0]._status == "error"
        assert tool_widgets[0]._output == (
            "Model response interrupted before tool execution"
        )
        assert synced_tool_states[-1] == (
            "error",
            "Model response interrupted before tool execution",
        )
        markers = [w for w in mounted if isinstance(w, AppMessage)]
        assert len(markers) == 1

    async def test_retry_spares_a_row_awaiting_a_deferred_result(self) -> None:
        """An answered `ask_user` still expects its authoritative ToolMessage.

        The turn resumed, so consuming the row here would strand its deferred
        hook and mark the id as already-settled — which then swallows the real
        result and trips the contradiction check in the ToolMessage handler.
        Every other sweep spares these rows for the same reason.
        """
        from deepagents_code.tui.textual_adapter import _settle_attempt_for_retry
        from deepagents_code.tui.widgets.messages import ToolCallMessage

        adapter = TextualUIAdapter(
            mount_message=_collect_mounts()[0],
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        deferred = ToolCallMessage("ask_user", {"question": "which?"})
        deferred.defer_success("User answered")
        plain = ToolCallMessage("read_file", {"file_path": "a.py"})
        adapter._current_tool_messages = {
            "call-ask": deferred,
            "call-read": plain,
        }

        completed: set[str] = set()
        displayed = {"call-ask", "call-read"}
        with (
            patch("deepagents_code.tui.textual_adapter._dispatch_tool_result_hook"),
            patch("deepagents_code.tui.textual_adapter._dispatch_tool_error_hook"),
        ):
            await _settle_attempt_for_retry(
                adapter,
                preserve_partial=True,
                pending_text_by_namespace={},
                assistant_message_by_namespace={},
                completed_tool_result_ids=completed,
                displayed_tool_ids=displayed,
                tool_call_buffers={},
            )

        # The deferred row survives; only the ordinary row is settled.
        assert list(adapter._current_tool_messages) == ["call-ask"]
        assert "call-ask" not in completed
        assert displayed == {"call-ask"}

    async def test_retry_usage_scope_separates_replayed_message_ids(
        self, tmp_path: Path
    ) -> None:
        """Replayed chunks under a retried attempt are billed per attempt."""
        from langchain_core.messages import AIMessageChunk

        mount_message, _mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, _runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-usage"
        )
        usage = {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        }
        # Same provider message id on both attempts: without an attempt scope
        # the replay would dedupe to a single billed request.
        retry_event = {
            "type": "model_retry",
            "attempt": 1,
            "max_retries": 3,
            "message": "n/a",
            "call_id": "call-1",
            "failed_attempt": 0,
            "output_may_have_started": True,
        }
        chunks = [
            _attempt_start("call-1", 0),
            (
                (),
                "messages",
                (AIMessageChunk(content="x", id="m-1", usage_metadata=usage), {}),  # ty: ignore[invalid-argument-type]
            ),
            ((), "custom", retry_event),
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="y", id="m-1", usage_metadata=usage), {}),  # ty: ignore[invalid-argument-type]
            ),
            _attempt_complete("call-1", 1),
        ]
        turn_stats = SessionStats()

        with (
            patch.object(config_module.runtime_state, "model_name", "gpt-5.5"),
            patch.object(config_module.runtime_state, "model_provider", "openai"),
            patch("deepagents_code.cost_tracking.estimate_cost", return_value=0.01),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=_FakeAgent(chunks),
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
                turn_stats=turn_stats,
            )

        assert turn_stats.per_kind["assistant"].request_count == 2

    async def test_teardown_drops_uncommitted_attempt(self, tmp_path: Path) -> None:
        """A stream error mid-attempt stages nothing into the transcript."""
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-error"
        )
        chunks = [
            _attempt_start("call-1", 0),
            ((), "messages", (AIMessageChunk(content="lost", id="m-1"), {})),
        ]

        with pytest.raises(RuntimeError, match="stream blew up"):
            await execute_task_textual(
                user_input="hello",
                agent=_RaisingAgent(chunks, RuntimeError("stream blew up")),
                assistant_id="assistant",
                session_state=session_state,
                adapter=adapter,
            )

        assistant_widgets = [w for w in mounted if isinstance(w, AssistantMessage)]
        assert len(assistant_widgets) == 1
        assert "lost" in str(assistant_widgets[0]._content)
        markers = [w for w in mounted if isinstance(w, AppMessage)]
        assert len(markers) == 1
        assert str(markers[0]._content) == (
            "The model request failed; the partial response above is incomplete."
        )
        assert mounted.index(markers[0]) > mounted.index(assistant_widgets[0])
        main = runtime.transcripts.materialize("thread-error").path.read_text()
        assert "lost" not in main

    async def test_unusable_retry_counts_still_mark_the_partial_reply(
        self, tmp_path: Path
    ) -> None:
        """A marker with no counts beats no marker at all.

        By the time the marker is mounted the partial reply is already detached
        and finalized, so returning nothing would leave a truncated answer in the
        chat that reads as a complete one.
        """
        from langchain_core.messages import AIMessageChunk

        mount_message, mounted = _collect_mounts()
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=_mock_approval,
        )
        session_state, _runtime = _retry_lifecycle_session_state(
            tmp_path, "thread-nocounts"
        )
        chunks = [
            _attempt_start("call-1", 0),
            ((), "messages", (AIMessageChunk(content="partial", id="m-1"), {})),
            (
                (),
                "custom",
                {
                    "type": "model_retry",
                    # Structurally valid correlation, unusable counters.
                    "attempt": 0,
                    "max_retries": 0,
                    "call_id": "call-1",
                    "failed_attempt": 0,
                    "output_may_have_started": True,
                },
            ),
            _attempt_start("call-1", 1),
            (
                (),
                "messages",
                (AIMessageChunk(content="final", id="m-2", chunk_position="last"), {}),
            ),
            _attempt_complete("call-1", 1),
        ]

        await execute_task_textual(
            user_input="hello",
            agent=_FakeAgent(chunks),
            assistant_id="assistant",
            session_state=session_state,
            adapter=adapter,
        )

        markers = [w for w in mounted if isinstance(w, AppMessage)]
        assert len(markers) == 1
        assert str(markers[0]._content) == (
            "Connection dropped; the partial response above is incomplete. Retrying."
        )


def _attempt_complete(call_id: str, attempt: int) -> tuple[tuple, str, dict[str, Any]]:
    return (
        (),
        "custom",
        {
            "type": "model_attempt",
            "phase": "complete",
            "call_id": call_id,
            "attempt": attempt,
        },
    )


def _attempt_start(call_id: str, attempt: int) -> tuple[tuple, str, dict[str, Any]]:
    return (
        (),
        "custom",
        {
            "type": "model_attempt",
            "phase": "start",
            "call_id": call_id,
            "attempt": attempt,
        },
    )


def _collect_mounts() -> tuple[Callable[[object], Awaitable[bool]], list[object]]:
    """Capture-mounted widget helper for retry-lifecycle tests."""
    mounted: list[object] = []

    async def mount_message(widget: object) -> bool:
        await asyncio.sleep(0)
        mounted.append(widget)
        return True

    return mount_message, mounted


def _retry_lifecycle_session_state(tmp_path: Path, thread_id: str) -> tuple[Any, Any]:
    """Session state whose hooks record into a real transcript store."""
    from deepagents_code.hooks.manager import HooksManager
    from deepagents_code.hooks.runtime import HooksRuntime

    session_state = _session_state(auto_approve=False, thread_id=thread_id)
    runtime = HooksRuntime.create(
        cwd=tmp_path,
        config_dir=tmp_path / "config",
        transcript_root=tmp_path / "transcripts",
    )
    hooks = HooksManager.adopting(None, identity=session_state.hook_identity)
    hooks._runtime = runtime
    session_state.hooks = hooks
    return session_state, runtime


class TestServerSkillPinning:
    """The adapter answers server skill trust requests and renders pins."""

    @staticmethod
    async def _run(
        agent: _SequencedAgent,
        *,
        request_skill_trust: Callable[[str, str], Awaitable[bool]] | None = None,
        on_skill_pinned: Callable[[str, str, str], None] | None = None,
    ) -> None:
        async def mount_message(_widget: object) -> bool:
            await asyncio.sleep(0)
            return True

        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=_noop_status,
            request_approval=AsyncMock(),
            request_skill_trust=request_skill_trust,
            on_skill_pinned=on_skill_pinned,
        )
        with (
            patch(
                "deepagents_code.tui.textual_adapter.dispatch_hook",
                new_callable=AsyncMock,
            ),
            patch("deepagents_code.tui.textual_adapter.dispatch_hook_fire_and_forget"),
        ):
            await execute_task_textual(
                user_input="hello",
                agent=agent,
                assistant_id="assistant",
                session_state=_session_state(auto_approve=False),
                adapter=adapter,
            )

    @pytest.mark.parametrize("approved", [True, False])
    async def test_trust_request_resumes_with_the_answer(self, approved: bool) -> None:
        request = {"type": "skill_trust", "skill": "review", "directory": "/outside"}
        interrupt = SimpleNamespace(id="trust-1", value=request)
        agent = _SequencedAgent(
            streams_by_call=[[((), "updates", {"__interrupt__": [interrupt]})], []]
        )
        asked: list[tuple[str, str]] = []

        async def request_skill_trust(skill: str, directory: str) -> bool:
            await asyncio.sleep(0)
            asked.append((skill, directory))
            return approved

        await self._run(agent, request_skill_trust=request_skill_trust)

        assert asked == [("review", "/outside")]
        resume = agent.stream_inputs[1]
        assert isinstance(resume, Command)
        assert resume.resume == {"trust-1": {"approved": approved}}

    async def test_malformed_trust_request_is_denied_without_asking(self) -> None:
        interrupt = SimpleNamespace(id="trust-1", value={"type": "skill_trust"})
        agent = _SequencedAgent(
            streams_by_call=[[((), "updates", {"__interrupt__": [interrupt]})], []]
        )
        ask = AsyncMock(return_value=True)

        await self._run(agent, request_skill_trust=ask)

        ask.assert_not_awaited()
        resume = agent.stream_inputs[1]
        assert isinstance(resume, Command)
        assert resume.resume == {"trust-1": {"approved": False}}

    async def test_pinned_message_reports_the_skill(self) -> None:
        pinned = HumanMessage(
            '<skill name="review" path="/s/SKILL.md">\nDo it.\n</skill>',
            additional_kwargs={
                "lc_source": "pinned_skill",
                "skill": {"name": "review", "description": "Review code"},
            },
        )
        agent = _SequencedAgent(streams_by_call=[[((), "messages", (pinned, {}))]])
        seen: list[tuple[str, str, str]] = []

        await self._run(agent, on_skill_pinned=lambda *parts: seen.append(parts))

        assert seen == [("review", "Review code", "Do it.")]
