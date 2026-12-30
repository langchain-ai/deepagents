"""Tests for what the app does for a thread a hosting service runs."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from textual.pilot import Pilot

    from deepagents_code.model_config import ModelProfileEntry
    from deepagents_code.tui.hosted_session import HostedSession

import pytest
from textual.content import Content
from textual.screen import ModalScreen
from textual.widgets import Input, Static
from textual.worker import WorkerCancelled

from deepagents_code.app import (
    DeepAgentsApp,
    QueuedMessage,
    TextualSessionState,
    _ThreadHistoryPayload,
)
from deepagents_code.client.hosted_agent import (
    HostedAgent,
    HostedError,
    HostedModel,
    HostedModelChoice,
    HostedPullRequest,
    HostedThread,
    HostedThreadEntry,
)
from deepagents_code.event_bus import ExternalEvent
from deepagents_code.tui.widgets.message_store import MessageData, MessageType
from deepagents_code.tui.widgets.messages import AppMessage, ErrorMessage
from deepagents_code.tui.widgets.startup_tip import StartupTip


class _TurnStartedElsewhere:
    """An event source that reports one turn another client started, when told to."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self._sink: Callable[[ExternalEvent], Awaitable[None]] | None = None

    async def start(self, sink: Callable[[ExternalEvent], Awaitable[None]]) -> None:
        self._sink = sink

    async def serve_forever(self) -> None:
        await self.started.wait()
        assert self._sink is not None
        await self._sink(
            ExternalEvent(
                kind="prompt",
                payload="asked elsewhere",
                source="test",
                correlation_id="run-1",
            )
        )
        await asyncio.Event().wait()

    async def stop(self) -> None:
        self._sink = None


class _Hosted(HostedAgent):
    """A hosted agent that cannot switch models."""

    def __init__(self, *, sent: bool = True) -> None:
        self.elsewhere = _TurnStartedElsewhere()
        self.sent = sent
        """Whether the thread's first message has reached the service."""
        self.detached = False
        """Whether the app said it is closing."""
        self.asked_to_stop = 0
        """How many times the app said the person asked for a turn to stop."""
        self.shows: list[str | None] = []
        """What the app said each turn was for, oldest first."""
        self.sent_from: str | None = None
        """Where the agent says a turn started elsewhere was sent from."""
        self.context_window: int | None = 400_000
        """How many tokens the service says the thread's model holds."""

    def detach(self) -> None:
        self.detached = True

    def next_turn_shows(self, event: str | None) -> str | None:
        self.shows.append(event)
        return self.sent_from if event else None

    def stop_asked(self) -> None:
        self.asked_to_stop += 1

    @property
    def label(self) -> str:
        return "Elsewhere"

    desktop_app = "dev.elsewhere.app"

    async def describe(self, thread_id: str) -> HostedThread | None:
        del thread_id
        return HostedThread(
            title="Fix the flaky test",
            repository="org/repo",
            branch="fix-flaky-test",
            model="openai:gpt-5",
            effort="medium",
            context_window=self.context_window,
            cost_usd=0.42,
            trace_url="https://elsewhere.test/trace/t1" if self.sent else "",
        )

    async def thread_url(self, thread_id: str) -> str | None:
        return f"https://elsewhere.test/{thread_id}" if self.sent else None

    def service_thread(self, thread_id: str | None) -> str | None:
        # The service issues its own ID once the first message reaches it.
        return f"elsewhere-{thread_id}" if self.sent and thread_id else None

    def unavailable_reason(self, value: str, mode: str) -> str | None:
        return "Not in this thread." if (value, mode) == ("/model", "command") else None

    def external_events(self) -> _TurnStartedElsewhere:
        return self.elsewhere


class _HostedTakesNames(_Hosted):
    """A hosted agent whose service lets a person rename its threads."""

    renames_threads = True

    def __init__(self, *, refuses: Exception | None = None, sent: bool = True) -> None:
        super().__init__(sent=sent)
        self.refuses = refuses
        self.renamed: list[tuple[str, str]] = []

    async def rename(self, thread_id: str, title: str) -> None:
        if self.refuses is not None:
            raise self.refuses
        self.renamed.append((thread_id, title))


def _hosted_app(agent: _Hosted) -> DeepAgentsApp:
    # The app takes whatever `run_textual_app` hands it, which is typed loosely;
    # its own annotation names only the graph type.
    return DeepAgentsApp(agent=cast("Any", agent))


def _session(app: DeepAgentsApp) -> HostedSession:
    """The app's session with the hosted agent it was given."""
    session = app._hosted_session()
    assert session is not None
    return session


async def _run_command(
    app: DeepAgentsApp, command: str, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Run a command on thread `t1` and return what the app said."""
    mount_message = AsyncMock()
    monkeypatch.setattr(app, "_mount_message", mount_message)
    app._session_state = TextualSessionState(thread_id="t1")
    await app._handle_command(command)
    said = mount_message.await_args_list[-1].args[0]
    assert isinstance(said, AppMessage)
    return str(said._content)


class TestHostedAgent:
    """An agent dcode's own server does not run sets its own limits."""

    async def test_an_input_the_agent_cannot_honor_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_Hosted())
        mount_message = AsyncMock()
        handle_command = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mount_message)
        monkeypatch.setattr(app, "_handle_command", handle_command)

        await app._process_message("/model", "command")
        await app._process_message("/help", "command")

        refusal = mount_message.await_args_list[-1].args[0]
        assert isinstance(refusal, AppMessage)
        assert str(refusal._content) == "Not in this thread."
        handle_command.assert_awaited_once_with("/help")

    async def test_the_status_bar_shows_where_the_service_runs_the_thread(
        self,
    ) -> None:
        from deepagents_code.tui.widgets.status import (
            BranchLabel,
            CwdLabel,
            ModelLabel,
        )

        app = _hosted_app(_Hosted())
        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            # This machine's model is not the one running the thread.
            app._sync_status_model()
            await _session(app).show_thread()
            await pilot.pause()

            model = app.query_one("#model-display", ModelLabel)
            assert (model.provider, model.model, model.effort) == (
                "openai",
                "gpt-5",
                "medium",
            )
            assert app.query_one("#cwd-display", CwdLabel).path == "org/repo"
            # The service's own count, not this machine's estimate.
            assert app._status_bar is not None
            assert app._status_bar.cost_usd == pytest.approx(0.42)
            assert app.query_one("#branch-display", BranchLabel).branch == (
                "fix-flaky-test"
            )

    async def test_auto_shows_the_last_routed_model_in_parentheses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.status import ModelLabel

        agent = _Hosted()
        describe = AsyncMock(return_value=HostedThread(model="Auto"))
        monkeypatch.setattr(agent, "describe", describe)
        app = _hosted_app(agent)
        async with app.run_test(size=(100, 24)) as pilot:
            app._lc_thread_id = "t1"
            await _session(app).show_thread()
            await pilot.pause()
            label = app.query_one("#model-display", ModelLabel)
            assert str(label.render()) == "Auto"
            assert label.tooltip is None

            describe.return_value = HostedThread(
                model="Auto", resolved_model="example:fast", resolved_effort="medium"
            )
            _session(app).refresh_thread(turn_ended=True)
            await pilot.pause()
            assert str(label.render()) == "Auto (example:fast medium)"
            assert str(label.tooltip) == "Auto picked example:fast medium"

            describe.return_value = HostedThread(model="example:pinned", effort="high")
            await _session(app).show_thread()
            assert label.tooltip is None

    async def test_a_turn_that_ends_as_the_app_closes_asks_the_service_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        asked = AsyncMock(return_value=None)
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            for task in list(_session(app)._tasks):
                await task
            monkeypatch.setattr(agent, "describe", asked)

            # A turn cut short by closing still ends, with nowhere left to
            # show what its thread runs with.
            app._exiting = True
            _session(app).refresh_thread(turn_ended=True)
            await pilot.pause()

            assert not _session(app)._tasks
            asked.assert_not_awaited()
            app._exiting = False

    async def test_closing_the_app_tells_the_service_before_the_turn_is_cancelled(
        self,
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        detached_on_cancel: list[bool] = []
        worker = MagicMock()
        worker.is_finished = False
        worker.cancel.side_effect = lambda: detached_on_cancel.append(agent.detached)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._agent_running = True
            app._agent_worker = worker
            assert not agent.detached

            app.exit()

            assert agent.detached
            assert detached_on_cancel == [True]
            app._agent_running = False
            app._agent_worker = None

    async def test_closing_during_active_turn_does_not_wait_or_show_shutdown_toast(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exiting a hosted session closes immediately without holding the TUI open."""
        agent = _Hosted()
        app = _hosted_app(agent)
        notified = MagicMock()
        monkeypatch.setattr(app, "notify", notified)
        monkeypatch.setattr("deepagents_code.hooks._load_hooks", list)
        monkeypatch.setattr("deepagents_code.hooks.has_pending_hooks", lambda: False)

        worker = MagicMock()
        worker.is_finished = False
        worker.wait = AsyncMock()
        async with app.run_test() as pilot:
            await pilot.pause()
            app._agent_running = True
            app._agent_worker = worker

            app.exit()

            # Textual sets `_exit` synchronously when `super().exit()` runs
            # without being deferred behind `_graceful_exit()`.
            assert app._exit
            notified.assert_not_called()
            worker.wait.assert_not_awaited()
            app._agent_running = False
            app._agent_worker = None

    async def test_closing_with_hooks_and_pending_tools_waits_for_worker_before_drain(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Configured hooks with pending tool rows must drain after worker cleanup."""
        agent = _Hosted()
        app = _hosted_app(agent)
        events: list[str] = []

        async def _worker_wait() -> None:
            await asyncio.sleep(0)
            events.append("worker_done")

        async def _drain_hooks() -> None:
            await asyncio.sleep(0)
            events.append("hooks_drained")

        monkeypatch.setattr(
            "deepagents_code.hooks._load_hooks", lambda: [{"event": "tool.result"}]
        )
        monkeypatch.setattr(
            "deepagents_code.hooks._dispatch_hook_sync", lambda *_a, **_kw: None
        )
        monkeypatch.setattr("deepagents_code.hooks.has_pending_hooks", lambda: False)
        monkeypatch.setattr("deepagents_code.hooks.drain_pending_hooks", _drain_hooks)

        worker = MagicMock()
        worker.is_finished = False
        worker.wait = AsyncMock(side_effect=_worker_wait)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app._ui_adapter is not None
            app._ui_adapter._current_tool_messages["call-1"] = MagicMock()
            app._agent_running = True
            app._agent_worker = worker

            app.exit()
            if app._graceful_exit_task is not None:
                await app._graceful_exit_task

            assert events == ["worker_done", "hooks_drained"]
            app._ui_adapter._current_tool_messages.clear()
            app._agent_running = False
            app._agent_worker = None

    async def test_exiting_hosted_turn_skips_widget_termination_in_task_cleanup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unwinding an active hosted turn during exit must not cancel widgets."""
        agent = _Hosted()
        app = _hosted_app(agent)
        execute_called = False

        async def _detached_execute(
            *_args: object, turn_stats: object = None, **_kwargs: object
        ) -> object:
            nonlocal execute_called
            execute_called = True
            await asyncio.sleep(0)
            # Mirrors real `Ctrl+D`: `exit()` marks `_exiting` and cancels the
            # worker while `execute_task_textual` is streaming; the adapter
            # catches `CancelledError` and returns `turn_stats`.
            app._exiting = True
            agent.detach()
            return turn_stats

        monkeypatch.setattr(
            "deepagents_code.tui.textual_adapter.execute_task_textual",
            _detached_execute,
        )
        finalize_running = MagicMock()
        fake_panel = SimpleNamespace(
            prepare_turn=MagicMock(),
            finalize_running=finalize_running,
        )
        monkeypatch.setattr(app, "_get_subagent_panel", lambda: fake_panel)
        close_tool_group = MagicMock()
        monkeypatch.setattr(app, "_close_active_tool_group", close_tool_group)
        regroup_tools = AsyncMock()
        monkeypatch.setattr(app, "_regroup_completed_tools", regroup_tools)
        compact_groups = AsyncMock()
        monkeypatch.setattr(app, "_compact_finished_tool_groups", compact_groups)
        set_spinner = AsyncMock()
        monkeypatch.setattr(app, "_set_spinner", set_spinner)

        async with app.run_test() as pilot:
            await pilot.pause()
            app._agent_running = True

            await app._run_agent_task("hi")

            assert execute_called
            finalize_running.assert_not_called()
            close_tool_group.assert_not_called()
            regroup_tools.assert_not_awaited()
            compact_groups.assert_not_awaited()
            set_spinner.assert_not_awaited()
            assert not app._agent_running
            assert not app._agent_reconciling
            assert app._agent_quiescent.is_set()
            app._exiting = False

    @pytest.mark.parametrize(
        ("action", "asked"),
        [
            ("action_interrupt", 1),
            ("action_quit_or_interrupt", 1),
            # The app clearing its own stuck work, and closing, cancel the
            # turn too. Neither is a request to stop the service.
            ("_force_interrupt_active_work", 0),
            ("exit", 0),
        ],
    )
    async def test_only_a_person_asking_tells_the_service_to_stop(
        self, action: str, asked: int
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            worker = MagicMock()
            app._agent_running = True
            app._agent_worker = worker

            getattr(app, action)()
            await pilot.pause()

            assert agent.asked_to_stop == asked
            worker.cancel.assert_called()
            app._agent_running = False
            app._agent_worker = None

    async def test_a_hosted_thread_goes_by_the_name_its_service_gave_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_Hosted())
        saved = AsyncMock(return_value="A name saved on this machine")
        monkeypatch.setattr("deepagents_code.sessions.get_thread_name", saved)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()

            assert app._thread_name == "Fix the flaky test"

            # Nothing saved on this machine replaces the service's name.
            await app._load_thread_name()

            assert app._thread_name == "Fix the flaky test"
            saved.assert_not_awaited()

    @pytest.mark.parametrize(
        ("app", "named"),
        [(lambda: _hosted_app(_Hosted()), False), (DeepAgentsApp, True)],
    )
    def test_only_a_thread_on_this_machine_is_named_by_a_model_here(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        *,
        named: bool,
    ) -> None:
        session = app()
        generation = MagicMock()
        monkeypatch.setattr(session, "_start_thread_name_generation", generation)
        # Someone who configured a model for naming threads.
        configured = SimpleNamespace(auto_rename=True, rename_model="openai:gpt-5")
        monkeypatch.setattr(
            "deepagents_code.model_config.load_thread_config", lambda: configured
        )

        session._maybe_auto_name_thread("t1", None)

        assert generation.called is named

    async def test_the_rename_shortcut_says_the_service_names_its_threads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_Hosted())
        said = MagicMock()
        opened = MagicMock()
        monkeypatch.setattr(app, "notify", said)
        monkeypatch.setattr(app, "push_screen", opened)
        app._lc_thread_id = "t1"

        app.action_edit_thread_name()

        said.assert_called_once_with("Elsewhere names its own threads.", markup=False)
        opened.assert_not_called()

    async def test_f2_waits_for_access_to_a_resumed_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.modals.thread_name import ThreadNameScreen

        connected = asyncio.Event()

        async def connect() -> None:
            await connected.wait()

        async with asyncio.TaskGroup() as tasks:
            agent = _HostedTakesNames()
            agent.pending_connection = tasks.create_task(connect())
            app = DeepAgentsApp(
                agent=cast("Any", agent), thread_id="t1", resume_thread="t1"
            )
            async with app.run_test() as pilot:
                said = MagicMock()
                monkeypatch.setattr(app, "notify", said)
                await pilot.press("f2")
                assert not isinstance(app.screen, ThreadNameScreen)
                said.assert_any_call("Wait for access before renaming this thread.")

                connected.set()
                await asyncio.wait_for(app._connection_ready_event.wait(), timeout=5)
                await pilot.press("f2")
                assert isinstance(app.screen, ThreadNameScreen)

    async def test_a_thread_is_renamed_in_the_service_that_takes_names(self) -> None:
        from deepagents_code.tui.modals.thread_name import ThreadNameScreen

        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()

            app.action_edit_thread_name()
            await pilot.pause()
            editor = app.screen
            assert isinstance(editor, ThreadNameScreen)
            field = editor.query_one("#thread-name", Input)
            # The editor starts from the name the service gave the thread.
            assert field.value == "Fix the flaky test"
            field.value = "Flaky test, fixed"
            await pilot.press("enter")
            for _ in range(10):
                await pilot.pause()

            assert agent.renamed == [("t1", "Flaky test, fixed")]
            assert app._thread_name == "Flaky test, fixed"

    @pytest.mark.parametrize("edited", [False, True])
    async def test_a_title_longer_than_a_name_may_be_can_still_be_edited(
        self, monkeypatch: pytest.MonkeyPatch, *, edited: bool
    ) -> None:
        from deepagents_code.sessions import MAX_THREAD_NAME_LENGTH
        from deepagents_code.tui.modals.thread_name import ThreadNameScreen

        title = "A title the service gave that is longer than a name may be here"
        fits = title[:MAX_THREAD_NAME_LENGTH].rstrip()
        assert fits != title
        agent = _HostedTakesNames()
        monkeypatch.setattr(
            agent, "describe", AsyncMock(return_value=HostedThread(title=title))
        )
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()

            app.action_edit_thread_name()
            await pilot.pause()
            editor = app.screen
            assert isinstance(editor, ThreadNameScreen)
            field = editor.query_one("#thread-name", Input)
            # The editor refuses every keystroke on a value longer than it
            # holds, so it starts from the part that fits.
            assert field.value == fits
            if edited:
                await pilot.press("backspace", "backspace", "!")
            await pilot.press("enter")
            for _ in range(10):
                await pilot.pause()

            if edited:
                assert agent.renamed == [("t1", f"{fits[:-2]}!")]
                assert app._thread_name == f"{fits[:-2]}!"
            else:
                # Saving the part that fits untouched is not a rename.
                assert agent.renamed == []
                assert app._thread_name == title

    @pytest.mark.parametrize("command", [None, "/rename", "/rename Another name"])
    async def test_a_hosted_thread_cannot_be_named_before_the_service_has_it(
        self, monkeypatch: pytest.MonkeyPatch, command: str | None
    ) -> None:
        agent = _HostedTakesNames(sent=False)
        app = _hosted_app(agent)
        said = MagicMock()
        opened = MagicMock()
        monkeypatch.setattr(app, "notify", said)
        monkeypatch.setattr(app, "push_screen", opened)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        # The service already says where the thread will work, and that is
        # not the thread existing.
        unsent = HostedThread(repository="org/repo", started=False)
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=unsent))
        await _session(app).show_thread()

        if command is None:
            app.action_edit_thread_name()
        else:
            await app._handle_command(command)

        said.assert_called_once_with("Send a message before naming this thread.")
        opened.assert_not_called()
        assert agent.renamed == []

    async def test_a_hosted_thread_can_be_named_while_its_first_turn_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The service is only asked what it calls the thread as a turn ends."""
        from deepagents_code.tui.modals.thread_name import ThreadNameScreen

        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        said = MagicMock()
        opened = MagicMock()
        monkeypatch.setattr(app, "notify", said)
        monkeypatch.setattr(app, "push_screen", opened)
        app._lc_thread_id = "t1"

        app.action_edit_thread_name()

        said.assert_not_called()
        # Nothing to start from yet, so the editor opens empty.
        editor = opened.call_args.args[0]
        assert isinstance(editor, ThreadNameScreen)
        assert editor._name == ""

    async def test_a_name_given_here_outlives_an_older_answer_from_the_service(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        await _session(app).show_thread()
        assert app._thread_name == "Fix the flaky test"

        async def answer_late(thread_id: str) -> HostedThread:
            # The thread is renamed here while the service is still answering
            # with the title it had before.
            await app._rename_current_thread("Flaky test, fixed")
            return HostedThread(title=f"Fix the flaky test ({thread_id})")

        monkeypatch.setattr(agent, "describe", answer_late)
        await _session(app).show_thread()

        assert app._thread_name == "Flaky test, fixed"
        # The next answer is newer than the rename, and is believed again.
        newer = HostedThread(title="Renamed once more, elsewhere")
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=newer))
        await _session(app).show_thread()
        assert app._thread_name == "Renamed once more, elsewhere"

    async def test_stream_start_polls_pending_title_and_updates_terminal_title(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "deepagents_code.tui.hosted_session._TITLE_POLL_DELAYS", (0.0, 0.0, 0.0)
        )
        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        updates: list[str] = []
        monkeypatch.setattr(
            app._terminal_title,
            "update",
            lambda *, thread_name="", **_kwargs: updates.append(thread_name),
        )
        app._lc_thread_id = "t1"
        session = _session(app)

        # Before the first message, the service has no thread yet.
        monkeypatch.setattr(
            agent,
            "describe",
            AsyncMock(return_value=HostedThread(model="Auto", started=False)),
        )
        await session.show_thread()
        assert app._thread_name == ""

        # Once streaming starts, the service first returns the temporary seed
        # title and then the generated title on the next poll.
        resolved = asyncio.Event()
        answers = iter(
            [
                HostedThread(
                    title="im not sure auto title is working", title_pending=True
                ),
                HostedThread(title="Fix auto thread title", title_pending=False),
            ]
        )
        calls = 0

        def describe(_thread_id: str) -> HostedThread:
            nonlocal calls
            calls += 1
            result = next(answers)
            if not result.title_pending:
                resolved.set()
            return result

        monkeypatch.setattr(agent, "describe", AsyncMock(side_effect=describe))
        monkeypatch.setattr(agent, "recent_threads", AsyncMock(return_value=[]))
        monkeypatch.setattr(agent, "model_choice", AsyncMock(return_value=None))

        app._on_agent_stream_started("t1")
        await asyncio.wait_for(resolved.wait(), timeout=2.0)
        await asyncio.gather(*list(session._tasks), return_exceptions=True)

        assert calls == 2
        assert app._thread_name == "Fix auto thread title"
        assert updates[-2:] == [
            "im not sure auto title is working",
            "Fix auto thread title",
        ]
        assert session._title_watch is None

    async def test_pending_title_watch_stops_on_manual_rename(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "deepagents_code.tui.hosted_session._TITLE_POLL_DELAYS", (60.0,)
        )
        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        session = _session(app)

        monkeypatch.setattr(
            agent,
            "describe",
            AsyncMock(
                return_value=HostedThread(title="Raw prompt seed", title_pending=True)
            ),
        )
        await session.show_thread()
        assert session._title_watch is not None
        watch_task = session._title_watch[1]

        await app._rename_current_thread("My custom title")
        await asyncio.gather(watch_task, return_exceptions=True)

        assert watch_task.cancelled()
        assert session._title_watch is None
        assert app._thread_name == "My custom title"

    async def test_overlapping_describe_calls_keep_the_newer_title(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        session = _session(app)

        first_started = asyncio.Event()
        release_first = asyncio.Event()
        second_started = asyncio.Event()
        release_second = asyncio.Event()
        call = 0

        async def describe(_thread_id: str) -> HostedThread:
            nonlocal call
            call += 1
            if call == 1:
                first_started.set()
                await release_first.wait()
                return HostedThread(title="Raw prompt seed")
            second_started.set()
            await release_second.wait()
            return HostedThread(title="Generated title")

        monkeypatch.setattr(agent, "describe", describe)

        first_task = asyncio.create_task(session.show_thread())
        await first_started.wait()
        second_task = asyncio.create_task(session.show_thread())
        await second_started.wait()

        # First finishes before second: newer title still applies.
        release_first.set()
        await first_task
        assert app._thread_name == "Raw prompt seed"

        release_second.set()
        await second_task
        assert app._thread_name == "Generated title"

        # Now test out-of-order completion: second finishes first, stale first
        # must not revert it.
        call = 0
        first_started.clear()
        release_first.clear()
        second_started.clear()
        release_second.clear()

        first_task = asyncio.create_task(session.show_thread())
        await first_started.wait()
        second_task = asyncio.create_task(session.show_thread())
        await second_started.wait()

        release_second.set()
        await second_task
        assert app._thread_name == "Generated title"

        release_first.set()
        await first_task
        assert app._thread_name == "Generated title"

    @pytest.mark.parametrize(
        ("refuses", "said"),
        [
            (
                HostedError("could not rename the thread (HTTP 403)."),
                "Elsewhere: could",
            ),
            (ValueError("an answer nobody expected"), "Could not rename thread."),
        ],
    )
    async def test_a_name_the_service_does_not_take_is_said_and_not_shown(
        self, monkeypatch: pytest.MonkeyPatch, refuses: Exception, said: str
    ) -> None:
        app = _hosted_app(_HostedTakesNames(refuses=refuses))
        notify = MagicMock()
        monkeypatch.setattr(app, "notify", notify)
        app._lc_thread_id = "t1"
        app._thread_name, app._thread_name_owner = "Fix the flaky test", "t1"

        await app._rename_current_thread("Another name")

        assert notify.call_args.args[0].startswith(said)
        assert app._thread_name == "Fix the flaky test"

    async def test_the_rename_command_takes_a_name_for_a_hosted_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedTakesNames()
        app = _hosted_app(agent)
        notify = MagicMock()
        generation = MagicMock()
        monkeypatch.setattr(app, "notify", notify)
        monkeypatch.setattr(app, "_start_thread_name_generation", generation)
        app._lc_thread_id = "t1"

        await app._rename_current_thread("Another name")
        assert agent.renamed == [("t1", "Another name")]
        assert app._thread_name == "Another name"

        # Without a name there is nothing to send: a model on this machine
        # never reads a hosted thread to make one up.
        await app._rename_current_thread("")
        notify.assert_called_once_with(
            "Give the thread a name: /rename <name>", markup=False
        )
        generation.assert_not_called()

    @pytest.mark.parametrize(
        ("app", "looked_up"),
        [(lambda: _hosted_app(_Hosted()), False), (DeepAgentsApp, True)],
    )
    async def test_only_a_session_on_this_machine_looks_up_what_this_machine_has(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        *,
        looked_up: bool,
    ) -> None:
        """A hosted thread gets no notice about a tool that is missing here."""
        session = app()
        lookups = {
            name: AsyncMock()
            for name in (
                "_prewarm_model_caches",
                "_prewarm_threads_cache",
                "_check_optional_tools_background",
            )
        }
        for name, lookup in lookups.items():
            monkeypatch.setattr(session, name, lookup)

        async with session.run_test() as pilot:
            for _ in range(5):
                await pilot.pause()

        assert {name: bool(lookup.await_count) for name, lookup in lookups.items()} == (
            dict.fromkeys(lookups, looked_up)
        )

    @pytest.mark.parametrize(
        ("cost", "estimated", "visible_cost"),
        [(2.42, True, "~$2.42"), (0.0, False, "$0.00"), (None, False, "")],
    )
    async def test_the_footer_distinguishes_estimated_zero_and_unknown_costs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        cost: float | None,
        *,
        estimated: bool,
        visible_cost: str,
    ) -> None:
        from deepagents_code.tui.widgets.status import MetricsLine

        agent = _Hosted()
        monkeypatch.setattr(
            agent,
            "describe",
            AsyncMock(
                return_value=HostedThread(
                    context_window=400_000,
                    cost_usd=cost,
                    cost_estimated=estimated,
                )
            ),
        )
        app = _hosted_app(agent)
        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()
            app._on_tokens_update(100_000)
            await pilot.pause()

            meter = str(app.query_one("#tokens-display", MetricsLine).render())
            tokens = "Ctx: 25% / Tks: 100K"
            assert meter.startswith(tokens)
            assert (
                meter.rsplit(maxsplit=1)[-1] == visible_cost
                if visible_cost
                else meter == tokens
            )

    @pytest.mark.parametrize(
        ("cost", "said"),
        [
            (0.42, "Elsewhere says this thread has cost $0.42 so far."),
            # Written the way the status bar writes it, which is what was clicked.
            (0.004, "Elsewhere says this thread has cost <$0.01 so far."),
            (None, "Elsewhere has not said what this thread has cost yet."),
        ],
    )
    async def test_the_cost_of_a_hosted_thread_is_what_its_service_counted(
        self, monkeypatch: pytest.MonkeyPatch, cost: float | None, said: str
    ) -> None:
        app = _hosted_app(_Hosted())
        notify = MagicMock()
        breakdown = MagicMock()
        monkeypatch.setattr(app, "notify", notify)
        monkeypatch.setattr(
            "deepagents_code.tui.modals.cost_breakdown.open_cost_breakdown", breakdown
        )
        if cost is not None:
            _session(app).thread = HostedThread(cost_usd=cost)

        await app._handle_command("/cost")

        notify.assert_called_once_with(said, markup=False, timeout=6)
        # What this machine tallied is not the thread's cost.
        breakdown.assert_not_called()

    @pytest.mark.parametrize(
        ("window", "said"),
        [
            (400_000, "100.0K / 400.0K tokens (25%)"),
            (None, "100.0K tokens used"),
        ],
    )
    async def test_tokens_says_how_full_the_services_model_is(
        self, monkeypatch: pytest.MonkeyPatch, window: int | None, said: str
    ) -> None:
        from deepagents_code.config import get_glyphs
        from deepagents_code.tui.widgets.status import MetricsLine

        agent = _Hosted()
        agent.context_window = window
        app = _hosted_app(agent)
        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()
            # What a turn, or the thread's saved state, said the context holds.
            app._on_tokens_update(100_000)
            # This machine's own tally is not the thread's cost.
            app._session_cost_usd = 1.0
            await pilot.pause()

            meter = str(app.query_one("#tokens-display", MetricsLine).render())
            assert meter.startswith(
                "Ctx: 25% / Tks: 100K" if window else "Ctx: -- / Tks: 100K"
            )
            answer = await _run_command(app, "/tokens", monkeypatch)

        # The service's model and its limit, and none of what this machine
        # would estimate for its own agent's prompt, tools and spend.
        assert answer == f"{said} {get_glyphs().separator} gpt-5"

    @pytest.mark.parametrize("during_notification", [False, True])
    async def test_another_thread_is_not_measured_against_the_last_ones_model(
        self, monkeypatch: pytest.MonkeyPatch, *, during_notification: bool
    ) -> None:
        from deepagents_code.tui.widgets.status import MetricsLine

        agent = _Hosted()
        app = _hosted_app(agent)
        async with app.run_test(size=(140, 30)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            session = _session(app)
            await session.show_thread()
            app._on_tokens_update(100_000)
            await pilot.pause()
            meter = app.query_one("#tokens-display", MetricsLine)
            assert str(meter.render()).startswith("Ctx: 25% / Tks: 100K")

            # The next thread's service has not said what its model holds yet.
            monkeypatch.setattr(session, "refresh_thread", MagicMock())

            def switch_thread(*_args: object, **_kwargs: object) -> None:
                app._lc_thread_id = "t2"
                session.thread_changed(opened=True)

            if during_notification:
                monkeypatch.setattr(
                    session,
                    "_note_pull_request",
                    AsyncMock(side_effect=switch_thread),
                )
                await session.show_thread(turn_ended=True)
            else:
                switch_thread()
            await pilot.pause()

            assert str(meter.render()).startswith("Ctx: -- / Tks: 100K")

    async def test_tokens_before_anything_was_counted_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_Hosted())
        app._session_cost_usd = 1.0

        answer = await _run_command(app, "/tokens", monkeypatch)

        assert answer == "No token usage yet - send a message to get started"

    async def test_the_debug_console_describes_the_hosted_thread(self) -> None:
        from deepagents_code.tui.widgets.debug_console import DebugConsoleScreen

        app = _hosted_app(_Hosted())
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()

            fields = {field.label: field for field in app._build_debug_snapshot()}
            labels = [field.label for field in app._build_debug_snapshot()]
            said = {label: field.value for label, field in fields.items()}
            assert said["Agent"] == "Elsewhere"
            assert said["Model"] == "openai:gpt-5 medium"
            assert said["Repository"] == "org/repo"
            assert said["Branch"] == "fix-flaky-test"
            assert said["Trace"] == "https://elsewhere.test/trace/t1"
            assert said["Cost"] == "$0.42"
            # Shared rows follow the same order as a local session.
            assert (
                labels.index("Agent") < labels.index("Model") < labels.index("Thread")
            )
            assert (
                labels.index("Thread")
                < labels.index("Messages")
                < labels.index("Session length")
                < labels.index("Repository")
                < labels.index("Experimental")
                < labels.index("Trace")
                < labels.index("Cost")
                < labels.index("Debug log")
            )
            # No link into this machine's LangSmith project, which has no
            # thread by the service's ID.
            assert fields["Thread"].thread_id is None
            # The thread goes by the service's ID, which is what its web app
            # and logs know, not by the one this app made up for it.
            assert said["Thread"] == "elsewhere-t1"
            # Nothing about an agent on this machine, which is not running.
            local_only = {"CWD", "Approval mode", "Sandbox", "MCP servers", "Tokens"}
            assert not local_only & said.keys()

            await pilot.press("ctrl+backslash")
            await pilot.pause()
            assert isinstance(app.screen, DebugConsoleScreen)
            # Nor this machine's token breakdown or MCP servers to open.
            assert not app.screen.query(".debug-console-details")

    async def test_debug_console_shows_compact_pull_requests_and_copies_urls(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        from deepagents_code.tui.widgets import debug_console

        urls = (
            "https://github.com/langchain-ai/deepagents/pull/9010",
            "https://github.com/another-org/deepagents/pull/9010",
            "https://elsewhere.test/pulls/legacy",
        )
        agent = _Hosted()
        thread = await agent.describe("t1")
        assert thread is not None
        monkeypatch.setattr(
            agent,
            "describe",
            AsyncMock(
                return_value=replace(
                    thread,
                    pull_requests=(
                        HostedPullRequest(urls[0], "#9010", "langchain-ai/deepagents"),
                        HostedPullRequest(urls[1], "#9010", "another-org/deepagents"),
                        HostedPullRequest(urls[2]),
                    ),
                )
            ),
        )
        copied: list[str] = []
        monkeypatch.setattr(
            debug_console,
            "copy_text_to_clipboard",
            lambda _app, text: (copied.append(text) or True, None),
        )
        app = _hosted_app(agent)
        async with app.run_test(size=(80, 40)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()
            await pilot.press("ctrl+backslash")
            snapshot = app.screen.query_one(".debug-console-snapshot", Static)
            lines = str(snapshot.render()).splitlines()
            rows = [(y, line) for y, line in enumerate(lines) if "Pull request" in line]
            values = (
                "langchain-ai/deepagents#9010",
                "another-org/deepagents#9010",
                urls[2],
            )
            assert [line.strip() for _, line in rows] == [
                f"Pull request  {value}" for value in values
            ]
            for (y, line), value in zip(rows, values, strict=True):
                await pilot.click(snapshot, offset=(line.index(value), y))

        assert copied == list(urls)

    async def test_the_debug_console_of_a_new_hosted_thread_says_what_is_known(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted(sent=False)
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=HostedThread()))
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await _session(app).show_thread()

            fields = {field.label: field for field in app._build_debug_snapshot()}
            said = {label: field.value for label, field in fields.items()}

        # No ID to copy until a first message makes the service start a thread.
        assert (said["Thread"], fields["Thread"].copyable) == ("(not started)", False)
        # The service picks a model when none was chosen, and has said nothing
        # yet about a repository, a pull request or a cost.
        assert (said["Model"], fields["Model"].copyable) == (
            "(chosen by Elsewhere)",
            False,
        )
        assert not {"Repository", "Branch", "Pull request", "Trace", "Cost"} & (
            said.keys()
        )

    async def test_the_welcome_banner_tracks_the_hosted_thread_id(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code._env_vars import DEBUG
        from deepagents_code.tui.textual_adapter import execute_task_textual
        from deepagents_code.tui.widgets.welcome import WelcomeBanner

        first_event_sent = asyncio.Event()
        finish_turn = asyncio.Event()

        class _StreamingHosted(_Hosted):
            async def aput_store_item(self, *_args: Any, **_kwargs: Any) -> None:
                pass

            async def describe(self, thread_id: str) -> HostedThread | None:
                del thread_id
                return None

            async def astream(
                self, *_args: Any, **_kwargs: Any
            ) -> AsyncIterator[tuple[tuple[str, ...], str, Any]]:
                self.sent = True
                yield (), "updates", {}
                first_event_sent.set()
                await finish_turn.wait()

        monkeypatch.setenv(DEBUG, "1")
        agent = _StreamingHosted(sent=False)
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._ensure_ui_adapter()
            assert app._ui_adapter is not None
            app._lc_thread_id = "t1"
            banner = app.query_one("#welcome-banner", WelcomeBanner)
            assert "thread:    (not started)" in banner._build_banner().plain

            turn = asyncio.create_task(
                execute_task_textual(
                    user_input="hello",
                    agent=cast("Any", agent),
                    assistant_id="assistant",
                    session_state=TextualSessionState(thread_id="t1"),
                    adapter=app._ui_adapter,
                )
            )
            try:
                await asyncio.wait_for(first_event_sent.wait(), timeout=5)
                await pilot.pause()
                # Updates mid-turn on the first stream event without relying on
                # `describe()`.
                assert not turn.done()
                assert "thread:    elsewhere-t1" in banner._build_banner().plain
            finally:
                finish_turn.set()
                await turn

            # Also syncs at turn end even when `describe()` returns `None`.
            app._lc_thread_id = "t2"
            _session(app).refresh_thread(turn_ended=True)
            await pilot.pause()
            assert "thread:    elsewhere-t2" in banner._build_banner().plain

    async def test_prompt_typed_while_connecting_is_sent_once_after_sign_in(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.messages import QueuedUserMessage

        connected = asyncio.Event()
        sent = asyncio.Event()

        async def connect() -> None:
            await connected.wait()

        agent = _Hosted(sent=False)
        agent.pending_connection = asyncio.create_task(connect())
        app = _hosted_app(agent)
        process = AsyncMock(side_effect=lambda *_: sent.set())
        monkeypatch.setattr(app, "_process_message", process)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "enter")
            await pilot.pause()
            process.assert_not_awaited()
            assert app.query_one(QueuedUserMessage).render().plain.endswith("hi")

            connected.set()
            await asyncio.wait_for(sent.wait(), timeout=5)
            await pilot.pause()
            assert not app.query(QueuedUserMessage)
            process.assert_awaited_once_with("hi", "normal")

    async def test_resume_queues_input_until_access_and_history_are_ready(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connected = asyncio.Event()
        loading = asyncio.Event()
        restored = asyncio.Event()
        sent = asyncio.Event()

        async def connect() -> None:
            await connected.wait()

        async def load_history(**_kwargs: object) -> None:
            loading.set()
            await restored.wait()

        agent = _Hosted()
        agent.pending_connection = asyncio.create_task(connect())
        app = DeepAgentsApp(
            agent=cast("Any", agent), thread_id="t1", resume_thread="t1"
        )
        process = AsyncMock(side_effect=lambda *_: sent.set())
        monkeypatch.setattr(app, "_process_message", process)
        monkeypatch.setattr(app, "_load_thread_history", load_history)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "enter")
            await pilot.pause()
            assert app._status_bar is not None
            assert app._status_bar.connection_state == "resuming"
            assert not loading.is_set()
            connected.set()
            await asyncio.wait_for(loading.wait(), timeout=5)
            assert app._status_bar.connection_state == "resuming"
            process.assert_not_awaited()
            restored.set()
            await asyncio.wait_for(sent.wait(), timeout=5)
            assert app._status_bar.connection_state == ""
            process.assert_awaited_once_with("hi", "normal")

    @pytest.mark.parametrize("command", ["/q", "/quit"])
    async def test_quit_does_not_wait_for_sign_in(
        self, command: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        connected = asyncio.Event()
        exited = asyncio.Event()

        async def connect() -> None:
            await connected.wait()

        async with asyncio.TaskGroup() as tasks:
            agent = _Hosted(sent=False)
            agent.pending_connection = tasks.create_task(connect())
            app = _hosted_app(agent)
            monkeypatch.setattr(app, "exit", exited.set)
            async with app.run_test():
                await app._submit_input(command, "command")
                assert exited.is_set()
            connected.set()

    async def test_refusal_returns_the_terminal_without_sending_queued_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refused = asyncio.Event()
        exited = asyncio.Event()

        async def connect() -> None:
            await refused.wait()
            msg = "Access denied"
            raise PermissionError(msg)

        agent = _Hosted(sent=False)
        agent.pending_connection = asyncio.create_task(connect())
        app = _hosted_app(agent)
        process = AsyncMock()
        monkeypatch.setattr(app, "_process_message", process)
        monkeypatch.setattr(app, "exit", exited.set)

        async with app.run_test() as pilot:
            await pilot.press("h", "i", "enter")
            await pilot.pause()
            refused.set()
            await asyncio.wait_for(exited.wait(), timeout=5)
            process.assert_not_awaited()

    async def test_a_turn_started_elsewhere_arrives_as_a_prompt(self) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            # Busy, so the prompt queues without starting agent work.
            app._agent_running = True
            agent.elsewhere.started.set()
            for _ in range(20):
                await pilot.pause()
                if app._pending_messages:
                    break

            assert [message.text for message in app._pending_messages] == [
                "asked elsewhere"
            ]

    async def test_only_a_prompt_the_service_announced_is_work_it_already_has(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_process_message", AsyncMock())
            app._agent_running = True
            agent.elsewhere.started.set()
            for _ in range(20):
                await pilot.pause()
                if app._pending_messages:
                    break
            app._agent_running = False
            await app._process_next_from_queue()

            # The same words, typed here afterwards, are a message to send.
            await app._submit_input("asked elsewhere", "normal")

        assert agent.shows == ["run-1", None]

    async def test_a_prompt_from_elsewhere_says_where_it_was_sent_from(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        agent.sent_from = "Sent from Slack"
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_process_message", AsyncMock())
            app._agent_running = True
            agent.elsewhere.started.set()
            for _ in range(20):
                await pilot.pause()
                if app._pending_messages:
                    break
            app._agent_running = False
            await app._process_next_from_queue()
            await app._submit_input("asked elsewhere", "normal")
            await pilot.pause()
            said = [str(note._content) for note in app.query(AppMessage)]

        # Once, for the prompt that arrived, and not for the one typed here.
        assert said.count("Sent from Slack") == 1

    @pytest.mark.parametrize(
        ("sent", "said", "link"),
        [
            (True, "Resumed thread: Fix the flaky test", "https://elsewhere.test/t1"),
            # A thread whose page cannot be found is still named.
            (False, "Resumed thread: Fix the flaky test", None),
        ],
    )
    async def test_a_resumed_hosted_thread_is_named_and_linked_by_its_service(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        sent: bool,
        said: str,
        link: str | None,
    ) -> None:
        from deepagents_code.tui.widgets.message_store import MessageType

        app = _hosted_app(_Hosted(sent=sent))
        # This machine's LangSmith project has no thread by the service's ID.
        local_link = MagicMock()
        monkeypatch.setattr(app, "_schedule_thread_message_link", local_link)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            said_before = MessageData(type=MessageType.USER, content="hello", id="m1")
            payload = _ThreadHistoryPayload([said_before], 0, "")
            await app._load_thread_history(thread_id="t1", preloaded_payload=payload)
            await _session(app).show_thread()
            await pilot.pause()

            notes = [
                widget._content
                for widget in app.query(AppMessage)
                if "Resumed thread" in str(widget._content)
            ]

        local_link.assert_not_called()
        assert [str(note) for note in notes] == [said]
        note = notes[0]
        assert isinstance(note, Content)
        links = {getattr(span.style, "link", None) for span in note.spans}
        assert links - {None} == ({link} if link else set())

    @pytest.mark.parametrize("scrolled_up", [False, True])
    async def test_naming_a_resumed_note_that_wraps_preserves_scroll_intent(
        self, *, scrolled_up: bool
    ) -> None:
        from deepagents_code.app import _ChatScroll

        class _LongTitleHosted(_Hosted):
            async def describe(self, thread_id: str) -> HostedThread | None:
                del thread_id
                return HostedThread(
                    title=(
                        "Investigate why resumed Robin sessions sometimes start "
                        "above the newest message after the title wraps onto "
                        "multiple terminal lines"
                    ),
                    repository="org/repo",
                    branch="fix-scroll",
                    model="openai:gpt-5",
                    effort="medium",
                    context_window=self.context_window,
                )

        app = _hosted_app(_LongTitleHosted())
        payload = _ThreadHistoryPayload(
            messages=[
                MessageData(
                    type=MessageType.USER,
                    content=f"message {index}",
                    id=f"wrap-msg-{index}",
                )
                for index in range(25)
            ],
            context_tokens=0,
            model_spec="",
        )
        async with app.run_test(size=(60, 14)) as pilot:
            await pilot.pause()
            app._lc_thread_id = "t1"
            await app._load_thread_history(thread_id="t1", preloaded_payload=payload)
            chat = app.query_one("#chat", _ChatScroll)
            for _ in range(20):
                await pilot.pause()
                if chat.max_scroll_y > 0 and chat.scroll_y == chat.max_scroll_y:
                    break
            assert chat.max_scroll_y > 0
            assert chat.scroll_y == chat.max_scroll_y
            max_before = chat.max_scroll_y

            if scrolled_up:
                chat.scroll_to(y=5, animate=False, immediate=True)
                await pilot.pause()

            await _session(app).show_thread()
            for _ in range(20):
                await pilot.pause()
                if chat.max_scroll_y > max_before and (
                    scrolled_up or chat.scroll_y == chat.max_scroll_y
                ):
                    break

            assert chat.max_scroll_y > max_before
            if scrolled_up:
                assert chat.scroll_y < chat.max_scroll_y
            else:
                assert chat.scroll_y == chat.max_scroll_y
                assert not chat.is_anchored

    async def test_a_session_on_this_machine_links_a_resumed_thread_as_before(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.message_store import MessageType

        app = DeepAgentsApp()
        local_link = MagicMock()
        monkeypatch.setattr(app, "_schedule_thread_message_link", local_link)
        async with app.run_test() as pilot:
            await pilot.pause()
            said_before = MessageData(type=MessageType.USER, content="hello", id="m1")
            payload = _ThreadHistoryPayload([said_before], 0, "")
            await app._load_thread_history(thread_id="t1", preloaded_payload=payload)

        local_link.assert_called_once()
        assert app._hosted_session() is None

    async def test_a_failure_the_service_worded_is_shown_as_it_is(self) -> None:
        from deepagents_code.client.hosted_agent import HostedError

        said = "Elsewhere could not be reached, so your message was not sent."
        app = _hosted_app(_Hosted())
        async with app.run_test() as pilot:
            await pilot.pause()
            with patch(
                "deepagents_code.tui.textual_adapter.execute_task_textual",
                new_callable=AsyncMock,
                side_effect=HostedError(said),
            ):
                await app._run_agent_task("hello")
                await pilot.pause()

            shown = [str(error._content) for error in app.query(ErrorMessage)]

        # Not blamed on an agent of this machine's: the sentence stands alone.
        assert shown == [said]

    async def test_a_hosted_prompt_skips_local_cold_cache_checks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from datetime import UTC, datetime, timedelta

        app = _hosted_app(_Hosted())
        cold_warning = AsyncMock(return_value=None)
        handoff = AsyncMock(return_value=True)
        process = AsyncMock()
        monkeypatch.setattr(app, "_cold_cache_warning_for", cold_warning)
        monkeypatch.setattr(app, "_should_offer_cache_handoff", handoff)
        monkeypatch.setattr(app, "_process_message", process)

        async with app.run_test() as pilot:
            await pilot.pause()
            app._context_tokens = 10_000
            assert app._status_bar is not None
            app._status_bar.cache_expires_at = datetime.now(UTC) - timedelta(minutes=10)

            await app._submit_input("hello robin", "normal")

        cold_warning.assert_not_awaited()
        handoff.assert_not_awaited()
        process.assert_awaited_once_with("hello robin", "normal")


class _HostedAsks(_Hosted):
    """A hosted agent whose turn stops for a tool call and carries on once answered."""

    def __init__(self) -> None:
        super().__init__()
        self.answers: list[object] = []
        """What the app answered each stop with, oldest first."""

    async def aput_store_item(self, *_item: object) -> None:
        """Take the approval mode the app saves before it starts a turn."""

    async def astream(
        self, turn: object, **_options: object
    ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
        from langchain_core.messages import AIMessageChunk
        from langgraph.types import Command, Interrupt

        if isinstance(turn, Command):
            self.answers.append(turn.resume)
            yield ((), "messages", (AIMessageChunk(content="Deployed."), {}))
            return
        asked = {
            "action_requests": [{"name": "deploy", "args": {"to": "staging"}}],
            "review_configs": [
                {"action_name": "deploy", "allowed_decisions": ["approve", "reject"]}
            ],
        }
        yield ((), "updates", {"__interrupt__": [Interrupt(value=asked, id="ask-1")]})


class TestAHostedTurnStopsToAsk:
    """A tool call the service wants a yes or no for is asked about in the app."""

    async def test_the_persons_answer_carries_the_turn_on(self) -> None:
        from deepagents_code.tui.widgets.approval import ApprovalMenu

        agent = _HostedAsks()
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            turn = asyncio.create_task(app._run_agent_task("deploy it"))
            async with asyncio.timeout(5):
                while not app.query(ApprovalMenu):
                    await pilot.pause()
            assert agent.answers == []

            app.query_one(ApprovalMenu).action_select_approve()
            await asyncio.wait_for(turn, timeout=5)

        assert agent.answers == [{"ask-1": {"decisions": [{"type": "approve"}]}}]


async def test_hosted_turn_finishes_without_reading_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _hosted_app(_Hosted())
    checkpoint = AsyncMock(return_value={})
    async with app.run_test() as pilot:
        await pilot.pause()
        app._lc_thread_id = "t1"
        monkeypatch.setattr(app, "_get_thread_state_values", checkpoint)
        app._set_agent_running(True)
        with patch(
            "deepagents_code.tui.textual_adapter.execute_task_textual",
            new_callable=AsyncMock,
        ) as execute:
            await app._run_agent_task("hello", goal_notice_current=True)

        execute.assert_awaited_once()
        assert not app._agent_running
        checkpoint.assert_not_awaited()


async def test_live_context_uses_the_latest_hosted_answer() -> None:
    from langchain_core.messages import AIMessageChunk

    class _HostedReportsUsage(_HostedAsks):
        async def astream(
            self, turn: object, **_options: object
        ) -> AsyncIterator[tuple[tuple[str, ...], str, object]]:
            del turn
            for text, read, wrote in [("First", 900, 100), ("Last", 100, 20)]:
                chunk = AIMessageChunk(
                    content=text,
                    id=text,
                    usage_metadata={
                        "input_tokens": read,
                        "output_tokens": wrote,
                        "total_tokens": read + wrote,
                    },
                )
                yield ((), "messages", (chunk, {}))

    app = _hosted_app(_HostedReportsUsage())
    async with app.run_test() as pilot:
        await pilot.pause()
        await app._run_agent_task("Check the context")
        assert app._context_tokens == 120


class _HostedRunsShell(_Hosted):
    """A hosted agent that runs a shell command where it works."""

    def __init__(self, ran: tuple[str, int | None] | Exception) -> None:
        super().__init__()
        self.ran = ran
        """What a command prints and exits with, or why it could not be run."""
        self.asked: list[tuple[str, str]] = []
        """The thread and command of each one asked for, in order."""

    async def run_shell(self, thread_id: str, command: str) -> tuple[str, int | None]:
        self.asked.append((thread_id, command))
        if isinstance(self.ran, Exception):
            raise self.ran
        return self.ran


class TestShellInAHostedThread:
    """A `!` command runs where the agent works, never on this machine."""

    @staticmethod
    async def _shown(
        agent: _HostedRunsShell, monkeypatch: pytest.MonkeyPatch, typed: str = "ls"
    ) -> list[tuple[str, str]]:
        """Run a `!` command to its end and say what the app showed for it."""
        shown: list[tuple[str, str]] = []

        async def mount(message: object) -> bool:  # noqa: RUF029 - replaces an async method
            said = getattr(message, "_content", "")
            shown.append((type(message).__name__, str(said)))
            return False

        local = AsyncMock(side_effect=AssertionError("ran on this machine"))
        monkeypatch.setattr("asyncio.create_subprocess_shell", local)
        app = DeepAgentsApp(agent=cast("Any", agent), thread_id="t1")
        async with app.run_test() as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_mount_message", mount)
            await app._process_message(typed, "shell")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert not app._shell_running
        local.assert_not_called()
        return shown

    async def test_what_the_command_printed_is_shown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedRunsShell(("On branch main", 0))

        shown = await self._shown(agent, monkeypatch, "git status")

        assert agent.asked == [("t1", "git status")]
        assert shown == [
            ("UserMessage", "!git status"),
            ("AssistantMessage", "```text\nOn branch main\n```"),
        ]

    async def test_a_failed_command_says_how_it_ended(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        shown = await self._shown(_HostedRunsShell(("", 2)), monkeypatch)

        assert shown[1:] == [
            ("AppMessage", "Command completed (no output)"),
            ("ErrorMessage", "Exit code: 2"),
        ]

    async def test_a_command_the_service_could_not_run_says_why(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        refused = HostedError("has no sandbox for this thread yet.")

        shown = await self._shown(_HostedRunsShell(refused), monkeypatch)

        said = "Elsewhere: has no sandbox for this thread yet."
        assert shown[1:] == [("ErrorMessage", said)]

    @pytest.mark.parametrize(
        ("limit", "said"),
        [
            (0.01, ("ErrorMessage", "Command timed out (0.01s limit)")),
            (60, ("AppMessage", "Command interrupted")),
        ],
        ids=["too long", "interrupted"],
    )
    async def test_a_command_given_up_on_is_stopped(
        self, limit: float, said: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancelling the agent's call is what stops the command where it runs."""
        from deepagents_code.tui import hosted_session

        monkeypatch.setattr(hosted_session, "_SHELL_LIMIT_SECONDS", limit)
        agent = _HostedRunsShell(("", 0))
        stopped = asyncio.Event()
        shown: list[tuple[str, str]] = []

        async def run_shell(thread_id: str, command: str) -> tuple[str, int | None]:
            del thread_id, command
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
            return "", 0

        async def mount(message: object) -> bool:  # noqa: RUF029 - replaces an async method
            shown.append(
                (type(message).__name__, str(getattr(message, "_content", "")))
            )
            return False

        monkeypatch.setattr(agent, "run_shell", run_shell)
        app = DeepAgentsApp(agent=cast("Any", agent), thread_id="t1")
        async with app.run_test() as pilot:
            await pilot.pause()
            monkeypatch.setattr(app, "_mount_message", mount)
            await app._process_message("sleep 600", "shell")
            await pilot.pause()
            if limit == 60:
                assert app._shell_worker is not None
                app._shell_worker.cancel()
            await asyncio.wait_for(stopped.wait(), timeout=5)
            with contextlib.suppress(WorkerCancelled):
                await app.workers.wait_for_complete()
            await pilot.pause()
            assert not app._shell_running

        assert shown[1:] == [said]

    async def test_a_service_that_runs_no_commands_says_so(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The seam's own answer, for an agent that lets a command through."""
        agent = _HostedRunsShell(("", 0))
        monkeypatch.setattr(_HostedRunsShell, "run_shell", HostedAgent.run_shell)

        shown = await self._shown(agent, monkeypatch)

        assert shown[1:] == [("ErrorMessage", "Elsewhere: runs no shell commands.")]


class TestOpenHostedThread:
    """`/open` shows a hosted thread in the service's own web or desktop app."""

    async def test_the_browser_opens_the_threads_page(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)

        said = await _run_command(_hosted_app(_Hosted()), "/open", monkeypatch)

        browser.assert_called_once_with("https://elsewhere.test/t1")
        assert said == "Opened in the browser: https://elsewhere.test/t1"

    @pytest.mark.parametrize("sent", [True, False], ids=["started", "unsent"])
    async def test_clicking_the_status_badge_opens_the_current_hosted_thread(
        self, monkeypatch: pytest.MonkeyPatch, *, sent: bool
    ) -> None:
        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)
        app = DeepAgentsApp(agent=cast("Any", _Hosted(sent=sent)), thread_id="t1")
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.click("#auto-approve-indicator", offset=(1, 0))
            await pilot.pause()
            if sent:
                browser.assert_called_once_with("https://elsewhere.test/t1")
            else:
                browser.assert_not_called()
                assert any(
                    "Send a message first." in str(message._content)
                    for message in app.query(AppMessage)
                )

    @pytest.mark.parametrize(
        ("on_a_mac", "installed", "said"),
        [
            (True, True, "Opened in the Elsewhere desktop app:"),
            (True, False, "Could not find the Elsewhere desktop app on this machine."),
            (False, True, "Opening the Elsewhere desktop app from here needs macOS."),
        ],
    )
    async def test_the_desktop_app_is_handed_the_threads_page(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        on_a_mac: bool,
        installed: bool,
        said: str,
    ) -> None:
        open_link = AsyncMock(return_value=installed)
        monkeypatch.setattr("deepagents_code._desktop_app.supported", lambda: on_a_mac)
        monkeypatch.setattr("deepagents_code._desktop_app.open_link", open_link)
        browser = MagicMock()
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)

        shown = await _run_command(_hosted_app(_Hosted()), "/open desktop", monkeypatch)

        page = "https://elsewhere.test/t1"
        if on_a_mac:
            open_link.assert_awaited_once_with("dev.elsewhere.app", page)
        else:
            open_link.assert_not_awaited()
        # Whatever happened, the link is there to open by hand.
        assert shown.startswith(said)
        assert shown.endswith(page)
        browser.assert_not_called()

    async def test_a_browser_that_cannot_start_leaves_the_link_to_open_by_hand(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        browser = MagicMock(side_effect=OSError("no browser on this machine"))
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)

        said = await _run_command(_hosted_app(_Hosted()), "/open", monkeypatch)

        assert said == (
            "Could not start a browser. Open it yourself: https://elsewhere.test/t1"
        )

    async def test_the_pull_request_a_hosted_thread_opened_can_be_opened(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)
        agent = _Hosted()
        opened = HostedThread(
            pull_request_url="https://github.test/org/repo/pull/7", pull_request="#7"
        )
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=opened))

        said = await _run_command(_hosted_app(agent), "/open pr", monkeypatch)

        browser.assert_called_once_with("https://github.test/org/repo/pull/7")
        assert said == (
            "Pull request #7. Opened in the browser: "
            "https://github.test/org/repo/pull/7"
        )

    @pytest.mark.parametrize("selection", ["enter", "escape", "number"])
    async def test_open_pr_selects_only_the_requested_link(
        self, selection: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.modals.pull_request_selector import (
            PullRequestSelectorScreen,
        )
        from deepagents_code.tui.widgets.chat_input import ChatInput

        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)
        pulls = (
            HostedPullRequest("https://github.test/org/repo/pull/8", "#8", title="New"),
            HostedPullRequest("https://github.test/org/repo/pull/7", "#7", title="Old"),
        )
        agent = _Hosted()
        monkeypatch.setattr(
            agent, "describe", AsyncMock(return_value=HostedThread(pull_requests=pulls))
        )
        app = _hosted_app(agent)
        monkeypatch.setattr(app, "_load_thread_history", AsyncMock())
        async with app.run_test() as pilot:
            app._lc_thread_id = "t1"
            await pilot.pause()
            command = "/open pr 7" if selection == "number" else "/open pr"
            app.post_message(ChatInput.Submitted(command, "command"))
            await pilot.pause()
            if selection == "number":
                assert not isinstance(app.screen, PullRequestSelectorScreen)
            else:
                assert isinstance(app.screen, PullRequestSelectorScreen)
                browser.assert_not_called()
                await pilot.press("down", selection)
                await pilot.pause()

        if selection == "escape":
            browser.assert_not_called()
        else:
            browser.assert_called_once_with(pulls[1].url)

    @pytest.mark.parametrize("answer", ["nothing", "never"])
    async def test_a_pull_request_already_pointed_out_opens_when_the_service_is_away(
        self, answer: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The service answers nothing when it cannot be reached, or not at all."""
        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)
        monkeypatch.setattr(
            "deepagents_code.tui.hosted_session._THREAD_ASK_WAIT_SECONDS", 0.01
        )
        agent = _Hosted()
        app = _hosted_app(agent)
        app._lc_thread_id = "t1"
        _session(app).thread = HostedThread(
            pull_request_url="https://github.test/org/repo/pull/7", pull_request="#7"
        )

        async def away(thread_id: str) -> None:
            del thread_id
            if answer == "never":
                await asyncio.Event().wait()

        monkeypatch.setattr(agent, "describe", away)

        said = await _run_command(app, "/open pr", monkeypatch)

        browser.assert_called_once_with("https://github.test/org/repo/pull/7")
        assert said.startswith("Pull request #7. Opened in the browser")

    async def test_a_pull_request_opened_during_a_turn_is_pointed_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        opened = HostedThread(
            pull_request_url="https://github.test/org/repo/pull/7", pull_request="#7"
        )

        # Opening the thread, which has no pull request yet.
        await _session(app).show_thread()
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=opened))
        await _session(app).show_thread(turn_ended=True)
        # The next turn leaves the same pull request, which is not news.
        await _session(app).show_thread(turn_ended=True)

        mounted.assert_awaited_once()
        note = mounted.await_args_list[0].args[0]
        assert isinstance(note, AppMessage)
        assert str(note._content) == (
            "This thread has pull request #7. /open pr opens it: "
            "https://github.test/org/repo/pull/7"
        )

    async def test_multiple_pull_requests_are_linked_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        pulls = tuple(
            HostedPullRequest(
                f"https://github.test/org/repo/pull/{number}", f"#{number}"
            )
            for number in (8, 7)
        )
        await _session(app).show_thread()
        monkeypatch.setattr(
            agent, "describe", AsyncMock(return_value=HostedThread(pull_requests=pulls))
        )
        await _session(app).show_thread(turn_ended=True)
        await _session(app).show_thread(turn_ended=True)

        mounted.assert_awaited_once()
        note = str(mounted.await_args_list[0].args[0]._content)
        assert all(pr.url in note for pr in pulls)
        assert "/open pr to choose" in note

    async def test_a_pull_request_opened_by_the_first_turn_of_a_thread_is_pointed_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted(sent=False)
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        opened = HostedThread(
            pull_request_url="https://github.test/org/repo/pull/7", pull_request="#7"
        )

        # The service has no thread to describe until a message reaches it.
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=None))
        await _session(app).show_thread()
        agent.sent = True
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=opened))
        await _session(app).show_thread(turn_ended=True)

        mounted.assert_awaited_once()
        assert str(mounted.await_args_list[0].args[0]._content).startswith(
            "This thread has pull request #7."
        )

    async def test_a_pull_request_seen_between_turns_is_still_pointed_out(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        opened = HostedThread(pull_request_url="https://github.test/org/repo/pull/7")

        await _session(app).show_thread()
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=opened))
        # Something other than the end of a turn asks about the thread while
        # the turn that opens the pull request is still going.
        await _session(app).show_thread()
        mounted.assert_not_awaited()
        await _session(app).show_thread(turn_ended=True)

        mounted.assert_awaited_once()

    async def test_a_pull_request_a_thread_already_had_is_not_news(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        opened = HostedThread(pull_request_url="https://github.test/org/repo/pull/7")
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=opened))

        # Coming back to a thread that opened its pull request earlier.
        await _session(app).show_thread()
        await _session(app).show_thread(turn_ended=True)

        mounted.assert_not_awaited()

    async def test_a_pull_request_is_not_news_when_the_threads_past_is_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _Hosted()
        app = _hosted_app(agent)
        mounted = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", mounted)
        monkeypatch.setattr(app, "_status_bar", MagicMock())
        app._lc_thread_id = "t1"
        first = HostedThread(pull_request_url="https://github.test/org/repo/pull/7")
        second = HostedThread(pull_request_url="https://github.test/org/repo/pull/8")

        # The service could not be asked when the thread was opened, so the
        # first answer comes at the end of a turn that may have opened nothing.
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=None))
        await _session(app).show_thread()
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=first))
        await _session(app).show_thread(turn_ended=True)
        mounted.assert_not_awaited()

        # From then on the thread's past is known, and a turn can bring news.
        monkeypatch.setattr(agent, "describe", AsyncMock(return_value=second))
        await _session(app).show_thread(turn_ended=True)
        mounted.assert_awaited_once()

    async def test_trace_opens_the_services_own_trace(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        browser = MagicMock(return_value=True)
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)

        said = await _run_command(_hosted_app(_Hosted()), "/trace", monkeypatch)

        browser.assert_called_once_with("https://elsewhere.test/trace/t1")
        assert said == "Opened in the browser: https://elsewhere.test/trace/t1"

    @pytest.mark.parametrize(
        ("app", "command", "said"),
        [
            (
                lambda: _hosted_app(_Hosted(sent=False)),
                "/open",
                "This thread is not in Elsewhere yet. Send a message first.",
            ),
            (
                lambda: _hosted_app(_Hosted(sent=False)),
                "/trace",
                "Elsewhere has no trace of this thread yet.",
            ),
            (
                lambda: _hosted_app(_Hosted()),
                "/open slack",
                "Usage: /open [web|desktop|pr]",
            ),
            (
                lambda: _hosted_app(_Hosted()),
                "/open pr",
                "Elsewhere has not opened a pull request in this thread.",
            ),
            (
                DeepAgentsApp,
                "/open",
                (
                    "This thread lives on this machine, so there is nowhere else "
                    "to open it."
                ),
            ),
        ],
    )
    async def test_nothing_opens_when_there_is_nowhere_to_open(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        command: str,
        said: str,
    ) -> None:
        browser = MagicMock()
        monkeypatch.setattr("deepagents_code.app.webbrowser.open", browser)

        assert await _run_command(app(), command, monkeypatch) == said
        browser.assert_not_called()


class _HostedWithThreads(_Hosted):
    """A hosted thread whose service lists the person's other threads."""

    def __init__(self, *, listed: object = None) -> None:
        super().__init__()
        self.listed = listed
        """The threads the service lists, or the error it answers with."""
        self.opened: list[str] = []
        """The threads the app said it was about to show."""
        self.shown: list[str] = []
        """The thread the app said it shows, each time it said so."""
        self.unreadable = False
        """Whether the service fails to give a thread's history."""

    def service_thread(self, thread_id: str | None) -> str | None:
        # A thread opened from the service's list goes by the service's ID.
        return thread_id or None

    def open_thread(self, thread: str) -> str:
        self.opened.append(thread)
        return thread

    def thread_shown(self, thread_id: str) -> None:
        self.shown.append(thread_id)

    async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
        thread = config["configurable"]["thread_id"]
        if self.unreadable:
            msg = "could not be read (HTTP 500)."
            raise HostedError(msg)
        said = {"type": "ai", "content": f"Said in {thread}", "id": f"{thread}-a"}
        return SimpleNamespace(values={"messages": [said]})

    async def recent_threads(self, thread_id: str) -> list[HostedThreadEntry]:
        del thread_id
        if isinstance(self.listed, Exception):
            raise self.listed
        return [
            HostedThreadEntry(thread="s1", title="Open here"),
            HostedThreadEntry(thread="s2", title="Another"),
        ]


_OFFERED = (
    HostedModel("a:careful", "Careful", ("low", "high"), "high"),
    HostedModel("b:fast", "Fast", ("low", "medium"), "low"),
)
"""Models a hosting service offers."""


class _HostedWithModels(_Hosted):
    """A hosted thread whose service lets the person choose its model."""

    def __init__(self, *, running: tuple[str, str] = ("a:careful", "high")) -> None:
        super().__init__()
        self.choice: HostedModelChoice | Exception | None = HostedModelChoice(
            _OFFERED, *running
        )
        """What the service offers, the error it answers with, or nothing."""
        self.chosen: list[tuple[str, str]] = []
        self.asked_for_models = 0

    def unavailable_reason(self, value: str, mode: str) -> str | None:
        del value, mode
        return None

    async def model_choice(self, thread_id: str) -> HostedModelChoice | None:
        del thread_id
        self.asked_for_models += 1
        if isinstance(self.choice, Exception):
            raise self.choice
        return self.choice

    def choose_model(self, model: str, effort: str) -> None:
        self.chosen.append((model, effort))


def _said_in(app: DeepAgentsApp) -> list[str]:
    """What the transcript holds of what an agent said, oldest first."""
    return [
        message.content
        for message in app._message_store.get_all_messages()
        if message.type == MessageType.ASSISTANT
    ]


class TestMoveBetweenThreadsOfAHostingService:
    """`/threads` and `/clear` change a hosted session's thread in place."""

    @staticmethod
    def _app(agent: _HostedWithThreads) -> DeepAgentsApp:
        return DeepAgentsApp(agent=cast("Any", agent), thread_id="s1")

    @staticmethod
    async def _choose(
        app: DeepAgentsApp, monkeypatch: pytest.MonkeyPatch, choice: str | None
    ) -> list[object]:
        """Run `/threads` to its end, answering the list with `choice`."""
        asked: list[object] = []

        async def ask(screen: object) -> str | None:  # noqa: RUF029 - replaces an async method
            asked.append(screen)
            return choice

        monkeypatch.setattr(app, "_push_screen_wait", ask)
        await _session(app).pick_thread()
        return asked

    async def test_the_thread_chosen_from_the_services_list_is_opened_in_place(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.hosted_thread_source import HostedThreads
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            app._thread_name = "The thread being left"

            asked = await self._choose(app, monkeypatch, "s2")
            await pilot.pause()

            # The app's own selector, listing the service's threads.
            (screen,) = asked
            assert isinstance(screen, ThreadSelectorScreen)
            assert isinstance(screen._source, HostedThreads)
            assert screen._current_thread == "s1"
            assert app._lc_thread_id == "s2"
            assert _said_in(app) == ["Said in s2"]
            assert (agent.opened, agent.shown) == (["s2"], ["s2"])
            # The service names its threads, and has not named this one yet
            # when the last one's name comes down.
            assert app._thread_name != "The thread being left"
            # The same app goes on: nothing ended to start again elsewhere.
            assert app._relaunch is None
            assert not app._exiting

    async def test_switching_to_a_long_hosted_thread_scrolls_to_the_bottom(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.app import _ChatScroll

        class _LongHistoryHosted(_HostedWithThreads):
            async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
                thread = config["configurable"]["thread_id"]
                messages = [
                    {
                        "type": "human" if index % 2 == 0 else "ai",
                        "content": f"Said in {thread} turn {index}\nsecond line",
                        "id": f"{thread}-m{index}",
                    }
                    for index in range(60)
                ]
                return SimpleNamespace(values={"messages": messages})

        app = self._app(_LongHistoryHosted())
        async with app.run_test(size=(80, 14)) as pilot:
            await pilot.pause()

            await self._choose(app, monkeypatch, "s2")
            chat = app.query_one("#chat", _ChatScroll)
            for _ in range(25):
                await pilot.pause()
                if chat.max_scroll_y > 0 and chat.scroll_y == chat.max_scroll_y:
                    break

            assert app._lc_thread_id == "s2"
            assert app._message_store.visible_count == 31
            assert app._message_store.has_messages_above
            assert chat.max_scroll_y > 0
            assert chat.scroll_y == chat.max_scroll_y
            assert not chat.is_anchored

    async def test_a_limit_on_how_old_a_saved_thread_may_be_does_not_stop_the_move(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithThreads()
        app = self._app(agent)
        # The limit is on threads saved on this machine, and the service's
        # threads are not among them.
        limit = (datetime.now(UTC), "threads.max_resume_age", True)
        monkeypatch.setattr(DeepAgentsApp, "_resume_cutoff", lambda: limit)
        async with app.run_test() as pilot:
            await pilot.pause()

            await self._choose(app, monkeypatch, "s2")
            await pilot.pause()

            assert app._lc_thread_id == "s2"
            assert _said_in(app) == ["Said in s2"]

    @pytest.mark.parametrize("listed_ahead", [True, False])
    async def test_the_list_opens_with_the_threads_the_service_last_listed(
        self, *, listed_ahead: bool
    ) -> None:
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        class _Service(_HostedWithThreads):
            answers: asyncio.Event | None = None
            asked = 0

            async def recent_threads(self, thread_id: str) -> list[HostedThreadEntry]:
                self.asked += 1
                if self.asked == 1 and not listed_ahead:
                    msg = "could not list your threads (HTTP 503)."
                    raise HostedError(msg)
                if self.answers is not None:
                    await self.answers.wait()
                return await super().recent_threads(thread_id)

        async def listed(pilot: Pilot[None]) -> ThreadSelectorScreen:
            """Open the list, and wait for it to show the service's threads."""
            await app._handle_command("/threads")
            for _ in range(20):
                await pilot.pause()
                screen = app.screen
                if isinstance(screen, ThreadSelectorScreen) and screen._option_widgets:
                    return screen
            pytest.fail("The list of threads never showed any")

        agent = _Service()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            # The service is asked as the thread opens, before the list is.
            assert agent.asked == 1
            if not listed_ahead:
                # It could not say then, so the first list waits for it.
                first = await listed(pilot)
                assert not first._has_initial_threads
                await pilot.press("escape")
                await pilot.pause()

            # From then on the service can take its time: the list shows what
            # it said last, and asks again behind that.
            agent.answers = asyncio.Event()
            screen = await listed(pilot)

            assert screen._has_initial_threads
            shown = [row.thread["thread_id"] for row in screen._option_widgets]
            assert shown == ["s1", "s2"]
            agent.answers.set()
            await pilot.press("escape")
            await pilot.pause()

    @pytest.mark.parametrize("choice", [None, "s1"])
    async def test_closing_the_list_or_choosing_the_open_thread_stays_put(
        self, monkeypatch: pytest.MonkeyPatch, choice: str | None
    ) -> None:
        agent = _HostedWithThreads()
        app = _hosted_app(agent)
        app._lc_thread_id = "s1"
        notify = MagicMock()
        monkeypatch.setattr(app, "notify", notify)

        await self._choose(app, monkeypatch, choice)

        assert (agent.opened, agent.shown) == ([], [])
        assert notify.call_count == (1 if choice else 0)

    async def test_a_thread_that_cannot_be_opened_leaves_the_open_one_shown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            agent.unreadable = True

            await self._choose(app, monkeypatch, "s2")
            await pilot.pause()

            assert app._lc_thread_id == "s1"
            # The agent is told the app still shows the thread it showed.
            assert (agent.opened, agent.shown) == (["s2"], ["s1"])
            failed = app._thread_switch_error_widget
            assert failed is not None
            assert "Failed to switch to thread s2" in str(failed._content)

    @pytest.mark.parametrize("failure", ["read", "convert", "cwd_abort"])
    async def test_a_thread_that_cannot_be_opened_leaves_the_turn_and_the_queue_alone(
        self, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        """Nothing is given up for a thread that then does not open."""
        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            worker = MagicMock()
            worker.wait = AsyncMock()
            app._agent_running = True
            app._agent_worker = worker
            waiting = QueuedMessage(text="And then this", mode="normal")
            app._pending_messages.append(waiting)
            if failure == "read":
                agent.unreadable = True
            elif failure == "convert":
                monkeypatch.setattr(
                    app,
                    "_prepare_thread_history_messages",
                    MagicMock(side_effect=ValueError("Unreadable message")),
                )
            else:
                monkeypatch.setattr(
                    app, "_offer_thread_cwd_switch", AsyncMock(return_value="abort")
                )

            await self._choose(app, monkeypatch, "s2")
            await pilot.pause()
            app._agent_running = False

            worker.cancel.assert_not_called()
            assert list(app._pending_messages) == [waiting]
            assert app._lc_thread_id == "s1"
            assert (agent.opened, agent.shown) == (["s2"], ["s1"])
            failed = app._thread_switch_error_widget
            if failure == "cwd_abort":
                assert failed is None
            else:
                assert failed is not None
                assert "Failed to switch to thread s2" in str(failed._content)
            app._pending_messages.clear()

    async def test_leaving_a_thread_the_service_is_working_in_does_not_stop_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only the watching ends. Esc is what asks a service to stop."""
        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            worker = MagicMock()
            worker.wait = AsyncMock()
            app._agent_running = True
            app._agent_worker = worker

            await self._choose(app, monkeypatch, "s2")
            await pilot.pause()
            app._agent_running = False

            worker.cancel.assert_called_once_with()
            worker.wait.assert_awaited_once_with()
            assert agent.asked_to_stop == 0
            assert app._lc_thread_id == "s2"
            assert _said_in(app) == ["Said in s2"]

    @pytest.mark.parametrize(
        ("error", "said"),
        [
            (
                HostedError("could not list your threads (HTTP 500)."),
                "Elsewhere could not list your threads (HTTP 500)",
            ),
            (
                KeyError("id"),
                (
                    "Elsewhere did not list them in a way that could be read. "
                    "See the debug console (ctrl+\\)"
                ),
            ),
        ],
    )
    async def test_a_list_the_service_cannot_give_is_explained_in_the_selector(
        self, error: Exception, said: str
    ) -> None:
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        agent = _HostedWithThreads(listed=error)
        app = self._app(agent)
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/threads")
            await pilot.pause()
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ThreadSelectorScreen)
            shown = str(screen.query_one(".thread-empty").render())
            assert shown == f"Failed to load threads: {said}. Press Esc to close."

            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, ThreadSelectorScreen)
        assert agent.opened == []

    async def test_the_services_threads_fill_the_apps_own_selector(self) -> None:
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test(size=(160, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/threads")
            await pilot.pause()
            await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ThreadSelectorScreen)
            assert [t["thread_id"] for t in screen._filtered_threads] == ["s1", "s2"]
            title = str(screen.query_one("#thread-title").render())
            assert title == "Select Elsewhere Thread (current: s1)"
            # Nothing about directories, agents or deleting applies.
            assert screen.query_one("#thread-scope-select").display is False
            assert screen.query_one("#thread-agent-select").display is False
            assert "delete" not in str(screen.query_one("#thread-help").render())
            # The repository a thread works in is shown from the start.
            header = [
                str(cell.render()).strip()
                for cell in screen.query("#thread-header Static")
            ]
            assert header == ["", "Name", "Created", "Updated", "Repository"]

            await pilot.press("down", "enter")
            await pilot.pause()
            await pilot.pause()

            assert app._lc_thread_id == "s2"
            assert agent.opened == ["s2"]

    async def test_threads_lists_the_services_threads_not_this_machines(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_HostedWithThreads())
        local = AsyncMock()
        scheduled = MagicMock()
        monkeypatch.setattr(app, "_show_thread_selector", local)
        monkeypatch.setattr(app, "_schedule_off_message_pump", scheduled)

        await app._handle_command("/threads")

        local.assert_not_awaited()
        scheduled.assert_called_once()
        scheduled.call_args.args[0].close()

    async def test_threads_takes_no_arguments_in_a_hosted_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        app = _hosted_app(_HostedWithThreads())

        said = await _run_command(app, "/threads -r abc", monkeypatch)

        assert said.startswith("In a Elsewhere thread, /resume takes no arguments.")

    async def test_clear_starts_a_new_thread_in_place(self) -> None:
        agent = _HostedWithThreads()
        app = self._app(agent)
        async with app.run_test() as pilot:
            await pilot.pause()
            assert _said_in(app) == ["Said in s1"]

            await app._handle_command("/clear")
            await pilot.pause()

            fresh = app._lc_thread_id
            assert fresh not in {None, "s1"}
            assert _said_in(app) == []
            # The service creates the thread with its first message, so the
            # agent is only told which thread the app shows.
            assert (agent.opened, agent.shown) == ([], [fresh])
            assert app._relaunch is None
            assert not app._exiting

    @pytest.mark.parametrize("answers", [True, False])
    async def test_clear_asks_where_the_open_thread_works_when_nobody_has_said(
        self, monkeypatch: pytest.MonkeyPatch, *, answers: bool
    ) -> None:
        """A new thread starts where the open one works, which the agent is told."""
        agent = _HostedWithThreads()
        app = self._app(agent)
        asked: list[str] = []
        known_when_told: list[bool] = []

        async def describe(thread_id: str) -> HostedThread | None:
            asked.append(thread_id)
            if not answers:
                await asyncio.Event().wait()
            return HostedThread(repository="org/repo")

        def shown(thread_id: str) -> None:
            del thread_id
            known_when_told.append(_session(app).thread is not None)

        monkeypatch.setattr(
            "deepagents_code.tui.hosted_session._THREAD_ASK_WAIT_SECONDS", 0.05
        )
        monkeypatch.setattr(agent, "describe", describe)
        monkeypatch.setattr(agent, "thread_shown", shown)
        async with app.run_test() as pilot:
            await pilot.pause()
            _session(app).thread = None
            asked.clear()

            await app._handle_command("/clear")

            # A service that does not answer in time does not keep the person.
            assert asked[0] == "s1"
            assert known_when_told == [answers]
            assert app._lc_thread_id != "s1"

    async def test_esc_closes_a_list_the_service_has_not_answered_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        agent = _HostedWithThreads()
        app = self._app(agent)
        asked = asyncio.Event()

        async def never_answers(thread_id: str) -> None:
            del thread_id
            asked.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(agent, "recent_threads", never_answers)
        async with app.run_test() as pilot:
            await pilot.pause()
            # The service is asked once as the thread opens, ahead of the list.
            await asyncio.wait_for(asked.wait(), timeout=5)
            asked.clear()
            worker = MagicMock()
            app._agent_running = True
            app._agent_worker = worker
            await app._handle_command("/threads")
            await asyncio.wait_for(asked.wait(), timeout=5)
            assert isinstance(app.screen, ThreadSelectorScreen)

            app.action_interrupt()
            await pilot.pause()

            # The list is what was closed, and the turn behind it carries on.
            assert not isinstance(app.screen, ThreadSelectorScreen)
            worker.cancel.assert_not_called()
            assert agent.asked_to_stop == 0
            app._agent_running = False
            app._agent_worker = None

    @pytest.mark.parametrize("command", ["/model", "/effort"])
    async def test_esc_gives_up_on_models_the_service_has_not_answered_with(
        self, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        agent = _HostedWithModels()
        app = _hosted_app(agent)
        asked = asyncio.Event()

        async def never_answers(thread_id: str) -> None:
            del thread_id
            asked.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(agent, "model_choice", never_answers)
        async with app.run_test() as pilot:
            await pilot.pause()
            # The service is asked once as the thread opens, ahead of anyone.
            await asyncio.wait_for(asked.wait(), timeout=5)
            asked.clear()
            worker = MagicMock()
            app._agent_running = True
            app._agent_worker = worker
            await app._handle_command(command)
            await asyncio.wait_for(asked.wait(), timeout=5)

            app.action_interrupt()
            await pilot.pause()

            # The wait is what was stopped, and the turn behind it carries on.
            assert not app._modal_command_running()
            worker.cancel.assert_not_called()
            assert agent.asked_to_stop == 0
            app._agent_running = False
            app._agent_worker = None


class TestChooseTheModelOfAHostedThread:
    """`/model` and `/effort` choose among what the hosting service offers."""

    @staticmethod
    async def _run(
        app: DeepAgentsApp,
        monkeypatch: pytest.MonkeyPatch,
        command: str,
        answer: object = None,
    ) -> tuple[list[object], str]:
        """Run `command` to its end, answering any list with `answer`.

        Returns:
            The lists that were shown, and the last thing the app said.
        """
        asked: list[object] = []
        said = AsyncMock()

        async def ask(screen: object) -> object:  # noqa: RUF029 - replaces an async method
            asked.append(screen)
            return answer

        monkeypatch.setattr(app, "_push_screen_wait", ask)
        monkeypatch.setattr(app, "_mount_message", said)
        session = _session(app)
        monkeypatch.setattr(session, "show_thread", AsyncMock())
        await session._choose_model(command)
        last = (
            str(said.await_args_list[-1].args[0]._content) if said.await_count else ""
        )
        return asked, last

    async def test_the_model_chosen_from_the_services_list_runs_the_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels()
        app = _hosted_app(agent)

        asked, said = await self._run(app, monkeypatch, "/model", ("b:fast", "b"))

        # The app's own selector, as `/model` opens on this machine.
        assert [type(screen) for screen in asked] == [ModelSelectorScreen]
        # Another model starts from the effort its service suggests for it.
        assert agent.chosen == [("b:fast", "low")]
        assert (
            said == "Elsewhere runs this thread with Fast (low) from your next message."
        )
        cast("AsyncMock", _session(app).show_thread).assert_awaited_once()

    @pytest.mark.parametrize("named", ["b:fast", "Fast", "fast", "FAST"])
    async def test_a_model_can_be_named_with_the_command(
        self, monkeypatch: pytest.MonkeyPatch, named: str
    ) -> None:
        agent = _HostedWithModels()

        asked, _said = await self._run(
            _hosted_app(agent), monkeypatch, f"/model {named}"
        )

        assert asked == []
        assert agent.chosen == [("b:fast", "low")]

    async def test_a_model_is_chosen_even_when_the_thread_cannot_be_shown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        app = _hosted_app(agent)
        said = AsyncMock()
        monkeypatch.setattr(app, "_mount_message", said)
        unreachable = AsyncMock(side_effect=OSError("no route to host"))
        session = _session(app)
        monkeypatch.setattr(session, "show_thread", unreachable)

        await session._choose_model("/model b:fast")

        assert agent.chosen == [("b:fast", "low")]
        # The person is told what happens to their next message all the same.
        assert str(said.await_args_list[-1].args[0]._content) == (
            "Elsewhere runs this thread with Fast (low) from your next message."
        )

    async def test_esc_after_a_model_is_chosen_stops_the_turn_not_the_choice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        app = _hosted_app(agent)
        showing = asyncio.Event()
        shown = asyncio.Event()

        async def show_slowly(*, turn_ended: bool = False) -> None:
            del turn_ended
            showing.set()
            await shown.wait()

        async with app.run_test() as pilot:
            await pilot.pause()
            monkeypatch.setattr(_session(app), "show_thread", show_slowly)
            said = AsyncMock()
            monkeypatch.setattr(app, "_mount_message", said)
            worker = MagicMock()
            app._agent_running = True
            app._agent_worker = worker
            await app._handle_command("/model b:fast")
            await asyncio.wait_for(showing.wait(), timeout=5)

            # The service answered and the model is chosen: what is left is
            # showing it, which Esc does not withdraw.
            app.action_interrupt()
            await pilot.pause()

            worker.cancel.assert_called_once()
            assert agent.asked_to_stop == 1
            shown.set()
            for _ in range(10):
                await pilot.pause()
            assert agent.chosen == [("b:fast", "low")]
            assert str(said.await_args_list[-1].args[0]._content) == (
                "Elsewhere runs this thread with Fast (low) from your next message."
            )
            app._agent_running = False
            app._agent_worker = None

    async def test_the_services_models_fill_the_apps_own_selector(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(
            (
                *_OFFERED,
                HostedModel(
                    "b:plain",
                    "Plain [bold]one[/bold]",
                    ("low",),
                    "low",
                    context_window=400_000,
                ),
            ),
            "a:careful",
            "high",
        )
        # What the provider of one of them publishes about it, on this machine.
        published: ModelProfileEntry = {
            "profile": {"max_input_tokens": 200_000, "max_output_tokens": 64_000},
            "overridden_keys": frozenset(),
        }
        monkeypatch.setattr(
            "deepagents_code.model_config.get_model_profiles",
            lambda: {"b:plain": published},
        )
        app = _hosted_app(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/model")
            for _ in range(5):
                await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ModelSelectorScreen)
            shown = [str(widget.render()) for widget in screen.query(Static)]
            assert "Select Elsewhere Model (current: a:careful)" in shown
            # Each model goes by the name its service gives it, read as text.
            assert [spec for spec, _ in screen._filtered_models] == [
                "a:careful",
                "b:fast",
                "b:plain",
            ]
            names = [
                screen._get_model_display_name(s) for s, _ in screen._filtered_models
            ]
            assert names == ["Careful", "Fast", "Plain [bold]one[/bold]"]
            assert any("Plain [bold]one[/bold]" in row for row in shown)
            # The service runs them: a provider is named and nothing more, as
            # no key is asked for on this machine.
            headers = screen.query(".model-provider-header").results(Static)
            assert [str(header.render()) for header in headers] == ["A", "B"]
            # One list, kept by the service: no shortlist, no default to save.
            assert not screen.query("#model-selector-info")
            help_text = str(screen.query_one(".model-selector-help", Static).render())
            assert "Ctrl+R" not in help_text
            assert "Ctrl+S" not in help_text
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert len(screen._filtered_models) == 3
            # A model's context is as large as its service says it is, and
            # what the service does not say is as the model's provider has it.
            await pilot.press("down", "down")
            await pilot.pause()
            footer = screen.query_one("#model-detail-footer", Static)
            details = str(footer.render()).splitlines()[0]
            assert details.startswith("Context: 400.0K in")
            assert details.endswith("64.0K out")
            await pilot.press("up", "up")

            await pilot.press("down", "enter")
            for _ in range(5):
                await pilot.pause()

            assert not isinstance(app.screen, ModelSelectorScreen)
            assert agent.chosen == [("b:fast", "low")]

    @pytest.mark.parametrize("answers", [True, False])
    async def test_the_service_is_asked_for_its_models_as_the_thread_opens(
        self, monkeypatch: pytest.MonkeyPatch, *, answers: bool
    ) -> None:
        read: list[HostedModelChoice] = []
        monkeypatch.setattr(
            "deepagents_code.tui.hosted_session._model_catalog", read.append
        )
        agent = _HostedWithModels()
        if not answers:
            agent.choice = HostedError("could not list its models (HTTP 503).")
        app = _hosted_app(agent)
        async with app.run_test() as pilot:
            for _ in range(20):
                await pilot.pause()
                if agent.asked_for_models:
                    break
            await pilot.pause()

            # Once, ahead of anyone asking, so that an agent which keeps the
            # answer has it by the first `/model`. So are the profiles of this
            # machine's providers. A service that cannot say is asked again
            # when the person asks, and says why not there.
            assert agent.asked_for_models == 1
            assert read == ([agent.choice] if answers else [])

    def test_what_a_provider_publishes_fills_in_what_the_service_leaves_out(
        self,
    ) -> None:
        from deepagents_code.tui.hosted_session import _model_profile

        published: ModelProfileEntry = {
            "profile": {
                "name": "The provider's name for it",
                "max_input_tokens": 200_000,
                "max_output_tokens": 64_000,
                "image_inputs": False,
                "tool_calling": True,
                "reasoning_output": True,
                # Not something the selector shows of a model.
                "reasoning_effort_levels": ["low", "high"],
            },
            # Changed in this machine's configuration, which says how the
            # model runs here and nothing of how the service runs it.
            "overridden_keys": frozenset({"reasoning_output"}),
        }
        model = HostedModel(
            "a:careful",
            "Careful",
            ("low", "high"),
            "high",
            context_window=1_000_000,
            # A service may say more than the selector shows of a model, or
            # say it in a way the selector cannot show.
            profile=cast(
                "Any", {"image_inputs": True, "family": "careful", "tool_calling": []}
            ),
        )

        described = _model_profile(model, published)

        assert described.profile == {
            "name": "Careful",
            "max_input_tokens": 1_000_000,
            "max_output_tokens": 64_000,
            "image_inputs": True,
            "tool_calling": True,
        }
        assert described.overridden_keys == []

    def test_a_model_no_provider_describes_shows_what_its_service_says(self) -> None:
        from deepagents_code.tui.hosted_session import _model_profile

        model = HostedModel("a:careful", "Careful", ("low",), "low")

        described = _model_profile(model, None)

        assert described.profile == {"name": "Careful", "max_input_tokens": None}

    async def test_auto_mode_can_be_chosen_from_the_selector(self) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(
            _OFFERED, "a:careful", "high", supports_auto=True
        )
        app = _hosted_app(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/model")
            for _ in range(5):
                await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ModelSelectorScreen)
            assert [spec for spec, _ in screen._filtered_models] == [
                "auto",
                "a:careful",
                "b:fast",
            ]
            # Auto sits above the providers without a provider header of its own.
            headers = screen.query(".model-provider-header").results(Static)
            assert [str(header.render()) for header in headers] == ["A", "B"]
            # Cursor starts on the current explicit model; arrowing up lands on Auto.
            await pilot.press("up")
            await pilot.pause()
            footer = screen.query_one("#model-detail-footer", Static)
            assert "Automatically picks the model and effort" in str(footer.render())

            await pilot.press("enter")
            for _ in range(5):
                await pilot.pause()

            assert not isinstance(app.screen, ModelSelectorScreen)
            assert agent.chosen == [("", "")]

    async def test_auto_mode_is_highlighted_when_the_thread_is_on_auto(self) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(_OFFERED, supports_auto=True, auto=True)
        app = _hosted_app(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/model")
            for _ in range(5):
                await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ModelSelectorScreen)
            shown = [str(widget.render()) for widget in screen.query(Static)]
            assert "Select Elsewhere Model (current: Auto)" in shown
            assert screen._selected_index == 0
            assert screen._filtered_models[0] == ("auto", "")

    @pytest.mark.parametrize("named", ["auto", "Auto", "AUTO"])
    async def test_auto_mode_can_be_named_with_the_command(
        self, monkeypatch: pytest.MonkeyPatch, named: str
    ) -> None:
        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(
            _OFFERED, "a:careful", "high", supports_auto=True
        )

        asked, said = await self._run(
            _hosted_app(agent), monkeypatch, f"/model {named}"
        )

        assert asked == []
        assert agent.chosen == [("", "")]
        assert said == (
            "Elsewhere picks the model for this thread (Auto) from your next message."
        )

    async def test_choosing_auto_when_already_on_auto_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(_OFFERED, supports_auto=True, auto=True)

        asked, said = await self._run(_hosted_app(agent), monkeypatch, "/model auto")

        assert asked == []
        assert agent.chosen == []
        assert said == "This thread already lets Elsewhere pick the model (Auto)."

    async def test_auto_mode_can_be_chosen_when_pinned_to_an_unoffered_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(_OFFERED, supports_auto=True, auto=False)

        asked, said = await self._run(_hosted_app(agent), monkeypatch, "/model auto")

        assert asked == []
        assert agent.chosen == [("", "")]
        assert said == (
            "Elsewhere picks the model for this thread (Auto) from your next message."
        )

        app = _hosted_app(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/model")
            for _ in range(5):
                await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ModelSelectorScreen)
            shown = [str(widget.render()) for widget in screen.query(Static)]
            assert "Select Elsewhere Model" in shown
            assert "Select Elsewhere Model (current: Auto)" not in shown
            assert screen._current_spec is None

    async def test_unknown_model_lists_auto_when_service_supports_auto(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        agent.choice = HostedModelChoice(_OFFERED, supports_auto=True)

        asked, said = await self._run(_hosted_app(agent), monkeypatch, "/model best")

        assert asked == []
        assert agent.chosen == []
        assert said == (
            "Elsewhere offers no model named best. It offers: auto, a:careful, b:fast."
        )

    async def test_a_thread_left_to_the_service_says_so(self) -> None:
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        agent = _HostedWithModels(running=("", ""))
        app = _hosted_app(agent)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            await app._handle_command("/model")
            for _ in range(5):
                await pilot.pause()

            screen = app.screen
            assert isinstance(screen, ModelSelectorScreen)
            shown = [str(widget.render()) for widget in screen.query(Static)]
            assert "Select Elsewhere Model" in shown
            assert (
                "Elsewhere picks the model for this thread until you choose one."
                in shown
            )

    async def test_a_name_typed_into_the_selector_is_matched_like_a_named_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        app = _hosted_app(agent)

        # The selector hands back what was typed when no row matches it.
        _asked, said = await self._run(app, monkeypatch, "/model", ("c:other", ""))

        assert agent.chosen == []
        assert said == (
            "Elsewhere offers no model named c:other. It offers: a:careful, b:fast."
        )

    async def test_a_model_the_service_does_not_offer_is_not_chosen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()

        asked, said = await self._run(_hosted_app(agent), monkeypatch, "/model best")

        assert asked == []
        assert agent.chosen == []
        assert said == (
            "Elsewhere offers no model named best. It offers: a:careful, b:fast."
        )

    @pytest.mark.parametrize("answer", [None, ("a:careful", "a")])
    async def test_closing_the_list_or_choosing_what_runs_already_changes_nothing(
        self, monkeypatch: pytest.MonkeyPatch, answer: tuple[str, str] | None
    ) -> None:
        agent = _HostedWithModels()

        _asked, said = await self._run(
            _hosted_app(agent), monkeypatch, "/model", answer
        )

        assert agent.chosen == []
        expected = "This thread already runs with Careful (high)." if answer else ""
        assert said == expected

    async def test_the_effort_is_chosen_among_those_the_model_runs_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code.tui.widgets.effort_selector import EffortSelectorScreen

        agent = _HostedWithModels()
        app = _hosted_app(agent)

        asked, said = await self._run(app, monkeypatch, "/effort", "low")

        assert [type(screen) for screen in asked] == [EffortSelectorScreen]
        screen = cast("EffortSelectorScreen", asked[0])
        assert screen._efforts == ("low", "high")
        assert (screen._current_effort, screen._default_effort) == ("high", "high")
        assert agent.chosen == [("a:careful", "low")]
        assert said == (
            "Elsewhere runs this thread with Careful (low) from your next message."
        )

    async def test_an_effort_can_be_named_with_the_command(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels()
        app = _hosted_app(agent)

        asked, _said = await self._run(app, monkeypatch, "/EFFORT LOW")
        assert asked == []
        assert agent.chosen == [("a:careful", "low")]

        _asked, said = await self._run(app, monkeypatch, "/effort medium")
        assert agent.chosen == [("a:careful", "low")]
        assert said == (
            "Careful does not run with effort medium. It runs with: low, high."
        )

    async def test_a_thread_left_to_the_service_has_no_effort_to_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = _HostedWithModels(running=("", ""))

        asked, said = await self._run(_hosted_app(agent), monkeypatch, "/effort")

        assert asked == []
        assert agent.chosen == []
        assert said.endswith("Choose a model with /model to set the effort yourself.")

    @pytest.mark.parametrize(
        ("choice", "said"),
        [
            (None, "Elsewhere picks the model for its threads itself."),
            (HostedError("could not list its models (HTTP 500)."), "Elsewhere: could"),
            (KeyError("models"), "Could not list Elsewhere's models."),
        ],
    )
    async def test_a_service_with_no_models_to_offer_says_so(
        self,
        monkeypatch: pytest.MonkeyPatch,
        choice: Exception | None,
        said: str,
    ) -> None:
        agent = _HostedWithModels()
        agent.choice = choice

        asked, last = await self._run(_hosted_app(agent), monkeypatch, "/model")

        assert asked == []
        assert agent.chosen == []
        assert last.startswith(said)

    @pytest.mark.parametrize("command", ["/model", "/effort", "/model b:fast"])
    async def test_the_services_models_are_offered_not_this_machines(
        self, monkeypatch: pytest.MonkeyPatch, command: str
    ) -> None:
        app = _hosted_app(_HostedWithModels())
        local_model = AsyncMock()
        local_effort = AsyncMock()
        scheduled = MagicMock()
        monkeypatch.setattr(app, "_show_model_selector", local_model)
        monkeypatch.setattr(app, "_handle_effort_command", local_effort)
        monkeypatch.setattr(app, "_schedule_off_message_pump", scheduled)

        await app._handle_command(command)

        local_model.assert_not_awaited()
        local_effort.assert_not_awaited()
        scheduled.assert_called_once()
        scheduled.call_args.args[0].close()


class TestCommandsOfferedInAHostedThread:
    """The command menu and `/help` only list what the session can do."""

    @pytest.fixture(autouse=True)
    def _robin_turned_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A session on this machine offers `/robin` once Robin is turned on."""
        monkeypatch.setenv("DEEPAGENTS_CODE_ROBIN", "1")

    def test_a_hosted_thread_leaves_out_what_its_service_cannot_do(self) -> None:
        names = {entry.name for entry in _hosted_app(_Hosted())._command_menu()}

        assert {"/open", "/local", "/help"} <= names
        assert not {"/model", "/robin"} & names

    def test_a_session_on_this_machine_keeps_its_commands(self) -> None:
        names = {entry.name for entry in DeepAgentsApp()._command_menu()}

        assert {"/model", "/robin", "/help"} <= names
        assert not {"/open", "/local"} & names

    async def test_the_menu_is_narrowed_as_soon_as_a_hosted_thread_opens(
        self,
    ) -> None:
        app = _hosted_app(_Hosted())
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app._chat_input is not None
            controller = app._chat_input._slash_controller
            assert controller is not None
            names = {entry.name for entry in controller._commands}

        assert "/open" in names
        assert "/model" not in names

    async def test_the_startup_tip_is_one_for_a_hosted_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from deepagents_code._env_vars import HIDE_SPLASH_TIPS
        from deepagents_code.tui.widgets.startup_tip import _HOSTED_TIPS

        monkeypatch.delenv(HIDE_SPLASH_TIPS, raising=False)
        app = _hosted_app(_Hosted())
        async with app.run_test() as pilot:
            await pilot.pause()
            tip = app.query_one(StartupTip).tip

        assert tip in _HOSTED_TIPS

    @pytest.mark.parametrize(
        ("app", "listed", "left_out"),
        [
            (
                lambda: _hosted_app(_Hosted()),
                ("/open", "/local"),
                ("/model", "/skill:<name>", "/robin"),
            ),
            (DeepAgentsApp, ("/model", "/skill:<name>", "/robin"), ("/open", "/local")),
        ],
    )
    async def test_help_lists_the_same_commands_as_the_menu(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        listed: tuple[str, ...],
        left_out: tuple[str, ...],
    ) -> None:
        said = await _run_command(app(), "/help", monkeypatch)
        line = said.partition("Commands: ")[2].partition("\n")[0]
        commands = {command.split(" ")[0] for command in line.split(", ")}

        assert set(listed) <= commands
        assert not set(left_out) & commands

    @pytest.mark.parametrize(
        ("app", "explained"),
        [(lambda: _hosted_app(_Hosted()), False), (DeepAgentsApp, True)],
    )
    async def test_help_explains_only_the_keys_that_do_something(
        self,
        monkeypatch: pytest.MonkeyPatch,
        app: Callable[[], DeepAgentsApp],
        *,
        explained: bool,
    ) -> None:
        said = await _run_command(app(), "/help", monkeypatch)

        # Approvals, shell commands and the threads saved here are all this
        # machine's; a hosted thread has none of them.
        for key in ("Shift+Tab", "@@query", "!command", "!!command"):
            assert (f"  {key} " in said) is explained
        assert "  @filename " in said

    async def test_a_hosted_thread_has_no_approval_mode_to_change(self) -> None:
        from deepagents_code.approval_mode import ApprovalMode

        app = _hosted_app(_Hosted())
        async with app.run_test() as pilot:
            await pilot.pause()
            before = app._approval_mode

            await pilot.press("shift+tab")
            await pilot.pause()

            # No notice about a mode that would change nothing was opened.
            assert not isinstance(app.screen, ModalScreen)
            assert app._approval_mode is before is ApprovalMode.MANUAL
            said = [str(note.message) for note in app._notifications]
            assert said == ["The approval mode for this thread can't be changed."]

    @pytest.mark.parametrize(
        ("app", "completes"),
        [(lambda: _hosted_app(_Hosted()), False), (DeepAgentsApp, True)],
    )
    async def test_only_a_session_on_this_machine_refers_to_threads_saved_here(
        self, app: Callable[[], DeepAgentsApp], *, completes: bool
    ) -> None:
        session = app()
        async with session.run_test() as pilot:
            await pilot.pause()
            assert session._chat_input is not None

            assert (session._chat_input._thread_controller is not None) is completes
