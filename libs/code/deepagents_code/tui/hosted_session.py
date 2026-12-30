"""What dcode's app does for a thread a hosting service runs.

A hosted thread (a Robin thread) lives in a service of its own: the service
names it, picks its model, runs its tools and keeps its history. The app shows
that thread like one of this machine's, and everything it does differently for
one is here, so `DeepAgentsApp` only has to ask whether its session is hosted.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from typing import TYPE_CHECKING

from textual.app import ScreenStackError
from textual.containers import VerticalScroll
from textual.content import Content
from textual.css.query import NoMatches
from textual.style import Style as TStyle

from deepagents_code._session_stats import format_cost
from deepagents_code.command_registry import RESUME_THREAD, SELECT_MODEL
from deepagents_code.tui.widgets.messages import AppMessage, ErrorMessage

if TYPE_CHECKING:
    from collections.abc import Coroutine, Sequence

    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.hosted_agent import (
        HostedAgent,
        HostedModel,
        HostedModelChoice,
        HostedPullRequest,
        HostedThread,
        HostedThreadEntry,
    )
    from deepagents_code.model_catalog import CatalogProfile, ModelCatalog
    from deepagents_code.model_config import ModelProfileEntry
    from deepagents_code.tui.widgets.debug_console import SnapshotField

logger = logging.getLogger(__name__)

_SHELL_LIMIT_SECONDS = 60
"""How long a `!` command may run where the agent works, as on this machine."""

_THREAD_ASK_WAIT_SECONDS = 3.0
"""Longest wait for a hosting service to answer about a thread, when a person
is waiting on the answer.
"""

_TITLE_POLL_DELAYS = (2.0, 4.0, 8.0, 16.0)
"""Backoff delays in seconds while waiting for a service's generated title."""

_AUTO_MODEL = "auto"
"""Spec representing a hosting service's Auto model mode in `/model`."""

_AUTO_DESCRIPTION = "Automatically picks the model and effort for this thread."
"""Detail footer text shown for Auto mode in `/model`."""


class HostedSession:
    """The app's side of a session whose thread a hosting service runs."""

    def __init__(self, app: DeepAgentsApp, agent: HostedAgent) -> None:
        """Pair the app with the agent of a hosting service.

        Args:
            app: The app showing the thread.
            agent: The agent whose service hosts the thread.
        """
        self._app = app
        self.agent = agent
        self.thread: HostedThread | None = None
        """What the hosting service last said about the open thread."""
        self.resumed_note: tuple[str, AppMessage] | None = None
        """The thread a "Resumed thread" note was shown for, and the note."""
        self._seen_pull_requests: tuple[str, frozenset[str]] | None = None
        """The active thread and the PR URLs it already had or announced."""
        self._threads_listed: list[HostedThreadEntry] | None = None
        """The threads the service last listed, shown while it is asked again."""
        self._listed_ahead = False
        """Whether the service was asked for its threads before anyone asked."""
        self._lookups: set[str] = set()
        """The lists the service is being asked for before anything is shown."""
        self._tasks: set[asyncio.Task[None]] = set()
        """Lookups of the thread's details still in flight."""
        self._describe_seq = 0
        """Monotonic counter ordering `describe` requests and local renames."""
        self._applied_title_seq = 0
        """Sequence number of the newest title applied to the active thread."""
        self._title_watch: tuple[str, asyncio.Task[None]] | None = None
        """Active thread and background task polling while its title is pending."""

    def close(self) -> None:
        """Give up on what the service is still being asked, as the app closes.

        Teardown cancels the turn in progress the way Esc does. The service's
        work outlives this app, so it is told that nobody asked it to stop.
        """
        self._cancel_title_watch()
        for lookup in self._tasks:
            lookup.cancel()
        self.agent.detach()

    async def handle_open_command(self, command: str) -> None:
        """Open the current thread in the app of the service hosting it.

        Args:
            command: The raw command text (displayed as user message).
        """
        place = command.strip().lower().partition(" ")[2].strip() or "web"
        target, _, number = place.partition(" ")
        if target == "pr":
            await self._open_pull_request(command, number.strip())
            return
        if place not in {"web", "desktop"}:
            output = "Usage: /open [web|desktop|pr]"
        else:
            output = await self._open_thread(desktop=place == "desktop")
        await self._app._show_command_output(command, output)

    async def handle_threads_command(self, command: str) -> None:
        """List a hosting service's threads in place of this machine's.

        Args:
            command: The raw command text (displayed as user message).
        """
        if command.split()[1:]:
            output = (
                f"In a {self.agent.label} thread, {RESUME_THREAD.name} takes no "
                f"arguments. It lists your {self.agent.label} threads to choose from."
            )
            await self._app._show_command_output(command, output)
            return
        # The list is a modal, which cannot be awaited on the message pump.
        self._app._schedule_off_message_pump(
            self.pick_thread(), context="hosted-threads"
        )

    async def pick_thread(self) -> None:
        """Show a hosting service's threads, and move to the one chosen.

        The app's own thread selector lists them. It opens at once and asks
        the service from inside, so a slow or failed answer shows there, and
        Esc closes it like any list. From the second time on it opens with the
        threads listed the time before, as it does for this machine's threads,
        and what the service answers replaces them.
        """
        from deepagents_code.sessions import get_thread_limit
        from deepagents_code.tui.hosted_thread_source import HostedThreads
        from deepagents_code.tui.widgets.thread_selector import ThreadSelectorScreen

        asked = self._app._lc_thread_id or ""
        current = self.agent.service_thread(asked)
        limit = get_thread_limit()
        source = HostedThreads(self.agent, asked, known=self._threads_listed)
        try:
            chosen = await self._app._push_screen_wait(
                ThreadSelectorScreen(
                    current_thread=current,
                    thread_limit=limit,
                    initial_threads=source.known_rows(limit),
                    source=source,
                )
            )
        finally:
            if source.listed is not None:
                self._threads_listed = source.listed
        if chosen is None:
            return
        if chosen == current:
            self._app.notify("That thread is already open.", timeout=3)
            return
        await self.switch_thread(chosen)

    async def handle_model_command(self, command: str) -> None:
        """Choose the model or effort a hosting service runs the thread with.

        Args:
            command: The raw `/model` or `/effort` command.
        """
        # The service is asked for its models, and the choice is a modal,
        # which cannot be awaited on the message pump.
        self._app._schedule_off_message_pump(
            self._choose_model(command), context="hosted-model"
        )

    async def _choose_model(self, command: str) -> None:
        """Ask a hosting service for its models, and run the thread with the choice.

        The service takes the choice with the next message, so nothing is sent
        here: the agent keeps it until then.

        Args:
            command: The raw `/model` or `/effort` command.
        """
        from deepagents_code.client.hosted_agent import HostedError

        name, _, wanted = command.strip().partition(" ")
        self._app._update_status(f"Asking {self.agent.label} for its models")
        self._lookups.add("hosted-model")
        try:
            choice = await self.agent.model_choice(self._app._lc_thread_id or "")
        except HostedError as exc:
            await self._app._show_command_output(command, f"{self.agent.label}: {exc}")
            return
        except Exception:
            logger.warning("Could not list a hosting service's models", exc_info=True)
            output = (
                f"Could not list {self.agent.label}'s models. See the debug console "
                "(ctrl+\\)."
            )
            await self._app._show_command_output(command, output)
            return
        finally:
            self._lookups.discard("hosted-model")
            self._app._update_status("")
        if choice is None:
            output = f"{self.agent.label} picks the model for its threads itself."
            await self._app._show_command_output(command, output)
            return
        if name.casefold() == "/effort":
            picked: tuple[HostedModel | None, str] | None = await self._pick_effort(
                command, choice, wanted
            )
        else:
            picked = await self._pick_model(command, choice, wanted)
        if picked is None:
            return
        model, effort = picked
        if model is None:
            await self._apply_auto_model(command, choice)
            return
        if (model.model, effort) == (choice.model, choice.effort):
            output = f"This thread already runs with {model.label} ({effort})."
            await self._app._show_command_output(command, output)
            return
        self.agent.choose_model(model.model, effort)
        await self._refresh_chosen_model()
        output = (
            f"{self.agent.label} runs this thread with {model.label} ({effort}) "
            "from your next message."
        )
        await self._app._show_command_output(command, output)

    async def _apply_auto_model(self, command: str, choice: HostedModelChoice) -> None:
        """Switch a hosted thread back to Auto mode, or report it is already on Auto."""
        label = self.agent.label
        if choice.auto:
            output = f"This thread already lets {label} pick the model (Auto)."
            await self._app._show_command_output(command, output)
            return
        self.agent.choose_model("", "")
        await self._refresh_chosen_model()
        output = (
            f"{label} picks the model for this thread (Auto) from your next message."
        )
        await self._app._show_command_output(command, output)

    async def _refresh_chosen_model(self) -> None:
        """Refresh the status bar after changing a hosted thread's model."""
        try:
            await self.show_thread()
        except Exception:
            # The choice is made either way: only the status bar is behind.
            logger.warning("Could not show a hosted thread's model", exc_info=True)

    async def _pick_model(
        self,
        command: str,
        choice: HostedModelChoice,
        wanted: str,
    ) -> tuple[HostedModel | None, str] | None:
        """Settle which of a hosting service's models the person means.

        Args:
            command: The raw `/model` command.
            choice: The models the service offers and the one in effect.
            wanted: The model named with the command. Empty opens the list.

        Returns:
            The model and the effort to run it with, `(None, "")` for Auto
                mode, or `None` when nothing was chosen. The effort in effect
                is kept for the same model; another model starts from the
                effort its service suggests.
        """
        from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

        label = self.agent.label
        wanted = wanted.strip()
        if not wanted:

            async def offered(
                recommended: Sequence[str], current: str | None
            ) -> ModelCatalog:
                del recommended, current
                return await asyncio.to_thread(_model_catalog, choice)

            if choice.running():
                title = f"Select {label} Model (current: {choice.model})"
            elif choice.auto:
                title = f"Select {label} Model (current: Auto)"
            else:
                title = f"Select {label} Model"
            description = (
                None
                if choice.running() or choice.supports_auto
                else f"{label} picks the model for this thread until you choose one."
            )
            # The app's own model selector, listing what the service offers.
            # The service holds the credentials and keeps no default here, so
            # the selector checks no provider and offers no Ctrl+S.
            picked = await self._app._push_screen_wait(
                ModelSelectorScreen(
                    title=title,
                    description=description,
                    recommended_models={},
                    include_recent_models=False,
                    default_scope=None,
                    check_provider_requirements=False,
                    catalog_loader=offered,
                )
            )
            if picked is None:
                return None
            wanted = picked[0]
        asked = wanted.casefold()
        if choice.supports_auto and asked == _AUTO_MODEL:
            return None, ""
        named = [
            model
            for model in choice.models
            if asked
            in {
                model.model.casefold(),
                model.label.casefold(),
                model.model.partition(":")[2].casefold(),
            }
        ]
        if len(named) != 1:
            offered_names = ([_AUTO_MODEL] if choice.supports_auto else []) + [
                model.model for model in choice.models
            ]
            offered_models = ", ".join(offered_names)
            output = (
                f"{label} offers no model named {wanted}. It offers: {offered_models}."
            )
            await self._app._show_command_output(command, output)
            return None
        model = named[0]
        kept = model.model == choice.model and choice.effort in model.efforts
        return model, choice.effort if kept else model.default_effort

    async def _pick_effort(
        self,
        command: str,
        choice: HostedModelChoice,
        wanted: str,
    ) -> tuple[HostedModel, str] | None:
        """Settle which reasoning effort the person means for a hosted thread.

        Args:
            command: The raw `/effort` command.
            choice: The models the service offers and the one in effect.
            wanted: The effort named with the command. Empty opens the list.

        Returns:
            The thread's model and the effort to run it with, or `None` when
                nothing was chosen.
        """
        from deepagents_code.tui.widgets.effort_selector import EffortSelectorScreen

        model = choice.running()
        if model is None:
            output = (
                f"{self.agent.label} picks the model for this thread, and its "
                f"effort with it. Choose a model with {SELECT_MODEL.name} to set "
                "the effort yourself."
            )
            await self._app._show_command_output(command, output)
            return None
        wanted = wanted.strip().casefold()
        if not wanted:
            effort = await self._app._push_screen_wait(
                EffortSelectorScreen(
                    model_spec=model.model,
                    efforts=model.efforts,
                    current_effort=choice.effort or None,
                    default_effort=model.default_effort or None,
                )
            )
            return None if effort is None else (model, effort)
        if wanted not in model.efforts:
            output = (
                f"{model.label} does not run with effort {wanted}. "
                f"It runs with: {', '.join(model.efforts)}."
            )
            await self._app._show_command_output(command, output)
            return None
        return model, wanted

    async def run_shell(self, command: str) -> None:
        """Run a `!` command where the agent works and show what it printed.

        The app's worker for a shell command in a hosted thread: Esc and
        Ctrl+C cancel it as they cancel one run on this machine, which stops
        the command. What it prints is shown the same way, and is not passed
        on to the service's model.

        Args:
            command: The command, without its `!`.

        Raises:
            CancelledError: The person interrupted the command.
        """
        from deepagents_code.client.hosted_agent import HostedError

        app = self._app
        try:
            async with asyncio.timeout(_SHELL_LIMIT_SECONDS):
                output, status = await self.agent.run_shell(
                    app._lc_thread_id or "", command
                )
        except TimeoutError:
            limit = f"Command timed out ({_SHELL_LIMIT_SECONDS}s limit)"
            await app._mount_message(ErrorMessage(limit))
        except HostedError as exc:
            await app._mount_message(ErrorMessage(f"{self.agent.label}: {exc}"))
        except asyncio.CancelledError:
            await app._mount_message(AppMessage("Command interrupted"))
            raise
        else:
            await app._show_shell_output(output, status)
        finally:
            # Nothing on this machine changed, so its branch is not re-read.
            await app._cleanup_shell_task(refresh_git_branch=False)

    async def switch_thread(self, thread: str) -> None:
        """Show another thread of the hosting service in place of the open one.

        The thread is resumed the way one of this machine's is. Work the
        service is doing in the thread being left carries on there: only the
        watching of it ends, which is not what Esc asks for.

        Args:
            thread: The thread to open, as the service knows it.
        """
        local = self.agent.open_thread(thread)
        try:
            await self._app._resume_same_agent_thread(local)
        finally:
            # Said whether or not the thread opened, and even when the app is
            # closing: the agent holds what it read of the thread until then.
            self.thread_changed(opened=self._app._lc_thread_id == local)

    def thread_changed(self, *, opened: bool) -> None:
        """Tell a hosting service which thread is shown, and show where it runs.

        Args:
            opened: Whether the app now shows another thread than before.
        """
        shown = self._app._lc_thread_id or ""
        self.agent.thread_shown(shown)
        if not opened:
            return
        self._cancel_title_watch()
        self._advance_title_seq()
        # The service names its threads and says where they run. Until it has
        # answered for this one, what it said of the last is not shown.
        self.thread = None
        self._app._thread_name = ""
        self._app._thread_name_owner = shown
        self._app._update_terminal_title()
        if self._app._status_bar is not None:
            self._app._status_bar.set_hosted_thread(repository="", branch="")
            self._app._status_bar.set_model(provider="", model="")
            # Nor is the last thread's model the measure of this one's context.
            self._app._status_bar.set_context_limit(None)
        self.sync_welcome_banner(shown)
        self.refresh_thread()

    async def learn_where_thread_works(self) -> None:
        """Ask where the open hosted thread works, if the service never said.

        A new thread starts where the open one works. The service may not have
        said yet: the thread was only just opened, or the service could not be
        reached then. So it is asked once more, briefly.
        """
        if self.thread is not None:
            return
        try:
            await asyncio.wait_for(self.show_thread(), timeout=_THREAD_ASK_WAIT_SECONDS)
        except Exception:
            # A new thread matters more than where the open one works.
            logger.debug("Could not ask where a hosted thread works", exc_info=True)

    async def _open_thread(self, *, desktop: bool) -> str | Content:
        """Open the current thread in a hosting service's web or desktop app.

        Args:
            desktop: Whether to open the desktop app instead of the browser.

        Returns:
            What happened, with the thread's link whenever there is one.
        """
        thread_id = (
            self._app._session_state.thread_id if self._app._session_state else None
        )
        url = await self.agent.thread_url(thread_id) if thread_id else None
        if url is None:
            return (
                f"This thread is not in {self.agent.label} yet. Send a message first."
            )
        if desktop:
            outcome = await self._open_in_desktop_app(url)
        else:
            outcome = await self._open_in_browser(url)
        return _with_link(outcome, url)

    async def _open_in_browser(self, url: str) -> str:
        """Open a link in the default browser, the way the app opens any link.

        Args:
            url: The link to open.

        Returns:
            What happened, phrased to sit in front of the link.
        """
        from deepagents_code.tui.widgets._links import open_url_async

        if await open_url_async(url, app=self._app):
            return "Opened in the browser:"
        return "Could not start a browser. Open it yourself:"

    async def _thread_now(self) -> HostedThread | None:
        """Ask the hosting service about the current thread, for a link to open.

        The service is asked so a link it made a moment ago is found. When it
        cannot be asked, or takes too long, what it last said still holds: a
        pull request the transcript already pointed out has not gone away.

        Returns:
            What the service says about the thread, or said last. `None` when
                it has said nothing about this thread.
        """
        thread_id = (
            self._app._session_state.thread_id if self._app._session_state else None
        )
        if not thread_id:
            return None
        try:
            thread = await asyncio.wait_for(
                self.agent.describe(thread_id), timeout=_THREAD_ASK_WAIT_SECONDS
            )
        except Exception:  # a link already known is still worth opening
            logger.debug("Could not ask about a hosted thread", exc_info=True)
            thread = None
        if thread is not None or thread_id != self._app._lc_thread_id:
            return thread
        return self.thread

    async def open_trace(self) -> str | Content:
        """Open the hosting service's own trace of the current thread.

        Returns:
            What happened, with the trace's link when there is one.
        """
        thread = await self._thread_now()
        if thread is None or not thread.trace_url:
            return f"{self.agent.label} has no trace of this thread yet."
        outcome = await self._open_in_browser(thread.trace_url)
        return _with_link(outcome, thread.trace_url)

    async def _open_pull_request(self, command: str, number: str) -> None:
        """Open a PR directly or offer a choice if there are several."""
        asked = self._app._lc_thread_id
        thread = await self._thread_now()
        if asked != self._app._lc_thread_id:
            return
        pulls = thread.available_pull_requests if thread else ()
        if number:
            matches = tuple(
                pr for pr in pulls if pr.number == f"#{number.removeprefix('#')}"
            )
            if not matches:
                await self._app._show_command_output(
                    command,
                    "No matching pull request. Use /open pr to see what is available.",
                )
                return
            pulls = matches
        if not pulls:
            await self._app._show_command_output(
                command,
                f"{self.agent.label} has not opened a pull request in this thread.",
            )
        elif len(pulls) == 1:
            await self._show_opened_pull_request(command, pulls[0])
        else:
            self._app._schedule_off_message_pump(
                self._pick_pull_request(command, pulls, asked),
                context="hosted-pull-requests",
            )

    async def _pick_pull_request(
        self, command: str, pulls: tuple[HostedPullRequest, ...], asked: str | None
    ) -> None:
        from deepagents_code.tui.modals.pull_request_selector import (
            PullRequestSelectorScreen,
        )

        try:
            if asked != self._app._lc_thread_id:
                return
            chosen = await self._app._push_screen_wait(PullRequestSelectorScreen(pulls))
            if chosen is not None and asked == self._app._lc_thread_id:
                await self._show_opened_pull_request(command, chosen)
        except Exception:
            logger.exception("Could not open a hosted pull request")
            await self._app._show_command_output(
                command, "Could not open the pull request."
            )

    async def _show_opened_pull_request(
        self, command: str, pr: HostedPullRequest
    ) -> None:
        outcome = await self._open_in_browser(pr.url)
        if pr.number:
            outcome = f"Pull request {pr.label}. {outcome}"
        await self._app._show_command_output(command, _with_link(outcome, pr.url))

    async def _open_in_desktop_app(self, url: str) -> str:
        """Hand a thread's link to the hosting service's desktop app.

        Args:
            url: The thread's link.

        Returns:
            What happened, phrased to sit in front of the link.
        """
        from deepagents_code import _desktop_app

        app = f"the {self.agent.label} desktop app"
        if self.agent.desktop_app is None:
            return f"{self.agent.label} has no desktop app. Open it in the browser:"
        if not _desktop_app.supported():
            return f"Opening {app} from here needs macOS. Open it in the browser:"
        if await _desktop_app.open_link(self.agent.desktop_app, url):
            return f"Opened in {app}:"
        return f"Could not find {app} on this machine. Open it in the browser:"

    async def save_thread_name(self, thread_id: str, name: str) -> None:
        """Rename a thread in the service that hosts it, and show the new name.

        Args:
            thread_id: The thread's ID as the app knows it.
            name: The thread's new name.
        """
        from deepagents_code.client.hosted_agent import HostedError

        if not self.agent.renames_threads:
            self._app.notify(f"{self.agent.label} names its own threads.", markup=False)
            return
        try:
            await self.agent.rename(thread_id, name)
        except HostedError as exc:
            self._app.notify(
                f"{self.agent.label}: {exc}", severity="error", markup=False
            )
            return
        except Exception:
            logger.warning("Could not rename a hosted thread", exc_info=True)
            self._app.notify(
                "Could not rename thread. See the debug console (ctrl+\\).",
                severity="error",
                markup=False,
            )
            return
        if thread_id != self._app._lc_thread_id:
            return
        self._cancel_title_watch(thread_id)
        self._advance_title_seq()
        self._app._thread_name = name
        self._app._thread_name_owner = thread_id
        self._app._update_terminal_title()
        async with self._app._transcript_mutation_lock:
            if self._app._tui_started and thread_id == self._app._lc_thread_id:
                await self._app._mount_message_unlocked(
                    AppMessage(f"Thread renamed: {name} (F2 to edit)")
                )

    def sync_welcome_banner(self, thread_id: str | None = None) -> None:
        """Sync the welcome banner thread ID with the hosting service's ID."""
        target = self._app._lc_thread_id if thread_id is None else thread_id
        self._app._update_welcome_banner(
            target,
            missing_message="Welcome banner not found during hosted thread sync (%s)",
            warn_if_missing=False,
        )

    def on_stream_started(self, thread_id: str) -> None:
        """Sync banner and thread metadata once a hosted turn begins streaming.

        Args:
            thread_id: The thread whose turn just emitted its first event.
        """
        self.sync_welcome_banner(thread_id)
        if (
            self.thread is None
            or not self.thread.started
            or self.thread.title_pending
            or self._app._thread_name_owner != thread_id
            or not self._app._thread_name
        ):
            self.refresh_thread()

    def _advance_title_seq(self) -> None:
        """Advance the title sequence so older in-flight lookups are ignored."""
        self._describe_seq += 1
        self._applied_title_seq = self._describe_seq

    def _cancel_title_watch(self, thread_id: str | None = None) -> None:
        """Stop polling for a pending title, optionally scoped to `thread_id`."""
        watch = self._title_watch
        if watch is None or (thread_id is not None and watch[0] != thread_id):
            return
        self._title_watch = None
        task = watch[1]
        if task is not asyncio.current_task() and not task.done():
            task.cancel()

    def _ensure_title_watch(self, thread_id: str) -> None:
        """Start bounded background polling while the service generates a title."""
        if self._app._exiting:
            return
        watch = self._title_watch
        if watch is not None and watch[0] == thread_id and not watch[1].done():
            return
        self._cancel_title_watch()
        from deepagents_code.app import _log_task_exception

        task = asyncio.create_task(self._poll_pending_title(thread_id))
        self._title_watch = (thread_id, task)
        self._tasks.add(task)

        def _cleanup(done: asyncio.Task[None]) -> None:
            self._tasks.discard(done)
            if self._title_watch is not None and self._title_watch[1] is done:
                self._title_watch = None

        task.add_done_callback(_cleanup)
        task.add_done_callback(_log_task_exception)

    async def _poll_pending_title(self, thread_id: str) -> None:
        """Re-fetch thread metadata until the service finishes naming it."""
        for delay in _TITLE_POLL_DELAYS:
            await asyncio.sleep(delay)
            if self._app._exiting or thread_id != self._app._lc_thread_id:
                return
            await self.show_thread()
            if (
                self.thread is not None
                and self.thread.started
                and not self.thread.title_pending
            ):
                return

    def refresh_thread(self, *, turn_ended: bool = False) -> None:
        """Start showing where a hosted thread runs, without waiting for it.

        The hosting service is asked over the network, which must not hold up
        the start of the app or the end of a turn.

        Args:
            turn_ended: Whether a turn just ended, which is when the service
                may have opened a pull request worth pointing out.
        """
        if self._app._exiting:
            # A turn cut short by the app closing still ends, with nothing
            # left to show its thread in.
            return
        self.sync_welcome_banner()
        from deepagents_code.app import _log_task_exception

        def start(lookup: Coroutine[None, None, None]) -> asyncio.Task[None]:
            task = asyncio.create_task(lookup)
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            task.add_done_callback(_log_task_exception)
            return task

        shown = start(self.show_thread(turn_ended=turn_ended))
        if not self._listed_ahead:
            self._listed_ahead = True
            start(self._list_threads_ahead())
            start(self._list_models_ahead(shown))

    async def _list_threads_ahead(self) -> None:
        """Ask the service for its threads before the person asks for the list.

        The list then opens with them the first time too, as the list of this
        machine's threads does. Nothing depends on the answer: the list asks
        again whenever it opens, and shows a failure there.
        """
        try:
            listed = await self.agent.recent_threads(self._app._lc_thread_id or "")
        except Exception:
            logger.debug("Could not list a service's threads ahead", exc_info=True)
            return
        if self._threads_listed is None:
            self._threads_listed = listed

    async def _list_models_ahead(self, shown: asyncio.Task[None]) -> None:
        """Ask the service for its models before the person asks for the list.

        An agent keeps what its service said for a while, and the profiles of
        this machine's model providers are read once, so the first `/model` or
        `/effort` opens the way a later one does. Nothing depends on the
        answer: the command asks again, and shows a failure there.

        Args:
            shown: The first description of the thread. It is waited for, since
                an agent may read the thread's model from it and not ask twice.
        """
        await asyncio.wait({shown})
        try:
            choice = await self.agent.model_choice(self._app._lc_thread_id or "")
            if choice is not None:
                await asyncio.to_thread(_model_catalog, choice)
        except Exception:
            logger.debug("Could not list a service's models ahead", exc_info=True)

    async def show_thread(self, *, turn_ended: bool = False) -> None:
        """Show the repository, branch and model a hosted thread runs with.

        The hosting service decides these and can change them between turns,
        so what it says replaces what this machine would otherwise show.

        Args:
            turn_ended: Whether a turn just ended, which is when a pull request
                the thread did not have before is pointed out.
        """
        asked = self._app._lc_thread_id
        if not asked:
            return
        self._describe_seq += 1
        seq = self._describe_seq
        new = self.agent.service_thread(asked) is None
        thread = await self.agent.describe(asked)
        if thread is None and new and not turn_ended:
            self._settle_new_thread(asked)
        if (
            thread is None
            or self._app._status_bar is None
            or asked != self._app._lc_thread_id
        ):
            return
        self.thread = thread
        # The service names its threads, so its title is the thread's name: once
        # it has the thread, and unless a rename or newer lookup already won.
        if thread.started and seq > self._applied_title_seq:
            self._applied_title_seq = seq
            self._app._thread_name = thread.title
            self._app._thread_name_owner = asked
            if thread.title_pending:
                self._ensure_title_watch(asked)
            else:
                self._cancel_title_watch(asked)
        self._app._update_terminal_title()
        self._app._refresh_session_cost_display()
        provider, named, model = thread.model.partition(":")
        if not named:
            provider, model = "", thread.model
        resolved = " ".join(
            filter(None, (thread.resolved_model, thread.resolved_effort))
        )
        self._app._status_bar.set_model(
            provider=provider,
            model=model,
            effort=thread.effort,
            auto_detail=resolved if thread.resolved_model else "",
        )
        self._app._status_bar.set_context_limit(thread.context_window)
        self._app._status_bar.set_hosted_thread(
            repository=thread.repository, branch=thread.branch
        )
        self.sync_welcome_banner(asked)
        # Publish the description before awaiting a notification: the active
        # thread can change while the notification is being mounted.
        await self._note_pull_request(asked, thread, turn_ended=turn_ended)
        await self._name_resumed_note(asked, thread)

    async def _name_resumed_note(self, asked: str, thread: HostedThread) -> None:
        """Say which thread was resumed the way its hosting service knows it.

        The note starts as the thread's ID. It becomes the title the service
        gave the thread, linked to the thread's page there.

        Args:
            asked: The thread the hosting service was asked about.
            thread: What the service said about it.
        """
        pending, self.resumed_note = self.resumed_note, None
        if pending is None or pending[0] != asked:
            return
        widget = pending[1]
        try:
            url = await self.agent.thread_url(asked)
        except Exception:
            # The note is cosmetic: it keeps the ID it already shows.
            logger.debug("Could not link a resumed hosted thread", exc_info=True)
            url = None
        if widget.parent is None or not (thread.title or url):
            return
        note = TStyle(dim=True, italic=True)
        linked = TStyle(dim=True, italic=True, link=url) if url else note
        named = Content.assemble(
            ("Resumed thread: ", note), (thread.title or asked, linked)
        )
        at_end = False
        with suppress(NoMatches, ScreenStackError):
            chat = self._app.query_one("#chat", VerticalScroll)
            at_end = chat.scroll_y >= chat.max_scroll_y
        # Keep serialized content in sync with the rendered content.
        widget._content = named
        widget.update(named)
        if at_end:
            self._app._schedule_chat_scroll_end()

    def _settle_new_thread(self, asked: str) -> None:
        """Settle that a thread the service does not have yet has no pull request.

        The service has a thread once the first message reaches it, and cannot
        be asked about it before. Without this, what the thread had before its
        first turn would count as unknown, and a pull request that turn opens
        would go unmentioned.

        Args:
            asked: The thread the hosting service was asked about.
        """
        known = self._seen_pull_requests
        if asked == self._app._lc_thread_id and (known is None or known[0] != asked):
            self._seen_pull_requests = (asked, frozenset())

    async def _note_pull_request(
        self, asked: str, thread: HostedThread, *, turn_ended: bool
    ) -> None:
        """Point out a pull request a hosted thread did not have before.

        A thread that already had one when it was opened here says nothing:
        only a turn can bring news.

        Args:
            asked: The thread the hosting service was asked about.
            thread: What the service said about it.
            turn_ended: Whether a turn just ended.
        """
        pulls = thread.available_pull_requests
        found = frozenset(pr.url for pr in pulls)
        known = self._seen_pull_requests
        if known is None or known[0] != asked:
            self._seen_pull_requests = (asked, found)
            return
        if not turn_ended:
            return
        self._seen_pull_requests = (asked, known[1] | found)
        new = [pr for pr in pulls if pr.url not in known[1]]
        if not new:
            return
        if len(pulls) == 1:
            pr = new[0]
            named = f" {pr.label}" if pr.number else ""
            note = f"This thread has pull request{named}. /open pr opens it:"
            content = _with_link(note, pr.url)
        else:
            content = Content("Use /open pr to choose a pull request.")
            for pr in new:
                content += Content("\n") + _with_link(
                    f"New pull request {pr.label}:", pr.url
                )
        await self._app._mount_message(AppMessage(content))

    def cancel_lookup(self) -> bool:
        """Give up on a list a hosting service is still being asked for.

        `/model` and `/effort` ask the service before they show anything.
        Only that wait is given up on. Once the list is on screen, Esc closes
        it as it does any modal, and taking the choice is no longer a
        question to withdraw.

        Returns:
            Whether there was one to give up on.
        """
        waiting = [
            task
            for context in sorted(self._lookups)
            if (task := self._app._modal_command_tasks.get(context)) is not None
            and not task.done()
        ]
        for task in waiting:
            task.cancel()
        return bool(waiting)

    def tell_to_stop(self) -> None:
        """Tell a hosting service the person asked for its turn to stop.

        Cancelling the turn is not enough to tell: a turn is also cancelled
        when the app closes or fails, and the service's work outlives that.
        """
        self.agent.stop_asked()

    def model_and_context_limit(self) -> tuple[str, int | None]:
        """Name the model a hosted thread runs with, and what its context holds.

        Returns:
            The model as its service names it and that model's context size.
                Either is empty until the service has described the thread, or
                when it did not say.
        """
        thread = self.thread
        if thread is None:
            return "", None
        return thread.model.partition(":")[2] or thread.model, thread.context_window

    def debug_snapshot_sections(
        self,
    ) -> tuple[list[SnapshotField], list[SnapshotField], list[SnapshotField]]:
        """Describe a hosted thread for the debug console header in sections.

        Reads only what the hosting service already said, so the header can be
        rebuilt on every refresh tick without asking it again. Splitting into
        identity, workspace, and telemetry sections lets the console keep
        shared rows (`Model`, `Thread`, `Messages`, `Session length`,
        `Experimental`, `Debug log`) in the same order as a local session.

        Returns:
            `(identity, workspace, telemetry)` lists of `SnapshotField` rows.
                A row the service said nothing for is left out.
        """
        from deepagents_code.tui.widgets.debug_console import SnapshotField

        try:
            place = self.agent.place
            agent = f"{self.agent.label} at {place}" if place else self.agent.label
            thread = self.thread
            # The service's own ID, which is what its web app and logs go by.
            # The app's ID is another value for a thread it started itself.
            thread_id = self.agent.service_thread(self._app._lc_thread_id)
        except Exception as exc:  # a diagnostic must still open on a bad field
            logger.warning("Debug snapshot field 'Agent' failed", exc_info=True)
            return (
                [
                    SnapshotField(
                        label="Agent", value=f"(unavailable: {type(exc).__name__})"
                    )
                ],
                [],
                [],
            )
        identity = [SnapshotField(label="Agent", value=agent, copyable=True)]
        if thread is not None:
            model = " ".join(part for part in (thread.model, thread.effort) if part)
            identity.append(
                SnapshotField(
                    label="Model",
                    value=model or f"(chosen by {self.agent.label})",
                    copyable=bool(model),
                )
            )
        # No `thread_id` on the row: that links into this machine's LangSmith
        # project, which has no thread by the service's ID.
        identity.append(
            SnapshotField(
                label="Thread",
                value=thread_id or "(not started)",
                copyable=bool(thread_id),
            )
        )
        if thread is None:
            return identity, [], []
        workspace = [
            SnapshotField(label=label, value=value, copyable=True)
            for label, value in (
                ("Repository", thread.repository),
                ("Branch", thread.branch),
            )
            if value
        ]
        workspace.extend(
            SnapshotField(
                label="Pull request",
                value=pr.url,
                copyable=True,
                display_value=pr.label if pr.number else None,
            )
            for pr in thread.available_pull_requests
        )
        telemetry = [
            SnapshotField(label=label, value=value, copyable=label != "Cost")
            for label, value in (
                ("Trace", thread.trace_url),
                (
                    "Cost",
                    ""
                    if thread.cost_usd is None
                    else format_cost(thread.cost_usd, estimated=thread.cost_estimated),
                ),
            )
            if value
        ]
        return identity, workspace, telemetry

    def debug_fields(self) -> list[SnapshotField]:
        """Describe a hosted thread as a flat list of debug snapshot fields.

        Returns:
            All rows returned by `debug_snapshot_sections` in section order.
        """
        identity, workspace, telemetry = self.debug_snapshot_sections()
        return [*identity, *workspace, *telemetry]


def _with_link(outcome: str, url: str) -> Content:
    """Put a clickable link after a note about what happened to it.

    Args:
        outcome: What happened, ending where the link should follow.
        url: The link.

    Returns:
        The note and the link, styled like other notes from the app.
    """
    note = TStyle(dim=True, italic=True)
    return Content.assemble(
        (f"{outcome} ", note), (url, TStyle(dim=True, italic=True, link=url))
    )


def _model_catalog(choice: HostedModelChoice) -> ModelCatalog:
    """Describe a hosting service's models the way the model selector lists models.

    Reads the profiles of the installed model providers, from disk the first
    time, so it is called off the event loop.

    Args:
        choice: The models the service offers and the one in effect.

    Returns:
        The catalog. Each model goes by the name its service gives it. The
            service runs the models with its own credentials, so no provider
            asks for a key on this machine or says where one came from.
    """
    from deepagents_code.model_catalog import (
        CatalogProfile,
        CatalogProvider,
        ModelCatalog,
    )
    from deepagents_code.model_config import ProviderAuthState, get_model_profiles

    published = get_model_profiles()
    # An empty detail: nothing is said after a provider's name.
    held_by_service = CatalogProvider(state=ProviderAuthState.NOT_REQUIRED, detail="")
    models = [model.model for model in choice.models]
    profiles = {
        model.model: _model_profile(model, published.get(model.model))
        for model in choice.models
    }
    providers = {
        model.model.partition(":")[0]: held_by_service for model in choice.models
    }
    if choice.supports_auto:
        models.insert(0, _AUTO_MODEL)
        profiles[_AUTO_MODEL] = CatalogProfile(
            profile={"name": "Auto", "description": _AUTO_DESCRIPTION},
            overridden_keys=[],
        )
        providers[""] = held_by_service
    current_spec = (
        choice.model
        if choice.running()
        else (_AUTO_MODEL if choice.supports_auto and choice.auto else None)
    )
    return ModelCatalog(
        models=models,
        profiles=profiles,
        providers=providers,
        current_spec=current_spec,
    )


def _model_profile(
    model: HostedModel, published: ModelProfileEntry | None
) -> CatalogProfile:
    """Describe one of a hosting service's models for the selector's details.

    Args:
        model: The model as its service offers it.
        published: The profile the model's provider publishes for a model of
            that name, as this machine has it, when it has one.

    Returns:
        What the provider publishes, with what the service says in its place
            wherever the service says anything: the service is the one running
            the model. A field changed in this machine's configuration is left
            out, since that says how the model runs here.
    """
    from deepagents_code.model_catalog import CatalogProfile, _profile_entry

    profile: dict[str, str | int | bool | None] = {}
    if published is not None:
        shown = _profile_entry(published)
        profile = {
            field: value
            for field, value in shown.profile.items()
            if field not in shown.overridden_keys
        }
    # Read the way a published profile is: a service may say more than the
    # selector shows, or say it in a way the selector cannot show.
    stated = _profile_entry(
        {"profile": dict(model.profile), "overridden_keys": frozenset()}
    )
    profile.update(stated.profile)
    profile["name"] = model.label
    if model.context_window is not None or "max_input_tokens" not in profile:
        profile["max_input_tokens"] = model.context_window
    return CatalogProfile(profile=profile, overridden_keys=[])
