"""What dcode's app does for a thread a hosting service runs.

A hosted thread (a Robin thread) lives in a service of its own: the service
names it, picks its model, runs its tools and keeps its history. The app shows
that thread like one of this machine's, and everything it does differently for
one is here, so `DeepAgentsApp` only has to ask whether its session is hosted.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from textual.content import Content
from textual.style import Style as TStyle

from deepagents_code._session_stats import format_cost
from deepagents_code.tui.widgets.messages import AppMessage

if TYPE_CHECKING:
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.client.hosted_agent import HostedAgent, HostedThread
    from deepagents_code.tui.widgets.debug_console import SnapshotField

logger = logging.getLogger(__name__)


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
        self._tasks: set[asyncio.Task[None]] = set()
        """Lookups of the thread's details still in flight."""

    def close(self) -> None:
        """Give up on what the service is still being asked, as the app closes.

        Teardown cancels the turn in progress the way Esc does. The service's
        work outlives this app, so it is told that nobody asked it to stop.
        """
        for lookup in self._tasks:
            lookup.cancel()
        self.agent.detach()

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
        self._app._thread_name = name
        self._app._thread_name_owner = thread_id
        self._app._update_terminal_title()
        async with self._app._transcript_mutation_lock:
            if self._app._tui_started and thread_id == self._app._lc_thread_id:
                await self._app._mount_message_unlocked(
                    AppMessage(f"Thread renamed: {name} (F2 to edit)")
                )

    def refresh_thread(self) -> None:
        """Start showing where a hosted thread runs, without waiting for it.

        The hosting service is asked over the network, which must not hold up
        the start of the app or the end of a turn.
        """
        if self._app._exiting:
            # A turn cut short by the app closing still ends, with nothing
            # left to show its thread in.
            return
        task = asyncio.create_task(self.show_thread())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(_log_failure)

    async def show_thread(self) -> None:
        """Show the repository, branch and model a hosted thread runs with.

        The hosting service decides these and can change them between turns,
        so what it says replaces what this machine would otherwise show.
        """
        asked = self._app._lc_thread_id
        if not asked:
            return
        name_asked_with = (self._app._thread_name, self._app._thread_name_owner)
        thread = await self.agent.describe(asked)
        if (
            thread is None
            or self._app._status_bar is None
            or asked != self._app._lc_thread_id
        ):
            return
        self.thread = thread
        # The service names its threads, so its title is the thread's name: once
        # it has the thread, and unless the thread was renamed here while the
        # service was answering, which is newer than what it said.
        name_now = (self._app._thread_name, self._app._thread_name_owner)
        if thread.started and name_now == name_asked_with:
            self._app._thread_name = thread.title
            self._app._thread_name_owner = asked
        self._app._update_terminal_title()
        self._app._refresh_session_cost_display()
        provider, named, model = thread.model.partition(":")
        if not named:
            provider, model = "", thread.model
        self._app._status_bar.set_model(
            provider=provider, model=model, effort=thread.effort
        )
        self._app._status_bar.set_hosted_thread(
            repository=thread.repository, branch=thread.branch
        )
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
        # Keep serialized content in sync with the rendered content.
        widget._content = named
        widget.update(named)

    def tell_to_stop(self) -> None:
        """Tell a hosting service the person asked for its turn to stop.

        Cancelling the turn is not enough to tell: a turn is also cancelled
        when the app closes or fails, and the service's work outlives that.
        """
        self.agent.stop_asked()

    def debug_fields(self) -> list[SnapshotField]:
        """Describe a hosted thread for the debug console header.

        Reads only what the hosting service already said, so the header can be
        rebuilt on every refresh tick without asking it again.

        Returns:
            Rows naming the service, the thread, and what the service said the
                thread runs with. A row the service said nothing for is left
                out.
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
            return [
                SnapshotField(
                    label="Agent", value=f"(unavailable: {type(exc).__name__})"
                )
            ]
        # No `thread_id` on the row: that links into this machine's LangSmith
        # project, which has no thread by the service's ID.
        fields = [
            SnapshotField(label="Agent", value=agent, copyable=True),
            SnapshotField(
                label="Thread",
                value=thread_id or "(not started)",
                copyable=bool(thread_id),
            ),
        ]
        if thread is None:
            return fields
        model = " ".join(part for part in (thread.model, thread.effort) if part)
        said = {
            "Model": model or f"(chosen by {self.agent.label})",
            "Repository": thread.repository,
            "Branch": thread.branch,
            "Cost": "" if thread.cost_usd is None else format_cost(thread.cost_usd),
        }
        fields.extend(
            SnapshotField(label=label, value=value, copyable=label != "Cost")
            for label, value in said.items()
            if value
        )
        return fields


def _log_failure(task: asyncio.Task[Any]) -> None:
    """Log what a lookup nobody waits for failed with.

    Args:
        task: The finished lookup.
    """
    if not task.cancelled() and task.exception() is not None:
        logger.warning(
            "Could not show a hosted thread's details", exc_info=task.exception()
        )
