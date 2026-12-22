"""List a hosting service's threads in the app's own thread selector.

The selector reads the threads saved on this machine unless it is handed
another source. A hosted agent's threads live in its service, such as Robin,
so this source asks the service for them and describes each one the way the
selector shows a thread.
"""

from __future__ import annotations

import logging
from types import MappingProxyType
from typing import TYPE_CHECKING

from deepagents_code.client.hosted_agent import HostedError
from deepagents_code.tui.widgets.thread_selector import ThreadSource

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deepagents_code.client.hosted_agent import HostedAgent, HostedThreadEntry
    from deepagents_code.sessions import ThreadInfo


logger = logging.getLogger(__name__)


class HostedThreads(ThreadSource):
    """The person's threads in a hosting service.

    A service lists a person's threads wherever they were used, names no agent
    or message count for them, and keeps them until the person removes them in
    the service itself. The selector's directory scope, agent filter and
    delete are therefore not offered. A thread works in a repository, shown
    where a saved thread shows its directory, and the list opens with it.
    """

    scopes_to_cwd = False
    deletes = False
    columns = frozenset(
        {"thread_id", "thread_name", "created_at", "updated_at", "git_branch", "cwd"}
    )
    column_labels = MappingProxyType({"cwd": "Repository"})
    starts_with = frozenset({"cwd"})

    def __init__(
        self,
        agent: HostedAgent,
        thread_id: str,
        *,
        known: Sequence[HostedThreadEntry] | None = None,
    ) -> None:
        """Initialize the source.

        Args:
            agent: The hosted agent whose service keeps the threads.
            thread_id: The open thread's ID as the app knows it.
            known: The threads the service listed the last time it was asked,
                for the selector to show while it is asked again.
        """
        self.name = agent.label
        self._agent = agent
        self._thread_id = thread_id
        self._known = known
        self._listed: list[HostedThreadEntry] | None = None
        self._ask_again = False

    @property
    def listed(self) -> list[HostedThreadEntry] | None:
        """The threads the service listed for this selector, once it has."""
        return self._listed

    def known_rows(self, limit: int) -> list[ThreadInfo] | None:
        """Describe the threads listed last time, for the selector to open with.

        Args:
            limit: The most rows to return.

        Returns:
            Up to `limit` rows, latest first, which is the order the selector
                expects of rows it is handed. `None` when the service has not
                listed its threads yet, so the selector opens empty and asks.
        """
        if self._known is None:
            return None
        rows = [_row(entry) for entry in self._known]
        rows.sort(key=lambda row: row.get("updated_at") or "", reverse=True)
        return rows[:limit]

    async def fetch(
        self, limit: int, *, sort_by: str, cwd: str | None
    ) -> list[ThreadInfo]:
        """List the service's newest threads.

        The service is asked once for as long as the selector is open, also
        when the selector opened with the threads listed last time, and again
        each time the person asks for the list again. A change of sort order,
        or a "Load more", is answered from the last list it gave.

        Args:
            limit: The most threads to return.
            sort_by: `"updated"` or `"created"`, newest first.
            cwd: Ignored. The service's threads belong to no directory here.

        Returns:
            Up to `limit` threads in that order.

        Raises:
            HostedError: The service could not list the threads. Worded to
                follow "Failed to load threads:".
        """
        del cwd
        if self._listed is None or self._ask_again:
            # A refresh is settled by an answer or a failure, and a failed one
            # leaves the last list in place for a change of sort order. One cut
            # short, as by a change of sort order while it ran, is still owed.
            try:
                self._listed = await self._agent.recent_threads(self._thread_id)
            except HostedError as exc:
                self._ask_again = False
                msg = f"{self.name} {str(exc).rstrip('.')}"
                raise HostedError(msg) from exc
            except Exception as exc:
                self._ask_again = False
                logger.warning("Could not list a service's threads", exc_info=True)
                msg = (
                    f"{self.name} did not list them in a way that could be "
                    "read. See the debug console (ctrl+\\)"
                )
                raise HostedError(msg) from exc
            self._ask_again = False
        rows = [_row(entry) for entry in self._listed]
        key = "created_at" if sort_by == "created" else "updated_at"
        rows.sort(key=lambda row: row.get(key) or "", reverse=True)
        return rows[:limit]

    def forget_listing(self) -> None:
        """Ask the service again on the next fetch, as the person asked to."""
        self._ask_again = True

    def apply_known_details(self, threads: list[ThreadInfo]) -> None:
        """Leave the rows as the service described them.

        Args:
            threads: Rows the selector is about to show.
        """

    async def load_details(
        self, threads: list[ThreadInfo], *, message_counts: bool, initial_prompts: bool
    ) -> None:
        """Look nothing up: the service gave all it has with the list.

        Args:
            threads: Rows the selector shows.
            message_counts: Whether a shown column needs message counts.
            initial_prompts: Whether a shown column needs first prompts.
        """

    async def agent_names(self) -> list[str]:  # noqa: PLR6301 - answers for the source
        """Name no agents: a service's threads are all its own agent's.

        Returns:
            An empty list.
        """
        return []

    async def thread_url(self, thread_id: str) -> str | None:
        """Find the page that shows the open thread in the service.

        Args:
            thread_id: The thread, as the service knows it.

        Returns:
            The page's URL, or `None` for a thread other than the open one or
                one the service does not have yet.
        """
        if thread_id != self._agent.service_thread(self._thread_id):
            return None
        return await self._agent.thread_url(self._thread_id)

    async def delete(self, thread_id: str) -> None:
        """Refuse: a service's threads are removed in the service itself.

        Args:
            thread_id: The thread.

        Raises:
            HostedError: Always.
        """
        msg = f"{self.name} threads cannot be deleted from here ({thread_id})."
        raise HostedError(msg)


def _row(entry: HostedThreadEntry) -> ThreadInfo:
    """Describe one of a service's threads the way the selector shows a thread.

    Args:
        entry: A thread as its service listed it.

    Returns:
        The row. The service's title is the thread's name, and the repository
            it works in stands where a saved thread shows its directory.
    """
    name = f"{entry.title} (working)" if entry.working else entry.title
    return {
        "thread_id": entry.thread,
        "agent_name": None,
        "thread_name": name,
        "created_at": entry.created.isoformat() if entry.created else None,
        "updated_at": entry.updated.isoformat() if entry.updated else None,
        "git_branch": entry.branch or None,
        "cwd": entry.repository or None,
    }
