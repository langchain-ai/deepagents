"""What the app asks of an agent that dcode's own server does not run."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepagents_code.event_bus import EventSource


@dataclass(frozen=True)
class HostedThread:
    """Where a hosting service runs a thread, and with which model.

    The service decides these, and can change them between turns. A value it
    does not name is empty.
    """

    repository: str = ""
    """Repository the thread works in, as the service names it."""

    branch: str = ""
    """Branch of that repository the thread works on."""

    model: str = ""
    """Model running the thread, as `provider:model` when the provider is known."""

    effort: str = ""
    """Reasoning effort the model runs at."""

    cost_usd: float | None = None
    """What the thread has cost so far, when the service keeps count."""

    trace_url: str = ""
    """Where the service's trace of the thread can be read."""


class HostedAgent(ABC):
    """An agent hosted by a service other than dcode's own server, such as Robin.

    Much of the app assumes dcode's own server: local shell commands, model
    switching, thread management. A hosted agent has none of that, and the
    service hosting it has other clients. So it tells the app which inputs it
    cannot honor, and reports the turns those other clients start.
    """

    @property
    @abstractmethod
    def label(self) -> str:
        """Name of the service hosting the agent, shown in the status bar."""

    @property
    def desktop_app(self) -> str | None:
        """Bundle identifier of the service's macOS desktop app, if it has one."""
        return None

    @property
    def leave_arguments(self) -> tuple[str, ...]:
        """Arguments for dcode that reopen the session the person came here from.

        Used when they ask to go back to this machine. Empty starts a new
        session, which is right for someone who started in the service.
        """
        return ()

    @abstractmethod
    async def thread_url(self, thread_id: str) -> str | None:
        """Find the page that shows a thread in the service's own app.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The page's URL, or `None` while the thread exists only in the app,
                before its first message reaches the service.
        """

    @abstractmethod
    async def describe(self, thread_id: str) -> HostedThread | None:
        """Ask the service where a thread runs and with which model.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            What the service says, or `None` when it has no answer: the thread
                is not there yet, or the service could not be reached.
        """

    @abstractmethod
    def unavailable_reason(self, value: str, mode: str) -> str | None:
        """Explain why an input cannot be honored.

        Args:
            value: What was typed.
            mode: The chat input's mode for it.

        Returns:
            A sentence to show the person, or `None` when the input is fine.
        """

    @abstractmethod
    def external_events(self) -> EventSource:
        """Offer the turns other clients start to the app.

        Returns:
            An event source the app drives for as long as it is open. Each turn
                started elsewhere arrives as a prompt holding what was asked.
        """
