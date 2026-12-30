"""What the app asks of an agent that dcode's own server does not run."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Mapping
    from datetime import datetime

    from deepagents_code.event_bus import EventSource


class HostedError(RuntimeError):
    """A hosting service could not do what was asked.

    The text is shown to the person after the service's name, so it says what
    went wrong in words they can act on.
    """


@dataclass(frozen=True)
class HostedPullRequest:
    """A browser link and display details for a hosted thread's PR."""

    url: str
    number: str = ""
    repository: str = ""
    title: str = ""
    state: str = ""

    @property
    def label(self) -> str:
        """Identify the PR even if another repository uses the same number."""
        return f"{self.repository}{self.number}" or self.url


@dataclass(frozen=True)
class HostedThread:
    """Where a hosting service runs a thread, and with which model.

    The service decides these, and can change them between turns. A value it
    does not name is empty.
    """

    title: str = ""
    """What the service calls the thread."""

    title_pending: bool = False
    """Whether the service is still generating a title for the thread."""

    started: bool = True
    """Whether the service has the thread yet. One nothing was sent in has no
    name, and cannot be given one."""

    repository: str = ""
    """Repository the thread works in, as the service names it."""

    branch: str = ""
    """Branch of that repository the thread works on."""

    model: str = ""
    """Model running the thread, as `provider:model` when the provider is known."""

    effort: str = ""
    """Reasoning effort the model runs at."""

    context_window: int | None = None
    """How many tokens that model's context holds, when the service says."""

    cost_usd: float | None = None
    """What the thread has cost so far, when the service keeps count."""

    trace_url: str = ""
    """Where the service's trace of the thread can be read."""

    pull_request_url: str = ""
    """Where the latest pull request the thread opened can be read."""

    pull_request: str = ""
    """What to call that pull request, such as `#123`."""

    cost_estimated: bool = False
    """Whether the total still includes an estimate from the service."""

    resolved_model: str = ""
    """Model the service last picked for a thread on Auto, when known."""

    resolved_effort: str = ""
    """Reasoning effort the service picked for that model."""

    pull_requests: tuple[HostedPullRequest, ...] = ()
    """The thread's known PRs, newest first, including those from its workers."""

    @property
    def available_pull_requests(self) -> tuple[HostedPullRequest, ...]:
        """The available PRs, including a legacy single link."""
        if self.pull_requests or not self.pull_request_url:
            return self.pull_requests
        return (HostedPullRequest(self.pull_request_url, self.pull_request),)


@dataclass(frozen=True)
class HostedThreadEntry:
    """One of the person's threads in a hosting service, as a list shows it."""

    thread: str
    """The thread's ID, as the service knows it."""

    title: str
    """What the service calls the thread."""

    repository: str = ""
    """Repository the thread works in, when it has one."""

    branch: str = ""
    """Branch of that repository the thread works on, when the service says."""

    created: datetime | None = None
    """When the thread was started, when the service says."""

    updated: datetime | None = None
    """When the thread last changed, when the service says."""

    working: bool = False
    """Whether the agent is working in the thread right now."""


@dataclass(frozen=True)
class HostedModel:
    """A model a hosting service offers to run a thread with."""

    model: str
    """The model as the service names it, such as `provider:model`."""

    label: str
    """What the service calls the model."""

    efforts: tuple[str, ...] = ()
    """Reasoning efforts the model can run with, lowest first."""

    default_effort: str = ""
    """The effort the service suggests for the model."""

    context_window: int | None = None
    """How many tokens the model holds in its context, when the service says."""

    profile: Mapping[str, str | int | bool | None] = field(default_factory=dict)
    """What else the service says the model can do, by the names a model
    profile gives its fields, such as `image_inputs`. What the service leaves
    out is read from the profile its provider publishes, when one is known."""


@dataclass(frozen=True)
class HostedModelChoice:
    """The models a hosting service offers, and what the next message runs with."""

    models: tuple[HostedModel, ...]
    """The models a person can choose from."""

    model: str = ""
    """The model the next message runs with, as the service names it."""

    effort: str = ""
    """The reasoning effort the next message runs with."""

    supports_auto: bool = False
    """Whether the person can leave the choice to the service (Auto mode)."""

    auto: bool = False
    """Whether the thread is currently on Auto mode."""

    def running(self) -> HostedModel | None:
        """Find the offered model the next message runs with.

        Returns:
            The model, or `None` when the thread leaves the choice to the
                service or runs with one the service no longer offers.
        """
        return next((model for model in self.models if model.model == self.model), None)


class HostedAgent(ABC):
    """An agent hosted by a service other than dcode's own server, such as Robin.

    Much of the app assumes dcode's own server: local shell commands, model
    switching, thread management. A hosted agent has none of that, and the
    service hosting it has other clients. So it tells the app which inputs it
    cannot honor, and reports the turns those other clients start.
    """

    pending_connection: asyncio.Task[None] | None = None
    """Access check the app must wait for before using this agent.

    The launcher owns the task so it can handle failures outside the TUI.
    """

    @property
    @abstractmethod
    def label(self) -> str:
        """Name of the service hosting the agent, shown in the status bar."""

    @property
    def place(self) -> str:
        """Which of the service's deployments hosts the agent, such as its host.

        Shown at the top of the session, for a person who uses more than one.
        Empty when the service has only the one.
        """
        return ""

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

    @property
    def renames_threads(self) -> bool:
        """Whether a person can give the service's threads another name from here."""
        return False

    async def rename(self, thread_id: str, title: str) -> None:  # noqa: B027 - optional hook, so the default does nothing
        """Give a thread another name in the service.

        Only called when `renames_threads` says the service takes one. A
        `HostedError` says why the thread could not be renamed.

        Args:
            thread_id: A thread ID as the app knows it.
            title: The thread's new name.
        """

    async def run_shell(self, thread_id: str, command: str) -> tuple[str, int | None]:  # noqa: PLR6301 - subclasses run it where their agent works
        """Run a shell command where the agent works, not on this machine.

        Only called for a command `unavailable_reason` let through in shell
        mode, so a service that runs none refuses there. Cancelling the call
        stops the command. A service that runs one returns what it printed, as
        plain text safe to show, and its exit status when it has one.

        Args:
            thread_id: A thread ID as the app knows it.
            command: The command, as typed after `!`.

        Raises:
            HostedError: The command could not be run. Says why, after the
                service's name.
        """
        del thread_id, command
        msg = "runs no shell commands."
        raise HostedError(msg)

    async def model_choice(self, thread_id: str) -> HostedModelChoice | None:  # noqa: PLR6301 - subclasses ask their service
        """Ask the service which models a person can run a thread with.

        A `HostedError` says why the service could not say.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The models on offer and the one in effect, or `None` when the
                service picks the model itself.
        """
        del thread_id
        return None

    def choose_model(self, model: str, effort: str) -> None:  # noqa: B027 - optional hook, so the default does nothing
        """Run the thread's next message with another model or effort.

        Only called with a model and an effort `model_choice` offered, or
        empty strings when `model_choice` offers Auto mode.

        Args:
            model: The model, as the service names it, or `""` for Auto mode.
            effort: The reasoning effort, or `""` for Auto mode.
        """

    def next_turn_shows(self, event: str | None) -> str | None:  # noqa: ARG002, PLR6301 - optional hook, so the default takes no notice
        """Take note of what the turn about to start is for.

        The app calls this as a message leaves its queue for a turn, which is
        the way every prompt from `external_events` takes. Such a prompt comes
        back with the `correlation_id` it was announced with: the service
        already has that message, so the turn shows it and sends nothing.
        Anything else was typed here and is sent, whatever its words.

        A turn the app starts by itself (a skill, the next step of a goal, a
        prompt given on the command line) comes with no call. None of those is
        for an external event, so a note is for the next turn alone: an agent
        drops it once a turn starts, and reads nothing into a turn that came
        without one.

        Args:
            event: The `correlation_id` of the external event the turn is for,
                or `None` for a message a person typed here.

        Returns:
            Where the turn's prompt was sent from, in the agent's own words
                and not the service's, for the app to say above a prompt
                nobody typed here. `None` to say nothing.
        """
        return None

    def stop_asked(self) -> None:  # noqa: B027 - optional hook, so the default does nothing
        """Take note that the person asked for the turn in progress to stop.

        The app calls this for Esc and Ctrl+C, before it cancels the turn. A
        turn also ends cancelled when the app closes, fails, or clears its own
        work, and that is not a request to stop work the service is doing: the
        thread's other clients still show it.
        """

    detached: bool = False
    """Whether the app is closing and leaving the service's work running."""

    def detach(self) -> None:
        """Stop treating the end of a turn as a request to stop the service.

        The app calls this when it is closing. Closing cancels the turn in
        progress the same way Esc does, but work the service is doing belongs
        to the thread, which its other clients still show. Only a person asking
        for it to stop should stop it.
        """
        self.detached = True

    def service_thread(self, thread_id: str | None) -> str | None:  # noqa: PLR6301 - subclasses answer from the threads they created
        """Look up the service's own ID for one of the app's threads.

        A service that issues the ID when the first message arrives knows a
        thread the app started by a different ID than the app does.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The thread's ID as the service knows it, or `None` while the service
                has no such thread yet.
        """
        return thread_id

    def open_thread(self, thread: str) -> str:  # noqa: PLR6301 - subclasses answer from the threads they know
        """Get ready for the app to show another of the service's threads.

        The app changes threads in place: it resumes the thread like one of
        its own, then says which thread it shows (`thread_shown`). Until then
        the thread now shown is still the open one, so a thread that cannot
        be opened leaves the session where it was.

        Args:
            thread: A thread ID as the service knows it.

        Returns:
            The ID the app resumes the thread under.
        """
        return thread

    def thread_shown(self, thread_id: str) -> None:  # noqa: B027 - optional hook, so the default does nothing
        """Take note of the thread the app shows, after it opened or started one.

        Args:
            thread_id: The thread now shown, as the app knows it.
        """

    async def recent_threads(self, thread_id: str) -> list[HostedThreadEntry]:  # noqa: PLR6301 - subclasses ask their service
        """List the person's latest threads in the service, newest first.

        A `HostedError` says why the service could not list them.

        Args:
            thread_id: The open thread's ID as the app knows it, so it is
                listed even when the service would leave it out.

        Returns:
            The threads the service lists. Empty when it lists none, or has no
                list to offer.
        """
        del thread_id
        return []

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
