"""Let dcode's own app drive a thread that runs in Robin."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.util import find_spec
from math import isfinite
from operator import itemgetter
from time import monotonic
from typing import TYPE_CHECKING, Any, cast, override
from uuid import UUID, uuid4

import httpx

from deepagents_code._constants import USER_PROMPT_METADATA_KEY
from deepagents_code.client.hosted_agent import (
    HostedAgent,
    HostedModel,
    HostedModelChoice,
    HostedPullRequest,
    HostedThread,
    HostedThreadEntry,
)
from deepagents_code.client.remote_client import (
    _convert_message_data,
    _require_thread_id,
)
from deepagents_code.client.robin import (
    RobinError,
    SignInLostError,
    _https_url,
    message_text,
    person_text,
)
from deepagents_code.event_bus import ExternalEvent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from langgraph.types import CheckpointMetadata
    from langgraph_sdk.schema import Command, Config, StreamMode, StreamPart

    from deepagents_code.client.robin import RobinClient

logger = logging.getLogger(__name__)

_LOCAL_COMMANDS = frozenset(
    {
        "/about",
        "/auto-update",
        "/changelog",
        "/clear",
        "/copy",
        "/cost",
        "/docs",
        "/editor",
        "/effort",
        "/feedback",
        "/help",
        "/line-numbers",
        "/local",
        "/model",
        "/notifications",
        "/open",
        "/prompts",
        "/q",
        "/quit",
        "/rename",
        "/resume",
        "/robin",
        "/scrollbar",
        "/theme",
        "/threads",
        "/timestamps",
        "/tokens",
        "/trace",
        "/update",
        "/version",
        "/vim",
    }
)
"""Slash commands that work in a Robin thread.

Most only touch this terminal. `/clear`, `/rename` and `/threads` are answered
from Robin's own threads instead of the ones saved on this machine, and
`/model` and `/effort` choose among the models Robin offers. `/cost` and
`/tokens` say what Robin counted. Every other
command reaches for dcode's own server, a local model, or files on this
machine, none of which a Robin thread has. Listing what is allowed, not what
is refused, keeps a command added later refused until someone decides.
"""

_ACTIVE = ("pending", "running")

_CONTEXT_TOKENS = "_context_tokens"
"""Where the app reads a thread's context size in its saved state."""

_MODES: list[StreamMode] = ["messages-tuple", "updates"]
"""What a run streams: Robin's words and tool calls. Every client can join these."""

_STARTED_BY = "dcode_client"
"""Run metadata key that names the dcode session a run was started from."""

_FROM_ITS_START = "-1"
"""Event ID that makes Robin replay a run's stream from its first event."""

_RECENT = 10
"""How many of a thread's latest runs are checked for ones started elsewhere."""

_RETRY_FIRST = 1.0
_RETRY_LONGEST = 30.0

_STOP_WAIT = 15.0
"""Seconds a new message waits for a stop of the turn before it to reach Robin."""

_QUESTION_WAIT = 15.0
"""Seconds Robin has to answer a question asked through the SDK's client.

That client waits minutes between a run's events, and would wait as long for
a list of runs or a thread's state from a deployment that stopped answering.
"""

_ANSWER_WAIT = 30.0
"""Seconds to keep waiting for Robin to answer a message the person took back.

Esc can come before Robin has said which run the message started. The request
is then left to finish, so that run can be named and stopped.
"""

_SETTLED = 5.0
"""Seconds a watch of a thread has to last to count as having worked.

One that ends sooner, even without an error, is retried more and more slowly,
so a deployment that keeps closing the stream is not asked again every second.
"""

_SIGNED_OUT = 401
"""The status Robin answers with when it does not know who is asking."""

_REFUSED = 403
"""The status Robin answers with when it knows who is asking and says no."""

_UNREADABLE = (ValueError, TypeError, KeyError)
"""What reading an answer fails with when it is not what Robin was asked for.

A proxy's sign-in page in place of JSON, say, or JSON in another shape.
"""

_GONE = 404
"""The status Robin answers with for a thread it does not have."""

_SERVER_FAILED = 500
"""The first status of a failure on Robin's side, after it took the request."""

_ASKED_ELSEWHERE = "(Robin was started from outside this terminal)"
"""Shown as the request of a run that carries no message from a person."""

_STARTED_FROM = {
    "slack": "(Robin was started from Slack)",
    "github": "(Robin was started by something that happened on GitHub)",
    "linear": "(Robin was started from Linear)",
    "dashboard": "(Robin was started from its web app)",
    "schedule": "(Robin was started by a schedule)",
}
"""The same, for a run whose metadata says what started it.

Robin records that as the run's `origin`. Other origins, and the one it falls
back to when it cannot tell, keep the general wording.
"""

_DASHBOARD_STARTED_FROM = {
    "desktop": "(Robin was started from its desktop app)",
    "web": "(Robin was started from its web app)",
}
"""More specific wording for `origin == "dashboard"`, keyed by `dashboard_client`."""

_SENT_FROM = {
    "slack": "Sent from Slack",
    "github": "Sent from GitHub",
    "linear": "Sent from Linear",
    "dashboard": "Sent from Robin's web app",
}
"""What to say above a person's message that arrived from another client."""

_DASHBOARD_SENT_FROM = {
    "desktop": "Sent from Robin's desktop app",
    "web": "Sent from Robin's web app",
}
"""More specific wording for `origin == "dashboard"`, keyed by `dashboard_client`."""

_SENT_FROM_A_TERMINAL = "Sent from another terminal"
"""The same, for a message typed into another dcode session."""

_DESKTOP_APP = "com.langchain.openswe"
"""Bundle identifier the Robin desktop app is installed under on macOS."""


@dataclass(frozen=True, slots=True)
class RobinWebAction:
    """A transcript notice about an action that must be taken outside dcode."""

    text: str
    thread_url: str | None
    links: tuple[tuple[str, str], ...] = ()
    paused: bool = False


class _WebInterruptError(RobinError):
    """An interrupt that must be handled outside dcode."""

    def __init__(self, value: object) -> None:
        wanted = value.get("credentials") if isinstance(value, dict) else None
        accounts = tuple(
            (name, link)
            for name, link in map(
                _connection, wanted if isinstance(wanted, list) else []
            )
            if name
        )
        names = ", ".join(name for name, _ in accounts)
        text = (
            f"Robin is waiting for you to connect: {names}."
            if names
            else "Robin is waiting for input on the web."
        )
        super().__init__(text)
        self.links = tuple((f"Connect {name}", link) for name, link in accounts if link)


@dataclass(frozen=True)
class _Elsewhere:
    """A run another client started in the thread, such as the web app or Slack."""

    thread: str
    run: str
    asked: str
    """What the person asked, as the app shows it for the turn."""

    under_way: bool = False
    """Whether the run was already going when the thread was opened.

    The thread's saved state can then hold part of what the run said, which
    the app shows as history before the run is replayed.
    """

    sent_from: str = ""
    """Where a person sent `asked` from, when Robin says and they sent any."""

    worker_messages: tuple[dict[str, Any], ...] = ()
    """Worker results included in the run input, before any streamed output."""


@dataclass
class _Runs:
    """What this session has made of the runs of the thread it shows."""

    accounted: set[str] = field(default_factory=set)
    """Runs already sorted: started here, left to history, or kept to replay."""

    listed: bool = False
    """Whether the thread's runs were read once. What turns up after is new."""

    elsewhere: deque[_Elsewhere] = field(default_factory=deque)
    """Runs started elsewhere that the app has yet to replay."""

    unannounced: deque[_Elsewhere] = field(default_factory=deque)
    """The ones among them the app has not been handed a prompt for."""

    in_history: dict[str, frozenset[str]] = field(default_factory=dict)
    """What the app loaded as history of each run found going, by run."""


@dataclass(frozen=True)
class _Unanswered:
    """A message sent to Robin whose turn ended before Robin answered."""

    thread: str
    reading: asyncio.Task[None]
    """The request, still going."""

    parts: asyncio.Queue[StreamPart | Exception | None]
    """What the request has answered so far: nothing yet, when this is made."""


_TITLE_SEED_LENGTH = 80
"""Prefix length Robin uses as a new thread's temporary seed title."""


class RobinAgent(HostedAgent):
    """The agent dcode's app talks to, backed by a thread in a Robin deployment.

    Robin serves the LangGraph run protocol but none of dcode's own server
    routes, and it keeps its own thread state. So this is not a `RemoteAgent`:
    the app then leaves its server-only features off, and this class answers
    only what a Robin thread can honor.

    dcode names a new thread before anything is sent; Robin names it when it is
    created. A new thread is created in Robin with the first message, and the
    two IDs are paired here.

    A Robin thread is also driven from the web app and Slack. Runs started
    there reach the app as external prompts (`external_events`), and the turn
    the app then starts for one joins that run instead of sending anything.
    """

    def __init__(
        self,
        client: RobinClient,
        *,
        thread: str | None = None,
        repo: str | None = None,
        leave_arguments: tuple[str, ...] = (),
    ) -> None:
        """Pair dcode's app with a Robin deployment.

        Args:
            client: Signed-in client for the deployment's dashboard API.
            thread: Existing Robin thread the app resumes under the same ID.
            repo: GitHub repository, in `owner/repo` form, for new threads.
            leave_arguments: dcode arguments that reopen the session the person
                came from, when they came from one on this machine.
        """
        self._client = client
        self._repo = repo
        self._leave_arguments = leave_arguments
        self._working_in: str | None = None
        """Repository Robin last said the open thread works in."""
        self._threads: dict[str, str] = {thread: thread} if thread else {}
        self._title_seeds: dict[str, str] = {}
        """Opening prompt prefix sent when creating each thread, cleared once titled."""
        self._followed = thread
        self._opened = asyncio.Event()
        if thread:
            self._opened.set()
        self._moved = asyncio.Event()
        """Set when the app shows another thread, for the following to move on."""
        self._session = uuid4().hex
        """Marks the runs started here since the thread now shown was opened."""
        self._visits: set[str] = set()
        """The marks of this session's earlier visits to a thread."""
        self._runs = _Runs()
        self._opening: tuple[str, _Runs] | None = None
        """A thread the app is about to show, and what was made of its runs."""
        self._accounting = asyncio.Lock()
        self._chosen: tuple[str, str] | None = None
        self._listed_with: tuple[str, str, str, bool] | None = None
        """The thread last described, its model and effort, and Auto state."""
        self._follows = False
        self._answered_at: float | None = None
        """When the watch of the thread now under way last had Robin's answer."""
        self._stop_asked = False
        self._in_turn = False
        self.detached = False
        self._replays: str | None = None
        self._unanswered: _Unanswered | None = None
        self._late_stops: set[asyncio.Task[None]] = set()
        self._stops: set[asyncio.Task[None]] = set()
        """Requests under way that tell Robin to stop what it is doing."""
        self._stopping: asyncio.Task[None] | None = None
        """One of them, begun before the app asked and not handed to it yet."""
        self._turn_thread: str | None = None
        """The app's thread ID of the turn in progress, or of the last one."""

    @override
    def service_thread(self, thread_id: str | None) -> str | None:
        """Look up the Robin thread behind one of the app's thread IDs.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The Robin thread ID, or `None` before the first message creates it.
        """
        return self._threads.get(thread_id) if thread_id else None

    @property
    @override
    def label(self) -> str:
        """Name shown in the status bar in place of this machine's details."""
        return "Robin"

    @property
    @override
    def place(self) -> str:
        """Host of the Robin deployment, which tells one deployment from another."""
        return self._client.host

    @property
    @override
    def leave_arguments(self) -> tuple[str, ...]:
        """Arguments for dcode that reopen the session the person came here from."""
        return self._leave_arguments

    @property
    @override
    def desktop_app(self) -> str:
        """Bundle identifier of the Robin desktop app for macOS."""
        return _DESKTOP_APP

    @override
    def stop_asked(self) -> None:
        """Stop Robin's run when the turn in progress is cancelled."""
        # Asked with no turn under way, there is nothing of this terminal's to
        # stop, and the request must not wait for a turn nobody asked to stop.
        if self._in_turn:
            self._stop_asked = True
        elif self._stop_asked and self._stopping is None and self._turn_thread:
            # Asked again while the app is still clearing up after the first.
            # The app cancels that clearing up along with the turn, and may
            # never get as far as `acancel_active_runs`, so Robin is told now.
            self._stopping = self._begin_stop(self._turn_thread)

    @override
    def detach(self) -> None:
        """Leave Robin working when the app closes on a turn in progress."""
        self.detached = True

    @override
    def open_thread(self, thread: str) -> str:
        """Get ready for the app to show another thread of this deployment.

        The app resumes a Robin thread under Robin's own ID. Nothing changes
        for the thread now shown until the app says it has moved
        (`thread_shown`), so a thread that cannot be opened leaves this one as
        it was.

        Args:
            thread: A Robin thread ID.

        Returns:
            The ID the app resumes the thread under.
        """
        self._threads[thread] = thread
        self._opening = (thread, _Runs())
        return thread

    @override
    def thread_shown(self, thread_id: str) -> None:
        """Follow the thread the app shows now, and let go of the one it left.

        What Robin is doing in the thread left carries on there. Coming back
        to it finds that work like any other started outside this session.

        Args:
            thread_id: The thread now shown, as the app knows it. One with no
                Robin thread behind it yet is new.
        """
        thread = self._threads.get(thread_id)
        opening, self._opening = self._opening, None
        if thread is not None and thread == self._followed:
            return
        if thread is None and self._working_in is not None:
            # A new thread starts where the one being left works.
            self._repo = self._working_in
        ready = opening is not None and opening[0] == thread
        self._runs = opening[1] if opening is not None and ready else _Runs()
        self._visits.add(self._session)
        self._session = uuid4().hex
        self._chosen = None
        self._working_in = None
        self._replays = None
        self._followed = thread
        if thread is None:
            self._opened.clear()
        else:
            self._opened.set()
        self._moved.set()

    def _runs_of(self, thread: str) -> _Runs:
        """Find what was made of a thread's runs.

        Args:
            thread: A Robin thread: the one shown, or one about to be.

        Returns:
            The runs of the thread about to be shown, kept apart until the app
                shows it, or of the one shown now.
        """
        if self._opening is not None and self._opening[0] == thread:
            return self._opening[1]
        return self._runs

    @override
    async def recent_threads(self, thread_id: str) -> list[HostedThreadEntry]:
        """List the person's latest Robin threads, newest first.

        A `RobinError` says Robin could not be reached, or did not answer with
        a list.

        Args:
            thread_id: The open thread's ID as the app knows it.

        Returns:
            The threads Robin's own app would list for the person.
        """
        current = self.service_thread(thread_id)
        # A list names each thread once: a second entry could not be told from
        # the first.
        listed: dict[str, HostedThreadEntry] = {}
        for summary in await self._client.threads():
            entry = _entry(summary, current=current)
            if entry is not None:
                listed.setdefault(entry.thread, entry)
        if current is not None and current not in listed:
            # Robin lists what its own app would, which may leave out the
            # thread that is open here: one from Slack, or one since resolved.
            # A list without the thread on screen would read as if it were
            # gone, so that one is asked for by itself.
            entry = _entry(await self._client.thread_summary(current), current=current)
            if entry is not None:
                listed[entry.thread] = entry
                return sorted(listed.values(), key=_latest_first)
        return list(listed.values())

    @property
    @override
    def renames_threads(self) -> bool:
        """Robin takes a new title for a thread from any of its clients."""
        return True

    @override
    async def rename(self, thread_id: str, title: str) -> None:
        """Give a thread another title in Robin.

        Args:
            thread_id: A thread ID as the app knows it.
            title: The thread's new title.

        Raises:
            RobinError: Robin does not have the thread yet, or did not take
                the title.
        """
        thread = self.service_thread(thread_id)
        if thread is None:
            msg = "does not have this thread yet. Send a message first."
            raise RobinError(msg)
        await self._client.rename_thread(thread, title)
        self._title_seeds.pop(thread, None)

    @override
    async def run_shell(self, thread_id: str, command: str) -> tuple[str, int | None]:
        """Run a shell command in the sandbox Robin works in for a thread.

        Each command gets a shell of its own in the thread's checkout, as a
        command run on this machine does. Robin's model is not told of it.

        Args:
            thread_id: A thread ID as the app knows it.
            command: The command, as typed after `!`.

        Returns:
            What the command printed and its exit status.

        Raises:
            RobinError: Robin does not have the thread yet, has no sandbox
                ready for it, or its terminal failed.
        """
        thread = self.service_thread(thread_id)
        if thread is None:
            msg = "has no sandbox for this thread yet. Send a message first."
            raise RobinError(msg)
        from deepagents_code.client import robin_terminal

        terminal = robin_terminal.terminal_from(await self._client.terminal(thread))
        return await robin_terminal.run(terminal, command, origin=self._client.origin)

    @override
    async def model_choice(self, thread_id: str) -> HostedModelChoice | None:
        """Ask Robin which models a person can run a thread with.

        Robin is not asked again for what it said in the last few minutes, so
        the models can be looked through again without a wait.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The models the deployment offers and what the next message runs
                with, or `None` when the deployment picks the model itself.
                A thread left on the deployment's default has no model named:
                Robin then picks one for each message.
        """
        thread = self.service_thread(thread_id)
        # What Robin lists for the thread is only needed when nothing was
        # chosen here. A thread's model changes with a message, and the thread
        # is described after every turn, so the last description says it.
        # Without one for this thread, Robin is asked alongside the models,
        # not after them.
        listed = self._listed_with
        running = listed[1:] if listed is not None and listed[0] == thread else None
        reading = (
            asyncio.ensure_future(self._client.thread_summary(thread))
            if thread and self._chosen is None and running is None
            else None
        )
        try:
            options = await self._client.options()
        except BaseException:
            if reading is not None:
                reading.cancel()
            raise
        if reading is not None:
            summary = await reading
            running = _summary_selection(summary)
        offered = options.get("models")
        # A list names each model once: a second entry could not be told from
        # the first, here or in what is sent to Robin.
        named: dict[str, HostedModel] = {}
        for model in map(_offered, offered if isinstance(offered, list) else []):
            if model is not None:
                named.setdefault(model.model, model)
        models = tuple(named.values())
        if options.get("model_selection_enabled") is not True or not models:
            return None
        if self._chosen is not None:
            return HostedModelChoice(
                models, *self._chosen, supports_auto=True, auto=not self._chosen[0]
            )
        model, effort, auto = running if running is not None else ("", "", True)
        choice = HostedModelChoice(models, model, effort, supports_auto=True, auto=auto)
        if choice.running():
            return choice
        return HostedModelChoice(models, supports_auto=True, auto=auto)

    @override
    def choose_model(self, model: str, effort: str) -> None:
        """Run the thread's next message with another model or effort, or Auto.

        Robin takes the choice with a message, as its own app sends it, and
        keeps it for the thread from then on. Empty strings select Auto mode.

        Args:
            model: The model, as Robin names it, or `""` for Auto mode.
            effort: The reasoning effort, or `""` for Auto mode.
        """
        self._chosen = (model, effort)

    @override
    async def thread_url(self, thread_id: str) -> str | None:
        """Find the page that shows a thread in Robin's web app.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            The page's URL, or `None` before the first message creates the
                thread in Robin.
        """
        thread = self.service_thread(thread_id)
        return await self._client.thread_url(thread) if thread else None

    @override
    async def describe(self, thread_id: str) -> HostedThread | None:
        """Ask Robin where a thread runs and with which model.

        Args:
            thread_id: A thread ID as the app knows it.

        Returns:
            What Robin lists for the thread. Before the first message creates
                it, only what the person already chose for it: a repository, a
                model. `None` when Robin could not be reached.
        """
        thread = self.service_thread(thread_id)
        shown = thread == self._followed
        # A model chosen here is what the next message runs with, whatever
        # Robin still lists for the thread.
        chosen = self._chosen if shown else None
        if thread is None:
            # Nothing exists in Robin yet, but the person already chose where
            # the thread will work, and should see that before sending. New
            # Robin threads start on Auto until an explicit model is chosen.
            # With nothing chosen this is still an answer, and not Robin being
            # out of reach: the thread has no pull request, which is what a
            # first turn that opens one is told apart by.
            model, effort = (
                _chosen_display(chosen) if chosen is not None else ("Auto", "")
            )
            return HostedThread(
                repository=self._repo or "", model=model, effort=effort, started=False
            )
        # The catalog is deployment-wide. Only the lookup within it needs the
        # thread's model, so start both requests together on a cold cache.
        async with asyncio.TaskGroup() as group:
            catalog = group.create_task(self._model_windows())
            summary = await self._client.thread_summary(thread)
            window_model = chosen[0] if chosen is not None else _named(summary, "model")
            if not summary or not window_model:
                catalog.cancel()
        if not summary:
            return None
        self._listed_with = (thread, *_summary_selection(summary))
        opened = summary.get("pr")
        pull_request: dict[str, object] = (
            {str(field): value for field, value in opened.items()}
            if isinstance(opened, dict)
            else {}
        )
        number = pull_request.get("number")
        if shown:
            self._working_in = _named(summary, "repoFullName") or None
        model, effort = (
            _chosen_display(chosen) if chosen is not None else _summary_display(summary)
        )
        resolved_model = (
            window_model
            if chosen is None
            and summary.get("modelSelection") == "auto"
            and window_model not in {"Default", "Auto"}
            else ""
        )
        windows = catalog.result() if window_model else {}
        # Robin names a thread's model with or without its provider.
        bare = window_model.partition(":")[2] or window_model
        cost, estimated = _spent(summary)
        title = _named(summary, "title")
        return HostedThread(
            title=title,
            title_pending=self._title_pending(thread, summary, title),
            repository=_named(summary, "repoFullName"),
            branch=_named(summary, "branch"),
            model=model,
            effort=effort,
            resolved_model=resolved_model,
            resolved_effort=_named(summary, "effort") if resolved_model else "",
            context_window=windows.get(window_model) or windows.get(bare),
            cost_usd=cost,
            cost_estimated=estimated,
            trace_url=_link(summary, "traceUrl"),
            pull_request_url=_link(pull_request, "url"),
            # `bool` is an `int`, and no pull request is numbered `True`.
            pull_request=f"#{number}" if type(number) is int else "",
            pull_requests=_thread_pull_requests(summary),
        )

    def _title_pending(
        self, thread: str, summary: dict[str, object], title: str
    ) -> bool:
        """Return whether Robin is still generating a title for `thread`."""
        reported = summary.get("titlePending")
        seed = self._title_seeds.get(thread)
        if isinstance(reported, bool):
            pending = reported
        else:
            pending = seed is not None and (not title or title == seed)
        if seed is not None and not pending:
            self._title_seeds.pop(thread, None)
        return pending

    async def _model_windows(self) -> dict[str, int]:
        """Return context sizes, or none if the meter can only show a token count."""
        try:
            options = await self._client.options()
        except RobinError:
            return {}
        return _windows(options.get("models"))

    @override
    def unavailable_reason(self, value: str, mode: str) -> str | None:
        """Explain why an input cannot be honored in a Robin thread.

        Args:
            value: What was typed.
            mode: The chat input's mode for it.

        Returns:
            A sentence to show the person, or `None` when the input is fine.
        """
        if mode in {"shell", "shell_incognito"}:
            # These run in Robin's sandbox. What its terminal would not take
            # is turned down here, before anything is asked of Robin.
            from deepagents_code.client import robin_terminal

            if find_spec("websockets") is None:
                return f"Robin {robin_terminal.needs_extra()}"
            prefix = "!!" if mode == "shell_incognito" else "!"
            return robin_terminal.takes(value.removeprefix(prefix))
        words = value.strip().lower().split()
        if mode != "command" or not words or words[0] in _LOCAL_COMMANDS:
            return None
        return f"{words[0]} is not available in a Robin thread."

    @override
    def external_events(self) -> _TurnsElsewhere:
        """Offer the runs other clients start in the thread to the app.

        Returns:
            An event source the app drives for as long as it is open. Each run
                started elsewhere arrives as a prompt holding what was asked.
        """
        self._follows = True
        return _TurnsElsewhere(self)

    async def astream(
        self,
        input: dict | Any,  # noqa: A002, ANN401 - matches the agent surface the app calls
        *,
        stream_mode: list[str] | None = None,
        subgraphs: bool = False,
        config: Mapping[str, Any] | None = None,
        context: Any | None = None,  # noqa: ANN401 - matches the agent surface the app calls
    ) -> AsyncIterator[tuple[tuple[str, ...], str, Any]]:
        """Run a turn in Robin, yielding events in the shape the app renders.

        A turn the app starts for a run begun elsewhere replays that run from
        its first event and sends nothing: Robin already has the message.

        Args:
            input: The app's turn input: a message, or the person's answer to
                what Robin stopped the run before to ask.
            stream_mode: Stream modes the app asks for. Robin's run streams
                messages and updates whatever is asked, so any client can join.
            subgraphs: Whether to stream subagent events.
            config: Config naming the app's thread in `configurable.thread_id`.
            context: dcode's run context. It describes this machine (working
                directory, approval mode), so none of it is sent to Robin.

        Yields:
            3-tuples of `(namespace, stream_mode, data)`.

        Raises:
            RobinError: Robin could not be reached, turned the request down,
                or the run failed. Says what became of a message typed here.
        """
        del context, stream_mode
        local = _require_thread_id(config)
        # A stop still on its way to Robin is for the turn before this one. It
        # stops whatever it finds running, so this turn's message waits for it.
        if self._stops:
            await asyncio.wait(set(self._stops), timeout=_STOP_WAIT)
        # Nobody has asked for this turn to stop yet.
        self._stop_asked = False
        self._stopping = None
        self._turn_thread = local
        self._in_turn = True
        if (stale := self._let_go()) is not None:
            stale.reading.cancel()
        replays = self._replays
        elsewhere = self._claim(input)
        if replays is not None and replays not in self._runs.accounted:
            # The app's turn is for a run of a thread it has since left. There
            # is nothing of it to show here, and nobody typed its words here,
            # so nothing is sent either.
            self._in_turn = False
            return
        in_history: frozenset[str] = frozenset()
        workflow_notices: set[str] = set()
        chosen = None
        # Until Robin answers, nobody can tell whether a message typed here
        # reached it.
        sent = None if elsewhere is None else True
        events = None
        try:
            if elsewhere is None:
                # An answer carries on a run Robin already has, so a model
                # chosen meanwhile waits for the next message.
                chosen = self._chosen if _answer(input) is None else None
                events = self._answered(
                    local,
                    await self._send(local, input, subgraphs=subgraphs, chosen=chosen),
                )
            else:
                in_history = self._runs.in_history.pop(elsewhere.run, in_history)
                for message in elsewhere.worker_messages:
                    if (
                        isinstance(ident := message.get("id"), str)
                        and ident in in_history
                    ):
                        continue
                    if (said := _convert_message_data(message)) is not None:
                        yield (), "messages", (said, {})
                events = self._client.sdk.runs.join_stream(
                    elsewhere.thread,
                    elsewhere.run,
                    stream_mode=_MODES,
                    last_event_id=_FROM_ITS_START,
                )
            async for part in events:
                sent = True
                if chosen is not None:
                    # Robin took the message, and with it the model: the thread
                    # keeps that from now on, so it is not sent again.
                    if self._chosen == chosen:
                        self._chosen = None
                    thread = self.service_thread(local)
                    if thread is not None:
                        # Nor is Robin asked what the thread runs with now.
                        self._listed_with = (thread, *chosen, not chosen[0])
                    chosen = None
                if in_history and _message_id(part) in in_history:
                    # The app loaded this message with the thread's history.
                    continue
                event = self._event(part, subgraphs=subgraphs)
                if event is not None:
                    yield event
                    url = _workflow_approval(event)
                    if url and url not in workflow_notices:
                        workflow_notices.add(url)
                        yield (
                            (),
                            "custom",
                            RobinWebAction(
                                "Push paused for workflow approval.",
                                url,
                            ),
                        )
        except _WebInterruptError as exc:
            yield (
                (),
                "custom",
                RobinWebAction(
                    str(exc), await self.thread_url(local), exc.links, paused=True
                ),
            )
        except httpx.HTTPError as exc:
            raise RobinError(_trouble(exc, sent=sent)) from exc
        finally:
            self._in_turn = False
            # A replay can stop at `yield` with the SDK stream still open.
            # Close it before asyncio finalizes the HTTPX response separately.
            if isinstance(events, AsyncGenerator):
                await events.aclose()

    async def _send(
        self,
        local: str,
        input: object,  # noqa: A002 - mirrors `astream`
        *,
        subgraphs: bool,
        chosen: tuple[str, str] | None = None,
    ) -> AsyncIterator[StreamPart]:
        """Start a run with what the person typed, creating the thread if needed.

        Args:
            local: The app's thread ID.
            input: The app's turn input.
            subgraphs: Whether to stream subagent events.
            chosen: The model and effort the person chose for the thread since
                the last message, if they chose one.

        Returns:
            The run's event stream.

        Raises:
            RobinError: Robin could not create the thread.
        """
        thread = self._threads.get(local)
        answer = _answer(input)
        if answer is not None:
            return self._answering(thread, answer, subgraphs=subgraphs)
        turn = _turn(input)
        if thread is None:
            prompt = _title(input)
            try:
                thread = await self._client.create_thread(prompt, self._repo)
            except httpx.HTTPError as exc:
                # No thread, so nowhere the message could have gone.
                raise RobinError(_trouble(exc, sent=False, new=True)) from exc
            except RobinError as exc:
                msg = f"{exc} Your message was not sent."
                raise RobinError(msg) from exc
            self._threads[local] = thread
            if seed := _plain(prompt[:_TITLE_SEED_LENGTH]):
                self._title_seeds[thread] = seed
            if self._followed is None:
                self._followed = thread
                self._opened.set()
        return self._client.sdk.runs.stream(
            thread,
            "agent",
            input=turn,
            config=_running_with(chosen),
            metadata={_STARTED_BY: self._session},
            stream_mode=_MODES,
            stream_subgraphs=subgraphs,
            # The thread is shared with the web app and Slack, so a run must
            # outlive this terminal's connection. Esc still stops it, through
            # `acancel_active_runs`.
            on_disconnect="continue",
        )

    def _answering(
        self, thread: str | None, answer: dict[str, Any], *, subgraphs: bool
    ) -> AsyncIterator[StreamPart]:
        """Carry on a run Robin stopped to ask about, with the person's answer.

        Args:
            thread: The Robin thread the stopped run is in.
            answer: The answer to each thing asked, as Robin's graph resumes
                with it.
            subgraphs: Whether to stream subagent events.

        Returns:
            The event stream of the run that carries on.

        Raises:
            RobinError: The app's thread has no thread in Robin, so nothing
                there is waiting for an answer.
        """
        if thread is None:
            msg = "Nothing in Robin is waiting for this answer."
            raise RobinError(msg)
        return self._client.sdk.runs.stream(
            thread,
            "agent",
            command=cast("Command", answer),
            metadata={_STARTED_BY: self._session},
            stream_mode=_MODES,
            stream_subgraphs=subgraphs,
            on_disconnect="continue",
        )

    async def _answered(
        self, local: str, events: AsyncIterator[StreamPart]
    ) -> AsyncIterator[StreamPart]:
        """Yield a run's events, keeping hold of a request the turn gives up on.

        The request that starts a run is only answered once Robin has the run
        going. A turn cancelled before that would drop the request and, with
        it, the only way to learn which run it started: Robin can register the
        run a moment later and work on with nobody watching. So the request is
        read by a task of its own, which outlives a turn cancelled that early,
        and `acancel_active_runs` decides what to do with it.

        Args:
            local: The app's thread ID.
            events: The run's event stream, not yet started.

        Yields:
            The run's events.

        Raises:
            asyncio.CancelledError: The turn was cancelled. A request Robin
                has not answered yet is kept going first.
        """
        parts: asyncio.Queue[StreamPart | Exception | None] = asyncio.Queue()
        reading = asyncio.create_task(_read(events, parts))
        answered = False
        kept = False
        try:
            while True:
                part = await parts.get()
                answered = True
                if part is None:
                    return
                if isinstance(part, Exception):
                    raise part
                yield part
        except asyncio.CancelledError:
            thread = self._threads.get(local)
            if not answered and thread is not None:
                self._unanswered = _Unanswered(thread, reading, parts)
                kept = True
            raise
        finally:
            if not kept:
                reading.cancel()

    def _let_go(self) -> _Unanswered | None:
        """Stop holding a request for a turn that ended before Robin answered.

        Returns:
            The request, still going, for a caller that wants its answer. A
                caller that does not must cancel it.
        """
        unanswered, self._unanswered = self._unanswered, None
        return unanswered

    async def _stop_once_answered(self, unanswered: _Unanswered) -> None:
        """Stop the run a taken-back message started, once Robin names it.

        Args:
            unanswered: The request, still going.
        """
        runs = self._client.sdk.runs
        thread = unanswered.thread
        try:
            part = await asyncio.wait_for(unanswered.parts.get(), timeout=_ANSWER_WAIT)
            if part is None or isinstance(part, Exception):
                # The message never reached Robin, or its run is already over.
                return
            data: Any = part.data
            named = part.event == "metadata" and isinstance(data, dict)
            run = data.get("run_id") if named else None
            if isinstance(run, str):
                await runs.cancel(thread, run)
                return
            # Robin answered without naming the run, so it is found among the
            # ones this session started. A newer turn here would be one too.
            for status in _ACTIVE if not self._in_turn else ():
                for found in await runs.list(thread, status=status, limit=10):
                    metadata = found.get("metadata")
                    if isinstance(metadata, dict) and (
                        metadata.get(_STARTED_BY) == self._session
                    ):
                        await runs.cancel(thread, found["run_id"])
        except (httpx.HTTPError, TimeoutError, *_UNREADABLE) as exc:
            # Robin never answered, or the run ended before it could be stopped.
            logger.warning(
                "Could not stop what a message taken back started in %s: %s: %s",
                thread,
                type(exc).__name__,
                exc,
            )
        finally:
            unanswered.reading.cancel()

    def _event(
        self, part: StreamPart, *, subgraphs: bool
    ) -> tuple[tuple[str, ...], str, Any] | None:
        """Turn one of Robin's stream events into what the app renders.

        Args:
            part: An event of a run's stream.
            subgraphs: Whether the app asked for subagent events.

        Returns:
            The event as `(namespace, stream_mode, data)`, or `None` for one
                the transcript does not show.

        Raises:
            RobinError: The run failed, or Robin stopped to ask something this
                app has no way to answer.
        """
        mode, _, rest = part.event.partition("|")
        namespace = tuple(rest.split("|")) if rest else ()
        data: Any = part.data
        if mode == "metadata" and isinstance(data, dict):
            # A run this session started is never one to follow.
            if isinstance(run := data.get("run_id"), str):
                self._runs.accounted.add(run)
        elif mode == "error":
            raise RobinError(_failure(data))
        elif mode == "messages" and isinstance(data, list | tuple) and data:
            said = _said(data[0])
            if said is not None:
                metadata = data[1] if len(data) > 1 else None
                return (namespace, mode, (said, metadata or {}))
        elif mode == "updates" and isinstance(data, dict):
            if not (subgraphs or not namespace):
                return None
            if "__interrupt__" in data:
                # A subagent's stop is streamed under its own name and then
                # the main agent's. The app tells the two apart by their ID.
                data = {**data, "__interrupt__": _asks(data["__interrupt__"])}
            return (namespace, mode, data)
        return None

    @override
    def next_turn_shows(self, event: str | None) -> str | None:
        """Take note of which run started elsewhere the next turn replays.

        Args:
            event: The run a prompt from `external_events` was announced for,
                or `None` for a message a person typed here.

        Returns:
            Where the run's message was sent from, when a person sent one and
                Robin says where.
        """
        self._replays = event
        for elsewhere in self._runs.elsewhere:
            if elsewhere.run == event:
                return elsewhere.sent_from or None
        return None

    def _claim(self, input: object) -> _Elsewhere | None:  # noqa: A002 - mirrors `astream`
        """Match a turn the app starts to the run started elsewhere it is for.

        The app says which run a turn is for when it starts one from a prompt
        `external_events` handed it. The words alone do not say: the app can
        drop such a prompt before its turn (Esc takes a queued message back),
        and a person can later type the same words, which must reach Robin.

        Args:
            input: The app's turn input.

        Returns:
            The run to replay, or `None` for a message to send.
        """
        run, self._replays = self._replays, None
        if run is None:
            return None
        typed = _typed(input)
        waiting = self._runs.elsewhere
        for elsewhere in waiting:
            if elsewhere.run == run and elsewhere.asked == typed:
                waiting.remove(elsewhere)
                return elsewhere
        return None

    async def _account(self, thread: str, runs: _Runs) -> None:
        """Sort the thread's latest runs into ones to replay and ones already seen.

        The first time, what has finished is history the app loads from the
        thread's state. Only a run still going is replayed, so opening a thread
        while Robin works shows that work as it happens.

        Args:
            thread: The Robin thread.
            runs: What was made of the thread's runs so far.
        """
        history = not runs.listed
        async with self._accounting:
            # History and the live watcher can both ask for the first list.
            # Share it only if it arrived while we waited for the lock. A
            # reconnect still needs a fresh list to catch runs it missed.
            if history and runs.listed:
                return
            sdk = await self._client.ensure_sdk()
            latest = await _in_time(sdk.runs.list(thread, limit=_RECENT))
            for run in reversed(latest):
                finished = run.get("status") not in _ACTIVE
                self._note(
                    thread,
                    runs,
                    run,
                    replay=not (history and finished),
                    under_way=history,
                )
            runs.listed = True

    def _note(
        self,
        thread: str,
        runs: _Runs,
        run: Mapping[str, Any],
        *,
        replay: bool,
        under_way: bool = False,
    ) -> None:
        """Queue a run for replay unless it was seen or started from this session.

        Args:
            thread: The Robin thread the run is in.
            runs: What was made of the thread's runs so far.
            run: A run as Robin describes it.
            replay: Whether the run is one to show as a live turn.
            under_way: Whether the run was found going as the thread was opened.
        """
        run_id = run.get("run_id")
        if not isinstance(run_id, str) or run_id in runs.accounted:
            return
        runs.accounted.add(run_id)
        metadata = run.get("metadata")
        mark = metadata.get(_STARTED_BY) if isinstance(metadata, dict) else None
        if mark == self._session or not replay:
            return
        started_from, default_sent_from = _where_from(metadata)
        said = _asked(run)
        asked = said or started_from
        sent_from = ""
        if said:
            # Another dcode session reaches Robin the way its web app does, so
            # the session's own mark on the run is what tells the two apart.
            # A mark of this session's is on what was typed here before it
            # left the thread and came back, which needs no saying.
            if isinstance(mark, str):
                sent_from = "" if mark in self._visits else _SENT_FROM_A_TERMINAL
            else:
                sent_from = default_sent_from
        elsewhere = _Elsewhere(
            thread,
            run_id,
            asked,
            under_way=under_way,
            sent_from=sent_from,
            worker_messages=_starting_worker_messages(run),
        )
        runs.elsewhere.append(elsewhere)
        runs.unannounced.append(elsewhere)

    async def _follow(
        self, announce: Callable[[ExternalEvent], Awaitable[None]]
    ) -> None:
        """Hand the app each run another client starts, for as long as it is open.

        The thread followed is the one the app shows. When the app shows
        another, the following moves there with it.

        Args:
            announce: Receives a prompt for each run started elsewhere.
        """
        while True:
            await self._opened.wait()
            self._moved.clear()
            thread = self._followed
            if thread is None:
                return
            following = asyncio.create_task(
                self._follow_thread(thread, self._runs, announce)
            )
            moved = asyncio.create_task(self._moved.wait())
            try:
                await asyncio.wait(
                    {following, moved}, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                following.cancel()
                moved.cancel()
                await asyncio.gather(following, moved, return_exceptions=True)

    async def _follow_thread(
        self,
        thread: str,
        runs: _Runs,
        announce: Callable[[ExternalEvent], Awaitable[None]],
    ) -> None:
        """Hand the app each run another client starts in one thread.

        Robin's stream of a thread's runs says when one starts. The list of
        latest runs is read again on every connection, so a run that started
        while the stream was down is still found.

        Args:
            thread: The Robin thread.
            runs: What was made of the thread's runs so far.
            announce: Receives a prompt for each run started elsewhere.
        """
        wait = _RETRY_FIRST
        while True:
            self._answered_at = None
            quiet = False
            try:
                await self._watch(thread, runs, announce)
            except httpx.ReadTimeout:
                # Nothing ran for a while; the stream is simply opened again.
                quiet = True
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, the thread is still followed
                # Not only a lost connection: an answer in a shape nobody
                # expected must not end the following for the whole session.
                logger.warning(
                    "Lost the stream of Robin thread %s: %s: %s",
                    thread,
                    type(exc).__name__,
                    exc,
                )
            # A watch that lasted was working, however it ended. Slowing down
            # after each of those would leave a long session, with a dropped
            # connection now and then, taking half a minute to notice a run.
            # Counted from Robin's answer and not from the attempt: a request
            # that hangs before it fails has lasted too, and worked not at all.
            since = self._answered_at
            settled = quiet or (since is not None and monotonic() - since >= _SETTLED)
            wait = _RETRY_FIRST if settled else min(wait * 2, _RETRY_LONGEST)
            await asyncio.sleep(wait)

    async def _watch(
        self,
        thread: str,
        runs: _Runs,
        announce: Callable[[ExternalEvent], Awaitable[None]],
    ) -> None:
        """Catch up on the thread's runs, then announce new ones until the stream ends.

        Args:
            thread: The Robin thread.
            runs: What was made of the thread's runs so far.
            announce: Receives a prompt for each run started elsewhere.
        """
        await self._account(thread, runs)
        await self._announce(runs, announce)
        self._answered_at = monotonic()
        watched = await self._client.sdk.threads.join_stream(
            thread, stream_mode="lifecycle"
        )
        try:
            async for part in watched:
                await self._started(thread, runs, part)
                await self._announce(runs, announce)
        finally:
            # Cancellation during a run lookup never reaches the stream itself.
            if isinstance(watched, AsyncGenerator):
                await watched.aclose()

    async def _announce(
        self, runs: _Runs, announce: Callable[[ExternalEvent], Awaitable[None]]
    ) -> None:
        """Hand the app a prompt for each run it has not been told of.

        Only while the app still shows the thread. The follower of a thread
        just left can take one more step before it is stopped, and a run it
        finds then belongs to that thread, not to the one now on screen.

        Args:
            runs: What was made of a thread's runs so far.
            announce: Receives the prompts.
        """
        while runs is self._runs and runs.unannounced:
            elsewhere = runs.unannounced.popleft()
            await announce(
                ExternalEvent(
                    kind="prompt",
                    payload=elsewhere.asked,
                    source="robin",
                    # Comes back through `next_turn_shows` with the turn.
                    correlation_id=elsewhere.run,
                )
            )

    async def _started(self, thread: str, runs: _Runs, part: StreamPart) -> None:
        """Look up the run a thread event is about, if it is new here.

        Args:
            thread: The Robin thread.
            runs: What was made of the thread's runs so far.
            part: An event of the thread's stream.
        """
        data: Any = part.data
        run_id = data.get("run_id") if isinstance(data, dict) else None
        if not isinstance(run_id, str) or run_id in runs.accounted:
            return
        run = await _in_time(self._client.sdk.runs.get(thread, run_id))
        async with self._accounting:
            self._note(thread, runs, run, replay=True)

    async def aget_state(self, config: Mapping[str, Any]) -> Any:  # noqa: ANN401 - `StateSnapshot`, imported lazily
        """Read a thread's saved state, with only what people said as human turns.

        Robin serves the latest state on `GET state`. It has no route to read
        the state at a checkpoint, which is what `RemoteGraph.aget_state` asks.

        A run that is about to be replayed as a live turn is left out, so the
        app does not show it twice.

        Args:
            config: Config naming the app's thread in `configurable.thread_id`.

        Returns:
            The thread's state, or `None` for a thread Robin does not have yet.
        """
        thread = self._threads.get(_require_thread_id(config))
        if thread is None:
            return None
        sdk = await self._client.ensure_sdk()
        from langgraph.types import StateSnapshot
        from langgraph_sdk.errors import NotFoundError

        runs = self._runs_of(thread)
        try:
            if self._follows:
                # Listed before the state is read, and not alongside it: a run
                # listed as finished is left to the state to show, so the
                # state must be the later of the two. Read first, it could
                # miss the answer of a run that ended in between, which
                # nothing would then show.
                await self._account(thread, runs)
            state = await _in_time(sdk.threads.get_state(thread))
        except NotFoundError:
            return None
        saved = state.get("values")
        values = dict(saved) if isinstance(saved, dict) else {}
        messages = values.get("messages")
        shown = _before(
            runs.elsewhere, _transcript(messages if isinstance(messages, list) else [])
        )
        values["messages"] = shown
        # The app reads how full the context is from this key, which its own
        # server keeps in a thread's state. Robin keeps no such count, so it
        # is worked out here from the answers the app is about to show.
        values.setdefault(_CONTEXT_TOKENS, _context_used(shown))
        _loaded_as_history(runs, shown)
        return StateSnapshot(
            values=values,
            next=tuple(state.get("next") or ()),
            config={"configurable": {"thread_id": thread}},
            # The SDK types the metadata it read as a plain dict.
            metadata=cast("CheckpointMetadata | None", state.get("metadata")),
            created_at=state.get("created_at"),
            parent_config=None,
            tasks=(),
            interrupts=(),
        )

    @staticmethod
    async def aupdate_state(
        config: Mapping[str, Any],
        values: dict[str, Any] | None,
        **kwargs: object,
    ) -> None:
        """Accept a state write the app makes for its own bookkeeping, and drop it.

        The app records things such as an interrupted turn in the state of
        dcode's own server. Robin keeps its thread state itself and serves no
        route to write it, so there is nothing to record.

        Args:
            config: Config naming the app's thread.
            values: The update the app would have written.
            **kwargs: Options for dcode's own server.
        """
        del values, kwargs
        logger.debug("Dropped a state write for Robin thread %s", _thread_of(config))

    @staticmethod
    async def aput_store_item(
        namespace: tuple[str, ...], key: str, value: dict[str, Any]
    ) -> None:
        """Accept the approval mode the app saves each turn, and drop it.

        dcode's own server reads it back to decide which tool calls to pause
        on. Robin decides that itself, but the app will not start a turn until
        the write succeeds.

        Args:
            namespace: Store namespace.
            key: Item key.
            value: Item value.
        """
        del value
        logger.debug("Dropped store item %s/%s", ".".join(namespace), key)

    async def acancel_active_runs(self, config: Mapping[str, Any]) -> None:
        """Stop what Robin is doing in a thread.

        Closing the stream does not stop a Robin run, which is built to
        outlive the tab that started it. The app calls this whenever a turn
        ends cancelled, and only a person asking stops Robin: when the app is
        closing, or its turn failed, nobody asked, and the run may be one
        another client started.

        Args:
            config: Config naming the app's thread in `configurable.thread_id`.

        Raises:
            RobinError: Robin could not be told to stop, so it may still be
                working. The app shows a stopped turn either way, and only
                this says otherwise.
        """  # noqa: DOC502 - raised by the request this waits for
        local = _require_thread_id(config)
        stopping, self._stopping = self._stopping, None
        if stopping is None:
            stopping = self._begin_stop(local)
        if stopping is not None:
            # The app can be cancelled while it waits here, by a second Esc.
            # Robin is told all the same.
            await asyncio.shield(stopping)

    def _begin_stop(self, local: str) -> asyncio.Task[None] | None:
        """Start telling Robin to stop, if a person asked for that.

        Args:
            local: The app's thread ID.

        Returns:
            The request, under way and kept going whoever waits for it, or
                `None` when there is nothing to stop or nobody asked.
        """
        thread = self._threads.get(local)
        asked, self._stop_asked = self._stop_asked, False
        unanswered = self._let_go()
        if thread is None or self.detached or not asked:
            if unanswered is not None:
                # Nobody asked Robin to stop, so the message stands. Robin
                # works on whether or not anyone here is listening.
                unanswered.reading.cancel()
            return None
        if unanswered is not None:
            # Esc came before Robin said which run the message started, and
            # the list of runs may not hold that run yet.
            late = asyncio.create_task(self._stop_once_answered(unanswered))
            self._late_stops.add(late)
            late.add_done_callback(self._late_stops.discard)
        stop = asyncio.create_task(self._stop(thread))
        self._stops.add(stop)
        stop.add_done_callback(self._stopped)
        return stop

    def _stopped(self, stop: asyncio.Task[None]) -> None:
        """Let go of a finished request to stop, noting one nobody waited for.

        Args:
            stop: The request.
        """
        self._stops.discard(stop)
        if not stop.cancelled() and (failed := stop.exception()) is not None:
            logger.warning("Robin was not told to stop: %s", failed)

    async def _stop(self, thread: str) -> None:
        """Stop what Robin is doing in a thread, as its own stop button does.

        The request names the thread and not its runs: Robin finds the runs
        under way itself, which covers one another client started and one
        still starting, and records that the thread was stopped.

        Args:
            thread: The Robin thread.

        Raises:
            RobinError: Robin could not be told to stop.
        """
        try:
            await self._client.stop_thread(thread)
        except httpx.HTTPError as exc:
            # The turn has ended on screen either way, so a stop that did not
            # get through has to be said.
            raise RobinError(_not_stopped(exc)) from exc


def _loaded_as_history(runs: _Runs, messages: list[Any]) -> None:
    """Remember what the app has of each run it found going, before its replay.

    A run with no request from a person has nothing to cut the saved
    transcript at, so what it said so far is loaded as history. Its replay
    then leaves those messages out. Only the first load after a run was
    found counts: that is the one the app shows.

    Args:
        runs: What was made of the thread's runs so far.
        messages: The transcript handed to the app.
    """
    waiting = [run.run for run in runs.elsewhere if run.under_way]
    if not waiting:
        return
    loaded = frozenset(
        ident
        for message in messages
        if isinstance(message, dict) and isinstance(ident := message.get("id"), str)
    )
    for run in waiting:
        runs.in_history.setdefault(run, loaded)


class _TurnsElsewhere:
    """The runs other clients start in a Robin thread, as the app's external events."""

    def __init__(self, agent: RobinAgent) -> None:
        self._agent = agent
        self._announce: Callable[[ExternalEvent], Awaitable[None]] | None = None

    async def start(self, sink: Callable[[ExternalEvent], Awaitable[None]]) -> None:
        """Take the callback that hands the app a prompt.

        Args:
            sink: Receives a prompt for each run started elsewhere.
        """
        self._announce = sink

    async def serve_forever(self) -> None:
        """Follow the thread until the app cancels this."""
        if self._announce is not None:
            await self._agent._follow(self._announce)

    async def stop(self) -> None:
        """Stop handing prompts to the app."""
        self._announce = None


def _offered(option: object) -> HostedModel | None:
    """Read one of the models Robin offers.

    Args:
        option: A model as Robin's options describe it.

    Returns:
        The model, or `None` for one Robin keeps out of its own picker, or
            one described in a way nobody could choose from.
    """
    if not isinstance(option, dict) or option.get("hidden") is True:
        return None
    model, efforts = option.get("id"), option.get("efforts")
    if not isinstance(model, str) or not model or not isinstance(efforts, list):
        return None
    if not model.isprintable():
        return None
    levels = tuple(
        dict.fromkeys(
            effort
            for effort in efforts
            if isinstance(effort, str) and effort and effort.isprintable()
        )
    )
    if not levels:
        return None
    label, suggested = option.get("label"), option.get("default_effort")
    images, described = option.get("supports_images"), option.get("profile")
    # What a deployment says its model can do, by the field names of a model
    # profile. One that says nothing is described by what this machine has.
    profile: dict[str, str | int | bool | None] = {
        field: value
        for field, value in (described if isinstance(described, dict) else {}).items()
        if isinstance(field, str) and isinstance(value, bool | int)
    }
    if isinstance(images, bool):
        profile["image_inputs"] = images
    return HostedModel(
        model=model,
        label=(_plain(label) if isinstance(label, str) else "") or model,
        efforts=levels,
        default_effort=(
            suggested
            if isinstance(suggested, str) and suggested in levels
            else levels[0]
        ),
        context_window=_window(option),
        profile=profile,
    )


def _window(option: dict[Any, Any]) -> int | None:
    """Read how many tokens one of Robin's models holds in its context.

    Args:
        option: A model as Robin's options describe it.

    Returns:
        The size, or `None` when Robin gives none that could be one.
    """
    size = option.get("context_window")
    # `bool` is an `int`, and no context holds `True` tokens.
    return size if type(size) is int and size > 0 else None


def _windows(offered: object) -> dict[str, int]:
    """Read how many tokens each of Robin's models holds in its context.

    Args:
        offered: The models as Robin's options describe them.

    Returns:
        Each model's size under the name Robin gives it, and under that name
            without its provider, which is how a thread may name its model.
    """
    sizes: dict[str, int] = {}
    for option in offered if isinstance(offered, list) else []:
        if not isinstance(option, dict):
            continue
        model, size = option.get("id"), _window(option)
        if not isinstance(model, str) or size is None:
            continue
        sizes.setdefault(model, size)
        sizes.setdefault(model.partition(":")[2] or model, size)
    return sizes


def _context_used(messages: list[Any]) -> int:
    """Count the tokens the thread's context held at Robin's latest answer.

    Robin's own app fills its context meter the same way: with what the newest
    answer that reported any usage read and wrote.

    Args:
        messages: The thread's saved messages, oldest first.

    Returns:
        The count, or `0` when no answer has reported its usage.
    """
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("type") != "ai":
            continue
        usage = message.get("usage_metadata")
        if not isinstance(usage, dict):
            continue
        read, wrote = (
            _count(usage.get("input_tokens")),
            _count(usage.get("output_tokens")),
        )
        used = read + wrote or _count(usage.get("total_tokens"))
        if used:
            return used
    return 0


def _count(value: object) -> int:
    """Read a token count Robin reported.

    Args:
        value: The count as it arrived.

    Returns:
        The count, or `0` for anything that is not a positive whole number.
    """
    return value if type(value) is int and value > 0 else 0


def _summary_selection(summary: dict[str, object]) -> tuple[str, str, bool]:
    """Read the thread's active model selection from a Robin summary.

    A thread on Auto (`modelSelection == "auto"`) or without an explicit model
    (`model` empty or `"Default"`) is treated as Auto, even after Robin has
    routed a turn to a concrete model.

    Returns:
        `(model, effort, auto)`.
    """
    if summary.get("modelSelection") == "auto":
        return ("", "", True)
    model, effort = _named(summary, "model"), _named(summary, "effort")
    if model in {"", "Default"}:
        return ("", "", True)
    return (model, effort, False)


def _summary_display(summary: dict[str, object]) -> tuple[str, str]:
    """Format the model and effort shown for a Robin thread summary.

    Returns:
        The `(model, effort)` strings to display in the status bar.
    """
    if summary.get("modelSelection") == "auto":
        return ("Auto", "")
    return (_named(summary, "model"), _named(summary, "effort"))


def _chosen_display(chosen: tuple[str, str]) -> tuple[str, str]:
    """Format a pending local model choice for display.

    Returns:
        The `(model, effort)` strings to display, or `("Auto", "")` for Auto.
    """
    model, effort = chosen
    return (model, effort) if model else ("Auto", "")


def _running_with(chosen: tuple[str, str] | None) -> Config | None:
    """Build the run config that carries a model chosen for the thread.

    Args:
        chosen: The model and effort as Robin names them, or empty strings for
            Auto mode.

    Returns:
        The config Robin's own app sends with a message after its model picker
            was used, or `None` to leave the thread's model as it is.
    """
    if chosen is None:
        return None
    model, effort = chosen
    if not model:
        return {
            "configurable": {
                "model_selection": "auto",
                "model_selection_changed": True,
            }
        }
    return {
        "configurable": {
            "agent_model_id": model,
            "agent_effort": effort,
            "model_selection": "explicit",
            "model_selection_changed": True,
        }
    }


def _plain(text: str) -> str:
    """Reduce a name Robin sent to what a terminal can show on one line.

    A thread's title is typed by people, in any of Robin's clients. A control
    character in one (an escape sequence, a line break) is no part of a name,
    and a terminal would take it as an instruction.

    Args:
        text: The name as Robin sent it.

    Returns:
        The name as the app shows any text it did not write: every run of
            control characters and whitespace as one space, none at either
            end, and no invisible or direction-changing characters.
    """
    from deepagents_code.unicode_security import sanitize_control_chars

    return sanitize_control_chars(text)


def _named(summary: dict[str, object], field: str) -> str:
    """Read a field of a thread summary that Robin fills with a name.

    Args:
        summary: What Robin lists about a thread.
        field: The field to read.

    Returns:
        The name on one line, or the empty string when Robin left the field
            out or empty.
    """
    value = summary.get(field)
    return _plain(value) if isinstance(value, str) else ""


def _entry(
    summary: dict[str, object], *, current: str | None
) -> HostedThreadEntry | None:
    """Read one thread of Robin's list.

    Args:
        summary: A thread as Robin lists it.
        current: The Robin thread the app has open, if it exists yet.

    Returns:
        The thread as the app lists it, or `None` for an entry without a
            thread ID or one Robin's own app sets aside.
    """
    try:
        # A chosen thread's ID goes into the paths Robin is then asked for,
        # so only what reads as a thread ID is listed.
        thread = str(UUID(_named(summary, "id")))
    except ValueError:
        return None
    if thread != current and _set_aside(summary):
        return None
    return HostedThreadEntry(
        thread=thread,
        title=_named(summary, "title") or "(untitled)",
        repository=_named(summary, "repoFullName"),
        branch=_named(summary, "branch"),
        created=_time(summary, "createdAt"),
        updated=_time(summary, "updatedAt"),
        working=summary.get("status") == "running",
    )


def _latest_first(entry: HostedThreadEntry) -> float:
    """Order a list of threads the way Robin sends one: newest work first.

    Args:
        entry: A thread of the list.

    Returns:
        A key that sorts later work earlier, and a thread with no date last.
    """
    return -entry.updated.timestamp() if entry.updated is not None else 0.0


def _set_aside(summary: dict[str, object]) -> bool:
    """Tell whether Robin's own app leaves a thread out of its list by default.

    It shows the threads a person is working in: not the ones they resolved,
    and not the ones Slack or an automation started.

    Args:
        summary: A thread as Robin lists it.

    Returns:
        Whether the thread is one of those.
    """
    return (
        summary.get("resolved") is True
        or summary.get("source") in {"slack", "schedule"}
        or summary.get("threadCategory") == "automation"
    )


def _time(summary: dict[str, object], key: str) -> datetime | None:
    """Read one of the times Robin lists for a thread.

    Args:
        summary: A thread as Robin lists it.
        key: `createdAt` or `updatedAt`.

    Returns:
        The time, which Robin counts in milliseconds, or `None` when it names
            none that can be read.
    """
    stamp = summary.get(key)
    if isinstance(stamp, bool) or not isinstance(stamp, int | float):
        return None
    try:
        return datetime.fromtimestamp(stamp / 1000, tz=UTC)
    except OverflowError, OSError, ValueError:
        return None


def _usd(value: object) -> float | None:
    """Read a nonnegative USD amount from Robin.

    Returns:
        The amount, or `None` if absent or invalid.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value >= 0 and isfinite(value) else None


def _run_costs(value: object) -> dict[str, float]:
    """Read the valid per-run amounts from a thread summary.

    Returns:
        Valid amounts keyed by run ID.
    """
    if not isinstance(value, dict):
        return {}
    return {
        run: cost
        for run, amount in value.items()
        if isinstance(run, str) and (cost := _usd(amount)) is not None
    }


def _spent(summary: dict[str, object]) -> tuple[float | None, bool]:
    """Prefer a finalized cost for each run, as Robin's web app does.

    Returns:
        The USD total, if known, and whether any included run is estimated.
    """
    priced = _run_costs(summary.get("runCosts"))
    estimated = _run_costs(summary.get("runCostEstimates"))
    costs = estimated | priced
    if not costs:
        return _usd(summary.get("costUsd")), False
    return sum(costs.values()), bool(estimated.keys() - priced.keys())


def _link(summary: dict[str, object], field: str) -> str:
    """Read a field of a thread summary that Robin fills with a link.

    Args:
        summary: What Robin lists about a thread.
        field: The field to read.

    Returns:
        The link, or the empty string unless it is an HTTPS address that is safe
            to hand to a browser.
    """
    # Read as sent, not as a name: a name has its control characters made
    # plain, and a link carrying any is one to drop, not one to repair.
    value = summary.get(field)
    return _https_url(value.strip() if isinstance(value, str) else None) or ""


def _pull_requests(summary: dict[str, object]) -> list[tuple[str, HostedPullRequest]]:
    records = summary.get("pullRequests")
    pulls = [
        parsed
        for record in (reversed(records) if isinstance(records, list) else ())
        if (parsed := _pull_request(record, summary)) is not None
    ]
    if not pulls and (legacy := _pull_request(summary.get("pr"), summary)) is not None:
        pulls.append(legacy)
    return pulls


def _pull_request(
    record: object, summary: dict[str, object]
) -> tuple[str, HostedPullRequest] | None:
    if not isinstance(record, dict):
        return None
    fields = cast("dict[str, object]", record)
    if not (url := _link(fields, "url")):
        return None
    number = fields.get("number")
    return _named(fields, "createdAt"), HostedPullRequest(
        url=url,
        number=f"#{number}" if type(number) is int and number > 0 else "",
        repository=_named(fields, "repoFullName") or _named(summary, "repoFullName"),
        title=_named(fields, "title"),
        state=_named(fields, "state"),
    )


def _thread_pull_requests(summary: dict[str, object]) -> tuple[HostedPullRequest, ...]:
    """Read PRs from the thread and its readable workers.

    Returns:
        Distinct PRs, newest first.
    """
    workers = summary.get("taskWorkers")
    entries = _pull_requests(summary)
    if isinstance(workers, list):
        for worker in workers:
            if isinstance(worker, dict):
                entries.extend(_pull_requests(cast("dict[str, object]", worker)))
    by_url: dict[str, tuple[str, HostedPullRequest]] = {}
    for date, pr in entries:
        by_url.setdefault(pr.url, (date, pr))
    newest = sorted(by_url.values(), key=itemgetter(0), reverse=True)
    return tuple(pr for _, pr in newest)


def _message_id(part: StreamPart) -> str | None:
    """Read which message one of a run's stream events is a piece of.

    Args:
        part: An event of a run's stream.

    Returns:
        The message's ID, or `None` for an event that is not a message's.
    """
    data: Any = part.data
    if part.event.partition("|")[0] != "messages" or not data:
        return None
    message = data[0] if isinstance(data, list | tuple) else None
    ident = message.get("id") if isinstance(message, dict) else None
    return ident if isinstance(ident, str) else None


def _thread_of(config: Mapping[str, Any]) -> object:
    configurable = config.get("configurable")
    return configurable.get("thread_id") if isinstance(configurable, dict) else None


def _said_by_person(input: object) -> list[Any]:  # noqa: A002 - mirrors `astream`
    """Pick what the person said out of the app's turn input.

    Args:
        input: The app's turn input.

    Returns:
        The content of each of the person's messages. The app's own notes to
            its model, which it sends as system messages, are left out.
    """
    messages = input.get("messages") if isinstance(input, dict) else None
    said: list[Any] = []
    for message in messages if isinstance(messages, list) else []:
        if isinstance(message, dict):
            kind, content = (
                message.get("role") or message.get("type"),
                message.get("content"),
            )
        else:
            kind, content = (
                getattr(message, "type", None),
                getattr(message, "content", None),
            )
        if kind in {"human", "user"} and content:
            said.append(content)
    return said


async def _read(
    events: AsyncIterator[StreamPart],
    parts: asyncio.Queue[StreamPart | Exception | None],
) -> None:
    """Read a run's stream into a queue, ending it with `None` or the failure.

    Args:
        events: The run's event stream.
        parts: Receives each event, then `None` once the stream ends, or what
            reading it failed with.
    """
    try:
        async for part in events:
            parts.put_nowait(part)
    except Exception as exc:  # noqa: BLE001 - handed to the turn, which raises it
        parts.put_nowait(exc)
    else:
        parts.put_nowait(None)


async def _in_time[T](answer: Awaitable[T]) -> T:
    """Wait for an answer from Robin, but not as long as for a run's next event.

    Args:
        answer: A question asked through the SDK's client.

    Returns:
        Robin's answer.

    Raises:
        httpx.ReadTimeout: Robin did not answer in time.
    """
    try:
        async with asyncio.timeout(_QUESTION_WAIT):
            return await answer
    except TimeoutError as exc:
        msg = "Robin did not answer in time."
        raise httpx.ReadTimeout(msg) from exc


def _typed(input: object) -> str:  # noqa: A002 - mirrors `astream`
    """Read what was typed for a turn, before the app expanded anything in it.

    Args:
        input: The app's turn input.

    Returns:
        The text as it was submitted to the app.
    """
    messages = input.get("messages") if isinstance(input, dict) else None
    for message in messages if isinstance(messages, list) else []:
        extra = message.get("additional_kwargs") if isinstance(message, dict) else None
        prompt = (
            extra.get(USER_PROMPT_METADATA_KEY) if isinstance(extra, dict) else None
        )
        literal = prompt.get("literal_user_text") if isinstance(prompt, dict) else None
        if isinstance(literal, str):
            return literal
    return "".join(message_text(content) for content in _said_by_person(input))


def _where_from(metadata: object) -> tuple[str, str]:
    """Read where Robin says a run came from.

    Robin sets `origin` to `dashboard` for both its web and desktop apps and
    distinguishes them with `dashboard_client` (`web`, `desktop`, `acp`, or
    `other`). When `dashboard_client` is absent, keep the web-app wording for
    older deployments and resume runs; when it is present and neither `web` nor
    `desktop`, avoid claiming the web app.

    Args:
        metadata: Run metadata as Robin returned it, or `None`.

    Returns:
        A pair of `(started_from, sent_from)` strings for the run.
    """
    if not isinstance(metadata, dict):
        return _ASKED_ELSEWHERE, ""
    origin = metadata.get("origin")
    if not isinstance(origin, str):
        return _ASKED_ELSEWHERE, ""
    if origin == "dashboard" and "dashboard_client" in metadata:
        client = metadata.get("dashboard_client")
        if isinstance(client, str):
            return (
                _DASHBOARD_STARTED_FROM.get(client, _ASKED_ELSEWHERE),
                _DASHBOARD_SENT_FROM.get(client, ""),
            )
        if client is not None:
            return _ASKED_ELSEWHERE, ""
    return _STARTED_FROM.get(origin, _ASKED_ELSEWHERE), _SENT_FROM.get(origin, "")


def _asked(run: Mapping[str, Any]) -> str | None:
    """Read what a person asked a run for.

    Args:
        run: A run as Robin describes it, with the input it was started with.

    Returns:
        The person's words, or `None` when the run carries none: one Robin
            started for an event, or to resume after a question.
    """
    kwargs = run.get("kwargs")
    started_with = kwargs.get("input") if isinstance(kwargs, dict) else None
    for content in _said_by_person(started_with):
        if said := person_text(message_text(content)):
            return said
    return None


def _starting_worker_messages(run: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Find completions in the run input, which LangGraph does not stream.

    Returns:
        Serialized completion messages in their original order.
    """
    from deepagents_code.client.robin_workers import WorkerResult

    kwargs = run.get("kwargs")
    started_with = kwargs.get("input") if isinstance(kwargs, dict) else None
    messages = started_with.get("messages") if isinstance(started_with, dict) else None
    if not isinstance(messages, list):
        return ()
    return tuple(
        {**message, "type": "human"}
        for message in messages
        if isinstance(message, dict)
        and (message.get("role") or message.get("type")) in {"user", "human"}
        and WorkerResult.parse(message.get("additional_kwargs"))
    )


def _before(elsewhere: deque[_Elsewhere], messages: list[Any]) -> list[Any]:
    """Cut a saved transcript where a run that will be replayed began.

    Args:
        elsewhere: Runs waiting to be replayed as live turns, oldest first.
        messages: The transcript, with each person's message unwrapped.

    Returns:
        The messages before the oldest such run's request, or all of them when
            the state does not hold that request yet.
    """
    for run in elsewhere:
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if (
                isinstance(message, dict)
                and message.get("type") == "human"
                and message.get("content") == run.asked
            ):
                return messages[:index]
    return messages


def _answer(input: object) -> dict[str, Any] | None:  # noqa: A002 - mirrors `astream`
    """Read the app's answer to what Robin stopped a run to ask.

    Args:
        input: The app's turn input.

    Returns:
        The answer as Robin's graph resumes with it, or `None` when the input
            is a message to send.
    """
    resume = getattr(input, "resume", None)
    return None if resume is None else {"resume": resume}


def _asks(raw: object) -> list[Any]:
    """Turn what Robin stopped a run to ask into what the app asks a person.

    Robin's runtime stops for a tool call that needs a yes or no, and for a
    question to the person, in the shapes dcode's own agent uses. The app asks
    those the way it does for a thread on this machine.

    Args:
        raw: The interrupts of the stream's update, as Robin sent them.

    Returns:
        One `Interrupt` for each thing asked.

    Raises:
        _WebInterruptError: Robin asks for something this app has no way to give, such
            as connecting an account.
    """
    from langgraph.types import Interrupt

    asked: list[Any] = []
    for ask in raw if isinstance(raw, list) else [raw]:
        value, ident = (
            (ask.get("value"), ask.get("id")) if isinstance(ask, dict) else (ask, None)
        )
        if not isinstance(ident, str) or not ident or not _answered_here(value):
            raise _WebInterruptError(value)
        asked.append(Interrupt(value=value, id=ident))
    return asked


def _answered_here(value: object) -> bool:
    """Say whether the app has a prompt for what Robin asks.

    Args:
        value: What Robin stopped the run with.

    Returns:
        `True` for a tool call to approve or reject and for a question to the
            person.
    """
    if not isinstance(value, dict):
        return False
    if value.get("type") == "ask_user":
        return True
    return isinstance(value.get("action_requests"), list) and isinstance(
        value.get("review_configs"), list
    )


def _workflow_approval(event: tuple[tuple[str, ...], str, Any]) -> str | None:
    """Read the server's review link, not the model-facing refusal text.

    Returns:
        A validated HTTPS URL, or `None` for any other result.
    """
    _, mode, data = event
    if mode != "messages" or getattr(data[0], "type", None) != "tool":
        return None
    artifact = data[0].artifact
    approval = (
        artifact.get("workflow_push_approval") if isinstance(artifact, dict) else None
    )
    return _https_url(approval.get("url")) if isinstance(approval, dict) else None


def _connection(wanted: object) -> tuple[str, str]:
    """Read one account Robin wants connected.

    Args:
        wanted: The account, as Robin describes it.

    Returns:
        What to call the account and where to connect it, each empty when
            Robin does not say or says it in a way not safe to show.
    """
    if not isinstance(wanted, dict):
        return "", ""
    name = wanted.get("provider") or wanted.get("slug")
    link = _https_url(wanted.get("connect_url")) or ""
    return (_plain(name) if isinstance(name, str) else ""), link


def _failure(data: object) -> str:
    """Describe a run that failed.

    Args:
        data: The payload of the stream's error event.

    Returns:
        A sentence to show the person.
    """
    detail = (
        data.get("message") or data.get("error") if isinstance(data, dict) else data
    )
    said = _plain(detail) if isinstance(detail, str) else ""
    return f"Robin's run failed: {said}" if said else "Robin's run failed."


def _trouble(exc: httpx.HTTPError, *, sent: bool | None, new: bool = False) -> str:
    """Say what went wrong between here and Robin during a turn.

    Args:
        exc: What the request to Robin, or the connection carrying its
            answer, failed with.
        sent: Whether a message typed here reached Robin. `None` when the
            request was made and its answer is what failed: Robin may have
            taken the message, and sending it again would have Robin do the
            work twice.
        new: Whether the request was for a thread Robin does not have yet,
            which it therefore cannot have lost.

    Returns:
        A sentence to show the person, saying what became of their message.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, SignInLostError):
            return str(cause)
        cause = cause.__cause__ or cause.__context__
    response = getattr(exc, "response", None)
    status = response.status_code if isinstance(response, httpx.Response) else None
    refused = _never_connected(exc) if status is None else status < _SERVER_FAILED
    if sent is None and refused:
        # Robin turned the request down, or was never reached.
        sent = False
    became = {
        True: "",
        False: " Your message was not sent.",
        None: (
            " Your message may not have arrived: check the thread with "
            "/open web before sending it again."
        ),
    }[sent]
    if status == _SIGNED_OUT:
        return (
            f"Robin did not accept your sign-in (HTTP {status}).{became} "
            "Quit and open Robin again to sign in."
        )
    if status == _REFUSED:
        # Signed in, and turned down: a thread that is someone else's, say,
        # or a repository Robin may not start one in. Signing in again would
        # not change the answer.
        return (
            f"Robin refused the request (HTTP {status}).{became} You may not "
            "have access to this thread or repository."
        )
    if status == _GONE and new:
        return f"Robin could not start a thread (HTTP {status}).{became}"
    if status == _GONE:
        return f"Robin no longer has this thread.{became}"
    if status is not None:
        again = "" if sent is None else " Try again in a moment."
        return f"Robin could not take the request (HTTP {status}).{became}{again}"
    if sent is False:
        return "Robin could not be reached, so your message was not sent."
    if sent is None:
        return f"The connection to Robin was lost.{became}"
    return (
        "The connection to Robin was lost. Robin keeps working: open the "
        "thread again to see where it got to."
    )


def _not_stopped(exc: httpx.HTTPError) -> str:
    """Say that a request to stop Robin did not get through.

    Args:
        exc: What asking Robin to stop failed with.

    Returns:
        A sentence to show the person, who has just seen the turn end here.
    """
    still = (
        "Robin may still be working in this thread: /open web shows it, and "
        "it can be stopped there."
    )
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(cause, SignInLostError):
            return f"Robin was not told to stop. {cause} {still}"
        cause = cause.__cause__ or cause.__context__
    response = getattr(exc, "response", None)
    status = response.status_code if isinstance(response, httpx.Response) else None
    if status == _SIGNED_OUT:
        return (
            f"Robin did not accept your sign-in (HTTP {status}), so it was not "
            f"told to stop. {still}"
        )
    if status is not None:
        return f"Robin could not be told to stop (HTTP {status}). {still}"
    return f"Robin could not be reached, so it was not told to stop. {still}"


def _never_connected(exc: BaseException) -> bool:
    """Tell whether a request failed before any of it could reach Robin.

    Args:
        exc: What the request failed with.

    Returns:
        Whether the failure, or what caused it, was in connecting: no
            connection, so nothing sent.
    """
    cause: BaseException | None = exc
    while cause is not None:
        if isinstance(
            cause, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
        ):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


def _turn(input: object) -> dict[str, Any]:  # noqa: A002 - mirrors `astream`
    """Reduce the app's turn input to what a person may send Robin.

    The app adds keys for features of dcode's own graph (goals, pinned skills)
    and marks its message with bookkeeping for its own server. Robin gets the
    person's words and nothing else.

    Args:
        input: The app's turn input.

    Returns:
        The person's messages as Robin's graph accepts them.

    Raises:
        RobinError: The input carries no message from the person. A run started
            with no message makes Robin carry on with whatever it last did.
    """
    said = _said_by_person(input)
    if not said:
        msg = "There is no message to send to Robin."
        raise RobinError(msg)
    return {"messages": [{"type": "human", "content": content} for content in said]}


def _title(input: object) -> str:  # noqa: A002 - mirrors `astream`
    """Read the text Robin titles a new thread from.

    Args:
        input: The app's turn input.

    Returns:
        The person's first message as text.
    """
    for content in _said_by_person(input):
        if text := message_text(content).strip():
            return text
    return "New thread"


def _said(message: Any) -> Any:  # noqa: ANN401 - streamed JSON in, a LangChain message out
    """Convert a streamed message for the app, keeping only Robin's side.

    Args:
        message: A streamed message, as a dict or already a message object.

    Returns:
        The message object, or `None` for one the transcript should not show:
            Robin streams its own notes to the model as human messages.
    """
    from deepagents_code.client.robin_workers import WorkerResult

    if isinstance(message, dict):
        if message.get("type") in {"human", "HumanMessage"} and not WorkerResult.parse(
            message.get("additional_kwargs")
        ):
            return None
        return _convert_message_data(message)
    if getattr(message, "type", None) == "human" and not WorkerResult.parse(
        message.additional_kwargs
    ):
        return None
    return message


def _transcript(messages: list[Any]) -> list[Any]:
    """Keep a saved thread's messages, with human turns as the person typed them.

    Args:
        messages: The messages Robin saved.

    Returns:
        The messages without Robin's notes to the model, and with each
            person's message unwrapped from the envelope Robin saves it in.
    """
    from deepagents_code.client.robin_workers import WorkerResult

    shown: list[Any] = []
    for message in messages:
        if isinstance(message, dict) and message.get("type") == "human":
            content = message.get("content")
            if WorkerResult.parse(message.get("additional_kwargs")):
                shown.append(message)
            elif (said := person_text(message_text(content))) is not None:
                shown.append({**message, "content": said})
        else:
            shown.append(message)
    return shown
