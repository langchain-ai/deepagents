"""Expendable background delegation through the SDK task tool."""

from __future__ import annotations

import asyncio
import contextvars
import errno
import logging
import sqlite3
import time
from collections.abc import Callable
from contextlib import aclosing, contextmanager
from copy import copy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, cast
from uuid import uuid4

from langchain.agents.middleware.types import AgentMiddleware, TracePolicy, omit_payload
from langchain.tools import ToolRuntime  # noqa: TC002  # tools inspect injected annotations
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
    convert_to_messages,
)
from langchain_core.tools import tool
from langgraph.types import Command
from langgraph_sdk import get_client

from deepagents_code.output_truncation import MAX_OUTPUT_TOKENS, output_truncation
from deepagents_talon.authorization import set_authorization_handler
from deepagents_talon.cron.scheduler import SILENT_SENTINEL
from deepagents_talon.interfaces import (
    ToolApprovalDecision,
    ToolApprovalHandler,
    ToolApprovalRequest,
    ToolApprovalTimeoutError,
    normalize_goal,
)
from deepagents_talon.mcp_auth import _mcp_failure
from deepagents_talon.subagent_control import _MAX_EVENTS, ACTIVE_CONTROL, SubagentControl
from deepagents_talon.tool_approvals import (
    ACTIVE_SUBAGENT_APPROVAL,
    APPROVAL_OPERATOR,
    DEFAULT_RECURSION_LIMIT,
    SubagentApprovalContext,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Generator, Iterable, Mapping, Sequence

    from deepagents import CompiledSubAgent, SubAgent
    from deepagents.middleware.async_subagents import AsyncSubAgent
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain.tools.tool_node import ToolCallRequest
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import BaseTool
    from langgraph_sdk.schema import StreamPart

logger = logging.getLogger(__name__)

_IN_SUBAGENT: contextvars.ContextVar[bool] = contextvars.ContextVar("talon_subagent", default=False)
_CONSUMED_RESULTS: contextvars.ContextVar[tuple[str, dict[str, str]] | None] = (
    contextvars.ContextVar("talon_consumed_subagent_results", default=None)
)


type _InspectionSnapshot = tuple[
    str, bool, int, tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]
]


@dataclass
class _ListingState:
    owner: str
    snapshot: tuple[tuple[str, str], ...] | None = None
    returned: set[str] = field(default_factory=set)
    inspected: dict[str, tuple[_InspectionSnapshot, int]] = field(default_factory=dict)

    def unchanged_inspection(self, task_id: str, job: _Job, limit: int) -> bool:
        """Suppress a repeat unless the task changed or more events are visible."""
        events = job.control.events
        snapshot: _InspectionSnapshot = (
            job.status,
            job.result is not None,
            len(events),
            tuple(events[-1].items()) if events else (),
            tuple((receipt["message_id"], receipt["status"]) for receipt in job.control.messages),
        )
        visible = min(limit, len(events))
        previous = self.inspected.get(task_id)
        if previous is not None and previous[0] == snapshot and previous[1] >= visible:
            return True
        self.inspected[task_id] = (snapshot, visible)
        return False


_LISTING_STATE: contextvars.ContextVar[_ListingState | None] = contextvars.ContextVar(
    "talon_subagent_listing", default=None
)
# Set by the runtime for a scheduled run, which has no user to keep talking to and no later
# turn to deliver into: its delegations finish inside the turn that made them.
_SCHEDULED_TURN: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "talon_scheduled_turn", default=False
)
_MAX_TASKS = 128
# Results from outside Talon share the job table, so their own cap keeps a noisy source
# from starving subagent launches.
_MAX_EXTERNAL = 32
# The host can requeue an acknowledged result until it settles the turn that consumed it,
# so an external delivery only reclaims results acknowledged well before that.
_REQUEUE_GRACE_SECONDS = 900.0
_MAX_RUNNING = 4
_MAX_DELIVERIES = 3
_TASK_TIMEOUT_SECONDS = 3600
# Deliberately not _TASK_TIMEOUT_SECONDS. That hour was priced for a detached worker, where
# an overrun costs one idle task. Inline it costs the whole fleet: the cron ticker runs due
# jobs one at a time, and a stalled run does not delay later fires so much as delete them,
# because a job's next run time is claimed before the run starts.
_INLINE_TIMEOUT_SECONDS = 600
# Inline delegation never enters the job table, so it escapes _MAX_RUNNING and scheduled
# fan-out needs its own ceiling. A semaphore queues rather than refusing: a scheduled run
# has nobody to retry a refusal, so rejecting degrades its answer where waiting only
# degrades its latency.
_MAX_INLINE_RUNNING = 4
_MAX_RESULT_CHARACTERS = 64_000
_MAX_APPROVAL_TASK_CHARS = 160
_FAILED_RESULT = "Subagent failed before returning a result."
_TIMED_OUT_RESULT = "Subagent ran out of time before returning a result."
# Async task tools the main agent never sees, so approval gates on them can never fire.
HIDDEN_ASYNC_TOOLS = frozenset(
    {
        "check_async_task",
        "list_async_tasks",
        "cancel_async_task",
        "update_async_task",
    }
)
# A scheduled run's delegations finish inside its own tool call, so it never owns a job:
# these two could only ever report nothing and cancel nothing. Hidden per turn at the model
# call, not unregistered, because chat turns on the same process still need them.
_SCHEDULED_HIDDEN_TOOLS = frozenset(
    {"list_subagents", "cancel_subagent", "inspect_subagent", "message_subagent"}
)
_UNDELIVERED_RESULT = (
    f"The conversation failed to process this result {_MAX_DELIVERIES} times, "
    "so it was dropped and never reached the user."
)
_WAIT_GUIDANCE = (
    "Results arrive automatically. If no independent work remains, end your turn. "
    "Don't poll, sleep, check the clock, or redo delegated work while waiting."
)
_INSTRUCTIONS = (
    "Delegating to a subagent starts it in the background and returns a task ID. "
    "Delegate distinct work; do not repeat delegated searches or reads unless a specific "
    "gap or contradiction requires verification. Use list_subagents to inspect progress and "
    "inspect_subagent for recent activity and message receipts, message_subagent to queue "
    "local-worker guidance for its next model step, and cancel_subagent to stop work. "
    "Queued messages do not interrupt running model or tool calls. Activity is metadata only, "
    f"not reasoning or tool output. {_WAIT_GUIDANCE} Report only material new findings; "
    "do not repeat an earlier answer just to say a subagent validated it."
)
# Every clause of _INSTRUCTIONS is false on a scheduled run, and believing it loses work: a
# model told the result arrives later ends its turn without one, and a scheduled turn that
# says nothing is suppressed rather than delivered.
_SCHEDULED_INSTRUCTIONS = (
    "This is a scheduled run with nobody to talk to while it works. Delegating to a subagent "
    "runs it to completion and returns its result to you "
    "directly, so act on that result in this same turn -- no later turn will. "
    "Talon posts your final reply to the job's delivery destination. If the job asks for "
    "silence (for example, only notify on changes) and nothing qualifies for reporting, "
    f"return exactly {SILENT_SENTINEL}, with no recap or separate message. "
    "Send requested reports and real errors or blockers without the silence marker."
)


_SERVER_ERROR_STATUSES = range(500, 600)
_DISK_FULL_MESSAGES = ("disk is full", "no space left on device")
_FAILURE_HINTS = {
    401: "authentication or permission problem; tell the operator",
    402: "billing/payment problem; retrying will not help — tell the operator",
    403: "authentication or permission problem; tell the operator",
    404: "model not found; tell the operator",
    429: "rate limited; retry later",
}


def _failure_summary(exc: BaseException, subagent_name: str) -> str:
    """Describe recognized failures without exposing exception payloads."""
    pending = [exc]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if (isinstance(current, OSError) and current.errno == errno.ENOSPC) or (
            isinstance(current, (sqlite3.OperationalError, OSError))
            and any(message in str(current).lower() for message in _DISK_FULL_MESSAGES)
        ):
            return (
                f"Subagent {subagent_name} failed because local storage is full. "
                "Tell the operator and avoid retrying until space is freed."
            )
        status = getattr(current, "status_code", None)
        if not isinstance(status, int):
            status = getattr(getattr(current, "response", None), "status_code", None)
        if type(status) is int:
            hint = _FAILURE_HINTS.get(status)
            if status in _SERVER_ERROR_STATUSES:
                hint = "transient provider problem; retry later"
            if hint:
                return (
                    f"Subagent {subagent_name} failed: its model provider returned "
                    f"HTTP {status} ({hint})."
                )
        pending.extend(error for error in (current.__context__, current.__cause__) if error)
    if failure := _mcp_failure(exc, tool_call=False):
        kind, reason = failure
        return f"Subagent {subagent_name} failed ({kind}): {reason}"
    return _FAILED_RESULT


@contextmanager
def _track_consumed_results(owner: str, results: dict[str, str]) -> Generator[None]:
    """Collect results exposed to this turn without acknowledging them until success."""
    token = _CONSUMED_RESULTS.set((owner, results))
    listing_token = _LISTING_STATE.set(_ListingState(owner))
    try:
        yield
    finally:
        _CONSUMED_RESULTS.reset(token)
        _LISTING_STATE.reset(listing_token)


@dataclass(frozen=True, slots=True)
class BackgroundJobInfo:
    """Snapshot of a background subagent job for inspection and completion routing.

    Args:
        task_id: Unique background task identifier (also used as Worker `thread_id`).
        owner: Parent conversation or Planner thread identifier.
        name: Subagent type name.
        status: Current lifecycle state (`running`, `cancelling`, `finished`, `cancelled`).
        goal: Optional Goal label associated with a Planner Worker.
        result: Final result summary once completed or failed.
        tools: Extra tools explicitly attached for this invocation, if any.
    """

    task_id: str
    owner: str
    name: str
    status: str
    goal: str | None = None
    result: str | None = None
    tools: tuple[str, ...] | None = None


BackgroundCompletionHandler = Callable[[BackgroundJobInfo], None]

WorkerLifecycleKind = Literal[
    "started",
    "awaiting_approval",
    "resumed",
    "finished",
    "cancelled",
]


@dataclass(frozen=True, slots=True)
class WorkerLifecycleEvent:
    """Lifecycle transition emitted for a Planner Worker to support restart recovery.

    Args:
        kind: Transition type.
        task_id: Worker task identifier.
        name: Worker subagent type name.
        goal: Optional Goal label associated with the Worker.
        pending_tools: Tool names awaiting approval when `kind == "awaiting_approval"`.
    """

    kind: WorkerLifecycleKind
    task_id: str
    name: str
    goal: str | None = None
    pending_tools: tuple[str, ...] = ()


WorkerLifecycleHandler = Callable[[WorkerLifecycleEvent], None]


def _format_approval_task_summary(description: str | None) -> str | None:
    if description is not None and len(description) > _MAX_APPROVAL_TASK_CHARS:
        return description[:_MAX_APPROVAL_TASK_CHARS].rstrip() + "..."
    return description


def _action_tool_names(action_requests: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    return tuple(
        str(action.get("name"))
        for action in action_requests
        if isinstance(action.get("name"), str) and action.get("name")
    )


@dataclass
class _Job:
    owner: str
    name: str
    worker: asyncio.Task[None] | None = None
    result: str | None = None
    cancelled: bool = False
    awaiting_approval: bool = False
    notified: bool = False
    deliveries: int = 0
    tools: list[str] | None = None
    goal: str | None = None
    description: str | None = None
    control: SubagentControl = field(default_factory=SubagentControl)
    external: bool = False
    notified_at: float = 0.0

    @property
    def status(self) -> str:
        if self.worker is not None and not self.worker.done():
            if self.cancelled:
                return "cancelling"
            return "awaiting_approval" if self.awaiting_approval else "running"
        return "cancelled" if self.cancelled else "finished"

    def to_info(self, task_id: str, *, status: str | None = None) -> BackgroundJobInfo:
        """Build an immutable snapshot of this job."""
        return BackgroundJobInfo(
            task_id=task_id,
            owner=self.owner,
            name=self.name,
            status=self.status if status is None else status,
            goal=self.goal,
            result=self.result,
            tools=tuple(self.tools) if self.tools is not None else None,
        )


def _validate_positive(name: str, value: float) -> None:
    if value <= 0:
        msg = f"{name} must be positive"
        raise ValueError(msg)


class BackgroundSubagents(AgentMiddleware):
    """Keep SDK task invocations alive independently of the main conversation turn."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(
        self,
        inline_timeout: float = _INLINE_TIMEOUT_SECONDS,
        *,
        max_running: int = _MAX_RUNNING,
        pool_scope: str = "shared across all conversations",
        task_timeout: float | None = None,
    ) -> None:
        """Keep task handles and results in memory only.

        Args:
            inline_timeout: Seconds a scheduled run may spend in one delegation.
            max_running: Background worker limit shared across configured copies of this pool.
            pool_scope: Human-readable pool ownership note included in model instructions.
            task_timeout: Optional execution timeout override in seconds (paused while
                awaiting tool approval); defaults to `_TASK_TIMEOUT_SECONDS`.
        """
        _validate_positive("max_running", max_running)
        if task_timeout is not None:
            _validate_positive("task_timeout", task_timeout)
        self._max_running = max_running
        self._pool_scope = pool_scope
        self._task_timeout = task_timeout
        self._jobs: dict[str, _Job] = {}
        self._lock = asyncio.Lock()
        # Shared mutable holders so shallow copies from `configured()` observe handler updates.
        self._on_complete_box: list[BackgroundCompletionHandler | None] = [None]
        self._approval_handler_box: list[ToolApprovalHandler | None] = [None]
        self._lifecycle_handler_box: list[WorkerLifecycleHandler | None] = [None]
        # Built here rather than per configured copy: `configured` shallow-copies this
        # middleware, so one ceiling covers every graph sharing these workers.
        self._inline_slots = asyncio.Semaphore(_MAX_INLINE_RUNNING)
        self._inline_timeout = inline_timeout
        self._remote: dict[str, AsyncSubAgent] = {}
        self._expected: dict[str, float] = {}
        self.messageable: frozenset[str] = frozenset()

        @tool
        async def list_subagents(
            runtime: ToolRuntime,
        ) -> list[dict[str, str | list[str] | None]] | str:
            """Inspect this thread's subagents, including changed status and final results."""
            owner = runtime.config.get("configurable", {}).get("thread_id")
            jobs = [
                (key, job, job.status)
                for key, job in self._jobs.items()
                if job.owner == owner and not job.external
            ]
            state = _LISTING_STATE.get() if jobs and not _IN_SUBAGENT.get() else None
            if state is not None and state.owner != owner:
                state = None
            snapshot = tuple((key, status) for key, _, status in jobs)
            if state is not None:
                if state.snapshot == snapshot:
                    return f"No subagent status changed. {_WAIT_GUIDANCE}"
                state.snapshot = snapshot
            consumed = _CONSUMED_RESULTS.get()
            if consumed is not None and consumed[0] == owner and not _IN_SUBAGENT.get():
                # External results never appear in this listing, so they stay pending
                # for the delivery turn that shows them.
                consumed[1].update(
                    (key, text)
                    for key, text in self.results(owner).items()
                    if not self._jobs[key].external
                )
            listing = [
                {
                    "task_id": key,
                    "name": job.name,
                    "status": status,
                    "result": "Result already returned; use inspect_subagent to read it again."
                    if state is not None and key in state.returned and job.result is not None
                    else job.result,
                    "tools": job.tools,
                    **({"goal": job.goal} if job.goal is not None else {}),
                }
                for key, job, status in jobs
            ]
            if state is not None:
                state.returned.update(key for key, job, _ in jobs if job.result is not None)
            return listing

        @tool
        async def cancel_subagent(task_id: str, runtime: ToolRuntime) -> str:
            """Cancel a background subagent belonging to this conversation."""
            owner = runtime.config.get("configurable", {}).get("thread_id")
            job = self._jobs.get(task_id)
            if job is None or job.owner != owner:
                return "Unknown subagent for this conversation."
            await self._cancel_jobs([job])
            return job.status

        self.tools = [list_subagents, cancel_subagent, *self._control_tools()]

    def _control_tools(self) -> list[BaseTool]:
        @tool
        async def inspect_subagent(
            task_id: str, runtime: ToolRuntime, limit: int = 10
        ) -> dict[str, object]:
            """Inspect final results, recent metadata-only activity, and message receipts."""
            owner = runtime.config.get("configurable", {}).get("thread_id")
            job = self._jobs.get(task_id)
            if not owner or job is None or job.owner != owner:
                return {"error": "Unknown subagent for this conversation."}
            if not 1 <= limit <= _MAX_EVENTS:
                return {"error": "Limit must be between 1 and 50."}
            state = _LISTING_STATE.get() if not _IN_SUBAGENT.get() else None
            if (
                state is not None
                and state.owner == owner
                and state.unchanged_inspection(task_id, job, limit)
            ):
                return {
                    "task_id": task_id,
                    "status": job.status,
                    "message": f"No subagent activity changed. {_WAIT_GUIDANCE}",
                }
            return {
                "task_id": task_id,
                "status": job.status,
                "result": job.result,
                "messaging_supported": job.control.supported,
                "activity": "local model/tool metadata"
                if job.control.supported
                else "lifecycle only",
                "events": list(job.control.events)[-limit:],
                "messages": [
                    {key: receipt[key] for key in ("message_id", "status")}
                    for receipt in job.control.messages
                ],
                **({"goal": job.goal} if job.goal is not None else {}),
            }

        @tool
        async def message_subagent(
            task_id: str, message: str, runtime: ToolRuntime
        ) -> dict[str, str]:
            """Queue local-worker guidance for its next model step, not an immediate interrupt."""
            owner = runtime.config.get("configurable", {}).get("thread_id")
            job = self._jobs.get(task_id)
            if not owner or job is None or job.owner != owner:
                return {"error": "Unknown subagent for this conversation."}
            if job.status != "running":
                return {"error": "Subagent is no longer accepting messages."}
            if not job.control.supported:
                return {"error": "Messaging is supported only for Talon-built local subagents."}
            return job.control.enqueue(message)

        return [inspect_subagent, message_subagent]

    def configured(
        self,
        subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent],
    ) -> BackgroundSubagents:
        """Bind remote targets to this graph while sharing the in-memory workers."""
        middleware = copy(self)
        middleware.messageable = frozenset(
            spec["name"] for spec in subagents if "runnable" not in spec and "graph_id" not in spec
        )
        middleware._remote = {  # noqa: SLF001  # configure a copy of this middleware
            spec["name"]: cast("AsyncSubAgent", spec) for spec in subagents if "graph_id" in spec
        }
        return middleware

    def set_completion_handler(self, handler: BackgroundCompletionHandler | None) -> None:
        """Register or clear a callback invoked when a background job finishes or fails.

        When set, completed non-cancelled jobs are marked notified and handed
        immediately to `handler` instead of waiting for `results()` polling.

        Args:
            handler: Callback receiving a `BackgroundJobInfo` snapshot, or `None`.
        """
        self._on_complete_box[0] = handler

    def set_approval_handler(self, handler: ToolApprovalHandler | None) -> None:
        """Register or clear a callback that surfaces Worker tool approvals to the Owner.

        Args:
            handler: Async callback resolving a `ToolApprovalRequest`, or `None` to keep
                non-interactive subagent behavior.
        """
        self._approval_handler_box[0] = handler

    def set_lifecycle_handler(self, handler: WorkerLifecycleHandler | None) -> None:
        """Register or clear a callback invoked on Worker lifecycle transitions.

        Args:
            handler: Callback receiving `WorkerLifecycleEvent`, or `None`.
        """
        self._lifecycle_handler_box[0] = handler

    def _emit_lifecycle(self, event: WorkerLifecycleEvent) -> None:
        handler = self._lifecycle_handler_box[0]
        if handler is None:
            return
        try:
            handler(event)
        except Exception:
            logger.exception("Worker lifecycle handler failed for %s", event.task_id)

    def active_jobs(self, owner: str | None = None) -> list[BackgroundJobInfo]:
        """Return immutable snapshots of currently running or cancelling jobs.

        Args:
            owner: Optional thread filter; omit to list all active jobs in this pool.

        Returns:
            Snapshots of non-external jobs whose worker task is still active.
        """
        return [
            job.to_info(task_id)
            for task_id, job in self._jobs.items()
            if not job.external
            and (owner is None or job.owner == owner)
            and job.worker is not None
            and not job.worker.done()
        ]

    def owners(self) -> set[str]:
        """Return threads with running work, unprocessed results, or an expected reply."""
        jobs = {job.owner for job in self._jobs.values() if not job.cancelled and not job.notified}
        return jobs | {owner for owner in list(self._expected) if self.expects(owner)}

    def expect(self, owner: str, seconds: float) -> None:
        """Keep a thread's delivery route while a reply from outside Talon may arrive.

        Args:
            owner: Conversation thread that will receive the reply.
            seconds: How long the reply may take.
        """
        deadline = time.monotonic() + seconds
        self._expected[owner] = max(self._expected.get(owner, deadline), deadline)

    def expects(self, owner: str) -> bool:
        """Return whether a thread still awaits a reply; `cancel` ends the wait.

        Args:
            owner: Conversation thread to check.
        """
        deadline = self._expected.get(owner)
        if deadline is not None and deadline <= time.monotonic():
            del self._expected[owner]
            return False
        return deadline is not None

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        """Tell the main agent how far its delegations get before this turn ends."""
        if _IN_SUBAGENT.get():
            return await handler(request)
        scheduled = _SCHEDULED_TURN.get()
        instructions = _SCHEDULED_INSTRUCTIONS if scheduled else _INSTRUCTIONS
        if not scheduled:
            instructions += (
                f" You can run at most {self._max_running} background subagents concurrently, "
                f"{self._pool_scope}. "
                "Batch or stagger additional work as results arrive; excess launches are refused."
            )
        hidden = HIDDEN_ASYNC_TOOLS | _SCHEDULED_HIDDEN_TOOLS if scheduled else HIDDEN_ASYNC_TOOLS
        blocks = request.system_message.content_blocks if request.system_message else []
        message = SystemMessage(content_blocks=[*blocks, {"type": "text", "text": instructions}])
        return await handler(
            request.override(
                system_message=message,
                tools=[tool for tool in request.tools if getattr(tool, "name", "") not in hidden],
            )
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Detach the existing SDK task tool while preserving its compiled subagent graph."""
        if request.tool_call["name"] == "start_async_task" and _IN_SUBAGENT.get():
            return ToolMessage(
                "Delegate remote work from the main agent.", tool_call_id=request.tool_call["id"]
            )
        if request.tool_call["name"] not in {"task", "start_async_task"} or _IN_SUBAGENT.get():
            return await handler(request)
        # A scheduled run has nobody to talk to while a subagent works and no later turn to
        # deliver into, so it waits for the result and answers with it. Resolved after the
        # refusals above, so nested delegation stays banned, and before the lock below,
        # which guards a job table this path never touches: holding it across a whole
        # subagent would serialize a fan-out the tool node otherwise runs concurrently.
        if _SCHEDULED_TURN.get():
            return await self._inline(request, handler)
        owner = request.runtime.config.get("configurable", {}).get("thread_id")
        if not isinstance(owner, str) or not owner:
            return ToolMessage(
                "A conversation thread is required.", tool_call_id=request.tool_call["id"]
            )
        async with self._lock:
            for key in [
                key
                for key, job in self._jobs.items()
                if job.notified or (job.cancelled and job.status == "cancelled")
            ]:
                del self._jobs[key]
            if (
                len(self._jobs) >= _MAX_TASKS
                or sum(
                    job.worker is not None and not job.worker.done() for job in self._jobs.values()
                )
                >= self._max_running
            ):
                return ToolMessage(
                    "Background subagent capacity reached.", tool_call_id=request.tool_call["id"]
                )
            task_id = f"subagent-{uuid4().hex}"
            job = _Job(owner, str(request.tool_call["args"].get("subagent_type", "")))
            job.tools = request.tool_call["args"].get("tools")
            job.goal = normalize_goal(request.tool_call["args"].get("goal"))
            job.description = normalize_goal(request.tool_call["args"].get("description"))
            job.control.supported = (
                request.tool_call["name"] == "task" and job.name in self.messageable
            )
            job.control.record("started")
            self._jobs[task_id] = job
            self._emit_lifecycle(
                WorkerLifecycleEvent(
                    kind="started",
                    task_id=task_id,
                    name=job.name,
                    goal=job.goal,
                )
            )
            job.worker = asyncio.create_task(
                self._run(job, request, task_id), name=task_id, context=contextvars.copy_context()
            )
        return ToolMessage(
            f"Started background subagent. task_id: {task_id}", tool_call_id=request.tool_call["id"]
        )

    async def _inline(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Run one delegation to completion inside the calling turn.

        Reached only from a scheduled turn, which already holds the posture `_run` forces
        on a worker: no operator to answer an approval and no authorization handler.

        Nothing may propagate out of here. The tool node re-raises anything that is not a
        tool invocation error, and the runtime treats a timeout as retryable, so an
        escaping deadline would re-invoke the whole graph and relaunch every sibling
        delegation in the same assistant message.

        Args:
            request: Delegating tool call from a scheduled turn.
            handler: Downstream tool invocation, which is the subagent itself.

        Returns:
            The subagent's result, or why it produced none.
        """
        # Held for the same reason `_run` sets it: a subagent must not itself delegate.
        # Inline runs in the caller's context rather than a copy, so this has to be undone.
        token = _IN_SUBAGENT.set(True)
        try:
            # Acquired outside the deadline so a queued call spends its budget on work.
            async with self._inline_slots:
                timeout = asyncio.timeout(self._inline_timeout)
                try:
                    async with timeout:
                        if request.tool_call["name"] == "start_async_task":
                            # Not the SDK tool: that one returns a task id for a poller
                            # this turn does not have, and leaves a running entry behind
                            # on a thread every later fire of this job reuses.
                            return ToolMessage(
                                await self._run_remote(request),
                                tool_call_id=request.tool_call["id"],
                            )
                        return _clamp(await handler(request))
                except Exception as exc:
                    logger.exception("Inline subagent failed")
                    # This result reaches the model and the user: no arguments, no
                    # credentials.
                    return ToolMessage(
                        _TIMED_OUT_RESULT
                        if timeout.expired()
                        else _failure_summary(
                            exc, str(request.tool_call["args"].get("subagent_type", ""))
                        ),
                        tool_call_id=request.tool_call["id"],
                        status="error",
                    )
        finally:
            _IN_SUBAGENT.reset(token)

    async def _await_worker_approval(
        self,
        *,
        job: _Job,
        task_id: str,
        execution_timeout: asyncio.Timeout,
        handler: ToolApprovalHandler,
        request: ToolApprovalRequest,
    ) -> tuple[ToolApprovalDecision, str | None]:
        loop = asyncio.get_running_loop()
        when = execution_timeout.when()
        remaining = max(0.0, when - loop.time()) if when is not None else None
        execution_timeout.reschedule(None)
        job.awaiting_approval = True
        job.control.record("awaiting_approval")
        self._emit_lifecycle(
            WorkerLifecycleEvent(
                kind="awaiting_approval",
                task_id=task_id,
                name=job.name,
                goal=job.goal,
                pending_tools=_action_tool_names(request.action_requests),
            )
        )
        cancelled = False
        try:
            decision = await handler(request)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except ToolApprovalTimeoutError:
            job.control.record("approval_expired")
            return "reject", "Tool approval expired without Owner response."
        finally:
            job.awaiting_approval = False
            if remaining is not None:
                execution_timeout.reschedule(loop.time() + remaining)
            if not cancelled:
                self._emit_lifecycle(
                    WorkerLifecycleEvent(
                        kind="resumed",
                        task_id=task_id,
                        name=job.name,
                        goal=job.goal,
                    )
                )
        job.control.record("approval_granted" if decision == "approve" else "approval_denied")
        if decision == "approve":
            return "approve", None
        return "reject", "Denied by operator."

    def _make_approval_context(
        self,
        job: _Job,
        task_id: str,
        timeout: asyncio.Timeout,
    ) -> SubagentApprovalContext | None:
        handler = self._approval_handler_box[0]
        if handler is None:
            return None
        source_label = f"Planner Worker `{job.name}` ({task_id})"
        task_summary = _format_approval_task_summary(job.description)

        async def request_approval(
            interrupt_id: str,
            action_requests: Sequence[Mapping[str, object]],
        ) -> tuple[ToolApprovalDecision, str | None]:
            return await self._await_worker_approval(
                job=job,
                task_id=task_id,
                execution_timeout=timeout,
                handler=handler,
                request=ToolApprovalRequest(
                    conversation_id=task_id,
                    interrupt_id=interrupt_id,
                    action_requests=tuple(action_requests),
                    source_label=source_label,
                    goal=job.goal,
                    task_description=task_summary,
                ),
            )

        return SubagentApprovalContext(request_approval=request_approval)

    async def _run(self, job: _Job, request: ToolCallRequest, task_id: str) -> None:
        config: RunnableConfig = {
            "configurable": {"thread_id": task_id},
            "recursion_limit": DEFAULT_RECURSION_LIMIT,
        }
        runtime = replace(request.runtime, config=config, state=dict(request.runtime.state))
        call = {**request.tool_call, "args": {**request.tool_call["args"], "runtime": runtime}}
        timeout = asyncio.timeout(
            self._task_timeout if self._task_timeout is not None else _TASK_TIMEOUT_SECONDS
        )
        # The copied context carries the host's history scope and cron origin, which the
        # tools a subagent may hold require. It must not carry the authorization handler:
        # a flow started once the originating turn has ended would outlive the host's
        # `_clear_authorization`, stranding a pending prompt in the conversation. Enabling
        # background authorization needs host-side cleanup first.
        try:
            with (
                _IN_SUBAGENT.set(True),
                _CONSUMED_RESULTS.set(None),
                _LISTING_STATE.set(None),
                ACTIVE_CONTROL.set(job.control),
                APPROVAL_OPERATOR.set(False),
                set_authorization_handler(None),
                ACTIVE_SUBAGENT_APPROVAL.set(self._make_approval_context(job, task_id, timeout)),
            ):
                async with timeout:
                    if request.tool_call["name"] == "start_async_task":
                        job.result = await self._run_remote(request)
                        return
                    if request.tool is None:
                        job.result = "Subagent tool is unavailable"
                        return
                    result = await request.tool.ainvoke(call, config)
            if isinstance(result, Command) and isinstance(result.update, dict):
                if result.update.get("__interrupt__"):
                    job.result = "Subagent needs tool approval; the protected action has not run."
                else:
                    messages = result.update.get("messages", [])
                    job.result = (
                        _result_text(messages[-1]) if messages else "Subagent returned no result."
                    )
            else:
                job.result = _result_text(result)
            job.result = (job.result or "Subagent returned no result.")[:_MAX_RESULT_CHARACTERS]
        except asyncio.CancelledError:
            job.cancelled = True
            job.control.record("cancelled")
        except Exception as exc:
            logger.exception("Background subagent %s failed", task_id)
            # This result reaches the model and the user: no arguments, no credentials.
            job.result = _TIMED_OUT_RESULT if timeout.expired() else _failure_summary(exc, job.name)
            job.control.record("timed_out" if timeout.expired() else "error")
        finally:
            job.awaiting_approval = False
            job.control.record("finished")
            self._emit_lifecycle(
                WorkerLifecycleEvent(
                    kind="cancelled" if job.cancelled else "finished",
                    task_id=task_id,
                    name=job.name,
                    goal=job.goal,
                )
            )
            handler = self._on_complete_box[0]
            if handler is not None and not job.cancelled and job.result is not None:
                job.notified, job.notified_at = True, time.monotonic()
                try:
                    handler(job.to_info(task_id, status="finished"))
                except Exception:
                    logger.exception("Background completion handler failed for %s", task_id)

    async def _run_remote(self, request: ToolCallRequest) -> str:
        spec = self._remote[request.tool_call["args"]["subagent_type"]]
        client = get_client(
            url=spec.get("url"), headers={"x-auth-scheme": "langsmith", **spec.get("headers", {})}
        )
        stream = client.runs.stream(
            None,
            spec["graph_id"],
            input={
                "messages": [{"role": "user", "content": request.tool_call["args"]["description"]}]
            },
            stream_mode="values",
            on_disconnect="cancel",
        )
        result = "Subagent returned no result."
        async with aclosing(cast("AsyncGenerator[StreamPart]", stream)):
            async for part in stream:
                if part.event == "error":
                    msg = "Remote subagent failed"
                    raise RuntimeError(msg)
                if part.event == "values" and isinstance(part.data, dict):
                    if part.data.get("__interrupt__"):
                        result = "Subagent needs tool approval; the protected action has not run."
                    elif messages := part.data.get("messages"):
                        result = (
                            _result_text(convert_to_messages(messages)[-1])
                            or "Subagent returned no result."
                        )[:_MAX_RESULT_CHARACTERS]
        return result

    def results(self, owner: str) -> dict[str, str]:
        """Return pending results as data for the owning main agent.

        Args:
            owner: Conversation thread receiving the results.
        """
        return {
            key: job.result
            if job.external
            else f"Background subagent {job.name} ({key}) returned the following data. "
            f"Process it in the context of the user's request.\n"
            f"<subagent_result>\n{job.result}\n</subagent_result>"
            for key, job in self._jobs.items()
            if job.owner == owner
            and job.result is not None
            and not job.cancelled
            and not job.notified
        }

    def deliver(self, owner: str, name: str, text: str) -> bool:
        """Queue an already-final result from outside Talon for the owner's next turn.

        The text is passed to the main agent verbatim, so the caller frames it.
        It then follows the same delivery, retry, and acknowledgement path as a
        subagent result.

        Args:
            owner: Conversation thread receiving the result.
            name: Short source label for logs.
            text: Fully framed result text.

        Returns:
            Whether the result was queued; `False` when the job table is full.
        """
        settled = time.monotonic() - _REQUEUE_GRACE_SECONDS
        for key in [
            key
            for key, job in self._jobs.items()
            if (job.notified and job.notified_at < settled) or (job.external and job.cancelled)
        ]:
            del self._jobs[key]
        external = sum(job.external and not job.notified for job in self._jobs.values())
        if len(self._jobs) >= _MAX_TASKS or external >= _MAX_EXTERNAL:
            logger.warning("Dropped external result from %s: job table full", name)
            return False
        self._jobs[f"external-{uuid4().hex}"] = _Job(owner, name, result=text, external=True)
        return True

    def record_delivery_failure(self, results: dict[str, str]) -> list[str]:
        """Count one failed delivery and drop results the main agent cannot process.

        Args:
            results: Result IDs handed to a main-agent turn that then failed.

        Returns:
            Result IDs dropped after too many failed delivery attempts.
        """
        dropped = []
        for key in results:
            job = self._jobs.get(key)
            if job is None or job.notified:
                continue
            job.deliveries += 1
            if job.deliveries < _MAX_DELIVERIES:
                continue
            job.notified, job.notified_at = True, time.monotonic()
            job.result = f"{_UNDELIVERED_RESULT}\n{job.result}"
            dropped.append(key)
            logger.warning("Dropped undelivered background subagent result %s", key)
        return dropped

    def requeue(self, results: Iterable[str]) -> None:
        """Return acknowledged results to the pending set after an undelivered turn.

        A turn that completed its model work acknowledges the results it consumed,
        but the host may then discard its reply because a newer turn superseded it.
        The user therefore never heard about work that is already marked delivered.
        Clearing the flag offers it to the next turn instead; re-injection is
        idempotent, because the result is carried as a message keyed by its own id.

        Only the ids handed back are touched, so a result delivered by some earlier
        turn is never resurrected. An id already pruned or cancelled is skipped:
        there is nothing left to offer.

        Args:
            results: Result IDs whose turn produced a reply that was discarded.
        """
        for key in results:
            job = self._jobs.get(key)
            if job is not None and not job.cancelled:
                job.notified = False

    def acknowledge(self, results: dict[str, str]) -> None:
        """Mark results processed only after the main agent completes a turn.

        Args:
            results: Result IDs included in the completed main turn.
        """
        for key in results:
            if key in self._jobs:
                self._jobs[key].notified, self._jobs[key].notified_at = True, time.monotonic()

    async def cancel(self, owner: str | None = None) -> bool:
        """Cancel a thread's workers and discard results, or clear all at shutdown.

        Args:
            owner: Conversation to stop; omit to shut down all workers.

        Returns:
            Whether every selected worker has stopped.
        """
        if owner is None:
            self._expected.clear()
        else:
            self._expected.pop(owner, None)
        jobs = [job for job in self._jobs.values() if owner is None or job.owner == owner]
        for job in jobs:
            job.cancelled = True
        return await self._cancel_jobs(jobs)

    async def _cancel_jobs(self, jobs: list[_Job]) -> bool:
        workers = []
        for job in jobs:
            if job.worker is not None and not job.worker.done():
                job.cancelled = True
                job.worker.cancel()
                workers.append(job.worker)
        if not workers:
            return True
        _done, pending = await asyncio.wait(workers, timeout=10)
        return not pending


def _clamp(result: ToolMessage | Command) -> ToolMessage | Command:
    """Extract and bound inline subagent answer text."""
    if isinstance(result, Command):
        if not isinstance(result.update, dict):
            return result
        messages = result.update.get("messages")
        if not isinstance(messages, list) or not messages:
            return result
        return replace(
            result,
            update={**result.update, "messages": [_clamped(item) for item in messages]},
        )
    return cast("ToolMessage", _clamped(result))


def _worker_failure(terminal: object) -> str | None:
    if not isinstance(terminal, AIMessage):
        return None
    truncation = output_truncation(terminal)
    metadata = terminal.response_metadata
    details = metadata.get("incomplete_details")
    if (
        metadata.get("normalized_finish_reason") == "length"
        or (truncation is not None and truncation.reason == MAX_OUTPUT_TOKENS)
        or (isinstance(details, dict) and details.get("reason") == MAX_OUTPUT_TOKENS)
    ):
        return "Worker failed because it reached its output limit."
    # convert_to_messages places remote invalid_tool_calls in additional_kwargs.
    invalid = terminal.invalid_tool_calls or terminal.additional_kwargs.get("invalid_tool_calls")
    if invalid and not terminal.tool_calls:
        return "Worker failed because it generated a malformed tool call."
    return None


def _result_text(value: object) -> str:
    """Extract message answer text without reasoning or other non-text blocks."""
    if isinstance(value, BaseMessage):
        return _worker_failure(value) or value.text
    return value if isinstance(value, str) else str(value)


def _clamped(message: object) -> object:
    """Extract and truncate a tool message while preserving its metadata."""
    if not isinstance(message, ToolMessage):
        return message
    content = (_result_text(message) or "Subagent returned no result.")[:_MAX_RESULT_CHARACTERS]
    return message.model_copy(update={"content": content})
