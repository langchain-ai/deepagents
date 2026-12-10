"""Ticker that runs due cron jobs.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Iterator
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import httpx2
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from deepagents_talon.cron.jobs import CronJob, CronJobStore
from deepagents_talon.observability import log_event

if TYPE_CHECKING:
    from langchain_core.outputs import LLMResult

logger = logging.getLogger(__name__)

SILENT_SENTINEL = "[SILENT]"
DEFAULT_TICK_SECONDS = 60.0
_SERVER_ERRORS = range(500, 600)

RunCronJob = Callable[[CronJob], Awaitable[str]]
DeliverCronResult = Callable[[CronJob, str], Awaitable[None]]
NowFactory = Callable[[], datetime]


class ScheduledAttempt(AsyncCallbackHandler):
    """Track whether an ordinary scheduled run started a tool."""

    run_inline = True
    observed = False
    tool_may_have_started = False

    async def on_tool_start(self, *_args: object, **_kwargs: object) -> None:
        """Mark the attempt before the tool runs."""
        self.tool_may_have_started = True

    async def on_llm_end(self, response: LLMResult, **_kwargs: object) -> None:
        """Treat tool calls as possible effects because middleware can intercept them."""
        self.tool_may_have_started |= any(
            isinstance(generation, ChatGeneration)
            and isinstance(generation.message, AIMessage)
            and bool(generation.message.tool_calls)
            for generations in response.generations
            for generation in generations
        )


ACTIVE_SCHEDULED_ATTEMPT: ContextVar[ScheduledAttempt | None] = ContextVar(
    "active_scheduled_attempt", default=None
)


def _exception_chain(exc: BaseException) -> Iterator[BaseException]:
    pending = [exc]
    seen: set[int] = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        yield error
        if isinstance(error, BaseExceptionGroup):
            pending.extend(error.exceptions)
        pending.extend(cause for cause in (error.__cause__, error.__context__) if cause is not None)


def _http_status(error: BaseException) -> int:
    status = getattr(error, "status_code", None)
    if not isinstance(status, int):
        status = getattr(getattr(error, "response", None), "status_code", None)
    return status if isinstance(status, int) else 0


def _authorization_failure(error: BaseException) -> bool:
    return _http_status(error) in (401, 403) or any(
        cls.__name__
        in {
            "MCPAuthorizationError",
            "_MCPLoginRequiredError",
            "ScheduledRunRevokedError",
            "ToolApprovalTimeoutError",
        }
        for cls in type(error).__mro__
    )


def _transient_failure(error: BaseException) -> bool:
    return (
        isinstance(
            error, (ConnectionError, TimeoutError, httpx.TransportError, httpx2.TransportError)
        )
        or _http_status(error) in _SERVER_ERRORS
        or any(cls.__name__ == "APIConnectionError" for cls in type(error).__mro__)
    )


class PersistentCronScheduler:
    """Persistent minute-granularity cron scheduler.

    Args:
        store: Cron job store.
        run_job: Callback that invokes the agent for a claimed job.
        deliver_result: Callback that delivers non-silent job output.
        tick_seconds: Interval between due-job scans.
        now: Clock override for deterministic tests.
    """

    def __init__(
        self,
        *,
        store: CronJobStore,
        run_job: RunCronJob,
        deliver_result: DeliverCronResult,
        tick_seconds: float = DEFAULT_TICK_SECONDS,
        now: NowFactory | None = None,
    ) -> None:
        """Initialize the scheduler without starting the ticker."""
        if tick_seconds <= 0:
            msg = "tick_seconds must be positive"
            raise ValueError(msg)
        self.store = store
        self.run_job = run_job
        self.deliver_result = deliver_result
        self.tick_seconds = tick_seconds
        self.now = now or (lambda: datetime.now(UTC))
        self._task: asyncio.Task[None] | None = None
        self._stopped = asyncio.Event()

    async def start(self) -> None:
        """Start the scheduler ticker."""
        if self._task is not None and not self._task.done():
            return
        self._stopped.clear()
        self._task = asyncio.create_task(self._ticker(), name="talon:cron")

    async def stop(self) -> None:
        """Stop the scheduler ticker."""
        self._stopped.set()
        if self._task is None:
            return
        self._task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        self._task = None

    async def tick_once(self) -> None:
        """Remove finished jobs, then run all jobs due at the current clock value once.

        The sweep runs first and due jobs run one after another inside the
        tick, so it never removes a job that is mid-run.
        """
        current = self.now()
        for job in self.store.claim_expired_planner_wakes(now=current):
            await self._report_expired_planner_wake(job)
        self._discard_finished(current)
        jobs = self.store.due_jobs(now=current)
        log_event(logger, "cron.tick", due_count=len(jobs), now=current.isoformat())
        for job in jobs:
            await self._run_due_job(job, self.now() if job.retry_at is not None else current)

    async def _report_expired_planner_wake(self, job: CronJob) -> None:
        text = f"Job {job.id} missed its deadline. Scheduled work stopped."
        if job.claimed_at:
            text += " An earlier attempt was not acknowledged. Its effects need verification."
        try:
            await self.deliver_result(job, text)
        except Exception as exc:
            logger.exception("Could not report missed deadline for %s", job.id)
            self.store.mark_job_run(job.id, status="error", error=str(exc), now=self.now())
        else:
            self.store.mark_job_run(job.id, status="error", error=text, now=self.now())

    async def _ticker(self) -> None:
        """Scan for due jobs until stopped, surviving a failed scan.

        A tick reads the store, consults the clock, and dispatches; an
        unexpected raise from any of those would otherwise leave the task
        completed-with-exception, and since nothing awaits it but `stop`, the
        scheduler would go quiet for the life of the process with no more than
        an "exception was never retrieved" warning at collection time. Logging
        and continuing costs one missed scan instead: due jobs stay due, so the
        next tick picks them up.

        `Exception` rather than `BaseException` is deliberate --
        `asyncio.CancelledError` derives from the latter, so cancellation still
        propagates and `stop` keeps working.
        """
        while not self._stopped.is_set():
            try:
                await self.tick_once()
            except Exception as exc:
                logger.exception("Cron tick failed")
                # `log_event` JSON-encodes and redacts its fields, so untrusted
                # text off the store cannot forge a log line.
                log_event(logger, "cron.tick_failure", error=str(exc))
            # The wait happens even after a failure, so a persistently broken
            # tick retries on the normal interval instead of spinning.
            try:
                await asyncio.wait_for(self._stopped.wait(), timeout=self.tick_seconds)
            except TimeoutError:
                continue

    def _discard_finished(self, now: datetime) -> None:
        # One event with the facts rather than a completed/expired split: a job
        # can finish its last run and pass `until` in the same tick, and
        # `last_run_at` already says whether it ever ran.
        for job in self.store.discard_finished(now=now):
            log_event(
                logger,
                "cron.job_removed",
                job_id=job.id,
                job_name=job.name,
                last_run_at=None if job.last_run_at is None else job.last_run_at.isoformat(),
                until=None if job.until is None else job.until.isoformat(),
            )

    async def _run_due_job(self, job: CronJob, now: datetime) -> None:
        """Offer due wakes without acknowledging them at enqueue time."""
        claimed = self.store.advance_next_run(job.id, now=now)
        if claimed is None:
            return

        log_event(
            logger,
            "cron.dispatch",
            job_id=claimed.id,
            job_name=claimed.name,
            conversation_id=claimed.origin.conversation_id,
            next_run_at=None if claimed.next_run_at is None else claimed.next_run_at.isoformat(),
        )
        attempt = None if claimed.planner_wake else ScheduledAttempt()
        token = ACTIVE_SCHEDULED_ATTEMPT.set(attempt)
        try:
            text = await self.run_job(claimed)
        except Exception as exc:
            logger.exception("Cron job %s failed", claimed.id)
            log_event(
                logger,
                "cron.failure",
                job_id=claimed.id,
                job_name=claimed.name,
                error=str(exc),
            )
            if claimed.planner_wake:
                self.store.record_planner_wake_failure(
                    [claimed], now=self.now(), error=f"Wake dispatch failed ({type(exc).__name__})"
                )
            else:
                await self._report_failure(claimed, exc, attempt)
            return
        finally:
            ACTIVE_SCHEDULED_ATTEMPT.reset(token)

        if claimed.planner_wake:
            return
        await self._report_success(claimed, text)

    async def _report_failure(
        self, job: CronJob, exc: Exception, attempt: ScheduledAttempt | None
    ) -> None:
        errors = list(_exception_chain(exc))
        blocked = next((error for error in errors if _authorization_failure(error)), None)
        transient = next((error for error in errors if _transient_failure(error)), None)
        before_tools = (
            attempt is not None and attempt.observed and not attempt.tool_may_have_started
        )
        error_type = type(blocked or transient or exc).__name__
        retry_at = self.store.finish_claim(
            job,
            now=self.now(),
            error=error_type,
            retry=before_tools and blocked is None and transient is not None,
        )
        effects = "No tools started." if before_tools else "Effects may already have occurred."
        disposition = "This occurrence stopped." if retry_at is None else "A retry is scheduled."
        notice = (
            f"Scheduled work for {job.name} ({job.id}) did not complete. {effects} {disposition}"
        )
        try:
            await self.deliver_result(replace(job, deliver_to="thread"), notice)
        except Exception as delivery_error:
            logger.exception("Could not deliver the failure notice for cron job %s", job.id)
            log_event(
                logger,
                "cron.failure_notice",
                job_id=job.id,
                error_type=type(delivery_error).__name__,
            )

    async def _report_success(self, claimed: CronJob, text: str) -> None:
        log_event(
            logger,
            "cron.success",
            job_id=claimed.id,
            job_name=claimed.name,
            silent=is_silent(text),
            has_delivery=bool(text and not is_silent(text)),
        )
        if is_silent(text):
            self.store.finish_claim(claimed, now=self.now())
            log_event(
                logger,
                "cron.delivery_suppressed",
                job_id=claimed.id,
                job_name=claimed.name,
            )
            return
        if text:
            try:
                await self.deliver_result(claimed, text)
            except Exception as exc:
                logger.exception("Cron job %s delivery failed", claimed.id)
                log_event(
                    logger,
                    "cron.delivery_failure",
                    job_id=claimed.id,
                    job_name=claimed.name,
                    error=str(exc),
                )
                self.store.finish_claim(claimed, now=self.now(), error=f"delivery failed: {exc}")
                return
            log_event(
                logger,
                "cron.delivery",
                job_id=claimed.id,
                job_name=claimed.name,
                conversation_id=claimed.origin.conversation_id,
            )
        self.store.finish_claim(claimed, now=self.now())


def is_silent(text: str) -> bool:
    """Whether a scheduled result asks to be withheld from the chat.

    Args:
        text: Agent output produced for a scheduled job.

    Returns:
        Whether the text carries the silent sentinel at either end.
    """
    stripped = text.strip()
    return stripped.startswith(SILENT_SENTINEL) or stripped.endswith(SILENT_SENTINEL)
