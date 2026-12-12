"""Ticker that runs due cron jobs.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003

from deepagents_talon.cron.errors import CronOwnerActionRequiredError, SafeCronModelError
from deepagents_talon.cron.jobs import CronJob, CronJobStore
from deepagents_talon.observability import log_event

logger = logging.getLogger(__name__)

SILENT_SENTINEL = "[SILENT]"
DEFAULT_TICK_SECONDS = 60.0

RunCronJob = Callable[[CronJob], Awaitable[str]]
DeliverCronResult = Callable[[CronJob, str], Awaitable[None]]
NowFactory = Callable[[], datetime]

_TICK_LOCKS: weakref.WeakValueDictionary[Path, threading.Lock] = weakref.WeakValueDictionary()
_TICK_LOCKS_GUARD = threading.Lock()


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
        with _TICK_LOCKS_GUARD:
            self._tick_lock = _TICK_LOCKS.get(store.path) or threading.Lock()
            _TICK_LOCKS[store.path] = self._tick_lock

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
        if not self._tick_lock.acquire(blocking=False):
            return
        try:
            await self._tick_jobs()
        finally:
            self._tick_lock.release()

    async def _tick_jobs(self) -> None:
        current = self.now()
        for job in self.store.stop_one_shots(now=current):
            await self._report_one_shot_stop(job)
        for job in self.store.claim_expired_planner_wakes(now=current):
            await self._report_expired_planner_wake(job)
        self._discard_finished(current)
        jobs = self.store.due_jobs(now=current)
        log_event(logger, "cron.tick", due_count=len(jobs), now=current.isoformat())
        for job in jobs:
            await self._run_due_job(job, current)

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
        if job.retry_at is not None:
            now = self.now()
            stopped = self.store.stop_recurring_retry(job.id, now=now)
            if stopped is not None:
                await self._report_recurring_stop(stopped)
        claimed = self.store.advance_next_run(
            job.id, now=self.now() if job.recoverable_one_shot else now
        )
        if claimed is None:
            return

        log_event(
            logger,
            "cron.dispatch",
            job_id=claimed.id,
            job_name=claimed.name,
            conversation_id=claimed.origin.conversation_id,
            next_run_at=None if claimed.next_run_at is None else claimed.next_run_at.isoformat(),
            **(
                {"occurrence_id": claimed.occurrence_id, "attempt": claimed.attempt}
                if claimed.occurrence_id
                else {}
            ),
        )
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
            if claimed.recoverable_one_shot:
                await self._settle_one_shot(
                    claimed, _cron_failure(exc), safe_retry=isinstance(exc, SafeCronModelError)
                )
            elif claimed.planner_wake:
                self.store.record_planner_wake_failure(
                    [claimed], now=self.now(), error=f"Wake dispatch failed ({type(exc).__name__})"
                )
            else:
                await self._settle_recurring_failure(claimed, exc)
            return

        if not claimed.planner_wake:
            await self._complete_job(claimed, text)

    async def _complete_job(self, job: CronJob, text: str) -> None:
        if job.recoverable_one_shot:
            if self.store.is_current_one_shot(job):
                error = await self._deliver_output(job, text)
                if error is not None:
                    error = "Delivery outcome unknown; verify before retrying."
                await self._settle_one_shot(job, error)
            return
        error = await self._deliver_output(job, text)
        self.store.finish_recurring(
            job, now=self.now(), error=f"delivery failed: {error}" if error is not None else None
        )

    async def _settle_recurring_failure(self, job: CronJob, exc: Exception) -> None:
        updated = self.store.finish_recurring(
            job,
            now=self.now(),
            error=_cron_failure(exc) if (safe := isinstance(exc, SafeCronModelError)) else str(exc),
            safe_retry=safe,
        )
        if updated is None:
            return
        if updated.retry_at is None:
            await self._report_recurring_stop(updated, reason=None if safe else _cron_failure(exc))
        else:
            self._log_retry(job, updated.retry_at, updated.last_error)

    async def _report_recurring_stop(self, job: CronJob, *, reason: str | None = None) -> None:
        next_run = (
            f"Next regular firing: {job.next_run_at.isoformat()}."
            if job.enabled and job.next_run_at is not None
            else "There is no next firing."
        )
        await self._deliver_terminal_notice(
            job,
            f"Scheduled job {job.name} ({job.id}) failed: {reason or job.last_error} {next_run}",
        )

    async def _settle_one_shot(
        self, job: CronJob, error: str | None, *, safe_retry: bool = False
    ) -> None:
        updated = self.store.finish_one_shot(
            job, now=self.now(), error=error, safe_retry=safe_retry
        )
        if updated is None or error is None:
            return
        if updated.next_run_at is None:
            await self._report_one_shot_stop(updated)
        else:
            self._log_retry(job, updated.next_run_at, error)

    @staticmethod
    def _log_retry(job: CronJob, retry_at: datetime, error: str | None) -> None:
        log_event(
            logger,
            "cron.retry_scheduled",
            job_id=job.id,
            occurrence_id=job.occurrence_id,
            attempt=job.attempt,
            retry_at=retry_at.isoformat(),
            error=error,
        )

    async def _report_one_shot_stop(self, job: CronJob) -> None:
        log_event(
            logger,
            "cron.one_shot_stopped",
            job_id=job.id,
            occurrence_id=job.occurrence_id,
            attempt=job.attempt,
            error=job.last_error,
        )
        await self._deliver_terminal_notice(
            job, f"Scheduled job {job.id} stopped: {job.last_error}"
        )

    async def _deliver_terminal_notice(self, job: CronJob, text: str) -> None:
        try:
            await self.deliver_result(replace(job, deliver_to="thread"), text)
        except Exception:
            logger.exception("Could not deliver terminal notice for cron job %s", job.id)

    async def _deliver_output(self, claimed: CronJob, text: str) -> str | None:
        log_event(
            logger,
            "cron.success",
            job_id=claimed.id,
            job_name=claimed.name,
            silent=is_silent(text),
            has_delivery=bool(text and not is_silent(text)),
        )
        if is_silent(text):
            log_event(
                logger,
                "cron.delivery_suppressed",
                job_id=claimed.id,
                job_name=claimed.name,
            )
            return None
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
                return str(exc)
            log_event(
                logger,
                "cron.delivery",
                job_id=claimed.id,
                job_name=claimed.name,
                conversation_id=claimed.origin.conversation_id,
            )
        return None


def _cron_failure(exc: Exception) -> str:
    if isinstance(exc, SafeCronModelError):
        return "Transient model connection failure before any work was dispatched."
    if isinstance(exc, CronOwnerActionRequiredError):
        return f"{exc} Earlier effects are unknown; verify before retrying."
    return (
        f"Execution failed ({type(exc).__name__}). Outcome unknown; verify effects before retrying."
    )


def is_silent(text: str) -> bool:
    """Whether a scheduled result asks to be withheld from the chat.

    Args:
        text: Agent output produced for a scheduled job.

    Returns:
        Whether the text carries the silent sentinel at either end.
    """
    stripped = text.strip()
    return stripped.startswith(SILENT_SENTINEL) or stripped.endswith(SILENT_SENTINEL)
