"""Agent-facing cron job tool helpers.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.tools import BaseTool, tool

from deepagents_talon.cron.jobs import (
    CronJob,
    CronJobStore,
    CronOrigin,
    CronSchedule,
    DeliverTo,
    parse_until,
)
from deepagents_talon.cron.scheduler import SILENT_SENTINEL
from deepagents_talon.goal_tools import _EXECUTION

OriginFactory = Callable[[], CronOrigin]
_PAIRED_QUOTE_LENGTH = 2
_UPCOMING_COUNT = 3

SCHEDULE_HELP = """Use `in 30m`, `every 6h`, `at YYYY-MM-DD HH:MM TZ`, `daily at HH:MM TZ`,
or `cron <five fields or @macro> TZ`. Use an IANA timezone such as America/New_York for TZ.
One-shot schedules (`in ...` and `at ...`) run once. Omit repeat_times for these schedules.
When cron restricts both day-of-month and day-of-week, either can match.
For first Tuesday or last Friday, use `*` for day-of-month and `2#1` or `5L` for day-of-week."""

UNTIL_HELP = """For recurring jobs, repeat_times caps runs. The optional until sets an inclusive
deadline (`YYYY-MM-DD HH:MM TZ`), including for one-shot retries."""

DELIVER_TO_HELP = """In Slack channel threads and public Discord threads, prefer channel delivery
for later days and thread delivery for short follow-ups."""

SKILLS_HELP = "Pin up to 8 installed skills by name."

_JOB_HELP = f"""In the `prompt`, include the task, constraints, and full lookup
identifiers with required scope (e.g. workspace ID with issue IDs). For access that depends on
authorization, tell the follow-up to verify current authorization at run time for the exact
action and target. Do not store credentials or treat the schedule as authorization.
{SCHEDULE_HELP}
{UNTIL_HELP}
{DELIVER_TO_HELP}
{SKILLS_HELP}
Check the returned `upcoming` run times and fix the schedule if they disagree with the request."""

_CREATE_DESCRIPTION = f"""Schedule a self-contained prompt to run later in this conversation.
Talon posts each run's final reply to its delivery destination. Include the user's
notification rules in the job prompt, including any request for a report on every run.
For a change-only job, for example: "Report errors or blockers and any changes;
otherwise return exactly {SILENT_SENTINEL} and don't send a recap."
Scheduled jobs cannot perform actions requiring approval.
{_JOB_HELP}"""

_EDIT_DESCRIPTION = f"""Edit a job here by ID from create_job or the `jobs` in list_jobs.
Supply only changes. Set enabled to false to pause or true to resume.
Clear until with an empty string and unpin all skills with an empty list.
{_JOB_HELP}"""


class CronTools:
    """Tools scoped to Slack channels, public Discord parent channels, or conversations.

    Args:
        store: Persistent job store.
        origin: Callable returning the current conversation origin.
    """

    def __init__(self, *, store: CronJobStore, origin: OriginFactory) -> None:
        """Initialize tool helpers."""
        self.store = store
        self.origin = origin

    def _write_origin(self) -> CronOrigin:
        if _EXECUTION.get():
            msg = (
                "Cron jobs are read-only during goal work. Workers should return findings "
                "so the goal can schedule its next check with manage_goal(wait)."
            )
            raise ValueError(msg)
        return self.origin()

    def create_job(  # noqa: PLR0913  # agent tool exposes optional job fields
        self,
        *,
        prompt: str,
        schedule: str,
        name: str = "",
        repeat_times: int | None = None,
        until: str | None = None,
        deliver_to: DeliverTo = "channel",
        skills: list[str] | None = None,
    ) -> dict[str, Any]:
        """Create a scheduled job in the current conversation.

        Args:
            prompt: Prompt to run when the job fires.
            schedule: Schedule text, in any form `SCHEDULE_HELP` lists.
            name: Optional human-readable label.
            repeat_times: Optional recurring run cap. Omit for one-shot schedules.
            until: Optional end time, in the form `UNTIL_HELP` describes.
            deliver_to: Where results post, as `DELIVER_TO_HELP` describes.
            skills: Skills to pin to each run, as `SKILLS_HELP` describes.

        Returns:
            Created job as a JSON-compatible dictionary, with `upcoming` runs.
        """
        job = self.store.create_job(
            prompt=prompt,
            schedule=CronSchedule.parse(schedule),
            origin=self._write_origin(),
            name=name,
            repeat_times=repeat_times,
            until=parse_until(until) if until else None,
            deliver_to=deliver_to,
            skills=skills or (),
        )
        return _tool_job(job, upcoming=True)

    def list_jobs(self) -> list[dict[str, Any]]:
        """List jobs in the current conversation.

        Returns:
            Scoped jobs as JSON-compatible dictionaries.
        """
        return [_tool_job(job) for job in self.store.list_jobs(origin=self.origin())]

    def edit_job(  # noqa: PLR0913  # agent tool exposes optional editable fields
        self,
        job_id: str,
        *,
        name: str | None = None,
        prompt: str | None = None,
        schedule: str | None = None,
        enabled: bool | None = None,
        repeat_times: int | None = None,
        until: str | None = None,
        deliver_to: DeliverTo | None = None,
        skills: list[str] | None = None,
    ) -> dict[str, Any]:
        """Edit a scheduled job in the current conversation.

        Args:
            job_id: Job identifier.
            name: Optional replacement label.
            prompt: Optional replacement prompt.
            schedule: Optional replacement schedule text, in any form
                `SCHEDULE_HELP` lists.
            enabled: Optional enabled flag.
            repeat_times: Optional replacement recurring cap. Omit for one-shot schedules.
            until: Optional replacement end time, in the form `UNTIL_HELP`
                describes. An empty string removes the end time.
            deliver_to: Optional replacement delivery target.
            skills: Optional replacement pinned skills; an empty list unpins all.

        Returns:
            Updated job as a JSON-compatible dictionary, with `upcoming` runs.
        """
        parsed = None if schedule is None else CronSchedule.parse(schedule)
        job = self.store.edit_job(
            job_id,
            origin=self._write_origin(),
            name=name,
            prompt=prompt,
            schedule=parsed,
            enabled=enabled,
            repeat_times=repeat_times,
            until=parse_until(until) if until else None,
            clear_until=until == "",
            deliver_to=deliver_to,
            skills=skills,
        )
        return _tool_job(job, upcoming=True)

    def remove_job(self, job_id: str) -> dict[str, Any]:
        """Remove a scheduled job from the current conversation.

        Args:
            job_id: Job identifier.

        Returns:
            Removed job as a JSON-compatible dictionary.
        """
        return _tool_job(self.store.remove_job(job_id, origin=self._write_origin()))

    def as_langchain_tools(self) -> list[BaseTool]:
        """Return LangChain tools bound to this cron helper.

        Returns:
            Tools for creating, listing, editing, and removing scoped cron jobs.
        """
        return build_cron_tools(self)


def build_cron_tools(cron: CronTools) -> list[BaseTool]:
    """Build agent-facing cron management tools.

    The create and edit tools take their descriptions from shared constants so
    the schedule grammar is written once.

    Args:
        cron: Conversation-scoped cron helper.

    Returns:
        LangChain tools for cron job management.
    """

    @tool(description=_CREATE_DESCRIPTION)
    def create_job(  # noqa: PLR0913  # agent tool exposes optional job fields
        prompt: str,
        schedule: str,
        name: str = "",
        repeat_times: int | None = None,
        until: str | None = None,
        deliver_to: DeliverTo = "channel",
        skills: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return cron.create_job(
                prompt=prompt,
                schedule=schedule,
                name=name,
                repeat_times=repeat_times,
                until=_strip_optional_quotes(until),
                deliver_to=deliver_to,
                skills=skills,
            )
        except Exception as exc:  # noqa: BLE001
            return _tool_error(exc)

    @tool
    def list_jobs() -> dict[str, object] | dict[str, str]:
        """Return jobs and their count for this channel or private conversation."""
        try:
            jobs = cron.list_jobs()
            return _tool_listing("jobs", jobs, "No scheduled jobs.")
        except Exception as exc:  # noqa: BLE001
            return _tool_error(exc)

    @tool(description=_EDIT_DESCRIPTION)
    def edit_job(  # noqa: PLR0913  # agent tool exposes optional editable fields
        job_id: str,
        name: str | None = None,
        prompt: str | None = None,
        schedule: str | None = None,
        *,
        enabled: bool | None = None,
        repeat_times: int | None = None,
        until: str | None = None,
        deliver_to: DeliverTo | None = None,
        skills: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return cron.edit_job(
                _strip_quotes(job_id),
                name=_strip_optional_quotes(name),
                prompt=_strip_optional_quotes(prompt),
                schedule=_strip_optional_quotes(schedule),
                enabled=enabled,
                repeat_times=repeat_times,
                until=_strip_optional_quotes(until),
                deliver_to=deliver_to,
                skills=skills,
            )
        except Exception as exc:  # noqa: BLE001
            return _tool_error(exc)

    @tool
    def remove_job(job_id: str) -> dict[str, Any]:
        """Delete a scheduled job from this conversation.

        Args:
            job_id: Job id returned by the create or list tool.

        Returns:
            Removed job details, or an error dictionary when no scoped job matches.
        """
        try:
            return cron.remove_job(_strip_quotes(job_id))
        except Exception as exc:  # noqa: BLE001
            return _tool_error(exc)

    return [create_job, list_jobs, edit_job, remove_job]


def _tool_job(job: CronJob, *, upcoming: bool = False) -> dict[str, object]:
    data = job.to_wire()
    payload: dict[str, object] = {
        "id": data["id"],
        "name": data["name"],
        "schedule": data["schedule"],
        "repeat": data["repeat"],
        "enabled": data["enabled"],
        "next_run_at": data["next_run_at"],
        "last_run_at": data["last_run_at"],
        "last_status": data["last_status"],
        "last_error": data["last_error"],
        "until": data["until"],
    }
    payload.update(prompt=data["prompt"], deliver_to=data["deliver_to"], skills=data["skills"])
    if upcoming:
        payload["upcoming"] = [run.isoformat() for run in job.upcoming(_UPCOMING_COUNT)]
    return payload


def _tool_listing(
    key: str, items: list[dict[str, object]], empty_message: str
) -> dict[str, object]:
    """Return a listing that renders as visible tool content even when empty."""
    result: dict[str, object] = {key: items, "count": len(items)}
    if not items:
        result["message"] = empty_message
    return result


def _tool_error(exc: Exception) -> dict[str, str]:
    return {"error": str(exc)}


def _strip_optional_quotes(value: str | None) -> str | None:
    if value is None:
        return None
    return _strip_quotes(value)


def _strip_quotes(value: str) -> str:
    stripped = value.strip()
    if (
        len(stripped) >= _PAIRED_QUOTE_LENGTH
        and stripped[0] == stripped[-1]
        and stripped[0] in {'"', "'"}
    ):
        return stripped[1:-1].strip()
    return stripped
