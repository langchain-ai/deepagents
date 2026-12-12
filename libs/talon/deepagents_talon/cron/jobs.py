"""Persistent cron job records and storage.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import functools
import itertools
import json
import logging
import os
import re
import threading
import uuid
import weakref
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path  # noqa: TC003  # Store constructor annotations are inspected at runtime.
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

from deepagents_talon._files import atomic_write, fsync_directory
from deepagents_talon.cron.errors import CronJobError
from deepagents_talon.cron.expression import (
    has_consecutive_matching_days,
    iter_local_matches,
    parse_expression,
)
from deepagents_talon.interfaces import normalize_goal
from deepagents_talon.timezones import TimeZoneError, resolve_zone

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from zoneinfo import ZoneInfo

    from deepagents_talon.cron.expression import CronExpression

logger = logging.getLogger(__name__)

CRON_STORE_VERSION = 1
"""Schema version of `jobs.json`.

A file at any other version is discarded, including the unversioned bare list
that predates this envelope -- treated as v0, since it was never numbered.
"""

MIN_GRANULARITY_MINUTES = 1
MIN_PLANNER_WAKE_MINUTES = 5
"""Minimum spacing floor in minutes for self-scheduled Planner Wakes."""
MAX_SCHEDULE_TEXT_LENGTH = 200
"""Upper bound on agent-supplied schedule text, which is persisted and echoed back."""

_INTERVAL_TOKENS = 2
_WALL_CLOCK_TOKENS = 4
_CRON_MACRO_TOKENS = 3
_CRON_FIELD_TOKENS = 7
_UNTIL_TOKENS = 3
_TIME_FIELDS = 2
_MAX_HOUR = 23
_MAX_MINUTE = 59
_ISO_DATE_LENGTH = 10
_DAILY_LOOKAHEAD_DAYS = 3
"""Local dates probed when resolving the next daily fire; two always suffice."""

_WAKE_TRANSITION_PROBE_DAYS = 50 * 366
"""Bound on forward offset checks, covering the cron expression search horizon."""

_GAP_PROBE_MINUTES = 1440
"""Bound on the forward probe across a nonexistent local time; real gaps are under 2h."""

_ZONE_CACHE_SIZE = 128
"""Bound on distinct cached timezones; names originate from agent-supplied text."""

_MIN_MONTH = 1
_MAX_MONTH = 12
_MIN_DAY = 1
_MAX_DAY = 31
_MIN_YEAR = 1
_MAX_YEAR = 9999

_PLANNER_WAKE_RETRY_DELAY = timedelta(minutes=15)
_ONE_SHOT_RETRY_DELAYS = (timedelta(minutes=1), timedelta(minutes=5))
_RECURRING_RETRY_DELAYS = (
    _ONE_SHOT_RETRY_DELAYS[0],
    timedelta(minutes=2),
    _ONE_SHOT_RETRY_DELAYS[1],
)

_UNTIL_GRACE = timedelta(minutes=5)
"""How late a run scheduled inside a job's `until` window may still start.

Covers scheduler tick latency, so a run due exactly at `until` is not lost to a
tick that lands a few seconds after it. A run later than this is dropped rather
than delivered after the window the user asked for has closed.
"""

_SCHEDULE_FORMS_HELP = (
    "schedule must be 'in 30m', 'every 15m', "
    "'at 2026-09-04 13:30 America/New_York', 'daily at 08:00 America/New_York', "
    "or 'cron */15 9-17 * * mon-fri America/New_York'"
)

JobStatus = Literal["ok", "error"]
ScheduleKind = Literal["one_shot", "recurring"]
ScheduleForm = Literal["interval", "at", "daily", "cron"]
DeliverTo = Literal["thread", "channel"]

_FileIdentity = tuple[int, int, int]
"""Store file fingerprint: modification time in ns, size, and inode."""

_JOB_STATUSES: tuple[str, ...] = ("ok", "error")
_SCHEDULE_KINDS: tuple[str, ...] = ("one_shot", "recurring")
_SCHEDULE_FORMS: tuple[str, ...] = ("interval", "at", "daily", "cron")
_DELIVER_TO: tuple[str, ...] = ("thread", "channel")
MAX_PINNED_SKILLS = 8
_SKILL_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


class CronOriginDict(TypedDict):
    """Serialized delivery origin for a scheduled job."""

    conversation_id: str
    channel: str | None
    message_id: str | None
    sender_id: NotRequired[str | None]
    history_chat: NotRequired[str | None]


class CronScheduleDict(TypedDict):
    """Serialized schedule definition for a job, tagged by `form`.

    Every field a schedule computes from is stored as an integer so that
    loading a job never reparses text. `display` is the one string, carried
    verbatim and never parsed, so the agent's own phrasing survives a round
    trip: `every 2h` does not come back as `every 120m`.

    Interval schedules carry `minutes`. Wall-clock schedules carry `timezone`,
    `hour`, and `minute`; the one-shot `at` form adds `year`, `month`, `day`.
    Cron schedules carry `timezone` and the five-field `expression`, which is
    reparsed on load through a bounded cache.
    """

    form: ScheduleForm
    kind: ScheduleKind
    display: str
    minutes: NotRequired[int]
    timezone: NotRequired[str]
    year: NotRequired[int]
    month: NotRequired[int]
    day: NotRequired[int]
    hour: NotRequired[int]
    minute: NotRequired[int]
    expression: NotRequired[str]


class CronScheduleWireDict(TypedDict):
    """Model-facing schedule payload, using readable text for local wall clocks."""

    kind: ScheduleKind
    display: str
    minutes: NotRequired[int]
    form: NotRequired[ScheduleForm]
    timezone: NotRequired[str]
    local_time: NotRequired[str]
    local_date: NotRequired[str]
    expression: NotRequired[str]


class CronRepeatDict(TypedDict):
    """Serialized repeat cap for recurring jobs."""

    times: int | None
    completed: int


class CronJobDict(TypedDict):
    """Serialized cron job record.

    Timestamps are whole seconds since the Unix epoch. Cron granularity is one
    minute, so second precision loses nothing real, and `_coerce_utc` truncates
    on the way in to keep disk round trips exact rather than lossy.
    """

    id: str
    assistant_id: str
    name: str
    prompt: str
    schedule: CronScheduleDict
    repeat: CronRepeatDict
    enabled: bool
    created_at: int
    next_run_at: int | None
    last_run_at: int | None
    last_status: JobStatus | None
    last_error: str | None
    origin: CronOriginDict
    until: NotRequired[int | None]
    claimed_at: NotRequired[int | None]
    occurrence_id: NotRequired[str]
    attempt: NotRequired[int]
    retry_at: NotRequired[int]
    deliver_to: NotRequired[DeliverTo]
    skills: NotRequired[list[str]]
    planner_wake: NotRequired[bool]
    goal: NotRequired[str | None]
    paused_by_planner_off: NotRequired[bool]


class CronJobWireDict(TypedDict):
    """Model-facing job payload, using ISO-8601 timestamps."""

    id: str
    assistant_id: str
    name: str
    prompt: str
    schedule: CronScheduleWireDict
    repeat: CronRepeatDict
    enabled: bool
    created_at: str
    next_run_at: str | None
    last_run_at: str | None
    last_status: JobStatus | None
    last_error: str | None
    origin: CronOriginDict
    until: str | None
    claimed_at: str | None
    deliver_to: DeliverTo
    skills: list[str]
    planner_wake: NotRequired[bool]
    goal: NotRequired[str | None]
    paused_by_planner_off: NotRequired[bool]


class CronStoreDict(TypedDict):
    """Versioned envelope wrapping the persisted job list."""

    version: int
    jobs: list[CronJobDict]


@dataclass(frozen=True, slots=True)
class CronOrigin:
    """Conversation that receives scheduled job results.

    Args:
        conversation_id: Channel-specific conversation identifier.
        channel: Optional channel provider name used by hosts with multiple channels.
        message_id: Optional source message id that created or edited the job.
        sender_id: Optional channel sender id of whoever created the job, so
            revoking a paired sender can find jobs they made in shared chats.
        history_chat: Optional parent channel used for history in public Discord or Slack threads.
    """

    conversation_id: str
    channel: str | None = None
    message_id: str | None = None
    sender_id: str | None = None
    history_chat: str | None = None

    def to_dict(self) -> CronOriginDict:
        """Serialize this origin for disk storage.

        Returns:
            JSON-compatible origin dictionary.
        """
        return {
            "conversation_id": self.conversation_id,
            "channel": self.channel,
            "message_id": self.message_id,
            "sender_id": self.sender_id,
            "history_chat": self.history_chat,
        }

    @classmethod
    def from_dict(cls, data: object) -> CronOrigin:
        """Deserialize a cron origin from disk.

        Args:
            data: JSON origin dictionary.

        Returns:
            Parsed cron origin.

        Raises:
            CronJobError: If a field is missing or has the wrong type.
        """
        record = _as_record(data)
        return cls(
            conversation_id=_str_field(record, "conversation_id"),
            channel=_optional_str_field(record, "channel"),
            message_id=_optional_str_field(record, "message_id"),
            sender_id=_optional_str_field(record, "sender_id"),
            history_chat=_optional_str_field(record, "history_chat"),
        )


PLANNER_WAKE_ORIGIN = CronOrigin(conversation_id="__planner__", channel="__planner__")
"""Internal origin isolating Planner Wakes from channel-scoped user crons."""


@dataclass(frozen=True, slots=True)
class CronSchedule:
    """Minute-granularity schedule for a cron job.

    !!! warning "Breaking change"
        The wall-clock fields changed shape. `local_time="08:00"` became the
        integer pair `hour=8, minute=0`, and `local_date` went from a
        `YYYY-MM-DD` string to a `date`. Callers that constructed a wall-clock
        schedule directly must be updated; positional callers are affected
        silently, since strings now land where integers are expected. Prefer
        `parse`, which is the supported way to build any form.

    The first three fields keep the argument positions they have always had, so
    `CronSchedule("recurring", 15, "every 15m")` still constructs an interval
    schedule. Wall-clock and cron forms pass `minutes=None`.

    Args:
        kind: Whether the schedule is one-shot or recurring.
        minutes: Delay or interval in minutes, or `None` for wall-clock forms.
        display: Human-readable schedule text. Canonicalized for wall-clock forms.
        form: Which arithmetic computes the next run.
        timezone: IANA timezone name. Wall-clock and cron schedules only.
        hour: Local wall-clock hour, 0-23. Wall-clock schedules only.
        minute: Local wall-clock minute, 0-59. Wall-clock schedules only.
        local_date: Local calendar date. One-shot wall-clock schedules only.
        expression: Five-field cron expression or `@` macro. Cron schedules only.
    """

    kind: ScheduleKind
    minutes: int | None
    display: str
    form: ScheduleForm = "interval"
    timezone: str | None = None
    hour: int | None = None
    minute: int | None = None
    local_date: date | None = None
    expression: str | None = None

    def __post_init__(self) -> None:
        """Validate the fields required by this schedule form.

        Raises:
            CronJobError: If the field combination is invalid for `form`.
        """
        if len(self.display) > MAX_SCHEDULE_TEXT_LENGTH:
            msg = f"schedule text must be at most {MAX_SCHEDULE_TEXT_LENGTH} characters"
            raise CronJobError(msg)
        if self.form == "interval":
            self._validate_interval()
        elif self.form == "cron":
            self._validate_cron()
        else:
            self._validate_wall_clock()

    def _validate_interval(self) -> None:
        if self.minutes is None:
            msg = "interval schedules require a minute count"
            raise CronJobError(msg)
        if self.minutes < MIN_GRANULARITY_MINUTES:
            msg = "cron schedules must be at least 1 minute"
            raise CronJobError(msg)
        if (
            self.timezone is not None
            or self.hour is not None
            or self.minute is not None
            or self.local_date is not None
            or self.expression is not None
        ):
            msg = "interval schedules cannot carry wall-clock fields"
            raise CronJobError(msg)

    def _validate_cron(self) -> None:
        if self.kind != "recurring":
            msg = "cron-expression schedules are always recurring"
            raise CronJobError(msg)
        if self.timezone is None or self.expression is None:
            msg = "cron-expression schedules require a timezone and an expression"
            raise CronJobError(msg)
        if (
            self.minutes is not None
            or self.hour is not None
            or self.minute is not None
            or self.local_date is not None
        ):
            msg = "cron-expression schedules carry only a timezone and an expression"
            raise CronJobError(msg)
        _resolve_zone(self.timezone)
        parse_expression(self.expression)

    def _validate_wall_clock(self) -> None:
        if self.minutes is not None:
            msg = "wall-clock schedules cannot carry a minute count"
            raise CronJobError(msg)
        if self.expression is not None:
            msg = "wall-clock schedules cannot carry a cron expression"
            raise CronJobError(msg)
        if self.timezone is None or self.hour is None or self.minute is None:
            msg = "wall-clock schedules require a timezone, an hour, and a minute"
            raise CronJobError(msg)
        _resolve_zone(self.timezone)
        if not 0 <= self.hour <= _MAX_HOUR or not 0 <= self.minute <= _MAX_MINUTE:
            msg = f"{self.hour}:{self.minute} is not a valid 24-hour local time"
            raise CronJobError(msg)
        if self.form == "at":
            if self.local_date is None:
                msg = "one-shot wall-clock schedules require a local date"
                raise CronJobError(msg)
        elif self.local_date is not None:
            msg = "daily schedules cannot carry a local date"
            raise CronJobError(msg)

    @classmethod
    def parse(cls, value: str) -> CronSchedule:
        """Parse a supported schedule string.

        Recognized forms are `in 30m`, `every 15m`,
        `at YYYY-MM-DD HH:MM <tz>`, `daily at HH:MM <tz>`, and
        `cron <minute> <hour> <day-of-month> <month> <day-of-week> <tz>` (or
        `cron @daily <tz>`), where `<tz>` is a required IANA timezone name such
        as `America/New_York`.

        Keywords are matched case-insensitively; the timezone token keeps its
        original case because IANA keys are case-sensitive on Linux.

        Args:
            value: Schedule text.

        Returns:
            Parsed schedule.

        Raises:
            CronJobError: If the schedule string is unsupported.
        """
        if len(value) > MAX_SCHEDULE_TEXT_LENGTH:
            msg = f"schedule text must be at most {MAX_SCHEDULE_TEXT_LENGTH} characters"
            raise CronJobError(msg)
        tokens = value.split()
        if len(tokens) == _INTERVAL_TOKENS:
            head = tokens[0].lower()
            if head == "in":
                return cls(
                    kind="one_shot",
                    display=" ".join(tokens),
                    minutes=_parse_duration_minutes(tokens[1]),
                )
            if head == "every":
                return cls(
                    kind="recurring",
                    display=" ".join(tokens),
                    minutes=_parse_duration_minutes(tokens[1]),
                )
        if len(tokens) == _WALL_CLOCK_TOKENS:
            if tokens[0].lower() == "at":
                return cls._at(tokens[1], tokens[2], tokens[3])
            if tokens[0].lower() == "daily" and tokens[1].lower() == "at":
                return cls._daily(tokens[2], tokens[3])
        if tokens and tokens[0].lower() == "cron":
            return cls._cron(tokens[1:])
        raise CronJobError(_SCHEDULE_FORMS_HELP)

    @classmethod
    def _cron(cls, tokens: list[str]) -> CronSchedule:
        if len(tokens) not in {_CRON_MACRO_TOKENS - 1, _CRON_FIELD_TOKENS - 1}:
            msg = (
                "cron schedules must look like 'cron */15 9-17 * * mon-fri America/New_York' "
                "or 'cron @daily America/New_York': five fields (or one @ macro) and "
                "an IANA timezone"
            )
            raise CronJobError(msg)
        *fields, zone_name = tokens
        expression = " ".join(field.lower() for field in fields)
        parse_expression(expression)
        _resolve_zone(zone_name)
        return cls(
            kind="recurring",
            minutes=None,
            display=f"cron {expression} {zone_name}",
            form="cron",
            timezone=zone_name,
            expression=expression,
        )

    @classmethod
    def _at(cls, date_text: str, time_text: str, zone_name: str) -> CronSchedule:
        local_date = _parse_local_date(date_text)
        hour, minute = _parse_local_time(time_text)
        _resolve_zone(zone_name)
        return cls(
            kind="one_shot",
            minutes=None,
            display=f"at {local_date.isoformat()} {_format_local_time(hour, minute)} {zone_name}",
            form="at",
            timezone=zone_name,
            hour=hour,
            minute=minute,
            local_date=local_date,
        )

    @classmethod
    def _daily(cls, time_text: str, zone_name: str) -> CronSchedule:
        hour, minute = _parse_local_time(time_text)
        _resolve_zone(zone_name)
        return cls(
            kind="recurring",
            minutes=None,
            display=f"daily at {_format_local_time(hour, minute)} {zone_name}",
            form="daily",
            timezone=zone_name,
            hour=hour,
            minute=minute,
        )

    def next_after(self, now: datetime, *, previous: datetime | None = None) -> datetime:
        """Return the next scheduled run after `now`.

        The result is always strictly greater than `now` except for a one-shot
        `at` schedule whose instant has already passed, which is reported by
        `CronJobStore` rather than silently rescheduled.

        Args:
            now: Current timestamp.
            previous: Previous `next_run_at`, supplied when advancing a job that
                just fired. Interval schedules stay phase-locked to it instead
                of drifting by the scheduler's tick latency.

        Returns:
            Next run timestamp in UTC.
        """
        if self.form == "interval":
            return self._next_interval(now, previous)
        zone = _resolve_zone(cast("str", self.timezone))
        if self.form == "cron":
            return _next_cron_instant(now, zone, cast("str", self.expression))
        hour, minute = cast("int", self.hour), cast("int", self.minute)
        if self.form == "at":
            naive = datetime.combine(cast("date", self.local_date), time(hour, minute))
            return _localize(naive, zone).astimezone(UTC)
        return _next_daily_instant(now, zone, hour, minute)

    def _next_interval(self, now: datetime, previous: datetime | None) -> datetime:
        interval = timedelta(minutes=cast("int", self.minutes))
        if previous is None or previous > now:
            return now + interval
        return previous + interval * ((now - previous) // interval + 1)

    def to_dict(self) -> CronScheduleDict:
        """Serialize this schedule for disk storage.

        Only the keys the schedule form uses are emitted, all of them integers
        apart from `display` and the timezone name.

        Returns:
            JSON-compatible schedule dictionary.
        """
        data: CronScheduleDict = {
            "form": self.form,
            "kind": self.kind,
            "display": self.display,
        }
        if self.minutes is not None:
            data["minutes"] = self.minutes
        if self.timezone is not None:
            data["timezone"] = self.timezone
        if self.hour is not None and self.minute is not None:
            data["hour"] = self.hour
            data["minute"] = self.minute
        if self.expression is not None:
            data["expression"] = self.expression
        if self.local_date is not None:
            data["year"] = self.local_date.year
            data["month"] = self.local_date.month
            data["day"] = self.local_date.day
        return data

    def to_wire(self) -> CronScheduleWireDict:
        """Render this schedule for the model-facing tool payload.

        Local wall clocks become `HH:MM` and `YYYY-MM-DD` text, which reads
        better to a model than bare integers. Only tool calls pay this cost;
        the scheduler's hot path never touches it.

        Returns:
            JSON-compatible schedule dictionary.
        """
        data: CronScheduleWireDict = {"kind": self.kind, "display": self.display}
        if self.minutes is not None:
            data["minutes"] = self.minutes
        if self.form != "interval":
            data["form"] = self.form
            data["timezone"] = cast("str", self.timezone)
        if self.hour is not None and self.minute is not None:
            data["local_time"] = _format_local_time(self.hour, self.minute)
        if self.local_date is not None:
            data["local_date"] = self.local_date.isoformat()
        if self.expression is not None:
            data["expression"] = self.expression
        return data

    @classmethod
    def from_dict(cls, data: object) -> CronSchedule:
        """Deserialize a cron schedule from disk.

        Every field is type-checked before use: the file is a trust boundary,
        and a malformed record must surface as `CronJobError` rather than an
        arbitrary exception from deep inside the scheduler loop.

        Args:
            data: JSON schedule dictionary.

        Returns:
            Parsed cron schedule.

        Raises:
            CronJobError: If a field is missing or has the wrong type.
        """
        record = _as_record(data)
        return cls(
            kind=cast("ScheduleKind", _literal_field(record, "kind", _SCHEDULE_KINDS)),
            minutes=_optional_int_field(record, "minutes"),
            display=_str_field(record, "display"),
            form=cast("ScheduleForm", _literal_field(record, "form", _SCHEDULE_FORMS)),
            timezone=_optional_str_field(record, "timezone"),
            hour=_optional_int_field(record, "hour"),
            minute=_optional_int_field(record, "minute"),
            local_date=_optional_date_fields(record),
            expression=_optional_str_field(record, "expression"),
        )


@dataclass(frozen=True, slots=True)
class CronRepeat:
    """Optional cap for recurring cron jobs.

    Args:
        times: Maximum scheduled attempts, or `None` for unlimited recurrence.
        completed: Number of intervals already claimed for execution.
    """

    times: int | None = None
    completed: int = 0

    def __post_init__(self) -> None:
        """Validate repeat cap values."""
        if self.times is not None and self.times < 1:
            msg = "repeat cap must be at least 1"
            raise CronJobError(msg)
        if self.completed < 0:
            msg = "repeat completed count cannot be negative"
            raise CronJobError(msg)

    def claim(self) -> CronRepeat:
        """Return repeat state after claiming one scheduled attempt.

        Returns:
            Updated repeat state.
        """
        return replace(self, completed=self.completed + 1)

    @property
    def exhausted(self) -> bool:
        """Whether the repeat cap has been reached."""
        return self.times is not None and self.completed >= self.times

    def to_dict(self) -> CronRepeatDict:
        """Serialize this repeat state for disk storage.

        Returns:
            JSON-compatible repeat dictionary.
        """
        return {"times": self.times, "completed": self.completed}

    @classmethod
    def from_dict(cls, data: object) -> CronRepeat:
        """Deserialize repeat state from disk.

        Args:
            data: JSON repeat dictionary.

        Returns:
            Parsed repeat state.

        Raises:
            CronJobError: If a field has the wrong type.
        """
        record = _as_record(data)
        return cls(
            times=_optional_int_field(record, "times"),
            completed=_optional_int_field(record, "completed") or 0,
        )


@dataclass(frozen=True, slots=True)
class CronJob:
    """Persistent cron job record.

    Args:
        id: Stable job identifier.
        assistant_id: Owning assistant namespace.
        name: Human-readable label.
        prompt: Prompt passed to the agent when the job fires.
        schedule: Job schedule.
        repeat: Optional repeat cap.
        enabled: Whether this job may run.
        created_at: Creation timestamp.
        next_run_at: Next due timestamp, or `None` for completed jobs.
        last_run_at: Last attempted run timestamp.
        last_status: Last run outcome.
        last_error: Last run error text.
        origin: Conversation that receives results.
        until: Last instant a recurring job may run, inclusive. The job is
            deleted once it passes.
        claimed_at: When the scheduler claimed the current run, or `None` once
            its outcome is recorded. Still set after a restart means the run
            was interrupted and its outcome is unknown.
        deliver_to: Where results post when the origin is a channel thread:
            `channel` posts to the parent channel, `thread` replies in the thread.
        skills: Skill names whose full instructions load into each run.
        planner_wake: Whether this record is a direct Planner Wake rather than a user cron.
        goal: Optional Goal label associated with a Planner Wake.
        occurrence_id: Stable identifier shared by attempts of a Main cron occurrence.
        attempt: Number of attempts claimed for that occurrence.
        retry_at: Pending recurring retry, independent of the regular schedule.
        paused_by_planner_off: Whether `/planner off` paused this Planner Wake so
            `/planner on` can resume it without overriding Planner-paused wakes.
    """

    id: str
    assistant_id: str
    name: str
    prompt: str
    schedule: CronSchedule
    repeat: CronRepeat
    enabled: bool
    created_at: datetime
    next_run_at: datetime | None
    last_run_at: datetime | None
    last_status: JobStatus | None
    last_error: str | None
    origin: CronOrigin
    until: datetime | None = None
    claimed_at: datetime | None = None
    deliver_to: DeliverTo = "channel"
    skills: tuple[str, ...] = ()
    planner_wake: bool = field(default=False, kw_only=True)
    goal: str | None = field(default=None, kw_only=True)
    paused_by_planner_off: bool = field(default=False, kw_only=True)
    occurrence_id: str | None = field(default=None, kw_only=True)
    attempt: int = field(default=0, kw_only=True)
    retry_at: datetime | None = field(default=None, kw_only=True)

    @property
    def recoverable_one_shot(self) -> bool:
        """Whether this job uses Main's one-shot recovery protocol."""
        return self.schedule.kind == "one_shot" and not self.planner_wake

    @property
    def planner_wake_retry_at(self) -> datetime | None:
        """Return the earliest retry time for the failed current occurrence."""
        if (
            self.planner_wake
            and self.last_status == "error"
            and self.claimed_at is not None
            and self.last_run_at is not None
            and self.last_run_at >= self.claimed_at
        ):
            return self.last_run_at + _PLANNER_WAKE_RETRY_DELAY
        return None

    def upcoming(self, count: int = 3) -> list[datetime]:
        """Return the next few scheduled runs, honoring `until` and the repeat cap.

        Lets the agent check a schedule against what the user asked for, which
        catches a misread cron expression before it fires.

        Args:
            count: Maximum number of runs to return.

        Returns:
            Upcoming run timestamps in UTC, soonest first.
        """
        remaining = count
        if self.repeat.times is not None:
            remaining = min(count, self.repeat.times - self.repeat.completed)
        runs: list[datetime] = []
        current = self.next_run_at
        while current is not None and len(runs) < remaining:
            if self.until is not None and current > self.until:
                break
            runs.append(current)
            if self.schedule.kind == "one_shot":
                break
            current = self.schedule.next_after(current, previous=current)
        return runs

    def to_dict(self) -> CronJobDict:
        """Serialize this job for disk storage.

        Returns:
            JSON-compatible job dictionary.
        """
        return {
            "id": self.id,
            "assistant_id": self.assistant_id,
            "name": self.name,
            "prompt": self.prompt,
            "schedule": self.schedule.to_dict(),
            "repeat": self.repeat.to_dict(),
            "enabled": self.enabled,
            "created_at": _to_epoch(self.created_at),
            "next_run_at": _to_optional_epoch(self.next_run_at),
            "last_run_at": _to_optional_epoch(self.last_run_at),
            "last_status": self.last_status,
            "last_error": self.last_error,
            "origin": self.origin.to_dict(),
            "until": _to_optional_epoch(self.until),
            "claimed_at": _to_optional_epoch(self.claimed_at),
            "deliver_to": self.deliver_to,
            "skills": list(self.skills),
            **(
                {"occurrence_id": self.occurrence_id, "attempt": self.attempt}
                if self.occurrence_id
                else {}
            ),
            **({"retry_at": _to_epoch(self.retry_at)} if self.retry_at is not None else {}),
            **({"planner_wake": True} if self.planner_wake else {}),
            **({"goal": self.goal} if self.goal is not None else {}),
            **({"paused_by_planner_off": True} if self.paused_by_planner_off else {}),
        }

    def to_wire(self) -> CronJobWireDict:
        """Render this job for the model-facing tool payload.

        Identical to `to_dict` except that timestamps are ISO-8601 text and the
        schedule uses `to_wire`, so what the model reads is unchanged by the
        integer disk encoding.

        Returns:
            JSON-compatible job dictionary.
        """
        return {
            "id": self.id,
            "assistant_id": self.assistant_id,
            "name": self.name,
            "prompt": self.prompt,
            "schedule": self.schedule.to_wire(),
            "repeat": self.repeat.to_dict(),
            "enabled": self.enabled,
            "created_at": _format_time(self.created_at),
            "next_run_at": _format_optional_time(self.next_run_at),
            "last_run_at": _format_optional_time(self.last_run_at),
            "last_status": self.last_status,
            "last_error": self.last_error,
            "origin": self.origin.to_dict(),
            "until": _format_optional_time(self.until),
            "claimed_at": _format_optional_time(self.claimed_at),
            "deliver_to": self.deliver_to,
            "skills": list(self.skills),
            **({"planner_wake": True} if self.planner_wake else {}),
            **({"goal": self.goal} if self.goal is not None else {}),
            **({"paused_by_planner_off": True} if self.paused_by_planner_off else {}),
        }

    @classmethod
    def from_dict(cls, data: object) -> CronJob:
        """Deserialize a cron job from disk.

        Args:
            data: JSON job dictionary.

        Returns:
            Parsed cron job.

        Raises:
            CronJobError: If a field is missing or has the wrong type.
        """
        record = _as_record(data)
        return cls(
            id=_str_field(record, "id"),
            assistant_id=_str_field(record, "assistant_id"),
            name=_str_field(record, "name"),
            prompt=_str_field(record, "prompt"),
            schedule=CronSchedule.from_dict(record.get("schedule")),
            repeat=CronRepeat.from_dict(record.get("repeat")),
            enabled=_bool_field(record, "enabled"),
            created_at=_from_epoch(_int_field(record, "created_at")),
            next_run_at=_from_optional_epoch(_optional_int_field(record, "next_run_at")),
            last_run_at=_from_optional_epoch(_optional_int_field(record, "last_run_at")),
            last_status=cast(
                "JobStatus | None",
                _optional_literal_field(record, "last_status", _JOB_STATUSES),
            ),
            last_error=_optional_str_field(record, "last_error"),
            origin=CronOrigin.from_dict(record.get("origin")),
            until=_from_optional_epoch(_optional_int_field(record, "until")),
            claimed_at=_from_optional_epoch(_optional_int_field(record, "claimed_at")),
            # Jobs saved before this field existed default to the channel.
            deliver_to=cast(
                "DeliverTo",
                _optional_literal_field(record, "deliver_to", _DELIVER_TO) or "channel",
            ),
            # Jobs saved before this field existed pin no skills.
            skills=pinned_skills(_list_field(record, "skills")),
            planner_wake=_optional_bool_field(record, "planner_wake"),
            goal=_optional_str_field(record, "goal"),
            paused_by_planner_off=_optional_bool_field(record, "paused_by_planner_off"),
            occurrence_id=_optional_str_field(record, "occurrence_id"),
            attempt=_optional_int_field(record, "attempt") or 0,
            retry_at=_from_optional_epoch(_optional_int_field(record, "retry_at")),
        )


_STORE_LOCKS: weakref.WeakValueDictionary[Path, threading.RLock] = weakref.WeakValueDictionary()
_STORE_LOCKS_GUARD = threading.Lock()


def _store_lock(path: Path) -> threading.RLock:
    """Share a lock across live stores addressing the same resolved path."""
    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(path)
        if lock is None:
            lock = threading.RLock()
            _STORE_LOCKS[path] = lock
        return lock


class CronJobStore:
    """JSON-backed store for assistant-scoped cron jobs.

    Stores sharing a resolved file path serialize reads and complete mutations
    within this process. Reentrant locking permits mutations to call read helpers.
    Other processes and external file writers are not coordinated; each file must
    have a single owning process. Locks cover storage only, never job execution
    or delivery.
    """

    def __init__(self, *, assistant_id: str, cron_dir: Path) -> None:
        """Initialize the store.

        Args:
            assistant_id: Owning assistant namespace.
            cron_dir: Directory that contains `jobs.json`.
        """
        self.assistant_id = assistant_id
        self.cron_dir = cron_dir.resolve()
        self.path = self.cron_dir / "jobs.json"
        self._lock = _store_lock(self.path)
        self._cache: list[CronJob] | None = None
        self._cache_identity: _FileIdentity | None = None

    def create_job(  # noqa: PLR0913  # job creation exposes the persisted CRON_JOB fields
        self,
        *,
        prompt: str,
        schedule: CronSchedule,
        origin: CronOrigin,
        name: str = "",
        repeat_times: int | None = None,
        until: datetime | None = None,
        deliver_to: DeliverTo = "channel",
        skills: Sequence[str] = (),
        now: datetime | None = None,
    ) -> CronJob:
        """Create and persist a cron job.

        Args:
            prompt: Prompt passed to the agent when the job fires.
            schedule: Job schedule.
            origin: Conversation that receives results.
            name: Human-readable label.
            repeat_times: Optional cap for recurring jobs.
            until: Optional last instant a recurring job may run, inclusive.
            deliver_to: Whether a thread origin's results post to its channel or thread.
            skills: Skill names to pin to each run; see `pinned_skills`.
            now: Creation time override for deterministic tests.

        Returns:
            Created job record.

        Raises:
            CronJobError: If the options do not fit the schedule, no run falls
                before `until`, or a skill name is invalid.
        """
        pinned = pinned_skills(skills)
        with self._lock:
            current = _coerce_utc(now)
            repeat = CronRepeat(times=repeat_times)
            if schedule.kind == "one_shot" and repeat_times is not None:
                msg = "repeat cap is only valid for recurring jobs"
                raise CronJobError(msg)
            until = None if until is None else _coerce_utc(until)
            next_run_at = _first_run_at(schedule, current)
            _check_until(schedule, next_run_at, until, allow_one_shot=True)
            job = CronJob(
                id=uuid.uuid4().hex[:12],
                assistant_id=self.assistant_id,
                name=name,
                prompt=prompt,
                schedule=schedule,
                repeat=repeat,
                enabled=True,
                created_at=current,
                next_run_at=next_run_at,
                last_run_at=None,
                last_status=None,
                last_error=None,
                origin=origin,
                until=until,
                deliver_to=deliver_to,
                skills=pinned,
            )
            jobs = [*self.list_jobs(), job]
            self._write_jobs(jobs)
            return job

    def list_jobs(self, *, origin: CronOrigin | None = None) -> list[CronJob]:
        """List jobs, optionally scoped to an origin conversation.

        Args:
            origin: Optional origin scope. When provided, Planner Wakes are excluded.

        Returns:
            Stored jobs sorted by creation time.
        """
        jobs = self._read_jobs()
        if origin is None:
            return jobs
        return [
            job for job in jobs if not job.planner_wake and _same_origin_scope(job.origin, origin)
        ]

    def create_planner_wake(  # noqa: PLR0913  # mirrors optional wake fields
        self,
        *,
        prompt: str,
        schedule: CronSchedule,
        goal: str | None = None,
        name: str = "",
        repeat_times: int | None = None,
        until: datetime | None = None,
        now: datetime | None = None,
    ) -> CronJob:
        """Create and persist a direct Planner Wake enforcing the 5-minute floor.

        Args:
            prompt: Wake reason/prompt delivered directly to the Planner.
            schedule: Wake schedule (must satisfy the 5-minute spacing floor).
            goal: Optional Goal label for grouping and filtering wakes.
            name: Optional human-readable label.
            repeat_times: Optional cap for recurring wakes.
            until: Optional inclusive end instant for recurring wakes.
            now: Creation timestamp override for deterministic tests.

        Returns:
            Created Planner Wake record.

        Raises:
            CronJobError: If the schedule violates the 5-minute spacing floor or
                options do not fit the schedule.
        """
        with self._lock:
            current = _coerce_utc(now)
            repeat = CronRepeat(times=repeat_times)
            if schedule.kind == "one_shot" and repeat_times is not None:
                msg = "repeat cap is only valid for recurring jobs"
                raise CronJobError(msg)
            until = None if until is None else _coerce_utc(until)
            next_run_at = _first_run_at(schedule, current)
            _check_planner_wake_spacing(schedule, current, next_run_at)
            _check_until(schedule, next_run_at, until)
            job = CronJob(
                id=uuid.uuid4().hex[:12],
                assistant_id=self.assistant_id,
                name=name,
                prompt=prompt,
                schedule=schedule,
                repeat=repeat,
                enabled=True,
                created_at=current,
                next_run_at=next_run_at,
                last_run_at=None,
                last_status=None,
                last_error=None,
                origin=PLANNER_WAKE_ORIGIN,
                until=until,
                planner_wake=True,
                goal=normalize_goal(goal),
            )
            self._write_jobs([*self.list_jobs(), job])
            return job

    def list_planner_wakes(self, *, goal: str | None = None) -> list[CronJob]:
        """List stored Planner Wakes, optionally filtered by `goal` label.

        Args:
            goal: Optional exact Goal label filter.

        Returns:
            Matching Planner Wake records sorted by creation time.
        """
        normalized = normalize_goal(goal)
        return [
            job
            for job in self._read_jobs()
            if job.planner_wake and (normalized is None or job.goal == normalized)
        ]

    def edit_planner_wake(  # noqa: PLR0913  # mirrors optional editable wake fields
        self,
        job_id: str,
        *,
        prompt: str | None = None,
        schedule: CronSchedule | None = None,
        goal: str | None = None,
        clear_goal: bool = False,
        name: str | None = None,
        enabled: bool | None = None,
        repeat_times: int | None = None,
        until: datetime | None = None,
        clear_until: bool = False,
        now: datetime | None = None,
    ) -> CronJob:
        """Edit an existing Planner Wake.

        Args:
            job_id: Wake identifier.
            prompt: Optional replacement wake reason/prompt.
            schedule: Optional replacement schedule (checked against 5-minute floor).
            goal: Optional replacement Goal label.
            clear_goal: Remove the Goal label.
            name: Optional replacement label.
            enabled: Optional enabled flag (clears `paused_by_planner_off`).
            repeat_times: Optional replacement repeat cap for recurring wakes.
            until: Optional replacement end instant.
            clear_until: Remove the `until` bound.
            now: Timestamp override for recalculating `next_run_at`.

        Returns:
            Updated Planner Wake record.

        Raises:
            CronJobError: If no Planner Wake matches or the schedule is invalid.
        """
        with self._lock:
            if until is not None and clear_until:
                msg = "pass either until or clear_until, not both"
                raise CronJobError(msg)
            jobs = self.list_jobs()
            current = _coerce_utc(now)
            updated: CronJob | None = None
            result: list[CronJob] = []
            for job in jobs:
                if job.id != job_id or not job.planner_wake:
                    result.append(job)
                    continue
                updated = _apply_planner_wake_edit(
                    job,
                    current=current,
                    prompt=prompt,
                    schedule=schedule,
                    goal=goal,
                    clear_goal=clear_goal,
                    name=name,
                    enabled=enabled,
                    repeat_times=repeat_times,
                    until=until,
                    clear_until=clear_until,
                )
                result.append(updated)
            if updated is None:
                msg = f"planner wake not found: {job_id}"
                raise CronJobError(msg)
            self._write_jobs(result)
            return updated

    def remove_planner_wake(self, job_id: str) -> CronJob:
        """Remove a Planner Wake by identifier.

        Args:
            job_id: Wake identifier.

        Returns:
            Removed Planner Wake record.

        Raises:
            CronJobError: If no Planner Wake matches `job_id`.
        """
        with self._lock:
            jobs = self.list_jobs()
            removed: CronJob | None = None
            result: list[CronJob] = []
            for job in jobs:
                if job.id == job_id and job.planner_wake:
                    removed = job
                    continue
                result.append(job)
            if removed is None:
                msg = f"planner wake not found: {job_id}"
                raise CronJobError(msg)
            self._write_jobs(result)
            return removed

    def pause_planner_wakes(self) -> int:
        """Pause all active Planner Wakes for `/planner off`, leaving user crons untouched.

        Wakes that were already disabled by the Planner itself keep
        `paused_by_planner_off=False` so `/planner on` will not re-enable them.

        Returns:
            Number of active Planner Wakes paused.
        """
        with self._lock:
            jobs = self.list_jobs()
            paused = 0
            result: list[CronJob] = []
            for job in jobs:
                if job.planner_wake and job.enabled:
                    result.append(replace(job, enabled=False, paused_by_planner_off=True))
                    paused += 1
                else:
                    result.append(job)
            if paused:
                self._write_jobs(result)
            return paused

    def resume_planner_wakes(self) -> int:
        """Resume Planner Wakes previously paused by `/planner off`.

        Wakes paused directly by the Planner for an individual Goal remain paused.

        Returns:
            Number of Planner Wakes resumed.
        """
        with self._lock:
            jobs = self.list_jobs()
            resumed = 0
            result: list[CronJob] = []
            for job in jobs:
                if (
                    job.planner_wake
                    and not job.enabled
                    and job.paused_by_planner_off
                    and job.next_run_at is not None
                ):
                    result.append(replace(job, enabled=True, paused_by_planner_off=False))
                    resumed += 1
                else:
                    result.append(job)
            if resumed:
                self._write_jobs(result)
            return resumed

    def due_jobs(self, *, now: datetime | None = None) -> list[CronJob]:
        """Return enabled jobs due at or before `now`.

        Args:
            now: Current timestamp override for deterministic tests.

        Returns:
            Due jobs sorted by next run time.
        """
        current = _coerce_utc(now)
        return sorted(
            [job for job in self.list_jobs() if _is_due(job, current)],
            key=lambda job: cast("datetime", job.retry_at or job.next_run_at),
        )

    def get_job(self, job_id: str, *, origin: CronOrigin | None = None) -> CronJob | None:
        """Return a job by id.

        Args:
            job_id: Job identifier.
            origin: Optional origin scope.

        Returns:
            Matching job, or `None`.
        """
        return next((job for job in self.list_jobs(origin=origin) if job.id == job_id), None)

    def edit_job(  # noqa: PLR0913  # edit mirrors the agent-facing optional fields
        self,
        job_id: str,
        *,
        origin: CronOrigin,
        name: str | None = None,
        prompt: str | None = None,
        schedule: CronSchedule | None = None,
        enabled: bool | None = None,
        repeat_times: int | None = None,
        until: datetime | None = None,
        clear_until: bool = False,
        deliver_to: DeliverTo | None = None,
        skills: Sequence[str] | None = None,
        now: datetime | None = None,
    ) -> CronJob:
        """Edit a job within the current conversation scope.

        Args:
            job_id: Job identifier.
            origin: Required conversation scope.
            name: Optional replacement label.
            prompt: Optional replacement prompt.
            schedule: Optional replacement schedule.
            enabled: Optional enabled flag.
            repeat_times: Optional replacement repeat cap for recurring jobs.
            until: Optional replacement for the job's last allowed run instant.
            clear_until: Remove the job's `until` bound.
            deliver_to: Optional replacement delivery target.
            skills: Optional replacement pinned skills; an empty list unpins all.
            now: Timestamp used to recalculate `next_run_at` when schedule changes.

        Returns:
            Updated job.

        Raises:
            CronJobError: If no scoped job matches, the edit leaves no run
                before `until`, or a skill name is invalid.
        """
        pinned = None if skills is None else pinned_skills(skills)
        with self._lock:
            if until is not None and clear_until:
                msg = "pass either until or clear_until, not both"
                raise CronJobError(msg)
            jobs = self.list_jobs()
            updated: CronJob | None = None
            current = _coerce_utc(now)
            result: list[CronJob] = []
            for job in jobs:
                if (
                    job.id != job_id
                    or job.planner_wake
                    or not _same_origin_scope(job.origin, origin)
                ):
                    result.append(job)
                    continue
                next_run_at = (
                    _first_run_at(schedule, current) if schedule is not None else job.next_run_at
                )
                new_schedule = schedule or job.schedule
                new_repeat = job.repeat
                if repeat_times is not None:
                    if new_schedule.kind != "recurring":
                        msg = "repeat cap is only valid for recurring jobs"
                        raise CronJobError(msg)
                    new_repeat = CronRepeat(times=repeat_times)
                new_until = _edited_until(job.until, until, clear=clear_until)
                if enabled and new_schedule.kind == "one_shot" and next_run_at is None:
                    msg = "set a new schedule to enable a one-shot with no pending run"
                    raise CronJobError(msg)
                reset = schedule is not None or (
                    enabled is False and (job.claimed_at is not None or job.retry_at is not None)
                )
                if next_run_at is not None and (
                    schedule is not None or not (job.recoverable_one_shot and job.occurrence_id)
                ):
                    _check_until(new_schedule, next_run_at, new_until, allow_one_shot=True)
                updated = replace(
                    job,
                    name=job.name if name is None else name,
                    prompt=job.prompt if prompt is None else prompt,
                    schedule=new_schedule,
                    repeat=new_repeat,
                    enabled=job.enabled if enabled is None else enabled,
                    next_run_at=next_run_at,
                    claimed_at=None if reset and job.occurrence_id else job.claimed_at,
                    occurrence_id=None if reset else job.occurrence_id,
                    attempt=0 if reset else job.attempt,
                    retry_at=None if reset else job.retry_at,
                    until=new_until,
                    deliver_to=job.deliver_to if deliver_to is None else deliver_to,
                    skills=job.skills if pinned is None else pinned,
                )
                result.append(updated)
            if updated is None:
                msg = f"cron job not found in current conversation: {job_id}"
                raise CronJobError(msg)
            self._write_jobs(result)
            return updated

    def remove_job(self, job_id: str, *, origin: CronOrigin) -> CronJob:
        """Remove a job within the current conversation scope.

        Args:
            job_id: Job identifier.
            origin: Required conversation scope.

        Returns:
            Removed job.

        Raises:
            CronJobError: If no scoped job matches.
        """
        with self._lock:
            jobs = self.list_jobs()
            removed: CronJob | None = None
            result: list[CronJob] = []
            for job in jobs:
                if (
                    job.id == job_id
                    and not job.planner_wake
                    and _same_origin_scope(job.origin, origin)
                ):
                    removed = job
                    continue
                result.append(job)
            if removed is None:
                msg = f"cron job not found in current conversation: {job_id}"
                raise CronJobError(msg)
            self._write_jobs(result)
            return removed

    def advance_next_run(self, job_id: str, *, now: datetime | None = None) -> CronJob | None:
        """Claim a due job, advancing the regular schedule only on its first attempt."""
        with self._lock:
            current = _coerce_utc(now)
            jobs = self.list_jobs()
            claimed: CronJob | None = None
            expired = False
            result: list[CronJob] = []
            for job in jobs:
                if job.id != job_id:
                    result.append(job)
                    continue
                if job.retry_at is not None:
                    claimed = _claim_recurring_retry(job, current)
                    result.append(job if claimed is None else claimed)
                    continue
                if not job.enabled or job.next_run_at is None or job.next_run_at > current:
                    result.append(job)
                    continue
                if _is_expired(job, current):
                    if job.recoverable_one_shot:
                        result.append(job)  # The next sweep records and reports the stop.
                        continue
                    result.append(replace(job, enabled=False, next_run_at=None))
                    expired = True
                    continue
                if not _is_due(job, current):
                    result.append(job)
                    continue
                claimed = _claim_due_job(job, current)
                result.append(claimed)
            if expired or result != jobs:
                self._write_jobs(result)
            return claimed

    def is_current_one_shot(self, claim: CronJob) -> bool:
        """Check whether a claimed occurrence is still current before delivery."""
        return _same_cron_claim(self.get_job(claim.id), claim)

    def finish_one_shot(
        self, claim: CronJob, *, now: datetime, error: str | None, safe_retry: bool = False
    ) -> CronJob | None:
        """Settle only the matching attempt, or persist its next retry atomically."""
        with self._lock:
            job = self.get_job(claim.id)
            if job is None or not _same_cron_claim(job, claim):
                return None
            retry_at, error = _retry_time(
                job, now, error, delays=_ONE_SHOT_RETRY_DELAYS, safe_retry=safe_retry
            )
            return self._save_one_shot_outcome(job, now, error, retry_at=retry_at)

    def finish_recurring(
        self, claim: CronJob, *, now: datetime, error: str | None, safe_retry: bool = False
    ) -> CronJob | None:
        """Settle the matching recurring attempt without changing its regular schedule."""
        with self._lock:
            job = self.get_job(claim.id)
            if job is None or job.schedule.kind != "recurring" or not _same_cron_claim(job, claim):
                return None
            retry_at, error = _retry_time(
                job, now, error, delays=_RECURRING_RETRY_DELAYS, safe_retry=safe_retry
            )
            if retry_at is not None and (cutoff := _recurring_retry_cutoff(job, retry_at)):
                return self._save_recurring_outcome(job, now, f"{error} {cutoff}")
            return self._save_recurring_outcome(job, now, error, retry_at=retry_at)

    def stop_recurring_retry(self, job_id: str, *, now: datetime) -> CronJob | None:
        """Retire a pending retry whose dispatch window has closed."""
        with self._lock:
            job = self.get_job(job_id)
            if job is None or job.retry_at is None:
                return None
            cutoff = _recurring_retry_cutoff(job, now)
            if cutoff is None:
                return None
            return self._save_recurring_outcome(job, now, f"{job.last_error} {cutoff}")

    def _save_recurring_outcome(
        self, job: CronJob, now: datetime, error: str | None, *, retry_at: datetime | None = None
    ) -> CronJob:
        updated = replace(
            job,
            claimed_at=None,
            occurrence_id=job.occurrence_id if retry_at is not None else None,
            attempt=job.attempt if retry_at is not None else 0,
            retry_at=retry_at,
            last_run_at=_coerce_utc(now),
            last_error=error,
            last_status="error" if error is not None else "ok",
        )
        self._write_jobs(
            [updated if record.id == job.id else record for record in self.list_jobs()]
        )
        return updated

    def stop_one_shots(self, *, now: datetime) -> list[CronJob]:
        """Settle orphaned claims and deadlines before dispatch in the single-owner ticker."""
        stopped = []
        current = _coerce_utc(now)
        with self._lock:
            for job in self.list_jobs():
                if not job.recoverable_one_shot:
                    continue
                if job.claimed_at is not None and job.occurrence_id is not None:
                    error = (
                        "Previous attempt was interrupted. "
                        "Outcome unknown; verify effects before retrying."
                    )
                elif job.enabled and job.next_run_at is not None and _is_expired(job, current):
                    error = "Deadline passed before the scheduled attempt could start."
                else:
                    continue
                stopped.append(self._save_one_shot_outcome(job, now, error))
        return stopped

    def _save_one_shot_outcome(
        self, job: CronJob, now: datetime, error: str | None, *, retry_at: datetime | None = None
    ) -> CronJob:
        updated = replace(
            job,
            claimed_at=None,
            enabled=retry_at is not None,
            next_run_at=retry_at,
            last_run_at=_coerce_utc(now),
            last_error=error,
            last_status="error" if error else "ok",
        )
        self._write_jobs(
            [updated if record.id == job.id else record for record in self.list_jobs()]
        )
        return updated

    def pending_planner_wake(self, wake: CronJob, *, now: datetime) -> CronJob | None:
        """Return the current wake only if its queued claim can still run."""
        job = self.get_job(wake.id)
        if (
            job is not None
            and _same_wake_claim(job, wake)
            and _is_due(job, now)
            and not _is_expired(job, now)
        ):
            return job
        return None

    def acknowledge_planner_wakes(self, wakes: Iterable[CronJob], *, now: datetime) -> bool:
        """Advance only claims acknowledged by a completed Planner turn."""
        claims = {wake.id: wake for wake in wakes}
        if not claims:
            return False
        with self._lock:
            jobs = self.list_jobs()
            updated = [
                replace(
                    _advance_claimed_job(job, now),
                    claimed_at=None,
                    last_run_at=now,
                    last_status="ok",
                    last_error=None,
                )
                if (wake := claims.get(job.id)) is not None and _same_wake_claim(job, wake)
                else job
                for job in jobs
            ]
            if updated == jobs:
                return False
            self._write_jobs(updated)
            return True

    def record_planner_wake_failure(
        self, wakes: Iterable[CronJob], *, now: datetime, error: str
    ) -> None:
        """Record failure without advancing or releasing the current occurrence."""
        claims = {wake.id: wake for wake in wakes}
        if not claims:
            return
        with self._lock:
            jobs = self.list_jobs()
            updated = [
                replace(job, last_run_at=now, last_status="error", last_error=error)
                if (wake := claims.get(job.id)) is not None and _same_wake_claim(job, wake)
                else job
                for job in jobs
            ]
            if updated != jobs:
                self._write_jobs(updated)

    def mark_job_run(
        self,
        job_id: str,
        *,
        status: JobStatus,
        error: str | None = None,
        now: datetime | None = None,
    ) -> CronJob | None:
        """Record a job run outcome.

        Args:
            job_id: Job identifier.
            status: Run outcome.
            error: Optional error text.
            now: Timestamp override for deterministic tests.

        Returns:
            Updated job, or `None` if the job no longer exists.
        """
        with self._lock:
            current = _coerce_utc(now)
            updated: CronJob | None = None
            result: list[CronJob] = []
            for job in self.list_jobs():
                if job.id != job_id:
                    result.append(job)
                    continue
                updated = replace(
                    job,
                    last_run_at=current,
                    last_status=status,
                    last_error=error,
                    claimed_at=None,
                )
                result.append(updated)
            if updated is not None:
                self._write_jobs(result)
            return updated

    def claim_expired_planner_wakes(self, *, now: datetime) -> list[CronJob]:
        """Retire expired Planner wakes and return those that need a deadline notice."""
        with self._lock:
            jobs = self.list_jobs()
            missed = {
                job.id: job
                for job in jobs
                if job.planner_wake
                and (job.enabled or job.claimed_at is not None)
                and _is_expired(job, now)
            }
            if missed:
                self._write_jobs(
                    [
                        replace(job, enabled=False, next_run_at=None, claimed_at=None)
                        if job.id in missed
                        else job
                        for job in jobs
                    ]
                )
            return list(missed.values())

    def discard_finished(self, *, now: datetime | None = None) -> list[CronJob]:
        """Delete jobs that will never run again, or whose `until` has passed.

        Two kinds of job are kept for `list_jobs` to show, and `prune_completed`
        removes them after the retention window: one whose last run failed, and
        one whose claimed run never recorded an outcome, because the process
        stopped mid-run. An expired job kept for either reason is marked
        finished so the retention prune applies to it. Any other expired job is
        deleted whether or not it ever ran: expiry does not depend on a run
        happening.

        Args:
            now: Current timestamp override for deterministic tests.

        Returns:
            Removed job records.
        """
        with self._lock:
            current = _coerce_utc(now)
            jobs = self.list_jobs()
            kept: list[CronJob] = []
            removed: list[CronJob] = []
            for job in jobs:
                expired = not job.recoverable_one_shot and _is_expired(job, current)
                if job.retry_at is not None or not (expired or _is_finished(job)):
                    kept.append(job)
                elif job.last_status != "error" and job.claimed_at is None:
                    removed.append(job)
                elif expired:
                    kept.append(replace(job, enabled=False, next_run_at=None))
                else:
                    kept.append(job)
            if removed or kept != jobs:
                self._write_jobs(kept)
            return removed

    def prune_completed(
        self,
        *,
        retain_for: timedelta,
        now: datetime | None = None,
    ) -> list[CronJob]:
        """Delete completed jobs older than the retention window.

        Args:
            retain_for: Duration to keep disabled jobs after completion.
            now: Current timestamp override for deterministic tests.

        Returns:
            Removed job records.

        Raises:
            CronJobError: If `retain_for` is negative.
        """
        with self._lock:
            if retain_for < timedelta(0):
                msg = "cron retention window cannot be negative"
                raise CronJobError(msg)

            cutoff = _coerce_utc(now) - retain_for
            kept: list[CronJob] = []
            removed: list[CronJob] = []
            for job in self.list_jobs():
                reference = job.last_run_at or job.created_at
                awaiting_recovery = (
                    job.recoverable_one_shot
                    and job.occurrence_id is not None
                    and job.claimed_at is not None
                )
                if (
                    not job.enabled
                    and job.next_run_at is None
                    and not awaiting_recovery
                    and job.retry_at is None
                    and reference <= cutoff
                ):
                    removed.append(job)
                else:
                    kept.append(job)
            if removed:
                self._write_jobs(kept)
            return removed

    def _read_jobs(self) -> list[CronJob]:
        """Return the stored jobs, reparsing only when the file changed.

        The parsed list is cached against the identity of the inode it came
        from, so a scheduler tick that finds nothing due costs a `stat` rather
        than reading and deserializing every record. `_ensure_store` still runs
        first: re-tightening permissions on each access is cheap next to a
        parse, and worth keeping on the read path.

        Callers get a shallow copy. `CronJob` is frozen, but the list container
        must not be shared with the cache.

        Returns:
            Stored jobs, or an empty list if the file is absent or unreadable.
        """
        with self._lock:
            self._ensure_store()
            identity = self._stat_identity()
            if identity is None:
                self._cache = []
                self._cache_identity = None
                return []
            if self._cache is not None and self._cache_identity == identity:
                return list(self._cache)
            jobs, loaded = self._load_jobs()
            self._cache = jobs
            self._cache_identity = loaded
            return list(jobs)

    def _stat_identity(self) -> _FileIdentity | None:
        try:
            info = self.path.stat()
        except OSError:
            return None
        return (info.st_mtime_ns, info.st_size, info.st_ino)

    def _load_jobs(self) -> tuple[list[CronJob], _FileIdentity | None]:
        """Parse the store file, reporting the identity of what was parsed.

        The identity comes from `fstat` on the open handle rather than a second
        `stat` of the path, so a concurrent atomic replace cannot make the cache
        claim newer content than it holds.

        Returns:
            Parsed jobs and the identity of the inode they were read from.
        """
        try:
            with self.path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                raw = handle.read()
        except OSError:
            logger.warning("Could not read cron store %s", self.path, exc_info=True)
            return [], None
        identity = (info.st_mtime_ns, info.st_size, info.st_ino)
        return _decode_store(raw, path=self.path), identity

    def _write_jobs(self, jobs: list[CronJob]) -> None:
        self._ensure_store()
        store: CronStoreDict = {
            "version": CRON_STORE_VERSION,
            "jobs": [job.to_dict() for job in jobs],
        }
        payload = json.dumps(store, indent=2, sort_keys=True)
        atomic_write(
            self.path,
            lambda file: file.write(payload + "\n"),
            prefix=".jobs.",
            suffix=".tmp",
            publish=_publish_jobs,
        )
        # Seed the cache from what was just written; no reparse on the next read.
        # This trusts that no other process replaced the file between the rename
        # above and this stat. The caller holds the shared path lock, but external
        # writers are outside the single-process ownership contract.
        self._cache = list(jobs)
        self._cache_identity = self._stat_identity()

    def _ensure_store(self) -> None:
        self.cron_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.cron_dir.chmod(0o700)
        if self.path.exists():
            self.path.chmod(0o600)


def _is_due(job: CronJob, now: datetime) -> bool:
    if job.retry_at is not None:
        return job.retry_at <= now or _recurring_retry_cutoff(job, now) is not None
    retry_at = job.planner_wake_retry_at
    return (
        job.enabled
        and job.next_run_at is not None
        and job.next_run_at <= now
        and (retry_at is None or retry_at <= now)
    )


def _same_cron_claim(job: CronJob | None, claim: CronJob) -> bool:
    return (
        job is not None
        and job.occurrence_id is not None
        and job.occurrence_id == claim.occurrence_id
        and job.attempt == claim.attempt
        and job.claimed_at is not None
        and job.claimed_at == claim.claimed_at
    )


def _retry_time(
    job: CronJob,
    now: datetime,
    error: str | None,
    *,
    delays: tuple[timedelta, ...],
    safe_retry: bool,
) -> tuple[datetime | None, str | None]:
    if not safe_retry:
        return None, error
    if not 1 <= job.attempt <= len(delays):
        return None, f"{error} Retry limit reached."
    retry_at = _coerce_utc(now) + delays[job.attempt - 1]
    if job.until is not None and retry_at > job.until:
        return None, f"{error} Next retry would be past the deadline."
    return retry_at, error


def _recurring_retry_cutoff(job: CronJob, when: datetime) -> str | None:
    if job.until is not None and when > job.until:
        return "The retry window ends at the deadline."
    if job.next_run_at is not None and when >= job.next_run_at:
        return "The retry window ends at the next regular firing."
    return None


def _same_wake_claim(job: CronJob, wake: CronJob) -> bool:
    return (
        job.planner_wake
        and job.claimed_at is not None
        and job.claimed_at == wake.claimed_at
        and job.next_run_at == wake.next_run_at
    )


def _claim_recurring_retry(job: CronJob, now: datetime) -> CronJob | None:
    if job.retry_at is None or job.retry_at > now or _recurring_retry_cutoff(job, now):
        return None
    return replace(job, retry_at=None, claimed_at=now, attempt=job.attempt + 1)


def _claim_due_job(job: CronJob, now: datetime) -> CronJob:
    if job.planner_wake:
        return job if job.claimed_at else replace(job, claimed_at=now)
    claimed = _advance_claimed_job(job, now)
    if job.recoverable_one_shot:
        return replace(
            claimed, occurrence_id=job.occurrence_id or uuid.uuid4().hex, attempt=job.attempt + 1
        )
    return replace(claimed, occurrence_id=uuid.uuid4().hex, attempt=1)


def _advance_claimed_job(job: CronJob, now: datetime) -> CronJob:
    job = replace(job, claimed_at=now)
    if job.schedule.kind == "one_shot":
        return replace(job, enabled=False, next_run_at=None)

    repeat = job.repeat.claim()
    if repeat.exhausted:
        return replace(job, repeat=repeat, enabled=False, next_run_at=None)

    next_run_at = job.schedule.next_after(now, previous=job.next_run_at)
    if job.until is not None and next_run_at > job.until:
        return replace(job, repeat=repeat, enabled=False, next_run_at=None)
    return replace(job, repeat=repeat, next_run_at=next_run_at)


def _is_finished(job: CronJob) -> bool:
    return not job.enabled and job.next_run_at is None


def _is_expired(job: CronJob, now: datetime) -> bool:
    # Subtract from `now` rather than add to `until`: `until` may sit at the
    # largest representable datetime, and adding the grace would overflow.
    if job.recoverable_one_shot and job.attempt:
        return job.until is not None and now > job.until
    return job.until is not None and now - _UNTIL_GRACE > job.until


def _edited_until(
    current: datetime | None, replacement: datetime | None, *, clear: bool
) -> datetime | None:
    if clear:
        return None
    return current if replacement is None else _coerce_utc(replacement)


def _edited_repeat(
    current: CronRepeat, schedule: CronSchedule, repeat_times: int | None
) -> CronRepeat:
    if repeat_times is None:
        return current
    if schedule.kind != "recurring":
        msg = "repeat cap is only valid for recurring jobs"
        raise CronJobError(msg)
    return CronRepeat(times=repeat_times)


def _apply_planner_wake_edit(  # noqa: PLR0913  # applies optional editable wake fields
    job: CronJob,
    *,
    current: datetime,
    prompt: str | None,
    schedule: CronSchedule | None,
    goal: str | None,
    clear_goal: bool,
    name: str | None,
    enabled: bool | None,
    repeat_times: int | None,
    until: datetime | None,
    clear_until: bool,
) -> CronJob:
    next_run_at = _first_run_at(schedule, current) if schedule is not None else job.next_run_at
    new_schedule = schedule or job.schedule
    if schedule is not None and next_run_at is not None:
        _check_planner_wake_spacing(new_schedule, current, next_run_at)
    new_repeat = _edited_repeat(job.repeat, new_schedule, repeat_times)
    new_until = _edited_until(job.until, until, clear=clear_until)
    if next_run_at is not None:
        _check_until(new_schedule, next_run_at, new_until)
    new_goal = None if clear_goal else (job.goal if goal is None else normalize_goal(goal))
    return replace(
        job,
        name=job.name if name is None else name,
        prompt=job.prompt if prompt is None else prompt,
        schedule=new_schedule,
        repeat=new_repeat,
        enabled=job.enabled if enabled is None else enabled,
        next_run_at=next_run_at,
        claimed_at=job.claimed_at if schedule is None else None,
        until=new_until,
        goal=new_goal,
        paused_by_planner_off=False if enabled is not None else job.paused_by_planner_off,
    )


def _check_planner_wake_spacing(
    schedule: CronSchedule, now: datetime, next_run_at: datetime
) -> None:
    """Reject self-scheduled Planner Wakes tighter than `MIN_PLANNER_WAKE_MINUTES`."""
    msg = (
        f"planner wakes must be scheduled at least {MIN_PLANNER_WAKE_MINUTES} minutes apart "
        f"(got {schedule.display!r})"
    )
    if schedule.form == "interval":
        if schedule.minutes is None or schedule.minutes < MIN_PLANNER_WAKE_MINUTES:
            raise CronJobError(msg)
        return
    if schedule.form == "at":
        if next_run_at - now < timedelta(minutes=MIN_PLANNER_WAKE_MINUTES):
            raise CronJobError(msg)
        return
    if schedule.form != "cron":
        return
    expr = parse_expression(cast("str", schedule.expression))
    if any(b - a < MIN_PLANNER_WAKE_MINUTES for a, b in itertools.pairwise(expr.minutes)):
        raise CronJobError(msg)
    zone = _resolve_zone(cast("str", schedule.timezone))
    if _has_short_cron_wall_gap(expr, now.astimezone(zone).date()) or (
        zone.key != "UTC" and _has_short_cron_transition_gap(expr, zone, next_run_at)
    ):
        raise CronJobError(msg)


def _has_short_cron_wall_gap(expr: CronExpression, local_date: date) -> bool:
    """Check ordinary hour and day boundaries before looking at offset changes."""
    wrap_gap = (60 - expr.minutes[-1]) + expr.minutes[0]
    return wrap_gap < MIN_PLANNER_WAKE_MINUTES and (
        any(b - a == 1 for a, b in itertools.pairwise(expr.hours))
        or (
            _MAX_HOUR in expr.hours
            and 0 in expr.hours
            and has_consecutive_matching_days(expr, local_date)
        )
    )


def _has_short_cron_transition_gap(expr: CronExpression, zone: ZoneInfo, first: datetime) -> bool:
    """Probe days with forward offset changes, which can compress wake gaps."""
    day = timedelta(days=1)
    spacing = timedelta(minutes=MIN_PLANNER_WAKE_MINUTES)
    left = max(first, datetime.min.replace(tzinfo=UTC) + day) - spacing
    offset = cast("timedelta", left.astimezone(zone).utcoffset())
    days = min(_WAKE_TRANSITION_PROBE_DAYS, (date.max - left.date()).days - 1)
    for _ in range(days):
        right = left + day
        new_offset = cast("timedelta", right.astimezone(zone).utcoffset())
        if new_offset > offset:
            before, after = _bracket_offset_change(zone, left, right, offset)
            if _has_short_resolved_cron_gap(expr, zone, before - spacing, after + spacing, first):
                return True
        left, offset = right, new_offset
    return False


def _bracket_offset_change(
    zone: ZoneInfo, before: datetime, after: datetime, offset: timedelta
) -> tuple[datetime, datetime]:
    """Narrow a sampled offset change to a window at most one minute wide."""
    while after - before > timedelta(minutes=1):
        middle = before + (after - before) // 2
        if middle.astimezone(zone).utcoffset() == offset:
            before = middle
        else:
            after = middle
    return before, after


def _has_short_resolved_cron_gap(
    expr: CronExpression, zone: ZoneInfo, start: datetime, end: datetime, first: datetime
) -> bool:
    """Compare distinct UTC fire times using the scheduler's gap and fold rules."""
    spacing = timedelta(minutes=MIN_PLANNER_WAKE_MINUTES)
    local_start = max(start, first).astimezone(zone).replace(tzinfo=None)
    local_end = end.astimezone(zone).replace(tzinfo=None)
    previous = first
    for candidate in iter_local_matches(expr, local_start):
        if candidate > local_end:
            break
        instant = _localize(candidate, zone).astimezone(UTC)
        if instant <= previous:
            continue
        if instant - previous < spacing:
            return True
        previous = instant
    return False


def _check_until(
    schedule: CronSchedule,
    next_run_at: datetime,
    until: datetime | None,
    *,
    allow_one_shot: bool = False,
) -> None:
    """Reject an `until` bound that cannot apply or that no run falls within.

    Args:
        schedule: Schedule the bound is paired with.
        next_run_at: First run the schedule resolves to.
        until: Last allowed run instant, or `None`.
        allow_one_shot: Whether Main one-shots may have a deadline.

    Raises:
        CronJobError: If the deadline is unsupported or precedes the first run.
    """
    if until is None:
        return
    if schedule.kind == "one_shot" and not allow_one_shot:
        msg = "until is only valid for recurring jobs; a one-shot job already runs once"
        raise CronJobError(msg)
    if next_run_at > until:
        msg = (
            f"{schedule.display!r} first runs at {next_run_at.isoformat()}, "
            f"after until {until.isoformat()}; the job would never run"
        )
        raise CronJobError(msg)


def parse_until(value: str) -> datetime:
    """Parse an `until` bound written as `YYYY-MM-DD HH:MM <IANA tz>`.

    Uses the same local-time rules as the `at` schedule form.

    Args:
        value: Bound text, such as `2026-12-31 23:59 America/New_York`.

    Returns:
        The bound in UTC.

    Raises:
        CronJobError: If the text is not a local date, time, and timezone.
    """
    tokens = value.split()
    if len(tokens) != _UNTIL_TOKENS:
        msg = f"until must look like '2026-12-31 23:59 America/New_York', not {value!r}"
        raise CronJobError(msg)
    local_date = _parse_local_date(tokens[0])
    hour, minute = _parse_local_time(tokens[1])
    zone = _resolve_zone(tokens[2])
    naive = datetime.combine(local_date, time(hour, minute))
    try:
        return _localize(naive, zone).astimezone(UTC)
    except OverflowError as exc:
        msg = f"until {value!r} falls outside the supported date range"
        raise CronJobError(msg) from exc


def _first_run_at(schedule: CronSchedule, now: datetime) -> datetime:
    """Resolve a schedule's first run, rejecting a one-shot that already passed.

    Args:
        schedule: Schedule being installed on a job.
        now: Current timestamp.

    Returns:
        First run timestamp in UTC.

    Raises:
        CronJobError: If a one-shot wall-clock schedule resolves to the past.
    """
    next_run_at = schedule.next_after(now)
    if schedule.form == "at" and next_run_at <= now:
        msg = (
            f"{schedule.display!r} is in the past (resolves to {next_run_at.isoformat()}; "
            f"now is {now.isoformat()})"
        )
        raise CronJobError(msg)
    return next_run_at


@functools.lru_cache(maxsize=_ZONE_CACHE_SIZE)
def _resolve_zone(name: str) -> ZoneInfo:
    """Look up an IANA timezone, reporting failures as a cron job error.

    Cached because every schedule validates its zone on construction -- which
    includes every deserialization -- and `next_after` resolves it again on
    each fire. The cache is bounded: names arrive in agent-supplied schedule
    text, so an unbounded map would grow with distinct invalid input.

    Args:
        name: Timezone key, such as `America/New_York` or `UTC`.

    Returns:
        Resolved timezone.

    Raises:
        CronJobError: If the name is not a usable IANA region key.
    """
    try:
        return resolve_zone(name)
    except TimeZoneError as exc:
        raise CronJobError(str(exc)) from exc


def _local_time_exists(naive: datetime, zone: ZoneInfo) -> bool:
    """Report whether a naive local time exists in `zone`.

    A round trip through UTC is the only reliable check. Comparing the `fold=0`
    and `fold=1` offsets does not work: they differ both in a spring-forward gap
    and at an ambiguous fall-back time.

    Args:
        naive: Naive local wall-clock time.
        zone: Timezone to interpret it in.

    Returns:
        Whether the wall clock reads `naive` at that instant.
    """
    aware = naive.replace(tzinfo=zone)
    return aware.astimezone(UTC).astimezone(zone).replace(tzinfo=None) == naive


def _localize(naive: datetime, zone: ZoneInfo) -> datetime:
    """Attach `zone` to a naive local wall-clock time.

    A time skipped by a spring-forward transition is snapped forward to the
    first minute that does exist, so `daily at 02:30` fires at 03:00 on the
    transition day rather than being skipped. An ambiguous fall-back time
    resolves to its earlier (`fold=0`) occurrence, so the job fires once.

    Args:
        naive: Naive local wall-clock time.
        zone: Timezone to interpret it in.

    Returns:
        Aware local datetime.

    Raises:
        CronJobError: If no nearby local time exists, which no real zone causes.
    """
    probe = naive
    for _ in range(_GAP_PROBE_MINUTES):
        if _local_time_exists(probe, zone):
            return probe.replace(tzinfo=zone)
        probe += timedelta(minutes=1)
    msg = f"no valid local time near {naive.isoformat()} in {zone.key}"
    raise CronJobError(msg)


def _next_daily_instant(now: datetime, zone: ZoneInfo, hour: int, minute: int) -> datetime:
    """Return the next local `hour:minute` in `zone` strictly after `now`.

    Each candidate is rebuilt from a local date rather than advanced by 24
    hours, which is what keeps the job at the same wall-clock time across
    daylight-saving transitions.

    Args:
        now: Current timestamp.
        zone: Schedule timezone.
        hour: Local hour.
        minute: Local minute.

    Returns:
        Next run timestamp in UTC.

    Raises:
        CronJobError: If no candidate within the lookahead window qualifies.
    """
    local_date = now.astimezone(zone).date()
    for offset in range(_DAILY_LOOKAHEAD_DAYS):
        naive = datetime.combine(local_date + timedelta(days=offset), time(hour, minute))
        instant = _localize(naive, zone).astimezone(UTC)
        if instant > now:
            return instant
    msg = f"could not find a daily run after {now.isoformat()} in {zone.key}"
    raise CronJobError(msg)


def _next_cron_instant(now: datetime, zone: ZoneInfo, expression: str) -> datetime:
    """Return the first instant strictly after `now` that `expression` matches in `zone`.

    Candidates are local wall-clock times, localized with the same rules as
    `daily at`: a time skipped by spring-forward snaps to the first minute that
    exists, and a repeated fall-back time fires at its earlier occurrence.
    Several skipped minutes can snap to one instant; the strictly-after check
    collapses them into a single run.

    Args:
        now: Current timestamp.
        zone: Schedule timezone.
        expression: Five-field cron expression or `@` macro.

    Returns:
        Next run timestamp in UTC.

    Raises:
        CronJobError: If the expression has no run within the search horizon.
    """
    parsed = parse_expression(expression)
    for candidate in iter_local_matches(parsed, now.astimezone(zone).replace(tzinfo=None)):
        instant = _localize(candidate, zone).astimezone(UTC)
        if instant > now:
            return instant
    msg = f"cron expression {expression!r} never fires after {now.isoformat()} in {zone.key}"
    raise CronJobError(msg)


def _parse_local_time(value: str) -> tuple[int, int]:
    """Parse a 24-hour local `HH:MM` time.

    Args:
        value: Time text.

    Returns:
        Hour and minute.

    Raises:
        CronJobError: If the text is not a valid 24-hour time.
    """
    parts = value.split(":")
    if len(parts) != _TIME_FIELDS or not all(part.isdecimal() for part in parts):
        msg = f"local time must look like '08:00', not {value!r}"
        raise CronJobError(msg)
    hour, minute = int(parts[0]), int(parts[1])
    if hour > _MAX_HOUR or minute > _MAX_MINUTE:
        msg = f"{value!r} is not a valid 24-hour local time"
        raise CronJobError(msg)
    return hour, minute


def _format_local_time(hour: int, minute: int) -> str:
    return f"{hour:02d}:{minute:02d}"


def _parse_local_date(value: str) -> date:
    """Parse a local `YYYY-MM-DD` date.

    Args:
        value: Date text.

    Returns:
        Parsed date.

    Raises:
        CronJobError: If the text is not an ISO calendar date.
    """
    if len(value) != _ISO_DATE_LENGTH:
        msg = f"date must look like '2026-09-04', not {value!r}"
        raise CronJobError(msg)
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        msg = f"date must look like '2026-09-04', not {value!r}"
        raise CronJobError(msg) from exc


def _parse_duration_minutes(value: str) -> int:
    text = value.lower()
    if text.endswith("m"):
        return _positive_int(text[:-1])
    if text.endswith("h"):
        return _positive_int(text[:-1]) * 60
    msg = "schedule duration must use 'm' for minutes or 'h' for hours"
    raise CronJobError(msg)


def _positive_int(value: str) -> int:
    if not value.isdecimal():
        msg = "schedule duration must be a positive integer"
        raise CronJobError(msg)
    number = int(value)
    if number < MIN_GRANULARITY_MINUTES:
        msg = "schedule duration must be at least 1 minute"
        raise CronJobError(msg)
    return number


def _same_origin_scope(left: CronOrigin, right: CronOrigin) -> bool:
    return left.channel == right.channel and _origin_scope(left) == _origin_scope(right)


def _origin_scope(origin: CronOrigin) -> str:
    if origin.channel == "slack" and origin.conversation_id.startswith(("C", "G")):
        return origin.conversation_id.split(":", maxsplit=1)[0]
    if origin.channel == "discord":
        return origin.history_chat or origin.conversation_id
    return origin.conversation_id


def _coerce_utc(value: datetime | None = None) -> datetime:
    """Normalize a timestamp to whole-second UTC.

    Sub-second precision is dropped here rather than at the serialization
    boundary, so a job's in-memory timestamps always match what a disk round
    trip returns. Cron granularity is one minute, so nothing real is lost.

    Args:
        value: Timestamp to normalize. Defaults to the current time.

    Returns:
        Timezone-aware UTC timestamp with `microsecond` zeroed.
    """
    if value is None:
        return datetime.now(UTC).replace(microsecond=0)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC, microsecond=0)
    return value.astimezone(UTC).replace(microsecond=0)


def _to_epoch(value: datetime) -> int:
    return int(_coerce_utc(value).timestamp())


def _to_optional_epoch(value: datetime | None) -> int | None:
    return None if value is None else _to_epoch(value)


def _from_epoch(value: int) -> datetime:
    try:
        return datetime.fromtimestamp(value, UTC)
    except (OverflowError, OSError, ValueError) as exc:
        msg = f"{value} is not a valid epoch timestamp"
        raise CronJobError(msg) from exc


def _from_optional_epoch(value: int | None) -> datetime | None:
    return None if value is None else _from_epoch(value)


def _format_optional_time(value: datetime | None) -> str | None:
    return None if value is None else _format_time(value)


def _format_time(value: datetime) -> str:
    return _coerce_utc(value).isoformat()


def _decode_store(raw: bytes, *, path: Path) -> list[CronJob]:
    """Decode the store file, treating anything unreadable as an empty store.

    A malformed file must not raise: `_read_jobs` sits under the scheduler's
    tick loop, which has no exception handler, so a throw here would silently
    kill the ticker for the life of the process. Returning empty degrades to
    "no jobs scheduled" and lets the next write heal the file, at the cost of
    dropping whatever could not be read -- hence the loud log.

    Args:
        raw: File contents.
        path: Store path, for diagnostics.

    Returns:
        Parsed jobs, or an empty list if the file cannot be read.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        logger.warning("Discarding cron store %s: not valid JSON", path, exc_info=True)
        return []
    if not isinstance(data, dict):
        logger.warning(
            "Discarding cron store %s: expected a JSON object, found %s",
            path,
            type(data).__name__,
        )
        return []
    version = data.get("version")
    if version != CRON_STORE_VERSION:
        logger.warning(
            "Discarding cron store %s: schema version %r is not %d; scheduled jobs are lost",
            path,
            version,
            CRON_STORE_VERSION,
        )
        return []
    jobs = data.get("jobs")
    if not isinstance(jobs, list):
        logger.warning(
            "Discarding cron store %s: 'jobs' must be a list, found %s",
            path,
            type(jobs).__name__,
        )
        return []
    try:
        return [CronJob.from_dict(item) for item in jobs]
    except CronJobError:
        logger.exception("Discarding cron store %s: a job record is malformed", path)
        return []


_MISSING = object()
"""Sentinel distinguishing an absent field from a stored `null`."""

_Record = dict[str, object]


def _as_record(data: object) -> _Record:
    """Confirm a decoded JSON value is an object before reading fields from it.

    Called once per record rather than once per field: re-checking the same
    mapping for every field is what makes a strict loader slower than the text
    parsing it replaced.

    Args:
        data: Value expected to be a JSON object.

    Returns:
        The value as a string-keyed mapping.

    Raises:
        CronJobError: If the value is not a JSON object.
    """
    if not isinstance(data, dict):
        msg = f"cron record must be a JSON object, not {type(data).__name__}"
        raise CronJobError(msg)
    # JSON objects always key by string, so the cast is sound once this holds.
    return cast("_Record", data)


def _str_field(record: _Record, key: str) -> str:
    value = record.get(key, _MISSING)
    if not isinstance(value, str):
        raise _field_error(key, value, "a string")
    return value


def _optional_str_field(record: _Record, key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _field_error(key, value, "a string or null")
    return value


def _int_field(record: _Record, key: str) -> int:
    value = record.get(key, _MISSING)
    # `bool` is a subclass of `int`; a JSON `true` is not an acceptable count.
    if not isinstance(value, int) or isinstance(value, bool):
        raise _field_error(key, value, "an integer")
    return value


def _optional_int_field(record: _Record, key: str) -> int | None:
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise _field_error(key, value, "an integer or null")
    return value


def _bool_field(record: _Record, key: str) -> bool:
    value = record.get(key, _MISSING)
    if not isinstance(value, bool):
        raise _field_error(key, value, "a boolean")
    return value


def _optional_bool_field(record: _Record, key: str) -> bool:
    value = record.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise _field_error(key, value, "a boolean or null")
    return value


def _literal_field(record: _Record, key: str, allowed: tuple[str, ...]) -> str:
    value = _str_field(record, key)
    if value not in allowed:
        raise _field_error(key, value, f"one of {allowed}")
    return value


def _optional_literal_field(record: _Record, key: str, allowed: tuple[str, ...]) -> str | None:
    value = _optional_str_field(record, key)
    if value is None or value in allowed:
        return value
    raise _field_error(key, value, f"one of {allowed} or null")


def _list_field(record: _Record, key: str) -> list[object]:
    value = record.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise _field_error(key, value, "a list or null")
    return cast("list[object]", value)


def pinned_skills(names: Iterable[object]) -> tuple[str, ...]:
    """Validate skill names pinned to a job, dropping repeats but keeping order.

    Names are not checked against installed skills, which can change before a
    run; Deep Agents skips any it cannot find.

    Args:
        names: Candidate skill names.

    Returns:
        Unique valid names.

    Raises:
        CronJobError: If a name is not a lowercase skill name or there are
            more than `MAX_PINNED_SKILLS`.
    """
    result: dict[str, None] = {}
    for name in names:
        if not isinstance(name, str) or not _SKILL_NAME.fullmatch(name):
            msg = f"invalid skill name {name!r}: use lowercase letters, digits, and hyphens"
            raise CronJobError(msg)
        result[name] = None
    if len(result) > MAX_PINNED_SKILLS:
        msg = f"a job can pin at most {MAX_PINNED_SKILLS} skills, not {len(result)}"
        raise CronJobError(msg)
    return tuple(result)


def _field_error(key: str, value: object, expected: str) -> CronJobError:
    """Build the error for a field that is absent or of the wrong type.

    Args:
        key: Field name.
        value: Offending value, or `_MISSING` when the field is absent.
        expected: Description of what the field should have held.

    Returns:
        Error to raise at the call site, so the traceback points there.
    """
    if value is _MISSING:
        return CronJobError(f"cron record is missing required field {key!r}")
    return CronJobError(f"cron field {key!r} must be {expected}, not {type(value).__name__}")


def _optional_date_fields(record: _Record) -> date | None:
    """Rebuild a local date from its integer components.

    Args:
        record: Schedule dictionary.

    Returns:
        Parsed date, or `None` when the schedule carries no date.

    Raises:
        CronJobError: If the components are partial, out of range, or not a
            real calendar date.
    """
    year = _optional_int_field(record, "year")
    month = _optional_int_field(record, "month")
    day = _optional_int_field(record, "day")
    if year is None and month is None and day is None:
        return None
    if year is None or month is None or day is None:
        msg = "a schedule date requires all of 'year', 'month', and 'day'"
        raise CronJobError(msg)
    if (
        not _MIN_YEAR <= year <= _MAX_YEAR
        or not _MIN_MONTH <= month <= _MAX_MONTH
        or not _MIN_DAY <= day <= _MAX_DAY
    ):
        msg = f"{year}-{month}-{day} is not a valid calendar date"
        raise CronJobError(msg)
    try:
        return date(year, month, day)
    except ValueError as exc:
        msg = f"{year}-{month}-{day} is not a valid calendar date"
        raise CronJobError(msg) from exc


def _publish_jobs(temporary: Path, path: Path) -> None:
    temporary.chmod(0o600)
    temporary.replace(path)
    path.chmod(0o600)
    fsync_directory(path.parent)
