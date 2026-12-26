"""Agent-facing clock tool.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY
from deepagents.middleware.unsupported_content import UnsupportedContentMiddleware
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from deepagents_talon.timezones import resolve_zone, system_timezone_name

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_core.messages import AnyMessage

_TURN_TIME = ContextVar[str]("talon_turn_time", default="")
_UNKNOWN_ZONE_NOTE = (
    "The host timezone name could not be determined. The local time and UTC "
    "offset below are correct, but ask the user which IANA timezone to use "
    "before creating a wall-clock schedule."
)


def current_time_snapshot(timezone: str | None = None) -> dict[str, Any]:
    """Describe the current instant in a timezone.

    Args:
        timezone: IANA timezone name. Defaults to the host's local timezone.

    Returns:
        Current date, time, and timezone details.

    Raises:
        TimeZoneError: If `timezone` is not a usable IANA region key.
    """
    now_utc = datetime.now(UTC)
    if timezone is not None:
        return _snapshot(now_utc.astimezone(resolve_zone(timezone)), timezone)
    name = system_timezone_name()
    if name is None:
        # No IANA name available, but the OS still knows the correct offset.
        return _snapshot(now_utc.astimezone(), None) | {"note": _UNKNOWN_ZONE_NOTE}
    return _snapshot(now_utc.astimezone(resolve_zone(name)), name)


def _snapshot(local: datetime, name: str | None) -> dict[str, Any]:
    offset = local.strftime("%z")
    return {
        "utc": local.astimezone(UTC).isoformat(),
        "local": local.isoformat(),
        "date": local.strftime("%Y-%m-%d"),
        "time": local.strftime("%H:%M:%S"),
        "day_of_week": local.strftime("%A"),
        "timezone": name,
        "utc_offset": f"{offset[:3]}:{offset[3:]}" if offset else "+00:00",
        "abbreviation": local.tzname(),
    }


def bind_turn_time() -> Token[str]:
    """Capture the time once for a Main or Worker turn."""
    now = current_time_snapshot()
    timezone = now["timezone"] or "IANA timezone unknown"
    return _TURN_TIME.set(
        f"\n\nCurrent time at turn start: {now['utc']} UTC. Host local time: {now['local']} "
        f"({timezone})."
    )


def turn_time_metadata() -> dict[str, str]:
    """Keep each opener's clock stable across checkpoint replays."""
    return {"talon_turn_time": _TURN_TIME.get()}


def _summary_time(request: ModelRequest) -> str | None:
    """Recover the clock of the turn that was compacted, even on later turns."""
    if (
        not request.messages
        or request.messages[0].additional_kwargs.get("lc_source") != "summarization"
    ):
        return None
    stamp = _TURN_TIME.get()
    event = request.state.get(SUMMARIZATION_EVENT_KEY)
    # A replayed summary must keep its original clock across later turns.
    if isinstance(event, dict) and event.get("summary_message") is request.messages[0]:
        history = request.state["messages"]
        end = event.get("created_at_index")
        if not isinstance(end, int):
            return None
        for index in reversed(range(min(end, len(history)))):
            if stamp := history[index].additional_kwargs.get("talon_turn_time"):
                break
    if any(msg.additional_kwargs.get("talon_turn_time") == stamp for msg in request.messages):
        return None
    return stamp


def _with_turn_time(message: AnyMessage, fallback: str | None = None) -> AnyMessage:
    if not isinstance(message, HumanMessage):
        return message
    metadata = message.additional_kwargs.copy()
    stamp = metadata.pop("talon_turn_time", fallback)
    if not stamp:
        return message
    content = message.content
    timed = (
        content + stamp if isinstance(content, str) else [*content, {"type": "text", "text": stamp}]
    )
    return message.model_copy(update={"content": timed, "additional_kwargs": metadata})


class TalonContentMiddleware(UnsupportedContentMiddleware):
    """Render turn clocks only in model inputs, keeping archived user text unchanged."""

    @property
    def name(self) -> str:
        """Keep the SDK's content middleware position after the cached prefix."""
        return "UnsupportedContentMiddleware"

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Replay each turn's own timestamp without changing the system prefix."""
        summary_time = _summary_time(request)
        messages = [
            _with_turn_time(msg, summary_time if index == 0 else None)
            for index, msg in enumerate(request.messages)
            # Older Home checkpoints stored planner snapshots as human messages.
            if msg.additional_kwargs.get("talon_history_source") != "planner_goals"
        ]
        return await super().awrap_model_call(request.override(messages=messages), handler)


@tool
def current_time(timezone: str | None = None) -> dict[str, Any]:
    """Get the current date, time, and timezone.

    Call this before scheduling anything, for a fresh reading during a long
    turn, or to check a specific timezone.

    Args:
        timezone: Optional IANA timezone name, such as `Europe/Berlin`. Defaults
            to the host's local timezone.

    Returns:
        The current `date`, `time`, `day_of_week`, `local` and `utc` timestamps,
        `utc_offset`, `abbreviation`, and IANA `timezone` name. The `timezone`
        value can be passed straight into a `create_job` wall-clock or cron
        schedule, as in `daily at 08:00 <timezone>` or
        `cron 0 12 * * sat,sun <timezone>`, and into `until`. Use `date` to
        compute a relative end such as "three months from now". It is `null`,
        alongside a `note`,
        when the host timezone name could not be determined. Returns an error
        dictionary for an unusable timezone.
    """
    try:
        return current_time_snapshot(timezone)
    except Exception as exc:  # noqa: BLE001  # tool errors are returned to the agent
        return {"error": str(exc)}
