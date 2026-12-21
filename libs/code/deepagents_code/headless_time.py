"""Surface headless deadlines without invalidating cached conversation prefixes."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import HumanMessage, add_notification_metadata

from deepagents_code._cli_context import CLIContextSchema
from deepagents_code._constants import (
    HEADLESS_TIME_MESSAGE_SOURCE,
    SYSTEM_MESSAGE_PREFIX,
)

if TYPE_CHECKING:
    from langgraph.runtime import Runtime


def _time_budget_update(
    state: AgentState, runtime: Runtime[CLIContextSchema]
) -> dict[str, list[HumanMessage]] | None:
    """Record each time-budget milestone without replacing earlier messages.

    Returns:
        A message update for a new milestone, or `None` if no update is needed.
    """
    context = CLIContextSchema.from_payload(runtime.context)
    if context is None or context.headless_timeout_seconds is None:
        return None
    started_ns = context.headless_started_ns
    if started_ns is None:
        return None

    budget = context.headless_timeout_seconds
    elapsed = max(0, time.monotonic_ns() - started_ns) / 1_000_000_000
    remaining = max(0, budget - elapsed)
    milestone = 90 if remaining <= budget / 10 else 50 if remaining <= budget / 2 else 0
    notice_id = f"dcode-headless-time:{started_ns}:{milestone}"
    if any(message.id == notice_id for message in reversed(state["messages"])):
        return None

    deadline = datetime.now(UTC) + timedelta(seconds=remaining)
    notice = HumanMessage(
        id=notice_id,
        content=(
            f"{SYSTEM_MESSAGE_PREFIX} At this point in the headless run, "
            f"the {budget}s time budget had about {remaining:.0f}s remaining. "
            f"Deadline (UTC): {deadline.isoformat(timespec='seconds')}."
        ),
    )
    return {
        "messages": [
            add_notification_metadata(notice, source=HEADLESS_TIME_MESSAGE_SOURCE)
        ]
    }


class HeadlessTimeMiddleware(AgentMiddleware[AgentState, CLIContextSchema]):
    """Keep time-budget milestones in history so later calls can reuse the prefix."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @override
    def before_model(
        self, state: AgentState, runtime: Runtime[CLIContextSchema]
    ) -> dict[str, list[HumanMessage]] | None:
        return _time_budget_update(state, runtime)

    @override
    async def abefore_model(
        self, state: AgentState, runtime: Runtime[CLIContextSchema]
    ) -> dict[str, list[HumanMessage]] | None:
        return _time_budget_update(state, runtime)
