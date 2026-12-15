"""Expose the headless CLI's deadline to the model without changing history."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import HumanMessage

from deepagents_code._cli_context import CLIContextSchema
from deepagents_code._constants import SYSTEM_MESSAGE_PREFIX

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelRequest, ModelResponse


def _with_time_budget(
    request: ModelRequest[CLIContextSchema],
) -> ModelRequest[CLIContextSchema]:
    context = CLIContextSchema.from_payload(request.runtime.context)
    if context is None or context.headless_timeout_seconds is None:
        return request
    started_ns = context.headless_started_ns
    if started_ns is None:
        return request
    budget = context.headless_timeout_seconds
    elapsed = max(0, time.monotonic_ns() - started_ns) // 1_000_000_000
    remaining = max(0, budget - elapsed)
    date = datetime.now(UTC).date().isoformat()
    notice = HumanMessage(
        content=(
            f"{SYSTEM_MESSAGE_PREFIX} Headless run time budget: {budget}s total, "
            f"{elapsed}s elapsed, about {remaining}s remaining. UTC date: {date}."
        )
    )
    return request.override(messages=[*request.messages, notice])


class HeadlessTimeMiddleware(AgentMiddleware[AgentState, CLIContextSchema]):
    """Append a live deadline signal only to the current model request."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[CLIContextSchema],
        handler: Callable[[ModelRequest[CLIContextSchema]], ModelResponse],
    ) -> ModelResponse:
        return handler(_with_time_budget(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[CLIContextSchema],
        handler: Callable[[ModelRequest[CLIContextSchema]], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_with_time_budget(request))
