"""Middleware that shows the model a running meter of its own usage.

After every model turn that called tools, the agent sees a one-line status
before its next call, for example:

```
[meter] turn 14 | context 48,210 / 200,000 tokens | total in 512,300 (cached 401,000) out 9,800 | 6.3 min elapsed
```

With a turn or time budget the line also says how much of it is used, and adds
`budget nearly used` once a share of it is gone.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware.types import AgentMiddleware, AgentState, PrivateStateAttr
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_core.language_models import BaseChatModel
    from langgraph.runtime import Runtime

METER_MESSAGE_SOURCE = "meter"
"""`lc_source` value in `additional_kwargs` that marks a meter note."""


class MeterTotals(TypedDict):
    """Usage counted since the current agent run started."""

    started_at: float
    """Unix time the run started."""

    turns: int
    """Model calls made in this run."""

    context_tokens: int
    """Input plus output tokens of the latest model call: roughly the context in use."""

    input_tokens: int
    """Input tokens summed over every call, cached ones included."""

    cached_tokens: int
    """Input tokens read from the provider's prompt cache."""

    output_tokens: int
    """Output tokens summed over every call."""


class MeterState(AgentState):
    """State for `MeterMiddleware`."""

    _meter: NotRequired[Annotated[MeterTotals, PrivateStateAttr]]
    """Running totals for the current run; reset when a run starts."""


class MeterMiddleware(AgentMiddleware[MeterState, Any, Any]):
    """Show the model its turn count, context size, token use and elapsed time after every tool turn.

    !!! warning "Experimental"

        This middleware is experimental and may change.

    The note is a `HumanMessage` added to the conversation before the next
    model call, so it costs no extra model call. It is kept in history rather
    than added only to the outgoing request: a note that changed at the end of
    every request would break provider prompt caching on each turn.

    Totals cover one agent run (one `invoke`), and are kept in private state so
    that subagents and summarization do not reset or inherit them.

    Example:
        ```python
        from deepagents import create_deep_agent
        from deepagents.middleware import MeterMiddleware

        agent = create_deep_agent(middleware=[MeterMiddleware(max_minutes=30)])
        ```
    """

    state_schema = MeterState

    def __init__(
        self,
        *,
        context_window: int | None = None,
        max_turns: int | None = None,
        max_minutes: float | None = None,
        warn_at: float = 0.8,
    ) -> None:
        """Create the middleware.

        Args:
            context_window: The model's context window in tokens, shown next to the context size.

                Read from the model profile's `max_input_tokens` when not given.
            max_turns: Turn budget to report against. The middleware never stops the run.
            max_minutes: Time budget, in minutes, to report against. The middleware never stops the run.
            warn_at: Share of a budget, between 0 and 1, after which the note adds `budget nearly used`.

        Raises:
            ValueError: If a budget is not positive or `warn_at` is outside 0 to 1.
        """
        super().__init__()
        if (max_turns is not None and max_turns <= 0) or (max_minutes is not None and max_minutes <= 0):
            msg = "max_turns and max_minutes must be positive"
            raise ValueError(msg)
        if not 0 < warn_at <= 1:
            msg = "warn_at must be greater than 0 and at most 1"
            raise ValueError(msg)
        self.context_window = context_window
        self._profile_window: int | None = None
        self.max_turns = max_turns
        self.max_minutes = max_minutes
        self.warn_at = warn_at

    def before_agent(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any]:  # noqa: ARG002  # hook signature
        """Start fresh totals for this run."""
        totals = MeterTotals(started_at=time.time(), turns=0, context_tokens=0, input_tokens=0, cached_tokens=0, output_tokens=0)
        return {"_meter": totals}

    def after_model(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any] | None:  # noqa: ARG002  # hook signature
        """Add the latest model call's usage to the totals."""
        totals = state.get("_meter")
        last = state["messages"][-1] if state["messages"] else None
        if totals is None or not isinstance(last, AIMessage):
            return None
        return {"_meter": _add_usage(totals, last)}

    def before_model(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any] | None:  # noqa: ARG002  # hook signature
        """Add the meter note after tool results, before the next model call."""
        totals = state.get("_meter")
        messages = state["messages"]
        if totals is None or totals["turns"] == 0 or not messages or not isinstance(messages[-1], ToolMessage):
            return None
        note = HumanMessage(content=self.status_line(totals), additional_kwargs={"lc_source": METER_MESSAGE_SOURCE})
        return {"messages": [note]}

    async def abefore_agent(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any]:
        """Start fresh totals for this run (async version)."""
        return self.before_agent(state, runtime)

    async def aafter_model(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Add the latest model call's usage to the totals (async version)."""
        return self.after_model(state, runtime)

    async def abefore_model(self, state: MeterState, runtime: Runtime[Any]) -> dict[str, Any] | None:
        """Add the meter note before the next model call (async version)."""
        return self.before_model(state, runtime)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Remember the request model's context window for the next note."""
        self._profile_window = _profile_window(request.model)
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Remember the request model's context window for the next note (async version)."""
        self._profile_window = _profile_window(request.model)
        return await handler(request)

    def status_line(self, totals: MeterTotals) -> str:
        """Format the note the model sees.

        Args:
            totals: Usage counted so far in this run.

        Returns:
            The one-line status.
        """
        minutes = (time.time() - totals["started_at"]) / 60
        window = self.context_window or self._profile_window
        size = f"{totals['context_tokens']:,}" + (f" / {window:,}" if window else "")
        parts = [
            f"[meter] turn {totals['turns']}",
            f"context {size} tokens",
            f"total in {totals['input_tokens']:,} (cached {totals['cached_tokens']:,}) out {totals['output_tokens']:,}",
            f"{minutes:.1f} min elapsed",
        ]
        return " | ".join(parts + self._budget_parts(totals["turns"], minutes))

    def _budget_parts(self, turns: int, minutes: float) -> list[str]:
        """Return the budget fields of the status line."""
        parts: list[str] = []
        used = 0.0
        if self.max_turns is not None:
            parts.append(f"{turns} of {self.max_turns} turns used")
            used = max(used, turns / self.max_turns)
        if self.max_minutes is not None:
            parts.append(f"{minutes:.1f} of {self.max_minutes:g} min used")
            used = max(used, minutes / self.max_minutes)
        if parts and used >= self.warn_at:
            parts.append("budget nearly used")
        return parts


def _add_usage(totals: MeterTotals, message: AIMessage) -> MeterTotals:
    """Return `totals` with one more turn and the message's token usage added."""
    usage = message.usage_metadata or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    cached = (usage.get("input_token_details") or {}).get("cache_read", 0)
    return MeterTotals(
        started_at=totals["started_at"],
        turns=totals["turns"] + 1,
        context_tokens=input_tokens + output_tokens,
        input_tokens=totals["input_tokens"] + input_tokens,
        cached_tokens=totals["cached_tokens"] + cached,
        output_tokens=totals["output_tokens"] + output_tokens,
    )


def _profile_window(model: BaseChatModel) -> int | None:
    """Return the model profile's `max_input_tokens`, if it has one."""
    profile = getattr(model, "profile", None)
    limit = profile.get("max_input_tokens") if isinstance(profile, dict) else None
    return limit if isinstance(limit, int) else None
