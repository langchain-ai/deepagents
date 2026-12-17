"""Per-session request estimates alongside native LangSmith model traces."""

from collections.abc import Callable, Sequence
from threading import Lock
from time import monotonic
from typing import cast
from uuid import UUID

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
)
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import (
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately as estimate
from langchain_core.outputs import LLMResult


class SessionUsage(UsageMetadataCallbackHandler):
    """Join request composition to provider usage by LangSmith model run ID."""

    def __init__(
        self,
        *,
        counter: Callable[[Sequence[BaseMessage]], int] = estimate,
        capacity: int | None = None,
    ) -> None:
        super().__init__()
        if capacity is not None and capacity <= 0:
            raise ValueError("Capacity must be positive")
        self.counter = counter
        self.capacity = capacity
        self.calls: dict[str, dict[str, object]] = {}
        self.seen: set[str] = set()
        self.guard = Lock()
        self.started: float | None = None

    def on_chat_model_start(
        self,
        serialized: dict,
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: object,
    ) -> None:
        params = kwargs.get("invocation_params")
        tools = params.get("tools", []) if isinstance(params, dict) else []
        batch = messages[0]
        with self.guard:
            if self.started is None:
                self.started = monotonic()
            observations = {"new_tool": 0, "replayed_tool": 0}
            for message in batch:
                if isinstance(message, ToolMessage):
                    key = (
                        "replayed_tool"
                        if message.tool_call_id in self.seen
                        else "new_tool"
                    )
                    observations[key] += self.counter([message])
                    self.seen.add(message.tool_call_id)
            self.calls[str(run_id)] = {
                "system": self.counter(
                    [m for m in batch if isinstance(m, SystemMessage)]
                ),
                "schemas": estimate(
                    [],
                    tools=cast(list, tools) if isinstance(tools, list) else None,
                ),
                "messages": self.counter(batch),
                **observations,
            }

    def on_llm_end(self, response: LLMResult, **kwargs: object) -> None:
        super().on_llm_end(response, **kwargs)
        run_id = kwargs["run_id"]
        if not response.generations or not response.generations[0]:
            return
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None)
        with self.guard:
            row = self.calls.setdefault(str(run_id), {})
            row["usage"] = usage
            if usage and message is not None:
                details = usage.get("input_token_details", {})
                cached = details.get("cache_read")
                row["cached"] = cached
                model = message.response_metadata.get("model_name", "")
                if cached is not None and model in {
                    "openai/gpt-6.3-astra",
                    "gpt-6.3-astra",
                }:
                    inputs = usage["input_tokens"]
                    write, read, output = (
                        (20, 0.8, 60) if inputs > 272000 else (10, 0.4, 40)
                    )
                    row["cost"] = (
                        (inputs - cached) * write
                        + cached * read
                        + usage["output_tokens"] * output
                    ) / 1e6

    def status(self, context: int, *, capacity: int | None = None) -> str:
        with self.guard:
            values = [row.get("usage") for row in self.calls.values()]
            known = [cast(dict[str, int], u) for u in values if isinstance(u, dict)]
            inputs = sum(u["input_tokens"] for u in known)
            outputs = sum(u["output_tokens"] for u in known)
            rows = [row for row in self.calls.values() if row.get("usage")]
            size = f"~{context:,} tokens"
            limit = self.capacity or capacity
            if limit and limit > 0:
                size = f"~{context:,} / {limit:,} tokens ({context / limit:.1%}) | remaining ~{max(0, limit - context):,} tokens"
            last = f"{known[-1]['input_tokens']:,}" if known else "unknown"
            cached = [r.get("cached") for r in rows]
            costs = [r.get("cost") for r in rows]
            hits = (
                f"{sum(cast(list[int], cached)):,}"
                if cached and None not in cached
                else "unknown"
            )
            price = (
                f"~${sum(cast(list[float], costs)):.2f}"
                if costs and None not in costs
                else "cost unknown"
            )
            elapsed = (
                (monotonic() - self.started) / 60 if self.started is not None else 0
            )
            counts = f"{inputs:,} (cached {hits}) out {outputs:,}"
            if len(known) != len(values):
                counts += " (reported calls only)"
            return f"[harness] turn {len(values)} | context {size} | last reported input {last} | total in {counts} | {price} | {elapsed:.1f} min elapsed"


def meter(usage: SessionUsage) -> AgentMiddleware:
    """Override only the outgoing request, never the stored conversation."""

    reports: dict[str, str] = {}

    def attach(outgoing: list, i: int, report: str) -> None:
        outgoing.insert(
            i + 1,
            SystemMessage(
                content=report, additional_kwargs={"__openai_role__": "developer"}
            ),
        )

    @wrap_model_call
    def token_meter(
        request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        outgoing = list(request.messages)
        latest = next(
            (m for m in reversed(outgoing) if not isinstance(m, SystemMessage)), None
        )
        if isinstance(latest, ToolMessage):
            reports.pop(latest.tool_call_id, None)
        for i, message in reversed(list(enumerate(outgoing))):
            if isinstance(message, ToolMessage) and message.tool_call_id in reports:
                report = reports[message.tool_call_id]
                attach(outgoing, i, report)
        if isinstance(latest, ToolMessage):
            system = request.system_message
            if not system and isinstance(request.model_settings, dict):
                instructions = request.model_settings.get("instructions")
                if isinstance(instructions, str):
                    system = SystemMessage(content=instructions)
            messages = [system, *outgoing] if system else outgoing
            profile = request.model.profile
            limit = (
                profile.get("max_input_tokens") if isinstance(profile, dict) else None
            )
            report = usage.status(
                usage.counter(messages),
                capacity=limit if isinstance(limit, int) else None,
            )
            reports[latest.tool_call_id] = report
            i = next(i for i, m in enumerate(outgoing) if m is latest)
            attach(outgoing, i, report)
        return handler(request.override(messages=outgoing))

    return token_meter
