"""Per-trial request estimates alongside native LangSmith model traces."""

from collections.abc import Callable, Sequence
from threading import Lock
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


class TrialUsage(UsageMetadataCallbackHandler):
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
        self.last = "unknown"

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
            self.calls.setdefault(str(run_id), {})["usage"] = usage
            self.last = (
                f"{usage['input_tokens']}/{usage['output_tokens']}"
                if usage
                else "unknown"
            )

    def status(self, context: int) -> str:
        with self.guard:
            values = [row.get("usage") for row in self.calls.values()]
            known = [cast(dict[str, int], u) for u in values if isinstance(u, dict)]
            inputs = sum(u["input_tokens"] for u in known)
            outputs = sum(u["output_tokens"] for u in known)
            total = f"{inputs}/{outputs}" if len(known) == len(values) else "unknown"
            size = str(context)
            if self.capacity:
                size += f"/{self.capacity} ({context / self.capacity:.1%})"
            return f"Turn {len(values) + 1}; estimated message tokens: {size}; cumulative input/output: {total}; last call input/output: {self.last}."


def meter(usage: TrialUsage) -> AgentMiddleware:
    """Override only the outgoing request, never the stored conversation."""

    reports: dict[str, str] = {}

    @wrap_model_call
    def token_meter(
        request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        original = request.system_message
        outgoing = list(request.messages)
        messages = [original, *outgoing] if original else outgoing
        status = usage.status(usage.counter(messages))
        if outgoing and isinstance(outgoing[-1], ToolMessage):
            reports.setdefault(outgoing[-1].tool_call_id, status)
        for i, message in enumerate(outgoing):
            if isinstance(message, ToolMessage) and message.tool_call_id in reports:
                suffix = "\n\n[Runtime usage] " + reports[message.tool_call_id]
                content = message.content
                outgoing[i] = message.model_copy(
                    update={
                        "content": content + suffix
                        if isinstance(content, str)
                        else [*content, suffix]
                    }
                )
        return handler(request.override(messages=outgoing))

    return token_meter
