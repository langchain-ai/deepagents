"""Memory loading for long-lived Talon conversations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from deepagents.middleware.memory import MemoryMiddleware
from langchain_core.messages import SystemMessage

if TYPE_CHECKING:
    from deepagents.middleware.memory import MemoryState, MemoryStateUpdate
    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime

PROMPT_CACHE_TTL: Literal["5m", "1h"] = "1h"
"""Lifetime of every Anthropic cache breakpoint Talon sets.

Anthropic rejects a request whose longer-lived breakpoint follows a shorter-lived
one, so the memory breakpoint must use the same lifetime as prompt caching.
"""


class TalonMemoryMiddleware(MemoryMiddleware):
    """Reload configured memory sources before every turn."""

    @property
    def name(self) -> str:
        """Replace the SDK memory middleware in its existing stack position."""
        return "MemoryMiddleware"

    def before_agent(
        self, state: MemoryState, runtime: Runtime, config: RunnableConfig
    ) -> MemoryStateUpdate | None:
        """Read current sources without changing the incoming checkpoint state."""
        state = state.copy()
        state.pop("memory_contents", None)
        return super().before_agent(state, runtime, config)

    async def abefore_agent(
        self, state: MemoryState, runtime: Runtime, config: RunnableConfig
    ) -> MemoryStateUpdate | None:
        """Read current sources without changing the incoming checkpoint state."""
        state = state.copy()
        state.pop("memory_contents", None)
        return await super().abefore_agent(state, runtime, config)

    def modify_request(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        """Give the SDK's system-prompt cache breakpoint Talon's cache lifetime.

        Args:
            request: Model request to modify.

        Returns:
            Request with memory injected and its breakpoint set to `PROMPT_CACHE_TTL`.
        """
        request = super().modify_request(request)
        system = request.system_message
        if system is None or not system.content_blocks:
            return request
        blocks = list(system.content_blocks)
        last = blocks[-1]
        if not isinstance(last, dict) or last.get("cache_control") != {"type": "ephemeral"}:
            return request
        control = {"type": "ephemeral", "ttl": PROMPT_CACHE_TTL}
        blocks[-1] = {**last, "cache_control": control}  # ty: ignore[invalid-assignment]
        return request.override(system_message=SystemMessage(content_blocks=blocks))
