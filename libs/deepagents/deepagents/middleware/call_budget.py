"""Share a finite model-call allowance across in-process task branches."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage
from langgraph.config import get_config

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from langchain.agents.middleware.types import ContextT, ModelRequest, ResponseT


class _Allowance:
    def __init__(self, limit: int, reserve: int) -> None:
        self.remaining = limit
        self.reserve = reserve
        self.lock = Lock()

    def admit(self, *, child: bool) -> bool:
        with self.lock:
            if self.remaining <= (self.reserve if child else 0):
                return False
            self.remaining -= 1
            return True


class SharedModelCallLimitMiddleware(AgentMiddleware):
    """Bound model calls across a parent and its participating subagents.

    Install the same middleware instance on the parent and each isolated child.
    Wrap the whole invocation (including stream consumption) in a fresh scope:

    ```python
    limit = SharedModelCallLimitMiddleware()
    agent = create_deep_agent(
        middleware=[limit],
        subagents=[
            {
                "name": "reader",
                "description": "Read a document",
                "system_prompt": "Summarize your assigned document.",
                "middleware": [limit],
            }
        ],
    )
    with limit.scope(8, reserve=1):
        result = agent.invoke(inputs)
    ```

    Each admitted handler call consumes one slot, even on failure. To count
    retries made by another middleware, place the limit inside that middleware.
    Provider-internal retries and remote workers are outside this allowance.
    Exhaustion returns a final message without calling the model. A child
    reports its incomplete work through the ordinary task result.

    Scopes follow the execution context. They do not persist in checkpoints.
    Without an active scope the middleware passes calls through.
    """

    def __init__(self) -> None:
        """Create a reusable middleware with no active call limit."""
        self._current: ContextVar[_Allowance | None] = ContextVar("model_call_allowance", default=None)

    @contextmanager
    def scope(self, limit: int, *, reserve: int = 0) -> Iterator[None]:
        """Share one allowance for the duration of this block.

        Args:
            limit: Maximum number of model handler calls.
            reserve: Slots that only the parent can spend, for example to summarize results.

        Raises:
            ValueError: If the limit is not positive or the reserve is outside the allowance.
        """
        if type(limit) is not int or type(reserve) is not int or not 0 <= reserve <= limit or limit < 1:
            msg = "Expected a positive integer limit and an integer reserve between zero and the limit."
            raise ValueError(msg)
        token = self._current.set(_Allowance(limit, reserve))
        try:
            yield
        finally:
            self._current.reset(token)

    def _admit(self) -> bool:
        allowance = self._current.get()
        if allowance is None:
            return True
        metadata = get_config().get("metadata") or {}
        return allowance.admit(child="lc_subagent_tool_call_id" in metadata)

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Reserve a slot before the synchronous handler runs."""
        if self._admit():
            return handler(request)
        return ModelResponse(result=[AIMessage(content="Task incomplete: shared model call limit reached.")])

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """Reserve a slot before the asynchronous handler runs."""
        if self._admit():
            return await handler(request)
        return ModelResponse(result=[AIMessage(content="Task incomplete: shared model call limit reached.")])
