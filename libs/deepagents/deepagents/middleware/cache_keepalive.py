"""Keep the Anthropic prompt cache warm while a slow tool runs.

Anthropic's default prompt-cache entry lives five minutes from the start of the
last request that wrote or read it. When a tool runs longer than that (a build,
a test suite, a subagent), the next model call misses the cache and re-writes
the whole conversation at the cache-write price. This middleware re-sends the
previous model request with `max_tokens=1` before the entry expires: the API
reads the cached prefix, refreshes its timer, and returns one token, so the
ping costs one cache read and one output token.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware, ModelResponse
from langchain_core.messages import AIMessage
from langchain_core.runnables.config import var_child_runnable_config
from langgraph.constants import TAG_NOSTREAM

from deepagents.middleware._utils import is_anthropic_chat_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from langchain.agents.middleware.types import ModelCallResult, ModelRequest
    from langchain.tools.tool_node import ToolCallRequest
    from langchain_core.messages import ToolMessage
    from langgraph.types import Command

logger = logging.getLogger(__name__)

_DEFAULT_INTERVAL_SECONDS = 240.0
"""Ping one minute before Anthropic's five-minute cache entry would expire."""

_DEFAULT_MAX_PINGS = 6
"""Bounds the cost of a hung tool to a handful of cache reads."""

PING_TAG = "cache_keepalive"
"""Trace tag on every ping, so pings can be filtered out of turn and call counts."""

_LATE_GRACE_SECONDS = 30.0
"""How late a ping may be; later, the cache entry may have expired and a ping would rewrite it."""


@dataclass
class _PendingCall:
    """A thread's last model request, kept while its tool calls run."""

    request: ModelRequest
    started_at: float
    tool_call_ids: set[str]
    handler: Callable[[ModelRequest], ModelResponse] | None = None
    ahandler: Callable[[ModelRequest], Awaitable[ModelResponse]] | None = None
    active_tools: int = 0
    pings: int = 0
    stop: threading.Event = field(default_factory=threading.Event)
    task: asyncio.Task[None] | None = None


def _messages(response: ModelCallResult) -> list[Any]:
    """Return the messages of a model call result."""
    return response.result if isinstance(response, ModelResponse) else [response]


def _thread_key() -> str:
    """Return the current thread's id, or `""` when the run has none."""
    config = var_child_runnable_config.get() or {}
    return str((config.get("configurable") or {}).get("thread_id", ""))


def _tool_call_ids(response: ModelCallResult) -> list[str]:
    """Return the ids of the tool calls in a model response."""
    ids = (call.get("id") for message in _messages(response) if isinstance(message, AIMessage) for call in message.tool_calls)
    return [i for i in ids if i]


@contextmanager
def _ping_config() -> Iterator[None]:
    """Tag the model call made inside this block as a ping that is not streamed.

    The ping runs inside the tool call's config, so without the `nostream` tag
    LangGraph's `messages` stream would emit its empty reply as an assistant
    message. Tags change only the callbacks, not the request sent to the API.
    """
    config = var_child_runnable_config.get() or {}
    tags = [*(config.get("tags") or []), TAG_NOSTREAM, PING_TAG]
    token = var_child_runnable_config.set({**config, "tags": tags})
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _ping_request(request: ModelRequest) -> ModelRequest:
    """Return `request` asking for one output token and no streaming.

    The Anthropic API rejects `max_tokens=0` with streaming, extended thinking,
    structured output or a forced tool choice; one token avoids those limits.
    The prefix it reads must match the original request byte for byte, so only
    these two settings change.
    """
    return request.override(model_settings={**request.model_settings, "max_tokens": 1, "stream": False})


def _uses_budget_thinking(request: ModelRequest) -> bool:
    """Whether the request uses extended thinking with a token budget.

    The budget is tied to `max_tokens`, so a one-token ping would change it,
    and Anthropic keys the message cache on it. Adaptive thinking has no
    budget and pings normally.
    """
    thinking = request.model_settings.get("thinking") or getattr(request.model, "thinking", None)
    return isinstance(thinking, dict) and thinking.get("type") == "enabled"


class AnthropicCacheKeepaliveMiddleware(AgentMiddleware[Any, Any, Any]):
    """Re-read the Anthropic prompt cache while a long tool call runs.

    Pings start only for tool calls that follow an Anthropic model call, stop as
    soon as the last of those tool calls finishes, and stop for good after
    `max_pings` pings or the first ping error, so a hung tool costs at most
    `max_pings` cache reads. Each thread keeps only its latest model call. A
    tool call that starts after that call's cache entry may have expired (for
    example, after a long human review) is not pinged, since a ping would only
    rewrite the cache. Requests that use extended thinking with a token budget
    are never pinged, since a ping would change the budget and miss the cache.
    Pings appear in traces as model calls with one output token, tagged
    `cache_keepalive` and `nostream` so they never reach a
    `messages` stream. Requests to other providers pass through untouched.

    !!! warning "Experimental"

        This middleware is experimental and may change in a future release.

    Example:
        ```python
        from deepagents import create_deep_agent
        from deepagents.middleware import AnthropicCacheKeepaliveMiddleware

        agent = create_deep_agent(
            model="anthropic:claude-opus-5-5",
            middleware=[AnthropicCacheKeepaliveMiddleware()],
        )
        ```
    """

    def __init__(
        self,
        *,
        interval: float = _DEFAULT_INTERVAL_SECONDS,
        max_pings: int = _DEFAULT_MAX_PINGS,
    ) -> None:
        """Initialize the middleware.

        Args:
            interval: Seconds between the start of the last model request and
                the next ping. Keep it under the cache entry's five-minute TTL.
            max_pings: Most pings sent while one batch of tool calls runs.
        """
        super().__init__()
        self.interval = interval
        self.max_pings = max_pings
        self._pending: dict[str, _PendingCall] = {}
        self._lock = threading.Lock()
        self._warned_thinking = False

    def _pingable(self, request: ModelRequest) -> bool:
        """Whether `request` is an Anthropic request whose cache a ping can refresh."""
        if not is_anthropic_chat_model(request.model):
            return False
        if _uses_budget_thinking(request):
            if not self._warned_thinking:
                self._warned_thinking = True
                logger.warning(
                    "Prompt-cache keep-alive is off for requests with budgeted extended thinking: "
                    "a ping would change the thinking budget and miss the cache."
                )
            return False
        return True

    def _register(self, call: _PendingCall) -> None:
        """Make `call` the thread's pending model call, or clear it if it called no tools.

        Also drops other threads' entries that are too old to ping and have no
        tool calls running, such as a review nobody resumed or a cancelled run.
        """
        key = _thread_key()
        with self._lock:
            for stale in [k for k, c in self._pending.items() if c.active_tools == 0 and self._late(c)]:
                del self._pending[stale]
            if call.tool_call_ids:
                self._pending[key] = call
            else:
                self._pending.pop(key, None)

    def _claim(self, request: ToolCallRequest) -> tuple[_PendingCall | None, bool]:
        """Count this tool call as running on its model call.

        Returns the call, or `None` when there is nothing to keep warm, and
        whether this is the first of its tool calls to start, which starts pings.
        """
        key = _thread_key()
        tool_call_id = request.tool_call.get("id") or ""
        with self._lock:
            call = self._pending.get(key)
            if call is None or tool_call_id not in call.tool_call_ids:
                return None, False
            call.tool_call_ids.discard(tool_call_id)
            if not call.tool_call_ids:
                del self._pending[key]
            if call.active_tools == 0 and self._late(call):
                # The cache entry may already be gone, e.g. after a long human review.
                return None, False
            call.active_tools += 1
            return call, call.active_tools == 1

    def _release(self, call: _PendingCall) -> bool:
        """Count one tool call as finished; return whether none are left running."""
        with self._lock:
            call.active_tools -= 1
            return call.active_tools == 0

    def _late(self, call: _PendingCall) -> bool:
        """Whether a ping now would be too late to refresh the cache entry."""
        return time.monotonic() > call.started_at + self.interval + _LATE_GRACE_SECONDS

    def _next_delay(self, call: _PendingCall) -> float:
        """Seconds until the cache entry is due for a refresh."""
        return max(call.started_at + self.interval - time.monotonic(), 0.0)

    def _log_ping(self, call: _PendingCall, response: ModelResponse) -> None:
        """Log one ping and its cache usage."""
        usage = next((m.usage_metadata for m in response.result if isinstance(m, AIMessage)), None) or {}
        details = usage.get("input_token_details") or {}
        logger.info(
            "Prompt-cache keep-alive ping %d/%d: cache_read=%s cache_creation=%s",
            call.pings,
            self.max_pings,
            details.get("cache_read"),
            details.get("cache_creation"),
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Remember an Anthropic request so its tool calls can keep its cache warm."""
        started_at = time.monotonic()
        response = handler(request)
        if self._pingable(request):
            ids = set(_tool_call_ids(response))
            self._register(_PendingCall(request=request, started_at=started_at, tool_call_ids=ids, handler=handler))
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Remember an Anthropic request so its tool calls can keep its cache warm (async version)."""
        started_at = time.monotonic()
        response = await handler(request)
        if self._pingable(request):
            ids = set(_tool_call_ids(response))
            self._register(_PendingCall(request=request, started_at=started_at, tool_call_ids=ids, ahandler=handler))
        return response

    def _ping_loop(self, call: _PendingCall) -> None:
        """Ping until the tool calls finish, `max_pings` is reached, or a ping fails."""
        while call.pings < self.max_pings and not call.stop.wait(self._next_delay(call)):
            if self._late(call):
                return
            call.started_at = time.monotonic()
            call.pings += 1
            try:
                with _ping_config():
                    response = call.handler(_ping_request(call.request))  # ty: ignore[call-non-callable]
            except Exception:  # noqa: BLE001  # A best-effort ping must never fail the running tool call.
                logger.warning("Prompt-cache keep-alive ping failed; stopping pings.", exc_info=True)
                return
            self._log_ping(call, response)

    async def _aping_loop(self, call: _PendingCall) -> None:
        """Ping until cancelled, `max_pings` is reached, or a ping fails (async version)."""
        while call.pings < self.max_pings:
            await asyncio.sleep(self._next_delay(call))
            if self._late(call):
                return
            call.started_at = time.monotonic()
            call.pings += 1
            try:
                with _ping_config():
                    response = await call.ahandler(_ping_request(call.request))  # ty: ignore[call-non-callable]
            except Exception:  # noqa: BLE001  # A best-effort ping must never fail the running tool call.
                logger.warning("Prompt-cache keep-alive ping failed; stopping pings.", exc_info=True)
                return
            self._log_ping(call, response)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Keep the cache warm in a background thread while the tool runs."""
        call, first = self._claim(request)
        if call is None or call.handler is None:
            return handler(request)
        if first:
            call.stop = threading.Event()
            context = contextvars.copy_context()
            threading.Thread(target=context.run, args=(self._ping_loop, call), daemon=True).start()
        try:
            return handler(request)
        finally:
            if self._release(call):
                call.stop.set()

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Keep the cache warm in a background task while the tool runs (async version)."""
        call, first = self._claim(request)
        if call is None or call.ahandler is None:
            return await handler(request)
        if first:
            call.task = asyncio.create_task(self._aping_loop(call))
        try:
            return await handler(request)
        finally:
            if self._release(call) and call.task is not None:
                call.task.cancel()
