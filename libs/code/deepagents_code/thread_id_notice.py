"""Tell the agent its own thread ID without changing the system prompt."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import HumanMessage, add_notification_metadata

from deepagents_code._constants import (
    SYSTEM_MESSAGE_PREFIX,
    THREAD_ID_MESSAGE_SOURCE,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

_THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,200}")
"""Thread IDs shown to the model verbatim; dcode's own IDs are UUIDs."""


def _thread_id_notice(thread_id: object) -> HumanMessage | None:
    """Build the model-only message that names the current thread.

    Args:
        thread_id: Value read from the runtime. A client can supply any string,
            so anything but a plain ID token is ignored.

    Returns:
        The notice, or `None` when there is no usable thread ID.
    """
    if not isinstance(thread_id, str) or not _THREAD_ID_PATTERN.fullmatch(thread_id):
        return None
    return add_notification_metadata(
        HumanMessage(
            content=(
                f"{SYSTEM_MESSAGE_PREFIX} This conversation's thread ID is "
                f"`{thread_id}`. Use it when a tool, skill, or command needs the "
                "current thread, such as looking up its LangSmith trace."
            ),
            id=f"thread-id-{thread_id}",
        ),
        source=THREAD_ID_MESSAGE_SOURCE,
    )


def _with_thread_id(request: ModelRequest) -> ModelRequest:
    """Return `request` led by the thread ID notice, when the ID is known."""
    info = getattr(request.runtime, "execution_info", None)
    notice = _thread_id_notice(getattr(info, "thread_id", None))
    if notice is None:
        return request
    return request.override(messages=[notice, *request.messages])


class ThreadIdNoticeMiddleware(AgentMiddleware):
    """Lead every model request with a message naming the current thread.

    Thread-scoped tooling (the thread inspector skill, the LangSmith CLI, an
    MCP server) needs the literal ID, which the model cannot otherwise see.

    The ID differs per thread, so it stays out of the system prompt, which
    remains byte-identical across threads for provider prompt caches. The
    notice is added to each request and never checkpointed: a message saved
    after the user's prompt would be hidden by the next summarization, and
    would stop the SDK from offloading an oversized prompt, which it does only
    for the last message. Its fixed leading position keeps each thread's own
    cached prefix stable.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(_with_thread_id(request))

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_with_thread_id(request))


__all__ = ["ThreadIdNoticeMiddleware"]
