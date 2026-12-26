"""Turn-scoped access to existing conversation goals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphBubbleUp

from deepagents_talon.background import _IN_SUBAGENT

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.messages import ToolCall
    from langgraph.types import Command

GoalHandler = Callable[[str, int | None, str], Awaitable[str]]
_HANDLER: ContextVar[GoalHandler | None] = ContextVar("talon_goal_handler", default=None)
_EXECUTION: ContextVar[bool] = ContextVar("talon_goal_execution", default=False)


class GoalSuspendedError(GraphBubbleUp):
    """Stop graph execution at a durable wait, question or approval boundary."""


@contextmanager
def goal_scope(handler: GoalHandler | None, *, execution: bool = False) -> Generator[None]:
    """Bind the host's authorized goal operations for this turn."""
    token = _HANDLER.set(handler)
    execution_token = _EXECUTION.set(execution)
    try:
        yield
    finally:
        _EXECUTION.reset(execution_token)
        _HANDLER.reset(token)


class GoalSuspensionMiddleware(AgentMiddleware):
    """Keep goal suspension and handoff from racing tools in the same step."""

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Apply goal-specific rules to mixed tool batches."""
        call = request.tool_call
        if _EXECUTION.get() or _HANDLER.get() is not None:
            batch = next(
                (m for m in reversed(request.state["messages"]) if isinstance(m, AIMessage)), None
            )
            if batch is not None and len(batch.tool_calls) > 1:
                hint = _mixed_batch_hint(call, batch)
                if hint:
                    return ToolMessage(
                        hint, name=call["name"], tool_call_id=call["id"] or "", status="error"
                    )
        return await handler(request)


def _mixed_batch_hint(call: ToolCall, batch: AIMessage) -> str:
    if not _EXECUTION.get() and any(
        item["name"] == "manage_goal" and item["args"].get("action") == "direct"
        for item in batch.tool_calls
    ):
        return "Call manage_goal(direct) on its own. Leave execution to the goal."
    if _EXECUTION.get() and (
        call["name"] == "ask_user"
        or (call["name"] == "manage_goal" and call["args"].get("action") == "wait")
    ):
        return "Call this tool on its own after the other tool results arrive."
    return ""


@tool
async def manage_goal(
    action: Literal["list", "direct", "answer", "pause", "resume", "clear", "wait"],
    goal_id: int | None = None,
    text: str = "",
    seconds: int | None = None,
) -> str:
    """Inspect or direct existing goals. Only the user can create one with /goal.

    In chat, list goals or follow an explicit owner instruction for one goal.
    List shows Talon's saved goal state, not live PR, CI, or other external state.
    Check the source for live status; never infer completion from the list.
    Clearing requires the owner to send /goal clear [ID] directly.
    For an explicit direction to a background goal, call direct and report its result.
    Direct updates the goal's objective and criteria; the goal is the only worker.
    Do not execute, delegate, or repeat its work from chat.
    Ask which goal if ambiguous. Never forward unrelated chat or infer approval.
    During goal work, use wait for external changes, then end the turn. Try
    authorized fixes first. Use ask_user for a necessary owner decision.

    Args:
        action: In chat: list, direct, answer, pause or resume. During goal
            work: wait for an external change.
        goal_id: Conversation-local number. Omit for wait or a unique target.
        text: Owner direction, clarification answer or wait reason.
        seconds: Positive delay for wait only. Talon resumes automatically.
    """
    handler = _HANDLER.get()
    if handler is None or _IN_SUBAGENT.get():
        return "Goal controls are unavailable in this turn."
    if action in {"direct", "answer", "wait"} and not text.strip():
        return f"Provide text for {action}."
    if action == "wait":
        if seconds is None or seconds <= 0:
            return "Provide a positive wait duration in seconds."
        text = f"{seconds} {text.strip()}"
    return await handler(action, goal_id, text)
