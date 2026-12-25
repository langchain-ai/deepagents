"""Turn-scoped access to existing conversation goals."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

from langchain_core.tools import tool

from deepagents_talon.background import _IN_SUBAGENT

GoalHandler = Callable[[str, int | None, str], Awaitable[str]]
_HANDLER: ContextVar[GoalHandler | None] = ContextVar("talon_goal_handler", default=None)


@contextmanager
def goal_scope(handler: GoalHandler | None) -> Generator[None]:
    """Bind the host's authorized goal operations for this turn."""
    token = _HANDLER.set(handler)
    try:
        yield
    finally:
        _HANDLER.reset(token)


@tool
async def manage_goal(
    action: Literal["list", "direct", "answer", "pause", "resume", "clear", "wait", "block"],
    goal_id: int | None = None,
    text: str = "",
    seconds: int | None = None,
) -> str:
    """Inspect or direct existing goals. Only the user can create one with /goal.

    In chat, list goals or follow an explicit owner instruction for one goal.
    Ask which goal if ambiguous. Never forward unrelated chat or infer approval.
    During autonomous work, use only wait or block, then end the turn. Try
    authorized fixes first. Prefer ask_user for structured decisions.

    Args:
        action: In chat: list, direct, answer, pause, resume or clear. During goal
            work: wait for an external change or block for necessary owner input.
        goal_id: Conversation-local number. Omit for wait, block or a unique target.
        text: Owner direction, clarification answer, wait reason or blocking question.
            Lead with the decision, summarize attempts and recommend a choice.
        seconds: Positive delay for wait only. Talon resumes automatically.
    """
    handler = _HANDLER.get()
    if handler is None or _IN_SUBAGENT.get():
        return "Goal controls are unavailable in this turn."
    if action in {"direct", "answer", "wait", "block"} and not text.strip():
        return f"Provide text for {action}."
    if action == "wait":
        if seconds is None or seconds <= 0:
            return "Provide a positive wait duration in seconds."
        text = f"{seconds} {text.strip()}"
    return await handler(action, goal_id, text)
