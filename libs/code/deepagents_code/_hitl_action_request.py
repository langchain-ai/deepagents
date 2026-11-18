"""Approval action requests that name the tool call they gate.

LangChain's `HumanInTheLoopMiddleware` emits `ActionRequest` dicts with only a
name, args, and description. Clients that pair each approval with a rendered
tool call (ACP permission requests, TUI rows) cannot tell two identical calls in
one batch apart without the call's id, so dcode's HITL subclasses attach it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NotRequired

from langchain.agents.middleware.human_in_the_loop import ActionRequest

if TYPE_CHECKING:
    from langchain_core.messages import ToolCall


class ToolCallActionRequest(ActionRequest):
    """An `ActionRequest` that also carries the gated tool call's id."""

    tool_call_id: NotRequired[str]
    """Id of the tool call this request gates; absent when the call has none."""


def with_tool_call_id(
    action: ActionRequest, tool_call: ToolCall
) -> ToolCallActionRequest:
    """Return a copy of `action` tagged with `tool_call`'s id.

    Args:
        action: Action request built for `tool_call`.
        tool_call: The tool call the request gates.

    Returns:
        The same request plus `tool_call_id`, or an unchanged copy when the
            tool call has no id.
    """
    request = ToolCallActionRequest(**action)
    if (tool_call_id := tool_call.get("id")) is not None:
        request["tool_call_id"] = tool_call_id
    return request
