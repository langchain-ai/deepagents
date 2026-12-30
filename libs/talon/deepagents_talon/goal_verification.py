"""Read-only checks for one saved goal result."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from langchain.agents.middleware.types import AgentMiddleware, TracePolicy, omit_payload
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langgraph.errors import GraphBubbleUp

from deepagents_talon.credential_sinks import redact_credentials
from deepagents_talon.goal_grading import WEB_SOURCES

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.tools import BaseTool
    from langgraph.types import Command

    from deepagents_talon.goal_grading import Observation


def named_files(text: str) -> list[str]:
    """Extract literal file references from the owner's current command.

    Args:
        text: Private owner request, excluding prior conversation and model output.

    Returns:
        Candidate paths for workspace validation.
    """
    return [
        path
        for word in text.split()
        if re.fullmatch(r"[\w./-]+\.[a-zA-Z]\w*", path := word.rstrip(".,;:").strip("`'\""))
    ]


def evidence_search(history: Sequence[Observation]) -> BaseTool:
    """Build a literal search over one revision's displaced tool observations.

    Args:
        history: Redacted observations outside the grading transcript.

    Returns:
        A tool with no access to other goals or the conversation seed.
    """
    entries = [
        f"{item.source} {item.message().text}"
        for item in sorted(history, key=lambda item: item.checked_at, reverse=True)
        if item.source not in WEB_SOURCES
    ]

    @tool
    def search_goal_evidence(query: str, offset: int = 0) -> str:
        """Find saved tool results by literal text or tool name, newest first.

        Use a zero-based match offset to page through historical observations.
        These results cannot establish fresh external status.
        """
        needle = query.strip().casefold()
        matches = [entry for entry in entries if needle and needle in entry.casefold()]
        if not 0 <= offset < len(matches):
            return ""
        return f"Historical match {offset + 1} of {len(matches)}\n{matches[offset]}"

    return search_goal_evidence


class VerificationChecks(AgentMiddleware):
    """Limit reads across parallel calls and require new evidence before upgrading a grade."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(
        self,
        tools: Sequence[BaseTool],
        permitted: Callable[[BaseTool], Awaitable[bool]],
    ) -> None:
        """Bind the available tools and the live policy for this review."""
        self.tools = list(tools)
        self.permitted = permitted
        self.remaining = 6
        self.checked = False
        self.external = False

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage:
        """Return only bounded, redacted text to the grader."""
        call = request.tool_call
        unavailable = ToolMessage(
            "Check unavailable. Report any remaining gap.",
            name=call["name"],
            tool_call_id=call["id"],
            status="error",
        )
        if self.remaining <= 0 or request.tool is None:
            return unavailable
        self.remaining -= 1
        if not await self.permitted(request.tool):
            return unavailable
        try:
            result = await handler(request)
        except GraphBubbleUp:
            raise
        except Exception:  # noqa: BLE001  # Never expose provider error payloads to the grader.
            return unavailable
        if (
            not isinstance(result, ToolMessage)
            or result.status == "error"
            or not result.text.strip()
        ):
            return unavailable
        self.checked = True
        self.external |= call["name"] != "search_goal_evidence"
        text = redact_credentials(result.text)
        limit = 4200
        if len(text) > limit:
            text = text[:limit] + "\n[Truncated]"
        return ToolMessage(text, name=call["name"], tool_call_id=call["id"])
