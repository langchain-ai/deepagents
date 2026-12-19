"""Per-session state: the factory's context, the session record, and one turn's bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeAlias

from acp.schema import AcpMcpServer, HttpMcpServer, McpServerStdio, SseMcpServer

from deepagents_acp._permissions import _Permissions

if TYPE_CHECKING:
    import asyncio

    from acp import PromptResponse
    from acp.schema import PlanEntry, SessionModeState, StopReason
    from langgraph.graph.state import CompiledStateGraph

    from deepagents_acp._tool_calls import _Chunks, _ToolCall

McpServer: TypeAlias = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
"""Type alias for ACP MCP server configuration variants."""


@dataclass(frozen=True, slots=True)
class AgentSessionContext:
    """Context for an agent session, including working directory, mode, and model."""

    cwd: str
    mode: str
    model: str | None = None


@dataclass
class _Session:
    """Everything the server holds for one open session.

    A session is never reopened while its record exists, and closing waits for
    its turn, so work started for a session ends with it.
    """

    cwd: str
    opening: asyncio.Task[Any] | None = None
    """The load or resume still restoring the session; it takes no prompts yet."""
    closing: bool = False
    mcp_servers: list[McpServer] = field(default_factory=list)
    mode: str | None = None
    mode_state: SessionModeState | None = None
    model: str | None = None
    unsaved_options: bool = False
    """Option changes held back until the running turn ends."""
    saving: bool = False
    """The ended turn is saving its held option changes."""
    agent: CompiledStateGraph | None = None
    """Built on first use and dropped when an option changes."""
    turn: asyncio.Task[PromptResponse] | None = None
    plan: list[PlanEntry] | None = None
    permissions: _Permissions = field(default_factory=_Permissions)


@dataclass
class _Turn:
    """Bookkeeping for one prompt turn: its options, tool calls, and interrupt scopes."""

    context: AgentSessionContext
    """The session's options when the turn started; a change mid-turn applies next turn."""
    calls: dict[str, _ToolCall] = field(default_factory=dict)
    chunks: _Chunks = field(default_factory=dict)
    """Streamed tool-call chunks by `(namespace, index)`, so parallel subagents don't merge."""
    interrupt_scopes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    """The agent each streamed interrupt came from, keyed by interrupt id."""
    stop_reason: StopReason = "end_turn"
