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
    options: tuple[tuple[str, str], ...] = ()
    """Values the user picked for `extra_config_options`, as sorted `(id, value)` pairs."""
    # Fixed for a session's life, so left out of equality and hashing: ACP's MCP server
    # models can't be hashed, and the context keys remembered permissions.
    session_id: str = field(default="", compare=False)
    mcp_servers: tuple[McpServer, ...] = field(default=(), compare=False)
    """MCP servers the client supplied for this session. They belong to it alone."""

    def option(self, option_id: str) -> str | None:
        """Return the value the user picked for an extra config option, if any."""
        return dict(self.options).get(option_id)


@dataclass
class _Session:
    """Everything the server holds for one open session.

    A session is never reopened while its record exists, and closing waits for
    its turn and background tasks, so work started for a session ends with it.
    """

    cwd: str
    opening: asyncio.Task[Any] | None = None
    """The load or resume still restoring the session; it takes no prompts yet."""
    closing: bool = False
    mcp_servers: list[McpServer] = field(default_factory=list)
    mode: str | None = None
    mode_state: SessionModeState | None = None
    model: str | None = None
    options: dict[str, str] = field(default_factory=dict)
    """Values the user picked for `extra_config_options`."""
    unsaved_options: bool = False
    """Option changes held back until the running turn ends."""
    saving: bool = False
    """The ended turn is saving its held option changes."""
    title: str | None = None
    """`""` while one is being generated."""
    agent: CompiledStateGraph | None = None
    """Built on first use and dropped when an option changes."""
    last_agent: CompiledStateGraph | None = None
    """The latest agent built, kept across option changes for metadata writes."""
    turn: asyncio.Task[PromptResponse] | None = None
    plan: list[PlanEntry] | None = None
    tasks: set[asyncio.Task[None]] = field(default_factory=set)
    """Background work, such as titles and command announcements; closing cancels it."""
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
    context_tokens: int | None = None
    """Input plus output tokens of the main agent's latest model call."""
    stop_reason: StopReason = "end_turn"
