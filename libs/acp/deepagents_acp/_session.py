"""One turn's bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from acp.schema import StopReason

    from deepagents_acp._tool_calls import _Chunks, _ToolCall


@dataclass
class _Turn:
    """Bookkeeping for one prompt turn: the tool calls it showed and how it stopped."""

    calls: dict[str, _ToolCall] = field(default_factory=dict)
    chunks: _Chunks = field(default_factory=dict)
    """Streamed tool-call chunks by `(namespace, index)`, so parallel subagents don't merge."""
    stop_reason: StopReason = "end_turn"
