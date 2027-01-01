"""Checkpoint the current turn before asking its local TUI to reload plugins."""

from __future__ import annotations

from typing import Any

from langchain.tools import ToolRuntime, tool
from langgraph.types import interrupt


@tool
def request_reload(plugin_id: str, runtime: ToolRuntime[Any, Any]) -> str:
    """Request activation after a user-authorized plugin install or enable.

    Call alone, after the command succeeds, instead of asking the user to type
    /reload. The local TUI asks for confirmation and resumes this same task.
    This does not install plugins, grant access or sign in. Do not retry if denied.

    Args:
        plugin_id: The newly enabled plugin's full name@marketplace ID.
        runtime: Injected tool execution context.

    Returns:
        The client's activation result.
    """
    # ToolNode replays interrupted work. Never pair a restart with another
    # tool that might still be writing files or waiting for permission.
    messages = runtime.state.get("messages", [])
    if not messages or len(getattr(messages[-1], "tool_calls", ())) != 1:
        return "Call request_reload alone after the plugin command has finished."
    result = interrupt({"type": "plugin_reload", "plugin_id": plugin_id})
    return result if isinstance(result, str) else "Plugin reload was not confirmed."
