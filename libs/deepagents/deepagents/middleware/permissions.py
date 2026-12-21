"""Permission rules for filesystem and tool calls."""

from deepagents.middleware.filesystem import FilesystemPermission  # Re-exported for backwards compatibility.
from deepagents.middleware.tool_permissions import ToolPermission, load_tool_permissions

__all__ = ["FilesystemPermission", "ToolPermission", "load_tool_permissions"]
