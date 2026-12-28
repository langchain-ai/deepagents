"""Server-scoped MCP selectors for the interpreter allowlist."""

from __future__ import annotations

import logging
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)
_GLOB_CHARS = frozenset("*?[]")


def parse_mcp_selector(entry: str) -> tuple[str, str] | None:
    """Parse a server-scoped MCP selector.

    Returns:
        The literal server and tool glob, or `None` for an exact tool name.

    Raises:
        ValueError: If the selector is malformed or has an unscoped glob.
    """
    if not entry.startswith("mcp:"):
        if not _GLOB_CHARS.isdisjoint(entry):
            msg = "PTC globs require a literal MCP server: mcp:<server>/<tool-glob>"
            raise ValueError(msg)
        return None
    server, separator, pattern = entry.removeprefix("mcp:").partition("/")
    if (
        not server.strip()
        or not _GLOB_CHARS.isdisjoint(server)
        or (separator and (not pattern.strip() or "/" in pattern))
    ):
        msg = "PTC MCP selectors must use mcp:<server> or mcp:<server>/<tool-glob>"
        raise ValueError(msg)
    return server, pattern if separator else "*"


def _matches(tool: BaseTool, server: str, pattern: str) -> bool:
    """Match the MCP loader's original identity, not the exported tool name.

    Returns:
        Whether the tool belongs to the given server and matches the glob.
    """
    metadata = tool.metadata or {}
    original = metadata.get("_deepagents_code_mcp_tool")
    return (
        metadata.get("_deepagents_code_mcp_server") == server
        and isinstance(original, str)
        and fnmatchcase(original, pattern)
    )


def expand_mcp_selectors(
    entries: list[str], mcp_tools: Sequence[BaseTool]
) -> tuple[list[str], dict[str, BaseTool]]:
    """Expand selectors against registered MCP tools that don't require approval.

    Returns:
        Expanded entries and bindings for tools admitted only by selectors.
    """
    from deepagents_code.auto_mode import mcp_tool_is_coherently_read_only

    parsed = [(entry, parse_mcp_selector(entry)) for entry in entries]
    exact = {entry for entry, selector in parsed if selector is None}
    bindings: dict[str, BaseTool] = {}
    expanded: list[str] = []
    for entry, selector in parsed:
        if selector is None:
            expanded.append(entry)
            continue
        matched = [tool for tool in mcp_tools if _matches(tool, *selector)]
        eligible = [tool for tool in matched if mcp_tool_is_coherently_read_only(tool)]
        names = sorted({tool.name for tool in eligible})
        if not names:
            logger.warning(
                "PTC selector %r matched no eligible read-only MCP tools", entry
            )
        else:
            logger.info("PTC selector %r matched %s", entry, names)
        expanded.extend(names)
        bindings.update(
            (tool.name, tool) for tool in eligible if tool.name not in exact
        )
    return expanded, bindings
