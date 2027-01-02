"""Scripted ACP agent for the local smoke checks; it needs no model or credentials."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from acp import (
    PROTOCOL_VERSION,
    InitializeResponse,
    NewSessionResponse,
    PromptResponse,
    run_agent,
)
from acp.interfaces import Agent, Client
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    PermissionOption,
    TextContentBlock,
    ToolCallUpdate,
)

SESSION_ID = "local-session"
TASK = "Check the local fixture."


def _require(condition: bool, message: str) -> None:  # noqa: FBT001  # assertion helper
    if not condition:
        raise AssertionError(message)


class FakeAgent(Agent):
    """Check what the supervisor sends, ask for one permission, then reply in two chunks."""

    def __init__(self, *, wait_for_cancel: bool) -> None:
        """Create the agent; `wait_for_cancel` holds the prompt open until `session/cancel`."""
        self._wait_for_cancel = wait_for_cancel
        self._cancelled = asyncio.Event()

    def on_connect(self, conn: Client) -> None:
        """Keep the client connection for permission requests and updates."""
        self._conn = conn

    async def initialize(
        self,
        protocol_version: int,  # noqa: ARG002  # ACP protocol interface parameter
        client_capabilities: ClientCapabilities | None = None,
        client_info: Any = None,  # noqa: ARG002  # ACP protocol interface parameter
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> InitializeResponse:
        """Require that the client grants no filesystem or terminal access."""
        capabilities = client_capabilities or ClientCapabilities()
        fs = capabilities.fs
        _require(fs is None or not fs.read_text_file, "client must not grant file reads")
        _require(fs is None or not fs.write_text_file, "client must not grant file writes")
        _require(not capabilities.terminal, "client must not grant a terminal")
        return InitializeResponse(protocol_version=PROTOCOL_VERSION)

    async def new_session(
        self,
        cwd: str,
        additional_directories: Any = None,  # noqa: ARG002  # ACP protocol interface parameter
        mcp_servers: list[Any] | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> NewSessionResponse:
        """Require the trusted cwd and no MCP servers."""
        _require(cwd == str(Path.cwd()), "session cwd must match the process cwd")
        _require(not mcp_servers, "client must not send MCP servers")
        return NewSessionResponse(session_id=SESSION_ID)

    async def prompt(  # ty: ignore[invalid-method-override]  # ACP calls by keyword
        self,
        prompt: list[Any],
        session_id: str,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> PromptResponse:
        """Run the scripted turn."""
        _require(session_id == SESSION_ID, "unexpected session")
        _require(
            [block.text for block in prompt if isinstance(block, TextContentBlock)] == [TASK],
            "unexpected prompt",
        )
        if self._wait_for_cancel:
            await self._cancelled.wait()
            return PromptResponse(stop_reason="cancelled")
        response = await self._conn.request_permission(
            session_id=SESSION_ID,
            tool_call=ToolCallUpdate(tool_call_id="demo", title="Demo permission"),
            options=[
                PermissionOption(option_id="allow", kind="allow_once", name="Allow"),
                PermissionOption(option_id="deny", kind="reject_once", name="Reject"),
            ],
        )
        _require(response.outcome == AllowedOutcome(option_id="deny"), "client must reject")
        for text in ("Fixture checked. ", "Permission denied."):
            await self._conn.session_update(
                session_id=SESSION_ID,
                update=AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(type="text", text=text),
                ),
            )
        return PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:  # noqa: ARG002  # ACP protocol interface parameter
        """Stop a prompt that is waiting for cancellation."""
        _require(session_id == SESSION_ID, "unexpected session")
        self._cancelled.set()


if __name__ == "__main__":
    asyncio.run(run_agent(FakeAgent(wait_for_cancel="--wait-for-cancel" in sys.argv)))
