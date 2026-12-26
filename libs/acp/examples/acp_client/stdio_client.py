"""Delegate one task to a trusted local ACP agent over stdio."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    Implementation,
    PermissionOption,
    PromptResponse,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)

if TYPE_CHECKING:
    from pathlib import Path

    from acp.client.connection import ClientSideConnection

TASK_LIMIT = 8_000
OUTPUT_LIMIT = 8_000
CANCEL_GRACE_SECONDS = 0.25


@dataclass(frozen=True)
class TrustedAgent:
    """Operator-approved launch settings; never take these from the model or the task."""

    command: Path
    args: tuple[str, ...]
    cwd: Path
    timeout_seconds: float

    def __post_init__(self) -> None:
        """Reject relative paths so the launch does not depend on `PATH` or the caller's cwd."""
        if not self.command.is_absolute() or not self.cwd.is_absolute():
            msg = "Set an absolute, trusted command and cwd."
            raise ValueError(msg)


class _RejectingClient(Client):
    """Collect one session's agent text and never approve a permission request."""

    def __init__(self) -> None:
        self.session_id: str | None = None
        self.closing = False
        self.text = ""

    async def request_permission(
        self,
        session_id: str,  # noqa: ARG002  # ACP protocol interface parameter
        tool_call: ToolCallUpdate,  # noqa: ARG002  # ACP protocol interface parameter
        options: list[PermissionOption],
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> RequestPermissionResponse:
        reject = next((option for option in options if option.kind == "reject_once"), None)
        if self.closing or reject is None:
            return RequestPermissionResponse(outcome=DeniedOutcome())
        return RequestPermissionResponse(outcome=AllowedOutcome(option_id=reject.option_id))

    async def session_update(
        self,
        session_id: str,
        update: Any,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> None:
        if (
            session_id == self.session_id
            and isinstance(update, AgentMessageChunk)
            and isinstance(update.content, TextContentBlock)
        ):
            self.text += update.content.text[: OUTPUT_LIMIT - len(self.text)]


async def delegate(agent: TrustedAgent, task: str) -> str:
    """Run `task` as one fresh ACP session and return the agent's bounded text reply.

    Raises:
        RuntimeError: If the agent speaks a different ACP protocol version.
    """
    if len(task) > TASK_LIMIT:
        return "ACP task exceeds the 8,000-character limit."
    loop = asyncio.get_running_loop()
    deadline = loop.time() + agent.timeout_seconds
    client = _RejectingClient()
    async with spawn_agent_process(
        client,
        str(agent.command),
        *agent.args,
        cwd=agent.cwd,
        transport_kwargs={"stderr": None, "shutdown_timeout": CANCEL_GRACE_SECONDS},
    ) as (conn, _process):
        try:
            async with asyncio.timeout_at(deadline):
                init = await conn.initialize(
                    protocol_version=PROTOCOL_VERSION,
                    client_capabilities=ClientCapabilities(),
                    client_info=Implementation(name="deep-agents-supervisor", version="0"),
                )
                if init.protocol_version != PROTOCOL_VERSION:
                    msg = "Unsupported ACP protocol version."
                    raise RuntimeError(msg)
                session = await conn.new_session(cwd=str(agent.cwd), mcp_servers=[])
        except TimeoutError:
            return "ACP delegation timed out."
        client.session_id = session.session_id
        return await _prompt(conn, client, task, deadline)


async def _prompt(
    conn: ClientSideConnection, client: _RejectingClient, task: str, deadline: float
) -> str:
    session_id = client.session_id or ""
    remaining = max(deadline - asyncio.get_running_loop().time(), 0)
    prompt = asyncio.ensure_future(
        conn.prompt(session_id=session_id, prompt=[TextContentBlock(type="text", text=task)])
    )
    try:
        response = await asyncio.wait_for(asyncio.shield(prompt), timeout=remaining)
    except (TimeoutError, asyncio.CancelledError) as error:
        acknowledged = await _cancel(conn, client, prompt)
        if isinstance(error, asyncio.CancelledError):
            raise
        if acknowledged:
            return "ACP delegation timed out; agent acknowledged cancellation."
        return "ACP delegation timed out."
    finally:
        prompt.cancel()
    if response.stop_reason != "end_turn":
        return f"ACP turn stopped: {response.stop_reason}."
    if len(client.text) == OUTPUT_LIMIT:
        return f"{client.text}\n[ACP reply capped]"
    return client.text or "No ACP text response."


async def _cancel(
    conn: ClientSideConnection,
    client: _RejectingClient,
    prompt: asyncio.Future[PromptResponse],
) -> bool:
    client.closing = True
    with contextlib.suppress(Exception):
        await conn.cancel(session_id=client.session_id or "")
    done, _ = await asyncio.wait({prompt}, timeout=CANCEL_GRACE_SECONDS)
    if prompt not in done or prompt.cancelled() or prompt.exception() is not None:
        return False
    return prompt.result().stop_reason == "cancelled"
