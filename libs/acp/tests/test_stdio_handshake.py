"""End-to-end ACP handshake over stdio against the installed `agent-client-protocol`."""

from __future__ import annotations

import sys
import textwrap
from typing import Any

import pytest
from acp import PROTOCOL_VERSION, spawn_agent_process
from acp.exceptions import RequestError
from acp.interfaces import Client
from acp.schema import ClientCapabilities, Implementation, TextContentBlock

# Spawning a real process catches SDK API drift that in-process tests miss,
# such as helpers removed from the `acp` namespace (#7617).
_SERVER = textwrap.dedent(
    """
    import asyncio

    from acp import run_agent
    from deepagents_acp.server import AgentServerACP


    def build_agent(context):
        raise AssertionError("the handshake must not build the agent")


    asyncio.run(run_agent(AgentServerACP(agent=build_agent)))
    """
)


class _Client(Client):
    async def request_permission(self, *args: Any, **kwargs: Any) -> Any:
        msg = "unexpected permission request"
        raise AssertionError(msg)

    async def session_update(self, *args: Any, **kwargs: Any) -> None:
        return None


async def test_initialize_and_new_session_over_stdio(tmp_path) -> None:
    async with spawn_agent_process(_Client(), sys.executable, "-c", _SERVER) as (conn, _proc):
        init = await conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(name="test", version="0"),
        )
        assert init.protocol_version == PROTOCOL_VERSION
        assert init.agent_capabilities is not None

        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        assert session.session_id


_FAILING_SERVER = textwrap.dedent(
    """
    import asyncio

    from acp import run_agent
    from langchain_core.exceptions import ModelInvalidRequestError
    from deepagents_acp.server import AgentServerACP


    class Graph:
        async def astream(self, *args, **kwargs):
            raise ModelInvalidRequestError(
                "400 function_declarations[3].parameters.properties: only allowed for "
                "OBJECT type (POST https://generativelanguage.googleapis.com/v1beta/"
                "models/gemini:streamGenerateContent?key=AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAK)"
            )
            yield


    asyncio.run(run_agent(AgentServerACP(agent=lambda context: Graph())))
    """
)


async def test_failed_model_call_reaches_the_client_as_a_readable_error(tmp_path) -> None:
    async with spawn_agent_process(_Client(), sys.executable, "-c", _FAILING_SERVER) as (
        conn,
        _proc,
    ):
        await conn.initialize(
            protocol_version=PROTOCOL_VERSION,
            client_capabilities=ClientCapabilities(),
            client_info=Implementation(name="test", version="0"),
        )
        session = await conn.new_session(cwd=str(tmp_path), mcp_servers=[])
        with pytest.raises(RequestError) as caught:
            await conn.prompt(
                prompt=[TextContentBlock(type="text", text="Hi")], session_id=session.session_id
            )

    error = caught.value
    assert error.code == -32603
    assert str(error).startswith("Internal error: ModelInvalidRequestError: 400 function_decl")
    assert "only allowed for OBJECT type" in str(error)
    assert "AIza" not in str(error)
    assert "AIza" not in repr(error.data)
    assert error.data == {"errorType": "ModelInvalidRequestError", "errorKind": "invalid_request"}
