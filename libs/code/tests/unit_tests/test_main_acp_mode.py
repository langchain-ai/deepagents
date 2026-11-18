"""Unit tests for ACP mode behavior in `cli_main`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langchain_core.runnables import RunnableConfig

from deepagents_acp.server import AgentSessionContext

if TYPE_CHECKING:
    from deepagents_code.acp import DcodeAgentServer

from deepagents_code.main import _run_acp_cli_async, cli_main


def _make_acp_args(**overrides: object) -> argparse.Namespace:
    args = argparse.Namespace(
        acp=True,
        model=None,
        model_params=None,
        profile_override=None,
        agent="agent",
        mcp_config=None,
        no_mcp=False,
        trust_project_mcp=False,
        auto_classifier_model=None,
        summarization_model=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_acp_mode_rejects_auto_classifier_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ACP must reject an authorization setting it cannot apply."""
    args = _make_acp_args(auto_classifier_model="openai:gpt-5.5-mini")

    with (
        patch.object(
            sys,
            "argv",
            ["deepagents", "--acp", "--auto-classifier-model", "openai:gpt-5.5-mini"],
        ),
        patch("deepagents_code.main.parse_args", return_value=args),
        patch("deepagents_code.main._resolve_agent_arg") as resolve_agent,
        pytest.raises(SystemExit) as exc_info,
    ):
        cli_main()

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "--auto-classifier-model requires Auto mode in ACP mode" in err
    resolve_agent.assert_not_called()


async def test_acp_defaults_classifier_after_provider_resolution(tmp_path) -> None:
    """ACP passes the resolved main provider's default into agent construction."""
    classifier_models: list[str | None] = []
    agent_kwargs: list[dict[str, object]] = []
    model_result = SimpleNamespace(
        model=object(),
        provider="openai",
        model_name="gpt-5.6-sol",
        model_retries=3,
        cli_max_retries=None,
        context_limit=None,
        apply_to_runtime_state=MagicMock(),
    )

    class Checkpointer:
        async def setup(self) -> None:
            return None

    @asynccontextmanager
    async def get_checkpointer() -> AsyncIterator[Checkpointer]:
        yield Checkpointer()

    class AgentServer:
        def __init__(self, build_agent, **_kwargs: object) -> None:
            self.build_agent = build_agent

        def _session_config(self, session_id: str) -> dict[str, dict[str, str]]:
            return {"configurable": {"thread_id": session_id}}

        async def aclose(self) -> None:
            return None

        async def close_client_connections(self) -> None:
            return None

    from langchain_core.tools import tool

    from deepagents_code.acp import ClientMcp
    from deepagents_code.thread_ownership import held_lease

    @tool
    def t3_write(text: str) -> str:
        """A client MCP tool that changes something."""
        return text

    async def run_agent(server: AgentServer) -> None:
        server.build_agent(
            AgentSessionContext(cwd=str(tmp_path), mode="auto"),
            ClientMcp(tools=[t3_write]),
        )
        server._session_config("acp-retained")
        assert held_lease("acp-retained") is not None
        await asyncio.sleep(0)

    def create_cli_agent(**kwargs: object) -> tuple[object, object]:
        agent_kwargs.append(kwargs)
        classifier_model = kwargs["auto_classifier_model"]
        assert isinstance(classifier_model, str) or classifier_model is None
        classifier_models.append(classifier_model)
        return object(), object()

    with (
        patch("deepagents_code.config.create_model", return_value=model_result),
        patch("deepagents_code.config.is_memory_auto_save_enabled", return_value=True),
        patch("deepagents_code.config.credentials") as credentials,
        patch("deepagents_code.agent.create_cli_agent", side_effect=create_cli_agent),
        patch("deepagents_code.agent.load_async_subagents", return_value=None),
        patch("deepagents_code.model_config.get_available_models", return_value={}),
        patch("deepagents_code.model_config.save_recent_model"),
        patch("deepagents_code.model_config.touch_recent_model"),
        patch(
            "deepagents_code.mcp_tools.resolve_and_load_mcp_tools",
            new=AsyncMock(return_value=([], None, None)),
        ),
        patch("deepagents_code.sessions.get_checkpointer", new=get_checkpointer),
        patch(
            "deepagents_code.sessions.get_db_path",
            return_value=tmp_path / "sessions.db",
        ),
        patch("deepagents_code.acp.DcodeAgentServer", new=AgentServer),
    ):
        credentials.has_tavily = False
        exit_code = await _run_acp_cli_async(
            "agent",
            run_acp_agent=run_agent,
            model_name="openai:gpt-5.6-sol",
            no_mcp=True,
            auto=True,
        )

    assert exit_code == 0
    assert held_lease("acp-retained", db_path=tmp_path / "sessions.db") is None
    assert classifier_models == ["openai:gpt-5.6-luna"]
    # The client's MCP tools must also be listed as MCP tools, or they skip approval.
    [kwargs] = agent_kwargs
    tools = kwargs["tools"]
    assert isinstance(tools, list)
    assert t3_write in tools
    assert kwargs["mcp_tools"] == [t3_write]


async def test_acp_closes_open_sessions_before_the_checkpointer(tmp_path) -> None:
    """Sessions a client never closed stop before their checkpointer closes."""
    events: list[str] = []

    class Checkpointer:
        async def setup(self) -> None:
            return None

    @asynccontextmanager
    async def get_checkpointer() -> AsyncIterator[Checkpointer]:
        try:
            yield Checkpointer()
        finally:
            events.append("checkpointer closed")

    class AgentServer:
        def __init__(self, build_agent, **_kwargs: object) -> None:
            self.build_agent = build_agent

        async def aclose(self) -> None:
            events.append("sessions closed")

        async def close_client_connections(self) -> None:
            return None

    model_result = SimpleNamespace(
        model=object(),
        provider="openai",
        model_name="gpt-5.6-sol",
        model_retries=3,
        cli_max_retries=None,
        context_limit=None,
        apply_to_runtime_state=MagicMock(),
    )
    with (
        patch("deepagents_code.config.create_model", return_value=model_result),
        patch("deepagents_code.config.credentials") as credentials,
        patch("deepagents_code.model_config.get_available_models", return_value={}),
        patch("deepagents_code.sessions.get_checkpointer", new=get_checkpointer),
        patch(
            "deepagents_code.sessions.get_db_path",
            return_value=tmp_path / "sessions.db",
        ),
        patch("deepagents_code.acp.DcodeAgentServer", new=AgentServer),
    ):
        credentials.has_tavily = False
        exit_code = await _run_acp_cli_async(
            "agent",
            run_acp_agent=AsyncMock(),
            model_name="openai:gpt-5.6-sol",
            no_mcp=True,
        )

    assert exit_code == 0
    assert events == ["sessions closed", "checkpointer closed"]


async def test_acp_sessions_use_fenced_persistence(tmp_path, monkeypatch) -> None:
    from deepagents_acp.server import AgentServerACP
    from langgraph.graph import END, START, StateGraph
    from pydantic import BaseModel

    from deepagents_code.main import _owned_acp_server_class
    from deepagents_code.sessions import get_checkpointer
    from deepagents_code.thread_ownership import ThreadOwnershipError, try_acquire

    monkeypatch.setattr(
        "deepagents_code.sessions.get_db_path", lambda: tmp_path / "sessions.db"
    )
    first_leases = {}
    second_leases = {}

    class State(BaseModel):
        messages: list[str] = []

    async with get_checkpointer() as saver:
        graph = StateGraph(State)
        graph.add_node("echo", lambda state: state)
        graph.add_edge(START, "echo")
        graph.add_edge("echo", END)
        agent = graph.compile(checkpointer=saver)
        first = _owned_acp_server_class(AgentServerACP, first_leases)(
            agent, load_sessions=True
        )
        second = _owned_acp_server_class(AgentServerACP, second_leases)(
            agent, load_sessions=True
        )
        try:
            created = await first.new_session(cwd=str(tmp_path))
            thread_id = created.session_id
            assert try_acquire(thread_id) is None
            with pytest.raises(ThreadOwnershipError, match="open elsewhere"):
                await second.load_session(cwd=str(tmp_path), session_id=thread_id)
            old_config = first._session_config(thread_id)
            first._forget_session(thread_id)
            monkeypatch.setattr(second, "_replay_session", AsyncMock())
            await second.load_session(cwd=str(tmp_path), session_id=thread_id)
            assert try_acquire(thread_id) is None
            await agent.aupdate_state(
                second._session_config(thread_id), {}, as_node="__start__"
            )
            with pytest.raises(ThreadOwnershipError, match="ownership changed"):
                await agent.aupdate_state(old_config, {}, as_node="__start__")
        finally:
            for lease in (*first_leases.values(), *second_leases.values()):
                lease.release()


def test_acp_flag_before_auth_login_runs_login_not_acp_server() -> None:
    """ACP clients append `auth login <provider>` after their `--acp` launch args."""
    dispatched: list[argparse.Namespace] = []

    def run_auth(args: argparse.Namespace) -> int:
        dispatched.append(args)
        return 0

    with (
        patch.object(sys, "argv", ["dcode", "--acp", "auth", "login", "anthropic"]),
        patch("deepagents_code.main._install_termination_signal_handlers"),
        patch("deepagents_code.state_migration.migrate_legacy_state"),
        patch("deepagents_code.config._get_credentials"),
        patch("deepagents_code.config._is_editable_install", return_value=True),
        patch("deepagents_code.client.commands.auth.run_auth_command", run_auth),
        patch("deepagents_code.main._run_acp_cli_async") as run_acp,
        pytest.raises(SystemExit) as exc_info,
    ):
        cli_main()

    assert exc_info.value.code == 0
    [args] = dispatched
    assert (args.command, args.auth_command, args.provider) == (
        "auth",
        "login",
        "anthropic",
    )
    run_acp.assert_not_called()


def _dcode_server(*, no_mcp: bool = False, **options: object) -> DcodeAgentServer:
    """A dcode ACP server with no launch model, for testing its hooks."""
    from langgraph.store.memory import InMemoryStore

    from deepagents_code.acp import AcpLaunch, DcodeAgentServer

    launch = AcpLaunch(
        model_name=None,
        model_params=None,
        profile_override=None,
        adopt_launch_model=MagicMock(),
        launch_model=lambda: None,
        no_mcp=no_mcp,
    )
    return DcodeAgentServer(
        MagicMock(), launch=launch, store=InMemoryStore(), **options
    )


async def test_acp_session_list_reads_metadata_without_scanning_checkpoints(
    tmp_path, monkeypatch
) -> None:
    """Only threads whose latest checkpoint an ACP session wrote are listed."""
    from langgraph.checkpoint.base import CheckpointMetadata, empty_checkpoint
    from langgraph.checkpoint.base.id import uuid6
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db = tmp_path / "sessions.db"
    monkeypatch.setattr("deepagents_code.sessions.get_db_path", lambda: db)
    acp = {"acp_session": True, "acp_title": "Fix the loader"}
    writes = [
        ("old", {**acp, "cwd": "/repo"}),
        ("elsewhere", {**acp, "cwd": "/other"}),
        ("tui", {"cwd": "/repo"}),
        ("continued-in-tui", {**acp, "cwd": "/repo"}),
        ("continued-in-tui", {"cwd": "/repo"}),
        ("new", {**acp, "cwd": "/repo", "acp_title": ""}),
    ]
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        for thread_id, metadata in writes:
            checkpoint = empty_checkpoint()
            checkpoint["id"] = str(uuid6())
            config: RunnableConfig = {
                "configurable": {"thread_id": thread_id, "checkpoint_ns": ""}
            }
            await saver.aput(
                config, checkpoint, cast("CheckpointMetadata", metadata), {}
            )

    checkpointer = MagicMock()
    server = _dcode_server(load_sessions=True, checkpointer=checkpointer)
    here = (await server.list_sessions(cwd="/repo")).sessions
    everywhere = (await server.list_sessions()).sessions

    assert [(info.session_id, info.title) for info in here] == [
        ("new", None),
        ("old", "Fix the loader"),
    ]
    assert all(info.updated_at for info in here)
    assert [info.session_id for info in everywhere] == ["new", "elsewhere", "old"]
    checkpointer.alist.assert_not_called()


async def test_acp_check_ready_validates_the_session_model() -> None:
    """A loaded session's model needs its own key, even if the launch model has one."""
    from acp.exceptions import RequestError

    from deepagents_code.model_readiness import MissingProviderKey

    missing = MissingProviderKey(model_spec="openai:gpt", provider="openai")
    with (
        patch(
            "deepagents_code.model_readiness.readiness_problem",
            side_effect=lambda model_override: (
                missing if model_override == "openai:gpt" else None
            ),
        ),
        pytest.raises(RequestError) as excinfo,
    ):
        await _dcode_server().check_ready(
            AgentSessionContext(cwd="/tmp", mode="manual", model="openai:gpt")
        )

    assert excinfo.value.code == -32000


async def test_acp_skill_command_pins_the_skill() -> None:
    """`/name args` sends dcode's skill invocation and pins the skill's instructions."""
    graph_input = await _dcode_server().command_input(
        AgentSessionContext(cwd="/tmp", mode="manual"), "Review", "the diff"
    )

    assert graph_input is not None
    assert graph_input["pinned_skills"] == ["review"]
    [message] = graph_input["messages"]
    assert message["additional_kwargs"]["__skill"]["name"] == "review"
    assert "the diff" in message["content"]


def test_acp_shows_mcp_tool_calls_by_server_and_tool_name() -> None:
    """An MCP tool call names its server and tool; other tools are left alone."""
    from langchain_core.tools import tool

    from deepagents_code.acp import SessionBuild
    from deepagents_code.acp_host import mcp_tool_displays
    from deepagents_code.mcp_tools import _MCP_ORIGINAL_TOOL_NAME_KEY, _mcp_tool_name

    @tool(_mcp_tool_name("plugin:docs", "search-docs"))
    def search(query: str) -> str:
        """Search the docs."""
        return query

    search.metadata = {
        "_deepagents_code_mcp_server": "plugin:docs",
        _MCP_ORIGINAL_TOOL_NAME_KEY: "search-docs",
    }
    server = _dcode_server()
    server._builds["session"] = SessionBuild(
        graph=MagicMock(),
        context_limit=None,
        model_params=None,
        tool_displays=mcp_tool_displays([search]),
    )
    context = AgentSessionContext(cwd="/tmp", mode="auto", session_id="session")

    shown = server.tool_call_display(context, name=search.name, args={})

    assert search.name != "search-docs"
    assert shown is not None
    assert shown.title == "search-docs (plugin:docs)"
    assert shown.meta == {"serverId": "plugin:docs", "toolName": "search-docs"}
    assert server.tool_call_display(context, name="read_file", args={}) is None


def test_acp_no_mcp_advertises_no_client_mcp_transports() -> None:
    """`--no-mcp` covers the servers a client supplies too."""
    disabled = _dcode_server(no_mcp=True).mcp_capabilities()
    enabled = _dcode_server().mcp_capabilities()

    assert not disabled.http
    assert not disabled.sse
    assert enabled.http
    assert enabled.sse


async def test_concurrent_client_mcp_connects_keep_one_set() -> None:
    """Two builds connecting at once share one set; close releases it."""
    from deepagents_code.acp import ClientMcp

    cleanups: list[AsyncMock] = []

    async def load(_context: AgentSessionContext, **_options: object) -> ClientMcp:
        manager = MagicMock(cleanup=AsyncMock())
        cleanups.append(manager.cleanup)
        await asyncio.sleep(0)
        return ClientMcp(manager=manager)

    server = _dcode_server()
    with (
        patch("deepagents_code.acp._load_client_mcp", new=load),
        patch.object(server, "check_ready", new=AsyncMock()),
    ):
        session = await server.new_session(cwd="/tmp", mcp_servers=[])
        context = server._session_context(session.session_id)
        first, second = await asyncio.gather(
            server._connect_client_mcp(context), server._connect_client_mcp(context)
        )
        assert first is second
        assert sum(cleanup.await_count for cleanup in cleanups) == 1

        await server.close_session(session_id=session.session_id)

    assert server._client_mcp == {}
    for cleanup in cleanups:
        cleanup.assert_awaited_once()


async def test_closing_a_session_mid_connect_keeps_nothing_for_it() -> None:
    """A close during a turn's client MCP connect cancels it and caches nothing."""
    from acp.schema import TextContentBlock

    from deepagents_code.acp import ClientMcp

    connecting = asyncio.Event()

    async def load(_context: AgentSessionContext, **_options: object) -> ClientMcp:
        connecting.set()
        await asyncio.Event().wait()
        return ClientMcp()

    server = _dcode_server()
    with (
        patch("deepagents_code.acp._load_client_mcp", new=load),
        patch.object(server, "check_ready", new=AsyncMock()),
    ):
        session = await server.new_session(cwd="/tmp", mcp_servers=[])
        turn = asyncio.create_task(
            server.prompt(
                [TextContentBlock(type="text", text="hi")],
                session_id=session.session_id,
            )
        )
        await connecting.wait()
        await server.close_session(session_id=session.session_id)
        await asyncio.wait({turn})

    assert server._client_mcp == {}
    assert server._builds == {}
