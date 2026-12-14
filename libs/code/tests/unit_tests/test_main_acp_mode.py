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
    from collections.abc import AsyncIterator, Sequence

    from langchain_core.tools import BaseTool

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
    """ACP resolves the classifier and picker options from provider settings."""
    from deepagents_code import config_manifest, model_config

    expected = [
        "openai:gpt-5.6-sol",
        "openai:gpt-5.6-luna",
        "openai:new",
        "openai_codex:new",
    ]
    recommended = ["openai:new", "openai:blocked", "openai_codex:new", "xai:new"]
    config = model_config.ModelConfig(
        allowed_models=(*expected, "xai:new"), allowed_models_source="config.toml"
    )
    classifier_models: list[str | None] = []
    model_result = SimpleNamespace(
        model=object(),
        provider="openai",
        model_name="gpt-5.6-sol",
        model_retries=3,
        cli_max_retries=None,
        apply_to_runtime_state=MagicMock(),
    )

    class Checkpointer:
        async def setup(self) -> None:
            return None

    @asynccontextmanager
    async def get_checkpointer() -> AsyncIterator[Checkpointer]:
        yield Checkpointer()

    class AgentServer:
        def __init__(self, build_agent, **kwargs: object) -> None:
            self.build_agent = build_agent
            assert kwargs["models"] == [{"value": s, "name": s} for s in expected]

        def _session_config(self, session_id: str) -> dict[str, dict[str, str]]:
            return {"configurable": {"thread_id": session_id}}

    from deepagents_code.thread_ownership import held_lease

    async def run_agent(server: AgentServer) -> None:
        server.build_agent(SimpleNamespace(model=None, cwd=str(tmp_path)))
        server._session_config("acp-retained")
        assert held_lease("acp-retained") is not None
        await asyncio.sleep(0)

    def create_cli_agent(**kwargs: object) -> tuple[object, object]:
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
        patch.object(model_config.ModelConfig, "load", return_value=config),
        patch.object(
            model_config,
            "get_available_models",
            return_value={"openai": ["gpt-5.6-luna"]},
        ),
        patch.object(
            model_config, "RECOMMENDED_MODELS", dict.fromkeys(recommended, "")
        ),
        patch.object(
            config_manifest, "is_provider_package_installed", lambda p: p != "xai"
        ),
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
        patch("deepagents_code.acp.AgentServerACP", new=AgentServer),
    ):
        credentials.has_tavily = False
        exit_code = await _run_acp_cli_async(
            "agent",
            run_acp_agent=run_agent,
            agent_server_cls=AgentServer,
            model_name="openai:gpt-5.6-sol",
            no_mcp=True,
            auto=True,
        )

    assert exit_code == 0
    assert held_lease("acp-retained", db_path=tmp_path / "sessions.db") is None
    assert classifier_models == ["openai:gpt-5.6-luna"]


async def test_acp_gates_mutating_mcp_tools(tmp_path) -> None:
    """ACP forwards loaded MCP tools so mutating ones get an approval gate."""
    from langchain_core.tools import StructuredTool

    from deepagents_code.agent import _add_interrupt_on

    def write_ticket(title: str) -> str:
        return title

    def read_ticket(ticket_id: str) -> str:
        return ticket_id

    mutating = StructuredTool.from_function(write_ticket, description="Write.")
    read_only = StructuredTool.from_function(
        read_ticket, description="Read.", metadata={"readOnlyHint": True}
    )
    model_result = SimpleNamespace(
        model=object(),
        provider="openai",
        model_name="gpt-5.6-sol",
        model_retries=3,
        cli_max_retries=None,
        apply_to_runtime_state=MagicMock(),
    )
    calls: list[dict[str, object]] = []

    class Checkpointer:
        async def setup(self) -> None:
            return None

    @asynccontextmanager
    async def get_checkpointer() -> AsyncIterator[Checkpointer]:
        yield Checkpointer()

    class AgentServer:
        def __init__(self, build_agent, **_kwargs: object) -> None:
            self.build_agent = build_agent

    async def run_agent(server: AgentServer) -> None:
        server.build_agent(SimpleNamespace(model=None, cwd=str(tmp_path)))
        await asyncio.sleep(0)

    def create_cli_agent(**kwargs: object) -> tuple[object, object]:
        calls.append(kwargs)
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
            new=AsyncMock(return_value=([mutating, read_only], None, None)),
        ),
        patch("deepagents_code.sessions.get_checkpointer", new=get_checkpointer),
    ):
        credentials.has_tavily = False
        exit_code = await _run_acp_cli_async(
            "agent",
            run_acp_agent=run_agent,
            agent_server_cls=AgentServer,
            model_name="openai:gpt-5.6-sol",
        )

    assert exit_code == 0
    [kwargs] = calls
    mcp_tools = cast("Sequence[BaseTool]", kwargs.get("mcp_tools") or ())
    assert list(mcp_tools) == [mutating, read_only]
    interrupt_on = _add_interrupt_on(mcp_tools=mcp_tools)
    assert "write_ticket" in interrupt_on
    assert "read_ticket" not in interrupt_on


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
