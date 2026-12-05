"""Unit tests for ACP mode behavior in `cli_main`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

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
    closed: list[bool] = []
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
            closed.append(True)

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
    assert closed == [True]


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
            await first.close_session(thread_id)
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


async def test_acp_deletes_sessions_it_owns(tmp_path, monkeypatch) -> None:
    from deepagents_acp.server import AgentServerACP
    from langgraph.graph import END, START, StateGraph
    from pydantic import BaseModel

    from deepagents_code.main import _owned_acp_server_class
    from deepagents_code.sessions import get_checkpointer
    from deepagents_code.thread_ownership import try_acquire

    monkeypatch.setattr(
        "deepagents_code.sessions.get_db_path", lambda: tmp_path / "sessions.db"
    )
    leases = {}

    class State(BaseModel):
        messages: list[str] = []

    async with get_checkpointer() as saver:
        graph = StateGraph(State)
        graph.add_node("echo", lambda state: state)
        graph.add_edge(START, "echo")
        graph.add_edge("echo", END)
        agent = graph.compile(checkpointer=saver)
        server = _owned_acp_server_class(AgentServerACP, leases)(
            agent, load_sessions=True, checkpointer=saver
        )
        created = await server.new_session(cwd=str(tmp_path))
        listed = await server.list_sessions()
        assert [info.session_id for info in listed.sessions] == [created.session_id]

        await server.delete_session(created.session_id)

        assert (await server.list_sessions()).sessions == []
        assert leases == {}
        lease = try_acquire(created.session_id)
        assert lease is not None
        lease.release()


def test_acp_reports_dcode_context_window_and_cost() -> None:
    from deepagents_acp.server import AgentServerACP, AgentSessionContext

    from deepagents_code.main import _owned_acp_server_class

    server = _owned_acp_server_class(
        AgentServerACP, {}, context_limits={"openai:gpt-5.6-sol": 400_000}
    )(MagicMock(), load_sessions=True)

    def context(model: str) -> AgentSessionContext:
        return AgentSessionContext(cwd="/", mode="ask", model=model)

    assert server.context_window(context("openai:gpt-5.6-sol")) == 400_000
    assert server.context_window(context("openai:other")) is None
    assert server.session_cost({"_session_cost_usd": 0.25}) == pytest.approx(0.25)
    assert server.session_cost({"_session_cost_usd": float("nan")}) is None
    assert server.session_cost({}) is None


@pytest.mark.parametrize(
    ("thread_config", "expected_spec", "expected_params"),
    [
        (SimpleNamespace(auto_rename=True, rename_model=""), "openai:main", {"a": 1}),
        (
            SimpleNamespace(auto_rename=True, rename_model="openai:namer"),
            "openai:namer",
            None,
        ),
    ],
)
async def test_acp_titles_sessions_like_the_tui(
    thread_config: SimpleNamespace,
    expected_spec: str,
    expected_params: dict[str, int] | None,
) -> None:
    from deepagents_acp.server import AgentServerACP, AgentSessionContext

    from deepagents_code.main import _owned_acp_server_class

    generate = AsyncMock(return_value="Fix the login bug")
    with (
        patch(
            "deepagents_code.model_config.load_thread_config",
            return_value=thread_config,
        ),
        patch("deepagents_code.thread_titles.generate_thread_name", new=generate),
    ):
        server = _owned_acp_server_class(AgentServerACP, {}, model_params={"a": 1})(
            MagicMock(), load_sessions=True
        )
        context = AgentSessionContext(
            cwd="/", mode="ask", model="openai:main", session_id="s1"
        )
        title = await server.session_title(context, ["msg"])

    assert title == "Fix the login bug"
    generate.assert_awaited_once_with(
        expected_spec, ["msg"], thread_id="s1", model_params=expected_params
    )


async def test_acp_keeps_default_title_without_auto_rename() -> None:
    from deepagents_acp.server import AgentServerACP, AgentSessionContext
    from langchain_core.messages import HumanMessage

    from deepagents_code.main import _owned_acp_server_class

    generate = AsyncMock()
    with (
        patch(
            "deepagents_code.model_config.load_thread_config",
            return_value=SimpleNamespace(auto_rename=False, rename_model=""),
        ),
        patch("deepagents_code.thread_titles.generate_thread_name", new=generate),
    ):
        server = _owned_acp_server_class(AgentServerACP, {})(
            MagicMock(), load_sessions=True
        )
        context = AgentSessionContext(cwd="/", mode="ask", model="openai:main")
        title = await server.session_title(context, [HumanMessage("fix the bug")])

    assert title == "fix the bug"
    generate.assert_not_awaited()


async def test_acp_falls_back_to_default_title_when_generation_fails() -> None:
    from deepagents_acp.server import AgentServerACP, AgentSessionContext
    from langchain_core.messages import HumanMessage

    from deepagents_code.main import _owned_acp_server_class

    with (
        patch(
            "deepagents_code.model_config.load_thread_config",
            return_value=SimpleNamespace(auto_rename=True, rename_model=""),
        ),
        patch(
            "deepagents_code.thread_titles.generate_thread_name",
            new=AsyncMock(side_effect=TimeoutError),
        ),
    ):
        server = _owned_acp_server_class(AgentServerACP, {})(
            MagicMock(), load_sessions=True
        )
        context = AgentSessionContext(cwd="/", mode="ask", model="openai:main")
        title = await server.session_title(context, [HumanMessage("fix the bug")])

    assert title == "fix the bug"
