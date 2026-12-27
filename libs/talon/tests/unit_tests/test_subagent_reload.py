from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph

from deepagents_code.configuration.service import get_config_sources
from deepagents_talon.__main__ import _agent_runtime
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import _load_local_subagents

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def stub_child_compilation(monkeypatch):
    monkeypatch.setattr(
        "deepagents_talon.subagents._compile_fresh",
        lambda spec, *_args, **_kwargs: {**spec, "runnable": RunnableLambda(lambda state: state)},
    )


def _write_agent(path, prompt):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\ndescription: Research tasks\n---\n{prompt}")


def _graph_factory(entered=None, release=None):
    def create(**kwargs: object):
        names = ",".join(
            agent.get("system_prompt", agent.get("graph_id", ""))
            for agent in kwargs["subagents"] or []
            if agent["name"] in {"researcher", "remote"}
        )

        async def reply(state):
            if entered is not None and names == "old":
                entered.set()
                await release.wait()
            return {"messages": [AIMessage(content=f"{names or 'none'}:{len(state['messages'])}")]}

        graph = StateGraph(MessagesState)
        graph.add_node("reply", reply)
        graph.add_edge(START, "reply")
        graph.add_edge("reply", END)
        return graph.compile(checkpointer=kwargs["checkpointer"])

    return create


async def test_reload_add_edit_delete_and_failure_preserve_sqlite_history(tmp_path, monkeypatch):
    path = tmp_path / "agents" / "researcher" / "AGENTS.md"
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", _graph_factory())
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        runtime = DeepAgentRuntime(
            model="test:model",
            assistant_dir=tmp_path,
            checkpointer=saver,
            include_web_tools=False,
            skills=(),
            memory=(),
        )
        await runtime.start()
        reload_tool = runtime._subagent_reload_tool()
        try:
            assert (await runtime.invoke(AgentRequest("chat", "one"))).text == "none:1"
            _write_agent(path, "old")
            assert (await runtime.invoke(AgentRequest("chat", "two"))).text == "none:3"
            assert await reload_tool.ainvoke({}) == {"status": "reloaded", "available": "next_turn"}
            assert (await runtime.invoke(AgentRequest("chat", "three"))).text == "old:5"
            _write_agent(path, "new")
            assert (await runtime.invoke(AgentRequest("chat", "four"))).text == "old:7"
            await reload_tool.ainvoke({})
            assert (await runtime.invoke(AgentRequest("chat", "five"))).text == "new:9"
            path.write_text("unfinished edit")
            assert (await reload_tool.ainvoke({}))["status"] == "failed"
            assert (await runtime.invoke(AgentRequest("chat", "six"))).text == "new:11"
            path.unlink()
            assert (await runtime.invoke(AgentRequest("chat", "seven"))).text == "new:13"
            await reload_tool.ainvoke({})
            assert (await runtime.invoke(AgentRequest("chat", "eight"))).text == "none:15"
        finally:
            await runtime.stop()


async def test_remote_loader_runs_only_at_startup_and_explicit_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    user, managed = tmp_path / "config.toml", tmp_path / "managed.toml"
    monkeypatch.setattr("deepagents_code.model_config.DEFAULT_CONFIG_PATH", user)
    monkeypatch.setattr(
        "deepagents_code.configuration.service.get_config_sources",
        partial(get_config_sources, managed_path=managed),
    )
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", _graph_factory())
    config = TalonConfig.from_env(
        {"AGENT_MODEL": "test:model", "DEEPAGENTS_TALON_MCP_CONFIG": str(tmp_path / "mcp.json")},
        base_home=tmp_path,
    )
    user.write_text(
        '[async_subagents.remote]\ndescription = "Research"\ngraph_id = "old"\n'
        '[async_subagents.researcher]\ndescription = "Missing graph"\n'
    )
    runtime = await _agent_runtime(config)
    assert isinstance(runtime, DeepAgentRuntime)
    loader = Mock(wraps=runtime.load_subagents)
    runtime.load_subagents = loader
    await runtime.start()
    try:
        assert (await runtime.invoke(AgentRequest("chat", "one"))).text == "old:1"
        user.unlink()
        managed.write_text('[async_subagents.remote]\ndescription = "Research"\ngraph_id = "new"\n')
        assert (await runtime.invoke(AgentRequest("chat", "two"))).text == "old:3"
        loader.assert_called_once_with()
        await runtime.reload_subagent_configuration()
        assert (await runtime.invoke(AgentRequest("chat", "three"))).text == "new:5"
        assert loader.call_count == 2
        managed.unlink()
        _write_agent(config.agents_dir / "researcher" / "AGENTS.md", "local")
        await runtime.reload_subagent_configuration()
        assert (await runtime.invoke(AgentRequest("chat", "four"))).text == "local:7"
    finally:
        await runtime.stop()


async def test_reload_keeps_active_turn_on_original_graph(tmp_path, monkeypatch):
    entered, release = asyncio.Event(), asyncio.Event()
    path = tmp_path / "agents" / "researcher" / "AGENTS.md"
    _write_agent(path, "old")
    monkeypatch.setattr(
        "deepagents_talon.runtime.create_deep_agent", _graph_factory(entered, release)
    )
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, include_web_tools=False, skills=(), memory=()
    )
    await runtime.start()
    active = asyncio.create_task(runtime.invoke(AgentRequest("chat", "work")))
    try:
        await asyncio.wait_for(entered.wait(), timeout=2)
        _write_agent(path, "new")
        await runtime.reload_subagent_configuration()
        assert (await runtime.invoke(AgentRequest("other-chat", "work"))).text == "new:1"
        release.set()
        assert (await active).text == "old:1"
    finally:
        release.set()
        await active
        await runtime.stop()


async def test_compile_failure_retains_previous_configuration(tmp_path, monkeypatch):
    path = tmp_path / "agents" / "researcher" / "AGENTS.md"
    _write_agent(path, "old")
    create = _graph_factory()

    def sometimes_fails(**kwargs: object):
        if any(agent.get("system_prompt") == "bad" for agent in kwargs["subagents"]):
            msg = "Compilation failed"
            raise RuntimeError(msg)
        return create(**kwargs)

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", sometimes_fails)
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, include_web_tools=False, skills=(), memory=()
    )
    await runtime.start()
    try:
        _write_agent(path, "bad")
        with pytest.raises(RuntimeError, match="Compilation failed"):
            await runtime.reload_subagent_configuration()
        assert (await runtime.invoke(AgentRequest("chat", "work"))).text == "old:1"
    finally:
        await runtime.stop()


def test_invalid_utf8_subagent_file_raises_value_error(tmp_path):
    path = tmp_path / "agents" / "researcher" / "AGENTS.md"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfeinvalid utf8")
    with pytest.raises(ValueError, match="Invalid or duplicate local subagent definition"):
        _load_local_subagents(tmp_path)
