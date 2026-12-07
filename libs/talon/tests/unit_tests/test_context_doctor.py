"""Read-only context audits and channel command dispatch."""

from __future__ import annotations

import asyncio
import json

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool

from deepagents_code._fake_models import _ToolBindingFakeModel
from deepagents_code.context_doctor import estimate_text_tokens
from deepagents_talon.context_doctor import _usage
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.mcp_middleware import MCP_SKILL_ONLY_METADATA_KEY, MCP_TOOL_METADATA_KEY
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, _config, _wait_for_request
from tests.unit_tests.test_skill_mcp import ToolRecorder, call


@pytest.fixture
async def runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda *_args, **_kwargs: _ToolBindingFakeModel(),
    )
    assistant = tmp_path / "assistant"
    assistant.mkdir()
    (assistant / "AGENTS.md").write_text("private system instructions")
    memory = assistant / "memory.md"
    memory.write_text("private memory content")
    skill = assistant / "skills" / "research" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: research\ndescription: Find evidence.\n---\nprivate skill body")
    agent = DeepAgentRuntime(
        model="test",
        assistant_dir=assistant,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=False),
        memory=[str(memory)],
        include_web_tools=False,
        env={},
    )
    await agent.start()
    try:
        yield agent
    finally:
        await agent.stop()


async def test_fresh_report_reads_configured_sources_without_writing_state(runtime, tmp_path):
    report = await runtime.context_doctor("chat")

    assert "System prompt (configured)" in report
    assert "AGENTS.md memory (1 files)" in report
    assert "Skills index (1 loaded)" in report
    assert "research" in report
    assert "Active tool schemas" in report
    assert "TOTAL injected before conversation" in report
    assert "private" not in report
    assert str(tmp_path) not in report
    assert not (await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})).values


async def test_report_uses_current_thread_checkpoint_and_current_memory(runtime, tmp_path):
    config = {"configurable": {"thread_id": "chat"}}
    await runtime._graph.aupdate_state(
        config,
        {
            "messages": [
                HumanMessage(content="private question"),
                AIMessage(
                    content="private answer",
                    usage_metadata={"input_tokens": 1234, "output_tokens": 3, "total_tokens": 1237},
                ),
            ],
            "memory_contents": {"cached": "cached private memory", "other": "obsolete preference"},
            "skills_metadata": [],
        },
    )
    before = await runtime._graph.aget_state(config)
    report = await runtime.context_doctor("chat")
    (tmp_path / "assistant" / "memory.md").write_text("updated preference " * 1000)
    updated = await runtime.context_doctor("chat")
    after = await runtime._graph.aget_state(config)

    assert await runtime._context_diagnostics._memory(
        {"memory_contents": {"cached": "obsolete preference"}}
    ) == {str(tmp_path / "assistant" / "memory.md"): "updated preference " * 1000}
    assert "AGENTS.md memory (1 files)" in report
    assert updated != report

    assert "1,234" in report
    assert "Skills index (0 loaded)" in report
    assert "private" not in report
    assert before.config == after.config
    assert before.values == after.values
    assert "1,234" not in await runtime.context_doctor("other-chat")


async def test_report_reflects_reloaded_tools(runtime):
    @tool
    def added_tool() -> str:
        """A tool with a large schema description."""
        raise AssertionError

    added_tool.description = "Large tool schema. " * 1000
    before = await runtime.context_doctor("chat")

    async def reload_tools():
        return [added_tool]

    runtime.reload_tools = reload_tools
    await runtime.reload_mcp_configuration()
    after = await runtime.context_doctor("chat")
    assert before != after
    assert "Large tool schema" not in after


async def test_report_counts_model_visible_mcp_schemas(runtime, monkeypatch):
    model = ToolRecorder(
        responses=[
            call("select_mcp_tools", names=["lookup"]),
            *(AIMessage(content=text) for text in ("Selected", "Fresh", "Eager")),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)

    @tool
    def lookup() -> str:
        """Look something up."""
        raise AssertionError

    @tool
    def another_lookup() -> str:
        """Look something else up."""
        raise AssertionError

    @tool
    def skill_lookup() -> str:
        """Look something up through a skill."""
        raise AssertionError

    lookup.metadata = another_lookup.metadata = {MCP_TOOL_METADATA_KEY: True}
    skill_lookup.metadata = {MCP_TOOL_METADATA_KEY: True, MCP_SKILL_ONLY_METADATA_KEY: True}

    async def reload_tools():
        return [lookup, another_lookup, skill_lookup]

    runtime.reload_tools = reload_tools
    await runtime.reload_mcp_configuration()
    deferred = await runtime.context_doctor("chat")
    await runtime.invoke(AgentRequest("chat", "select a tool"))
    config = {"configurable": {"thread_id": "chat"}}
    before = await runtime._graph.aget_state(config)
    selected = await runtime.context_doctor("chat")
    fresh = await runtime.context_doctor("other-chat")
    after = await runtime._graph.aget_state(config)
    assert before.values["talon_mcp_selection"] == ["lookup"]
    assert before.values == after.values
    assert before.config == after.config
    await runtime.invoke(AgentRequest("other-chat", "start a fresh thread"))

    runtime.env["DEEPAGENTS_TALON_DEFER_MCP_TOOLS"] = "0"
    await runtime.reload_mcp_configuration()
    eager = await runtime.context_doctor("chat")
    await runtime.invoke(AgentRequest("chat", "continue with eager loading"))

    assert "active MCP tools: 0, deferred MCP tools: 2" in deferred
    assert "active MCP tools: 1, deferred MCP tools: 1" in selected
    assert "active MCP tools: 0, deferred MCP tools: 2" in fresh
    assert "active MCP tools: 2" in eager
    assert "deferred MCP tools" not in eager
    mcp_names = {"lookup", "another_lookup", "skill_lookup"}
    assert [mcp_names.intersection(binding) for binding in model.schemas] == [
        set(),
        {"lookup"},
        set(),
        {"lookup", "another_lookup"},
    ]

    def estimate(report: str) -> int:
        row = next(line for line in report.splitlines() if line.startswith("Active tool schemas"))
        return int(row.split("~")[1].split()[0].replace(",", ""))

    visible_estimates = [
        estimate_text_tokens(
            "".join(json.dumps(schema, separators=(",", ":")) for schema in binding)
        )
        for binding in model.bindings
    ]
    for report, visible in zip((selected, fresh, eager), visible_estimates[1:], strict=True):
        reported_delta = estimate(report) - estimate(deferred)
        assert abs(reported_delta - (visible - visible_estimates[0])) <= 1


def test_usage_counts_effective_conversation_after_compaction():
    old = HumanMessage(content="old history " * 1000)
    recent = HumanMessage(content="recent")
    summary = HumanMessage(content="summary")
    tokens, provider = _usage(
        {
            "messages": [old, recent],
            "_summarization_event": {"cutoff_index": 1, "summary_message": summary},
        }
    )
    assert tokens == count_tokens_approximately([summary, recent])
    assert provider is None


class DiagnosticAgent(BlockingAgent):
    async def context_doctor(self, conversation_id: str) -> str:
        return f"audit:{conversation_id}"


async def test_command_does_not_interrupt_active_work_and_follows_new_thread(tmp_path):
    agent = DiagnosticAgent()
    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await channel.receive("block")
        await _wait_for_request(agent, "block")
        active = host._tasks["test:chat"]
        await channel.receive("/context-doctor")
        assert channel.sent[-1] == ("chat", "audit:test:chat")
        assert not active.done()
        assert agent.recoveries == []
        assert len(agent.requests) == 1

        await channel.receive("/new")
        await channel.receive("/context-doctor")
        assert channel.sent[-1][1].startswith("audit:test:chat:talon-reset:")
    finally:
        await host.stop()


@pytest.mark.parametrize("failure", [False, True])
async def test_command_handles_unavailable_and_failed_diagnostics(tmp_path, failure):
    class FailingAgent(DiagnosticAgent):
        async def context_doctor(self, _conversation_id: str) -> str:
            msg = "private backend failure"
            raise RuntimeError(msg)

    agent = FailingAgent() if failure else BlockingAgent()
    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await asyncio.wait_for(channel.receive("/context-doctor"), timeout=1)
        assert "private" not in channel.sent[-1][1]
        assert ("Could not" if failure else "unavailable") in channel.sent[-1][1]
        assert agent.requests == []
    finally:
        await host.stop()
