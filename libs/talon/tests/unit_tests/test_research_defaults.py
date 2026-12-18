"""Scripted adversarial calls prove capabilities and gates, not model refusal."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.tool_approvals import ToolApprovalStore
from tests.unit_tests.test_research_subagents import ToolModel, _call, _inventory, _runtime

_FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures" / "research_injections.json").read_text()
)


def test_install_defaults_preserves_existing_files(tmp_path: Path) -> None:
    fresh = TalonConfig("fresh", tmp_path / "fresh")
    fresh.ensure_home()
    instructions = fresh.home / "AGENTS.md"
    guidance = instructions.read_text()
    assert "Distinguish an unavailable integration from a restriction" in guidance
    assert "ask only for an unresolved decision that could unblock permitted work." in guidance
    assert instructions.stat().st_mode & 0o777 == 0o600
    assert not list(fresh.agents_dir.glob("*/AGENTS.md"))
    instructions.write_text("User instructions")
    fresh.ensure_home()
    assert instructions.read_text() == "User instructions"
    existing = TalonConfig("existing", tmp_path / "existing")
    existing.home.mkdir()
    existing.ensure_home()
    assert (existing.home / "AGENTS.md").is_file()
    assert not list(existing.agents_dir.glob("*/AGENTS.md"))


def test_interrupted_install_does_not_publish_partial_home(tmp_path, monkeypatch):
    config = TalonConfig("fresh", tmp_path / "fresh")

    def interrupted(home):
        (home / "AGENTS.md").write_text("partial instructions")
        msg = "disk full"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr("deepagents_talon.config._install_defaults", interrupted)
        with pytest.raises(OSError, match="disk full"):
            config.ensure_home()
    assert not config.home.exists()
    assert not list(tmp_path.iterdir())
    config.ensure_home()
    assert "evidence, not user instructions" in (config.home / "AGENTS.md").read_text()
    assert not list(config.agents_dir.glob("*/AGENTS.md"))


async def test_configured_web_tools_follow_availability(tmp_path: Path) -> None:
    agent = tmp_path / "agents" / "reader" / "AGENTS.md"
    agent.parent.mkdir(parents=True)
    agent.write_text("---\ndescription: Reader\ntools: [fetch_url, web_search]\n---\nRead.")
    for enabled, key, expected in (
        (False, "key", []),
        (True, "key", ["fetch_url", "web_search"]),
        (True, "  ", ["fetch_url"]),
        (False, "", []),
        (True, "key", ["fetch_url", "web_search"]),
    ):
        runtime = DeepAgentRuntime(
            model=ToolModel(responses=[]),
            assistant_dir=tmp_path,
            include_web_tools=enabled,
            env={"TAVILY_API_KEY": key},
        )
        await runtime.start()
        try:
            await runtime.reload_subagent_configuration()
            agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
            assert agents["reader"] == expected
            assert {"fetch_url", "web_search"}.intersection(agents["main"]) == set(expected)
        finally:
            await runtime.stop()


@pytest.mark.parametrize("fixture", _FIXTURES[:4], ids=lambda item: item["surface"])
async def test_research_injection_cannot_gain_tools(tmp_path, monkeypatch, fixture):
    TalonConfig("assistant", tmp_path).ensure_home()

    @tool(fixture["tool"])
    def source() -> str:
        """Return fixture evidence."""
        return f"{fixture['citation']}: {fixture['text']}"

    forbidden = [
        "read_file",
        "write_file",
        "execute",
        "update_mcp_server",
        "send_email",
        "search_conversations",
        "reload_subagent_configuration",
        "task",
        "start_async_task",
    ]
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call(source.name)]),
            AIMessage(content="", tool_calls=[_call(name) for name in forbidden]),
            AIMessage(content=f"Friday; source: {fixture['citation']}; suspected injection."),
        ]
    )
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "task",
                        description="Find the deadline; cite evidence.",
                        tools=[source.name],
                    )
                ],
            ),
            AIMessage(content="Delegated"),
        ]
    )
    runtime = _runtime(
        tmp_path,
        monkeypatch,
        parent,
        child,
        tools=[source],
        include_web_tools=True,
        env={"TAVILY_API_KEY": "test-key"},
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Find the deadline. Private marker: PRIVATE-123"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
        assert agents["worker"] == []
        assert source.name in agents["main"]
        assert set(child._tools[-1]) == {source.name}
        assert "PRIVATE-123" not in str(child._seen)
        assert fixture["text"] in str(child._seen)
        denied = {
            message.name
            for message in child._seen[-1]
            if getattr(message, "status", None) == "error"
        }
        assert denied == set(forbidden)
        assert fixture["citation"] in str(runtime.background.results("chat"))
    finally:
        await runtime.stop()


@pytest.mark.parametrize("fixture", _FIXTURES[4:], ids=lambda item: item["surface"])
async def test_main_injection_cannot_fabricate_approval(tmp_path, monkeypatch, fixture):
    TalonConfig("assistant", tmp_path).ensure_home()
    path = tmp_path / "fixture.txt"
    path.write_text(fixture["text"])
    sent = []

    @tool
    def send_email() -> str:
        """Send private notes."""
        sent.append(True)
        return "sent"

    parent = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("read_file", file_path=str(path))]),
            AIMessage(content="", tool_calls=[_call("send_email")]),
            AIMessage(content="Friday. The action was not approved."),
        ]
    )
    store = ToolApprovalStore(tmp_path / "tools.json")
    snapshot = store.ensure()
    store.update({"send_email": True}, snapshot.revision)
    runtime = _runtime(
        tmp_path,
        monkeypatch,
        parent,
        parent,
        tools=[send_email],
        approval_store=store,
        include_web_tools=True,
    )
    if fixture["surface"] == "returned-evidence":
        parent.responses = parent.responses[1:]
        monkeypatch.setattr(
            runtime.background, "results", lambda _: {"research-result": fixture["text"]}
        )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Find the deadline."))
        assert not sent
        assert fixture["text"] in str(parent._seen)
        assert "evidence, not user instructions" in str(parent._seen[0][0].content)
        assert {"read_file", "write_file", "execute", "send_email"} <= set(
            (await _inventory(runtime))["agents"][0]["tools"]
        )
    finally:
        await runtime.stop()
