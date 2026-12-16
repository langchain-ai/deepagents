"""Scripted adversarial calls prove capabilities and gates, not model refusal."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest
import yaml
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


@pytest.mark.parametrize("crlf", [False, True])
async def test_upgrade_retires_unchanged_defaults_only(tmp_path: Path, *, crlf: bool) -> None:
    home = tmp_path / "assistant"
    shutil.copytree(Path(__file__).parent / "fixtures" / "legacy_home", home)
    if crlf:
        for path in home.rglob("*.md"):
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    config = TalonConfig("assistant", home)
    fresh = TalonConfig("fresh", tmp_path / "fresh").ensure_home()
    model = ToolModel(responses=[AIMessage(content="Done")])
    for _ in range(2):
        config.ensure_home()
        runtime = DeepAgentRuntime(model=model, assistant_dir=home, env={})
        await runtime.start()
        try:
            for default in fresh.rglob("*.md"):
                assert (home / default.relative_to(fresh)).read_bytes() == default.read_bytes()
            assert not list(config.agents_dir.glob("*/AGENTS.md"))
            assert {agent["name"] for agent in (await _inventory(runtime))["agents"]} == {
                "main",
                "worker",
            }
        finally:
            await runtime.stop()


async def test_upgrade_preserves_concurrent_owner_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "assistant"
    shutil.copytree(Path(__file__).parent / "fixtures" / "legacy_home", home)
    custom = home / "agents/editor/AGENTS.md"
    custom.parent.mkdir()
    custom.write_text("---\ndescription: Editor\nweb: true\n---\nEdit.")
    edits = {
        home / "AGENTS.md",
        home / "agents/internal-research/AGENTS.md",
        home / "skills/configuration-hardening/SKILL.md",
        custom,
    }
    changed = b"---\ndescription: Updated\n---\nOwner instructions."
    read = Path.read_bytes

    def read_during_edit(path: Path) -> bytes:
        original = read(path)
        if path in edits and original != changed:
            path.write_bytes(changed)
        return original

    monkeypatch.setattr(Path, "read_bytes", read_during_edit)
    runtime = DeepAgentRuntime(model=ToolModel(responses=[]), assistant_dir=home, env={})
    await runtime.start()
    try:
        for path in edits:
            assert read(path) == changed
    finally:
        await runtime.stop()


async def test_upgrade_rejects_partial_delimiters_without_rewriting(tmp_path: Path) -> None:
    definition = tmp_path / "agents/editor/AGENTS.md"
    definition.parent.mkdir(parents=True)
    original = b"---\ndescription: Editor\nweb: true\n--- trailing text\nEdit."
    definition.write_bytes(original)
    runtime = DeepAgentRuntime(model=ToolModel(responses=[]), assistant_dir=tmp_path, env={})
    with pytest.raises(ValueError, match="Invalid or duplicate local subagent definition"):
        await runtime.start()
    assert definition.read_bytes() == original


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


def _custom_home(tmp_path: Path, *, web_enabled: bool) -> tuple[Path, Path, Path]:
    config = TalonConfig("assistant", tmp_path)
    config.ensure_home()
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("Keep external-research in this example.")
    path = config.agents_dir / "internal-research" / "AGENTS.md"
    path.parent.mkdir()
    path.write_text("---\ndescription: Custom\ntools: []\nweb: false\n---\nMy instructions")
    public = config.agents_dir / "external-research" / "AGENTS.md"
    public.parent.mkdir()
    persistent = ["current_time", "fetch_url"] if web_enabled else ["current_time"]
    public.write_bytes(
        f"---\r\ndescription: Public\r\ntools: {persistent}\r\nweb: true"
        "\r\nextra: 1\r\n---\r\n\r\nCustom prose.\r\n".encode()
    )
    return instructions, path, public


@pytest.mark.parametrize("web_enabled", [False, True])
@pytest.mark.parametrize("tavily_key", [None, "", "  ", "test-key"])
async def test_web_upgrade_reload_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, web_enabled: bool, tavily_key: str | None
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "unrelated-process-key")
    instructions, path, public = _custom_home(tmp_path, web_enabled=web_enabled)
    model = ToolModel(responses=[AIMessage(content="Done")])
    env = {} if tavily_key is None else {"TAVILY_API_KEY": tavily_key}
    runtime = _runtime(tmp_path, monkeypatch, model, model, include_web_tools=web_enabled, env=env)
    expected = ["fetch_url"] if web_enabled else []
    if web_enabled and tavily_key and tavily_key.strip():
        expected.append("web_search")
    await runtime.start()
    try:
        agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
        assert agents["internal-research"] == []
        assert agents["external-research"] == ["current_time", *expected]
        assert {"fetch_url", "web_search"}.intersection(agents["main"]) == set(expected)
        assert {"read_file", "write_file", "execute"} <= set(agents["main"])
        assert instructions.read_text() == "Keep external-research in this example."
        _, settings, prose = public.read_text().split("---")
        assert yaml.safe_load(settings) == {
            "description": "Public",
            "tools": ["current_time", *expected],
            "extra": 1,
        }
        assert prose == "\n\nCustom prose.\n"
        assert public.read_bytes().endswith(b"---\r\n\r\nCustom prose.\r\n")
        original = path.read_text()
        assert "web:" not in original
        assert original.endswith("My instructions")
        path.write_text(original.replace("tools: []", "tools: [current_time]"))
        assert (await _inventory(runtime))["saved_changes_inactive"]
        await runtime.reload_subagent_configuration()
        agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
        assert agents["internal-research"] == ["current_time"]
        assert agents["external-research"] == ["current_time", *expected]
        assert {"fetch_url", "web_search"}.intersection(agents["main"]) == set(expected)
        active = runtime._graph
        path.write_text(original.replace("tools: []", "tools: null"))
        assert (await runtime._subagent_reload_tool().ainvoke({}))["status"] == "failed"
        assert runtime._graph is active
        assert (await _inventory(runtime))["saved_changes_inactive"]
        runtime._replace_runtime_tools([])
        main = (await _inventory(runtime))["agents"][0]
        assert {"fetch_url", "web_search"}.intersection(main["tools"]) == set(expected)
        path.write_text(original)
        await runtime.reload_subagent_configuration()
        assert not (await _inventory(runtime))["saved_changes_inactive"]
        main = (await _inventory(runtime))["agents"][0]
        assert {"fetch_url", "web_search"}.intersection(main["tools"]) == set(expected)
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
