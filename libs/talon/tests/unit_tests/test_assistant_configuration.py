"""Assistant defaults and subagent configuration reloads."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from deepagents_talon.config import TalonConfig
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_research_subagents import ToolModel, _inventory, _runtime, _write_agent


def test_retired_skill_is_neither_installed_nor_removed(tmp_path: Path) -> None:
    config = TalonConfig("review", tmp_path / "assistant")
    config.ensure_home()
    instructions = config.home / "AGENTS.md"
    skill = config.home / "skills" / "configuration-hardening" / "SKILL.md"
    assert not skill.exists()
    assert "configuration-hardening" not in instructions.read_text()

    skill.parent.mkdir(exist_ok=True)
    skill.write_text("Operator customization")
    instructions.write_text("Use configuration-hardening.")
    config.ensure_home()
    assert skill.read_text() == "Operator customization"
    assert instructions.read_text() == "Use configuration-hardening."


def test_safety_skill_installed_without_overwriting_customization(tmp_path: Path) -> None:
    config = TalonConfig("safety", tmp_path / "assistant")
    config.ensure_home()
    runtime = DeepAgentRuntime(model="test:parent", assistant_dir=config.home, env={})
    skill = Path(runtime._resolve_skills()[0]) / "safety" / "SKILL.md"
    assert skill.is_file()
    assert skill.stat().st_mode & 0o777 == 0o600
    assert skill.read_text().startswith("---\nname: safety\ndescription:")
    skill.write_text("Operator customization")
    config.ensure_home()
    assert skill.read_text() == "Operator customization"


@pytest.mark.parametrize(
    ("tool", "status", "expected"),
    [("current_time", "reloaded", ["current_time"]), ("unavailable_lookup", "failed", [])],
)
async def test_subagent_reload_and_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, status: str, expected: list[str]
) -> None:
    config = TalonConfig("review", tmp_path / "assistant")
    config.ensure_home()
    model = ToolModel(responses=[AIMessage(content="Done")])
    runtime = _runtime(config.home, monkeypatch, model, model)
    path = _write_agent(config.home)
    original = path.read_text()
    unrelated = _write_agent(config.home, name="editor")
    untouched = unrelated.read_bytes()
    await runtime.start()
    try:
        before = await _inventory(runtime)
        old_inventory = runtime._graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        path.write_text(original.replace("tools: []", f"tools: [{tool}]"))
        assert (await _inventory(runtime))["saved_changes_inactive"]
        result = await runtime._subagent_reload_tool().ainvoke({})
        assert result["status"] == status
        after = await _inventory(runtime)
        agents = {agent["name"]: agent["tools"] for agent in after["latest_agents"]}
        assert agents["researcher"] == expected
        assert after["saved_changes_inactive"] == (status == "failed")
        assert (await old_inventory.ainvoke({}))["current_turn_uses_previous_graph"] == (
            status == "reloaded"
        )
        assert not {"execute", "write_file", "task"} & set(agents["researcher"])
        assert "execute" in agents["main"]
        assert unrelated.read_bytes() == untouched
        graph = runtime._graph
        assert await _inventory(runtime) == after
        assert runtime._graph is graph
        path.write_text(original)
        await runtime.reload_subagent_configuration()
        assert (await _inventory(runtime))["agents"] == before["agents"]
        assert not (await _inventory(runtime))["saved_changes_inactive"]
    finally:
        await runtime.stop()
