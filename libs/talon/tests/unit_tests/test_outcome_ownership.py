"""Check how Main and Planner compose outcome ownership instructions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.planner import (
    EXTERNAL_CODING_HANDOFF_INSTRUCTIONS,
    OUTCOME_OWNERSHIP_INSTRUCTIONS,
    planner_system_prompt,
)
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_planner_handoff import _ScriptedChatModel

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("custom", [None, "Custom assistant instructions"])
def test_ownership_survives_custom_prompts_without_crossing_roles(
    tmp_path: Path, custom: str | None
) -> None:
    (tmp_path / "AGENTS.md").write_text("Installed instructions", encoding="utf-8")
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, system_prompt=custom, env={}
    )
    main = runtime._resolve_system_prompt()
    planner = planner_system_prompt(tmp_path / "planner")

    assert main.startswith(custom or "Installed instructions")
    assert (
        main.count(OUTCOME_OWNERSHIP_INSTRUCTIONS)
        == planner.count(OUTCOME_OWNERSHIP_INSTRUCTIONS)
        == 1
    )
    assert (
        main.count(EXTERNAL_CODING_HANDOFF_INSTRUCTIONS)
        == planner.count(EXTERNAL_CODING_HANDOFF_INSTRUCTIONS)
        == 1
    )
    assert "Deliver promised results" in main
    assert "Deliver promised results" not in planner
    assert "A wake is not a substitute" in planner
    assert "A wake is not a substitute" not in main


async def test_planner_runtime_prompt_combines_stall_guardrails_with_shared_memory(
    tmp_path: Path,
) -> None:
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "AGENTS.md").write_text(
        "Route coding to preferred agent first.", encoding="utf-8"
    )
    model = _ScriptedChatModel(responses=[AIMessage(content="ok")])
    runtime = DeepAgentRuntime(
        model=model,
        checkpointer=InMemorySaver(),
        assistant_dir=tmp_path,
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="Check active goals",
                metadata={"trigger": "planner"},
            )
        )
    finally:
        await runtime.stop()

    prompt = model.system_prompts[-1]
    assert "Route coding to preferred agent first." in prompt
    assert OUTCOME_OWNERSHIP_INSTRUCTIONS in prompt
    assert EXTERNAL_CODING_HANDOFF_INSTRUCTIONS in prompt
