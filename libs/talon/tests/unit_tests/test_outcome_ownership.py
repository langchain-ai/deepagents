"""Check how Main and Planner compose outcome ownership instructions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepagents_talon.planner import OUTCOME_OWNERSHIP_INSTRUCTIONS, planner_system_prompt
from deepagents_talon.runtime import DeepAgentRuntime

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
    assert "Deliver promised results" in main
    assert (
        "When you summarize multi-part output such as plans, check rollups or lists, "
        "state each conclusion only for the sections you actually read, name that scope, "
        "and say which sections were truncated or unchecked."
    ) in main
    assert "Deliver promised results" not in planner
    assert "A wake is not a substitute" in planner
    assert "A wake is not a substitute" not in main
