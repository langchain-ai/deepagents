"""Check the main prompt includes outcome ownership instructions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepagents_talon.runtime import DeepAgentRuntime

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("custom", [None, "Custom assistant instructions"])
def test_ownership_survives_custom_prompts(tmp_path: Path, custom: str | None) -> None:
    (tmp_path / "AGENTS.md").write_text("Installed instructions", encoding="utf-8")
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, system_prompt=custom, env={}
    )
    main = runtime._resolve_system_prompt()

    assert main.startswith(custom or "Installed instructions")
    assert main.count("Own outcomes, not tasks.") == 1
    assert "Deliver promised results" in main
    assert "/planner" not in main
