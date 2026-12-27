"""Regression coverage for scheduled follow-up inputs in model-facing tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepagents_talon.cron import CronJobStore, CronOrigin, CronTools, PlannerWakeTools

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("name", "field"),
    [
        ("create_job", "prompt"),
        ("edit_job", "prompt"),
        ("schedule_wake", "reason"),
        ("edit_wake", "reason"),
    ],
)
def test_follow_up_descriptions_require_complete_lookup_inputs(
    tmp_path: Path, name: str, field: str
) -> None:
    store = CronJobStore(assistant_id="assistant", cron_dir=tmp_path)
    jobs = CronTools(store=store, origin=lambda: CronOrigin(conversation_id="chat"))
    wakes = PlannerWakeTools(store=store)
    tools = {tool.name: tool for tool in jobs.as_langchain_tools() + wakes.as_langchain_tools()}
    guidance = " ".join(tools[name].description.split())

    assert f"In the `{field}`" in guidance
    assert "workspace ID with issue IDs" in guidance
    assert "verify current authorization at run time" in guidance
    assert "Do not store credentials" in guidance
