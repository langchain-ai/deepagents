"""Tests for the GPT-6.1 Sol and Kimi K3.1 Pro selective delegation harness profiles."""

import pytest

from deepagents.middleware.subagents import DEFAULT_GENERAL_PURPOSE_DESCRIPTION, TASK_TOOL_DESCRIPTION
from deepagents.profiles.harness.harness_profiles import _get_harness_profile

_SELECTIVE_SPECS = (
    "openai:gpt-6.1-sol",
    "fireworks:accounts/fireworks/models/kimi-k3p1-pro",
)


@pytest.mark.parametrize("spec", _SELECTIVE_SPECS)
def test_profile_replaces_task_and_general_purpose_descriptions(spec: str) -> None:
    profile = _get_harness_profile(spec)
    assert profile is not None
    task = profile.tool_description_overrides["task"]
    assert task != TASK_TOOL_DESCRIPTION
    assert "{available_agents}" in task
    assert profile.general_purpose_subagent is not None
    description = profile.general_purpose_subagent.description
    assert description != DEFAULT_GENERAL_PURPOSE_DESCRIPTION
    assert "Do not delegate reviews" in description


@pytest.mark.parametrize("spec", ["openai:gpt-5.4", "fireworks:accounts/fireworks/models/glm-5p3"])
def test_other_models_keep_default_descriptions(spec: str) -> None:
    profile = _get_harness_profile(spec)
    if profile is None:
        return
    assert "task" not in profile.tool_description_overrides
    gp = profile.general_purpose_subagent
    assert gp is None or gp.description is None
