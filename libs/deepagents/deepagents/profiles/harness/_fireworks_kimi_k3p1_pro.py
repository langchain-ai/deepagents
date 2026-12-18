"""Built-in Kimi K3.1 Pro (Fireworks) harness profile.

Applies the same selective delegation guidance as the GPT-6.1 Sol profile:
the `task` tool and general-purpose subagent descriptions keep routine work
with the parent and reserve subagents for substantial, independent work.
"""

from deepagents.profiles.harness._openai_gpt_6_1_sol import (
    _GENERAL_PURPOSE_DESCRIPTION,
    _TASK_DESCRIPTION,
)
from deepagents.profiles.harness.harness_profiles import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    _register_harness_profile_impl,
)


def register() -> None:
    """Register the built-in Kimi K3.1 Pro harness profile."""
    _register_harness_profile_impl(
        "fireworks:accounts/fireworks/models/kimi-k3p1-pro",
        HarnessProfile(
            tool_description_overrides={"task": _TASK_DESCRIPTION},
            general_purpose_subagent=GeneralPurposeSubagentProfile(description=_GENERAL_PURPOSE_DESCRIPTION),
        ),
    )
