"""Startup tip widget shown above the chat input."""

from __future__ import annotations

import random
from typing import Any

from textual.content import Content
from textual.widgets import Static

from deepagents_code._env_vars import (
    DISABLE_MOUSE_CONTROLS,
    HIDE_SPLASH_TIPS,
    is_env_truthy,
)
from deepagents_code.editor import editor_display_name

_TIP_EXTERNAL_EDITOR = "Press ctrl+g to compose prompts in your external editor"
"""Generic editor tip replaced at construction when an editor is configured."""

_TIP_SHIFT_TAB_WITH_YOLO = "Press Shift+Tab to cycle Manual, Auto, and YOLO modes"
"""Tip used when `startup.yolo_switcher` keeps YOLO in the approval cycle."""

_TIP_SHIFT_TAB_WITHOUT_YOLO = "Press Shift+Tab to toggle Manual and Auto modes"
"""Tip used when orgs/users disable YOLO entry via the approval switcher."""

_TIP_RESIZE = "Drag the chat input's top border to resize it"

_TIPS: dict[str, int] = {
    "Use @@ to reference a recent conversation": 2,
    "Use /threads to resume a previous conversation": 2,
    "Ask /btw side questions and follow-ups while the agent keeps working": 2,
    "Use /offload to summarize older messages and free up the context window": 2,
    "Use /context to see context window usage and remaining space": 1,
    "Press Ctrl+R to search and reuse previously submitted prompts": 2,
    "Use /cost to see a breakdown of estimated spend": 1,
    "Use /tools to list the tools available to the agent": 1,
    "Use /remember to save learnings from this conversation": 1,
    _TIP_EXTERNAL_EDITOR: 1,
    "Use /skill:<name> to invoke a skill directly": 1,
    "Use /theme to customize the TUI's colors": 1,
    "Use /skill-creator to build reusable agent skills": 1,
    "Ask for a workflow to fan work out to subagents in parallel": 3,
    _TIP_RESIZE: 1,
    "Use /agents to browse and switch between your available agents": 2,
    _TIP_SHIFT_TAB_WITH_YOLO: 2,
    "Use !! for incognito shell commands that stay out of model context": 1,
    "Deep Agents can explain its own features and look up its docs. Ask it how to use.": 3,  # noqa: E501
}
"""Tips shown above the chat input. One is chosen at random per launch,
weighted by these relative selection weights.

The Shift+Tab tip is varied at pick time via `_active_tips` so disabled-YOLO
installs do not advertise a switcher path that policy has removed.
"""

_HOSTED_TIPS: dict[str, int] = {
    "Use /open to continue this thread in the web or desktop app": 3,
    "Use /local to go back to a session on this machine": 2,
    "Messages sent to this thread from elsewhere show up here too": 2,
    "Use /trace to open this thread in LangSmith": 1,
    "Press Ctrl+R to search and reuse previously submitted prompts": 1,
    "Use /theme to customize the TUI's colors": 1,
    _TIP_RESIZE: 1,
}
"""Tips for a thread a hosting service runs (a Robin thread).

Most of `_TIPS` names a command or mode that only exists in a session on this
machine, so a hosted thread draws from its own list. The resize tip is left
out at pick time for a terminal without mouse controls, as it is from `_TIPS`.
"""

# Fail fast at import if a registry is ever emptied or given a non-positive
# weight: `random.choices` would otherwise raise a cryptic error at widget
# construction. Both are hardcoded constants, so this never fires in
# practice — it just guards future edits.
for _name, _registry in (("_TIPS", _TIPS), ("_HOSTED_TIPS", _HOSTED_TIPS)):
    if not _registry:
        msg = f"{_name} must not be empty"
        raise ValueError(msg)
    if any(weight <= 0 for weight in _registry.values()):
        msg = f"{_name} weights must be positive"
        raise ValueError(msg)


def _active_tips(*, yolo_switcher_enabled: bool | None = None) -> dict[str, int]:
    """Return the weighted tip registry for the current switcher policy.

    Args:
        yolo_switcher_enabled: Override for whether YOLO appears in the
            Shift+Tab cycle. When omitted, resolves `startup.yolo_switcher`.

    Returns:
        Weighted tip map appropriate for the active YOLO switcher setting.
    """
    if yolo_switcher_enabled is None:
        from deepagents_code.config import is_yolo_switcher_enabled

        yolo_switcher_enabled = is_yolo_switcher_enabled()

    tips = dict(_TIPS)
    if is_env_truthy(DISABLE_MOUSE_CONTROLS):
        tips.pop(_TIP_RESIZE)
    editor = editor_display_name()
    if editor is not None:
        weight = tips.pop(_TIP_EXTERNAL_EDITOR)
        tips[f"Press ctrl+g to compose prompts in {editor}"] = weight

    if not yolo_switcher_enabled:
        # Replace the YOLO cycle tip with the Manual/Auto-only wording so the
        # splash never claims Shift+Tab can enter unrestricted mode when policy
        # has removed that entry from the switcher.
        weight = tips.pop(_TIP_SHIFT_TAB_WITH_YOLO, None)
        if weight is not None:
            tips[_TIP_SHIFT_TAB_WITHOUT_YOLO] = weight
    return tips


def _pick_tip(
    *, yolo_switcher_enabled: bool | None = None, hosted: bool = False
) -> str:
    """Pick one startup tip using the configured relative weights.

    Args:
        yolo_switcher_enabled: Optional override forwarded to `_active_tips`.
        hosted: Whether the session is a thread a hosting service runs, which
            has tips of its own.

    Returns:
        Tip text selected from the active tip registry.
    """
    if hosted:
        tips = dict(_HOSTED_TIPS)
        if is_env_truthy(DISABLE_MOUSE_CONTROLS):
            tips.pop(_TIP_RESIZE)
    else:
        tips = _active_tips(yolo_switcher_enabled=yolo_switcher_enabled)
    return random.choices(list(tips.keys()), weights=list(tips.values()), k=1)[0]  # noqa: S311


def show_startup_tip() -> bool:
    """Return whether startup tips should be shown.

    Returns:
        `True` when startup tips are enabled for the current process.
    """
    return not is_env_truthy(HIDE_SPLASH_TIPS)


class StartupTip(Static):
    """One startup tip displayed above the chat input."""

    DEFAULT_CSS = """
    StartupTip {
        height: auto;
        color: $text-muted;
        text-style: dim italic;
        padding: 0 1;
    }
    """

    def __init__(
        self, tip: str | None = None, *, hosted: bool = False, **kwargs: Any
    ) -> None:
        """Initialize the startup tip widget.

        Args:
            tip: Tip text to display. When omitted, one weighted tip is selected.
            hosted: Whether the session is a thread a hosting service runs.
            **kwargs: Additional arguments passed to `Static`.
        """
        self.tip: str = tip if tip is not None else _pick_tip(hosted=hosted)
        # Styling (dim italic, muted color) is owned by DEFAULT_CSS, which
        # applies to the whole widget — no need to restyle the spans here.
        super().__init__(Content.assemble("Tip: ", self.tip), **kwargs)
