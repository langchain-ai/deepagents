"""Unit tests for the one-line skill index."""

from typing import Any

from deepagents.backends.filesystem import FilesystemBackend

from deepagents_code.context_doctor import format_skills_prompt
from deepagents_code.plugins.adapters.skills_middleware import PluginSkillsMiddleware
from deepagents_code.skills.index import (
    DESCRIPTION_CHARS,
    format_skill_index,
    one_line_description,
)

_LONG = (
    "Arrange the tabs and split panes of a workspace in the desktop app from an "
    "agent, in the main area and the right sidebar. It also handles layouts, "
    "sizes, and focus for every pane in the window. Use when the user asks to "
    'split a pane, open a tab, or resize panes, including "split this and run '
    'the tests on the right", "make this pane bigger". Not for driving web pages.'
)


def _skill(description: str, **extra: object) -> Any:  # noqa: ANN401
    return {
        "name": "panes",
        "description": description,
        "path": "/skills/panes/SKILL.md",
        "allowed_tools": [],
        **extra,
    }


def test_short_description_is_unchanged_apart_from_whitespace() -> None:
    assert one_line_description("Does a thing.\n  Use when asked.") == (
        "Does a thing. Use when asked."
    )


def test_long_description_keeps_lead_and_trigger() -> None:
    line = one_line_description(_LONG)
    assert len(line) <= DESCRIPTION_CHARS
    assert line.startswith("Arrange the tabs and split panes")
    assert "Use when the user asks" in line
    # The middle sentence does not fit beside the trigger.
    assert "layouts" not in line
    assert "\n" not in line


def test_description_without_sentences_is_clipped_at_a_word() -> None:
    line = one_line_description("word " * 100)
    assert len(line) <= DESCRIPTION_CHARS
    assert line.endswith("word…")


def test_index_entry_keeps_path_tools_and_annotations() -> None:
    index = format_skill_index([_skill(_LONG, allowed_tools=["Bash"], license="MIT")])
    assert index.splitlines() == [
        f"- **panes**: {one_line_description(_LONG)} (License: MIT)",
        "  -> Allowed tools: Bash",
        "  -> Read `/skills/panes/SKILL.md` for full instructions",
    ]


def test_middleware_and_context_doctor_send_the_same_index() -> None:
    skills = [_skill(_LONG)]
    middleware = PluginSkillsMiddleware(backend=FilesystemBackend(), sources=[])
    listed = middleware.format_skills_list(skills)
    assert listed == format_skill_index(skills)
    assert listed in format_skills_prompt(skills)
    assert _LONG not in format_skills_prompt(skills)
