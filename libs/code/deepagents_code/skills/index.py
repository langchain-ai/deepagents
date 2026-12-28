"""Skill index entries for the system prompt, with each description cut to one line.

The index is sent on every request, so each skill's full description costs
tokens whether or not the skill is used. Descriptions often run to several
hundred characters of trigger phrases. The index keeps the lead sentence, which
says what the skill is for, and the sentence that says when to use it, which the
model relies on to pick the skill. The full description stays in `SKILL.md`,
which the agent reads before using the skill.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DESCRIPTION_CHARS: Final = 160
"""Room for a description's lead sentence and the head of its trigger sentence."""

_TRIGGER_CHARS: Final = 60
"""Room a trigger sentence after the lead keeps, cut if it is longer."""

_SENTENCE_END: Final = re.compile(
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bvs\.)(?<!\bcf\.)(?<=[.!?])\s+(?![a-z])"
)
"""A sentence ends at `.`, `!` or `?` before a space and a non-lowercase letter."""

_TRIGGER: Final = re.compile(
    r"(?:Use|Load|Invoke|Read|Trigger)s?\b[^.]*?\b(?:when(?:ever)?|for|before|after|if|on)\b"
    r"|(?:When|Whenever|Only|Not for|Do not|Also trigger)\b"
)
"""The start of a sentence that says when to use a skill."""

_CLAUSE_BREAKS: Final = ("; ", " — ", ", ", " (")


def one_line_description(description: str) -> str:
    """Return a skill description cut to one line of at most `DESCRIPTION_CHARS`.

    Keeps the lead sentence and the first "Use when…" sentence after it.
    Sentences between them are kept while they fit. Text that does not fit is
    cut at a clause or word boundary and ends with `…`.

    Args:
        description: The skill's frontmatter description.

    Returns:
        The description on one line, unchanged apart from whitespace when it
            already fits.
    """
    text = " ".join(description.split())
    if len(text) <= DESCRIPTION_CHARS:
        return text
    lead, *rest = _SENTENCE_END.split(text)
    trigger_at = next(
        (i for i, sentence in enumerate(rest) if _TRIGGER.match(sentence)), len(rest)
    )
    trigger = (
        rest[trigger_at] if trigger_at < len(rest) and not _TRIGGER.match(lead) else ""
    )
    room = DESCRIPTION_CHARS - (min(len(trigger), _TRIGGER_CHARS) + 1 if trigger else 0)
    kept = _clip(lead, room)
    for sentence in rest[:trigger_at] if trigger else rest:
        if len(kept) + 1 + len(sentence) > room or kept.endswith("…"):
            break
        kept = f"{kept} {sentence}"
    if trigger:
        kept = f"{kept} {_clip(trigger, DESCRIPTION_CHARS - len(kept) - 1)}"
    return kept


def _clip(text: str, limit: int) -> str:
    """Return `text`, or cut it at a clause or word to fit `limit` chars with `…`."""
    if len(text) <= limit:
        return text
    head = text[: limit - 1]
    cut = max(head.rfind(mark) for mark in _CLAUSE_BREAKS)
    if cut < limit // 2:
        cut = head.rfind(" ")
    if cut <= 0:
        cut = len(head)
    return f"{head[:cut].rstrip(',;:')}…"


def format_skill_index(skills: Sequence[Mapping[str, object]]) -> str:
    """Return the system prompt's skill list, one entry per skill.

    Args:
        skills: Skill metadata with `name`, `description`, `path`, and
            `allowed_tools`, plus optional `license` and `compatibility`.

    Returns:
        The list entries joined by newlines, or an empty string with no skills.
    """
    lines: list[str] = []
    for skill in skills:
        annotations = [
            f"{label}: {value}"
            for label, value in (
                ("License", skill.get("license")),
                ("Compatibility", skill.get("compatibility")),
            )
            if value
        ]
        suffix = f" ({', '.join(annotations)})" if annotations else ""
        description = one_line_description(str(skill["description"]))
        lines.append(f"- **{skill['name']}**: {description}{suffix}")
        allowed_tools = skill.get("allowed_tools")
        if isinstance(allowed_tools, (list, tuple)) and allowed_tools:
            lines.append(f"  -> Allowed tools: {', '.join(map(str, allowed_tools))}")
        lines.append(f"  -> Read `{skill['path']}` for full instructions")
    return "\n".join(lines)
