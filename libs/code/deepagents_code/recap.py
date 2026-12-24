"""Prompt and output limits for on-demand session recaps."""

RECAP_PROMPT = (
    "The user stepped away and is coming back. Recap in under 40 words and 400 "
    "characters, 1-2 plain sentences, no markdown. Lead with the overall goal "
    "and current task, then the one next action. If plans or questions wait for "
    "the user, spend most of the words on naming each one by subject, not "
    "number, and where to read it, as a path from the project root, after the "
    "next action. Give PRs and artifacts as URLs if you have seen the URL. "
    "Skip root-cause narrative, fix internals, secondary to-dos, and em-dash tangents."
)

_MAX_WORDS = 39
_MAX_CHARS = 400


def limit_recap(text: str) -> str:
    """Return a single-line recap within the display budget."""
    recap = " ".join(text.split()[:_MAX_WORDS])
    if len(recap) > _MAX_CHARS:
        boundary = recap.rfind(" ", 0, _MAX_CHARS + 1)
        return recap[: boundary if boundary > 0 else _MAX_CHARS]
    return recap
