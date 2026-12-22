"""Rolling Markdown check receipts for Planner goal notes."""

from __future__ import annotations

import os
import re
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tools import BaseTool, tool

_LIMIT = 16 * 1024
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_RECEIPT = re.compile(
    r"(?ms)^<!-- planner-receipt:([a-z0-9-]+) -->\n(.*?)^<!-- /planner-receipt -->\n"
)


def _save(path: Path, content: str) -> None:
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def _receipt(check: str, evidence: str, checked_at: str) -> str:
    return (
        f"<!-- planner-receipt:{check} -->\n"
        f"### Check: {check}\n- Last checked: {checked_at}\n\n"
        f"{evidence}\n<!-- /planner-receipt -->\n"
    )


def record_planner_check(directory: Path, goal: str, check: str, evidence: str) -> str:
    """Update a check receipt and archive older receipts when its goal note grows.

    Args:
        directory: Planner Markdown directory.
        goal: Goal filename slug, without the `.md` suffix.
        check: Stable slug for the repeated check.
        evidence: Current observation or outcome in Markdown.

    Returns:
        A concise result for the Planner.

    Raises:
        ValueError: If input cannot be safely recorded as a receipt.
        OSError: If a note or archive is a symlink or cannot be written.
    """
    if not _SLUG.fullmatch(goal) or not _SLUG.fullmatch(check):
        msg = "Goal and check must be lowercase hyphenated slugs."
        raise ValueError(msg)
    evidence = evidence.strip()
    if (
        not evidence
        or "<!-- planner-receipt:" in evidence
        or "<!-- /planner-receipt -->" in evidence
    ):
        msg = "Evidence must be nonempty and cannot contain the receipt delimiter."
        raise ValueError(msg)
    path = directory / f"{goal}.md"
    archive = directory / f"{goal}.receipts.md"
    if path.is_symlink() or archive.is_symlink():
        msg = "Planner notes and receipt archives must not be symlinks."
        raise OSError(msg)
    current = path.read_text(encoding="utf-8") if path.exists() else f"# {goal}\n"
    checked_at = datetime.now(UTC).isoformat(timespec="seconds")
    matches = list(_RECEIPT.finditer(current))
    previous = next((item for item in reversed(matches) if item.group(1) == check), None)
    unchanged = previous is not None and previous.group(2).split("\n\n", 1)[-1].rstrip() == evidence
    if unchanged and previous is not None:
        old = previous.group(0)
        updated = re.sub(
            r"(?m)^- Last checked: .*\n", f"- Last checked: {checked_at}\n", old, count=1
        )
        current = current[: previous.start()] + updated + current[previous.end() :]
    else:
        current = current.rstrip() + "\n\n" + _receipt(check, evidence, checked_at)
    archived: list[str] = []
    link = f"[Older check receipts]({archive.name})"
    matches = list(_RECEIPT.finditer(current))
    latest = {item.group(1): item for item in matches}
    can_archive = any(latest[item.group(1)] is not item for item in matches)
    if len(current.encode("utf-8")) > _LIMIT and can_archive and link not in current:
        current = current.rstrip() + f"\n\n{link}\n"
    while len(current.encode("utf-8")) > _LIMIT:
        matches = list(_RECEIPT.finditer(current))
        latest = {item.group(1): item for item in matches}
        old = next((item for item in matches if latest[item.group(1)] is not item), None)
        if old is None:
            break
        archived.append(old.group(0))
        current = current[: old.start()] + current[old.end() :]
    if archived:
        if not archive.exists():
            _save(archive, f"# Archived receipts for {goal}\n\n")
        with archive.open("a", encoding="utf-8") as stream:
            stream.write("\n".join(archived))
            stream.flush()
            os.fsync(stream.fileno())
    _save(path, current)
    status = "Updated last checked" if unchanged else "Recorded check"
    size_note = " Current note exceeds 16 KiB." if len(current.encode("utf-8")) > _LIMIT else ""
    return (
        f"{status} for {goal}/{check} at {checked_at}; "
        f"archived {len(archived)} old receipts.{size_note}"
    )


def planner_check_tool(directory: Path) -> BaseTool:
    """Create the Planner's Markdown receipt tool for one workspace."""

    @tool
    def record_goal_check(goal: str, check: str, evidence: str) -> str:
        """Record a verified check in a goal note; unchanged evidence updates last checked."""
        return record_planner_check(directory, goal, check, evidence)

    return record_goal_check
