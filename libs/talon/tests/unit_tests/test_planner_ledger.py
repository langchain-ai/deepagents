"""Regression tests for Planner Markdown check receipts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from deepagents_talon import planner_ledger

if TYPE_CHECKING:
    from pathlib import Path


class _Clock(datetime):
    hour = 1

    @classmethod
    def now(cls, tz: timezone | None = None) -> datetime:
        return datetime(2026, 1, 1, cls.hour, tzinfo=tz)


def test_unchanged_check_updates_timestamp_without_duplicate_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planner_ledger, "datetime", _Clock)
    note = tmp_path / "goal.md"
    state = (
        "# Goal\n\n## Current state\nRunning\n\n## Decisions and holds\n"
        "Owner hold: no publication\n\n## Handoffs and blockers\n"
        "Main handoff: H-42; blocked on CI\n\n## Next actions\nRecheck CI\n"
    )
    note.write_text(state, encoding="utf-8")

    planner_ledger.record_planner_check(tmp_path, "goal", "ci", "CI is still pending.")
    _Clock.hour = 2
    result = planner_ledger.record_planner_check(tmp_path, "goal", "ci", "CI is still pending.")

    text = note.read_text(encoding="utf-8")
    assert text.startswith(state)
    assert text.count("### Check: ci") == 1
    assert text.count("CI is still pending.") == 1
    assert "Last checked: 2026-01-01T02:00:00+00:00" in text
    assert "Last checked: 2026-01-01T01:00:00+00:00" not in text
    assert "Updated last checked" in result
    assert not (tmp_path / "goal.receipts.md").exists()


def test_large_note_archives_old_receipts_and_keeps_current_state(tmp_path: Path) -> None:
    note = tmp_path / "goal.md"
    state = (
        "# Goal\n\nCurrent state: active\nDecision: use staging\n"
        "Owner hold: no release\nHandoff ID: H-42\nBlocker: CI\nNext action: inspect CI\n"
    )
    note.write_text(state, encoding="utf-8")
    for index in range(6):
        planner_ledger.record_planner_check(
            tmp_path, "goal", "ci", f"Result {index}: " + str(index) * 4000
        )

    current = note.read_text(encoding="utf-8")
    archive = (tmp_path / "goal.receipts.md").read_text(encoding="utf-8")
    assert len(current.encode("utf-8")) <= 16 * 1024
    assert current.startswith(state)
    assert "Result 5:" in current
    assert "[Older check receipts](goal.receipts.md)" in current
    assert "Result 0:" in archive
    assert "Result 0:" not in current
    for index in range(6):
        assert f"Result {index}:" in current + archive


def test_receipt_tool_rejects_path_traversal_and_preserves_note(tmp_path: Path) -> None:
    note = tmp_path / "goal.md"
    note.write_text("# Goal\n", encoding="utf-8")
    with pytest.raises(ValueError, match="slugs"):
        planner_ledger.record_planner_check(tmp_path, "../goal", "ci", "Done")
    assert note.read_text(encoding="utf-8") == "# Goal\n"
