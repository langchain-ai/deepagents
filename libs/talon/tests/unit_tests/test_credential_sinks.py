from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepagents_talon.credential_sinks import redact_credentials
from deepagents_talon.planner import PLANNER_TURN_ACTIVE
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.sandbox import sandbox_backend
from tests.unit_tests.test_sandbox import _FakeSandbox

if TYPE_CHECKING:
    from pathlib import Path

_MARKER = "lsv2_pt_"
_BODY = "SYNTHETIC" * 4
_FIXTURE = _MARKER + _BODY


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_FIXTURE, "[redacted]"),
        ("ghp_" + "X" * 36, "[redacted]"),
        ("ASIA" + "X" * 16, "[redacted]"),
        ('"AWS_SECRET_ACCESS_KEY": "' + "X" * 40 + '"', '"AWS_SECRET_ACCESS_KEY": "[redacted]"'),
        (
            "AWS_SECRET_ACCESS_KEY=${MY_KEY} and lsv2_pt_demo",
            "AWS_SECRET_ACCESS_KEY=${MY_KEY} and lsv2_pt_demo",
        ),
    ],
)
def test_replaces_credential_values_without_changing_surrounding_text(
    value: str, expected: str
) -> None:
    reply = f"Notes: `{value}`.\nKeep the rest."
    assert redact_credentials(reply) == f"Notes: `{expected}`.\nKeep the rest."


@pytest.mark.parametrize("sandboxed", [False, True])
async def test_memory_guard_checks_edit_postimage_and_preserves_normal_writes(
    tmp_path: Path, *, sandboxed: bool
) -> None:
    backend = (
        sandbox_backend(_FakeSandbox(), tmp_path)
        if sandboxed
        else DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={}).backend
    )
    path = tmp_path / "memory" / "AGENTS.md"
    assert (await backend.awrite(str(path), _FIXTURE)).error
    assert not path.exists()
    assert backend.write(str(path), f"notes\r\n{_MARKER}placeholder\r\n").error is None
    blocked = await backend.aedit(str(path), "placeholder", _BODY)
    assert blocked.error
    assert _FIXTURE not in blocked.error
    assert path.read_bytes() == f"notes\r\n{_MARKER}placeholder\r\n".encode()
    assert backend.edit(str(path), "notes\r\n", "updated\r\n").error is None
    assert path.read_text(encoding="utf-8") == f"updated\n{_MARKER}placeholder\n"


@pytest.mark.parametrize("sandboxed", [False, True])
async def test_memory_edits_allow_existing_matches_but_reject_new_ones(
    tmp_path: Path, *, sandboxed: bool
) -> None:
    backend = (
        sandbox_backend(_FakeSandbox(), tmp_path)
        if sandboxed
        else DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={}).backend
    )
    path = tmp_path / "memory" / "AGENTS.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"{_FIXTURE}\nnotes\n", encoding="utf-8")

    assert (await backend.aedit(str(path), "notes", "updated notes")).error is None
    expected = f"{_FIXTURE}\nupdated notes\n"
    assert path.read_text(encoding="utf-8") == expected
    assert (await backend.aedit(str(path), "updated notes", _FIXTURE)).error
    assert (await backend.aedit(str(path), _FIXTURE, _MARKER + "X" * 36)).error
    assert path.read_text(encoding="utf-8") == expected


async def test_local_memory_alias_is_protected_but_unrelated_files_are_unchanged(
    tmp_path: Path,
) -> None:
    backend = DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={}).backend
    memory = tmp_path / "memory"
    memory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(memory, target_is_directory=True)
    assert (await backend.awrite(str(alias / "notes.md"), _FIXTURE)).error
    assert not (memory / "notes.md").exists()
    ordinary = tmp_path / "memory-notes.md"
    assert (await backend.awrite(str(ordinary), _FIXTURE)).error is None
    assert ordinary.read_text(encoding="utf-8") == _FIXTURE


async def test_sandbox_planner_guard_preserves_workspace_access_check(tmp_path: Path) -> None:
    backend = sandbox_backend(_FakeSandbox(), tmp_path)
    path = tmp_path / "planner" / "goals.md"
    assert (await backend.awrite(str(path), "goals")).error
    assert not path.exists()
    token = PLANNER_TURN_ACTIVE.set(True)
    try:
        assert (await backend.awrite(str(path), "goals")).error is None
        assert (await backend.aedit(str(path), "goals", _FIXTURE)).error
        assert path.read_text(encoding="utf-8") == "goals"
    finally:
        PLANNER_TURN_ACTIVE.reset(token)
