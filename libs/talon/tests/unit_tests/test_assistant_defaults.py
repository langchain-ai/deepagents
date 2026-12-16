"""Installation of bundled assistant instructions and skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from deepagents_talon.config import TalonConfig

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("existing", [False, True])
def test_install_defaults_preserves_customizations(tmp_path: Path, *, existing: bool) -> None:
    config = TalonConfig("assistant", tmp_path / "assistant")
    if existing:
        config.home.mkdir()
    config.ensure_home()
    instructions = config.home / "AGENTS.md"
    safety = config.home / "skills" / "safety" / "SKILL.md"
    assert safety.read_text().startswith("---\nname: safety\n")
    for path in (instructions, safety):
        assert path.stat().st_mode & 0o777 == 0o600
        path.write_text("User instructions")
    config.ensure_home()
    assert instructions.read_text() == safety.read_text() == "User instructions"
    safety.unlink()
    config.ensure_home()
    assert safety.read_text().startswith("---\nname: safety\n")
    assert instructions.read_text() == "User instructions"


def test_interrupted_install_does_not_publish_partial_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = TalonConfig("assistant", tmp_path / "assistant")

    def interrupted(home: Path) -> None:
        (home / "AGENTS.md").write_text("partial instructions")
        msg = "disk full"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr("deepagents_talon.config._install_defaults", interrupted)
        with pytest.raises(OSError, match="disk full"):
            config.ensure_home()
    assert not list(tmp_path.iterdir())
    config.ensure_home()
    assert (config.home / "AGENTS.md").read_text() != "partial instructions"
