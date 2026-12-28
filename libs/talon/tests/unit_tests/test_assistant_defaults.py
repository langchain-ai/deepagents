"""Installation of bundled assistant instructions and skills."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_skill_reload import PromptRecorder, _patch_model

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


async def test_default_integration_guidance_reaches_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = TalonConfig("assistant", tmp_path / "assistant")
    config.ensure_home()
    model = PromptRecorder(responses=[AIMessage(content="ok")])
    _patch_model(monkeypatch, model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=config.home,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Can you look up a record in the integration?"))
    finally:
        await runtime.stop()

    (prompt,) = model.prompts
    assert "Use current tool availability, not local checkouts or pinned source" in prompt
    assert "scoped read-only check when permitted" in prompt
    assert "`get_mcp_server_status` with the server name" in prompt
    assert "unavailable, not authenticated, filtered, unverified, and prohibited" in prompt
    assert "If evidence is missing or inconclusive, say unverified" in prompt
    assert "Discovery does not grant permission" in prompt
    assert "Do not use execute or other shell tools for web or SaaS retrieval unless" in prompt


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
