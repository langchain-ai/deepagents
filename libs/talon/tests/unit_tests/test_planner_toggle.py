"""Unit tests for the `/planner` lifecycle toggle, Home Conversation binding, and workspace."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.commands import COMMANDS_BY_NAME, build_help_message
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import ChannelMessage
from deepagents_talon.sandbox import sandbox_backend
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent
from tests.unit_tests.test_sandbox import _FakeSandbox

if TYPE_CHECKING:
    from pathlib import Path


def _config(tmp_path: Path) -> TalonConfig:
    return TalonConfig.from_env({}, base_home=tmp_path)


def _operator_channel(*operators: str, provider: str = "slack") -> RecordingChannel:
    channel = RecordingChannel(provider=provider)
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset(operators)))
    return channel


def _dm(
    sender_id: str,
    text: str,
    conversation_id: str = "dm-1",
    *,
    metadata: dict[str, object] | None = None,
) -> ChannelMessage:
    return ChannelMessage(
        conversation_id=conversation_id,
        text=text,
        sender_id=sender_id,
        metadata={"is_dm": True} if metadata is None else metadata,
    )


def test_config_exposes_planner_paths_inside_assistant_home(tmp_path: Path) -> None:
    config = _config(tmp_path)

    assert config.planner_dir == config.home.resolve() / "planner"
    assert config.planner_state_path == config.home.resolve() / "planner.json"
    assert not config.planner_dir.exists()


def test_sandbox_routes_planner_workspace_to_host_and_blocks_traversal(tmp_path: Path) -> None:
    fake = _FakeSandbox()
    backend = sandbox_backend(fake, tmp_path)

    backend.write(f"{tmp_path}/planner/GOALS.md", "# Goals\n")
    with pytest.raises(ValueError, match="traversal"):
        backend.write(f"{tmp_path}/planner/../tools.json", "{}")

    assert (tmp_path / "planner" / "GOALS.md").read_text(encoding="utf-8") == "# Goals\n"
    assert not (tmp_path / "tools.json").exists()
    assert f"{tmp_path}/planner/GOALS.md" not in fake.files


def test_planner_command_is_registered_and_listed_in_help() -> None:
    assert "planner" in COMMANDS_BY_NAME
    assert "/planner —" in build_help_message()


async def test_planner_on_binds_home_conversation_and_persists_across_restarts(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1")
    agent = BlockingAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        assert not config.planner_dir.exists()
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        assert agent.requests == []
        assert "enabled" in channel.sent[-1][1].lower()
        assert "dm-home" in channel.sent[-1][1]
        assert config.planner_dir.is_dir()
        assert config.planner_dir.stat().st_mode & 0o777 == 0o700
        assert config.planner_state_path.stat().st_mode & 0o777 == 0o600
        assert host.planner_state.enabled is True
        assert host.planner_state.home is not None
        assert host.planner_state.home.conversation_id == "dm-home"
        assert host.planner_state.home.sender_id == "owner-1"

        # Rebinding from a second Owner DM updates the Home Conversation.
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-second"))
        assert host.planner_state.home is not None
        assert host.planner_state.home.conversation_id == "dm-second"
        assert "dm-second" in channel.sent[-1][1]
    finally:
        await host.stop()

    raw = json.loads(config.planner_state_path.read_text(encoding="utf-8"))
    assert raw["enabled"] is True
    assert raw["home"]["conversation_id"] == "dm-second"

    restarted = TalonHost(config=config, agent=BlockingAgent(), channels=[channel])
    await restarted.start()
    try:
        assert restarted.planner_state.enabled is True
        assert restarted.planner_state.home is not None
        assert restarted.planner_state.home.conversation_id == "dm-second"
        await restarted.receive_message(channel, _dm("owner-1", "/planner", "dm-second"))
        reply = channel.sent[-1][1]
        assert "enabled" in reply.lower()
        assert "dm-second" in reply
    finally:
        await restarted.stop()


@pytest.mark.parametrize(
    "metadata",
    [
        {"is_dm": False},
        {"chat_type": "group"},
        {"chat_type": "supergroup"},
        {"chat_type": "channel"},
        {},
    ],
)
async def test_planner_on_rejects_non_dm_channels(
    tmp_path: Path, metadata: dict[str, object]
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1")
    agent = BlockingAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(
            channel, _dm("owner-1", "/planner on", "C-shared", metadata=metadata)
        )
        assert "private dm" in channel.sent[-1][1].lower()
        assert host.planner_state.enabled is False
        assert host.planner_state.home is None
        assert not config.planner_state_path.exists()
        assert not config.planner_dir.exists()
        assert agent.requests == []
    finally:
        await host.stop()


@pytest.mark.parametrize(
    ("provider", "metadata"),
    [
        ("slack", {"is_dm": True}),
        ("discord", {"is_dm": True}),
        ("telegram", {"chat_type": "private"}),
        ("whatsapp", {"chat_type": "direct"}),
    ],
)
async def test_planner_on_accepts_private_dms_across_channels(
    tmp_path: Path, provider: str, metadata: dict[str, object]
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1", provider=provider)
    host = TalonHost(config=config, agent=BlockingAgent(), channels=[channel])
    await host.start()
    try:
        await host.receive_message(
            channel, _dm("owner-1", "/planner on", "dm-1", metadata=metadata)
        )
        assert host.planner_state.enabled is True
        assert host.planner_state.home is not None
        assert host.planner_state.home.channel == provider
    finally:
        await host.stop()


@pytest.mark.parametrize("text", ["/planner", "/planner on", "/planner off", "/planner reset"])
async def test_planner_rejects_non_owner_for_all_subcommands(tmp_path: Path, text: str) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1")
    agent = BlockingAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        before = host.planner_state
        await host.receive_message(channel, _dm("stranger", text, "dm-stranger"))
        assert "only an operator" in channel.sent[-1][1].lower()
        assert host.planner_state == before
        assert agent.requests == []
    finally:
        await host.stop()


async def test_planner_off_and_reset_preserve_workspace_markdown_files(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1")
    host = TalonHost(config=config, agent=BlockingAgent(), channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner"))
        assert "disabled" in channel.sent[-1][1].lower()

        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        goals_file = config.planner_dir / "GOALS.md"
        goals_file.write_text("# Goals\n- Keep CI green\n", encoding="utf-8")

        await host.receive_message(channel, _dm("owner-1", "/planner reset", "dm-home"))
        assert host.planner_state.enabled is True
        assert host.planner_state.thread_generation == 1
        assert goals_file.read_text(encoding="utf-8") == "# Goals\n- Keep CI green\n"

        await host.receive_message(channel, _dm("owner-1", "/planner off", "dm-home"))
        assert host.planner_state.enabled is False
        assert host.planner_state.home is not None
        assert host.planner_state.home.conversation_id == "dm-home"
        assert goals_file.read_text(encoding="utf-8") == "# Goals\n- Keep CI green\n"

        await host.receive_message(channel, _dm("owner-1", "/planner status", "dm-home"))
        assert "usage: /planner" in channel.sent[-1][1].lower()
        assert host.planner_state.enabled is False
    finally:
        await host.stop()


async def test_planner_failed_save_preserves_prior_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner-1")
    host = TalonHost(config=config, agent=BlockingAgent(), channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        before = host.planner_state

        def fail(*_args: object) -> None:
            raise OSError

        monkeypatch.setattr("deepagents_talon.host.save_planner_state", fail)
        await host.receive_message(channel, _dm("owner-1", "/planner off", "dm-home"))
        assert "could not save" in channel.sent[-1][1].lower()
        assert host.planner_state == before
    finally:
        await host.stop()


async def test_planner_on_rejects_symlink_workspace_dir(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.ensure_home()
    outside = tmp_path / "outside"
    outside.mkdir()
    config.planner_dir.symlink_to(outside)
    channel = _operator_channel("owner-1")
    host = TalonHost(config=config, agent=BlockingAgent(), channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner-1", "/planner on", "dm-home"))
        assert "could not save" in channel.sent[-1][1].lower()
        assert host.planner_state.enabled is False
    finally:
        await host.stop()
