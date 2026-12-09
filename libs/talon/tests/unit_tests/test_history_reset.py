"""Offline `deepagents-talon history reset` against temporary stores only."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import empty_checkpoint

from deepagents_talon import __main__ as cli
from deepagents_talon.config import TalonConfig
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveScope
from deepagents_talon.maintenance import HostLockError, host_lock, plan_history_reset
from deepagents_talon.planner import (
    PLANNER_ARCHIVE_SCOPE,
    HomeConversation,
    InFlightWorkerRecord,
    PlannerState,
    load_planner_state,
    save_planner_state,
)
from tests.archive_helpers import make_saver

if TYPE_CHECKING:
    from pathlib import Path

HOME = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
OTHER = ArchiveScope(talon_history_channel="slack", talon_history_chat="COTHER")
SEEDED = {
    "slack:DHOME": HOME,
    "slack:DHOME:talon-reset:2": HOME,
    "slack:COTHER": OTHER,
    "planner:0": PLANNER_ARCHIVE_SCOPE,
    "planner:1": PLANNER_ARCHIVE_SCOPE,
}
LAST_WAKE = "2026-06-01T12:00:00+00:00"


def _config(tmp_path: Path) -> TalonConfig:
    return TalonConfig(assistant_id="test", home=tmp_path, env={})


def _args(chat: str = "DHOME", confirm: str | None = "slack:DHOME") -> argparse.Namespace:
    return argparse.Namespace(channel="slack", chat=chat, confirm=confirm)


async def _seed(config: TalonConfig) -> None:
    async with make_saver(config.checkpoint_path) as saver:
        for session, scope in SEEDED.items():
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = {"messages": [HumanMessage(session, id="m")]}
            configurable = {"thread_id": session, "checkpoint_ns": ""}
            await saver.aput({"configurable": configurable, "metadata": scope}, checkpoint, {}, {})


def _seeded(config: TalonConfig, *, home: bool = True) -> None:
    asyncio.run(_seed(config))
    config.conversation_state_path.write_text(json.dumps({"slack:DHOME": 2, "slack:COTHER": 1}))
    if home:
        save_planner_state(
            config.planner_state_path,
            PlannerState(
                enabled=True,
                home=HomeConversation(
                    channel="slack",
                    conversation_id="DHOME",
                    conversation_root="slack:DHOME",
                    sender_id="UOWNER",
                ),
                thread_generation=1,
                last_wake_at=LAST_WAKE,
                in_flight_workers=(
                    InFlightWorkerRecord(task_id="w-1", name="worker", status="awaiting_approval"),
                ),
                pending_planner_approval_tools=("deploy",),
            ),
        )


async def _registered(config: TalonConfig) -> dict[str, list[str]]:
    async with make_saver(config.checkpoint_path) as saver:
        return {
            chat: sorted(await saver.archive.sessions(scope))
            for chat, scope in (
                ("home", HOME),
                ("other", OTHER),
                ("planner", PLANNER_ARCHIVE_SCOPE),
            )
        }


def _resets(config: TalonConfig) -> dict[str, int]:
    return json.loads(config.conversation_state_path.read_text())


def test_reset_erases_the_target_and_home_planner_history_only(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _seeded(config)

    assert cli._run_history_command(_args(), config) == 0

    assert asyncio.run(_registered(config)) == {
        "home": [],
        "other": ["slack:COTHER"],
        "planner": [],
    }
    assert _resets(config) == {"slack:DHOME": 3, "slack:COTHER": 1}
    planner = load_planner_state(config.planner_state_path)
    assert planner.enabled
    assert planner.home is not None
    assert planner.home.conversation_root == "slack:DHOME"
    assert planner.thread_generation == 2
    assert planner.last_wake_at == LAST_WAKE
    assert planner.in_flight_workers == ()
    assert planner.pending_planner_approval_tools == ()


def test_reset_of_another_chat_keeps_planner_history(tmp_path: Path) -> None:
    config = _config(tmp_path)
    _seeded(config)

    assert cli._run_history_command(_args("COTHER", "slack:COTHER"), config) == 0

    assert asyncio.run(_registered(config)) == {
        "home": ["slack:DHOME", "slack:DHOME:talon-reset:2"],
        "other": [],
        "planner": ["planner:0", "planner:1"],
    }
    assert _resets(config) == {"slack:DHOME": 2, "slack:COTHER": 2}
    assert load_planner_state(config.planner_state_path).thread_generation == 1


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (_args(confirm=None), "Pass --confirm slack:DHOME"),
        (_args(confirm="slack:COTHER"), "--confirm must repeat the target exactly"),
        (_args(chat=" ", confirm="slack: "), "nonempty chat ID"),
    ],
)
def test_reset_requires_an_exact_confirmation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: argparse.Namespace, error: str
) -> None:
    config = _config(tmp_path)
    _seeded(config)

    assert cli._run_history_command(args, config) == 2

    assert error in capsys.readouterr().err
    assert asyncio.run(_registered(config))["home"] == ["slack:DHOME", "slack:DHOME:talon-reset:2"]


@pytest.mark.parametrize(("answer", "code"), [("slack:DHOME", 0), ("yes", 1)])
def test_interactive_reset_asks_for_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, code: int
) -> None:
    config = _config(tmp_path)
    _seeded(config)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: answer)

    assert cli._run_history_command(_args(confirm=None), config) == code

    remaining = asyncio.run(_registered(config))["planner"]
    assert remaining == ([] if code == 0 else ["planner:0", "planner:1"])


def test_reset_refuses_while_a_host_holds_the_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    _seeded(config)

    with host_lock(config, exclusive=False):
        assert cli._run_history_command(_args(), config) == 1

    assert "Talon is running for this assistant home" in capsys.readouterr().err
    assert asyncio.run(_registered(config))["home"] == ["slack:DHOME", "slack:DHOME:talon-reset:2"]
    assert _resets(config) == {"slack:DHOME": 2, "slack:COTHER": 1}


def test_hosts_share_the_home_but_cannot_start_during_maintenance(tmp_path: Path) -> None:
    config = _config(tmp_path)
    with host_lock(config, exclusive=False), host_lock(config, exclusive=False):
        pass
    with (
        host_lock(config, exclusive=True),
        pytest.raises(HostLockError, match="maintenance command is running"),
        host_lock(config, exclusive=False),
    ):
        pass


def test_host_startup_holds_the_home_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held: list[bool] = []

    async def fake_run_host(*_args: object) -> None:
        try:
            with host_lock(TalonConfig.from_env(base_home=tmp_path), exclusive=True):
                held.append(False)
        except HostLockError:
            held.append(True)

    monkeypatch.setattr(cli, "_run_host", fake_run_host)
    monkeypatch.setattr(cli, "_configure_logging", lambda _env: None)
    monkeypatch.setattr(sys, "argv", ["deepagents-talon"])
    monkeypatch.setenv("DEEPAGENTS_TALON_HOME", str(tmp_path))

    cli.main()

    assert held == [True]


def test_failed_reset_restores_state_and_a_rerun_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _config(tmp_path)
    _seeded(config)
    delete_session = ConversationSaver._delete_session
    failures = iter([True])

    async def fail_planner_once(self: ConversationSaver, session: str) -> None:
        if session.startswith("planner:") and next(failures, False):
            msg = "backend unavailable"
            raise OSError(msg)
        await delete_session(self, session)

    monkeypatch.setattr(ConversationSaver, "_delete_session", fail_planner_once)

    assert cli._run_history_command(_args(), config) == 1

    assert "Run the same command again" in capsys.readouterr().err
    assert asyncio.run(_registered(config)) == {
        "home": [],
        "other": ["slack:COTHER"],
        "planner": ["planner:0", "planner:1"],
    }
    # The chat's history is gone, so its fresh threads stay; the Planner's is not.
    assert _resets(config) == {"slack:DHOME": 3, "slack:COTHER": 1}
    planner = load_planner_state(config.planner_state_path)
    assert planner.thread_generation == 1
    assert planner.pending_planner_approval_tools == ("deploy",)

    assert cli._run_history_command(_args(), config) == 0

    assert asyncio.run(_registered(config))["planner"] == []
    assert _resets(config) == {"slack:DHOME": 3, "slack:COTHER": 1}
    assert load_planner_state(config.planner_state_path).thread_generation == 2


def test_failed_rollback_is_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    config = _config(tmp_path)
    _seeded(config, home=False)
    writes: list[dict[str, int]] = []

    def refuse_restore(path: Path, resets: dict[str, int]) -> None:
        writes.append(resets)
        if len(writes) > 1:
            msg = "disk full"
            raise OSError(msg)
        path.write_text(json.dumps(resets))

    async def fail(_self: ConversationSaver, _session: str) -> None:
        msg = "backend unavailable"
        raise OSError(msg)

    monkeypatch.setattr("deepagents_talon.maintenance._save_conversation_resets", refuse_restore)
    monkeypatch.setattr(ConversationSaver, "_delete_session", fail)

    with caplog.at_level(logging.ERROR, logger="deepagents_talon.maintenance"):
        assert cli._run_history_command(_args(), config) == 1

    assert len(writes) == 2
    assert "Could not restore conversations.json" in caplog.text


async def test_planner_archive_is_not_a_target(tmp_path: Path) -> None:
    config = _config(tmp_path)
    async with make_saver(config.checkpoint_path) as saver:
        with pytest.raises(ValueError, match="Home Conversation"):
            await plan_history_reset(config, saver, PLANNER_ARCHIVE_SCOPE)


def test_missing_stores_are_not_created(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _config(tmp_path)

    assert cli._run_history_command(_args(), config) == 0

    assert "No stored history for slack:DHOME" in capsys.readouterr().out
    assert not config.checkpoint_path.exists()
