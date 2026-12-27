"""Offline `deepagents-talon history reset`, against temporary stores only."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import empty_checkpoint

from deepagents_talon import __main__ as cli
from deepagents_talon.config import TalonConfig
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveScope
from deepagents_talon.maintenance import HostLockError, host_lock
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
SCOPES = {"home": HOME, "other": OTHER, "planner": PLANNER_ARCHIVE_SCOPE}
WAKE = "2026-06-01T12:00:00+00:00"


async def _seed(config: TalonConfig) -> None:
    sessions = {
        "slack:DHOME": HOME,
        "slack:DHOME:talon-reset:2": HOME,
        "slack:COTHER": OTHER,
        "planner:1": PLANNER_ARCHIVE_SCOPE,
    }
    async with make_saver(config.checkpoint_path) as saver:
        for session, scope in sessions.items():
            checkpoint = empty_checkpoint()
            checkpoint["channel_values"] = {"messages": [HumanMessage(session, id="m")]}
            configurable = {"thread_id": session, "checkpoint_ns": ""}
            await saver.aput({"configurable": configurable, "metadata": scope}, checkpoint, {}, {})


async def _sessions(config: TalonConfig) -> dict[str, list[str]]:
    async with make_saver(config.checkpoint_path) as saver:
        return {name: sorted(await saver.archive.sessions(s)) for name, s in SCOPES.items()}


@pytest.fixture
def config(tmp_path: Path) -> TalonConfig:
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    asyncio.run(_seed(config))
    config.conversation_state_path.write_text(json.dumps({"slack:DHOME": 2}))
    home = HomeConversation("slack", "DHOME", "slack:DHOME", "UOWNER")
    worker = InFlightWorkerRecord(task_id="w-1", name="worker")
    planner = PlannerState(
        enabled=True,
        home=home,
        thread_generation=1,
        last_wake_at=WAKE,
        in_flight_workers=(worker,),
        pending_planner_approval_tools=("deploy",),
    )
    save_planner_state(config.planner_state_path, planner)
    return config


def _reset(config: TalonConfig, chat: str, confirm: str | None = None) -> int:
    args = argparse.Namespace(channel="slack", chat=chat, confirm=confirm or f"slack:{chat}")
    return cli._run_history_command(args, config)


def test_reset_keeps_planner_history_unless_target_is_home(config: TalonConfig) -> None:
    assert _reset(config, "COTHER") == 0
    assert asyncio.run(_sessions(config)) == {
        "home": ["slack:DHOME", "slack:DHOME:talon-reset:2"],
        "other": [],
        "planner": ["planner:1"],
    }

    assert _reset(config, "DHOME") == 0
    assert asyncio.run(_sessions(config)) == {"home": [], "other": [], "planner": []}
    assert json.loads(config.conversation_state_path.read_text()) == {
        "slack:DHOME": 3,
        "slack:COTHER": 1,
    }
    planner = load_planner_state(config.planner_state_path)
    assert (planner.enabled, planner.thread_generation, planner.last_wake_at) == (True, 2, WAKE)
    assert planner.home is not None
    assert planner.in_flight_workers == ()
    assert planner.pending_planner_approval_tools == ()


def test_home_reset_clears_earlier_planner_history(config: TalonConfig) -> None:
    planner = load_planner_state(config.planner_state_path)
    save_planner_state(config.planner_state_path, replace(planner, home_generation=2))
    assert _reset(config, "DHOME") == 0
    assert asyncio.run(_sessions(config))["planner"] == []


def test_reset_requires_the_exact_target(config: TalonConfig) -> None:
    assert _reset(config, "DHOME", confirm="slack:COTHER") == 2
    assert asyncio.run(_sessions(config))["home"] == ["slack:DHOME", "slack:DHOME:talon-reset:2"]


def test_reset_and_host_exclude_each_other(config: TalonConfig) -> None:
    with host_lock(config, exclusive=False), host_lock(config, exclusive=False):
        assert _reset(config, "DHOME") == 1
    assert asyncio.run(_sessions(config))["home"] == ["slack:DHOME", "slack:DHOME:talon-reset:2"]
    assert load_planner_state(config.planner_state_path).thread_generation == 1

    with (
        host_lock(config, exclusive=True),
        pytest.raises(HostLockError),
        host_lock(config, exclusive=False),
    ):
        pass


def test_host_holds_the_lock_while_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[bool] = []

    async def run_host(*_args: object) -> None:
        maintenance = host_lock(TalonConfig.from_env(base_home=tmp_path), exclusive=True)
        with pytest.raises(HostLockError), maintenance:
            pass
        ran.append(True)

    monkeypatch.setattr(cli, "_run_host", run_host)
    monkeypatch.setattr(cli, "_configure_logging", lambda _env: None)
    monkeypatch.setattr(sys, "argv", ["deepagents-talon"])
    monkeypatch.setenv("DEEPAGENTS_TALON_HOME", str(tmp_path))

    cli.main()

    assert ran == [True]


def test_failed_reset_finishes_when_rerun(
    config: TalonConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    delete = ConversationSaver._delete_session
    failed: list[str] = []

    async def fail_planner_once(self: ConversationSaver, session: str) -> None:
        if session.startswith("planner:") and not failed:
            failed.append(session)
            msg = "backend unavailable"
            raise OSError(msg)
        await delete(self, session)

    monkeypatch.setattr(ConversationSaver, "_delete_session", fail_planner_once)

    assert _reset(config, "DHOME") == 1
    assert asyncio.run(_sessions(config))["planner"] == ["planner:1"]
    assert _reset(config, "DHOME") == 0
    assert asyncio.run(_sessions(config)) == {"home": [], "other": ["slack:COTHER"], "planner": []}
