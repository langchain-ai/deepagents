"""Proactive review isolation and lifecycle regressions."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, convert_to_messages
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.history.records import ArchiveScope
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.planner import PLANNER_ARCHIVE_SCOPE
from deepagents_talon.proactive import ProactiveState, ReviewItem, owner_ref
from tests.archive_helpers import make_runtime, make_saver
from tests.test_host import BlockingAgent
from tests.unit_tests.test_planner_toggle import _config, _dm, _operator_channel

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_talon.history.records import ArchiveEntry


class _Reviewer(BlockingAgent):
    history_enabled = True

    def __init__(self) -> None:
        super().__init__()
        self.cursor = 0
        self.calls = 0
        self.started_review = asyncio.Event()
        self.finish_review = asyncio.Event()
        self.finish_review.set()
        self.cancelled_review = asyncio.Event()

    async def proactive_entries(
        self, scope: ArchiveScope, operator_ref: str, *, limit: int
    ) -> list[ArchiveEntry]:
        assert scope == ArchiveScope(talon_history_channel="slack", talon_history_chat="dm-home")
        assert operator_ref == owner_ref("owner")
        if not self.cursor:
            return []
        return [
            {
                "cursor": self.cursor,
                "text": "Can you confirm the remaining shipping blocker?",
                "session_id": "session",
                "role": "human",
                "timestamp": "",
                "message_id": str(self.cursor),
                "part": 0,
            }
        ][:limit]

    async def proactive_review(
        self, entries: list[ArchiveEntry], state: ProactiveState, goals: str, *, model: str | None
    ) -> ReviewItem:
        del state, goals, model
        self.calls += 1
        self.started_review.set()
        try:
            await self.finish_review.wait()
        except asyncio.CancelledError:
            self.cancelled_review.set()
            await self.finish_review.wait()
        return ReviewItem(
            kind="follow_up",
            target="shipping",
            summary="Check the remaining shipping blocker",
            evidence=(entries[0]["cursor"],),
        )


async def _drained(host: TalonHost) -> None:
    if (task := host.planner_runner._task) is not None:
        await asyncio.wait_for(asyncio.shield(task), timeout=2)


async def test_proactive_command_checks_owner_home_and_planner(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner", "other-operator")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        for sender, chat, command, expected in (
            ("owner", "dm-home", "/proactive on", "Enable Planner"),
            ("owner", "dm-home", "/planner on", "Planner enabled"),
            ("owner", "dm-home", "/proactive", "Proactive review: off"),
            ("guest", "dm-home", "/proactive on", "Only an operator"),
            ("other-operator", "dm-home", "/proactive on", "bound Home Conversation"),
            ("owner", "another-chat", "/proactive on", "bound Home Conversation"),
            ("owner", "dm-home", "/proactive maybe", "Usage:"),
            ("owner", "dm-home", "/proactive on", "Proactive review: on"),
        ):
            await host.receive_message(channel, _dm(sender, command, chat))
            assert expected in channel.sent[-1][1]
        await _drained(host)
        assert host.planner_state.proactive.enabled
        assert agent.requests == []
    finally:
        await host.stop()

    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/proactive", "dm-home"))
        assert "Proactive review: on" in channel.sent[-1][1]
        await host.receive_message(channel, _dm("owner", "/planner on", "new-home"))
        await host.receive_message(channel, _dm("owner", "/proactive", "new-home"))
        assert "Proactive review: off" in channel.sent[-1][1]
    finally:
        await host.stop()


@pytest.mark.parametrize("disable", ["/proactive off", "/planner off"])
async def test_disable_discards_in_flight_review_even_if_it_returns_a_result(
    tmp_path: Path, disable: str
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on", "dm-home"))
        (config.planner_dir / "GOALS.md").write_text("| shipping | active |\n", encoding="utf-8")
        agent.cursor = 1
        agent.finish_review.clear()
        await host.receive_message(channel, _dm("owner", "/proactive on", "dm-home"))
        await asyncio.wait_for(agent.started_review.wait(), timeout=2)
        command = asyncio.create_task(
            host.receive_message(channel, _dm("owner", disable, "dm-home"))
        )
        await asyncio.wait_for(agent.cancelled_review.wait(), timeout=2)
        agent.finish_review.set()
        await command
        await _drained(host)
        assert host.planner_state.proactive.inbox == ()
        assert host.planner_state.proactive.cursor == 0
        assert not host.planner_state.proactive.enabled
    finally:
        agent.finish_review.set()
        await host.stop()


async def test_persisted_cursor_and_inbox_prevent_repeated_follow_up(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on", "dm-home"))
        goals = config.planner_dir / "GOALS.md"
        goals.write_text("| shipping | active |\n", encoding="utf-8")
        agent.cursor = 1
        await host.receive_message(channel, _dm("owner", "/proactive on", "dm-home"))
        await _drained(host)
        assert len(host.planner_state.proactive.inbox) == 1
    finally:
        await host.stop()

    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await _drained(host)
        assert agent.calls == 1
        agent.cursor = 2
        await host.receive_message(channel, _dm("owner", "Any update?", "dm-home"))
        await asyncio.wait_for(host._tasks["slack:dm-home"], timeout=2)
        await _drained(host)
        assert agent.calls == 2
        await host.receive_message(channel, _dm("owner", "/proactive", "dm-home"))
        assert channel.sent[-1][1].count("Follow-up on shipping") == 1
    finally:
        await host.stop()


@pytest.mark.parametrize("status", ["held", "paused", "declined", "completed", "unknown"])
async def test_proactive_does_not_attach_to_closed_or_unclear_target(
    tmp_path: Path, status: str
) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on", "dm-home"))
        (config.planner_dir / "GOALS.md").write_text(f"| shipping | {status} |\n", encoding="utf-8")
        agent.cursor = 1
        await host.receive_message(channel, _dm("owner", "/proactive on", "dm-home"))
        await _drained(host)
        assert agent.calls == 1
        assert host.planner_state.proactive.inbox == ()
    finally:
        await host.stop()


async def test_archive_review_uses_only_attributed_main_turns_across_home_sessions(
    tmp_path: Path,
) -> None:
    home = ArchiveScope(talon_history_channel="slack", talon_history_chat="dm-home")
    elsewhere = ArchiveScope(talon_history_channel="slack", talon_history_chat="dm-other")
    ref = owner_ref("owner")

    async with make_saver(tmp_path / "archive.sqlite", InMemorySaver) as saver:
        runtime = make_runtime(saver, tmp_path)
        config_for_session: dict[str, str] = {}

        async def graph_invoke(payload: dict, config: dict) -> dict:
            session = config["configurable"]["thread_id"]
            await saver.archive.append(
                home, session, "now", convert_to_messages(payload["messages"])
            )
            config_for_session[session] = "seen"
            return {"messages": [AIMessage("done")]}

        runtime._graph = type("Graph", (), {"ainvoke": staticmethod(graph_invoke)})()
        for session, text, metadata in (
            ("prior", "prior operator turn", {"talon_operator_ref": ref}),
            ("current", "current operator turn", {"talon_operator_ref": ref}),
            ("current", "other sender", {"talon_operator_ref": owner_ref("other")}),
            (
                "current",
                "relay from Planner",
                {"talon_operator_ref": ref, "planner_delivery": True},
            ),
            (
                "current",
                "background chatter",
                {"talon_operator_ref": ref, "background_delivery": True},
            ),
            ("current", "unattributed legacy turn", {}),
        ):
            await runtime._invoke_until_text(AgentRequest(session, text, metadata), None)
        assert set(config_for_session) == {"prior", "current"}
        for scope, session in ((elsewhere, "unrelated"), (PLANNER_ARCHIVE_SCOPE, "planner:0")):
            attributed = HumanMessage(
                "out of scope",
                additional_kwargs={"talon_history_source": "user", "talon_operator_ref": ref},
            )
            await saver.archive.append(scope, session, "now", [attributed])
        entries = await runtime.proactive_entries(home, ref, limit=16)
        assert [entry["text"] for entry in entries] == [
            "current operator turn",
            "prior operator turn",
        ]


async def test_proactive_off_discards_queued_review_before_history_read(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0.05)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on", "dm-home"))
        agent.cursor = 1
        await host.receive_message(channel, _dm("owner", "/proactive on", "dm-home"))
        await host.receive_message(channel, _dm("owner", "/proactive off", "dm-home"))
        await _drained(host)
        assert agent.calls == 0
        assert host.planner_state.proactive.cursor == 0
        assert not host.planner_state.proactive.enabled
    finally:
        await host.stop()


async def test_goal_paused_during_review_rejects_stale_follow_up(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = _operator_channel("owner")
    agent = _Reviewer()
    host = TalonHost(config=config, agent=agent, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        await host.receive_message(channel, _dm("owner", "/planner on", "dm-home"))
        goals = config.planner_dir / "GOALS.md"
        goals.write_text("| shipping | active |\n", encoding="utf-8")
        agent.cursor = 1
        agent.finish_review.clear()
        await host.receive_message(channel, _dm("owner", "/proactive on", "dm-home"))
        await asyncio.wait_for(agent.started_review.wait(), timeout=2)
        goals.write_text("| shipping | paused |\n", encoding="utf-8")
        agent.finish_review.set()
        await _drained(host)
        assert host.planner_state.proactive.inbox == ()
    finally:
        agent.finish_review.set()
        await host.stop()


async def test_default_model_returns_a_bounded_local_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = _Reviewer()
    agent.cursor = 1
    scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="dm-home")
    entries = await agent.proactive_entries(scope, owner_ref("owner"), limit=16)
    entries[0]["text"] = "The shipping checklist still needs an owner. Please track that."
    response = (
        '{"kind":"goal","summary":"Track ownership of the shipping checklist","evidence":[1]}'
    )
    async with make_saver(tmp_path / "archive.sqlite", InMemorySaver) as saver:
        runtime = make_runtime(saver, tmp_path)
        monkeypatch.setattr(
            runtime, "_build_model", lambda _: FakeListChatModel(responses=[response])
        )
        result = await runtime.proactive_review(
            entries, ProactiveState(enabled=True), "", model=None
        )
    assert result == ReviewItem(
        kind="goal", summary="Track ownership of the shipping checklist", evidence=(1,)
    )
