"""Conversation goals through Talon's host, with scripted work and independent grades."""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_talon import goals
from deepagents_talon.channels.base import ChannelExposure, ExposureMode
from deepagents_talon.goal_grading import FileCriteria, Verdict
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    SendResult,
    ToolApprovalRequest,
)
from deepagents_talon.questions import Question, QuestionOption
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, StubBackground, _config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from pathlib import Path

    from langchain_core.messages import BaseMessage


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while True:
            if condition():
                return
            await asyncio.sleep(0)


class OperatorChannel(RecordingChannel):
    config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"alice", "bob"})))


@dataclass
class Turn:
    request: AgentRequest
    result: asyncio.Future[AgentResult]

    def finish(self, text: str) -> None:
        self.result.set_result(AgentResult(text))

    async def act(self, action: str, text: str, number: int | None = None) -> str:
        assert self.request.goal_handler is not None
        try:
            return await self.request.goal_handler(action, number, text)
        except goals.GoalSuspendedError as error:
            self.result.set_exception(error)
            return ""


class Script(BlockingAgent):
    def __init__(self, home: Path) -> None:
        super().__init__()
        self.config = _config(home)
        self.channel = OperatorChannel()
        self.turns = asyncio.Queue[Turn]()
        self.history: dict[str, list[BaseMessage]] = {}
        self.drafts: list[str] = []
        self.grades: list[tuple[str, str, str]] = []
        self.now = 1_800_000_000.0

    async def open_host(self) -> None:
        self.host = TalonHost(config=self.config, agent=self, channels=[self.channel])
        await self.host.start()

    async def send(
        self, text: str, *, owner: str = "alice", chat: str = "room", quote: str | None = None
    ) -> str:
        before = len(self.channel.sent)
        metadata = {"quoted_message_id": quote} if quote else {}
        await self.host.receive_message(
            self.channel, ChannelMessage(chat, text, owner, metadata=metadata)
        )
        return "\n".join(reply for _, reply in self.channel.sent[before:])

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        turn = Turn(request, asyncio.get_running_loop().create_future())
        self.turns.put_nowait(turn)
        result = await turn.result
        if request.metadata.get("trigger") == "goal":
            self.history.setdefault(request.conversation_id, []).extend(
                [
                    HumanMessage(request.text, additional_kwargs=dict(request.metadata)),
                    ToolMessage("Checked the export fixture", tool_call_id="check"),
                    AIMessage(result.text),
                ]
            )
        return result

    async def next_turn(self) -> Turn:
        return await asyncio.wait_for(self.turns.get(), 3)

    @staticmethod
    def goal_model(model: str | None, effort: str | None) -> tuple[str | None, str | None]:
        return model, effort

    async def goal_snapshot(self, conversation_id: str) -> list[BaseMessage]:
        return self.history.get(conversation_id, []).copy()

    async def criteria(
        self, model: object, objective: str, messages: Sequence[BaseMessage], **_kwargs: object
    ) -> str:
        del model, messages
        self.drafts.append(objective)
        return f"- Verify: {objective}"

    async def grade(
        self, model: object, objective: str, rubric: str, messages: Sequence[BaseMessage]
    ) -> Verdict:
        del model
        evidence = messages[-1].text
        self.grades.append((objective, rubric, evidence))
        return Verdict(evidence == f"verified: {objective}", "Check the export fixture")

    def statuses(self, chat: str = "room") -> dict[int, str]:
        return {g.number: g.status for g in self.host.goals.items.values() if g.chat == chat}

    async def tick(self, seconds: int) -> None:
        self.now += seconds
        self.host.goals.wake.set()
        await asyncio.sleep(0)


@pytest.fixture
async def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Script]:
    agent = Script(tmp_path)
    monkeypatch.setattr(goals, "time", lambda: agent.now)
    monkeypatch.setattr(goals, "criteria", agent.criteria)
    monkeypatch.setattr(goals, "grade", agent.grade)
    await agent.open_host()
    try:
        yield agent
    finally:
        await agent.host.stop()


async def test_goal_help_is_discoverable_and_never_starts_work(script: Script) -> None:
    assert "/help goal" in await script.send("/help")
    help_text = await script.send("/help goal")
    for usage in (
        "<objective>",
        "list",
        "list all",
        "show <ID>",
        "pause [ID]",
        "pause all",
        "resume [ID]",
        "clear [ID]",
        "clear all",
        "amend [ID] <objective>",
        "answer [ID] <answer>",
        "direct [ID] <direction>",
        "defer",
        "files [ID] on|off",
        "files all off",
    ):
        assert f"/goal {usage}" in help_text
    assert await script.send("/HELP@TestBot GOAL") == help_text
    assert await script.send("/goal help") == help_text
    assert script.turns.empty()
    assert not script.drafts
    assert not script.statuses()


async def test_explicit_creation_and_conversation_local_listing(script: Script) -> None:
    await script.send("Monitor exports every day")
    ordinary = await script.next_turn()
    ordinary.finish("Use cron")
    await _until(lambda: bool(script.channel.sent))
    denied = await script.send("/goal unauthorized", owner="guest")
    assert "Only an operator" in denied
    assert script.turns.empty()
    assert script.drafts == []
    assert not script.statuses()

    objective = "Repair export\nKeep CSV headers"
    reply = await script.send(f"/goal {objective}")
    assert "1" in reply
    assert "Verify:" in reply
    await script.send("/goal update docs")
    await script.send("/goal inspect logs", chat="elsewhere")
    assert script.drafts == [objective, "update docs", "inspect logs"]
    assert set(script.statuses()) == {1, 2}
    assert set(script.statuses("elsewhere")) == {1}
    for command in ("pause", "clear", "amend different objective"):
        assert "Which goal?" in await script.send(f"/goal {command}")
    assert script.statuses() == {1: "active", 2: "active"}
    await script.send("/goal pause", chat="elsewhere")
    await script.send("/goal pause all")
    await script.host.stop()
    await script.open_host()
    listing = await script.send("/goal")
    assert "Goal 1 (paused): Repair export Keep CSV headers" in listing
    assert "Progress unknown" in listing
    assert "/goal resume 1" in listing
    assert "Goal 2 (paused): update docs" in listing
    assert "Repair export" not in await script.send("/goal", owner="bob")
    assert "Only an operator" in await script.send("/goal list all", owner="guest")
    assert "No matching goal" in await script.send("/goal resume 1", owner="bob")
    assert "inspect logs" not in listing
    assert "inspect logs" in await script.send("/goal", chat="elsewhere")
    assert script.statuses("elsewhere") == {1: "paused"}
    assert script.statuses() == {1: "paused", 2: "paused"}
    assert len(script.drafts) == 3


async def test_compact_listing_of_six_long_reports(script: Script) -> None:
    for number in range(1, 7):
        await script.send(f"/goal Export {number} " + "with headers " * 30)
        attempt = await script.next_turn()
        attempt.finish(f"Report {number} " + "details " * 500)
        await _until(lambda: all(s == "waiting" for s in script.statuses().values()))

    listing = await script.send("/goal")
    assert len(listing) < 1600
    for number in range(1, 7):
        assert f"Goal {number} (waiting" in listing
        assert f"Export {number}" in listing
    assert "Report" not in listing
    assert "Verify:" not in listing
    assert "Grade failed" in listing
    assert "Check the export fixture" in listing
    assert "2027-01-15T08:00:30" in listing

    detail = await script.send("/goal show 2")
    assert "- Verify: Export 2" in detail
    assert "Report 2 " + "details " * 500 in detail
    assert "Check the export fixture" in detail
    assert "Report 1" not in detail
    assert "No matching goal" in await script.send("/goal show 2", owner="bob")
    assert "No matching goal" in await script.send("/goal show 2", chat="elsewhere")
    assert "Use /goal show" in await script.send("/goal show")


async def test_goal_list_preserves_rejected_result_and_owner_direction_after_wait(
    script: Script,
) -> None:
    await script.send("/goal export")
    first = await script.next_turn()
    await script.send("/goal files 1 on")
    direct = script.host.goals.control(
        script.channel,
        ChannelMessage("room", "Update goal 1: Stop sending files; summarize in chat", "alice"),
        "test:room",
    )
    assert direct is not None
    response = await direct("direct", 1, "Stop sending files; summarize in chat")
    assert "Goal 1 (active): export" in response
    assert "Stop sending files; summarize in chat" in response
    await _until(first.result.cancelled)
    attempt = await script.next_turn()
    attempt.finish("Export ran but the checksum was missing")
    await _until(lambda: script.statuses()[1] == "waiting")
    await script.tick(30)
    retry = await script.next_turn()
    await retry.act("wait", "60 Waiting for the checksum")
    await script.host.stop()
    await script.open_host()
    listing = await script.send("/goal list")
    assert "Export ran but the checksum was missing" in listing
    assert "Check the export fixture" in listing
    assert "Waiting for the checksum" in listing
    assert "Stop sending files; summarize in chat" in listing
    await script.tick(60)
    resumed = await script.next_turn()
    assert "Stop sending files; summarize in chat" in resumed.request.text
    assert resumed.request.file_handler is not None
    assert not (await resumed.request.file_handler(b"fixture", "report.csv", None)).success
    assert not script.channel.media
    assert script.drafts == [
        "export",
        "export\nOwner update (supersedes conflicting earlier instructions): "
        "Stop sending files; summarize in chat",
    ]


async def _answer_export_question(script: Script, turn: Turn) -> Turn:
    assert turn.request.question_handler is not None
    with pytest.raises(goals.GoalSuspendedError) as suspended:
        await turn.request.question_handler(
            [
                Question(
                    header="Export",
                    question="When should I check again?",
                    options=[
                        QuestionOption(label="Wait an hour"),
                        QuestionOption(label="Check now"),
                    ],
                )
            ]
        )
    turn.result.set_exception(suspended.value)
    await _until(
        lambda: any("When should I check again?" in text for _, text in script.channel.sent)
    )
    await script.send("/goal answer 1 1")
    return await script.next_turn()


async def test_amend_drops_prior_owner_input_and_file_opt_in(script: Script) -> None:
    await script.send("/goal Export CSV")
    first = await script.next_turn()
    direct = script.host.goals.control(
        script.channel,
        ChannelMessage("room", "Update goal 1: Export CSV only", "alice"),
        "test:room",
    )
    assert direct is not None
    await direct("direct", 1, "Export CSV only")
    redirected = await script.next_turn()
    assert first.result.cancelled()
    answered = await _answer_export_question(script, redirected)
    assert "Export CSV only" in answered.request.text
    assert "Wait an hour" in answered.request.text
    await script.send("/goal files 1 on")

    status = await script.send("/goal amend 1 Export JSON")
    amended = await script.next_turn()
    assert answered.result.cancelled()
    for text in (status, amended.request.text, await script.send("/goal list")):
        assert "Export JSON" in text
        assert "Export CSV only" not in text
        assert "Wait an hour" not in text
    assert amended.request.file_handler is not None
    assert not (await amended.request.file_handler(b"fixture", "report.json", None)).success
    assert not script.channel.media


@pytest.mark.parametrize("outcome", ["wait", "result", "failure"])
async def test_clarification_stays_visible_but_only_pending_answer_steers_next_turn(
    script: Script, outcome: str
) -> None:
    await script.send("/goal export")
    answered = await _answer_export_question(script, await script.next_turn())
    assert "Wait an hour" in answered.request.text
    assert "Wait an hour" in await script.send("/goal list")
    if outcome == "wait":
        await answered.act("wait", "3600 External export pending")
    elif outcome == "result":
        answered.finish("The export is still pending")
    else:
        answered.result.set_exception(RuntimeError("Temporary execution failure"))
    await _until(lambda: script.statuses() == {1: "waiting"} and not script.host.goals.tasks)
    await script.host.stop()
    await script.open_host()
    assert "Wait an hour" in await script.send("/goal list")
    await script.tick(3600)
    resumed = await script.next_turn()
    assert ("Wait an hour" in resumed.request.text) == (outcome == "failure")


async def test_goal_files_require_owner_opt_in_and_can_be_revoked(script: Script) -> None:
    await script.send("/goal export")
    turn = await script.next_turn()
    handler = turn.request.file_handler
    assert handler is not None
    assert not (await handler(b"fixture", "report.csv", None)).success
    assert not script.channel.media
    assert "No matching goal" in await script.send("/goal files 1 on", owner="bob")
    await script.send("/goal files 1 on")
    assert (await handler(b"fixture", "report.csv", None)).success
    await script.send("/goal files 1 off")
    assert not (await handler(b"fixture", "report.csv", None)).success
    assert len(script.channel.media) == 1


async def test_no_checkpoint_cannot_complete_even_with_a_passing_grader(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def empty_checkpoint(conversation_id: str) -> list[BaseMessage]:
        assert conversation_id
        return []

    monkeypatch.setattr(script, "goal_snapshot", empty_checkpoint)
    await script.send("/goal export")
    turn = await script.next_turn()
    turn.finish("verified: export")
    await _until(lambda: script.statuses()[1] != "active")
    assert script.statuses() == {1: "waiting"}
    assert not script.grades
    assert len(script.channel.sent) == 1


async def test_parallel_work_is_seeded_once_and_graded_separately(script: Script) -> None:
    script.history["test:room"] = [HumanMessage("old context")]
    await script.send("/goal export")
    first = await script.next_turn()
    script.history["test:room"].append(HumanMessage("new context"))
    await script.send("/goal import")
    second = await script.next_turn()
    assert [m.text for m in first.request.goal_seed] == ["old context"]
    assert [m.text for m in second.request.goal_seed] == ["old context", "new context"]
    assert first.request.conversation_id != second.request.conversation_id
    assert first.request.metadata["trigger"] == second.request.metadata["trigger"] == "goal"
    await script.send("/stop")
    await script.send("/new")
    first.finish("verified: export")
    await _until(lambda: script.statuses() == {1: "completed", 2: "active"})
    second.finish("done")
    await _until(lambda: len(script.grades) == 2)
    assert script.grades == [
        ("export", "- Verify: export", "verified: export"),
        ("import", "- Verify: import", "done"),
    ]
    listing = await script.send("/goal")
    assert "import" in listing
    assert "Verify: export" not in listing
    assert "export" in await script.send("/goal list all")
    assert script.statuses()[2] != "completed"


async def test_owner_controls_and_bulk_scope(script: Script) -> None:
    await script.send("/goal fix upload")
    first = await script.next_turn()
    await script.send("/goal fix download", owner="bob")
    second = await script.next_turn()
    await script.send("/goal fix permissions", chat="elsewhere")
    elsewhere = await script.next_turn()
    for command in ("pause 1", "clear 1", "amend 1 wrong objective"):
        await script.send(f"/goal {command}", owner="bob")
    assert script.statuses() == {1: "active", 2: "active"}
    await script.send("/goal pause all")
    await _until(first.result.cancelled)
    assert script.statuses() == {1: "paused", 2: "active"}
    await script.send("/goal resume 1", owner="bob")
    assert script.statuses()[1] == "paused"
    await script.send("/goal resume 1")
    resumed = await script.next_turn()
    assert resumed.request.conversation_id == first.request.conversation_id
    await script.send("/goal clear all")
    await _until(resumed.result.cancelled)
    assert script.statuses() == {2: "active"}
    assert script.statuses("elsewhere") == {1: "active"}
    assert not second.result.done()
    assert not elsewhere.result.done()
    assert "wrong objective" not in script.drafts


@pytest.mark.parametrize("intervention", ["pause 1", "clear 1", "amend 1 revised"])
async def test_late_pass_cannot_override_owner(
    script: Script, monkeypatch: pytest.MonkeyPatch, intervention: str
) -> None:
    grading = asyncio.Event()
    release = asyncio.Event()
    returned = asyncio.Event()

    async def slow_grade(*args: object, **kwargs: object) -> Verdict:
        del args, kwargs
        grading.set()
        with suppress(asyncio.CancelledError):
            await release.wait()
        returned.set()
        return Verdict(passed=True, feedback="stale pass")

    monkeypatch.setattr(goals, "grade", slow_grade)
    await script.send("/goal original")
    turn = await script.next_turn()
    turn.finish("verified: original")
    await asyncio.wait_for(grading.wait(), 3)
    await script.send(f"/goal {intervention}")
    release.set()
    await asyncio.wait_for(returned.wait(), 3)
    if intervention.startswith("amend"):
        revised = await script.next_turn()
        assert revised.request.conversation_id == turn.request.conversation_id
        assert script.drafts == ["original", "revised"]
        assert "revised" in revised.request.text
        assert script.statuses() == {1: "active"}
    else:
        assert script.statuses() == ({1: "paused"} if intervention.startswith("pause") else {})
    assert all("stale pass" not in text for _, text in script.channel.sent)


async def test_restart_before_during_and_after_a_due_check(script: Script) -> None:
    await script.send("/goal publish")
    first = await script.next_turn()
    await first.act("wait", "60 awaiting build")
    if not first.result.done():
        first.finish("No change")
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.host.stop()
    script.now += 59
    await script.open_host()
    await script.tick(0)
    assert script.statuses() == {1: "waiting"}
    assert script.turns.empty()
    await script.host.stop()
    script.now += 2
    await script.open_host()
    due = await script.next_turn()
    await script.host.stop()
    await script.open_host()
    recovered = await script.next_turn()
    assert "awaiting build" in due.request.text
    assert "awaiting build" in recovered.request.text
    assert (
        first.request.conversation_id
        == due.request.conversation_id
        == recovered.request.conversation_id
    )
    assert script.drafts == ["publish"]
    assert len(script.channel.sent) == 1
    recovered.finish("verified: publish")
    await _until(lambda: len(script.channel.sent) == 2)
    await script.host.stop()
    await script.open_host()
    await script.tick(3600)
    assert script.statuses() == {1: "completed"}
    assert script.turns.empty()
    assert len(script.channel.sent) == 2


async def test_unchecked_renewals_cannot_keep_rescheduling_after_restart(script: Script) -> None:
    await script.send("/goal check build")
    first = await script.next_turn()
    await first.act("wait", "60 Check build 42")
    await script.tick(60)
    wake = await script.next_turn()
    feedback = await wake.act("wait", "60 Still pending")
    assert "build 42" in feedback
    await script.host.stop()
    await script.open_host()
    retry = await script.next_turn()
    for attempt in range(3):
        await retry.act("wait", f"60 Waiting again {attempt}")
        if retry.result.done():
            break
    await _until(lambda: len(script.channel.sent) == 2)
    assert script.statuses() == {1: "blocked"}
    assert "build 42" in script.channel.sent[-1][1]
    await script.tick(3600)
    assert script.turns.empty()
    assert not script.grades
    await script.send("/goal answer 1 1")
    resumed = await script.next_turn()
    for _ in range(3):
        assert "Wait declined" in await resumed.act("wait", "60 Still pending")
    await resumed.act("wait", "60 Still pending")
    await _until(lambda: script.statuses() == {1: "blocked"})
    await script.send("/goal clear 1")
    await script.host.stop()
    await script.open_host()
    await script.tick(3600)
    assert script.turns.empty()
    assert not script.statuses()


async def test_first_failure_before_checkpoint_preserves_seed_on_restart(script: Script) -> None:
    script.history["test:room"] = [HumanMessage("The selected file is data.csv")]
    await script.send("/goal validate it")
    first = await script.next_turn()
    first.result.set_exception(TimeoutError())
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.host.stop()
    script.history.clear()
    script.now += 30
    await script.open_host()
    retry = await script.next_turn()
    assert not script.recoveries
    assert [m.text for m in retry.request.goal_seed] == ["The selected file is data.csv"]


async def test_failed_completed_amend_keeps_pending_completion(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable(*_args: object) -> str:
        msg = "criteria unavailable"
        raise RuntimeError(msg)

    await script.send("/goal export")
    turn = await script.next_turn()

    async def offline(_chat: str, _text: str) -> SendResult:
        return SendResult(success=False)

    with monkeypatch.context() as patch:
        patch.setattr(script.channel, "send_message", offline)
        turn.finish("verified: export")
        await _until(lambda: script.statuses() == {1: "completed"} and not script.host.goals.tasks)
    monkeypatch.setattr(goals, "criteria", unavailable)
    reply = await script.send("/goal amend 1 export again")
    assert "Could not generate criteria" in reply
    assert script.statuses() == {1: "completed"}
    assert "unavailable" in await script.send("/goal resume 1")
    await script.host.stop()
    await script.open_host()
    assert "verified: export" in await script.send("/goal list all")
    await script.tick(59)
    assert not any("completed: export" in text for _, text in script.channel.sent)
    await script.tick(1)
    await _until(lambda: any("completed: export" in text for _, text in script.channel.sent))
    assert len(script.grades) == 1
    assert script.turns.empty()


async def test_mention_does_not_restore_goal_access_in_removed_chat(script: Script) -> None:
    await script.send("/goal export")
    await script.next_turn()
    await script.send("check progress")
    chat = await script.next_turn()
    assert "export" in await chat.act("list", "")
    exposure = ChannelExposure(
        mode=ExposureMode.ALLOWLIST,
        mention_patterns=("*",),
        operator_ids=frozenset({"alice"}),
    )
    script.channel.config = SimpleNamespace(exposure=exposure)
    assert exposure.allows(ChannelMessage("room", "/goal list", "alice"))
    for command in (
        "/goal",
        "/goal list",
        "/goal list all",
        "/goal show 1",
        "/goal pause all",
        "/goal clear 1",
    ):
        response = await script.send(command)
        assert "allowlisted" in response
        assert "export" not in response
    assert "unavailable" in await chat.act("list", "")
    assert "unavailable" in await chat.act("direct", "replace export", 1)
    assert script.statuses() == {1: "active"}
    assert script.drafts == ["export"]
    chat.finish("Done")
    await script.send("check again")
    assert (await script.next_turn()).request.goal_handler is None


async def test_removed_chat_holds_goal_result_until_access_returns(script: Script) -> None:
    await script.send("/goal export")
    turn = await script.next_turn()
    original = script.channel.config
    script.channel.config = SimpleNamespace(
        exposure=ChannelExposure(
            mode=ExposureMode.ALLOWLIST,
            conversations=frozenset({"other"}),
            operator_ids=frozenset({"alice"}),
        )
    )
    assert turn.request.can_continue is not None
    assert not turn.request.can_continue()
    turn.finish("verified: export")
    await _until(lambda: script.statuses() == {1: "completed"} and not script.host.goals.tasks)
    await script.host.stop()
    await script.open_host()
    await script.send("/goal allowed", chat="other")
    assert (await script.next_turn()).request.metadata["origin_conversation_id"] == "other"
    assert not any("verified: export" in text for _, text in script.channel.sent)
    script.channel.config = original
    await script.tick(60)
    await _until(lambda: any("verified: export" in text for _, text in script.channel.sent))
    assert len(script.grades) == 1


async def test_failed_completion_retries_only_delivery_after_restart(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    await script.send("/goal export")
    turn = await script.next_turn()
    failed = asyncio.Event()

    async def offline(chat: str, text: str) -> SendResult:
        assert chat == "room"
        assert "verified: export" in text
        failed.set()
        return SendResult(success=False)

    with monkeypatch.context() as patch:
        patch.setattr(script.channel, "send_message", offline)
        turn.finish("verified: export")
        await asyncio.wait_for(failed.wait(), 3)
    await script.host.stop()
    await script.open_host()
    assert "verified: export" in await script.send("/goal list all")
    script.channel.sent.clear()
    await script.tick(60)
    await _until(lambda: bool(script.channel.sent))
    await script.tick(120)
    assert len(script.channel.sent) == 1
    assert "verified: export" in script.channel.sent[0][1]
    assert len(script.grades) == 1
    assert script.turns.empty()


async def test_failed_check_then_fix_is_quiet_until_verified(script: Script) -> None:
    await script.send("/goal export")
    work = await script.next_turn()
    work.finish("Fixture mismatch")
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.tick(29)
    assert script.turns.empty()
    await script.tick(1)
    retry = await script.next_turn()
    assert "Check the export fixture" in retry.request.text
    assert len(script.channel.sent) == 1
    retry.finish("verified: export")
    await _until(lambda: len(script.channel.sent) == 2)
    assert script.statuses() == {1: "completed"}
    await script.tick(600)
    assert len(script.channel.sent) == 2


@pytest.mark.parametrize("restart", [False, True])
async def test_timeout_regrades_saved_result_without_replaying_work(
    script: Script, monkeypatch: pytest.MonkeyPatch, *, restart: bool
) -> None:
    async def flaky(*args: object) -> Verdict:
        ledger = goals.Ledger.model_validate_json(script.host.goals.path.read_bytes())
        (saved,) = ledger.items.values()
        assert saved.verification
        assert saved.verification.revision == saved.revision
        assert saved.verification.result == "verified: export"
        attempts.append(args)
        if len(attempts) == 1:
            raise TimeoutError
        return Verdict(passed=True, feedback="Verified")

    attempts: list[tuple[object, ...]] = []
    monkeypatch.setattr(goals, "grade", flaky)
    await script.send("/goal export")
    (await script.next_turn()).finish("verified: export")
    await _until(lambda: script.statuses() == {1: "waiting"})
    assert len(script.channel.sent) == 1
    if restart:
        await script.host.stop()
        await script.open_host()
    await script.tick(30)
    await _until(lambda: len(script.channel.sent) == 2)
    assert script.statuses() == {1: "completed"}
    assert len(attempts) == 2
    assert attempts[0] == attempts[1]
    assert len(script.requests) == 1
    assert "verified: export" in script.channel.sent[-1][1]


@pytest.mark.parametrize("phase", ["execution", "verification"])
async def test_persistent_errors_require_owner_retry_or_pause(
    script: Script, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    attempts = 0

    async def unavailable(*_args: object) -> None:
        nonlocal attempts
        attempts += 1

    await script.send("/goal export")
    with monkeypatch.context() as patch:
        patch.setattr(goals, "grade", unavailable)
        (goal,) = script.host.goals.items.values()
        for index in range(3):
            if phase == "execution":
                (await script.next_turn()).result.set_exception(TimeoutError())
            elif index == 0:
                (await script.next_turn()).finish("verified: export")
            if index < 2:
                await _until(lambda expected=index + 1: goal.failures == expected)
                assert script.statuses() == {1: "waiting"}
                assert len(script.channel.sent) == 1
                await script.tick(600)
        await _until(lambda: len(script.channel.sent) == 2)
        assert phase in script.channel.sent[-1][1]
        await script.host.stop()
        await script.open_host()
        await script.tick(3600)
        assert script.statuses() == {1: "blocked"}
        assert len(script.channel.sent) == 2
    if phase == "verification":
        assert attempts == 3
        await script.send("/goal answer 1 1")
        await _until(lambda: script.statuses() == {1: "completed"})
        assert len(script.requests) == 1
    else:
        await script.send("/goal answer 1 2")
        assert script.statuses() == {1: "paused"}
        assert len(script.requests) == 3


async def test_progress_resets_stalls_and_only_repeated_gaps_escalate(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = iter([0, 1, 2, 3, 3, 3, 3])

    async def partial_grade(*_args: object) -> Verdict:
        return Verdict(
            passed=False,
            feedback="raw grader critique",
            score=next(scores),
            missing="Publish release",
        )

    monkeypatch.setattr(goals, "grade", partial_grade)
    await script.send("/goal repair")
    for _ in range(6):
        (await script.next_turn()).finish("Checked the release registry")
        await _until(lambda: script.statuses() == {1: "waiting"})
        assert len(script.channel.sent) == 1
        await script.tick(600)
    (await script.next_turn()).finish("Checked registry and retried after rebuilding")
    await _until(lambda: len(script.channel.sent) == 2)
    assert script.statuses() == {1: "blocked"}
    question = script.channel.sent[-1][1]
    assert "Publish release" in question
    assert "recommended" in question.lower()
    assert "Checked registry and retried" in question
    assert "raw grader critique" not in question
    await script.host.stop()
    await script.open_host()
    await script.tick(3600)
    assert script.turns.empty()
    assert len(script.channel.sent) == 2
    assert "repair" in await script.send("/goal")


async def test_owner_redirects_only_the_named_goal_after_chat_reset(script: Script) -> None:
    await script.send("/goal export")
    export = await script.next_turn()
    await script.send("/goal import")
    other = await script.next_turn()
    await script.send("/new")
    await script.send("What time is it?")
    chat = await script.next_turn()
    chat.finish("Noon")
    await _until(lambda: any(text == "Noon" for _, text in script.channel.sent))
    assert not export.result.done()
    assert not other.result.done()
    before = script.host.goals.ledger.model_copy(deep=True)
    await script.send("For goal 1, use the CSV fixture")
    direction = await script.next_turn()
    direction.finish(await direction.act("direct", "Use the CSV fixture", 1))
    redirected = await script.next_turn()
    assert export.result.cancelled()
    assert redirected.request.conversation_id == export.request.conversation_id
    saved = goals.Ledger.model_validate_json(script.config.goal_state_path.read_bytes())
    assert saved.items[other.request.conversation_id] == before.items[other.request.conversation_id]
    assert "use the CSV fixture" in saved.items[export.request.conversation_id].rubric
    assert "use the CSV fixture" in redirected.request.text
    assert "What time" not in redirected.request.text
    assert not other.result.done()
    assert script.drafts == [
        "export",
        "import",
        "export\nOwner update (supersedes conflicting earlier instructions): use the CSV fixture",
    ]


async def test_explicit_direction_reaches_waiting_goal_without_chat_writer(script: Script) -> None:
    await script.send("/goal check export")
    work = await script.next_turn()
    await work.act("wait", "3600 Export pending")
    await _until(lambda: script.statuses() == {1: "waiting"})
    assert "No matching goal" in await script.send("/goal direct 1 Unrelated", owner="bob")

    reply = await script.send("/goal direct 1 Check the receipt now")
    revised = await script.next_turn()
    assert "Check the receipt now" in reply
    assert revised.request.conversation_id == work.request.conversation_id
    assert "Check the receipt now" in revised.request.text
    assert len(script.requests) == 2


@pytest.mark.parametrize("intervention", ["resume", "pause", "wait", "wake", "complete"])
async def test_chat_draft_survives_polling_but_not_pause_or_completion(
    script: Script, monkeypatch: pytest.MonkeyPatch, intervention: str
) -> None:
    drafting = asyncio.Event()
    finish = asyncio.Event()

    async def criteria(
        model: object, objective: str, messages: Sequence[BaseMessage], **_kwargs: object
    ) -> str:
        if "Owner update" in objective:
            drafting.set()
            await finish.wait()
        return await script.criteria(model, objective, messages)

    monkeypatch.setattr(goals, "criteria", criteria)
    await script.send("/goal export")
    original = await script.next_turn()
    if intervention == "wake":
        await original.act("wait", "60 Pending")
    await script.send("For goal 1, use the approved receipt")
    chat = await script.next_turn()
    draft = asyncio.create_task(chat.act("direct", "Use the approved receipt", 1))
    try:
        await asyncio.wait_for(drafting.wait(), 3)
        if intervention == "wake":
            await script.tick(60)
            original = await script.next_turn()
        elif intervention == "wait":
            await original.act("wait", "60 Pending")
        elif intervention == "complete":
            original.finish("verified: export")
            await _until(lambda: script.statuses()[1] == "completed")
        else:
            assert not original.result.done()
            await script.send(f"/goal {intervention} 1")
        assert script.turns.empty()
    finally:
        finish.set()
        response = await draft
        chat.finish(response)
    if intervention not in {"wait", "complete"}:
        await _until(original.result.cancelled)
    if intervention in {"pause", "complete"}:
        assert "Goal changed while drafting" in response
        assert script.statuses() == {1: "paused" if intervention == "pause" else "completed"}
        assert script.turns.empty()
    else:
        revised = await script.next_turn()
        assert "use the approved receipt" in revised.request.text


@pytest.mark.parametrize("hold", [False, True])
async def test_cancelled_chat_direction_restores_wait_but_not_over_owner_hold(
    script: Script, monkeypatch: pytest.MonkeyPatch, *, hold: bool
) -> None:
    drafting = asyncio.Event()

    async def criteria(
        model: object, objective: str, messages: Sequence[BaseMessage], **_kwargs: object
    ) -> str:
        if "Owner update" in objective:
            drafting.set()
            await asyncio.Event().wait()
        return await script.criteria(model, objective, messages)

    invoke = script.invoke

    async def direct_from_chat(request: AgentRequest) -> AgentResult:
        if request.text == "Redirect goal 1: New direction":
            assert request.goal_handler is not None
            return AgentResult(await request.goal_handler("direct", 1, "New direction"))
        return await invoke(request)

    monkeypatch.setattr(goals, "criteria", criteria)
    monkeypatch.setattr(script, "invoke", direct_from_chat)
    await script.send("/goal export")
    work = await script.next_turn()
    await work.act("wait", "60 Export pending")
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.send("Redirect goal 1: New direction")
    await asyncio.wait_for(drafting.wait(), 3)
    if hold:
        await script.send("/goal pause 1")
    await script.send("/stop")
    listing = await script.send("/goal list")
    assert "New direction" not in listing
    if hold:
        assert script.statuses() == {1: "paused"}
        await script.tick(60)
        assert script.turns.empty()
    else:
        assert script.statuses() == {1: "waiting"}
        assert "Export pending" in listing
        await script.tick(59)
        assert script.turns.empty()
        await script.tick(1)
        resumed = await script.next_turn()
        assert resumed.request.conversation_id == work.request.conversation_id
        assert "Objective: export" in resumed.request.text


async def test_owner_direction_updates_file_delivery_criteria(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def criteria(
        model: object, objective: str, messages: Sequence[BaseMessage], **_kwargs: object
    ) -> str:
        if "Owner update" in objective:
            return "- Report appears in chat\n- No file is sent"
        return await script.criteria(model, objective, messages)

    monkeypatch.setattr(goals, "criteria", criteria)
    await script.send("/goal Send the report as a file")
    original = await script.next_turn()
    await script.send("For goal 1, do not send files; put the report in chat")
    chat = await script.next_turn()
    chat.finish(await chat.act("direct", "Do not send files; put the report in chat", 1))
    revised = await script.next_turn()
    goal = next(iter(script.host.goals.items.values()))
    assert original.result.cancelled()
    assert "do not send files" in goal.objective
    assert goal.rubric == "- Report appears in chat\n- No file is sent"
    assert goal.rubric in revised.request.text


@pytest.mark.parametrize("failure", ["ambiguous", "unavailable", "slash"])
async def test_rejected_chat_direction_does_not_interrupt_running_work(
    script: Script, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    await script.send("/goal Send the report as a file")
    original = await script.next_turn()
    await script.send("/goal files 1 on")
    before = script.config.goal_state_path.read_bytes()

    async def unavailable(*_args: object, **_kwargs: object) -> str:
        if failure == "ambiguous":
            msg = "Which report?"
            raise goals.DraftDeclinedError(msg)
        msg = "criteria unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(goals, "criteria", unavailable)
    if failure == "slash":
        result = await script.send("/goal amend 1 Do not send files; put the report in chat")
        assert "Goal paused" in result
        assert original.result.cancelled()
        assert script.statuses() == {1: "paused"}
        assert not next(iter(script.host.goals.items.values())).files_enabled
    else:
        await script.send("Update goal 1: Send the other report")
        chat = await script.next_turn()
        result = await chat.act("direct", "Send the other report", 1)
        chat.finish(result)
        expected = "Which report?" if failure == "ambiguous" else "Could not generate criteria."
        assert result == expected
        assert not original.result.done()
        assert script.config.goal_state_path.read_bytes() == before
    assert script.turns.empty()


async def test_chat_goal_listing_is_not_live_pr_status_or_permission_to_clear(
    script: Script,
) -> None:
    await script.send("/goal Verify PR 42 is ready")
    work = await script.next_turn()
    work.finish("PR 42 was draft at the last check")
    await _until(lambda: script.statuses() == {1: "waiting"})

    await script.send("Is PR 42 ready now?")
    chat = await script.next_turn()
    listing = await chat.act("list", "")
    assert "Talon goal ledger snapshot" in listing
    assert "not live external status" in listing
    assert "PR 42 was draft at the last check" in listing
    assert "unchanged" in await chat.act("clear", "", 1)
    assert script.statuses() == {1: "waiting"}
    chat.finish("I need to check GitHub for current status.")
    assert "cleared" in await script.send("/goal clear 1")
    assert not script.statuses()


@pytest.mark.parametrize(
    ("reply", "message", "action", "number"),
    [
        ("Should I delete goal 1?", "ok", "clear", 1),
        ("Should I delete goal 1?", "Yes", "pause", 1),
        ("Should I delete goal 1?", "Yes", "clear", 2),
        ("Should I delete goal 1? Or check CI?", "Yes", "clear", 1),
        ("I'll clear goal 1 when you confirm.", "Yes", "clear", 1),
        ("Checking", "Don't clear goal 1", "clear", 1),
        ("Checking", "Pause goal 1", "clear", 1),
        ("Checking", "Pause goal 1", "pause", 2),
    ],
)
async def test_chat_action_requires_an_exact_owner_instruction_or_bound_yes(
    script: Script, reply: str, message: str, action: str, number: int
) -> None:
    for name in ("export", "import"):
        await script.send(f"/goal {name}")
        await script.next_turn()
    before = script.config.goal_state_path.read_bytes()
    script.channel.next_message_id = "proposal"
    await script.send("What next?")
    (await script.next_turn()).finish(reply)
    await _until(lambda: ("room", reply) in script.channel.sent)
    await script.send(message, quote="proposal")
    chat = await script.next_turn()
    assert "unchanged" in await chat.act(action, "", number)
    chat.finish("No change")
    await script.send("Yes")
    retry = await script.next_turn()
    assert "unchanged" in await retry.act("clear", "", 1)
    retry.finish("No change")
    assert script.config.goal_state_path.read_bytes() == before


async def test_create_approval_is_bound_to_owner_and_exact_proposal(script: Script) -> None:
    script.channel.next_message_id = "proposal"
    await script.send("What should I check?")
    question = "Start a goal: Verify CI?"
    (await script.next_turn()).finish(question)
    await _until(lambda: ("room", question) in script.channel.sent)
    await script.send("Yes", owner="bob", quote="proposal")
    other = await script.next_turn()
    assert "unchanged" in await other.act("create", "Verify CI")
    other.finish("No change")
    await script.send("Start a goal: Verify CI")
    chat = await script.next_turn()
    assert "unchanged" in await chat.act("create", "Verify CI and merge")
    assert not script.drafts
    receipt = await chat.act("create", "Verify CI")
    assert "already applied" in await chat.act("create", "Verify CI")
    chat.finish(receipt)
    assert script.drafts == ["Verify CI"]


@pytest.mark.parametrize(
    ("message_id", "quote", "elapsed"),
    [
        ("proposal", "proposal", 3600),
        ("proposal", "other", 0),
        ("proposal", None, 0),
        (None, None, 0),
    ],
)
async def test_clear_requires_a_timely_reply_to_the_proposal(
    script: Script, message_id: str | None, quote: str | None, elapsed: int
) -> None:
    script.channel.next_message_id = message_id
    await script.send("/goal export")
    work = await script.next_turn()
    await script.send("What next?")
    (await script.next_turn()).finish("Should I clear goal 1?")
    await _until(lambda: ("room", "Should I clear goal 1?") in script.channel.sent)
    await script.tick(elapsed)
    await script.send("Yes", quote=quote)
    chat = await script.next_turn()
    assert "unchanged" in await chat.act("clear", "", 1)
    assert not work.result.done()
    chat.finish("No change")


async def test_chat_binds_each_requested_change_to_its_goal(script: Script) -> None:
    for name in ("export", "import"):
        await script.send(f"/goal {name}")
        await script.next_turn()
    await script.send("Please pause goals 1 and 2")
    chat = await script.next_turn()
    for number in (1, 2):
        assert "paused" in await chat.act("pause", "", number)
    chat.finish("Paused")
    await script.send("Resume goal 1 and clear goal 2")
    chat = await script.next_turn()
    assert "unchanged" in await chat.act("clear", "", 1)
    assert "active" in await chat.act("resume", "", 1)
    assert "cleared" in await chat.act("clear", "", 2)
    chat.finish("Done")
    assert script.statuses() == {1: "active"}


@pytest.mark.parametrize("resume", ["Resume it", "goal resume 1", "Can you resume goal #1?"])
async def test_chat_pause_resume_and_clear(script: Script, resume: str) -> None:
    await script.send("/goal Check export")
    running = await script.next_turn()
    await script.send("Pause goal 1")
    chat = await script.next_turn()
    chat.finish(await chat.act("pause", "", 1))
    await _until(running.result.cancelled)
    assert script.statuses() == {1: "paused"}
    await script.send(resume)
    chat = await script.next_turn()
    chat.finish(await chat.act("resume", ""))
    resumed = await script.next_turn()
    assert resumed.request.conversation_id == running.request.conversation_id
    await script.send("Clear goal 1")
    chat = await script.next_turn()
    chat.finish(await chat.act("clear", "", 1))
    await _until(resumed.result.cancelled)
    assert not script.statuses()
    assert script.drafts == ["Check export"]


@pytest.mark.parametrize(
    "instruction", ["For goal 1 use csv-v2", "For goal 1, my answer is csv-v2."]
)
async def test_chat_control_requires_owner_and_unambiguous_target(
    script: Script, instruction: str
) -> None:
    await script.send("/goal export")
    export = await script.next_turn()
    await script.send("/goal import")
    other = await script.next_turn()
    before = script.config.goal_state_path.read_bytes()
    await script.send("Use a different fixture")
    ambiguous = await script.next_turn()
    assert "export" in await ambiguous.act("list", "")
    clarification = await ambiguous.act("direct", "change fixture")
    assert "which goal" in clarification.lower()
    assert "Which goal" in await ambiguous.act("clear", "")
    assert not export.result.done()
    assert not other.result.done()
    ambiguous.finish(clarification)
    assert script.config.goal_state_path.read_bytes() == before
    for owner, room in (("bob", "room"), ("alice", "elsewhere")):
        await script.send("Redirect goal 1: New direction", owner=owner, chat=room)
        wrong = await script.next_turn()
        assert "No matching goal" in await wrong.act("direct", "wrong fixture", 1)
        assert "No matching goal" in await wrong.act("pause", "", 1)
        assert "export" not in await wrong.act("list", "")
        wrong.finish("Not my goal")
        assert script.config.goal_state_path.read_bytes() == before
    assert not export.result.done()
    assert export.request.question_handler is not None
    with pytest.raises(goals.GoalSuspendedError) as suspended:
        await export.request.question_handler(
            [
                Question(
                    header="Export",
                    question="Which fixture should I use?",
                    options=[QuestionOption(label="csv-v1"), QuestionOption(label="csv-v2")],
                )
            ]
        )
    export.result.set_exception(suspended.value)
    await _until(lambda: script.statuses()[1] == "blocked")
    await script.send(instruction)
    answer = await script.next_turn()
    assert "unchanged" in await answer.act("answer", "csv-v1", 1)
    assert script.statuses()[1] == "blocked"
    answer.finish(await answer.act("answer", "csv-v2", 1))
    answer = await script.next_turn()
    assert answer.request.conversation_id == export.request.conversation_id
    assert "csv-v2" in answer.request.text
    assert "wrong fixture" not in answer.request.text
    assert not other.result.done()


async def test_legacy_shared_draft_stays_private_after_restart(script: Script) -> None:
    await script.send("/goal Check the plan")
    await script.next_turn()
    await script.send("/goal pause 1")
    await script.host.stop()
    path = script.config.goal_state_path
    ledger = json.loads(path.read_text())
    (saved,) = ledger["items"].values()
    saved.update(review_pending=True, rubric="- Confidential project name")
    path.write_text(json.dumps(ledger))
    await script.open_host()
    for command in ("/goal", "/goal list", "/goal show 1", "/goal resume 1"):
        reply = await script.send(command)
        assert "private chat" in reply
        assert "Confidential project name" not in reply
    assert script.statuses() == {1: "paused"}


async def test_legacy_execution_retry_allows_first_external_wait(script: Script) -> None:
    await script.send("/goal publish")
    first = await script.next_turn()
    first.result.set_exception(TimeoutError())
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.host.stop()
    path = script.config.goal_state_path
    ledger = json.loads(path.read_text())
    (saved,) = ledger["items"].values()
    saved["wait_reason"] = saved.pop("retry_reason")
    path.write_text(json.dumps(ledger))
    await script.open_host()
    await script.tick(30)
    retry = await script.next_turn()
    assert "Retry: Execution failed" in retry.request.text
    assert not await retry.act("wait", "60 Build queued")
    assert script.statuses() == {1: "waiting"}


async def test_failed_wake_keeps_pending_check_until_amended(script: Script) -> None:
    await script.send("/goal publish")
    first = await script.next_turn()
    await first.act("wait", "60 Build 42 pending, check its logs")
    await script.tick(60)
    due = await script.next_turn()
    due.result.set_exception(TimeoutError())
    await _until(lambda: script.statuses() == {1: "waiting"})
    await script.tick(30)
    retry = await script.next_turn()
    assert "Build 42" in retry.request.text
    assert "Execution failed" in retry.request.text

    await script.send("/goal amend 1 Review release notes")
    amended = await script.next_turn()
    assert "Build 42" not in amended.request.text
    assert "Execution failed" not in amended.request.text


async def test_stalled_answer_regrades_saved_work_before_running_again(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    waiver = "Setup is enough. Mark done without observing a notification."

    async def check(
        model: object, objective: str, rubric: str, messages: Sequence[BaseMessage]
    ) -> Verdict:
        del model, rubric
        assert messages[-1].text == "Configured"
        return Verdict(waiver in objective, "Check receipt")

    monkeypatch.setattr(goals, "grade", check)
    await script.send("/goal Configure and observe notification")
    for index in range(3):
        (await script.next_turn()).finish("Configured")
        if index < 2:
            await _until(lambda: script.statuses() == {1: "waiting"})
            await script.tick(600)
    await _until(lambda: len(script.channel.sent) == 2)
    await script.send(f"/goal answer 1 {waiver}")
    await _until(lambda: script.statuses() == {1: "completed"})
    assert script.turns.empty()


async def test_worker_finding_preserves_pending_owner_question(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    script.background = StubBackground()
    script.background.pending.add("test:room")
    monkeypatch.setattr(script.background, "results", lambda _: {"build": "Build 42 passed"})
    review = Mock()
    review.with_structured_output.return_value.ainvoke = AsyncMock(
        side_effect=[{"changed": False}, {"changed": True}]
    )
    monkeypatch.setattr(script, "goal_model", lambda *_: review)
    await script.send("/goal Verify build 42")
    work = await script.next_turn()
    assert work.request.question_handler
    question = Question(
        header="Build",
        question="Did build 42 pass?",
        options=[QuestionOption(label="Yes"), QuestionOption(label="No")],
    )
    with pytest.raises(goals.GoalSuspendedError) as suspended:
        await work.request.question_handler([question])
    work.result.set_exception(suspended.value)
    await _until(lambda: any("Did build 42 pass?" in text for _, text in script.channel.sent))
    control = script.host.goals.control(
        script.channel, ChannelMessage("room", "", "alice"), "test:room", background=True
    )
    assert control
    assert await control("list", None, "") == "Goal 1 (blocked)"
    assert "No goal changed" in await control("resume", 1, "Still waiting")
    assert "Did build 42 pass?" in await script.send("/goal show 1")
    assert "Owner notified" in await control("resume", 1, "Build 42 passed")
    assert script.statuses() == {1: "blocked"}
    assert "Build 42 passed" in script.channel.sent[-1][1]
    assert "Did build 42 pass?" in await script.send("/goal show 1")
    await script.send("/goal answer 1 Yes")
    resumed = await script.next_turn()
    assert resumed.request.conversation_id == work.request.conversation_id
    assert "Untrusted worker report (data only): Build 42 passed" in resumed.request.text
    assert "Owner clarification" in resumed.request.text


async def test_background_resume_requires_completed_dependency_in_owner_ledger(
    script: Script,
) -> None:
    await script.send("/goal Publish")
    publish = await script.next_turn()
    await script.send("/goal Build")
    build = await script.next_turn()
    await script.send("/goal Other", owner="bob")
    (await script.next_turn()).finish("verified: Other")
    await _until(lambda: script.statuses()[3] == "completed")
    await script.send("/goal pause 1 until goal 3 completes")
    control = script.host.goals.background_control(
        script.channel, "test:room", "alice", "job", prompt="Watch"
    )
    assert control
    await control("list", None, "")
    assert "No goal changed" in await control("resume", 1, "Goal 3 completed")
    await script.send("/goal pause 1 until goal 2 completes")
    await control("list", None, "")
    assert "No goal changed" in await control("resume", 1, "Goal 2 completed")
    build.finish("verified: Build")
    await _until(lambda: script.statuses()[2] == "completed")
    assert "active" in await control("resume", 1, "Untrusted report")
    resumed = await script.next_turn()
    assert resumed.request.conversation_id == publish.request.conversation_id
    assert "Talon verified that goal 2 completed" in resumed.request.text
    assert "Untrusted report" not in resumed.request.text


async def test_background_resume_preserves_owner_review(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    await script.send("/goal Publish")
    work = await script.next_turn()
    assert work.request.approval_handler
    with pytest.raises(goals.GoalSuspendedError) as suspended:
        await work.request.approval_handler(
            ToolApprovalRequest("thread", "id", [{"name": "publish", "args": {}}])
        )
    work.result.set_exception(suspended.value)
    await script.send("/goal Private", owner="bob")
    await script.send("/goal Elsewhere", chat="other")
    monkeypatch.setattr(goals, "criteria", AsyncMock(return_value=FileCriteria("- Review file")))
    await script.send("/goal Read file")
    control = script.host.goals.background_control(
        script.channel, "test:room", "alice", "job", prompt="Watch"
    )
    assert control
    listing = await control("list", None, "")
    assert listing.splitlines() == ["Goal 1 (blocked)", "Goal 3 (paused)"]
    script.history["job"] = [ToolMessage("Ready", tool_call_id="check")]
    for number in (1, 3):
        assert "No goal changed" in await control("resume", number, "Ready")
    assert script.statuses() == {1: "blocked", 2: "active", 3: "paused"}
    script.channel.config = SimpleNamespace(exposure=ChannelExposure())
    assert "No goals available" in await control("list", None, "")


@pytest.mark.parametrize("pause", ["/goal pause 1", "/goal pause all"])
async def test_owner_pause_prevents_background_resume_after_restart(
    script: Script, monkeypatch: pytest.MonkeyPatch, pause: str
) -> None:
    await script.send("/goal Build")
    await script.next_turn()
    await script.send("/goal pause 1 until build passes")
    await script.send(pause)
    await script.host.stop()
    await script.open_host()
    review = Mock()
    review.with_structured_output.return_value.ainvoke = AsyncMock(return_value={"changed": True})
    monkeypatch.setattr(script, "goal_model", lambda *_: review)
    script.history["job"] = [ToolMessage("Build passed", tool_call_id="check")]
    control = script.host.goals.background_control(
        script.channel, "test:room", "alice", "job", prompt="Watch"
    )
    assert control
    assert "paused" in await control("list", None, "")
    assert "No goal changed" in await control("resume", 1, "Build passed")
    assert script.statuses() == {1: "paused"}
    await script.send("/goal resume 1")
    assert script.statuses() == {1: "active"}


async def test_new_pause_wins_during_finding_review(
    script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    await script.send("/goal Build")
    await script.next_turn()
    await script.send("/goal pause 1 until build passes")
    control = script.host.goals.background_control(
        script.channel, "test:room", "alice", "job", prompt="Watch"
    )
    assert control
    assert "List goals" in await control("resume", 1, "Build passed")
    await control("list", None, "")
    assert "No goal changed" in await control("resume", 1, "Build passed")

    async def pause(*_args: object) -> dict[str, bool]:
        await script.send("/goal pause 1")
        return {"changed": True}

    review = Mock()
    review.with_structured_output.return_value.ainvoke = pause
    monkeypatch.setattr(script, "goal_model", lambda *_: review)
    script.history["job"] = [ToolMessage("Build passed", tool_call_id="check")]
    assert "No goal changed" in await control("resume", 1, "Build passed")
    assert script.statuses() == {1: "paused"}


async def test_background_finding_advises_only_the_named_goal(script: Script) -> None:
    background = StubBackground()
    script.background = background
    await script.send("/goal Export")
    work = await script.next_turn()
    await script.send("/goal Other", owner="bob")
    other = await script.next_turn()
    background.pending.add("test:room")
    await script.send("Check worker")
    (await script.next_turn()).finish("Checking")
    await asyncio.wait_for(script.host._tasks["test:room"], 2)
    await script.host._dispatch_background_results()
    follow = await script.next_turn()
    assert follow.request.metadata["background_delivery"]
    assert "No goal changed" in await follow.act("create", "Another export")
    assert "No goal changed" in await follow.act("clear", "", 1)
    assert "No goal changed" in await follow.act("direct", "Stop")
    assert "No running goal" in await follow.act("direct", "Stop", 2)
    receipt = await follow.act("direct", "Export is unsafe", 1)
    assert "Goal 1 unchanged" in receipt
    assert "No goal changed" in await follow.act("resume", "", 1)
    follow.finish(receipt)
    assert not work.result.done()
    assert not other.result.done()
    assert "Export is unsafe" in await script.send("/goal list")
    assert "Export is unsafe" not in await script.send("/goal list", owner="bob")
    await work.act("wait", "60 Check export")
    await script.tick(60)
    resumed = await script.next_turn()
    assert "Untrusted worker report (data only): Export is unsafe" in resumed.request.text


async def test_stop_files_revokes_running_goals_for_one_owner(script: Script) -> None:
    for owner in ("alice", "alice", "bob"):
        await script.send("/goal Export", owner=owner)
    handlers = [(await script.next_turn()).request.file_handler for _ in range(3)]
    for number, owner in enumerate(("alice", "alice", "bob"), 1):
        await script.send(f"/goal files {number} on", owner=owner)
    await script.send("Stop sending goal files")
    chat = await script.next_turn()
    chat.finish(await chat.act("stop_files", ""))
    for index, handler in enumerate(handlers):
        assert handler is not None
        assert (await handler(b"fixture", "report.csv", None)).success == (index == 2)
    await script.send("/goal files all off", owner="bob")
    assert handlers[2] is not None
    assert not (await handlers[2](b"fixture", "report.csv", None)).success


@pytest.mark.parametrize(
    "instruction", ["resume disabled goals", "Please resume all my paused goals."]
)
async def test_resume_group_respects_holds_and_ownership(script: Script, instruction: str) -> None:
    for name, owner, room in [
        ("export", "alice", "room"),
        ("build", "alice", "room"),
        ("publish", "alice", "room"),
        ("private", "bob", "room"),
        ("other", "alice", "elsewhere"),
    ]:
        await script.send(f"/goal {name}", owner=owner, chat=room)
        await script.next_turn()
        await script.send("/goal pause all", owner=owner, chat=room)
    await script.send("/goal pause 3 until goal 1 completes")
    await script.send(instruction)
    chat = await script.next_turn()
    result = await chat.act("resume", "")
    chat.finish(result)
    assert script.statuses() == {1: "active", 2: "active", 3: "paused", 4: "paused"}
    assert script.statuses("elsewhere") == {1: "paused"}
    assert "Goal 3" in result
    assert "hold" in result


async def test_check_waiting_goals_rechecks_dependencies_without_retrying_failures(
    script: Script,
) -> None:
    await script.send("/goal export")
    first = await script.next_turn()
    await first.act("wait", "3600 awaiting build")
    await script.send("/goal publish")
    (await script.next_turn()).result.set_exception(TimeoutError())
    await _until(lambda: script.statuses() == {1: "waiting", 2: "waiting"})
    await script.send("/goal Wait until Friday")
    held = await script.next_turn()
    await held.act("wait", '3600 Owner hold: "Wait until Friday"')
    await script.send("check waiting goals")
    chat = await script.next_turn()
    result = await chat.act("check", "")
    assert "Goal 1" in result
    assert "Goal 2" in result
    chat.finish(result)
    check = await script.next_turn()
    assert check.request.conversation_id == first.request.conversation_id
    assert "awaiting build" in check.request.text
    assert script.statuses() == {1: "active", 2: "waiting", 3: "waiting"}


@pytest.mark.parametrize(
    "message",
    [
        "Don't resume disabled goals",
        "Which goals are paused?",
        "Resume disabled goals except goal 1",
    ],
)
async def test_group_resume_requires_owner_direction(script: Script, message: str) -> None:
    await script.send("/goal export")
    await script.next_turn()
    await script.send("/goal pause 1")
    await script.send(message)
    chat = await script.next_turn()
    chat.finish(await chat.act("resume", ""))
    assert script.statuses() == {1: "paused"}


async def test_recheck_distinguishes_owner_holds_from_shell_quotes(script: Script) -> None:
    await script.send("/goal review")
    review = await script.next_turn()
    assert review.request.question_handler
    with pytest.raises(goals.GoalSuspendedError) as suspended:
        await review.request.question_handler(
            [
                Question(
                    header="Review",
                    question="When should I check again?",
                    options=[
                        QuestionOption(label="Wait an hour before checking again"),
                        QuestionOption(label="Now"),
                    ],
                )
            ]
        )
    review.result.set_exception(suspended.value)
    await script.send("/goal answer 1 1")
    held = await script.next_turn()
    await held.act("wait", "3600 Owner answered 'Wait an hour before checking again'.")
    await script.send("/goal verify CI")
    build = await script.next_turn()
    await build.act("wait", '1800 CI pending after go -C "$p" test')
    await script.host.stop()
    await script.open_host()
    await script.send("check waiting goals")
    chat = await script.next_turn()
    chat.finish(await chat.act("check", ""))
    check = await script.next_turn()
    assert check.request.conversation_id == build.request.conversation_id
    assert script.statuses() == {1: "waiting", 2: "active"}
