from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ToolApprovalRequest,
)
from deepagents_talon.questions import Question, QuestionOption
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, _config

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    from langchain_core.messages import BaseMessage


class Chat(RecordingChannel):
    config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"alice", "bob"})))

    async def say(
        self, chat: str, text: str, sender: str = "alice", *, quote: str | None = None
    ) -> None:
        assert self.handler is not None
        metadata = {"quoted_message_id": quote} if quote else {}
        await self.handler(ChannelMessage(chat, text, sender_id=sender, metadata=metadata))

    def prompts(self, chat: str, marker: str) -> list[str]:
        return [text for target, text in self.sent if target == chat and marker in text]


class Agent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[tuple[str, str]] = []
        self.executed: list[str] = []

    def goal_model(self, model: str | None, effort: str | None) -> object:
        return model, effort

    async def goal_snapshot(self, conversation_id: str) -> list[BaseMessage]:
        assert conversation_id
        return []

    async def invoke(self, request: AgentRequest) -> AgentResult:
        if request.metadata.get("trigger") != "goal":
            return AgentResult(text="")
        self.requests.append(request)
        if request.goal_resume or "publish report" in request.text:
            assert request.approval_handler is not None
            thread = request.conversation_id
            decision = await request.approval_handler(
                ToolApprovalRequest(
                    thread,
                    f"interrupt-{thread}",
                    [{"name": "send_report", "args": {"to": "accounting"}}],
                )
            )
            self.decisions.append((thread, decision))
            if decision == "approve":
                self.executed.append(thread)
        elif "choose storage" in request.text and "Postgres" not in request.text:
            assert request.question_handler is not None
            await request.question_handler(
                [
                    Question(
                        header="Storage",
                        question="Which database?",
                        options=[
                            QuestionOption(label="SQLite"),
                            QuestionOption(label="Postgres", recommended=True),
                        ],
                    )
                ]
            )
        elif "select region" in request.text and "eu-west" not in request.text:
            assert request.goal_handler is not None
            await request.goal_handler("block", None, "Which region?")
        return AgentResult(text="Checked the selected outcome.")


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch) -> Chat:
    monkeypatch.setattr(
        "deepagents_talon.goals.criteria", AsyncMock(return_value="- Verify outcome")
    )
    monkeypatch.setattr("deepagents_talon.goals.grade", AsyncMock(return_value=(True, "Verified")))
    return Chat()


@asynccontextmanager
async def running(tmp_path: Path, chat: Chat) -> AsyncGenerator[tuple[TalonHost, Agent]]:
    agent = Agent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[chat])
    await host.start()
    try:
        yield host, agent
    finally:
        await host.stop()


async def until(ready: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not ready():  # noqa: ASYNC110  # The host exposes no goal delivery event.
            await asyncio.sleep(0)


async def test_owner_queue_survives_restart_with_deferred_question_and_pending_approval(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (host, agent):
        await chat.say("db", "/goal choose storage")
        await until(lambda: bool(chat.prompts("db", "Which database?")))
        question = chat.prompts("db", "Which database?")[0]
        assert "recommended" in question.lower()
        assert question.index("Postgres") < question.index("SQLite")
        db_thread = agent.requests[0].conversation_id

        await chat.say("report", "/goal publish report")
        await until(lambda: sum(g.attention is not None for g in host.goals.items.values()) == 2)
        report_thread = agent.requests[1].conversation_id
        assert not chat.prompts("report", "send_report")
        await chat.say("db", "/goal defer", "bob")
        assert not chat.prompts("report", "send_report")
        chat.next_message_id = "approval"
        await chat.say("db", "/goal defer")
        await until(lambda: bool(chat.prompts("report", "send_report")))
        assert "accounting" in chat.prompts("report", "send_report")[0]
        assert not agent.decisions

    chat.sent.clear()
    async with running(tmp_path, chat) as (_, agent):
        await chat.say("db", "/goal")
        assert chat.prompts("db", "Which database?")
        await chat.say("db", "/goal answer 1 Postgres", "bob")
        await chat.say("report", "/goal answer 1 Postgres")
        await chat.say("report", "approve", "bob", quote="approval")
        await chat.say("db", "approve", quote="approval")
        await chat.say("report", "deny", quote="approval")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [(report_thread, "reject")]
        assert not agent.executed
        assert [r.conversation_id for r in agent.requests] == [report_thread]
        assert not chat.prompts("report", "send_report")
        await chat.say("db", "/goal answer 1 Postgres")
        await until(lambda: len(agent.requests) == 2)
        assert agent.requests[-1].conversation_id == db_thread
        assert "Postgres" in agent.requests[-1].text


async def test_restart_preserves_queue_order_without_reposting(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "question"
        await chat.say("db", "/goal choose storage")
        await until(lambda: bool(chat.prompts("db", "Which database?")))
        await chat.say("report", "/goal publish report")
        await until(lambda: sum(g.status == "blocked" for g in host.goals.items.values()) == 2)
        db, report = [request.conversation_id for request in agent.requests]

    async with running(tmp_path, chat) as (_, agent):
        # A different owner's prompt proves the scheduler has run after recovery.
        await chat.say("other", "/goal select region", "bob")
        await until(lambda: bool(chat.prompts("other", "Which region?")))
        assert len(chat.prompts("db", "Which database?")) == 1
        assert not chat.prompts("report", "send_report")
        chat.next_message_id = "approval"
        await chat.say("db", "/goal defer")
        await until(lambda: bool(chat.prompts("report", "send_report")))
        assert not agent.decisions

    async with running(tmp_path, chat) as (_, agent):
        await chat.say("db", "1", quote="question")
        await until(lambda: bool(agent.requests))
        assert [request.conversation_id for request in agent.requests] == [db]
        assert "Postgres" in agent.requests[0].text
        assert not agent.decisions
        await chat.say("report", "approve", quote="approval")
        await until(lambda: bool(agent.executed))
        assert agent.executed == [report]
        assert len(chat.prompts("report", "send_report")) == 1
        assert len(chat.prompts("db", "Which database?")) == 1
        assert len(chat.prompts("other", "Which region?")) == 1


async def test_independent_owners_and_cross_chat_answer_routing(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (host, agent):
        await chat.say("one", "/goal choose storage")
        await until(lambda: bool(chat.prompts("one", "Which database?")))
        await chat.say("two", "/goal select region")
        await until(lambda: sum(g.attention is not None for g in host.goals.items.values()) == 2)
        await chat.say("three", "/goal select region", "bob")
        await until(lambda: bool(chat.prompts("three", "Which region?")))
        assert not chat.prompts("two", "Which region?")
        await chat.say("three", "/goal answer 1 eu-west", "bob")
        await until(lambda: len(agent.requests) == 4)
        assert agent.requests[3].conversation_id == agent.requests[2].conversation_id
        assert "eu-west" in agent.requests[3].text
        assert not chat.prompts("two", "Which region?")
        await chat.say("one", "/goal answer 1 1")
        await until(lambda: len(agent.requests) == 5 and bool(chat.prompts("two", "Which region?")))
        assert agent.requests[4].conversation_id == agent.requests[0].conversation_id
        assert "Postgres" in agent.requests[4].text
        assert "eu-west" not in agent.requests[4].text


async def test_deferring_approval_exposes_question_without_authorizing_tool(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (host, agent):
        await chat.say("one", "/goal publish report")
        await until(lambda: bool(chat.prompts("one", "send_report")))
        await chat.say("two", "/goal select region")
        await until(lambda: sum(g.attention is not None for g in host.goals.items.values()) == 2)
        assert not chat.prompts("two", "Which region?")
        await chat.say("one", "/goal defer")
        await until(lambda: bool(chat.prompts("two", "Which region?")))
        await chat.say("two", "/goal answer 1 eu-west")
        await until(lambda: len(agent.requests) == 3)
        assert agent.requests[-1].conversation_id == agent.requests[1].conversation_id
        assert not agent.decisions
        assert not agent.executed


async def test_non_decision_explains_approval_without_replacing_prompt(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "original"
        await chat.say("room", "/goal publish report")
        await until(lambda: bool(chat.prompts("room", "send_report")))
        code = chat.sent[-1][1].split(" approve`")[0].rsplit("`", 1)[-1]
        chat.next_message_id = "hint"
        for text, quote in [("What does this publish?", "original"), (f"{code} yes please", None)]:
            before = len(chat.sent)
            await chat.say("room", text, quote=quote)
            assert len(chat.sent) == before + 1
            hint = chat.sent[-1][1]
            assert f"{code} approve" in hint
            assert f"{code} deny" in hint
            assert "send_report" not in hint
        await chat.say("room", "approve", quote="hint")
        assert not agent.decisions
        await chat.say("room", "deny", quote="original")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [(agent.requests[0].conversation_id, "reject")]
        assert not agent.executed


@pytest.mark.parametrize("via_reaction", [True, False])
async def test_approval_binds_to_original_prompt_even_after_clear(
    tmp_path: Path, chat: Chat, *, via_reaction: bool
) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "old"
        await chat.say("room", "/goal publish report A")
        await until(lambda: bool(chat.prompts("room", "send_report")))
        await chat.say("room", "/goal publish report B")
        await until(lambda: sum(g.attention is not None for g in host.goals.items.values()) == 2)
        assert len(chat.prompts("room", "send_report")) == 1
        chat.next_message_id = "current"
        await chat.say("room", "/goal clear 1")
        await until(lambda: len(chat.prompts("room", "send_report")) == 2)
        await chat.say("room", "approve", quote="old")
        await chat.receive_reaction(
            "\U0001f44d", conversation_id="room", message_id="old", sender_id="alice"
        )
        await chat.receive_reaction(
            "\U0001f44d", conversation_id="room", message_id="current", sender_id="bob"
        )
        await chat.receive_reaction(
            "unrelated", conversation_id="room", message_id="current", sender_id="alice"
        )
        assert not agent.decisions
        if via_reaction:
            await chat.receive_reaction(
                "\U0001f44d", conversation_id="room", message_id="current", sender_id="alice"
            )
        else:
            await chat.say("room", "approve", quote="current")
        await until(lambda: bool(agent.decisions))
        thread = agent.requests[1].conversation_id
        assert agent.decisions == [(thread, "approve")]
        assert agent.executed == [thread]
        assert agent.requests[-1].goal_resume
