from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_talon.channels.base import ChannelExposure, ExposureMode
from deepagents_talon.goal_grading import Verdict
from deepagents_talon.goal_tools import goal_scope, manage_goal
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    SendResult,
    ToolApprovalRequest,
)
from deepagents_talon.pairing import PairingStore, SenderPairing
from deepagents_talon.questions import Answer, Question, QuestionOption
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

    async def ask(self, text: str, chat: str = "room") -> str:
        before = len(self.prompts(chat, "Agent: "))
        await self.say(chat, text)
        await until(lambda: len(self.prompts(chat, "Agent: ")) > before)
        return self.prompts(chat, "Agent: ")[-1]

    def prompts(self, chat: str, marker: str) -> list[str]:
        return [text for target, text in self.sent if target == chat and marker in text]


class Agent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.decisions: list[tuple[str, str]] = []
        self.executed: list[str] = []
        self.answers: list[tuple[Answer, ...] | None] = []
        self.questions: dict[str, list[Question]] = {}
        self.selections: list[dict[str, object]] = []
        self.instruction = ""

    async def discard_private(self, conversation_id: str) -> None:
        assert conversation_id

    def goal_model(self, model: str | None, effort: str | None) -> object:
        return model, effort

    async def goal_snapshot(self, conversation_id: str) -> list[BaseMessage]:
        assert conversation_id
        return []

    async def invoke(self, request: AgentRequest) -> AgentResult:
        if request.metadata.get("trigger") != "goal":
            return await self._main(request)
        self.requests.append(request)
        for objective in list(self.questions):
            if objective in request.text:
                assert request.question_handler is not None
                await request.question_handler(self.questions.pop(objective))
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
            assert request.question_handler is not None
            await request.question_handler(
                [
                    Question(
                        header="Deployment",
                        question="Which region?",
                        options=[QuestionOption(label="eu-west"), QuestionOption(label="us-east")],
                    )
                ]
            )
        return AgentResult(text="Checked the selected outcome.")

    async def _main(self, request: AgentRequest) -> AgentResult:
        actions = {
            "we want to use gh for all of them": {"action": "answer_queue"},
            "What's next?": {"action": "queue"},
            "Let's skip this one": {"action": "defer"},
            "Use gh for goals 1 and 2": {"action": "answer_queue"},
            "Use 3 for goals 1 and 2": {"action": "answer_queue"},
            "3 for goals 1 and 2": {"action": "answer_queue"},
            "Option 3 for goals 1 and 2": {"action": "answer_queue"},
            "Use 2 for goals 1 and 2": {"action": "answer_queue"},
            "For goals 1, 2": {"action": "answer_queue"},
            "For goals 1 and 2, pick option 1": {"action": "answer_queue"},
            "Resume the blocked goals": {"action": "resume"},
            "Send me the questions": {"action": "ask"},
            "Ask about storage again": {"action": "ask", "goal_id": 1},
            "Walk me through region then storage": {"action": "ask", "goal_ids": [2, 1]},
            "Send the approval again": {"action": "ask", "goal_id": 3},
            "Take goal 1 next": {"action": "prioritize", "goal_id": 1},
        }
        if request.text == "What's blocked?":
            return AgentResult(text="Agent: **Goals 1 and 2** need gh. **Goal 3** needs a review.")
        if request.text not in actions and request.text.startswith(
            ("Use ", "Allow ", "CSV ", "yes", "For ", "Option ", "1 for ")
        ):
            with goal_scope(request.goal_handler):
                if self.instruction != request.text:
                    self.instruction = request.text
                    self.selections.clear()
                    queue = await manage_goal.ainvoke({"action": "queue"})
                    for number, key in re.findall(r"Goal (\d+) \[question (\w+)\]", queue):
                        self.selections.append(
                            {
                                "goal_id": int(number),
                                "question_id": key,
                                "choice": 2 if number == "2" else 1,
                            }
                        )
                result = await manage_goal.ainvoke(
                    {"action": "answer_queue", "answers": self.selections}
                )
                return AgentResult(text="Agent: " + result)
        if request.text in actions:
            with goal_scope(request.goal_handler):
                return AgentResult(
                    text="Agent: " + await manage_goal.ainvoke(actions[request.text])
                )
        if request.text == "ask me":
            assert request.question_handler is not None
            answers = await request.question_handler(
                [
                    Question(
                        header="Format",
                        question="Which format?",
                        options=[QuestionOption(label=label) for label in ("PDF", "CSV", "Skip")],
                    )
                ]
            )
            self.answers.append(answers)
        elif request.text == "request approval":
            assert request.approval_handler is not None
            decision = await request.approval_handler(
                ToolApprovalRequest(
                    request.conversation_id, "main-interrupt", [{"name": "publish", "args": {}}]
                )
            )
            self.decisions.append((request.conversation_id, decision))
        return AgentResult(text="")


@pytest.fixture
def chat(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Chat:
    monkeypatch.setattr(
        "deepagents_talon.goals.criteria", AsyncMock(return_value="- Verify outcome")
    )
    monkeypatch.setattr(
        "deepagents_talon.goals.grade",
        AsyncMock(return_value=Verdict(passed=True, feedback="Verified")),
    )
    return Chat(getattr(request, "param", "test"))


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
            await asyncio.sleep(0.01)  # Let the SQLite worker run between polls.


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
        control = host.goals.control(
            chat, ChannelMessage("report", "Approve it", "alice"), "test:report"
        )
        assert control is not None
        assert "original tool approval" in await control("answer", 1, "approve")
        assert not agent.decisions

    chat.sent.clear()
    async with running(tmp_path, chat) as (_, agent):
        await chat.say("db", "/goal")
        assert chat.prompts("db", "Which database?")
        assert not chat.prompts("db", "Postgres")
        await chat.say("db", "/goal show 1")
        assert "Deferred" in chat.sent[-1][1]
        assert "Postgres" in chat.sent[-1][1]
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


@pytest.mark.parametrize(
    ("objective", "prompt"),
    [("publish report", "send_report"), ("choose storage", "Which database?")],
)
@pytest.mark.parametrize(
    "exposure",
    [
        ChannelExposure(operator_ids=frozenset({"bob"})),
        ChannelExposure(
            mode=ExposureMode.ALLOWLIST,
            conversations=frozenset({"other"}),
            operator_ids=frozenset({"alice", "bob"}),
        ),
    ],
    ids=["owner-removed", "room-removed"],
)
async def test_queued_prompt_requires_current_access_after_restart(
    tmp_path: Path, chat: Chat, objective: str, prompt: str, exposure: ChannelExposure
) -> None:
    async with running(tmp_path, chat) as (host, _):
        await chat.say("main", "ask me")
        await until(lambda: bool(chat.prompts("main", "Which format?")))
        await chat.say("room", f"/goal {objective}")
        await until(lambda: any(g.status == "blocked" for g in host.goals.items.values()))
        assert not chat.prompts("room", prompt)

    chat.config = SimpleNamespace(exposure=exposure)
    async with running(tmp_path, chat):
        await chat.say("other", "/goal select region", "bob")
        await until(lambda: bool(chat.prompts("other", "Which region?")))
        assert not chat.prompts("room", prompt)


@pytest.mark.parametrize(
    "metadata",
    [{"is_dm": True}, {"chat_type": "private"}, {"thread_parent": "123"}],
)
async def test_allowlisted_user_or_parent_can_receive_goal_prompts(
    tmp_path: Path, chat: Chat, metadata: dict[str, object]
) -> None:
    chat.config = SimpleNamespace(
        exposure=ChannelExposure(
            mode=ExposureMode.ALLOWLIST,
            conversations=frozenset({"123"}),
            operator_ids=frozenset({"alice"}),
        ),
        allowed_user_ids=frozenset({"alice"}),
    )
    async with running(tmp_path, chat):
        assert chat.handler is not None
        await chat.handler(
            ChannelMessage("room", "/goal choose storage", "alice", metadata=metadata)
        )
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        await chat.handler(ChannelMessage("room", "/goal list", "alice", metadata=metadata))
        assert "choose storage" in chat.sent[-1][1]


async def test_pairing_allows_operator_goals_in_dms_but_a_mention_alone_does_not(
    tmp_path: Path, chat: Chat
) -> None:
    operators = frozenset({"alice"})
    chat.config = SimpleNamespace(
        exposure=ChannelExposure(
            mode=ExposureMode.ALLOWLIST, operator_ids=operators, mention_patterns=("*storage*",)
        ),
        pairing=SenderPairing(PairingStore(tmp_path / "pairing.json"), "test", operators),
    )
    async with running(tmp_path, chat) as (host, _):
        await chat.say("room", "/goal choose storage")
        assert chat.prompts("room", "allowlisted")
        assert not host.goals.items
        assert chat.handler is not None
        await chat.handler(
            ChannelMessage("dm", "/goal choose storage", "alice", metadata={"is_dm": True})
        )
        await until(lambda: bool(chat.prompts("dm", "Which database?")))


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


async def test_removed_room_cannot_approve_an_existing_prompt(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "original"
        await chat.say("room", "/goal publish report")
        await until(lambda: bool(chat.prompts("room", "send_report")))
        original = chat.config
        chat.config = SimpleNamespace(
            exposure=ChannelExposure(
                mode=ExposureMode.ALLOWLIST,
                operator_ids=frozenset({"alice"}),
                mention_patterns=("*",),
            )
        )
        await chat.say("room", "approve", quote="original")
        await chat.receive_reaction(
            "\U0001f44d", conversation_id="room", message_id="original", sender_id="alice"
        )
        goal = next(iter(host.goals.items.values()))
        assert goal.status == "blocked"
        assert goal.decision is None
        chat.config = original
        await chat.say("room", "deny", quote="original")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [(agent.requests[0].conversation_id, "reject")]


async def test_live_approval_needs_a_quote_while_goal_approval_is_deferred(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "goal"
        await chat.say("room", "/goal publish report")
        await until(lambda: bool(chat.prompts("room", "send_report")))
        await chat.say("room", "/goal defer")
        chat.next_message_id = "live"
        await chat.say("room", "request approval")
        await until(lambda: len(chat.prompts("room", "Tool approval")) == 2)
        await chat.say("room", "approve")
        assert "Reply to the original prompt" in chat.sent[-1][1]
        await chat.say("room", "deny", quote="live")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [("test:room", "reject")]
        await chat.say("room", "approve", quote="goal")
        await until(lambda: bool(agent.executed))
        assert agent.executed == [agent.requests[0].conversation_id]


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


async def test_unreachable_goal_yields_to_live_approval_and_retries(
    tmp_path: Path, chat: Chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_800_000_000_000_000_000
    monkeypatch.setattr("deepagents_talon.attention.time_ns", lambda: now)
    send = chat.send_message
    failed = asyncio.Event()

    async def offline(target: str, text: str) -> SendResult:
        if target == "db" and "Which database?" in text and not failed.is_set():
            failed.set()
            return SendResult(success=False)
        return await send(target, text)

    monkeypatch.setattr(chat, "send_message", offline)
    async with running(tmp_path, chat) as (host, agent):
        await chat.say("db", "/goal choose storage")
        await until(failed.is_set)
        await chat.say("release", "request approval")
        await until(lambda: bool(chat.prompts("release", "Tool approval")))
        assert not chat.prompts("db", "Which database?")
        now += 61_000_000_000
        host.goals.wake.set()
        await chat.say("release", "deny")
        await until(lambda: bool(chat.prompts("db", "Which database?")))
        assert agent.decisions == [("test:release", "reject")]
        assert len(chat.prompts("db", "Which database?")) == 1


async def test_live_approval_does_not_replace_pending_questions(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "format"
        await chat.say("main", "ask me")
        await until(lambda: bool(chat.prompts("main", "Which format?")))
        await chat.say("db", "/goal choose storage")
        await until(lambda: any(g.status == "blocked" for g in host.goals.items.values()))
        chat.next_message_id = "approval"
        await chat.say("release", "request approval")
        await until(lambda: bool(chat.prompts("release", "Tool approval")))
        assert not chat.prompts("db", "Which database?")
        await chat.say("release", "approve", "bob", quote="approval")
        await chat.say("release", "approve", quote="database")
        await chat.say("release", "1", quote="approval")
        assert not agent.decisions
        await chat.say("release", "deny", quote="approval")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [("test:release", "reject")]

        chat.next_message_id = "database"
        await chat.say("main", "2", quote="format")
        await until(lambda: bool(chat.prompts("db", "Which database?")))
        assert agent.answers == [(Answer(("CSV",)),)]
        await chat.say("db", "1", quote="database")
        await until(lambda: len(agent.requests) == 2)
        assert agent.requests[1].conversation_id == agent.requests[0].conversation_id
        assert "Postgres" in agent.requests[1].text


@pytest.mark.parametrize("first", ["main", "goal"])
async def test_targeted_goal_reply_bypasses_main_question_in_same_thread(
    tmp_path: Path, chat: Chat, first: str
) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = first
        if first == "main":
            await chat.say("room", "ask me")
            await until(lambda: bool(chat.prompts("room", "Which format?")))
            await chat.say("room", "/goal choose storage")
            await until(lambda: any(g.status == "blocked" for g in host.goals.items.values()))
            assert not chat.prompts("room", "Which database?")
            chat.next_message_id = "goal"
            await chat.say("room", "/goal defer")
            await until(lambda: bool(chat.prompts("room", "Which database?")))
        else:
            await chat.say("room", "/goal choose storage")
            await until(lambda: bool(chat.prompts("room", "Which database?")))
            await chat.say("room", "ask me")
            await until(lambda: bool(host.attention.live))
            assert not chat.prompts("room", "Which format?")
            chat.next_message_id = "main"
            await chat.say("room", "/goal defer")
            await until(lambda: bool(chat.prompts("room", "Which format?")))
        await chat.say("room", "1", quote="goal")
        await until(lambda: len(agent.requests) == 2)
        assert "Postgres" in agent.requests[1].text
        assert not agent.answers
        await chat.say("room", "2", quote="main")
        await until(lambda: bool(agent.answers))
        assert agent.answers == [(Answer(("CSV",)),)]


async def test_deferred_live_approval_keeps_its_reaction_route(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "approval"
        await chat.say("release", "request approval")
        await until(lambda: bool(chat.prompts("release", "Tool approval")))
        await chat.say("main", "ask me")
        await until(lambda: len(host.attention.live) == 2)
        assert not chat.prompts("main", "Which format?")
        chat.next_message_id = "format"
        await chat.say("release", "/goal defer")
        await until(lambda: bool(chat.prompts("main", "Which format?")))
        await chat.say("main", "1", quote="format")
        await until(lambda: bool(agent.answers))
        assert not agent.decisions
        await chat.receive_reaction(
            "\U0001f44d", conversation_id="release", message_id="approval", sender_id="alice"
        )
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [("test:release", "approve")]


@pytest.mark.parametrize("chat", ["telegram", "whatsapp"], indirect=True)
@pytest.mark.parametrize("room", ["db", "release"])
async def test_live_approval_reaches_owner_with_outstanding_goal(
    tmp_path: Path, chat: Chat, room: str
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "database"
        await chat.say("db", "/goal choose storage")
        await until(lambda: bool(chat.prompts("db", "Which database?")))
        chat.next_message_id = "live"
        await chat.say(room, "request approval")
        await until(lambda: bool(chat.prompts(room, "Tool approval")))
        if room == "db":
            await chat.say(room, "approve")
            assert "Reply to the original prompt" in chat.sent[-1][1]
            assert not agent.decisions
        await chat.say(room, "deny", quote="live")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [(f"{chat.provider}:{room}", "reject")]

        await chat.say("db", "1", quote="database")
        await until(lambda: len(agent.requests) == 2)
        assert "Postgres" in agent.requests[-1].text


async def test_private_chat_can_ask_while_goal_question_is_on_hold(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "goal"
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        await chat.say("room", "/privacy on")
        chat.next_message_id = "private"
        await chat.say("room", "ask me")
        await until(lambda: bool(chat.prompts("room", "Which format?")))
        await chat.say("room", "1", quote="private")
        await until(lambda: bool(agent.answers))
        assert agent.answers == [(Answer(("PDF",)),)]
        await chat.say("room", "/privacy off")
        await chat.say("room", "1", quote="goal")
        await until(lambda: len(agent.requests) == 2)
        assert "Postgres" in agent.requests[-1].text
        assert len(chat.prompts("room", "Which database?")) == 1


async def test_removed_room_releases_owner_queue_after_restart(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat):
        await chat.say("old", "/goal choose storage")
        await until(lambda: bool(chat.prompts("old", "Which database?")))
    chat.config = SimpleNamespace(
        exposure=ChannelExposure(
            mode=ExposureMode.ALLOWLIST,
            conversations=frozenset({"new"}),
            operator_ids=frozenset({"alice"}),
        )
    )
    async with running(tmp_path, chat):
        await chat.say("new", "ask me")
        await until(lambda: bool(chat.prompts("new", "Which format?")))
        assert len(chat.prompts("old", "Which database?")) == 1
        await chat.say("new", "1")
        await chat.say("new", "/goal select region")
        await until(lambda: bool(chat.prompts("new", "Which region?")))
        await chat.say("new", "/goal defer")
        assert "elsewhere" not in await chat.ask("What's next?", "new")
        assert "Current: Goal 1" in await chat.ask("Take goal 1 next", "new")


async def test_preview_defer_and_prioritize_questions_across_restart(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "format"
        await chat.say("room", "ask me")
        await until(lambda: bool(chat.prompts("room", "Which format?")))
        await chat.say("room", "whats the active question?")
        assert "Current:" in chat.sent[-1][1]
        assert "Which format?" in chat.sent[-1][1]
        await chat.say("room", "CSV for both goals")
        assert "live prompt" in chat.sent[-1][1]
        chat.next_message_id = "database"
        await chat.say("room", "Defer this question")
        assert "Deferred" in chat.sent[-1][1]
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        await chat.say("room", "2", quote="format")
        await until(lambda: bool(agent.answers))
        assert agent.answers == [(Answer(("CSV",)),)]
        await chat.say("room", "/goal select region")
        await until(lambda: len(agent.requests) == 2)
        await chat.say("room", "/goal choose storage for analytics")
        await until(lambda: len(agent.requests) == 3)

        preview = await chat.ask("What's next?")
        assert preview.index("Current") < preview.index("Goal 1") < preview.index("Queued")
        assert preview.index("Goal 2") < preview.index("Which region?") < preview.index("Goal 3")
        assert "choose storage for analytics" in preview
        assert "eu-west" in preview
        assert "Postgres (Recommended)" in preview
        assert await chat.ask("What's next?") == preview
        elsewhere = await chat.ask("What's next?", "other")
        assert "elsewhere" in elsewhere
        assert "storage" not in elsewhere
        assert "region" not in elsewhere

        chat.next_message_id = "region"
        assert "Deferred" in await chat.ask("Let's skip this one")
        await until(lambda: bool(chat.prompts("room", "Goal 2: Deployment")))

    async with running(tmp_path, chat) as (_, agent):
        preview = await chat.ask("What's next?")
        assert preview.index("Goal 2") < preview.index("Goal 3") < preview.index("Deferred")
        assert "Goal 1" in await chat.ask("Take goal 1 next")
        preview = await chat.ask("What's next?")
        assert preview.index("Goal 1") < preview.index("Goal 3") < preview.index("Goal 2")
        assert len(chat.prompts("room", "Goal 1: Storage")) == 1
        assert len(chat.prompts("room", "Goal 2: Deployment")) == 1
        assert not chat.prompts("room", "Goal 3: Storage")
        await chat.say("room", "1", quote="region")
        await until(lambda: len(agent.requests) == 1)
        assert "eu-west" in agent.requests[0].text
        await chat.say("room", "1")
        await until(lambda: len(agent.requests) == 2)
        assert "Postgres" in agent.requests[1].text


async def test_shared_answer_only_continues_matching_pending_questions_once(
    tmp_path: Path, chat: Chat
) -> None:
    def decision(question: str, *choices: str) -> Question:
        return Question(
            header="Checks",
            question=question,
            options=[
                QuestionOption(label=c, description="Comma separated" if c == "CSV" else "")
                for c in choices
            ],
        )

    async with running(tmp_path, chat) as (_, agent):
        agent.questions = {
            "Dependabot A": [
                decision("Format?", "CSV", "PDF"),
                decision("How should I check CI?", "Inspect with gh", "Skip"),
            ],
            "Dependabot B": [
                decision("File type?", "PDF", "CSV"),
                decision("What access?", "Read and write", "Read only, no writes"),
            ],
            "Dependabot C": [decision("May I check and update?", "Review and merge", "Skip")],
        }
        chat.next_message_id = "format"
        for index, objective in enumerate([*agent.questions, "publish report"], start=1):
            await chat.say("room", f"/goal {objective}")
            await until(lambda index=index: len(agent.requests) == index)
            if index == 2:
                await until(lambda: bool(chat.prompts("room", "Format?")))
                chat.next_message_id = "checks"
                assert "How should I check CI?" in await chat.ask("CSV for both goals")
                await chat.say("room", "2", quote="format")
                assert "How should I check CI?" in await chat.ask("What's next?")
                await until(lambda: bool(chat.prompts("room", "Goal 1: Question 2")))

        agent.questions["Dependabot A"] = [decision("Ready to merge?", "Merge", "Wait")]
        instruction = "Use gh for read-only checks on all my Dependabot goals here"
        response = await chat.ask(instruction)
        assert "Goal 1 continuing" in response
        assert "Goal 2 continuing" in response
        await until(lambda: len(agent.requests) == 6)
        first, second = (r.conversation_id for r in agent.requests[:2])
        continued = {r.conversation_id: r.text for r in agent.requests[4:]}
        assert all("Answer: CSV" in answer for answer in continued.values())
        assert "Answer: Inspect with gh" in continued[first]
        assert "Answer: Read only, no writes" in continued[second]
        assert "changed" in await chat.ask(instruction)
        queue = await chat.ask("What's next?")
        assert "Ready to merge?" in queue
        assert "May I check and update?" in queue
        assert "Tool approval" in queue
        assert not agent.decisions
        assert len(agent.requests) == 6

        for instruction in (
            "yes",
            "Allow review for goals 1 and 3",
            "Allow review but do not merge for goals 1 and 3",
        ):
            assert "continuing" not in await chat.ask(instruction)


async def test_deferred_question_rejoins_queue_after_quoted_answer(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        options = [QuestionOption(label="Skip"), QuestionOption(label="Continue")]
        agent.questions["settings"] = [
            Question(header="Settings", question=q, options=options)
            for q in ("Configure storage?", "Configure alerts?")
        ]
        chat.next_message_id = "storage"
        await chat.say("room", "/goal settings")
        await until(lambda: bool(chat.prompts("room", "Configure storage?")))
        await chat.say("room", "/goal defer")
        chat.next_message_id = "format"
        await chat.say("room", "ask me")
        await until(lambda: bool(chat.prompts("room", "Which format?")))
        await chat.say("room", "Skip", quote="storage")
        await chat.say("room", "Skip")
        await until(lambda: bool(agent.answers))
        assert agent.answers == [(Answer(other="Skip"),)]
        await until(lambda: bool(chat.prompts("room", "Configure alerts?")))


async def test_shared_answer_preserves_deferred_live_prompt(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "format"
        await chat.say("room", "ask me")
        await until(lambda: bool(chat.prompts("room", "Which format?")))
        await chat.say("room", "Defer this question", quote="format")
        assert "Deferred" in chat.sent[-1][1]
        chat.next_message_id = "database"
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        await chat.say("room", "/goal choose storage again")
        await until(lambda: len(agent.requests) == 2)
        await chat.say("room", "Use Postgres for goals 1 and 2")
        assert "Goal 1 continuing" in chat.sent[-1][1]
        assert "Goal 2 continuing" in chat.sent[-1][1]
        await chat.say("room", "2", quote="format")
        await until(lambda: bool(agent.answers))
        assert agent.answers == [(Answer(("CSV",)),)]


async def test_shared_answers_require_a_matching_choice(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (_, agent):
        agent.questions["check"] = [
            Question(
                header="Check",
                question="Which operation?",
                options=[QuestionOption(label="Check and deploy"), QuestionOption(label="Skip")],
            )
        ]
        agent.questions["branch"] = [
            Question(
                header="Branch",
                question="What next?",
                options=[
                    QuestionOption(label="Keep"),
                    QuestionOption(label="Remove the old branch"),
                ],
            )
        ]
        await chat.say("room", "/goal check")
        await until(lambda: bool(chat.prompts("room", "Which operation?")))
        await chat.say("room", "/goal branch")
        await until(lambda: len(agent.requests) == 2)
        for text in ("Use gh for read-only checks on all goals", "Use CSV for goals 1 and 2"):
            response = await chat.ask(text)
            assert "Goal 1 still needs a separate decision" in response
            assert "Goal 2 still needs a separate decision" in response


@pytest.mark.parametrize(
    "group", ["all my Analytics", "both of the Analytics", "all pending Analytics"]
)
async def test_shared_choice_is_limited_to_owner_named_goals(
    tmp_path: Path, chat: Chat, group: str
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        for index, name in enumerate(("Analytics A", "Analytics B", "Billing"), 1):
            options = [QuestionOption(label="Read-only token"), QuestionOption(label="PDF")]
            if index == 2:
                options.reverse()
            agent.questions[name] = [
                Question(header="Analytics", question="Choose an Analytics option", options=options)
            ]
            await chat.say("room", f"/goal {name}")
            await until(lambda index=index: len(agent.requests) == index)
        assert "continuing" not in await chat.ask("Use read-only token for both goals")
        response = await chat.ask(f"Use read-only token for {group} goals")
        assert "Goal 1 continuing" in response
        assert "Goal 2 continuing" in response
        assert "Goal 3 continuing" not in response
        assert "Billing" in response
        assert "Goal 3 continuing" in await chat.ask("Use read-only token for all of my goals")


@pytest.mark.parametrize(
    "instruction",
    [
        "For goals 1, 3, 4 and 5, my answer is option 1 for each",
        "Option 1 for goals 1, 3, 4, and 5",
        "1 for goals 1, 3, 4 and 5",
    ],
)
async def test_numbered_answer_applies_only_to_named_goals(
    tmp_path: Path, chat: Chat, instruction: str
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        for index in range(1, 6):
            await chat.say("room", f"/goal choose storage {index}")
            await until(lambda index=index: len(agent.requests) == index)
        response = await chat.ask(instruction)
        assert "Goal 2 outside" in response
        await until(lambda: len(agent.requests) == 9)
        assert all("Answer: Postgres" in r.text for r in agent.requests[5:])
        assert "Goal 2" in await chat.ask("What's next?")


async def test_host_matches_explicit_options_without_agent_selections(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        await chat.say("room", "/goal select region")
        await until(lambda: len(agent.requests) == 2)
        assert "continuing" not in await chat.ask("For goals 1, 2")
        response = await chat.ask("For goals 1 and 2, pick option 1")
        assert "Goal 1 continuing" in response
        assert "Goal 2 continuing" in response
        await until(lambda: len(agent.requests) == 4)
        assert "Answer: Postgres" in agent.requests[2].text
        assert "Answer: eu-west" in agent.requests[3].text


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [("Use 3", "3"), ("3", "3"), ("Option 3", "5"), ("Use 2", "3")],
)
async def test_shared_numeric_labels_and_positions(
    tmp_path: Path, chat: Chat, instruction: str, expected: str
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        for index in (1, 2):
            name = f"Job {index}"
            agent.questions[name] = [
                Question(
                    header="Retries",
                    question="How many retries?",
                    options=[QuestionOption(label=n) for n in ("1", "3", "5")],
                )
            ]
            await chat.say("room", f"/goal {name}")
            await until(lambda index=index: len(agent.requests) == index)
        response = await chat.ask(f"{instruction} for goals 1 and 2")
        assert response.count("continuing") == 2
        await until(lambda: len(agent.requests) == 4)
        for request in agent.requests[2:]:
            assert f"Answer: {expected}" in request.text


async def test_numbered_answer_rejects_mismatched_selection(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (_, agent):
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Which database?")))
        assert "still needs" in await chat.ask("For goal 1, choose option 2")
        assert "continuing" not in await chat.ask("Option 1 for all goals except goal 1")
        assert len(agent.requests) == 1


async def test_ask_reposts_structured_questions_in_order(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (_, agent):
        chat.next_message_id = "old"
        await chat.say("room", "/goal choose storage")
        await until(lambda: bool(chat.prompts("room", "Goal 1: Storage")))
        await chat.say("room", "/goal select region")
        await chat.say("room", "/goal publish report")
        await until(lambda: len(agent.requests) == 3)
        assert "No matching" in await chat.ask("Ask about storage again", "elsewhere")
        assert "No matching" in await chat.ask("Send the approval again")
        chat.next_message_id = "new"
        await chat.ask("Send me the questions")
        await until(lambda: len(chat.prompts("room", "Goal 1: Storage")) == 2)
        assert not chat.prompts("room", "Goal 2: Deployment")
        await chat.ask("Walk me through region then storage")
        await until(lambda: bool(chat.prompts("room", "Goal 2: Deployment")))
        await chat.say("room", "1")
        await until(lambda: len(chat.prompts("room", "Goal 1: Storage")) == 3)
        await chat.say("room", "2", quote="old")
        assert "Which database?" in await chat.ask("What's next?")
        await chat.say("room", "1", quote="new")
        await until(lambda: len(agent.requests) == 5)
        assert "Answer: eu-west" in agent.requests[3].text
        assert "Answer: Postgres" in agent.requests[4].text
        assert not agent.decisions


async def test_resume_blocked_restores_questions_without_deciding_approvals(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (host, agent):
        chat.next_message_id = "approval"
        await chat.say("room", "/goal publish report")
        await until(lambda: bool(chat.prompts("room", "send_report")))
        await chat.say("room", "/goal choose storage")
        await chat.say("room", "/goal select region")
        await until(lambda: sum(g.status == "blocked" for g in host.goals.items.values()) == 3)
        await chat.say("room", "/goal defer")
        await until(lambda: bool(chat.prompts("room", "Goal 2: Storage")))
        await chat.say("room", "/goal defer")
        await until(lambda: bool(chat.prompts("room", "Goal 3: Deployment")))
        chat.next_message_id = "new"
        response = await chat.ask("Resume the blocked goals")
        assert "Goal 1" in response
        assert "approval" in response
        await until(lambda: len(chat.prompts("room", "Goal 3: Deployment")) == 2)
        assert len(agent.requests) == 3
        await chat.say("room", "1")
        await until(lambda: len(chat.prompts("room", "Goal 2: Storage")) == 2)
        assert not agent.decisions
        await chat.say("room", "deny", quote="approval")
        await until(lambda: bool(agent.decisions))
        assert agent.decisions == [(agent.requests[0].conversation_id, "reject")]


async def test_followup_applies_only_the_requested_method_to_listed_questions(
    tmp_path: Path, chat: Chat
) -> None:
    async with running(tmp_path, chat) as (_, agent):
        for index in range(1, 5):
            name = f"Repo {index}"
            label = "Review and merge" if index == 3 else "Authorize scoped gh CLI"
            agent.questions[name] = [
                Question(
                    header="Access",
                    question="May I post a review?" if index == 3 else "May I use gh?",
                    options=[
                        QuestionOption(label=label, description="Includes eligible merges"),
                        QuestionOption(label="Skip"),
                    ],
                )
            ]
            await chat.say("room", f"/goal {name}")
            await until(lambda index=index: len(agent.requests) == index)
        instruction = "we want to use gh for all of them"
        assert "continuing" not in await chat.ask(instruction)
        await chat.ask("What's blocked?")
        await chat.say("room", instruction, "bob")
        await until(lambda: len(chat.prompts("room", "No clear group")) == 2)
        assert "continuing" not in await chat.ask(instruction)
        await chat.ask("What's blocked?")
        result = await chat.ask(instruction)
        assert "Goal 1 continuing" in result
        assert "Goal 2 continuing" in result
        await until(lambda: len(agent.requests) == 6)
        for request in agent.requests[4:]:
            assert f"Answer: Other: {instruction}" in request.text
            assert "Answer: Authorize" not in request.text
        queue = await chat.ask("What's next?")
        assert "Goal 3" in queue
        assert "Goal 4" in queue


async def test_plain_gh_option_precedes_bundled_permissions(tmp_path: Path, chat: Chat) -> None:
    async with running(tmp_path, chat) as (_, agent):
        for index, label in enumerate(("gh", "GH CLI"), 1):
            name = f"Repo {index}"
            agent.questions[name] = [
                Question(
                    header="Tool",
                    question="Which tool?",
                    options=[
                        QuestionOption(label="Authorize scoped gh CLI and merge"),
                        QuestionOption(label=label),
                        QuestionOption(label="git"),
                    ],
                )
            ]
            await chat.say("room", f"/goal {name}")
            await until(lambda index=index: len(agent.requests) == index)
        response = await chat.ask("Use gh for goals 1 and 2")
        assert response.count("continuing") == 2
        await until(lambda: len(agent.requests) == 4)
        assert "Answer: gh" in agent.requests[2].text
        assert "Answer: GH CLI" in agent.requests[3].text
