"""Route live approvals immediately and queue questions and goal decisions per owner."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from time import time_ns
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel, Field

from deepagents_talon.channels.base import send_with_retry
from deepagents_talon.channels.slack import SlackChannel
from deepagents_talon.credential_sinks import redact_credentials
from deepagents_talon.host import (
    _format_tool_approval_prompt,
    _parse_tool_approval_reaction,
    _parse_tool_approval_reply,
)
from deepagents_talon.interfaces import SendResult, ToolApprovalRequest
from deepagents_talon.questions import Answer, Question, QuestionSession, format_answers

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator

    from deepagents_talon.goal_state import Goal
    from deepagents_talon.goals import Goals
    from deepagents_talon.interfaces import (
        ChannelAdapter,
        ChannelMessage,
        ChannelReaction,
        ToolApprovalDecision,
    )


MAX_STALLS = 3


class Attention(BaseModel):
    """One queued request, including delivery and structured question progress."""

    approval: ToolApprovalRequest | None = None
    questions: list[Question] = Field(default_factory=list)
    recovery: bool = False
    completion: bool = False
    retry_at_ns: int = 0
    deferred: bool = False
    created: int = Field(default_factory=time_ns)
    code: str = Field(default_factory=lambda: uuid4().hex[:10])
    delivered: bool = False
    message_id: str | None = None
    answers: list[Answer | None] = Field(default_factory=list)
    index: int = 0

    def session(self) -> QuestionSession:
        """Restore the chat interaction without replaying earlier replies."""
        session = QuestionSession(self.questions)
        if self.answers:
            session.answers = self.answers.copy()
            session.index = self.index
        return session


def completion_request(goal: Goal) -> Attention:
    """Use the owner-only approval route for an externally informed grade."""
    return Attention(
        completion=True,
        approval=ToolApprovalRequest(
            conversation_id=goal.thread,
            interrupt_id=goal.revision,
            action_requests=[{"name": "complete_goal", "args": {"goal": goal.number}}],
            task_description=(
                f"Check external evidence with /goal show {goal.number} "
                f"before marking goal {goal.number} complete. Denying pauses the goal."
            ),
        ),
    )


def _pending(goals: Goals) -> Iterator[tuple[Goal, Attention]]:
    for goal in goals.items.values():
        if (
            goal.status == "blocked"
            and goal.attention is not None
            and not goals.host.is_private(goal.root)
        ):
            yield goal, goal.attention


def _shown(goals: Goals, root: str, owner: str | None) -> Iterator[tuple[Goal, Attention]]:
    for goal, item in _pending(goals):
        if goal.root == root and goal.owner == owner and item.delivered:
            yield goal, item


def _prompt(goal: Goal, item: Attention) -> str:
    if item.approval:
        body = _format_tool_approval_prompt(item.approval)
        body += (
            f"\nReply directly to this prompt, react to it, or send "
            f"`{item.code} approve` or `{item.code} deny`."
        )
    else:
        body = item.session().prompt()
    return redact_credentials(f"Goal {goal.number}: {body}\nUse `/goal defer` to decide later.")


def describe(goal: Goal) -> str:
    """Show outstanding decisions without exposing unpresented approval codes."""
    item = goal.attention
    if goal.status != "blocked" or not item:
        return ""
    if not item.delivered:
        return "Queued: tool approval" if item.approval else "Queued: question"
    return ("Deferred: " if item.deferred else "") + _prompt(goal, item)


@dataclass(eq=False, slots=True)
class LivePrompt:
    """A request whose originating turn is still waiting on its own handler."""

    provider: str
    owner: str
    root: str
    created: int = field(default_factory=time_ns)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    delivered: bool = False
    deferred: bool = False
    message_id: str | None = None


class AttentionQueue:
    """Serialize questions and goal decisions without delaying live tool approvals."""

    def __init__(self, goals: Goals) -> None:
        """Use the goal ledger as the durable part of the queue."""
        self.goals = goals
        self.live: list[LivePrompt] = []

    @asynccontextmanager
    async def turn(
        self, provider: str, owner: str, root: str, *, approval: bool = False
    ) -> AsyncGenerator[LivePrompt]:
        """Reserve a turn before sending, releasing it even on cancellation or send failure."""
        prompt = LivePrompt(provider, owner, root)
        # A live tool call cannot wait for an unrelated question to be answered.
        if approval:
            prompt.ready.set()
        self.live.append(prompt)
        try:
            self.advance()
            await prompt.ready.wait()
            yield prompt
        finally:
            self.live.remove(prompt)
            self.advance()
            self.goals.wake.set()

    def advance(self) -> list[tuple[Goal, Attention]]:
        """Wake eligible live handlers and return durable prompts for the goal scheduler."""
        entries: list[tuple[bool, int, tuple[str, str], LivePrompt | tuple[Goal, Attention]]] = [
            (not item.delivered, item.created, (goal.provider, goal.owner), (goal, item))
            for goal, item in _pending(self.goals)
            if not item.deferred
            and item.retry_at_ns <= time_ns()
            and (channel := self.goals.channels.get(goal.provider)) is not None
            and self.goals.authorized(channel, goal)
        ]
        entries.extend(
            (not prompt.ready.is_set(), prompt.created, (prompt.provider, prompt.owner), prompt)
            for prompt in self.live
            if not prompt.deferred
        )
        heads: dict[tuple[str, str], LivePrompt | tuple[Goal, Attention]] = {}
        for _, _, key, candidate in sorted(entries, key=lambda entry: entry[:2]):
            heads.setdefault(key, candidate)
        due = []
        for head in heads.values():
            if isinstance(head, LivePrompt):
                head.ready.set()
            elif not head[1].delivered:
                due.append(head)
        return due

    def accepts(self, prompt: LivePrompt, quoted: object, *, approval: bool = False) -> bool:
        """Allow implicit replies only when they cannot target a different prompt."""
        if not prompt.delivered:
            return False
        if quoted is not None:
            return quoted == prompt.message_id
        if approval and any(
            item.approval or (not item.deferred and prompt.message_id is not None)
            for _, item in _shown(self.goals, prompt.root, prompt.owner)
        ):
            return False
        if not prompt.deferred:
            return True
        if approval and prompt.message_id is not None:
            return False
        # Slack threads and channels without message IDs cannot quote a question.
        return not any(
            other is not prompt and other.root == prompt.root and other.delivered
            for other in self.live
        ) and not any(
            not item.deferred for _, item in _shown(self.goals, prompt.root, prompt.owner)
        )

    def defer_live(self, root: str, owner: str | None) -> bool:
        """Leave the original reply route open without holding up other requests."""
        for prompt in self.live:
            if (
                prompt.root == root
                and prompt.owner == owner
                and prompt.delivered
                and not prompt.deferred
            ):
                prompt.deferred = True
                self.advance()
                self.goals.wake.set()
                return True
        return False


async def present(goals: Goals, channels: dict[str, ChannelAdapter]) -> None:
    """Restore reaction routes and send eligible goal prompts."""
    for goal, item in _pending(goals):
        channel = channels.get(goal.provider)
        if item.approval and item.message_id and isinstance(channel, SlackChannel):
            channel.track_tool_approval_prompt(goal.chat, item.message_id)
    await asyncio.gather(
        *(
            _deliver(goals, channels[goal.provider], goal, item)
            for goal, item in goals.host.attention.advance()
            if goal.provider in channels
        )
    )


async def _deliver(goals: Goals, channel: ChannelAdapter, goal: Goal, item: Attention) -> None:
    send = (
        channel.send_tool_approval_prompt
        if item.approval and isinstance(channel, SlackChannel)
        else channel.send_message
    )

    async def send_current() -> SendResult:
        if goal.attention is not item or goal.status != "blocked" or item.delivered:
            return SendResult(success=False)
        if goals.host.is_private(goal.root) or not goals.authorized(channel, goal):
            return SendResult(success=False)
        return await send(goal.chat, _prompt(goal, item))

    result = await send_with_retry(send_current)
    if goal.attention is not item or goal.status != "blocked":
        return
    if not result.success:
        # Yield this owner's slot until the next minute, even across restarts.
        item.retry_at_ns = time_ns() + 60_000_000_000
        goals.save()
        return
    item.delivered = True
    item.message_id = result.message_id
    if item.approval and item.message_id and isinstance(channel, SlackChannel):
        channel.track_tool_approval_prompt(goal.chat, item.message_id)
    goals.save()


def _untrack(goal: Goal, channel: ChannelAdapter | None) -> None:
    item = goal.attention
    if item and item.approval and item.message_id and isinstance(channel, SlackChannel):
        channel.untrack_tool_approval_prompt(goal.chat, item.message_id)


def retire(goal: Goal, channel: ChannelAdapter | None) -> None:
    """Invalidate all responses to the previous request."""
    _untrack(goal, channel)
    goal.attention = None
    goal.decision = None


def defer(goals: Goals, channel: ChannelAdapter, root: str, owner: str) -> str:  # noqa: ARG001  # Keep the channel's reaction route intact.
    """Set aside the current decision without losing its original response route."""
    for goal, item in _shown(goals, root, owner):
        if not item.deferred:
            item.deferred = True
            goals.save()
            return f"Deferred goal {goal.number}. Use /goal to find it later."
    return "No current request to defer here."


def _retry_selected(session: QuestionSession, status: str, text: str) -> bool:
    # Only an explicit retry can restart potentially side-effecting work.
    if status != "submitted":
        return False
    retry = session.questions[0].options[0].label
    return session.result[0].selected == (retry,) or text.strip().casefold() == retry.casefold()


def answer(goals: Goals, channel: ChannelAdapter, goal: Goal, text: str) -> str:
    """Submit an explicitly targeted owner clarification, never a tool decision."""
    item = goal.attention
    if goal.status != "blocked" or not item or not item.delivered or not text.strip():
        return "No presented question to answer."
    if item.approval:
        return "Use the original tool approval prompt. A clarification cannot authorize it."
    if item.questions:
        session = item.session()
        step = session.reply(text)
        if step.status == "asking":
            item.index, item.answers = session.index, session.answers
            goals.save()
            return step.message
        if item.recovery:
            # Never forward a background report as an owner instruction.
            retry = _retry_selected(session, step.status, text)
            retire(goal, channel)
            goal.failures = 0
            if retry:
                goal.stalls = goal.rejected_waits = 0
            goal.status = "active" if retry else "paused"
            goals.save()
            return f"Goal {goal.number} {'continuing' if retry else 'paused'}."
        if (
            step.status == "submitted"
            and goal.stalls >= MAX_STALLS
            and goal.latest_review
            and session.result[0].other
        ):
            goal.verification = goal.latest_review
        text = (
            format_answers(session.questions, session.result)
            if step.status == "submitted"
            else step.message
        )
    retire(goal, channel)
    goal.failures = 0
    goal.stalls = goal.rejected_waits = 0
    goal.owner_answer = text
    goal.owner_answer_consumed = False
    goal.status = "active"
    goals.save()
    return f"Goal {goal.number} continuing."


def _decide(
    goals: Goals, channel: ChannelAdapter, goal: Goal, decision: ToolApprovalDecision
) -> None:
    if goal.attention and goal.attention.completion:
        review = goal.latest_review
        retire(goal, channel)
        if (
            decision == "approve"
            and review
            and review.revision == goal.revision
            and review.verdict.passed
        ):
            goal.status = "completed"
            goal.archived_evidence = []
            goal.pending_result = review.result
        else:
            goal.status = "paused"
        goals.save()
        return
    _untrack(goal, channel)
    goal.decision = decision
    goal.status = "active"
    goals.save()


def reaction(goals: Goals, channel: ChannelAdapter, reaction: ChannelReaction, root: str) -> bool:
    """Resolve a supported owner reaction on the exact approval message."""
    decision = _parse_tool_approval_reaction(reaction.emoji)
    if not decision:
        return False
    for goal, item in _shown(goals, root, reaction.sender_id):
        if not goals.authorized(channel, goal):
            continue
        if item.approval and item.message_id and item.message_id == reaction.message_id:
            _decide(goals, channel, goal, decision)
            return True
    return False


def _structured_reply(item: Attention, text: str) -> bool:
    if item.deferred or not item.questions or not text:
        return False
    first = text.casefold().split()[0]
    return (
        first.isdecimal()
        or first in {"back", "next", "cancel", "other", "other:"}
        or any(
            text.casefold() == option.label.casefold()
            for option in item.questions[item.index].options
        )
    )


async def reply(goals: Goals, channel: ChannelAdapter, message: ChannelMessage, root: str) -> bool:
    """Handle explicit decisions; leave unrelated or ambiguous chat to the Main Agent."""
    text = message.text.strip()
    quoted = message.metadata.get("quoted_message_id")
    # Slack reports the thread root as the quote on every reply in that thread.
    if isinstance(channel, SlackChannel) and message.conversation_id.endswith(f":{quoted}"):
        quoted = None
    for goal, item in _shown(goals, root, message.sender_id):
        if not goals.authorized(channel, goal):
            continue
        if quoted is not None and quoted != item.message_id:
            continue
        targeted = quoted is not None
        if item.approval:
            code, _, word = text.partition(" ")
            if not targeted and code != item.code:
                continue
            decision = _parse_tool_approval_reply(word if code == item.code else text, batch=True)
            if decision:
                _decide(goals, channel, goal, decision)
            else:
                hint = (
                    f"Goal {goal.number} still needs approval. Reply `approve` or `deny` to the "
                    f"original prompt, or send `{item.code} approve` or `{item.code} deny`."
                )
                await send_with_retry(partial(channel.send_message, goal.chat, hint))
            return True
        if targeted or _structured_reply(item, text):
            response = answer(goals, channel, goal, text)
            sent = await send_with_retry(
                partial(channel.send_message, goal.chat, redact_credentials(response))
            )
            if sent.success and goal.attention is item:
                item.message_id = sent.message_id
                goals.save()
            return True
    return False
