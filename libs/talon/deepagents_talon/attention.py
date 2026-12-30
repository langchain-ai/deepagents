"""Route live approvals immediately and queue questions and goal decisions per owner."""

from __future__ import annotations

import asyncio
import re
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
from deepagents_talon.goal_tools import QUESTION_CHOICES, GoalHandoff, QuestionChoice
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
    from deepagents_talon.questions import QuestionOption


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


def _decision(goal: Goal, item: Attention) -> str:
    body = "Tool approval (use original prompt)" if item.approval else item.session().prompt()
    key = "" if item.approval or item.recovery else f" [question {item.code}]"
    return redact_credentials(f"Goal {goal.number}{key} — {goal.objective}\n{body}")


def describe(goal: Goal, *, preview: bool = False) -> str:
    """Show outstanding decisions without exposing unpresented approval codes.

    Args:
        goal: Goal visible to the owner.
        preview: Include the current step of an undelivered question.

    Returns:
        A pending decision or an empty string if none is needed.
    """
    item = goal.attention
    if goal.status != "blocked" or not item:
        return ""
    if not item.delivered:
        if preview:
            return "Queued: " + _decision(goal, item)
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
    session: QuestionSession | None = None


class AttentionQueue:
    """Serialize questions and goal decisions without delaying live tool approvals."""

    def __init__(self, goals: Goals) -> None:
        """Use the goal ledger as the durable part of the queue."""
        self.goals = goals
        self.live: list[LivePrompt] = []
        self.delivering: set[tuple[str, str]] = set()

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

    def active_live(self, key: tuple[str, str]) -> LivePrompt | None:
        """Find the live turn holding the owner's attention.

        Args:
            key: Provider and sender ID.

        Returns:
            The active prompt, if any, including one being delivered.
        """
        for prompt in self.live:
            if (
                (prompt.provider, prompt.owner) == key
                and prompt.ready.is_set()
                and not prompt.deferred
            ):
                return prompt
        return None

    async def live_control(
        self, channel: ChannelAdapter, message: ChannelMessage, root: str
    ) -> str | None:
        """Run a queue command without replacing the turn waiting in this chat.

        Args:
            channel: Receiving channel.
            message: Owner's incoming message.
            root: Conversation containing the waiting turn.

        Returns:
            A response for the owner or `None` for ordinary replies.
        """
        prompts = [p for p in self.live if p.root == root and p.owner == message.sender_id]
        if not prompts:
            return None
        active = next((p for p in prompts if p.delivered and not p.deferred), None)
        command = _command(message.text)
        if _live_reply(active, message.text, _quoted(channel, message)):
            return None
        priority = _PRIORITY.fullmatch(command)
        if _PREVIEW.fullmatch(command):
            action = "queue"
        elif _DEFER.fullmatch(command):
            action = "defer"
        elif priority:
            action = "prioritize"
        elif _scoped_match(command):
            if active:
                return "Finish the live prompt, then resend your shared answer."
            action = "answer_queue"
        else:
            return None
        handle = self.goals.control(channel, message, root)
        if not handle:
            return "Goal controls are unavailable here."
        result = await handle(action, int(priority[1]) if priority else None, "")
        return re.sub(r" \[question \w+\]", "", result)

    def prioritize(self, channel: ChannelAdapter, goal: Goal) -> str:
        """Bring a question forward and retain displaced prompts and reply routes.

        Args:
            channel: Channel used to recheck access to displaced prompts.
            goal: Owner's selected Goal in this conversation.

        Returns:
            The selected question, a delivery confirmation or a reason to wait.
        """
        item = goal.attention
        if goal.status != "blocked" or not item or not item.questions or item.approval:
            return "No matching question here."
        if item.delivered and not item.deferred:
            return "Current: " + _decision(goal, item)
        return self.bring_forward(channel, [(goal, item)], resend=False)

    def bring_forward(
        self, channel: ChannelAdapter, selected: list[tuple[Goal, Attention]], *, resend: bool
    ) -> str:
        """Schedule current questions without resetting session progress.

        Args:
            channel: Channel for the current owner.
            selected: Questions in this conversation in presentation order.
            resend: Send a fresh prompt even for a previously delivered step.

        Returns:
            A scheduling receipt or the reason another prompt must finish first.
        """
        goal, item = selected[0]
        key = goal.provider, goal.owner
        if key in self.delivering:
            return "A prompt is being delivered. Try again once it arrives."
        if self.active_live(key):
            return "A live prompt is active. Answer or defer it first."
        for other, pending in _pending(self.goals):
            if (other.provider, other.owner) != key or not pending.delivered or pending.deferred:
                continue
            if not self.goals.authorized(channel, other):
                continue
            if other.root != goal.root:
                return "A prompt is active elsewhere. Answer or defer it there first."
            pending.deferred = True
        first = min(entry.created for _, entry in _pending(self.goals)) - len(selected)
        for index, (_, pending) in enumerate(selected):
            pending.deferred = False
            pending.retry_at_ns = 0
            pending.created = first + index
            if resend:
                pending.delivered = False
                pending.message_id = None
        self.goals.save()
        if resend:
            numbers = ", ".join(str(g.number) for g, _ in selected)
            return (
                f"Queued structured questions for goals {numbers}. Talon will send them in order."
            )
        return (
            "Current: " + _decision(goal, item) if item.delivered else f"Goal {goal.number} next."
        )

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


QUEUE_ACTIONS = {"queue", "defer", "prioritize", "ask", "answer_queue"}
_PAIR_SIZE = 2
_IDS = r"goals? #?\d{1,9}(?:(?:, ?(?:and )?| and | & )#?\d{1,9})*"
_SCOPE = (
    rf"(?:(?P<ids>{_IDS})"
    r"|(?P<group>all|both|each)(?: of)? (?:(?:my|the|these|those) )?"
    r"(?:(?:pending|open) )?(?:(?P<name>.+) )?(?:goals|questions)(?: here)?)"
)
_CHOICE_FIRST = re.compile(r"(?P<choice>.+?) (?:for|on|to) " + _SCOPE)
_SCOPE_FIRST = re.compile(r"(?:for )?" + _SCOPE + r"(?:[,.:] ?| )(?P<choice>.+)")
_PREVIEW = re.compile(
    r"(?:what(?:'?s| is) (?:the )?(?:current|next|active)(?: question| decision)?"
    r"|(?:show|list|preview)(?: me)? (?:the )?(?:queue|questions|question queue))\??"
)
_DEFER = re.compile(
    r"(?:defer|skip|postpone)(?: (?:it|(?:this|that|the current)(?: one| question| decision)?))?"
    r"(?: for now)?"
)
_PRIORITY = re.compile(
    r"(?:take|prioritize|bring forward) (?:the question for )?goal #?(\d{1,9})(?: next| first)?"
)


def _command(instruction: str) -> str:
    text = " ".join(instruction.casefold().replace("\u2019", "'").split()).rstrip(".!")
    return re.sub(r"^(?:please,?|let's) ", "", text)


def _live_reply(active: LivePrompt | None, text: str, quoted: object) -> bool:
    if active and active.session:
        options = active.session.questions[active.session.index].options
        if any(text.strip().casefold() == option.label.casefold() for option in options):
            return True
    if quoted is None:
        return False
    command = _command(text)
    return not (
        active
        and quoted == active.message_id
        and command.startswith("defer")
        and _DEFER.fullmatch(command)
    )


def _scoped_match(command: str) -> re.Match[str] | None:
    if re.fullmatch(r"(?:for )?" + _SCOPE, command):
        return None
    return _CHOICE_FIRST.fullmatch(command) or _SCOPE_FIRST.fullmatch(command)


@dataclass(frozen=True, slots=True)
class QuestionGroup:
    """Question steps named in the last reply delivered to this owner."""

    steps: dict[int, str]


def mentioned_goals(reply: str) -> set[int]:
    """Extract goal numbers from a delivered chat reply."""
    return {
        int(n)
        for group in re.findall(rf"\b{_IDS}\b", reply.casefold().replace("**", ""))
        for n in re.findall(r"\d+", group)
    }


_FOLLOWUP = re.compile(
    r"(?P<choice>use .+?) for "
    r"(?P<group>all|both|each)(?: of)? (?:them|those|these)"
)


def _scoped_answer(
    instruction: str, objectives: dict[int, str], previous: dict[int, str], seen: dict[int, str]
) -> tuple[str, set[int]]:
    """Resolve scope from owner instructions and objectives before considering tool selections."""
    if redact_credentials(instruction) != instruction:
        return "", set()
    command = re.sub(r"^(?:we|i) (?:want|would like) to ", "", _command(instruction))
    if match := _FOLLOWUP.fullmatch(command):
        numbers = {n for n, code in previous.items() if seen.get(n) == code and n in objectives}
    else:
        match = _scoped_match(command)
        if not match:
            return "", set()
        if match["ids"]:
            return match["choice"], {int(n) for n in re.findall(r"\d+", match["ids"])}
        name = match["name"]
        numbers = {
            number
            for number, objective in objectives.items()
            if not name or re.search(rf"(?<!\w){re.escape(name)}(?!\w)", objective.casefold())
        }
    if match["group"] == "both" and len(numbers) != _PAIR_SIZE:
        return "", set()
    return match["choice"], numbers


_READ_ONLY = re.compile(
    r"(?:inspect with gh|read[ -]only(?: gh(?: cli| checks)?)?(?: only)?)"
    r"(?:,? (?:no|without) writes)?"
)


def _gh_answer(options: list[QuestionOption], choice: int, method: str) -> str | None:
    """Prefer the tool itself over any option bundling additional permissions."""
    labels = [opt.label.casefold().strip("`") for opt in options]
    for name in (method, f"use {method}", "gh", "gh cli"):
        if name in labels:
            if choice != labels.index(name) + 1:
                return None
            return "other" if options[choice - 1].description else str(choice)
    if re.match(r"^(?:authorize|allow|use|inspect with) (?:scoped )?`?gh\b", labels[choice - 1]):
        return "other"
    return None


def _answer_prefix(item: Attention, choice: int, instruction: str) -> str | None:
    if item.approval or item.recovery or not item.questions:
        return None
    options = item.questions[item.index].ordered_options()
    if not 1 <= choice <= len(options):
        return None
    method = instruction.removeprefix("use ").removeprefix("the ").replace("`", "")
    if method in {"gh", "gh cli"}:
        return _gh_answer(options, choice, method)
    return str(choice) if _compatible(options, choice, instruction) else None


def _compatible(options: list[QuestionOption], choice: int, instruction: str) -> bool:
    option = options[choice - 1]
    label = option.label.casefold()
    requested = re.sub(
        r"^(?:yes,? )?(?:my answer is|use|choose|pick|select|apply|allow) ", "", instruction
    )
    number = re.fullmatch(r"(?:(?:option|choice) )?#?([1-9])(?: for each| each)?", requested)
    if number:
        value = number[1]
        by_label = requested.startswith(value) and any(opt.label == value for opt in options)
        return label == value if by_label else choice == int(value)
    if label in {instruction, requested} and label not in {"yes", "no"}:
        return True
    detail = f"{label} {option.description.casefold()}".strip().rstrip(".")
    return bool(
        re.fullmatch(r"(?:gh for )?read[ -]only(?: checks)?", requested)
        and _READ_ONLY.fullmatch(detail)
    )


def _question_order(pair: tuple[Goal, Attention]) -> tuple[bool, bool, int]:
    item = pair[1]
    return item.deferred, not item.delivered, item.created


@dataclass(slots=True)
class QuestionTurn:
    """Bind interactive decisions to steps already pending when the owner spoke."""

    goals: Goals
    channel: ChannelAdapter
    identity: tuple[str, str]
    instruction: str
    previous: dict[int, str] = field(default_factory=dict, kw_only=True)
    seen: dict[int, str] = field(init=False)
    deferred: bool = False
    scope: tuple[str, set[int]] = field(init=False)

    def __post_init__(self) -> None:
        """Snapshot steps and owner scope before the first tool call."""
        pending = list(self._local())
        self.seen = {goal.number: item.code for goal, item in pending}
        self.scope = _scoped_answer(
            self.instruction,
            {
                goal.number: goal.objective
                for goal, item in pending
                if item.questions and not item.approval and not item.recovery
            },
            self.previous,
            self.seen,
        )

    def _local(self) -> Iterator[tuple[Goal, Attention]]:
        for goal, item in _pending(self.goals):
            if (goal.root, goal.owner) == self.identity and self.goals.authorized(
                self.channel, goal
            ):
                yield goal, item

    def current(self, goal: Goal) -> bool:
        """Check the exact question, including navigation within a session.

        Args:
            goal: Goal selected for an answer or priority change.

        Returns:
            Whether this step was pending when the owner spoke.
        """
        return goal.attention is not None and self.seen.get(goal.number) == goal.attention.code

    def control(self, action: str, number: int | None, text: str) -> str:
        """Apply one queue operation from the interactive Main Agent.

        Args:
            action: Queue operation requested by the owner.
            number: Conversation-local goal to prioritize or ask.
            text: Serialized shared answers or space-separated goal IDs to ask.

        Returns:
            Queue contents or the outcome of the requested change.
        """
        if action == "queue":
            return self._preview()
        if action == "answer_queue":
            return self._submit(QUESTION_CHOICES.validate_json(text)) if text else self._match()
        if action == "defer":
            return self._defer()
        if action == "ask":
            return self._ask([number] if number is not None else [int(n) for n in text.split()])
        for goal, _ in self._local():
            if goal.number == number and self.current(goal):
                return self.goals.host.attention.prioritize(self.channel, goal)
        return "Specify which question to prioritize, e.g. 'Take goal 2 next'."

    def resume_blocked(self) -> str:
        """Reopen the owner's pending questions while retaining approval routes.

        Returns:
            Delivery status and outstanding approvals in this conversation.
        """
        pending = sorted(
            ((goal, item) for goal, item in self._local() if self.current(goal)),
            key=_question_order,
        )
        results = [
            f"Goal {goal.number} needs its original approval prompt."
            for goal, item in pending
            if item.approval
        ]
        selected = [(g, item) for g, item in pending if item.questions and not item.approval]
        if selected:
            results.append(
                self.goals.host.attention.bring_forward(self.channel, selected, resend=True)
            )
        return "\n".join(results) or "No blocked goals here."

    def _ask(self, numbers: list[int]) -> str:
        pending = {
            goal.number: (goal, item)
            for goal, item in self._local()
            if item.questions and not item.approval and self.current(goal)
        }
        if not pending or any(n not in pending for n in numbers):
            return "No matching question here. Check queue for pending questions."
        selected = [pending[n] for n in dict.fromkeys(numbers)]
        if not selected:
            selected = [min(pending.values(), key=_question_order)]
        return self.goals.host.attention.bring_forward(self.channel, selected, resend=True)

    def _defer(self) -> str:
        if self.deferred:
            return "Already deferred this turn."
        self.deferred = True
        if self.goals.host.attention.defer_live(*self.identity):
            return "Deferred. Reply to the original prompt to decide later."
        return defer(self.goals, self.channel, *self.identity)

    def _other_prompt(self) -> str:
        root, owner = self.identity
        key = root.split(":", 1)[0], owner
        if prompt := self.goals.host.attention.active_live(key):
            if prompt.root != root:
                return "Active elsewhere"
            return redact_credentials(prompt.session.prompt()) if prompt.session else "Live prompt"
        if any(
            (goal.provider, goal.owner) == key
            and goal.root != root
            and item.delivered
            and not item.deferred
            and self.goals.authorized(self.channel, goal)
            for goal, item in _pending(self.goals)
        ):
            return "Active elsewhere"
        return "none"

    def _preview(self) -> str:
        current = self._other_prompt()
        queued: list[str] = []
        deferred: list[str] = []
        for goal, item in sorted(self._local(), key=lambda pair: pair[1].created):
            if item.deferred:
                deferred.append(_decision(goal, item))
            elif item.delivered:
                current = _decision(goal, item)
            elif item.retry_at_ns <= time_ns():
                queued.append(_decision(goal, item))
        return "\n".join(
            [
                f"Current: {current}",
                "Queued:",
                *(queued or ["none"]),
                "Deferred:",
                *(deferred or ["none"]),
            ]
        )

    def _match(self) -> str:
        """Resolve unambiguous choices directly from the owner's message."""
        instruction, numbers = self.scope
        if not numbers:
            return "No clear group or answer. Use ask to send the structured questions."
        choices = []
        for goal, item in self._local():
            if goal.number not in numbers or not item.questions:
                continue
            matches = [
                i
                for i in range(1, len(item.questions[item.index].options) + 1)
                if _answer_prefix(item, i, instruction)
            ]
            if len(matches) == 1:
                choices.append(
                    QuestionChoice(goal_id=goal.number, question_id=item.code, choice=matches[0])
                )
        if not choices:
            return "No matching choice. Use ask to send the structured questions."
        return self._submit(choices)

    def _submit(self, answers: list[QuestionChoice]) -> str:
        instruction, numbers = self.scope
        if not instruction or not numbers:
            return "No clear group or answer. Use ask to send the structured questions."
        pending = {goal.number: goal for goal, _ in self._local()}
        results = []
        continued = False
        for selection in answers:
            number = selection.goal_id
            if number not in numbers:
                results.append(f"Goal {number} outside the requested group.")
                continue
            goal = pending.pop(number, None)
            item = goal.attention if goal else None
            if not goal or not item or not self.current(goal) or item.code != selection.question_id:
                results.append(f"Goal {number} changed or unavailable.")
            elif not (prefix := _answer_prefix(item, selection.choice, instruction)):
                results.append(f"Goal {number} still needs a separate decision.")
            else:
                text = f"{prefix}: {self.instruction}"
                reply = answer(self.goals, self.channel, goal, text)
                continued |= goal.status == "active"
                results.append(
                    reply if goal.status == "active" else f"Goal {number} still needs input."
                )
        report = "\n".join([*results, self._preview()])
        return GoalHandoff(report) if continued else report


async def present(goals: Goals, channels: dict[str, ChannelAdapter]) -> None:
    """Restore reaction routes and send eligible goal prompts."""
    for goal, item in _pending(goals):
        channel = channels.get(goal.provider)
        if item.approval and item.message_id and isinstance(channel, SlackChannel):
            channel.track_tool_approval_prompt(goal.chat, item.message_id)
    queue = goals.host.attention
    due = [(g, i) for g, i in queue.advance() if g.provider in channels]
    queue.delivering = {(g.provider, g.owner) for g, _ in due}
    try:
        await asyncio.gather(*(_deliver(goals, channels[g.provider], g, i) for g, i in due))
    finally:
        queue.delivering.clear()


async def _deliver(goals: Goals, channel: ChannelAdapter, goal: Goal, item: Attention) -> None:
    send = (
        channel.send_tool_approval_prompt
        if item.approval and isinstance(channel, SlackChannel)
        else channel.send_message
    )

    code = item.code

    async def send_current() -> SendResult:
        if (
            goal.attention is not item
            or goal.status != "blocked"
            or item.delivered
            or item.code != code
        ):
            return SendResult(success=False)
        if goals.host.is_private(goal.root) or not goals.authorized(channel, goal):
            return SendResult(success=False)
        return await send(goal.chat, _prompt(goal, item))

    result = await send_with_retry(send_current)
    if goal.attention is not item or goal.status != "blocked" or item.code != code:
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


def defer(goals: Goals, channel: ChannelAdapter, root: str, owner: str) -> str:
    """Set aside the current decision without losing its original response route."""
    for goal, item in _shown(goals, root, owner):
        if not item.deferred and goals.authorized(channel, goal):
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
    if (
        goal.status != "blocked"
        or not item
        or not text.strip()
        or (item.recovery and not item.delivered)
    ):
        return "No presented question to answer."
    if item.approval:
        return "Use the original tool approval prompt. A clarification cannot authorize it."
    if item.questions:
        session = item.session()
        step = session.reply(text)
        if step.status == "asking":
            if session.index == item.index:
                return step.message
            item.index, item.answers = session.index, session.answers
            item.code = uuid4().hex[:10]
            item.message_id = None
            item.delivered = False
            item.deferred = False
            goals.save()
            return f"Goal {goal.number} still needs input."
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
        (first.isdecimal() and not _scoped_match(_command(text)))
        or first in {"back", "next", "cancel", "other", "other:"}
        or any(
            text.casefold() == option.label.casefold()
            for option in item.questions[item.index].options
        )
    )


def _quoted(channel: ChannelAdapter, message: ChannelMessage) -> object:
    quoted = message.metadata.get("quoted_message_id")
    # Slack reports the thread root as the quote on every reply in that thread.
    if isinstance(channel, SlackChannel) and message.conversation_id.endswith(f":{quoted}"):
        quoted = None
    return quoted


async def reply(goals: Goals, channel: ChannelAdapter, message: ChannelMessage, root: str) -> bool:
    """Handle explicit decisions; leave unrelated or ambiguous chat to the Main Agent."""
    text = message.text.strip()
    quoted = _quoted(channel, message)
    for goal, item in _shown(goals, root, message.sender_id):
        if not goals.authorized(channel, goal) or (
            quoted is not None and quoted != item.message_id
        ):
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
            if not item.delivered and not item.deferred:
                return True  # The queue will present the next step with its own reply route.
            sent = await send_with_retry(
                partial(channel.send_message, goal.chat, redact_credentials(response))
            )
            if sent.success and goal.attention is item and item.delivered:
                item.message_id = sent.message_id
                goals.save()
            return True
    return False
