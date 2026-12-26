r"""Rule-following middleware for Deep Agents (experimental).

!!! warning "Experimental"

    `RulesMiddleware` is experimental. Its API may change or be removed without
    notice.

Each finished assistant message is checked against caller-supplied rules. A
rule matches with a regular expression, with a yes/no question for a judge
model, or with both (the regex then prefilters the judge). A firing can append a
reminder (`remind`) or refuse the output (`block`): a blocked tool call becomes
an error `ToolMessage` and does not run, and a blocked text reply is replaced by
a short refusal.

Checks run in `after_model`, so they see a complete message and never streamed
partials; `wrap_tool_call` enforces a tool block from the recorded verdict. Pass
`on_firing` to persist `RuleFiring` records (also kept in private
`_rules_firings` state); no durable sink is included.

```python
rules = [
    Rule(name="no-debug-prints", scope="text", condition=r"\bprint\(", action="remind"),
    Rule(name="protect-lockfiles", scope="write_file(*.lock)", question="Is a lockfile being edited?", action="block"),
]
agent = create_deep_agent(model=model, middleware=[RulesMiddleware(rules=rules, decision_model=judge)])
```
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, Self, TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    PrivateStateAttr,
    ResponseT,
    TracePolicy,
    omit_payload,
)
from langchain_core.decisions import ClassifierRequest, Noul
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    ToolCall,
    ToolMessage,
    add_notification_metadata,
)
from langgraph.errors import GraphBubbleUp
from langsmith.run_helpers import tracing_context
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from langchain.agents.middleware.types import ToolCallRequest
    from langchain_core.decisions import BaseDecisionModel, Question
    from langgraph.runtime import Runtime
    from langgraph.types import Command

logger = logging.getLogger(__name__)

RULES_MESSAGE_SOURCE = "rules_reminder"
"""Source tag on reminder messages: both `name` and `additional_kwargs["lc_source"]`, as `RubricMiddleware` does."""

_QUESTION_THRESHOLD = 0.5
"""Probability at or above which a judge's `Noul` answer counts as yes."""

_PLAIN_SCOPES = ("text", "thinking")
"""Scopes that do not name a tool."""

_PATH_ARGUMENT_KEYS = ("file_path", "path", "paths", "file_paths")
"""Tool-argument keys whose string values a path-glob scope is matched against."""

RuleAction = Literal["remind", "block"]
"""`remind` appends a reminder naming the rule; `block` refuses the output."""

RuleVerdict = Literal["regex_matched", "judged_yes"]
"""`regex_matched` for a regex-only match; `judged_yes` when the judge said yes."""


def _parse_scope(scope: str) -> tuple[str, str | None]:
    """Split `text`, `thinking`, `tool`, or `tool(glob)` into kind and glob."""
    if scope in _PLAIN_SCOPES:
        return scope, None
    if scope.endswith(")"):
        name, separator, pattern = scope[:-1].partition("(")
        if not separator or not name or not pattern:
            msg = f"Rule: scope {scope!r} must be 'text', 'thinking', a tool name, or 'tool_name(glob)'."
            raise ValueError(msg)
        if any(character.isspace() for character in name):
            msg = f"Rule: tool name {name!r} in scope {scope!r} cannot contain whitespace."
            raise ValueError(msg)
        return name, pattern
    if "(" in scope or ")" in scope:
        msg = f"Rule: scope {scope!r} has an unbalanced parenthesis; use 'tool_name(glob)'."
        raise ValueError(msg)
    if any(character.isspace() for character in scope):
        msg = f"Rule: tool scope {scope!r} cannot contain whitespace."
        raise ValueError(msg)
    return scope, None


class Rule(BaseModel):
    """One rule checked against a finished assistant message.

    A rule names a scope and at least one matcher. `condition` is a regular
    expression; `question` is a yes/no question for the judge. Supplying both
    makes the expression a prefilter, so the judge is asked only on a match. A
    rule fires at most once per output piece.

    Scopes are `text` (all text blocks joined), `thinking` (all reasoning
    blocks joined), a tool name (one piece per call, as JSON), or
    `tool_name(glob)` (only calls whose `file_path`, `path`, `paths`, or
    `file_paths` value matches the glob, using
    [`PurePosixPath.match`][pathlib.PurePosixPath.match]).

    Args:
        name: Unique rule name, used as the judge question ID.
        scope: Output scope to check, as described above.
        condition: Optional regular expression matched against the piece.
        question: Optional yes/no question for the judge.
        action: `remind` to append a reminder, `block` to refuse the output.

    Raises:
        pydantic.ValidationError: If the scope, regex, name, or matchers are
            invalid.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    """Unique rule name, used as the question ID in judge requests."""

    scope: str = Field(min_length=1)
    """`text`, `thinking`, a tool name, or `tool_name(glob)`."""

    condition: str | None = None
    """Regular expression; with a `question`, it prefilters the judge."""

    question: str | None = None
    """Yes/no question the judge answers when `condition` matches or is absent."""

    action: RuleAction = "remind"
    """What to do when the rule fires."""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        name = value.strip()
        if not name:
            msg = "Rule: `name` cannot be blank."
            raise ValueError(msg)
        return name

    @field_validator("scope")
    @classmethod
    def _validate_scope(cls, value: str) -> str:
        _parse_scope(value)
        return value

    @field_validator("condition")
    @classmethod
    def _validate_condition(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value:
            msg = "Rule: `condition` cannot be empty; omit it to use a judge `question`."
            raise ValueError(msg)
        try:
            re.compile(value)
        except re.error as exc:
            msg = f"Rule: `condition` is not a valid regular expression: {exc}"
            raise ValueError(msg) from exc
        return value

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            msg = "Rule: `question` cannot be empty; omit it to use a `condition`."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _check_matcher(self) -> Self:
        if self.condition is None and self.question is None:
            msg = "Rule: set at least one of `condition` or `question`."
            raise ValueError(msg)
        return self


def load_rules(path: str | Path) -> list[Rule]:
    """Load rules from a JSON file containing an array of rule objects.

    Args:
        path: Path to the JSON file.

    Returns:
        The validated rules, in file order.

    Raises:
        ValueError: If the file is not valid JSON or contains an invalid rule.
        TypeError: If the file is not a JSON array, or an entry is not an object.
        OSError: If the file cannot be read.
    """
    rules_path = Path(path)
    try:
        payload = json.loads(rules_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        msg = f"Rules file {rules_path} is not valid JSON: {exc}"
        raise ValueError(msg) from exc
    if not isinstance(payload, list):
        msg = f"Rules file {rules_path} must contain a JSON array of rules."
        raise TypeError(msg)
    rules: list[Rule] = []
    for index, item in enumerate(payload):
        if not isinstance(item, dict):
            msg = f"Rules file {rules_path} entry {index} must be a JSON object."
            raise TypeError(msg)
        try:
            rules.append(Rule.model_validate(item))
        except ValidationError as exc:
            msg = f"Rules file {rules_path} entry {index} is not a valid rule: {exc}"
            raise ValueError(msg) from exc
    return rules


class RuleFiring(TypedDict):
    """One rule firing, recorded in `_rules_firings` and passed to `on_firing`.

    `probability` is present only for `judged_yes`; `timestamp` is UTC ISO 8601.
    """

    rule_name: str
    scope: str
    action: RuleAction
    verdict: RuleVerdict
    model_asked: bool
    timestamp: str
    probability: NotRequired[float]


class RulesState(AgentState):
    """State schema for `RulesMiddleware`.

    Every field is private: rules live in the configuration, and the firing log
    is read through `on_firing` or `agent.get_state(...)` on a checkpointed thread.
    """

    _rules_firings: NotRequired[Annotated[list[RuleFiring], PrivateStateAttr]]
    _rules_blocked_calls: NotRequired[Annotated[dict[str, str], PrivateStateAttr]]
    _rules_pending_reminders: NotRequired[Annotated[list[str], PrivateStateAttr]]


@dataclass(frozen=True)
class _Piece:
    """One unit of assistant output a rule can match."""

    scope: str
    text: str
    tool_call: ToolCall | None = None


@dataclass(frozen=True)
class _CompiledRule:
    """A rule plus its parsed scope and compiled regex."""

    rule: Rule
    kind: str
    path_glob: str | None
    pattern: re.Pattern[str] | None


@dataclass(frozen=True)
class _Firing:
    """A public firing record with the internal detail needed to act on it."""

    rule: Rule
    piece: _Piece
    entry: RuleFiring


def _compile_rule(rule: Rule) -> _CompiledRule:
    """Parse a rule's scope and compile its regex, if it has one."""
    kind, path_glob = _parse_scope(rule.scope)
    pattern = re.compile(rule.condition) if rule.condition is not None else None
    return _CompiledRule(rule=rule, kind=kind, path_glob=path_glob, pattern=pattern)


def _tool_call_text(tool_call: ToolCall) -> str:
    """Render a tool call as JSON for regex matching and judging."""
    payload = {"name": tool_call["name"], "args": tool_call.get("args", {})}
    return json.dumps(payload, ensure_ascii=False, default=str)


def _message_pieces(message: AIMessage) -> list[_Piece]:
    """Split an assistant message into text, thinking, and per-call pieces."""
    texts: list[str] = []
    thinking: list[str] = []
    for block in message.content_blocks:
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
        elif block_type == "reasoning":
            reasoning = block.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                thinking.append(reasoning)
    pieces: list[_Piece] = []
    if texts:
        pieces.append(_Piece(scope="text", text="\n".join(texts)))
    if thinking:
        pieces.append(_Piece(scope="thinking", text="\n".join(thinking)))
    pieces.extend(_Piece(scope=tool_call["name"], text=_tool_call_text(tool_call), tool_call=tool_call) for tool_call in message.tool_calls)
    return pieces


def _current_assistant_message(state: RulesState) -> AIMessage | None:
    """Return the message the model just produced, if it is an assistant message."""
    messages = state.get("messages") or []
    if not messages:
        return None
    last = messages[-1]
    return last if isinstance(last, AIMessage) else None


def _tool_paths(args: Mapping[str, object]) -> list[str]:
    """Collect path-like string arguments from a tool call."""
    paths: list[str] = []
    for key in _PATH_ARGUMENT_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            paths.append(value)
        elif isinstance(value, list):
            paths.extend(item for item in value if isinstance(item, str))
    return paths


def _tool_path_matches(piece: _Piece, pattern: str) -> bool:
    """Return whether a tool call has a path argument matching the glob."""
    if piece.tool_call is None:
        return False
    args = piece.tool_call.get("args") or {}
    return any(PurePosixPath(path).match(pattern) for path in _tool_paths(args))


def _applies(compiled: _CompiledRule, piece: _Piece) -> bool:
    """Return whether a rule is scoped to a piece."""
    if compiled.kind != piece.scope:
        return False
    if compiled.path_glob is None:
        return True
    return _tool_path_matches(piece, compiled.path_glob)


def _judge_state(piece: _Piece) -> dict[str, str]:
    """Build the structured state sent to the decision model for one piece."""
    scope = "tool_call" if piece.tool_call is not None else piece.scope
    return {"scope": scope, "content": piece.text}


class RulesMiddleware(AgentMiddleware[RulesState, ContextT, ResponseT]):
    """Middleware that checks finished assistant output against rules.

    !!! warning "Experimental"

        This middleware is experimental. Its API may change without notice.

    Rules run in `after_model`, after a message is complete: text blocks are one
    piece, reasoning blocks another, and each tool call its own. One judge
    request carries every question for a piece, so rules share the cost.

    `remind` appends a `HumanMessage` naming the rule; if the message also has
    tool calls, it is queued for `before_model`, since a human message between a
    tool call and its results breaks most providers. `block` refuses a tool call
    through `wrap_tool_call` (an error `ToolMessage`, no execution) or replaces a
    text reply with a short refusal. A replacement cannot withdraw text a client
    already received while streaming; it only changes conversation state later
    turns and the stored transcript see.

    The judge call runs with tracing disabled, so content sent to it never
    reaches LangSmith. Judge failures are logged and treated as no verdict, so a
    judged `block` rule does not block while the judge fails.

    Args:
        rules: Rules to check. Dicts are validated into `Rule` instances.
        decision_model: Answers question rules. Required when a rule has a
            `question`; ignored otherwise.
        on_firing: Optional callback per `RuleFiring`. Exceptions are logged and
            suppressed; use it to persist entries, not to control the agent.

    Raises:
        ValueError: If rule names are not unique, or a question rule has no
            `decision_model`.
        TypeError: If `on_firing` is not callable.
        pydantic.ValidationError: If a rule dict is malformed.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    state_schema = RulesState

    def __init__(
        self,
        *,
        rules: Sequence[Rule | Mapping[str, object]],
        decision_model: BaseDecisionModel | None = None,
        on_firing: Callable[[RuleFiring], None] | None = None,
    ) -> None:
        """Initialize the rules middleware.

        Args:
            rules: Rules to check. Dicts are validated into `Rule` instances.
            decision_model: Answers question rules.
            on_firing: Optional callback invoked once per firing.
        """
        coerced = [rule if isinstance(rule, Rule) else Rule.model_validate(rule) for rule in rules]
        names: set[str] = set()
        for rule in coerced:
            if rule.name in names:
                msg = f"RulesMiddleware: duplicate rule name {rule.name!r}."
                raise ValueError(msg)
            names.add(rule.name)
        if decision_model is None and any(rule.question is not None for rule in coerced):
            msg = "RulesMiddleware: `decision_model` is required when a rule has a `question`."
            raise ValueError(msg)
        if on_firing is not None and not callable(on_firing):
            msg = "RulesMiddleware: `on_firing` must be callable."
            raise TypeError(msg)

        self._by_name = {rule.name: rule for rule in coerced}
        self._compiled = tuple(_compile_rule(rule) for rule in coerced)
        self._decision_model = decision_model
        self._on_firing = on_firing

    def before_model(self, state: RulesState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002
        """Inject reminders queued by the previous `after_model` call."""
        return self._inject_pending_reminders(state)

    async def abefore_model(self, state: RulesState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002
        """Async variant of `before_model`. See that method for details."""
        return self._inject_pending_reminders(state)

    def after_model(self, state: RulesState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002
        """Check the finished assistant message and return firing updates."""
        message = _current_assistant_message(state)
        if message is None:
            return None
        return self._compose_update(state, message, self._evaluate(message))

    async def aafter_model(self, state: RulesState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002
        """Async variant of `after_model`. See that method for details."""
        message = _current_assistant_message(state)
        if message is None:
            return None
        return self._compose_update(state, message, await self._aevaluate(message))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Run a tool call unless `after_model` recorded a block for it."""
        call_id = request.tool_call["id"]
        if call_id is None:
            return handler(request)
        error = self._blocked_call_text(request)
        if error is None:
            return handler(request)
        return self._blocked_tool_message(request.tool_call["name"], call_id, error)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Async variant of `wrap_tool_call`. See that method for details."""
        call_id = request.tool_call["id"]
        if call_id is None:
            return await handler(request)
        error = self._blocked_call_text(request)
        if error is None:
            return await handler(request)
        return self._blocked_tool_message(request.tool_call["name"], call_id, error)

    def _evaluate(self, message: AIMessage) -> list[_Firing]:
        """Evaluate every piece of an assistant message synchronously."""
        firings: list[_Firing] = []
        for piece in _message_pieces(message):
            immediate, questions = self._check_piece(piece)
            firings.extend(immediate)
            if questions:
                firings.extend(self._judge_firings(piece, self._ask_judge(piece, questions)))
        return firings

    async def _aevaluate(self, message: AIMessage) -> list[_Firing]:
        """Evaluate every piece of an assistant message asynchronously."""
        firings: list[_Firing] = []
        for piece in _message_pieces(message):
            immediate, questions = self._check_piece(piece)
            firings.extend(immediate)
            if questions:
                firings.extend(self._judge_firings(piece, await self._aask_judge(piece, questions)))
        return firings

    def _check_piece(self, piece: _Piece) -> tuple[list[_Firing], dict[str, Question]]:
        """Apply regex rules to a piece and collect the questions it needs judged."""
        firings: list[_Firing] = []
        questions: dict[str, Question] = {}
        for compiled in self._compiled:
            if not _applies(compiled, piece):
                continue
            if compiled.pattern is not None and compiled.pattern.search(piece.text) is None:
                continue
            rule = compiled.rule
            if rule.question is not None:
                questions[rule.name] = Noul(instructions=rule.question)
            else:
                firings.append(self._firing(rule, piece, verdict="regex_matched", model_asked=False))
        return firings, questions

    def _ask_judge(self, piece: _Piece, questions: dict[str, Question]) -> dict[str, float]:
        """Ask the decision model every question for one piece."""
        if self._decision_model is None:
            return {}
        request: ClassifierRequest = {"state": _judge_state(piece), "questions": questions}
        try:
            # `TracePolicy` covers this middleware's hook span, not the decision
            # model's own run, whose inputs would include the output piece.
            with tracing_context(enabled=False):
                response = self._decision_model.invoke(request)
        except Exception:  # A judge outage must not take down the agent.
            logger.exception("RulesMiddleware judge call failed; judged rules did not fire for this output")
            return {}
        return {name: answer.noul for name, answer in response.nouls.items()}

    async def _aask_judge(self, piece: _Piece, questions: dict[str, Question]) -> dict[str, float]:
        """Async variant of `_ask_judge`. See that method for details."""
        if self._decision_model is None:
            return {}
        request: ClassifierRequest = {"state": _judge_state(piece), "questions": questions}
        try:
            with tracing_context(enabled=False):
                response = await self._decision_model.ainvoke(request)
        except Exception:  # A judge outage must not take down the agent.
            logger.exception("RulesMiddleware judge call failed; judged rules did not fire for this output")
            return {}
        return {name: answer.noul for name, answer in response.nouls.items()}

    def _judge_firings(self, piece: _Piece, probabilities: dict[str, float]) -> list[_Firing]:
        """Turn judge probabilities into firings at or above the threshold."""
        firings: list[_Firing] = []
        for name, probability in probabilities.items():
            if probability < _QUESTION_THRESHOLD:
                continue
            rule = self._by_name.get(name)
            if rule is None:
                continue
            firings.append(self._firing(rule, piece, verdict="judged_yes", model_asked=True, probability=probability))
        return firings

    @staticmethod
    def _firing(
        rule: Rule,
        piece: _Piece,
        *,
        verdict: RuleVerdict,
        model_asked: bool,
        probability: float | None = None,
    ) -> _Firing:
        """Build a firing record and its internal wrapper."""
        entry: RuleFiring = {
            "rule_name": rule.name,
            "scope": rule.scope,
            "action": rule.action,
            "verdict": verdict,
            "model_asked": model_asked,
            "timestamp": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if probability is not None:
            entry["probability"] = probability
        return _Firing(rule=rule, piece=piece, entry=entry)

    def _compose_update(self, state: RulesState, message: AIMessage, firings: list[_Firing]) -> dict[str, Any] | None:
        """Build the state update for a set of firings."""
        if not firings:
            return None
        for firing in firings:
            self._notify(firing.entry)

        reply_blocks, reminders, tool_blocks = self._collect_actions(firings)
        update: dict[str, Any] = {
            "_rules_firings": [*(state.get("_rules_firings") or []), *(firing.entry for firing in firings)],
        }
        blocked = dict(state.get("_rules_blocked_calls") or {})
        for call_id, names in tool_blocks.items():
            blocked[call_id] = self._blocked_tool_text(names)
        if blocked:
            update["_rules_blocked_calls"] = blocked

        messages: list[AnyMessage] = []
        if reply_blocks:
            messages.append(self._refusal_message(message, reply_blocks))
        if reminders:
            if message.tool_calls:
                update["_rules_pending_reminders"] = [*(state.get("_rules_pending_reminders") or []), *reminders]
            else:
                messages.extend(self._reminder_message(text) for text in reminders)
        if messages:
            update["messages"] = messages
        return update

    @staticmethod
    def _collect_actions(firings: list[_Firing]) -> tuple[list[str], list[str], dict[str, list[str]]]:
        """Group firing actions into reply blocks, reminders, and tool blocks."""
        reply_blocks: list[str] = []
        reminders: list[str] = []
        tool_blocks: dict[str, list[str]] = {}
        for firing in firings:
            if firing.rule.action == "remind":
                reminders.append(RulesMiddleware._reminder_text(firing))
            elif firing.piece.tool_call is None:
                reply_blocks.append(firing.rule.name)
            else:
                call_id = firing.piece.tool_call["id"]
                if call_id is None:
                    logger.warning("RulesMiddleware cannot block a tool call without an id; rule %r was not enforced", firing.rule.name)
                    continue
                tool_blocks.setdefault(call_id, []).append(firing.rule.name)
        return reply_blocks, reminders, tool_blocks

    def _notify(self, entry: RuleFiring) -> None:
        """Pass one firing to the caller's callback, if any."""
        if self._on_firing is None:
            return
        try:
            self._on_firing(entry)
        except GraphBubbleUp:
            # A callback may interrupt (e.g. to hold a firing for review).
            raise
        except Exception:  # A persistence callback must not break the agent.
            logger.exception("RulesMiddleware on_firing callback raised")

    @staticmethod
    def _reminder_text(firing: _Firing) -> str:
        """Build the reminder message text naming the rule."""
        rule = firing.rule
        detail = rule.question or f"its pattern {rule.condition!r}"
        return f"Rule reminder from the rules middleware: rule {rule.name!r} fired for {rule.scope} output ({detail}). Address it before continuing."

    @staticmethod
    def _refusal_message(message: AIMessage, rule_names: list[str]) -> AIMessage:
        """Replace an assistant reply's content with a short refusal."""
        names = ", ".join(rule_names)
        refusal = f"Blocked by the rules middleware: {names}. The reply was withheld."
        return message.model_copy(update={"content": refusal})

    @staticmethod
    def _blocked_tool_text(rule_names: list[str]) -> str:
        """Build the error text returned for a blocked tool call."""
        names = ", ".join(rule_names)
        return f"Blocked by the rules middleware: {names}. The tool was not executed. Revise the call before trying again."

    @staticmethod
    def _blocked_call_text(request: ToolCallRequest) -> str | None:
        """Return the recorded block text for a tool call, if there is one."""
        call_id = request.tool_call["id"]
        if call_id is None:
            return None
        blocked = request.state.get("_rules_blocked_calls") or {}
        text = blocked.get(call_id)
        return text if isinstance(text, str) else None

    @staticmethod
    def _blocked_tool_message(tool_name: str, tool_call_id: str, error: str) -> ToolMessage:
        """Build the error `ToolMessage` for a blocked tool call."""
        return ToolMessage(
            content=error,
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error",
        )

    @staticmethod
    def _reminder_message(text: str) -> HumanMessage:
        """Build a reminder message tagged with this middleware's source."""
        return add_notification_metadata(
            HumanMessage(content=text, name=RULES_MESSAGE_SOURCE),
            source=RULES_MESSAGE_SOURCE,
        )

    @staticmethod
    def _inject_pending_reminders(state: RulesState) -> dict[str, Any] | None:
        """Return queued reminders as messages and clear the queue."""
        pending = state.get("_rules_pending_reminders") or []
        if not pending:
            return None
        return {
            "messages": [RulesMiddleware._reminder_message(text) for text in pending],
            "_rules_pending_reminders": [],
        }


__all__ = [
    "RULES_MESSAGE_SOURCE",
    "Rule",
    "RuleAction",
    "RuleFiring",
    "RuleVerdict",
    "RulesMiddleware",
    "RulesState",
    "load_rules",
]
