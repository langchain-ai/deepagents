"""Persist exact-name approval policies separately from invocation snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import unicodedata
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
from pathlib import Path  # noqa: TC003  # Store constructor annotations are inspected at runtime.
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from langchain_core.tools import tool
from langgraph.types import Command

from deepagents_talon._files import (
    atomic_write,
    locked_path,
    open_regular,
    read_bounded,
    replace_non_symlink,
)

if TYPE_CHECKING:
    from langchain.agents.middleware import InterruptOnConfig
    from langchain_core.tools import BaseTool

    from deepagents_talon.hooks import TalonHooks
    from deepagents_talon.interfaces import ToolApprovalDecision

_MAX_BYTES = 1_048_576
_MAX_TOOLS = 4096
_MAX_NAME = 256
_DEFAULTS = dict.fromkeys(
    (
        "update_tool_approvals",
        "delete_conversations",
        "update_mcp_server",
        "start_async_task",
        "send_message",
    ),
    True,
)


def _validate(document: object) -> dict[str, bool]:
    if not isinstance(document, Mapping) or len(document) > _MAX_TOOLS:
        msg = "Invalid tool approvals mapping."
        raise ValueError(msg)
    result = {}
    for name, value in document.items():
        if (
            not isinstance(name, str)
            or not 0 < len(name) <= _MAX_NAME
            or name != name.strip()
            or any(c in "*?[]" or unicodedata.category(c).startswith("C") for c in name)
            or type(value) is not bool
        ):
            msg = "Invalid tool approval entry."
            raise ValueError(msg)
        result[name] = value
    return result


def _unique_entries(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            msg = "Duplicate tool approval entry."
            raise ValueError(msg)
        result[name] = value
    return result


@dataclass(frozen=True)
class ApprovalSnapshot:
    """Immutable byte revision and exact-name policy; unspecified tools need no prompt."""

    revision: str
    approvals: Mapping[str, bool]

    def __post_init__(self) -> None:
        """Copy and freeze validated policy entries."""
        object.__setattr__(self, "approvals", MappingProxyType(_validate(self.approvals)))

    @property
    def interrupt_on(self) -> dict[str, bool | InterruptOnConfig]:
        """Return fresh approve/reject interrupts for enabled exact names."""
        return {
            name: {"allowed_decisions": ["approve", "reject"]}
            for name, enabled in self.approvals.items()
            if enabled
        }


ACTIVE_APPROVALS: ContextVar[ApprovalSnapshot | None] = ContextVar("ACTIVE_APPROVALS", default=None)
APPROVAL_OPERATOR: ContextVar[bool] = ContextVar("APPROVAL_OPERATOR", default=False)

SubagentApprovalCallback = Callable[
    [str, Sequence[Mapping[str, object]]],
    Awaitable[tuple["ToolApprovalDecision", str | None]],
]


@dataclass(frozen=True, slots=True)
class SubagentApprovalContext:
    """Approval resume hook bound to a checkpointed Planner Worker run."""

    request_approval: SubagentApprovalCallback

    async def resolve(self, interrupts: Sequence[object]) -> dict[str, object]:
        """Apply the Worker's approval decision to its pending interrupts."""
        batch = extract_approval_batch(interrupts)
        return batch.resume(*await self.request_approval(*batch.request_args()))


ACTIVE_SUBAGENT_APPROVAL: ContextVar[SubagentApprovalContext | None] = ContextVar(
    "ACTIVE_SUBAGENT_APPROVAL", default=None
)

DEFAULT_MAX_SUBAGENT_APPROVAL_ROUNDS = 20


@dataclass(frozen=True, slots=True)
class ApprovalBatch:
    """Validated HITL actions and any separately handled interrupt responses."""

    actions: dict[str, tuple[Mapping[str, object], ...]]
    other_responses: dict[str, object]

    def request_args(self) -> tuple[str, tuple[Mapping[str, object], ...]]:
        """Return the first HITL interrupt ID and the actions shown in one prompt."""
        return next(iter(self.actions)), tuple(
            action for batch in self.actions.values() for action in batch
        )

    def resume(
        self, decision: ToolApprovalDecision, reject_message: str | None
    ) -> dict[str, object]:
        """Apply one operator decision to every action, preserving interrupt boundaries."""
        return {
            **self.other_responses,
            **{
                interrupt_id: {
                    "decisions": approval_decision_payload(
                        decision, count=len(batch), reject_message=reject_message
                    )
                }
                for interrupt_id, batch in self.actions.items()
            },
        }


def extract_approval_batch(
    interrupts: Sequence[object],
    *,
    other_response: Callable[[object], object | None] | None = None,
) -> ApprovalBatch:
    """Extract unique resumable HITL batches and optionally handle other interrupt types."""
    actions: dict[str, tuple[Mapping[str, object], ...]] = {}
    other_responses: dict[str, object] = {}
    for interrupt in interrupts:
        interrupt_id = getattr(interrupt, "id", None)
        if (
            not isinstance(interrupt_id, str)
            or not interrupt_id
            or interrupt_id in actions
            or interrupt_id in other_responses
        ):
            msg = "agent returned approval interrupts without unique resumable ids"
            raise RuntimeError(msg)
        value = getattr(interrupt, "value", None)
        response = other_response(value) if other_response is not None else None
        if response is None:
            actions[interrupt_id] = _action_requests(value)
        else:
            other_responses[interrupt_id] = response
    if not actions and not other_responses:
        msg = "agent returned approval interrupts without resumable ids"
        raise RuntimeError(msg)
    return ApprovalBatch(actions, other_responses)


async def resume_interrupts[State](  # noqa: PLR0913  # Each caller supplies its graph and approval policies.
    state: State,
    hooks: TalonHooks | None,
    approve: Callable[[Sequence[object]], Awaitable[dict[str, object]]] | None,
    invoke: Callable[[Command], Awaitable[State]],
    *,
    recursion_limit: int,
    approval_limit: int,
) -> State:
    """Resume hook and approval interrupts until completion, pause, or the caller's limit."""
    approvals = 0
    for _ in range(max(recursion_limit, approval_limit)):
        if not (interrupts := _interrupts(state)):
            return state
        pending, responses = await hooks.resume(interrupts) if hooks else (interrupts, {})
        if pending:
            if approve is None:
                return state
            if approvals >= approval_limit:
                break
            approvals += 1
            responses.update(await approve(pending))
        state = await invoke(Command(resume=responses))
    msg = "hook or tool approval resume limit exceeded"
    raise RuntimeError(msg)


def _interrupts(state: object) -> tuple[object, ...]:
    interrupts = state.get("__interrupt__") if isinstance(state, Mapping) else None
    if not isinstance(interrupts, Sequence) or isinstance(interrupts, (str, bytes, bytearray)):
        return ()
    return tuple(interrupts)


def _action_requests(value: object) -> tuple[Mapping[str, object], ...]:
    requests = value.get("action_requests") if isinstance(value, Mapping) else None
    if (
        not isinstance(requests, Sequence)
        or isinstance(requests, (str, bytes, bytearray))
        or not requests
        or any(not isinstance(item, Mapping) for item in requests)
    ):
        msg = "Received malformed tool approval action requests"
        raise ValueError(msg)
    return tuple(cast("Mapping[str, object]", item) for item in requests)


def approval_decision_payload(
    decision: ToolApprovalDecision,
    *,
    count: int,
    reject_message: str | None = None,
) -> list[dict[str, str]]:
    """Build LangGraph HumanInTheLoopMiddleware decision entries for one interrupt."""
    if decision == "approve":
        return [{"type": "approve"} for _ in range(count)]
    entry: dict[str, str] = {"type": "reject"}
    if reject_message:
        entry["message"] = reject_message
    return [dict(entry) for _ in range(count)]


class ToolApprovalStore:
    """Manage one operator-selected policy file with byte-revision compare-and-swap."""

    def __init__(self, path: Path) -> None:
        """Fix the parent directory without following the final path component."""
        self._path = path.parent.resolve() / path.name

    def ensure(self) -> ApprovalSnapshot:
        """Materialize defaults only when missing; fail on invalid existing policy."""
        with locked_path(self._path):
            try:
                return self.read()
            except FileNotFoundError:
                with suppress(FileExistsError):
                    self._write(_DEFAULTS, create=True)
                return self.read()

    def read(self) -> ApprovalSnapshot:
        """Read a bounded regular file without following symlinks; invalid policy raises."""
        with open_regular(
            self._path, ValueError("Tool approvals must be a regular file.")
        ) as stream:
            raw = read_bounded(stream, _MAX_BYTES, ValueError("Tool approvals file is too large."))
        document = json.loads(raw, object_pairs_hook=_unique_entries)
        return ApprovalSnapshot(hashlib.sha256(raw).hexdigest(), _validate(document))

    def _write(self, approvals: Mapping[str, bool], *, create: bool = False) -> None:
        raw = (json.dumps(dict(approvals), indent=2, sort_keys=True) + "\n").encode()
        if len(raw) > _MAX_BYTES:
            msg = "Tool approvals file is too large."
            raise ValueError(msg)
        publish = (
            os.link
            if create
            else partial(
                replace_non_symlink, error=ValueError("Tool approvals must not be a symlink.")
            )
        )
        atomic_write(self._path, raw, prefix=".tools-", publish=publish)

    def update(self, updates: dict[str, object], expected_revision: str) -> dict[str, object]:
        """Atomically merge a validated batch only when the persisted byte revision matches."""
        try:
            validated = _validate(updates)
            with locked_path(self._path):
                previous = self.read()
                if previous.revision != expected_revision:
                    return {"status": "conflict", "message": "Read tool approvals again."}
                merged = _validate(dict(previous.approvals) | validated)
                if merged != previous.approvals:
                    self._write(merged)
                saved = self.read()
        except TimeoutError:
            return {"status": "conflict", "message": "Tool approvals are busy; try again."}
        except OSError, ValueError, TypeError, RecursionError:
            return {"status": "error", "message": "Cannot update tool approvals."}
        return {
            "status": "updated",
            "persisted_revision": saved.revision,
            "tools": dict(saved.approvals),
            "available": "next_invocation",
        }

    def view(self, active: ApprovalSnapshot) -> dict[str, object]:
        """Show persisted policy separately from the unchanged invocation snapshot."""
        result: dict[str, object] = {
            "active_revision": active.revision,
            "active_tools": dict(active.approvals),
        }
        try:
            saved = self.read()
        except OSError, ValueError, TypeError, RecursionError:
            return result | {
                "status": "error",
                "message": "Cannot read persisted tool approvals.",
                "persisted_revision": None,
                "tools": None,
                "saved_changes_inactive": None,
            }
        return result | {
            "persisted_revision": saved.revision,
            "tools": dict(saved.approvals),
            "saved_changes_inactive": saved.revision != active.revision,
        }

    def tools(self, active: ApprovalSnapshot) -> tuple[BaseTool, BaseTool]:
        """Bind read/update tools to an invocation snapshot, not future saved policy."""

        @tool
        def get_tool_approvals() -> dict[str, object]:
            """Read saved and invocation policies; saved changes apply next invocation only."""
            return self.view(active)

        @tool
        def update_tool_approvals(
            updates: dict[str, object], expected_revision: str
        ) -> dict[str, object]:
            """Save an operator-authorized batch for next invocation; old snapshots stay unchanged.

            Args:
                updates: Exact tool names mapped to booleans; false disables prompting,
                    not operator authorization. Unspecified entries are preserved.
                expected_revision: persisted_revision from get_tool_approvals, for CAS.
            """
            if APPROVAL_OPERATOR.get() is not True or ACTIVE_APPROVALS.get() is None:
                return {"status": "error", "message": "Operator authorization is required."}
            result = self.update(updates, expected_revision)
            if result.get("status") == "updated":
                return result | self.view(active)
            return result

        return get_tool_approvals, update_tool_approvals
