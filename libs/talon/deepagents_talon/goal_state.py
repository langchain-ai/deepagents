"""Conversation-local numbering and durable goal state. Execution history lives in LangGraph."""

from datetime import UTC, datetime
from typing import Literal, Self
from uuid import uuid4

from langchain_core.messages import AnyMessage  # noqa: TC002  # Pydantic resolves at runtime.
from pydantic import BaseModel, Field, model_validator

from deepagents_code.formatting import format_duration
from deepagents_talon.attention import Attention  # noqa: TC001  # Pydantic resolves at runtime.
from deepagents_talon.credential_sinks import redact_credentials
from deepagents_talon.goal_grading import Observation, Verdict, retain
from deepagents_talon.interfaces import (
    ToolApprovalDecision,  # noqa: TC001  # Pydantic resolves at runtime.
)

_BRIEF_WIDTH = 80
_ARCHIVE_LIMIT = 128


def _short(text: str) -> str:
    line = " ".join(redact_credentials(text).split())
    return line[: _BRIEF_WIDTH - 1] + "…" if len(line) > _BRIEF_WIDTH else line


class Verification(BaseModel):
    """A finished turn awaiting a verdict on its checkpointed evidence."""

    revision: str
    result: str


class ReviewedResult(Verification):
    """Latest result that received a rubric verdict."""

    verdict: Verdict


class Goal(BaseModel):
    """One independent execution, including its next runnable condition."""

    thread: str = Field(default_factory=lambda: f"goal:{uuid4().hex}")
    root: str
    provider: str
    chat: str
    history_chat: str
    parent_chat: str = ""
    is_dm: bool
    owner: str
    from_self: bool
    number: int
    objective: str
    rubric: str
    revision: str = Field(default_factory=lambda: uuid4().hex)
    pending_result: str = ""
    confirm_completion: bool = False
    model: str | None
    effort: str | None
    seed: list[AnyMessage] = Field(default_factory=list)
    status: Literal["active", "waiting", "paused", "blocked", "completed"] = "active"
    resume_when: str = ""
    due: float = 0
    verification: Verification | None = None
    evidence: list[Observation] = Field(default_factory=list)
    archived_evidence: list[Observation] = Field(default_factory=list)
    verification_files: list[str] = Field(default_factory=list)
    failures: int = 0
    stalls: int = 0
    rejected_waits: int = 0
    best_score: int = 0
    latest_review: ReviewedResult | None = None
    last_check: Observation | None = None
    wait_reason: str = ""
    wait_until_due: bool = False
    retry_reason: str = ""
    owner_answer: str = ""
    owner_answer_consumed: bool = False
    review_pending: bool = False
    files_enabled: bool = False
    feedback: str = ""
    interrupted: bool = False
    attention: Attention | None = None
    decision: ToolApprovalDecision | None = None

    @model_validator(mode="after")
    def _restore_legacy_retry(self) -> Self:
        if "retry_reason" not in self.model_fields_set and self.wait_reason in {
            "Execution failed. Inspect prior actions before retrying.",
            "Retry verification of the saved result.",
            "Retry work after a nonpassing rubric verdict.",
        }:
            self.retry_reason, self.wait_reason = self.wait_reason, ""
        return self

    def revise(self, objective: str, rubric: str) -> None:
        """Start a new revision after invalidating prior work.

        Args:
            objective: Updated owner request.
            rubric: Accepted criteria for the new request.
        """
        self.objective, self.rubric = objective, rubric
        self.revision = uuid4().hex
        self.evidence = []
        self.archived_evidence = []
        self.verification_files = []
        self.last_check = None
        self.confirm_completion = False
        self.pending_result = ""
        self.verification = None
        self.latest_review = None
        self.feedback = ""
        self.wait_reason = self.retry_reason = ""
        self.wait_until_due = False
        self.owner_answer = ""
        self.owner_answer_consumed = False
        self.files_enabled = False
        self.best_score = self.rejected_waits = 0
        self.status = "active"

    def observe(self, item: Observation) -> None:
        """Keep displaced checks searchable without widening the grading transcript.

        Args:
            item: Redacted tool observation for this revision.
        """
        kept = retain(self.evidence, item)
        if len(kept) <= len(self.evidence):
            remaining = set(kept)
            displaced = [
                check
                for check in self.evidence
                if check not in remaining and check.source not in {"task", "start_async_task"}
            ]
            self.archived_evidence = [*self.archived_evidence, *displaced][-_ARCHIVE_LIMIT:]
        self.evidence = kept

    def _title(self, objective: str) -> str:
        when = (
            f" until {datetime.fromtimestamp(self.due, UTC).isoformat()}"
            if self.status == "waiting"
            else ""
        )
        return f"Goal {self.number} ({self.status}{when}): {objective}"

    @property
    def _latest_check(self) -> Observation | None:
        if self.wait_reason:
            return self.last_check
        return self.evidence[-1] if self.evidence else None

    def report(self, now: float, *, compact: bool = False) -> str:
        """Label saved observations with their age when the owner asks for progress.

        Args:
            now: Current Unix timestamp.
            compact: Show a short progress entry for the goal list.

        Returns:
            Saved progress and next action, or the complete goal summary.
        """
        if self.review_pending and not self.is_dm:
            return (
                f"Goal {self.number} paused. File-derived criteria require a private chat. "
                f"Start there or send /goal amend {self.number} <objective> here."
            )
        check = self._latest_check
        age = format_duration(max(0, now - check.checked_at)) if check else ""
        if not compact:
            stamp = f"Last check {age} ago" if check else "No check recorded"
            return f"{self.summary()}\n{stamp}"
        progress = "Check pending" if check and self.wait_reason else "Progress unknown"
        if self.latest_review:
            verdict = self.latest_review.verdict
            progress = (
                "Grade passed" if verdict.passed else f"Grade failed ({verdict.score} verified)"
            )
        if check:
            when = datetime.fromtimestamp(check.checked_at, UTC).isoformat()
            progress += f" · Saved check {check.source} {when} ({age} ago)"
        title = self._title(_short(self.objective))
        return f"{title}\n{progress} · Next: {_short(self._next_step())}"

    def _next_step(self) -> str:
        if self.status == "paused":
            return (
                f"Resume when {self.resume_when}"
                if self.resume_when
                else f"/goal resume {self.number}"
            )
        if self.status == "blocked" and self.attention:
            item = self.attention
            if item.delivered and item.questions:
                return item.questions[item.index].question
            return f"Review decision in /goal show {self.number}"
        if self.failures or self.verification:
            return self.retry_reason or "Verify saved result"
        if self.latest_review and not self.wait_reason:
            verdict = self.latest_review.verdict
            return f"Verify {verdict.missing}" if verdict.missing else verdict.feedback
        return self._public_wait or self.retry_reason or "Continue work"

    @property
    def _public_wait(self) -> str:
        # Wait reasons can quote tool output verbatim.
        if self.wait_reason and (self.last_check or self.evidence):
            return "Recheck dependency"
        return self.wait_reason

    def summary(self) -> str:
        """Show current criteria, schedule and latest feedback."""
        return "\n".join([self._title(self.objective), self.rubric, *self.details()])

    def _saved_checks(self, *, for_turn: bool) -> list[str]:
        check = self._latest_check
        checks = [("Saved check", check)] if check else []
        if self.wait_reason and self.interrupted and self.evidence and self.evidence[-1] != check:
            checks.append(("Interrupted check", self.evidence[-1]))
        details = []
        for label, item in checks:
            when = datetime.fromtimestamp(item.checked_at, UTC).isoformat()
            result = f": {item.observation}" if for_turn else ""
            details.append(f"{label} ({item.source}, {when}){result}")
        if self.wait_reason:
            reason = self.wait_reason if for_turn else self._public_wait
            details.append(f"Pending: {reason}")
        return details

    def details(self, *, for_turn: bool = False) -> list[str]:
        """Keep results, rubric feedback, and owner input separate."""
        details = []
        if self.resume_when:
            details.append(f"Resume when {self.resume_when}")
        if self.review_pending:
            details.append(
                f"Review these file-derived criteria. Send /goal resume {self.number} "
                f"to accept or /goal amend {self.number} <objective> to revise."
            )
        if self.latest_review:
            review = self.latest_review
            outcome = "passed" if review.verdict.passed else "not passed"
            details.extend(
                (
                    f"Last reviewed result: {review.result}",
                    f"Rubric ({outcome}): {review.verdict.feedback}",
                )
            )
        elif self.pending_result:
            details.append(f"Result: {self.pending_result}")
        if self.verification:
            details.append(f"Result awaiting review: {self.verification.result}")
        details.extend(self._saved_checks(for_turn=for_turn))
        if self.retry_reason and (for_turn or not self.rejected_waits):
            details.append(f"Retry: {self.retry_reason}")
        if self.owner_answer and not (for_turn and self.owner_answer_consumed):
            details.append(f"Owner clarification: {self.owner_answer}")
        if self.feedback:
            details.append(f"Previous feedback: {self.feedback}")
        return details


class Ledger(BaseModel):
    """Keep high-water marks even when the last goal is cleared."""

    numbers: dict[str, int] = Field(default_factory=dict)
    items: dict[str, Goal] = Field(default_factory=dict)
