"""Conversation-local numbering and durable goal state. Execution history lives in LangGraph."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from langchain_core.messages import AnyMessage  # noqa: TC002  # Pydantic resolves at runtime.
from pydantic import BaseModel, Field

from deepagents_talon.attention import Attention  # noqa: TC001  # Pydantic resolves at runtime.
from deepagents_talon.goal_grading import Verdict  # noqa: TC001  # Pydantic resolves at runtime.
from deepagents_talon.interfaces import (
    ToolApprovalDecision,  # noqa: TC001  # Pydantic resolves at runtime.
)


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
    due: float = 0
    verification: Verification | None = None
    failures: int = 0
    stalls: int = 0
    best_score: int = 0
    latest_review: ReviewedResult | None = None
    wait_reason: str = ""
    owner_direction: str = ""
    owner_answer: str = ""
    owner_answer_consumed: bool = False
    files_enabled: bool = False
    feedback: str = ""
    interrupted: bool = False
    attention: Attention | None = None
    decision: ToolApprovalDecision | None = None

    def summary(self) -> str:
        """Show current criteria, schedule and latest feedback."""
        when = (
            f" until {datetime.fromtimestamp(self.due, UTC).isoformat()}"
            if self.status == "waiting"
            else ""
        )
        title = f"Goal {self.number} ({self.status}{when}): {self.objective}"
        return "\n".join([title, self.rubric, *self.details()])

    def details(self, *, for_turn: bool = False) -> list[str]:
        """Keep results, rubric feedback, and owner input separate."""
        details = []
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
        if self.wait_reason:
            details.append(f"Wait or retry reason: {self.wait_reason}")
        if self.owner_direction:
            details.append(f"Owner direction: {self.owner_direction}")
        if self.owner_answer and not (for_turn and self.owner_answer_consumed):
            details.append(f"Owner clarification: {self.owner_answer}")
        if self.feedback:
            details.append(f"Previous feedback: {self.feedback}")
        return details


class Ledger(BaseModel):
    """Keep high-water marks even when the last goal is cleared."""

    numbers: dict[str, int] = Field(default_factory=dict)
    items: dict[str, Goal] = Field(default_factory=dict)
