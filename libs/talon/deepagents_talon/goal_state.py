"""Conversation-local numbering and durable goal state. Execution history lives in LangGraph."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from langchain_core.messages import AnyMessage  # noqa: TC002  # Pydantic resolves at runtime.
from pydantic import BaseModel, Field

from deepagents_talon.attention import Attention  # noqa: TC001  # Pydantic resolves at runtime.
from deepagents_talon.interfaces import (
    ToolApprovalDecision,  # noqa: TC001  # Pydantic resolves at runtime.
)


class Verification(BaseModel):
    """A finished turn awaiting a verdict on its checkpointed evidence."""

    revision: str
    result: str


class Goal(BaseModel):
    """One independent execution, including its next runnable condition."""

    thread: str = Field(default_factory=lambda: f"goal:{uuid4().hex}")
    root: str
    provider: str
    chat: str
    history_chat: str
    is_dm: bool
    owner: str
    from_self: bool
    number: int
    objective: str
    rubric: str
    revision: str = Field(default_factory=lambda: uuid4().hex)
    pending_result: str = ""
    model: str | None
    effort: str | None
    seed: list[AnyMessage] = Field(default_factory=list)
    status: Literal["active", "waiting", "paused", "blocked", "completed"] = "active"
    due: float = 0
    verification: Verification | None = None
    failures: int = 0
    stalls: int = 0
    best_score: int = 0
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
        detail = self.pending_result or self.feedback
        return f"{title}\n{self.rubric}\n{detail}".strip()


class Ledger(BaseModel):
    """Keep high-water marks even when the last goal is cleared."""

    numbers: dict[str, int] = Field(default_factory=dict)
    items: dict[str, Goal] = Field(default_factory=dict)
