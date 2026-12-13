"""Tests for resolving `dcode -r <id> -n ...` into a resumable thread."""

from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_code.client.headless_resume import (
    ResumeError,
    ResumeTarget,
    cwd_conflict,
    persisted_model,
    resolve_resume_target,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> dict[str, AsyncMock]:
    """Replace the session-store lookups with an existing, policy-clean thread."""
    mocks = {
        "thread_exists": AsyncMock(return_value=True),
        "find_similar_threads": AsyncMock(return_value=[]),
        "get_thread_agent": AsyncMock(return_value="coder"),
        "get_thread_cwd": AsyncMock(return_value="/work"),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(f"deepagents_code.sessions.{name}", mock)
    monkeypatch.setattr("deepagents_code.resume_policy.resume_cutoff", lambda: None)
    return mocks


class TestResolveResumeTarget:
    @pytest.mark.usefixtures("sessions")
    async def test_existing_thread(self) -> None:
        target = await resolve_resume_target("t-1")
        assert target == ResumeTarget("t-1", agent_name="coder", cwd="/work")

    async def test_missing_thread_suggests_similar_ids(
        self, sessions: dict[str, AsyncMock]
    ) -> None:
        sessions["thread_exists"].return_value = False
        sessions["find_similar_threads"].return_value = ["t-10", "t-11"]
        with pytest.raises(ResumeError, match=r"'t-1' not found\. Did you mean: t-10"):
            await resolve_resume_target("t-1")

    @pytest.mark.usefixtures("sessions")
    async def test_resume_age_policy_blocks(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "deepagents_code.resume_policy.thread_resume_block",
            AsyncMock(return_value="Thread t-1 cannot be resumed because it is old."),
        )
        with pytest.raises(ResumeError, match="cannot be resumed"):
            await resolve_resume_target("t-1")


class TestCwdConflict:
    def test_same_directory(self, tmp_path: Path) -> None:
        target = ResumeTarget("t-1", agent_name="coder", cwd=str(tmp_path))
        assert cwd_conflict(target, str(tmp_path)) is None

    def test_other_directory(self, tmp_path: Path) -> None:
        origin = tmp_path / "origin"
        origin.mkdir()
        target = ResumeTarget("t-1", agent_name=None, cwd=str(origin))
        message = cwd_conflict(target, str(tmp_path))
        assert message is not None
        assert str(origin.resolve()) in message

    def test_missing_directory(self, tmp_path: Path) -> None:
        target = ResumeTarget("t-1", agent_name=None, cwd=str(tmp_path / "gone"))
        message = cwd_conflict(target, str(tmp_path))
        assert message is not None
        assert "no longer available" in message


def test_persisted_model() -> None:
    assert persisted_model(
        {"_model_spec": " openai:x ", "_model_params": {"temperature": 0}}
    ) == ("openai:x", {"temperature": 0})
    assert persisted_model({"_model_spec": "openai:x", "_model_params": "bad"}) == (
        "openai:x",
        None,
    )
    assert persisted_model({"_model_spec": "  "}) is None


@pytest.mark.parametrize(
    ("thread_model", "saved", "expected"),
    [
        ("openai:thread", None, "openai:thread"),
        ("openai:thread", "openai:other", "openai:thread"),
        (None, "openai:other", "openai:other"),
        (None, None, None),
    ],
)
async def test_resume_launch_uses_thread_model(
    monkeypatch: pytest.MonkeyPatch,
    thread_model: str | None,
    saved: str | None,
    expected: str | None,
) -> None:
    from deepagents_code.client.headless_resume import resume_launch_model
    from deepagents_code.model_config import ModelConfig, NoModelConfiguredError

    checkpoint = SimpleNamespace(
        checkpoint={"channel_values": {"_model_spec": thread_model}}
    )

    @asynccontextmanager
    async def checkpointer() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(aget_tuple=AsyncMock(return_value=checkpoint))

    monkeypatch.setattr("deepagents_code.sessions.get_checkpointer", checkpointer)
    monkeypatch.setattr(
        ModelConfig, "load", classmethod(lambda _cls: ModelConfig(default_model=saved))
    )
    if expected is None:
        with pytest.raises(NoModelConfiguredError, match="No model configured"):
            await resume_launch_model("t-1")
    else:
        assert await resume_launch_model("t-1") == expected


@pytest.mark.parametrize(
    ("stored", "spec"),
    [
        ("openai:thread", "openai:thread"),
        ("  openai:thread\n", "openai:thread"),
        ("thread-alias", "thread-alias"),
        ("ollama:family:8b", "ollama:family:8b"),
        ("openrouter:vendor/model", "openrouter:vendor/model"),
        ("", None),
        ("   ", None),
        (None, None),
        (7, None),
        (["openai:thread"], None),
    ],
)
async def test_resume_launch_reads_the_spec_as_the_agent_does(
    monkeypatch: pytest.MonkeyPatch, stored: object, spec: str | None
) -> None:
    """The model read before the server spawn matches `coerce_model_spec`.

    The launch path reads the stored spec without the agent middleware stack.
    For each stored form it must give the value that the agent's reader gives,
    and the saved default when the thread has no usable spec.
    """
    from deepagents_code.client.headless_resume import resume_launch_model
    from deepagents_code.model_config import ModelConfig
    from deepagents_code.resume_state import coerce_model_spec

    checkpoint = SimpleNamespace(checkpoint={"channel_values": {"_model_spec": stored}})

    @asynccontextmanager
    async def checkpointer() -> AsyncIterator[SimpleNamespace]:
        yield SimpleNamespace(aget_tuple=AsyncMock(return_value=checkpoint))

    monkeypatch.setattr("deepagents_code.sessions.get_checkpointer", checkpointer)
    monkeypatch.setattr(
        ModelConfig,
        "load",
        classmethod(lambda _cls: ModelConfig(default_model="openai:saved")),
    )
    selection = persisted_model({"_model_spec": stored})

    assert coerce_model_spec(stored) == spec
    assert (selection[0] if selection else None) == spec
    assert await resume_launch_model("t-1") == (spec or "openai:saved")
