"""Exercise the goal grader through the host and SDK."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from deepagents_talon.authorization import current_authorization_invocation
from deepagents_talon.goal_grading import Observation
from deepagents_talon.goal_verification import evidence_search
from deepagents_talon.interfaces import ChannelMessage
from deepagents_talon.runtime import DeepAgentRuntime
from tests.unit_tests.test_goal_attention import until
from tests.unit_tests.test_goal_restart import _boot
from tests.unit_tests.test_skill_mcp import ToolRecorder, call

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_talon.goal_state import Goal
    from tests.unit_tests.test_goal_attention import Chat


def test_saved_web_results_are_excluded_from_rechecks() -> None:
    search = evidence_search(
        [Observation("fetch_url", "build page", 2), Observation("ci", "build passed", 1)]
    )
    assert "build passed" in search.invoke({"query": "build"})
    assert not search.invoke({"query": "page"})


def _grade(*, passed: bool) -> AIMessage:
    return call(
        "GraderResponse",
        result="satisfied" if passed else "needs_revision",
        explanation="Verified" if passed else "Missing proof",
        criteria=[
            {"name": "Built", "passed": True},
            {"name": "Tested", "passed": True}
            if passed
            else {"name": "Tested", "passed": False, "gap": "Find the test output"},
        ],
    )


def _proposal() -> AIMessage:
    return call("GoalProposal", objective="Release", criteria="- Built\n- Tested")


async def test_recover_evicted_test_output_after_restart_without_repeating_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = []

    @tool
    def run_step(step: int) -> str:
        """Perform one build step."""
        runs.append(step)
        return "13 passed" if step == 1 else f"Step {step} built " + "x" * 2000

    grading = asyncio.Event()

    async def interrupt(*_args: object) -> None:
        grading.set()
        await asyncio.Event().wait()

    model = ToolRecorder(
        responses=[
            _proposal(),
            call("run_step", step=0),
            call("run_step", step=1),
            AIMessage(
                "",
                tool_calls=[
                    {"name": "run_step", "id": str(i), "args": {"step": i}} for i in range(2, 27)
                ],
            ),
            AIMessage("Build complete. " * 2000),
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr("deepagents_talon.goals.grade", interrupt)
        async with _boot(tmp_path, patch, model, [run_step]) as (host, chat):
            await chat.say("room", "/goal Release")
            await asyncio.wait_for(grading.wait(), 3)
            (saved,) = host.goals.items.values()
            amended = saved.model_copy(deep=True)
            amended.revise("Different build", "- New tests")
            assert not amended.archived_evidence

    resumed = ToolRecorder(
        responses=[
            _grade(passed=False),
            call("search_goal_evidence", query="PASSED"),
            _grade(passed=True),
        ]
    )
    async with _boot(tmp_path, monkeypatch, resumed, [run_step]) as (host, chat):
        await until(lambda: bool(chat.prompts("room", "Goal 1 completed")))
        assert "13 passed" not in resumed.seen[0][-1].text
        assert "13 passed" in resumed.seen[-1][-1].text
        assert "Tested: Find the test output" in resumed.seen[1][-1].text
        assert sorted(runs) == list(range(27))
        (goal,) = host.goals.items.values()
        assert not goal.archived_evidence


@tool
def build() -> str:
    """Build the release without checking test results."""
    return "Build complete"


async def _confirm_result(goal: Goal, chat: Chat) -> None:
    assert goal.status == "blocked"
    await until(lambda: bool(chat.prompts("room", "complete_goal")))
    assert goal.attention
    await chat.say("room", f"{goal.attention.code} approve")
    await until(lambda: bool(chat.prompts("room", "Goal 1 completed")))


@pytest.mark.parametrize("allowed", [True, False])
async def test_private_grader_reads_only_owner_named_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, allowed: bool
) -> None:
    (tmp_path / "report.txt").write_text("13 passed")
    (tmp_path / "other.txt").write_text("unrelated material")
    monkeypatch.chdir(tmp_path)
    model = ToolRecorder(
        responses=[
            _proposal(),
            call("build"),
            AIMessage("Build complete"),
            _grade(passed=False),
            call("read_file", file_path="/report.txt" if allowed else "/other.txt"),
            _grade(passed=True),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [build]) as (host, chat):
        assert chat.handler
        await chat.handler(
            ChannelMessage("room", "/goal Verify report.txt", "alice", metadata={"is_dm": True})
        )
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status != "active")
        assert set(model.schemas[-1]) == {"read_file", "GraderResponse"}
        assert "unrelated material" not in model.seen[-1][-1].text
        if allowed:
            await _confirm_result(goal, chat)
            assert "13 passed" in model.seen[-1][-1].text
        else:
            assert goal.status == "waiting"
            assert goal.latest_review
            assert not goal.latest_review.verdict.passed


@pytest.mark.parametrize("recover", [True, False])
async def test_sequential_rechecks_leave_room_for_a_corrected_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, recover: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "report.txt").write_text("building\n" * 5 + "13 passed\n")
    invalid = call("GraderResponse", result="invalid")
    model = ToolRecorder(
        responses=[
            _proposal(),
            call("build"),
            AIMessage("Build complete"),
            _grade(passed=False),
            *(call("read_file", file_path="/report.txt", offset=i, limit=1) for i in range(6)),
            invalid,
            _grade(passed=True) if recover else invalid,
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [build]) as (host, chat):
        assert chat.handler
        await chat.handler(
            ChannelMessage("room", "/goal Verify report.txt", "alice", metadata={"is_dm": True})
        )
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status != "active")
        if recover:
            await _confirm_result(goal, chat)
            assert any("13 passed" in message.text for message in model.seen[-1])
        else:
            assert goal.status == "waiting"
            assert goal.latest_review
            assert "Tested: Find the test output" in goal.latest_review.verdict.feedback
            assert goal.failures == 0


@pytest.mark.parametrize("parallel", [False, True])
async def test_grader_mcp_requires_explicit_read_only_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, parallel: bool
) -> None:
    checks = []

    @tool
    async def builds_status() -> str:
        """Look up the build status."""
        checks.append(current_authorization_invocation())
        return "CI verified " + "ghp_" + "x" * 40

    builds_status.metadata = {
        "_deepagents_talon_mcp": True,
        "mcp": {"tool": {"annotations": {"read_only_hint": True}}},
    }
    model = ToolRecorder(
        responses=[
            _proposal(),
            call("build"),
            AIMessage("Build complete"),
            _grade(passed=False),
            AIMessage(
                "",
                tool_calls=[
                    {"name": "builds_status", "args": {}, "id": str(i)}
                    for i in range(9 if parallel else 1)
                ],
            ),
            _grade(passed=True),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [build, builds_status]) as (host, chat):
        assert isinstance(host.agent, DeepAgentRuntime)
        host.agent.env["DEEPAGENTS_TALON_GOAL_GRADER_MCP_TOOLS"] = "builds_status"
        assert chat.handler
        await chat.handler(
            ChannelMessage("room", "/goal Verify release", "alice", metadata={"is_dm": True})
        )
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status != "active")
        assert len(checks) == (6 if parallel else 1)
        assert all(checks)
        await _confirm_result(goal, chat)
        assert any(m.text == "CI verified [redacted]" for m in model.seen[-1])


@pytest.mark.parametrize(
    "reason", ["unlisted", "write", "destructive", "skill", "approval", "hooks"]
)
async def test_grader_excludes_unauthorized_mcp_tools(tmp_path: Path, reason: str) -> None:
    @tool
    def builds_lookup() -> str:
        """Read build details."""
        return "unavailable"

    hints = {"read_only_hint": reason != "write", "destructive_hint": reason == "destructive"}
    builds_lookup.metadata = {
        "_deepagents_talon_mcp": True,
        "_deepagents_talon_skill_only": reason == "skill",
        "mcp": {"tool": {"annotations": hints}},
    }
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=tmp_path,
        tools=[builds_lookup],
        env={
            "DEEPAGENTS_TALON_GOAL_GRADER_MCP_TOOLS": "other"
            if reason == "unlisted"
            else "builds_lookup"
        },
    )
    policy = runtime.approval_store.ensure()
    if reason == "approval":
        runtime.approval_store.update({"builds_lookup": True}, policy.revision)
    if reason == "hooks":
        (tmp_path / "hooks.json").write_text("{}")

    assert not await runtime.goal_verification_tools(files=[])


async def test_shared_goal_cannot_open_owner_named_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = ToolRecorder(
        responses=[
            _proposal(),
            call("ls", path=str(tmp_path)),
            AIMessage("Build complete"),
            _grade(passed=False),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, []) as (host, chat):
        await chat.say("room", "/goal Verify report.txt")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        assert goal.latest_review
        assert "read_file" not in model.schemas[-1]
