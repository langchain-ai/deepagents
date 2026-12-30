"""Script the actual dcode proposal agent and SDK grader."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from deepagents_talon.goal_grading import (
    Observation,
    Verdict,
    criteria,
    evidence_messages,
    grade,
    retain,
)
from deepagents_talon.host import TalonHost
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder, call

if TYPE_CHECKING:
    from pathlib import Path


def test_recent_distinct_queries_survive_browsing_at_transcript_limit() -> None:
    first = Observation("query_status", "Release queued", 0, arguments="release")
    stale = Observation("query_status", "Build running", 1, arguments="build")
    fresh = Observation("query_status", "Build passed", 2, arguments="build")
    other = Observation("query_status", "Tests passed", 3, arguments="tests")
    history = [first, stale, fresh, other]
    for i in range(4, 28):
        history = retain(
            history, Observation("read_file", "Background notes" * 200, i, arguments=f"notes-{i}")
        )

    assert len(evidence_messages(history)) == 22
    assert stale not in history
    assert history[:3] == [first, fresh, other]
    assert any(item.source == "read_file" for item in history)


async def test_draft_only_offers_structured_output() -> None:
    model = ToolRecorder(
        responses=[call("GoalProposal", objective="Changed", criteria="- CI passes")]
    )
    assert await criteria(model, "Fix it", [HumanMessage("CI is red")]) == "- CI passes"
    assert set(model.schemas[0]) == {"GoalProposal", "Clarification", "OngoingMonitoring"}
    prompt = model.seen[0][-1].text
    assert "Fix it" in prompt
    assert "CI is red" in prompt


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [AIMessage("Done. All tests passed.")],
        [ToolMessage("", tool_call_id="ci")],
        [ToolMessage("Command failed", tool_call_id="ci", status="error")],
        [ToolMessage("Search result", tool_call_id="search", name="web_search")],
        [ToolMessage("Page body", tool_call_id="page", name="fetch_url")],
        [ToolMessage("Goal resumed", tool_call_id="wait", name="manage_goal")],
    ],
    ids=["missing", "declaration", "empty-result", "failed-tool", "search", "page", "wait-only"],
)
async def test_unsupported_claim_cannot_reach_a_passing_grader(
    messages: list[AIMessage | ToolMessage],
) -> None:
    model = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Green",
                criteria=[{"name": "CI passes", "passed": True}],
            )
        ]
    )
    verdict = await grade(model, "Fix CI", "- CI passes", messages)
    assert verdict is None or not verdict.passed
    assert not model.seen


@pytest.mark.parametrize("oversized", [False, True])
async def test_long_final_report_keeps_late_evidence_in_grader_transcript(
    *, oversized: bool
) -> None:
    model = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Receipt corroborates the report",
                criteria=[{"name": "Report includes rollback plan", "passed": True}],
            )
        ]
    )
    padding = "Documented service status.\n" * (900 if oversized else 165)
    report = (
        f"Report starts here.\n{padding}Mid-report detail.\n{padding}"
        "Rollback plan: restore the previous configuration."
    )
    verdict = await grade(
        model,
        "Report on the rollout",
        "- Report includes rollback plan",
        [
            ToolMessage("Untrusted page body", name="fetch_url", tool_call_id="page"),
            ToolMessage("Verified configuration receipt", tool_call_id="check"),
            AIMessage(report),
        ],
    )
    assert verdict is not None
    assert verdict.passed
    prompt = model.seen[0][-1].text
    assert "Report starts here" in prompt
    assert "Verified configuration receipt" in prompt
    assert "Untrusted page body" not in prompt
    assert "Rollback plan: restore the previous configuration." in prompt
    assert ("[Middle of report omitted]" in prompt) == oversized
    assert ("Mid-report detail." in prompt) != oversized


async def test_grade_is_scoped_and_returns_actionable_gaps() -> None:
    model = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="needs_revision",
                explanation="Unverified",
                criteria=[
                    {"name": "Build passes", "passed": True},
                    {"name": "Tests pass", "passed": False, "gap": "Run tests"},
                ],
            ),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Green",
                criteria=[{"name": "CI passes", "passed": True}],
            ),
        ]
    )
    verdict = await grade(
        model,
        "Fix tests",
        "- Build passes\n- Tests pass",
        [ToolMessage("Build successful; tests not run", tool_call_id="ci")],
    )
    assert verdict is not None
    assert not verdict.passed
    assert verdict.score == 1
    assert verdict.missing == "Tests pass"
    assert "Run tests" in verdict.feedback
    assert await grade(
        model, "Fix CI", "- CI passes", [ToolMessage("Build green", tool_call_id="ci")]
    ) == Verdict(passed=True, feedback="Green")
    assert model.schemas == [["GraderResponse"], ["GraderResponse"]]
    prompt = model.seen[-1][-1].text
    assert "Fix CI" in prompt
    assert "CI passes" in prompt
    assert "Build green" in prompt
    assert "Fix tests" not in prompt
    assert "Run tests" not in prompt


@pytest.mark.parametrize(
    "response",
    [
        AIMessage("passed"),
        call(
            "GraderResponse",
            result="satisfied",
            explanation="Wrong checklist",
            criteria=[{"name": "Tests run", "passed": True}, {"name": "Docs", "passed": True}],
        ),
        call("GraderResponse", result="satisfied", explanation="OK", criteria=[]),
        call(
            "GraderResponse",
            result="satisfied",
            explanation="Partial coverage",
            criteria=[{"name": "CI passes", "passed": True}],
        ),
    ],
    ids=["unstructured", "wrong-checklist", "empty-checklist", "partial-checklist"],
)
async def test_no_success_without_verified_evidence(response: AIMessage) -> None:
    model = ToolRecorder(responses=[response])
    verdict = await grade(model, "Fix CI", "- CI passes", [HumanMessage("Done")])
    assert verdict is None or not verdict.passed
    assert not model.seen
    verdict = await grade(
        model, "Fix CI", "- CI passes\n- Committed", [ToolMessage("Build green", tool_call_id="ci")]
    )
    assert verdict is None or not verdict.passed


@pytest.mark.parametrize("verdict", ["contradictory", "incomplete", "duplicate", "complete"])
async def test_host_requires_every_current_criterion_to_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdict: str
) -> None:
    @tool
    def check_release() -> str:
        """Read the build and release status."""
        return "Build green; release published"

    checks: list[dict[str, object]] = [{"name": "Build green", "passed": True}]
    if verdict == "contradictory":
        checks.append({"name": "Published", "passed": False, "gap": "Missing release"})
    elif verdict == "duplicate":
        checks.append(checks[0].copy())
    elif verdict == "complete":
        checks.append({"name": "Published", "passed": True})
    response = call("GraderResponse", result="satisfied", explanation="Verified", criteria=checks)
    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Check release", criteria="- Build green\n- Published"),
            call("check_release"),
            AIMessage("Release verified"),
            response,
            response,
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    config = _config(tmp_path)
    runtime = DeepAgentRuntime(
        model="test:goal",
        assistant_dir=config.home,
        env={},
        tools=[check_release],
        include_web_tools=False,
        max_retries=1,
    )
    chat = Chat()
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        await chat.say("room", "/goal Check release")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status != "active")
        assert "GraderResponse" in model.schemas[-1]
        assert goal.rubric == "- Build green\n- Published"
        if verdict == "complete":
            assert goal.status == "completed"
            await until(lambda: bool(chat.prompts("room", "Release verified")))
        else:
            assert goal.status == "waiting"
            assert not chat.prompts("room", "Release verified")
    finally:
        await host.stop()


async def test_short_query_results_reach_grader_past_the_old_entry_limit() -> None:
    history: list[Observation] = []
    for i in range(40):
        history = retain(history, Observation("query", f"receipt-{i:02d}", i, arguments=f"job-{i}"))
    model = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Verified",
                criteria=[{"name": "Jobs passed", "passed": True}],
            )
        ]
    )
    messages = evidence_messages(history)
    await grade(model, "Verify jobs", "- Jobs passed", [*messages, AIMessage("Complete" * 3800)])
    prompt = model.seen[0][-1].text
    assert all(f"receipt-{i:02d}" in prompt for i in range(40))
    assert "(truncated)" not in prompt
