"""Script the actual dcode proposal agent and SDK grader."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_talon.goal_grading import criteria, grade
from tests.unit_tests.test_skill_mcp import ToolRecorder, call


async def test_draft_only_offers_structured_output() -> None:
    model = ToolRecorder(
        responses=[call("GoalProposal", objective="Changed", criteria="- CI passes")]
    )
    assert await criteria(model, "Fix it", [HumanMessage("CI is red")]) == "- CI passes"
    assert model.schemas == [["GoalProposal"]]
    prompt = model.seen[0][-1].text
    assert "Fix it" in prompt
    assert "CI is red" in prompt


async def test_grade_is_scoped_and_returns_actionable_gaps() -> None:
    model = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="needs_revision",
                explanation="Unverified",
                criteria=[{"name": "Tests pass", "passed": False, "gap": "Run tests"}],
            ),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Green",
                criteria=[{"name": "CI passes", "passed": True}],
            ),
        ]
    )
    passed, feedback = await grade(model, "Fix tests", "- Tests pass", [AIMessage("Done")])
    assert not passed
    assert "Run tests" in feedback
    assert await grade(
        model, "Fix CI", "- CI passes", [ToolMessage("Build green", tool_call_id="ci")]
    ) == (True, "Green")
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
)
async def test_no_success_without_verified_evidence(response: AIMessage) -> None:
    model = ToolRecorder(responses=[response])
    passed, _ = await grade(model, "Fix CI", "- CI passes", [HumanMessage("Done")])
    assert not passed
    assert not model.seen
    passed, _ = await grade(model, "Fix CI", "- CI passes\n- Committed", [AIMessage("Done")])
    assert not passed
