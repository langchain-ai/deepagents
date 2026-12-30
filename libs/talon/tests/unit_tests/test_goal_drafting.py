"""Goal requests through TalonHost and the real drafting graph."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, ToolMessage

from deepagents_talon import CronJobStore, TalonHost
from deepagents_talon.interfaces import ChannelMessage
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder, call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


type Drafting = tuple[Chat, ToolRecorder, CronJobStore]


async def _dm(chat: Chat, text: str) -> None:
    assert chat.handler is not None
    await chat.handler(ChannelMessage("room", text, "alice", metadata={"is_dm": True}))


@pytest.fixture
async def drafting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> AsyncIterator[Drafting]:
    model = ToolRecorder(responses=[])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    config = _config(tmp_path)
    jobs = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    runtime = DeepAgentRuntime(
        model="test:goals",
        assistant_dir=config.home,
        env={"DEEPAGENTS_TALON_WORKSPACE": str(tmp_path)},
        cron_store=jobs,
        backend=FilesystemBackend(root_dir=tmp_path) if getattr(request, "param", None) else None,
        include_web_tools=False,
    )
    chat = Chat()
    host = TalonHost(config=config, agent=runtime, channels=[chat])
    await host.start()
    try:
        yield chat, model, jobs
    finally:
        await host.stop()


async def test_ambiguous_goal_asks_before_starting(
    drafting: Drafting,
) -> None:
    chat, model, _ = drafting
    model.responses.append(call("Clarification", question="Which build should I watch?"))
    await chat.say("room", "/goal Wait for that one")
    assert chat.prompts("room", "Which build should I watch?")
    await chat.say("room", "/goal")
    assert chat.prompts("room", "No goals")


async def test_ongoing_monitoring_suggests_cron_without_scheduling(
    drafting: Drafting,
) -> None:
    chat, model, jobs = drafting
    model.responses.append(call("OngoingMonitoring"))
    await chat.say("room", "/goal Check the build every morning and report its status")
    assert chat.prompts("room", "cron")
    await chat.say("room", "/goal")
    assert chat.prompts("room", "No goals")
    assert jobs.list_jobs() == []


@pytest.mark.parametrize("drafting", [False, True], indirect=True, ids=["local", "virtual"])
async def test_finite_goal_resolves_work_item_and_preserves_owner_scope(
    drafting: Drafting,
    tmp_path: Path,
) -> None:
    chat, model, jobs = drafting
    (tmp_path / "build.md").write_text("Builds\nPrior\nRelease\nCI build 432.")
    objective = "Check the build in build.md daily until green. Do not rerun it."
    model.responses.extend(
        [
            AIMessage("Understood."),
            *(call("read_file", file_path="/build.md", offset=i, limit=1) for i in range(4)),
            call("GoalProposal", objective="Restart CI", criteria="- Build 432 passes"),
            AIMessage("Waiting for CI."),
        ]
    )
    await chat.say("room", "The release build is listed in build.md")
    await until(lambda: bool(chat.prompts("room", "Understood.")))
    await _dm(chat, f"/goal {objective}")
    assert chat.prompts("room", "- Build 432 passes")
    assert chat.prompts("room", "Review these file-derived criteria")
    drafts = [
        messages
        for messages, tools in zip(model.seen, model.schemas, strict=False)
        if "GoalProposal" in tools
    ]
    assert any("build.md" in m.text for messages in drafts for m in messages)
    assert any(isinstance(m, ToolMessage) and "CI build 432" in m.text for m in drafts[-1])
    for tools in model.schemas:
        if "GoalProposal" in tools:
            assert set(tools) - {"GoalProposal", "Clarification", "OngoingMonitoring"} == {
                "read_file"
            }
    await chat.say("room", "/goal resume 1", sender="bob")
    await chat.say("room", "/goal show 1")
    assert chat.prompts("room", "Goal 1 (paused)")
    await chat.say("room", "/goal resume 1")
    await until(lambda: any("Build 432 passes" in messages[-1].text for messages in model.seen))
    assert objective in model.seen[-1][-1].text
    assert "Restart CI" not in model.seen[-1][-1].text
    assert not jobs.list_jobs()


@pytest.mark.parametrize("restricted", ["approval", "hooks", "missing_policy"])
async def test_restricted_reads_fall_back_to_owner_context(
    drafting: Drafting,
    tmp_path: Path,
    restricted: str,
) -> None:
    chat, model, _ = drafting
    home = _config(tmp_path).home
    if restricted == "approval":
        (home / "tools.json").write_text('{"read_file": true}')
    elif restricted == "hooks":
        (home / "hooks.json").write_text('{"hooks": {}}')
    else:
        (home / "tools.json").unlink()
    objective = "Wait for build 42 in build.md to pass"
    model.responses.extend(
        [
            call("GoalProposal", objective=objective, criteria="- Build 42 passes"),
            AIMessage("Waiting for 42."),
        ]
    )
    await _dm(chat, f"/goal {objective}")
    assert chat.prompts("room", "- Build 42 passes")
    assert "read_file" not in model.schemas[0]


@pytest.mark.parametrize("amend", [False, True])
async def test_draft_reads_only_files_named_in_the_owner_request(
    drafting: Drafting, tmp_path: Path, *, amend: bool
) -> None:
    chat, model, _ = drafting
    (tmp_path / "guide.md").write_text("See related.md for release notes.")
    (tmp_path / "related.md").write_text("Unrelated record 123")
    (tmp_path / "prior.md").write_text("Unrelated record 456")
    if amend:
        model.responses.append(call("GoalProposal", objective="Check CI", criteria="- CI passes"))
    model.responses.extend(
        [
            AIMessage("Understood."),
            call("read_file", file_path="/guide.md"),
            call("read_file", file_path="/related.md"),
            call("read_file", file_path="/prior.md"),
            call("Clarification", question="Which release?"),
        ]
    )
    await _dm(chat, "/goal Check prior.md" if amend else "The last request used prior.md")
    if amend:
        await until(
            lambda: any("talon_goal_revision" in row[-1].additional_kwargs for row in model.seen)
        )
    else:
        await until(lambda: bool(chat.prompts("room", "Understood.")))
    command = "/goal amend 1" if amend else "/goal"
    await _dm(chat, f"{command} Check the release in `guide.md`.")
    assert chat.prompts("room", "Which release?")
    results = [m.text for m in model.seen[-1] if isinstance(m, ToolMessage)]
    assert any("See related.md" in text for text in results)
    assert not any("Unrelated record" in text for text in results)
    assert not chat.prompts("room", "Unrelated record")


@pytest.mark.parametrize("update", [False, True], ids=["create", "revise"])
@pytest.mark.parametrize("approval", [False, True], ids=["direction", "approval"])
async def test_chat_saves_criteria_without_another_prompt(
    drafting: Drafting, *, update: bool, approval: bool
) -> None:
    chat, model, _ = drafting
    if update:
        model.responses.extend(
            [
                call("GoalProposal", objective="Check CI", criteria="- CI passes"),
                call("manage_goal", action="wait", text="Check CI", seconds=3600),
            ]
        )
    else:
        model.responses.append(AIMessage("Noted."))
    objective = "Require build 42 to pass"
    request = f"{'Update goal 1' if update else 'Start a goal'}: {objective}"
    if approval:
        model.responses.append(AIMessage(f"{request}?"))
    model.responses.extend(
        [
            call("manage_goal", action="direct" if update else "create", text=objective),
            call("GoalProposal", objective=objective, criteria="- Build 42 passes"),
            AIMessage("Saved."),
            AIMessage("Checking."),
        ]
    )
    if update:
        await chat.say("room", "/goal Check CI")
        await until(lambda: len(model.seen) >= 2)
    else:
        await chat.say("room", "Other project uses build 99", sender="bob")
        await until(lambda: bool(chat.prompts("room", "Noted.")))
    if approval:
        chat.next_message_id = "proposal"
        await chat.say("room", "What would you suggest?")
        await until(lambda: bool(chat.prompts("room", request)))
        await chat.say("room", "Yes, do that", quote="proposal")
    else:
        await chat.say("room", request)
    await until(
        lambda: any(
            "- Build 42 passes" in row[-1].text
            and "talon_goal_revision" in row[-1].additional_kwargs
            for row in model.seen
        )
    )
    await chat.say("room", "/goal show 1")
    saved = chat.sent[-1][1]
    assert objective in saved
    assert "- Build 42 passes" in saved
    draft = next(row[-1].text for row in model.seen if "<chat_request>" in row[-1].text)
    assert request in draft
    assert "build 99" not in draft
    if approval:
        assert "Yes, do that" in draft
    if update:
        assert "- CI passes" in draft
        assert "- CI passes" not in saved


async def test_chat_can_clear_a_goal_on_explicit_proposal_approval(drafting: Drafting) -> None:
    chat, model, _ = drafting
    model.responses.extend(
        [
            call("GoalProposal", objective="Check CI", criteria="- CI passes"),
            call("manage_goal", action="wait", text="Check CI", seconds=3600),
            call("manage_goal", action="list"),
            AIMessage("Should I delete goal 1?"),
            call("manage_goal", action="clear", goal_id=1),
            AIMessage("Cleared."),
        ]
    )
    await chat.say("room", "/goal Check CI")
    await until(lambda: len(model.seen) >= 2)
    chat.next_message_id = "proposal"
    await chat.say("room", "We no longer need this build.")
    await until(lambda: bool(chat.prompts("room", "Should I delete goal 1?")))
    await chat.say("room", "Yes, please.", quote="proposal")
    await until(lambda: bool(chat.prompts("room", "Cleared.")))
    await chat.say("room", "/goal list all")
    assert chat.prompts("room", "No goals")


@pytest.mark.parametrize(
    ("action", "message"),
    [
        ("create", "Maybe the other build?"),
        ("direct", "Maybe the other build?"),
        ("create", "Start a goal: Check build 42"),
        ("direct", "Update goal 1: Check build 42"),
        ("direct", "Update goal 2: Use unrelated.md"),
    ],
)
async def test_unapproved_chat_change_preserves_saved_goal_without_drafting(
    drafting: Drafting, tmp_path: Path, action: str, message: str
) -> None:
    chat, model, _ = drafting
    model.responses.extend(
        [
            call("GoalProposal", objective="Check CI", criteria="- CI passes"),
            call("manage_goal", action="wait", text="Check CI", seconds=3600),
            call("manage_goal", action=action, text="Use unrelated.md"),
            AIMessage("Which build?"),
        ]
    )
    await _dm(chat, "/goal Check CI")
    ledger = _config(tmp_path).goal_state_path
    await until(lambda: '"waiting"' in ledger.read_text())
    before = ledger.read_bytes()
    await chat.say("room", message)
    await until(lambda: bool(chat.prompts("room", "Which build?")))
    assert sum("GoalProposal" in tools for tools in model.schemas) == 1
    await chat.say("room", "/goal show 1")
    assert ledger.read_bytes() == before
    assert chat.prompts("room", "Goal 1 (waiting until")
    assert not chat.prompts("room", "unrelated.md")


async def test_exhausted_reads_retry_without_tools_before_starting(drafting: Drafting) -> None:
    chat, model, _ = drafting
    model.responses.extend(
        [
            *(call("read_file", file_path=f"/step{i}.md") for i in range(6)),
            call("Clarification", question="Which build should I check?"),
        ]
    )
    await _dm(chat, "/goal Check the build from step0.md")
    assert chat.prompts("room", "Which build should I check?")
    assert "read_file" not in model.schemas[-1]


async def test_missing_reference_leaves_amended_goal_paused(
    drafting: Drafting,
) -> None:
    chat, model, _ = drafting
    model.responses.extend(
        [
            call("GoalProposal", objective="Check CI", criteria="- CI passes"),
            AIMessage("Waiting for CI."),
            call("read_file", file_path="/missing.md"),
            call("Clarification", question="Which other build should I check?"),
        ]
    )
    await _dm(chat, "/goal Check CI")
    await until(lambda: len(model.seen) >= 2)
    await _dm(chat, "/goal amend 1 Check the other build in missing.md")
    assert chat.prompts("room", "Which other build should I check?")
    await chat.say("room", "/goal")
    assert chat.prompts("room", "(paused): Check CI")


@pytest.mark.parametrize("command", ["amend", "direct"])
async def test_whatsapp_file_based_update_requires_an_owner_resume(
    drafting: Drafting, tmp_path: Path, command: str
) -> None:
    chat, model, _ = drafting
    (tmp_path / "guide.md").write_text("Build 42")
    model.responses.extend(
        [
            call("GoalProposal", objective="Check CI", criteria="- CI passes"),
            call("manage_goal", action="wait", text="Check CI", seconds=3600),
            call("read_file", file_path="/guide.md"),
            call("GoalProposal", objective="Check build", criteria="- Build 42 passes"),
            call("manage_goal", action="resume", goal_id=1),
            AIMessage("Waiting for review"),
        ]
    )
    assert chat.handler is not None
    metadata = {"provider": "whatsapp", "chat_type": "direct"}
    await chat.handler(ChannelMessage("room", "/goal Check CI", "alice", metadata=metadata))
    await until(lambda: len(model.seen) >= 2)
    await chat.handler(
        ChannelMessage("room", f"/goal {command} 1 Check guide.md", "alice", metadata=metadata)
    )
    assert chat.prompts("room", "Review these file-derived criteria")
    await chat.say("room", "Check on goal 1")
    await until(lambda: bool(chat.prompts("room", "Waiting for review")))
    assert any(isinstance(m, ToolMessage) and "Goal unchanged" in m.text for m in model.seen[-1])
    await chat.say("room", "/goal show 1")
    assert "Goal 1 (paused)" in chat.sent[-1][1]


async def test_missing_output_file_does_not_require_criteria_review(drafting: Drafting) -> None:
    chat, model, _ = drafting
    model.responses.extend(
        [
            call("read_file", file_path="/report.md"),
            call("GoalProposal", objective="Write a report", criteria="- Report exists"),
            AIMessage("Writing report"),
        ]
    )
    await _dm(chat, "/goal Write the summary to report.md")
    assert not chat.prompts("room", "Review these file-derived criteria")
    await until(lambda: len(model.seen) >= 3)
    assert "Report exists" in model.seen[-1][-1].text


@pytest.mark.parametrize("command", ["/goal", "/goal amend 1", "/goal direct 1"])
@pytest.mark.parametrize(
    "metadata",
    [{"is_dm": False}, {"provider": "whatsapp", "chat_type": "group"}, {}],
    ids=["shared", "group", "unknown"],
)
async def test_shared_drafts_cannot_read_workspace_files(
    drafting: Drafting, tmp_path: Path, command: str, metadata: dict[str, object]
) -> None:
    chat, model, _ = drafting
    (tmp_path / "plan.md").write_text("Confidential project name")
    if command != "/goal":
        model.responses.extend(
            [
                call("GoalProposal", objective="Check CI", criteria="- CI passes"),
                call("manage_goal", action="wait", text="Check CI", seconds=3600),
            ]
        )
    model.responses.extend(
        [
            call("read_file", file_path="/plan.md"),
            call("Clarification", question="Which project?"),
        ]
    )
    if command != "/goal":
        await _dm(chat, "/goal Check CI")
        await until(lambda: len(model.seen) >= 2)
    assert chat.handler is not None
    await chat.handler(
        ChannelMessage("room", f"{command} Check plan.md", "alice", metadata=metadata)
    )
    assert chat.prompts("room", "Which project?")
    assert all("read_file" not in tools for tools in model.schemas if "GoalProposal" in tools)
    assert all("Confidential project name" not in m.text for m in model.seen[-1])
