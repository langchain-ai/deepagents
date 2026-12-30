"""Reopen both the host ledger and SQLite graph, with no inbound message on restart."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deepagents_talon.cron import CronJobStore, PersistentCronScheduler
from deepagents_talon.host import TalonHost
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder, call, dispatch

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence
    from pathlib import Path

    from langchain_core.tools import BaseTool


@asynccontextmanager
async def _boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: ToolRecorder, tools: list[BaseTool]
) -> AsyncGenerator[tuple[TalonHost, Chat]]:
    config = _config(tmp_path)
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    chat = Chat()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "graph.db")) as saver:
        runtime = DeepAgentRuntime(
            model="test:restart",
            assistant_dir=config.home,
            env={},
            checkpointer=saver,
            cron_store=CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir),
            tools=tools,
            include_web_tools=False,
            max_retries=1,
        )
        host = TalonHost(config=config, agent=runtime, channels=[chat])
        await host.start()
        try:
            yield host, chat
        finally:
            await host.stop()


@pytest.mark.parametrize("legacy", [False, True])
async def test_restart_during_grading_reuses_sqlite_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, legacy: bool
) -> None:
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: 1000.0)
    grading = asyncio.Event()
    deployments: list[str] = []

    @tool
    def deploy() -> str:
        """Start a deployment and return its receipt."""
        deployments.append("release")
        return "Receipt 493"

    @tool
    def check_status(step: int) -> str:
        """Read the status of a pipeline step."""
        if step == 0:
            return "Job passed" if deployments else "Job pending"
        return f"Step {step} healthy"

    def checks(steps: Sequence[int]) -> AIMessage:
        return AIMessage(
            "",
            tool_calls=[
                {"name": "check_status", "args": {"step": step}, "id": f"{step}-{i}"}
                for i, step in enumerate(steps)
            ],
        )

    async def interrupted(*_args: object) -> None:
        grading.set()
        await asyncio.Event().wait()

    initial = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Release", criteria="- Deployed"),
            call("check_status", step=0),
            checks(range(20, 39)),
            call("deploy"),
            call("check_status", step=12),
            checks([0] * 21),
            call("check_status", step=40),
            AIMessage("Release verified. " + "Details. " * 500 + "Decision: proceed."),
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr("deepagents_talon.goals.grade", interrupted)
        async with _boot(tmp_path, patch, initial, [deploy, check_status]) as (_, chat):
            await chat.say("releases", "/goal Release")
            await asyncio.wait_for(grading.wait(), 3)

    if legacy:
        ledger = _config(tmp_path).goal_state_path
        state = json.loads(ledger.read_text())
        for item in state["items"].values():
            del item["confirm_completion"]
        ledger.write_text(json.dumps(state))

    resumed = ToolRecorder(
        responses=[
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Verified receipt",
                criteria=[{"name": "Deployed", "passed": True}],
            )
        ]
    )
    async with _boot(tmp_path, monkeypatch, resumed, [deploy]) as (host, chat):
        if legacy:
            await until(lambda: bool(chat.prompts("releases", "complete_goal")))
            (goal,) = host.goals.items.values()
            assert goal.attention
            await chat.say("releases", f"{goal.attention.code} approve")
        await until(lambda: bool(chat.prompts("releases", "Release verified")))
        assert resumed.schemas == [["GraderResponse"]]
        proof = resumed.seen[0][-1].text
        assert "Receipt 493" in proof
        assert "Step 12 healthy" in proof
        assert "Job passed" in proof
        assert "Job pending" not in proof
        assert "deploy" in proof
        assert "1970-01-01T00:16:40" in proof
        assert "Decision: proceed." in proof
        assert deployments == ["release"]


@pytest.mark.parametrize("restart", ["active", "future_wait", "overdue_wait"])
async def test_start_automatically_recovers_goal_from_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restart: str
) -> None:
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: 1000.0)
    in_flight = asyncio.Event()
    deployments: list[str] = []

    @tool
    async def deploy() -> str:
        """Start a deployment and record its receipt."""
        deployments.append("release")
        return "Deployment receipt 493"

    @tool
    async def monitor() -> str:
        """Wait until interrupted during active work."""
        in_flight.set()
        await asyncio.Event().wait()
        return "Unexpected completion"

    @tool
    async def check_rollout() -> str:
        """Read the status of the existing rollout without redeploying."""
        return "Rollout 493 completed"

    initial = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Release", criteria="- Deployed"),
            call("deploy"),
            call("monitor")
            if restart == "active"
            else call("manage_goal", action="wait", seconds=60, text="Await rollout"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, initial, [deploy, monitor]) as (host, chat):
        await chat.say("releases", "/goal Release")
        (original,) = host.goals.items.values()
        if restart == "active":
            await asyncio.wait_for(in_flight.wait(), timeout=3)
            assert original.status == "active"
        else:
            await until(lambda: original.status == "waiting" and not host.goals.tasks)
            assert original.due == 1060
        assert len(chat.sent) == 1

    resumed = ToolRecorder(
        responses=[
            *([call("check_rollout")] if restart != "active" else []),
            AIMessage("Release verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Receipt verified",
                criteria=[{"name": "Deployed", "passed": True}],
            ),
        ]
    )
    first_check = asyncio.Event()

    def restart_time() -> float:
        if restart == "future_wait" and not first_check.is_set():
            first_check.set()
            return 1059.95
        return 1061.0

    monkeypatch.setattr("deepagents_talon.goals.time", restart_time)
    tools = [deploy, monitor, check_rollout]
    async with _boot(tmp_path, monkeypatch, resumed, tools) as (host, chat):
        (restored,) = host.goals.items.values()
        assert restored.thread == original.thread
        assert restored.revision == original.revision
        assert (restored.owner, restored.chat, restored.number) == ("alice", "releases", 1)
        assert (restored.objective, restored.rubric) == ("Release", "- Deployed")
        if restart == "future_wait":
            await asyncio.wait_for(first_check.wait(), timeout=3)
            assert restored.status == "waiting"
            assert not resumed.seen
        await until(lambda: bool(chat.prompts("releases", "Release verified")))
        assert restored.status == "completed"
        assert len(resumed.seen) == (2 if restart == "active" else 3)
        if restart != "active":
            assert "Rollout 493 completed" in resumed.seen[-1][-1].text
        assert any(m.text == "Deployment receipt 493" for m in resumed.seen[0])
        assert "Deployment receipt 493" in resumed.seen[-1][-1].text
        assert deployments == ["release"]
        assert len(chat.sent) == 1


async def _interrupt_after_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tools: list[BaseTool]
) -> None:
    interrupted = asyncio.Event()

    @tool
    async def monitor() -> str:
        """Wait until interrupted."""
        interrupted.set()
        await asyncio.Event().wait()
        return "Unexpected completion"

    checking = ToolRecorder(responses=[call("check_job", job="B"), call("monitor")])
    async with _boot(tmp_path, monkeypatch, checking, [*tools, monitor]) as (_, chat):
        await asyncio.wait_for(interrupted.wait(), timeout=3)
        await chat.say("jobs", "/goal show 2")
        detail = chat.sent[-1][1]
        assert "Interrupted check" in detail
        assert "Job B passed" not in detail


async def _check_saved_progress(chat: Chat, status: str) -> None:
    for command in ("/goal show 2", "/goal", "/goal list", "/goal list all"):
        await chat.say("jobs", command)
        reply = chat.sent[-1][1]
        assert "1970-01-01T00:17:40" in reply
        assert "15s ago" in reply
        assert "Raw record 456" not in reply
        assert status not in reply
        assert "check_job" in reply


@pytest.mark.parametrize("outcome", ["pending", "future"])
async def test_reopened_goal_follows_latest_job_without_restarting_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    status = "Job B running" if outcome == "pending" else "Job B rescheduled to 02:00 UTC"
    reason = "Check results for B" if outcome == "pending" else f'Check results for B: "{status}"'
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)
    work: list[str] = []

    @tool
    def launch() -> str:
        """Start the pipeline once."""
        work.append("launch")
        return "Job A queued"

    @tool
    def check_job(job: str) -> str:
        """Read the status of a pipeline job."""
        nonlocal now
        work.append(job)
        if job == "docs":
            now += 2
            return "Docs published"
        return f"Job A passed. {status}. Raw record 456" if job == "A" else "Job B passed"

    tools = [launch, check_job]
    initial = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Review", criteria="- Reviewed"),
            call("manage_goal", action="wait", seconds=3600, text="Await auditor"),
            call("GoalProposal", objective="Build", criteria="- Built"),
            call("launch"),
            call("manage_goal", action="wait", seconds=60, text="Check queue for A"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, initial, tools) as (host, chat):
        await chat.say("jobs", "/goal Review")
        await until(lambda: all(g.status == "waiting" for g in host.goals.items.values()))
        await chat.say("jobs", "/goal Build. Hold publishing until I approve.")
        await until(lambda: all(g.status == "waiting" for g in host.goals.items.values()))

    now += 60
    followup = ToolRecorder(
        responses=[
            call("check_job", job="A"),
            call("check_job", job="docs"),
            call("manage_goal", action="wait", seconds=60, text=reason),
            call("WaitReview", outcome=outcome, observation=1, detail=status),
        ]
    )
    async with _boot(tmp_path, monkeypatch, followup, tools) as (host, chat):
        await until(lambda: work == ["launch", "A", "docs"] and not host.goals.tasks)
        assert not chat.sent
        now += 13
        await _check_saved_progress(chat, status)
        update = followup.seen[0][-1].text
        assert "Check queue for A" in update
        assert "Job A queued" in update
        assert "auditor" not in update

    now += 60
    await _interrupt_after_check(tmp_path, monkeypatch, tools)
    final = ToolRecorder(
        responses=[
            AIMessage("Build verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Job B passed",
                criteria=[{"name": "Built", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, final, tools) as (_, chat):
        await until(lambda: bool(chat.prompts("jobs", "Build verified")))
        update = final.seen[0][-1].text
        assert "Check results for B" in update
        for text in ("Job B passed", "Raw record 456", "check_job", "1970-01-01T00:17:40"):
            assert text in update
        assert "Hold publishing until I approve." in update
        assert not any(text in update for text in ("Job A queued", "Check queue for A", "auditor"))
        assert work == ["launch", "A", "docs", "B"]


async def _approve_result(host: TalonHost, chat: Chat, room: str) -> None:
    await until(lambda: bool(chat.prompts(room, "complete_goal")))
    (goal,) = host.goals.items.values()
    assert goal.attention
    await chat.say(room, f"{goal.attention.code} approve")


@pytest.mark.parametrize("worker", [False, True])
async def test_goal_wait_does_not_also_schedule_cron(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, worker: bool
) -> None:
    checks: list[str] = []

    @tool
    def check_release() -> str:
        """Check the rollout status."""
        checks.append("release")
        return "Released"

    monkeypatch.setattr("deepagents_talon.goals.time", lambda: 1000.0)
    schedule = call("create_job", prompt="Check release", schedule="in 1m")
    attempts = [schedule]
    if worker:
        attempts = [
            call("task", description="Check the rollout", tools=["create_job"]),
            schedule,
            AIMessage("Rollout pending"),
        ]
    initial = ToolRecorder(
        responses=[
            call("create_job", prompt="Monitor uptime", schedule="every 1h"),
            AIMessage("Monitoring enabled"),
            call("GoalProposal", objective="Verify release", criteria="- Released"),
            *attempts,
            call("manage_goal", action="wait", seconds=60, text="Await rollout"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, initial, [check_release]) as (host, chat):
        await chat.say("ops", "Monitor uptime hourly")
        await until(lambda: bool(chat.prompts("ops", "Monitoring enabled")))
        await chat.say("ops", "/goal Verify release")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        assert len(chat.sent) == 2

    monkeypatch.setattr("deepagents_talon.goals.time", lambda: 1061.0)
    resumed = ToolRecorder(
        responses=[
            call("check_release"),
            AIMessage("Release verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Released",
                criteria=[{"name": "Released", "passed": True}],
            ),
            AIMessage("Uptime OK"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, resumed, [check_release]) as (host, chat):
        if worker:
            await _approve_result(host, chat, "ops")
        await until(lambda: bool(chat.prompts("ops", "Release verified")))
        assert "Cron jobs are read-only" not in resumed.seen[0][-1].text
        store = CronJobStore(assistant_id=host.config.assistant_id, cron_dir=host.config.cron_dir)
        (monitor,) = store.list_jobs()
        assert monitor.prompt == "Monitor uptime"
        due = monitor.next_run_at
        assert due is not None
        scheduler = PersistentCronScheduler(
            store=store,
            run_job=host.run_scheduled_job,
            deliver_result=partial(host.deliver_scheduled_result, chat),
            now=lambda: due,
        )
        await scheduler.tick_once()
        assert chat.prompts("ops", "Uptime OK")
        assert len(chat.prompts("ops", "Release verified")) == 1
        assert checks == ["release"]


async def test_two_goals_recover_only_missing_receipts_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)
    deployments: list[str] = []

    @tool
    def deploy() -> str:
        """Start a rollout."""
        deployments.append("A")
        return "A started, pending approval"

    @tool
    def inspect_release(target: str) -> str:
        """Read rollout status or receipts without redeploying."""
        return {
            "A": "A approved",
            "B": "B receipt 278",
            "receipts": "A receipt 493, audit 175",
        }[target]

    def passed(*criteria: str) -> AIMessage:
        return call(
            "GraderResponse",
            result="satisfied",
            explanation="Receipts verified",
            criteria=[{"name": name, "passed": True} for name in criteria],
        )

    tools = [deploy, inspect_release]
    initial = ToolRecorder(
        responses=[
            call(
                "GoalProposal", objective="Release A", criteria="- Approved\n- Published\n- Audited"
            ),
            call("deploy"),
            call("manage_goal", action="wait", seconds=60, text="Await approval for A"),
            call("GoalProposal", objective="Check B", criteria="- B verified"),
            call("inspect_release", target="B"),
            AIMessage("B verified"),
            passed("B verified"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, initial, tools) as (host, chat):
        await chat.say("room", "/goal Release A")
        (first,) = host.goals.items.values()
        await until(lambda: first.status == "waiting")
        await chat.say("room", "/goal Check B")
        await until(lambda: bool(chat.prompts("room", "completed")))
        assert len(chat.prompts("room", "Goal 2 completed")) == 1
        assert "A started" not in initial.seen[-1][-1].text

    now += 61
    resumed = ToolRecorder(
        responses=[
            call("inspect_release", target="A"),
            AIMessage("A is done"),
            call(
                "GraderResponse",
                result="needs_revision",
                explanation="Missing receipts",
                criteria=[
                    {"name": "Approved", "passed": True},
                    {"name": "Published", "passed": False, "gap": "Read release ID"},
                    {"name": "Audited", "passed": False, "gap": "Read audit ID"},
                ],
            ),
            call("inspect_release", target="receipts"),
            AIMessage("A verified"),
            passed("Approved", "Published", "Audited"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, resumed, tools) as (host, chat):
        (goal,) = (g for g in host.goals.items.values() if g.number == 1)
        await until(lambda: goal.status == "waiting" and goal.due > now)
        assert not chat.sent
        await chat.say("room", "/goal")
        assert "1 verified" in chat.sent[-1][1]
        assert "Published" in chat.sent[-1][1]
        await chat.say("room", "/goal show 1")
        assert "Published: Read release ID" in chat.sent[-1][1]
        assert "Audited: Read audit ID" in chat.sent[-1][1]
        now += 60
        host.goals.wake.set()
        await until(lambda: bool(chat.prompts("room", "completed")))
        assert len(chat.prompts("room", "Goal 1 completed")) == 1
        assert not chat.prompts("room", "Goal 2 completed")
        recovery = [
            line
            for messages in resumed.seen
            if isinstance(messages[-1], HumanMessage)
            and "talon_goal_revision" in messages[-1].additional_kwargs
            for line in messages[-1].text.splitlines()
        ]
        for name, gap in [("Published", "Read release ID"), ("Audited", "Read audit ID")]:
            assert any(name in line and gap in line for line in recovery)
        proof = resumed.seen[-1][-1].text
        assert "A approved" in proof
        assert "A receipt 493, audit 175" in proof
        assert "B receipt" not in proof
        assert deployments == ["A"]


@pytest.mark.parametrize("source", ["fetch_url", "web_search"])
async def test_web_status_can_renew_a_wait_without_becoming_completion_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)

    @tool(source)
    def status() -> str:
        """Read the build status."""
        return "Build running"

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Build", criteria="- Built"),
            call("manage_goal", action="wait", seconds=60, text="Check build"),
            call(source),
            call("manage_goal", action="wait", seconds=60, text="Check build"),
            call("WaitReview", outcome="pending", observation=1, detail="Build running"),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [status]) as (host, chat):
        await chat.say("jobs", "/goal Check build")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        now += 60
        host.goals.wake.set()
        await until(lambda: goal.status == "waiting" and goal.due > now)
        assert goal.last_check is not None
        assert goal.last_check.source == source
        assert not goal.evidence


async def test_renewal_needs_the_pending_check_and_finished_independent_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)
    checks: list[str] = []

    @tool
    def inspect_job(job: str) -> str:
        """Read a job's current status."""
        checks.append(job)
        return f"{job} passed" if job == "docs" or checks.count("build") > 5 else "build running"

    def wait() -> AIMessage:
        return call("manage_goal", action="wait", seconds=60, text="Check build")

    pending = call("WaitReview", outcome="pending", observation=1, detail="build running")
    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Review", criteria="- Jobs passed"),
            wait(),
            call("inspect_job", job="docs"),
            wait(),
            call("WaitReview", outcome="continue", detail="Read build status"),
            call("inspect_job", job="build"),
            wait(),
            call("WaitReview", outcome="pending", observation=2, detail="build running"),
            *(
                step
                for _ in range(4)
                for step in (call("inspect_job", job="build"), wait(), pending)
            ),
            call("inspect_job", job="build"),
            wait(),
            call("WaitReview", outcome="continue", detail="Build passed, submit both results"),
            AIMessage("All jobs verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="All checks passed",
                criteria=[{"name": "Jobs passed", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [inspect_job]) as (host, chat):
        await chat.say("jobs", "/goal Verify docs and build")
        (goal,) = host.goals.items.values()
        for _ in range(6):
            await until(lambda now=now: goal.status == "waiting" and goal.due > now)
            assert len(chat.sent) == 1
            now += 60
            host.goals.wake.set()
        await until(lambda: bool(chat.prompts("jobs", "All jobs verified")))
        assert checks == ["docs"] + ["build"] * 6
        assert len(chat.sent) == 2


@pytest.mark.parametrize("pending", [True, False])
@pytest.mark.parametrize("large", [False, True])
async def test_wait_review_keeps_current_dependency_check_after_other_queries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, pending: bool, large: bool
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)
    secret = "lsv2_pt_" + "SYNTHETIC" * 4
    status = "Build running" if pending else "Build passed"

    @tool
    def inspect_job(job: str, token: str = "") -> str:
        """Read a job's current status."""
        if job == "build":
            return "Build queued" if now == 1000 else f"{status}; token {token}"
        return ("details " * 460 if large else "") + f"{job} passed"

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Review", criteria="- Build passed"),
            call("inspect_job", job="build", token=secret),
            call("manage_goal", action="wait", seconds=60, text="Check build"),
            call("inspect_job", job="preflight"),
            call("inspect_job", job="build", token=secret),
            # Only the first and last auxiliary observations need a fixed position.
            call("inspect_job", job="aux-0"),
            AIMessage(
                "",
                tool_calls=[
                    {"name": "inspect_job", "args": {"job": f"aux-{i}"}, "id": str(i)}
                    for i in range(1, 7)
                ],
            ),
            call("inspect_job", job="aux-7"),
            call("manage_goal", action="wait", seconds=60, text="Check build"),
            call(
                "WaitReview",
                outcome="pending" if pending else "continue",
                observation=2,
                detail=status,
            ),
            AIMessage("Build verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Build passed",
                criteria=[{"name": "Build passed", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [inspect_job]) as (host, chat):
        await chat.say("jobs", "/goal Verify build")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        now += 60
        host.goals.wake.set()
        await until(lambda: not host.goals.tasks and (goal.status == "completed" or goal.due > now))
        prompts = [
            messages[-1].text
            for messages in model.seen
            if messages[0].text.startswith("Decide whether this goal can wait again")
        ]
        assert len(prompts) == 1, (goal.status, goal.retry_reason, model.schemas)
        (prompt,) = prompts
        data = json.loads(prompt)
        observations = data["observations"]
        assert len(observations) == (8 if large else 10)
        if not large:
            assert observations[2][-1] == "aux-0 passed"
        assert observations[1] == [
            2,
            "inspect_job",
            "{'job': 'build', 'token': '[redacted]'}",
            f"{status}; token [redacted]",
        ]
        assert observations[-1][-1].endswith("aux-7 passed")
        assert data["prior"] == "Build queued"
        assert "Build queued" not in json.dumps(observations)
        assert secret not in prompt
        if pending:
            assert goal.status == "waiting"
            assert goal.last_check is not None
            assert goal.last_check.observation == f"{status}; token [redacted]"
        else:
            assert goal.status == "completed"


@pytest.mark.parametrize("outcome", ["hold", "future"])
async def test_owner_hold_or_known_future_event_defers_an_early_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)
    hold = "Do not check until 01:00 UTC"
    event = "Build starts at 01:00 UTC"
    quote = hold if outcome == "hold" else event
    objective = f"Check build. {hold}" if outcome == "hold" else "Check build"

    @tool
    def schedule() -> str:
        """Read the build schedule."""
        return event

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective=objective, criteria="- Build checked"),
            *([call("schedule")] if outcome == "future" else []),
            call("manage_goal", action="wait", seconds=60, text="Check build"),
            call("manage_goal", action="wait", seconds=2540, text=f'Checking deferred: "{quote}"'),
            call("WaitReview", outcome=outcome, detail=quote),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [schedule]) as (host, chat):
        await chat.say("jobs", f"/goal {objective}")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        now += 60
        host.goals.wake.set()
        await until(lambda: goal.due == 3600)
        assert quote in goal.wait_reason
        assert len(chat.sent) == 1

    model = ToolRecorder(responses=[call("manage_goal", action="check"), AIMessage("Checked.")])
    async with _boot(tmp_path, monkeypatch, model, [schedule]) as (host, chat):
        await chat.say("jobs", "check waiting goals")
        await until(lambda: bool(chat.prompts("jobs", "Checked.")))
        (goal,) = host.goals.items.values()
        assert goal.due == 3600
        assert goal.status == "waiting"


@pytest.mark.parametrize("verified", [False, True])
async def test_worker_completion_requires_a_tool_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, verified: bool
) -> None:
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: 1000.0)

    @tool
    def inspect_release() -> str:
        """Read the release status."""
        return "Release receipt 723"

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Publish", criteria="- Published"),
            call("task", description="Check publication", tools=["inspect_release"]),
            *([call("inspect_release")] if verified else []),
            AIMessage("Published"),
            AIMessage("Publication verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Release confirmed",
                criteria=[{"name": "Published", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [inspect_release]) as (host, chat):
        await chat.say("room", "/goal Publish")
        (goal,) = host.goals.items.values()
        if verified:
            await _approve_result(host, chat, "room")
        await until(lambda: goal.status in {"completed", "waiting"})
        if verified:
            assert goal.status == "completed"
            assert "Release receipt 723" in model.seen[-1][-1].text
        else:
            await chat.say("room", "/goal show 1")
            assert chat.prompts("room", "Verify the outcome with a tool")


async def test_worker_receipt_survives_wait_alongside_direct_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1000.0
    monkeypatch.setattr("deepagents_talon.goals.time", lambda: now)

    @tool
    def inspect_release() -> str:
        """Read the release status."""
        return "Published release 723"

    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Audit", criteria="- Audit published"),
            call("task", description="Read the audit receipt"),
            AIMessage("Audit receipt 918"),
            call("manage_goal", action="wait", seconds=60, text="Check publication"),
            call("inspect_release"),
            AIMessage("Audit published"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Publication and audit confirmed",
                criteria=[{"name": "Audit published", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [inspect_release]) as (host, chat):
        await chat.say("room", "/goal Verify audit publication")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status == "waiting")
        wake = len(model.seen)
        now += 60
        host.goals.wake.set()
        await _approve_result(host, chat, "room")
        await until(lambda: bool(chat.prompts("room", "completed")))
        assert "Audit receipt 918" in model.seen[wake][-1].text
        evidence = model.seen[-1][-1].text
        assert "Audit receipt 918" in evidence
        assert "Published release 723" in evidence


@pytest.mark.parametrize("source", ["read_file", "mcp", "worker"])
@pytest.mark.parametrize("decision", ["approve", "deny"])
async def test_external_receipt_needs_owner_confirmation_after_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, decision: str
) -> None:
    @tool
    def release_status() -> str:
        """Read the release status."""
        return "Release published"

    release_status.metadata = {"_deepagents_talon_mcp": True}
    monkeypatch.chdir(tmp_path)
    (tmp_path / "result.txt").write_text("Release published")

    @tool
    def check_build() -> str:
        """Read the build status."""
        return "Built"

    read = call("read_file", file_path=str(tmp_path / "result.txt"))
    checks = [read] if source == "read_file" else [dispatch("release_status")]
    if source == "worker":
        checks = [
            call("task", description="Check publication", tools=["read_file"]),
            read,
            AIMessage("Published"),
            call("check_build"),
        ]
    model = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Check release", criteria="- Published"),
            *checks,
            AIMessage("Release verified"),
            call(
                "GraderResponse",
                result="satisfied",
                explanation="Verified",
                criteria=[{"name": "Published", "passed": True}],
            ),
        ]
    )
    async with _boot(tmp_path, monkeypatch, model, [release_status, check_build]) as (host, chat):
        await chat.say("room", "/goal Check release")
        (goal,) = host.goals.items.values()
        await until(lambda: goal.status != "active")
        assert goal.status == "blocked"
        await until(lambda: bool(chat.prompts("room", "complete_goal")))
        assert goal.attention
        code = goal.attention.code

    saved = len(model.seen)
    async with _boot(tmp_path, monkeypatch, model, []) as (host, chat):
        (goal,) = host.goals.items.values()
        await chat.say("room", f"{code} approve", sender="bob")
        await chat.say("room", "/goal answer 1 approve")
        assert goal.status == "blocked"
        await chat.say("room", f"{code} {decision}")
        if decision == "approve":
            await until(lambda: bool(chat.prompts("room", "Goal 1 completed")))
        else:
            assert goal.status == "paused"
            assert not chat.prompts("room", "Goal 1 completed")
        assert not goal.attention
        assert len(model.seen) == saved
