"""Reopen both the host ledger and SQLite graph, with no inbound message on restart."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from deepagents_talon.host import TalonHost
from deepagents_talon.runtime import DeepAgentRuntime
from tests.test_host import _config
from tests.unit_tests.test_goal_attention import Chat, until
from tests.unit_tests.test_skill_mcp import ToolRecorder, call, dispatch

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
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
    grading = asyncio.Event()
    deployments: list[str] = []

    @tool
    def deploy() -> str:
        """Start a deployment and return its receipt."""
        deployments.append("release")
        return "Receipt 493"

    async def interrupted(*_args: object) -> None:
        grading.set()
        await asyncio.Event().wait()

    initial = ToolRecorder(
        responses=[
            call("GoalProposal", objective="Release", criteria="- Deployed"),
            call("deploy"),
            AIMessage("Release verified"),
        ]
    )
    with monkeypatch.context() as patch:
        patch.setattr("deepagents_talon.goals.grade", interrupted)
        async with _boot(tmp_path, patch, initial, [deploy]) as (_, chat):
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
        assert "Receipt 493" in resumed.seen[0][-1].text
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
            await until(lambda: original.status == "waiting")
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
