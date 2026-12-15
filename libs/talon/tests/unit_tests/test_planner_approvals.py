"""Unit tests for unified pause-and-resume HITL approvals on Planner and Workers."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from deepagents.backends import StateBackend
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import PrivateAttr

from deepagents_talon.background import (
    BackgroundJobInfo,
    BackgroundSubagents,
    WorkerLifecycleEvent,
)
from deepagents_talon.channels import discord, slack, telegram
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ChannelReaction,
    SendResult,
    ToolApprovalDecision,
    ToolApprovalRequest,
    ToolApprovalTimeoutError,
)
from deepagents_talon.planner import PlannerEvent
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import (
    PLANNER_DELEGATION_CONTRACT,
    TaskTools,
    planner_subagent_contract,
    prepare_subagents,
)
from deepagents_talon.tool_approvals import ToolApprovalStore
from tests.unit_tests.test_planner_workers import (
    _make_task_request,
    _owner_channel,
    _unused_handler,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable

    from deepagents_talon.background import BackgroundCompletionHandler, WorkerLifecycleHandler
    from deepagents_talon.interfaces import PlannerWorkerHandlers, ToolApprovalHandler


class _BindingFakeModel(FakeMessagesListChatModel):
    """Fake model supporting tool binding for real LangGraph subagent runs."""

    _bound_tools: list[list[str]] = PrivateAttr(default_factory=list)

    def bind_tools(
        self, tools: Sequence[object], **kwargs: object
    ) -> Runnable[object, BaseMessage]:
        self._bound_tools.append([getattr(item, "name", str(item)) for item in tools])
        if kwargs:
            return self.bind(**kwargs)
        return self


@pytest.mark.parametrize("defer_mcp", [True, False])
async def test_planner_worker_pauses_for_approval_and_resumes_when_approved(
    tmp_path: Path,
    *,
    defer_mcp: bool,
) -> None:
    executed: list[str] = []

    @tool
    def deploy_fix(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    deploy_fix.metadata = {"_deepagents_talon_mcp": True}
    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_mcp_tool" if defer_mcp else "deploy_fix",
                        "args": {"name": "deploy_fix", "arguments": {"target": "prod-1"}}
                        if defer_mcp
                        else {"target": "prod-1"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="Deployment complete for prod-1."),
        ]
    )
    if defer_mcp:
        worker_model.responses.insert(
            0,
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "select_mcp_tools", "id": "select", "args": {"names": ["deploy_fix"]}},
                    {
                        "name": "call_mcp_tool",
                        "id": "premature",
                        "args": {"name": "deploy_fix", "arguments": {"target": "must-not-run"}},
                    },
                ],
            ),
        )
    saver = InMemorySaver()
    interrupt_on = {"deploy_fix": True}
    specs = [
        {
            "name": "worker",
            "description": "General Worker",
            "system_prompt": "Run the requested task.",
            "tools": [deploy_fix],
        }
    ]
    prepared, _ = prepare_subagents(
        specs,
        worker_model,
        interrupt_on,
        checkpointer=saver,
        defer_mcp=defer_mcp,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
    )
    task_tools = TaskTools(
        worker_model,
        interrupt_on,
        subagents=specs,
        prepared=prepared,  # type: ignore[arg-type]
        backend=None,  # type: ignore[arg-type]
        checkpointer=saver,
        delegation_contract=PLANNER_DELEGATION_CONTRACT,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
        support_goal=True,
        defer_mcp=defer_mcp,
    )
    task_tools.bind({"deploy_fix": deploy_fix}, task_tool=task_tools.tools[0])
    assert task_tools._task is not None

    seen_requests: list[ToolApprovalRequest] = []
    approval_gate: asyncio.Future[ToolApprovalDecision] = asyncio.get_running_loop().create_future()

    async def approve_handler(request: ToolApprovalRequest) -> ToolApprovalDecision:
        seen_requests.append(request)
        return await approval_gate

    completed: list[BackgroundJobInfo] = []
    done = asyncio.Event()

    def on_complete(info: BackgroundJobInfo) -> None:
        completed.append(info)
        done.set()

    pool = BackgroundSubagents(max_running=2, pool_scope="dedicated to Planner Workers")
    pool.set_completion_handler(on_complete)
    pool.set_approval_handler(approve_handler)

    req = _make_task_request(
        task_tools._task,
        "planner:0",
        description="Deploy the security fix to prod-1",
        goal="patch-cve",
    )
    msg = await pool.awrap_tool_call(req, _unused_handler)
    assert "Started background subagent" in str(msg.content)

    # Wait until the Worker pauses at the gated tool.
    for _ in range(50):
        if seen_requests:
            break
        await asyncio.sleep(0.01)

    assert len(seen_requests) == 1
    assert executed == []
    assert seen_requests[0].goal == "patch-cve"
    assert seen_requests[0].source_label is not None
    assert "worker" in seen_requests[0].source_label
    assert [a["args"] for a in seen_requests[0].action_requests] == [{"target": "prod-1"}]
    assert ("deploy_fix" in worker_model._bound_tools[0]) is not defer_mcp

    # Approve and verify Worker resumes, runs the tool, and reports completion.
    approval_gate.set_result("approve")
    await asyncio.wait_for(done.wait(), timeout=2.0)

    assert executed == ["prod-1"]
    assert len(completed) == 1
    assert completed[0].goal == "patch-cve"
    assert "Deployment complete for prod-1." in (completed[0].result or "")


async def test_planner_worker_rejection_skips_tool_and_resumes_cleanly(tmp_path: Path) -> None:
    executed: list[str] = []

    @tool
    def deploy_fix(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "deploy_fix", "args": {"target": "prod-2"}, "id": "call-1"}],
            ),
            AIMessage(content="Skipped deployment after operator denial."),
        ]
    )
    saver = InMemorySaver()
    interrupt_on = {"deploy_fix": True}
    specs = [
        {
            "name": "worker",
            "description": "General Worker",
            "system_prompt": "Run the requested task.",
            "tools": [deploy_fix],
        }
    ]
    prepared, _ = prepare_subagents(
        specs,
        worker_model,
        interrupt_on,
        checkpointer=saver,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
    )
    task_tools = TaskTools(
        worker_model,
        interrupt_on,
        subagents=specs,
        prepared=prepared,  # type: ignore[arg-type]
        backend=None,  # type: ignore[arg-type]
        checkpointer=saver,
        delegation_contract=PLANNER_DELEGATION_CONTRACT,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
        support_goal=True,
    )
    task_tools.bind({"deploy_fix": deploy_fix}, task_tool=task_tools.tools[0])
    assert task_tools._task is not None

    async def reject_handler(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        return "reject"

    completed: list[BackgroundJobInfo] = []
    done = asyncio.Event()
    pool = BackgroundSubagents(max_running=2, pool_scope="dedicated to Planner Workers")
    pool.set_completion_handler(lambda info: (completed.append(info), done.set()))
    pool.set_approval_handler(reject_handler)

    req = _make_task_request(task_tools._task, "planner:0", description="Deploy prod-2", goal="ops")
    await pool.awrap_tool_call(req, _unused_handler)
    await asyncio.wait_for(done.wait(), timeout=2.0)

    assert executed == []
    assert len(completed) == 1
    assert "Skipped deployment" in (completed[0].result or "")


async def test_planner_worker_pauses_execution_timer_during_approval_and_handles_expiry(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool
    def deploy_fix(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "deploy_fix", "args": {"target": "prod-3"}, "id": "call-1"}],
            ),
            AIMessage(content="Finished after long wait."),
        ]
    )
    saver = InMemorySaver()
    interrupt_on = {"deploy_fix": True}
    specs = [
        {
            "name": "worker",
            "description": "General Worker",
            "system_prompt": "Run the requested task.",
            "tools": [deploy_fix],
        }
    ]
    prepared, _ = prepare_subagents(
        specs,
        worker_model,
        interrupt_on,
        checkpointer=saver,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
    )
    task_tools = TaskTools(
        worker_model,
        interrupt_on,
        subagents=specs,
        prepared=prepared,  # type: ignore[arg-type]
        backend=None,  # type: ignore[arg-type]
        checkpointer=saver,
        delegation_contract=PLANNER_DELEGATION_CONTRACT,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
        support_goal=True,
    )
    task_tools.bind({"deploy_fix": deploy_fix}, task_tool=task_tools.tools[0])
    assert task_tools._task is not None

    # Execution timeout is 0.12s, but approval wait takes 0.22s — timer must be paused!
    saw_awaiting_status = False

    async def slow_approve(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        nonlocal saw_awaiting_status
        saw_awaiting_status = any(j.status == "awaiting_approval" for j in pool.active_jobs())
        await asyncio.sleep(0.22)
        return "approve"

    completed: list[BackgroundJobInfo] = []
    done = asyncio.Event()
    pool = BackgroundSubagents(
        max_running=2,
        pool_scope="dedicated to Planner Workers",
        task_timeout=0.12,
    )
    pool.set_completion_handler(lambda info: (completed.append(info), done.set()))
    pool.set_approval_handler(slow_approve)

    req = _make_task_request(task_tools._task, "planner:0", description="Slow approval", goal="g1")
    await pool.awrap_tool_call(req, _unused_handler)
    await asyncio.wait_for(done.wait(), timeout=2.0)

    assert saw_awaiting_status is True
    assert executed == ["prod-3"]
    assert "Finished after long wait." in (completed[0].result or "")

    # Now verify approval expiry auto-rejects cleanly without executing the gated tool.
    executed.clear()
    completed.clear()
    done.clear()
    expiry_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "deploy_fix", "args": {"target": "prod-4"}, "id": "call-2"}],
            ),
            AIMessage(content="Approval expired; action skipped."),
        ]
    )
    prepared2, _ = prepare_subagents(
        specs,
        expiry_model,
        interrupt_on,
        checkpointer=saver,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
    )
    task_tools2 = TaskTools(
        expiry_model,
        interrupt_on,
        subagents=specs,
        prepared=prepared2,  # type: ignore[arg-type]
        backend=None,  # type: ignore[arg-type]
        checkpointer=saver,
        delegation_contract=PLANNER_DELEGATION_CONTRACT,
        subagent_contract=planner_subagent_contract(tmp_path / "planner"),
        support_goal=True,
    )
    task_tools2.bind({"deploy_fix": deploy_fix}, task_tool=task_tools2.tools[0])
    assert task_tools2._task is not None

    async def expiring_handler(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        raise ToolApprovalTimeoutError

    pool.set_approval_handler(expiring_handler)
    req2 = _make_task_request(task_tools2._task, "planner:0", description="Expiry test", goal="g2")
    await pool.awrap_tool_call(req2, _unused_handler)
    await asyncio.wait_for(done.wait(), timeout=2.0)

    assert executed == []
    assert "Approval expired" in (completed[0].result or "")


async def test_main_agent_subagent_without_approval_handler_keeps_existing_behavior() -> None:
    executed: list[str] = []

    @tool
    def deploy_fix(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "deploy_fix", "args": {"target": "prod-5"}, "id": "call-1"}],
            ),
            AIMessage(content="Should not reach here."),
        ]
    )
    interrupt_on = {"deploy_fix": True}
    specs = [
        {
            "name": "worker",
            "description": "General Worker",
            "system_prompt": "Run the requested task.",
            "tools": [deploy_fix],
        }
    ]
    prepared, _ = prepare_subagents(specs, worker_model, interrupt_on)
    task_tools = TaskTools(
        worker_model,
        interrupt_on,
        subagents=specs,
        prepared=prepared,  # type: ignore[arg-type]
        backend=None,  # type: ignore[arg-type]
    )
    task_tools.bind({"deploy_fix": deploy_fix}, task_tool=task_tools.tools[0])
    assert task_tools._task is not None

    pool = BackgroundSubagents(max_running=2)
    req = _make_task_request(task_tools._task, "main:0", description="Main subagent")
    await pool.awrap_tool_call(req, _unused_handler)
    for _ in range(50):
        if pool.results("main:0"):
            break
        await asyncio.sleep(0.01)

    assert executed == []
    results = pool.results("main:0")
    assert len(results) == 1
    assert "Subagent needs tool approval; the protected action has not run." in next(
        iter(results.values())
    )


class _ApprovalTestRuntime:
    """Minimal runtime test double capturing registered Planner approval & Worker handlers."""

    def __init__(self) -> None:
        self.approval_handler: ToolApprovalHandler | None = None
        self.worker_handler: BackgroundCompletionHandler | None = None
        self.lifecycle_handler: WorkerLifecycleHandler | None = None
        self.planner_requests: list[AgentRequest] = []
        self.planner_called = asyncio.Event()
        self.active_workers: list[BackgroundJobInfo] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def invoke(self, request: AgentRequest) -> AgentResult:
        del request
        return AgentResult(text="ok")

    async def recover_interrupted(self, conversation_id: str) -> None:
        del conversation_id

    async def invoke_planner(self, request: AgentRequest) -> AgentResult:
        self.planner_requests.append(request)
        self.planner_called.set()
        return AgentResult(text="planner done")

    async def recover_planner_interrupted(self, conversation_id: str) -> None:
        del conversation_id

    def set_planner_worker_handlers(self, handlers: PlannerWorkerHandlers | None) -> None:
        self.approval_handler = handlers.on_approval if handlers else None
        self.worker_handler = handlers.on_complete if handlers else None
        self.lifecycle_handler = handlers.on_lifecycle if handlers else None

    def list_planner_workers(self) -> list[BackgroundJobInfo]:
        return list(self.active_workers)

    async def cancel_planner_workers(self) -> bool:
        self.active_workers.clear()
        return True


async def test_host_surfaces_labeled_serialized_approvals_and_enforces_owner_only(
    tmp_path: Path,
) -> None:
    channel = _owner_channel("U_OWNER")
    runtime = _ApprovalTestRuntime()
    config = TalonConfig(assistant_id="test", home=tmp_path / "home")
    host = TalonHost(
        config=config,
        agent=runtime,
        channels=[channel],
        planner_debounce_seconds=0.0,
    )
    await host.start()
    try:
        # Enable planner in Owner DM to bind Home Conversation.
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/planner on",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        channel.sent.clear()
        assert runtime.approval_handler is not None

        req1 = ToolApprovalRequest(
            conversation_id="subagent-1",
            interrupt_id="int-1",
            action_requests=({"name": "deploy_fix", "args": {"target": "prod-a"}},),
            source_label="Planner Worker `worker` (subagent-1)",
            goal="security-audit",
            task_description="Patch prod-a",
        )
        req2 = ToolApprovalRequest(
            conversation_id="subagent-2",
            interrupt_id="int-2",
            action_requests=({"name": "rotate_key", "args": {"env": "staging"}},),
            source_label="Planner Worker `worker` (subagent-2)",
            goal="key-rotation",
            task_description="Rotate staging key",
        )

        # Launch two concurrent Worker approval requests.
        channel.next_message_id = "msg-1"
        t1 = asyncio.create_task(runtime.approval_handler(req1))
        t2 = asyncio.create_task(runtime.approval_handler(req2))

        for _ in range(50):
            if channel.sent:
                break
            await asyncio.sleep(0.01)

        # Strictly one prompt sent at a time (serialized — no collision!).
        assert len(channel.sent) == 1
        first_chat, first_prompt = channel.sent[0]
        assert first_chat == "D_HOME"
        assert "security-audit" in first_prompt
        assert "Planner Worker `worker` (subagent-1)" in first_prompt
        assert "deploy_fix" in first_prompt

        # Non-Owner cannot approve via quoted reply or reaction!
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="approve",
                sender_id="U_INTRUDER",
                metadata={"is_dm": True, "quoted_message_id": "msg-1"},
            ),
        )
        await host.receive_reaction(
            channel,
            ChannelReaction(
                conversation_id="D_HOME",
                message_id="msg-1",
                emoji="👍",
                sender_id="U_INTRUDER",
            ),
        )
        assert not t1.done()
        assert not t2.done()

        # Owner bare "approve" does NOT resolve a background worker approval.
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="approve",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        assert not t1.done()

        # Owner approves first prompt via quoted reply -> t1 resolves and second prompt surfaces.
        channel.next_message_id = "msg-2"
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="approve",
                sender_id="U_OWNER",
                metadata={"is_dm": True, "quoted_message_id": "msg-1"},
            ),
        )
        assert await asyncio.wait_for(t1, timeout=1.0) == "approve"

        for _ in range(50):
            if any("rotate_key" in text for _, text in channel.sent):
                break
            await asyncio.sleep(0.01)
        second_prompts = [text for _, text in channel.sent if "rotate_key" in text]
        assert len(second_prompts) == 1
        assert "key-rotation" in second_prompts[0]

        # Owner rejects second prompt via reaction!
        await host.receive_reaction(
            channel,
            ChannelReaction(
                conversation_id="D_HOME",
                message_id="msg-2",
                emoji="👎",
                sender_id="U_OWNER",
            ),
        )
        assert await asyncio.wait_for(t2, timeout=1.0) == "reject"
    finally:
        await host.stop()


@pytest.mark.parametrize("resend", [False, True])
async def test_failed_planner_approval_delivery_rejects_and_releases_next_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, resend: bool
) -> None:
    channel = _owner_channel()
    host = TalonHost(
        config=TalonConfig(assistant_id="test", home=tmp_path),
        agent=_ApprovalTestRuntime(),
        channels=[channel],
    )
    await host.start()
    try:
        await host.receive_message(
            channel, ChannelMessage("D_HOME", "/planner on", "U_OWNER", metadata={"is_dm": True})
        )
        first_visible = asyncio.Event()
        second_visible = asyncio.Event()
        sending_failure = asyncio.Event()
        release_failure = asyncio.Event()

        async def send_prompt(conversation_id: str, text: str) -> SendResult:
            assert conversation_id == "D_HOME"
            if "first_tool" in text:
                if resend and not first_visible.is_set():
                    first_visible.set()
                    return SendResult(success=True, message_id="first")
                sending_failure.set()
                await release_failure.wait()
                return SendResult(success=False, message_id="failed", error="not permitted")
            assert "second_tool" in text
            second_visible.set()
            return SendResult(success=True, message_id="second")

        def request(tool_name: str) -> ToolApprovalRequest:
            return ToolApprovalRequest(
                conversation_id=tool_name,
                interrupt_id=tool_name,
                action_requests=({"name": tool_name},),
            )

        async def reply(text: str, prompt_id: str) -> None:
            await host.receive_message(
                channel,
                ChannelMessage(
                    "D_HOME",
                    text,
                    "U_OWNER",
                    metadata={"is_dm": True, "quoted_message_id": prompt_id},
                ),
            )

        monkeypatch.setattr(channel, "send_message", send_prompt)
        async with asyncio.timeout(1), asyncio.TaskGroup() as tasks:
            first = tasks.create_task(host._request_planner_tool_approval(request("first_tool")))
            if resend:
                await first_visible.wait()
                tasks.create_task(reply("invalid decision", "first"))
            await sending_failure.wait()
            second = tasks.create_task(host._request_planner_tool_approval(request("second_tool")))
            await asyncio.sleep(0)
            assert not second_visible.is_set()

            release_failure.set()
            assert await first == "reject"
            await second_visible.wait()
            await reply("approve", "second")
            assert await second == "approve"
    finally:
        await host.stop()


async def test_host_planner_approval_expires_and_clears_pending_prompt(tmp_path: Path) -> None:
    channel = _owner_channel("U_OWNER")
    runtime = _ApprovalTestRuntime()
    config = TalonConfig(assistant_id="test", home=tmp_path / "home")
    host = TalonHost(
        config=config,
        agent=runtime,
        channels=[channel],
        planner_debounce_seconds=0.0,
        planner_approval_timeout_seconds=0.05,
    )
    await host.start()
    try:
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/planner on",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        channel.sent.clear()
        assert runtime.approval_handler is not None

        req = ToolApprovalRequest(
            conversation_id="subagent-exp",
            interrupt_id="int-exp",
            action_requests=({"name": "deploy_fix", "args": {}},),
            source_label="Planner Worker `worker` (subagent-exp)",
            goal="expiry-goal",
        )
        timed_out = False
        try:
            await runtime.approval_handler(req)
        except ToolApprovalTimeoutError:
            timed_out = True
        assert timed_out is True
        # Pending prompt was cleaned up so a late "approve" does not get swallowed as an approval.
        assert not host._approval_broker.pending
    finally:
        await host.stop()


async def test_planner_turn_surfaces_approval_while_user_cron_still_auto_denies(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool
    def gated_action(note: str) -> str:
        """Gated action for testing cron vs planner approval policy."""
        executed.append(note)
        return f"ran:{note}"

    approval_store = ToolApprovalStore(tmp_path / "tools.json")
    approval_store.ensure()
    snapshot = approval_store.read()
    approval_store.update({"gated_action": True, "write_file": True}, snapshot.revision)

    planner_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {
                            "file_path": str(tmp_path / "planner" / "note.md"),
                            "content": "hello",
                        },
                        "id": "call-p1",
                    }
                ],
            ),
            AIMessage(content="Saved note."),
        ]
    )
    runtime = DeepAgentRuntime(
        model=planner_model,
        tools=[gated_action],
        assistant_dir=tmp_path,
        approval_store=approval_store,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()
    try:
        seen_planner_approvals: list[ToolApprovalRequest] = []

        async def approve_planner(req: ToolApprovalRequest) -> ToolApprovalDecision:
            seen_planner_approvals.append(req)
            return "approve"

        res = await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="Write a note.",
                metadata={"trigger": "planner"},
                approval_handler=approve_planner,
            )
        )
        assert len(seen_planner_approvals) == 1
        assert seen_planner_approvals[0].source_label == "Planner"
        assert "Saved note." in res.text

        # Ordinary cron run must still auto-deny even if an approval handler were somehow passed.
        cron_model = _BindingFakeModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "gated_action", "args": {"note": "cron"}, "id": "call-c1"}
                    ],
                ),
                AIMessage(content="Cron finished without running gated action."),
            ]
        )
        cron_runtime = DeepAgentRuntime(
            model=cron_model,
            tools=[gated_action],
            assistant_dir=tmp_path,
            approval_store=approval_store,
            checkpointer=InMemorySaver(),
            include_web_tools=False,
            skills=(),
            memory=(),
        )
        await cron_runtime.start()
        try:
            cron_res = await cron_runtime.invoke(
                AgentRequest(
                    conversation_id="job-1:cron:run-1",
                    text="Run gated action",
                    metadata={"trigger": "cron"},
                    approval_handler=approve_planner,
                )
            )
            assert executed == []
            assert "Cron finished" in cron_res.text
        finally:
            await cron_runtime.stop()
    finally:
        await runtime.stop()


async def test_restart_wakes_planner_for_interrupted_workers_and_never_auto_approves(
    tmp_path: Path,
) -> None:
    config = TalonConfig(assistant_id="test", home=tmp_path / "home")
    channel1 = _owner_channel("U_OWNER")
    runtime1 = _ApprovalTestRuntime()
    host1 = TalonHost(
        config=config,
        agent=runtime1,
        channels=[channel1],
        planner_debounce_seconds=0.0,
    )
    await host1.start()
    await host1.receive_message(
        channel1,
        ChannelMessage(
            conversation_id="D_HOME",
            text="/planner on",
            sender_id="U_OWNER",
            metadata={"is_dm": True},
        ),
    )
    assert runtime1.lifecycle_handler is not None
    assert runtime1.approval_handler is not None

    # Simulate a Worker starting and then pausing for a gated tool approval.
    runtime1.lifecycle_handler(
        WorkerLifecycleEvent(
            kind="started",
            task_id="subagent-r1",
            name="worker",
            goal="patch-cve",
        )
    )
    runtime1.lifecycle_handler(
        WorkerLifecycleEvent(
            kind="awaiting_approval",
            task_id="subagent-r1",
            name="worker",
            goal="patch-cve",
            pending_tools=("deploy_fix",),
        )
    )
    pending_task = asyncio.create_task(
        runtime1.approval_handler(
            ToolApprovalRequest(
                conversation_id="subagent-r1",
                interrupt_id="int-r1",
                action_requests=({"name": "deploy_fix", "args": {"target": "prod"}},),
                source_label="Planner Worker `worker` (subagent-r1)",
                goal="patch-cve",
            )
        )
    )
    for _ in range(50):
        if any("deploy_fix" in text for _, text in channel1.sent):
            break
        await asyncio.sleep(0.01)

    # Stop host1 to simulate a Talon restart while the approval is pending.
    await host1.stop()
    # The pending approval must be cancelled (never auto-approved).
    with_cancelled = False
    try:
        decision = await pending_task
    except asyncio.CancelledError:
        with_cancelled = True
    else:
        assert decision != "approve"
    assert with_cancelled is True

    # Start host2 from the same assistant home while /planner is still on.
    channel2 = _owner_channel("U_OWNER")
    runtime2 = _ApprovalTestRuntime()
    host2 = TalonHost(
        config=config,
        agent=runtime2,
        channels=[channel2],
        planner_debounce_seconds=0.0,
    )
    await host2.start()
    try:
        await asyncio.wait_for(runtime2.planner_called.wait(), timeout=2.0)
        assert len(runtime2.planner_requests) == 1
        wake_text = runtime2.planner_requests[0].text
        assert "subagent-r1" in wake_text
        assert "patch-cve" in wake_text
        assert "deploy_fix" in wake_text
        assert "auto-approved" in wake_text.lower()
        # Persisted interrupted records are cleared once surfaced so a 3rd start won't double-wake.
        assert host2.planner_state.in_flight_workers == ()
    finally:
        await host2.stop()

    # Restarting host3 now should NOT trigger another recovery wake.
    channel3 = _owner_channel("U_OWNER")
    runtime3 = _ApprovalTestRuntime()
    host3 = TalonHost(
        config=config,
        agent=runtime3,
        channels=[channel3],
        planner_debounce_seconds=0.0,
    )
    await host3.start()
    try:
        await asyncio.sleep(0.05)
        assert runtime3.planner_requests == []
    finally:
        await host3.stop()


async def test_restart_does_not_wake_planner_when_disabled_or_after_normal_completion(
    tmp_path: Path,
) -> None:
    config = TalonConfig(assistant_id="test", home=tmp_path / "home")
    channel1 = _owner_channel("U_OWNER")
    runtime1 = _ApprovalTestRuntime()
    host1 = TalonHost(
        config=config,
        agent=runtime1,
        channels=[channel1],
        planner_debounce_seconds=0.0,
    )
    await host1.start()
    await host1.receive_message(
        channel1,
        ChannelMessage(
            conversation_id="D_HOME",
            text="/planner on",
            sender_id="U_OWNER",
            metadata={"is_dm": True},
        ),
    )
    assert runtime1.lifecycle_handler is not None

    # Normal start + finish clears in-flight state.
    runtime1.lifecycle_handler(
        WorkerLifecycleEvent(kind="started", task_id="subagent-ok", name="worker", goal="g1")
    )
    runtime1.lifecycle_handler(
        WorkerLifecycleEvent(kind="finished", task_id="subagent-ok", name="worker", goal="g1")
    )
    assert host1.planner_state.in_flight_workers == ()

    # Start another Worker then explicitly disable Planner via `/planner off` -> clears records.
    runtime1.lifecycle_handler(
        WorkerLifecycleEvent(kind="started", task_id="subagent-off", name="worker", goal="g2")
    )
    await host1.receive_message(
        channel1,
        ChannelMessage(
            conversation_id="D_HOME",
            text="/planner off",
            sender_id="U_OWNER",
            metadata={"is_dm": True},
        ),
    )
    assert host1.planner_state.in_flight_workers == ()
    await host1.stop()

    channel2 = _owner_channel("U_OWNER")
    runtime2 = _ApprovalTestRuntime()
    host2 = TalonHost(
        config=config,
        agent=runtime2,
        channels=[channel2],
        planner_debounce_seconds=0.0,
    )
    await host2.start()
    try:
        await asyncio.sleep(0.05)
        assert runtime2.planner_requests == []
    finally:
        await host2.stop()


async def test_end_to_end_host_runtime_planner_worker_approval_and_resume(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool
    def deploy_fix(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    assistant_dir = tmp_path / "home" / "test"
    assistant_dir.mkdir(parents=True)
    approval_store = ToolApprovalStore(assistant_dir / "tools.json")
    approval_store.ensure()
    snapshot = approval_store.read()
    approval_store.update({"deploy_fix": True}, snapshot.revision)

    planner_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Deploy patch to prod-e2e",
                            "subagent_type": "worker",
                            "tools": ["deploy_fix"],
                            "goal": "patch-e2e",
                        },
                        "id": "call-task-1",
                    }
                ],
            ),
            AIMessage(content="Delegated patch-e2e to worker."),
            AIMessage(content="Planner recorded prod-e2e completion."),
        ]
    )
    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "deploy_fix", "args": {"target": "prod-e2e"}, "id": "call-d1"}
                ],
            ),
            AIMessage(content="Worker deployed prod-e2e successfully."),
        ]
    )
    runtime = DeepAgentRuntime(
        model=planner_model,
        tools=[deploy_fix],
        subagents=[
            {
                "name": "worker",
                "description": "General Worker",
                "system_prompt": "Run the task.",
                "model": worker_model,
            }
        ],
        assistant_dir=assistant_dir,
        approval_store=approval_store,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    channel = _owner_channel("U_OWNER")
    config = TalonConfig(assistant_id="test", home=tmp_path / "home")
    host = TalonHost(
        config=config,
        agent=runtime,
        channels=[channel],
        planner_debounce_seconds=0.0,
    )
    await host.start()
    try:
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/planner on",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        channel.sent.clear()
        channel.next_message_id = "e2e-prompt"

        assert host.enqueue_planner_event(
            PlannerEvent(source="main_agent", text="Deploy patch to prod-e2e", goal="patch-e2e")
        )

        # Wait for the Worker's labeled approval prompt in Home Conversation.
        for _ in range(200):
            if any("deploy_fix" in text for _, text in channel.sent):
                break
            await asyncio.sleep(0.01)

        prompts = [text for chat, text in channel.sent if chat == "D_HOME" and "deploy_fix" in text]
        assert len(prompts) == 1
        assert "patch-e2e" in prompts[0]
        assert executed == []
        # Persisted state recorded the awaiting_approval Worker before approval.
        assert any(
            rec.status == "awaiting_approval" and "deploy_fix" in rec.pending_tools
            for rec in host.planner_state.in_flight_workers
        )

        # Owner approves via reaction on the approval prompt.
        pending_prompt = next(iter(host._approval_broker.pending.values()))
        assert pending_prompt.prompt_message_id is not None
        await host.receive_reaction(
            channel,
            ChannelReaction(
                conversation_id="D_HOME",
                message_id=pending_prompt.prompt_message_id,
                emoji="👍",
                sender_id="U_OWNER",
            ),
        )

        # Wait until Worker executes deploy_fix and clears in-flight state.
        for _ in range(200):
            if executed and host.planner_state.in_flight_workers == ():
                break
            await asyncio.sleep(0.01)

        assert executed == ["prod-e2e"]
        assert host.planner_state.in_flight_workers == ()
    finally:
        await host.stop()


async def test_worker_approval_expiry_emits_resumed_lifecycle_event() -> None:
    """Approval expiry clears `awaiting_approval` via `resumed` before the Worker exits."""
    resumed_seen = asyncio.Event()
    release_after_expiry = asyncio.Event()
    lifecycle_events: list[WorkerLifecycleEvent] = []

    @tool
    def gated_op(target: str) -> str:
        """Gated operation."""
        return f"ran {target}"

    worker_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "gated_op", "args": {"target": "x"}, "id": "c-exp"}],
            ),
            AIMessage(content="handled expiry"),
        ]
    )
    checkpointer = InMemorySaver()
    prepared, _ = prepare_subagents(
        [
            {
                "name": "worker",
                "description": "Worker",
                "system_prompt": "Run tool.",
                "tools": [gated_op],
                "model": worker_model,
            }
        ],
        worker_model,
        {"gated_op": True},
        checkpointer=checkpointer,
    )
    task_tools = TaskTools(
        worker_model,
        {"gated_op": True},
        prepared=[spec for spec in prepared if "runnable" in spec],
        backend=StateBackend(),
        checkpointer=checkpointer,
        support_goal=True,
    )
    bg = BackgroundSubagents(pool_scope="planner", task_timeout=5.0)

    def record_lifecycle(event: WorkerLifecycleEvent) -> None:
        lifecycle_events.append(event)
        if event.kind == "resumed":
            resumed_seen.set()

    bg.set_lifecycle_handler(record_lifecycle)

    async def expiring_handler(_req: ToolApprovalRequest) -> ToolApprovalDecision:
        msg = "expired"
        raise ToolApprovalTimeoutError(msg)

    bg.set_approval_handler(expiring_handler)
    done = asyncio.Event()
    bg.set_completion_handler(lambda _info: done.set())

    task_tools.bind({}, task_tool=task_tools.tools[0])
    assert task_tools._task is not None
    original_ainvoke = task_tools._task.ainvoke

    async def slow_finish(call: object, config: object) -> object:
        res = await original_ainvoke(call, config)
        await release_after_expiry.wait()
        return res

    task_tool_wrapped = type("T", (), {"ainvoke": staticmethod(slow_finish)})()
    request = _make_task_request(
        task_tool_wrapped,  # type: ignore[arg-type]
        "planner:0",
        description="run gated_op",
        goal="expiry-goal",
    )
    await bg.awrap_tool_call(request, _unused_handler)
    await asyncio.wait_for(resumed_seen.wait(), timeout=2)
    kinds = [ev.kind for ev in lifecycle_events]
    assert "awaiting_approval" in kinds
    assert "resumed" in kinds
    assert kinds.index("awaiting_approval") < kinds.index("resumed")
    release_after_expiry.set()
    await asyncio.wait_for(done.wait(), timeout=2)


@pytest.mark.parametrize("command", ["/planner on", "/planner off", "/planner reset"])
async def test_lifecycle_change_invalidates_visible_and_queued_planner_approvals(
    tmp_path: Path,
    command: str,
) -> None:
    """A lifecycle change settles outstanding requests without sending stale prompts."""
    channel = _owner_channel("U_OWNER")
    config = TalonConfig(assistant_id="test", home=tmp_path)

    class _NoopAgent:
        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

        async def invoke(self, _request: AgentRequest) -> AgentResult:
            return AgentResult(text="ok")

    host = TalonHost(
        config=config,
        agent=_NoopAgent(),
        channels=[channel],
        planner_approval_timeout_seconds=10.0,
    )
    await host.start()
    try:
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_OLD",
                text="/planner on",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        pending_tasks = [
            asyncio.create_task(
                host._request_planner_tool_approval(
                    ToolApprovalRequest(
                        conversation_id="planner:0",
                        interrupt_id=f"int-{i}",
                        action_requests=({"name": "deploy_fix", "args": {}},),
                        source_label="Planner",
                    )
                )
            )
            for i in range(2)
        ]
        for _ in range(50):
            if host._approval_broker.pending:
                break
            await asyncio.sleep(0.01)
        assert host._approval_broker.pending
        assert host.planner_state.pending_planner_approval_tools == ("deploy_fix",)

        rebound = command == "/planner on"
        target = "D_NEW" if rebound else "D_OLD"
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id=target,
                text=command,
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        visible, queued = await asyncio.wait_for(
            asyncio.gather(*pending_tasks, return_exceptions=True), 1
        )
        if rebound:
            assert visible == "reject"
        else:
            assert isinstance(visible, asyncio.CancelledError)
        assert queued == "reject"
        assert sum("deploy_fix" in text for _, text in channel.sent) == 1
        assert host.planner_state.home is not None
        assert host.planner_state.home.conversation_id == target
        assert host.planner_state.enabled is (command != "/planner off")
        assert host.planner_state.pending_planner_approval_tools == ()
        assert not host._approval_broker.pending
    finally:
        await host.stop()


@pytest.mark.parametrize("planner_reply", [False, True])
async def test_home_turn_can_request_approval_while_worker_waits(
    tmp_path: Path, *, planner_reply: bool
) -> None:
    main_done = asyncio.get_running_loop().create_future()

    class Runtime(_ApprovalTestRuntime):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            assert request.text == "Yes please check the build"
            assert request.approval_handler is not None
            decision = await request.approval_handler(
                ToolApprovalRequest(
                    conversation_id=request.conversation_id,
                    interrupt_id="main",
                    action_requests=({"name": "check_build", "args": {}},),
                )
            )
            main_done.set_result(decision)
            return AgentResult(text="done")

    channel = _owner_channel()
    host = TalonHost(
        config=TalonConfig(assistant_id="test", home=tmp_path), agent=Runtime(), channels=[channel]
    )

    async def send(text: str, *, quote: str | None = None) -> None:
        await host.receive_message(
            channel,
            ChannelMessage(
                "D_HOME", text, "U_OWNER", metadata={"is_dm": True, "quoted_message_id": quote}
            ),
        )

    async def wait_for_prompt(tool_name: str) -> None:
        for _ in range(100):
            if any(tool_name in text for _, text in channel.sent):
                return
            await asyncio.sleep(0.01)
        raise AssertionError(tool_name)

    await host.start()
    try:
        await send("/planner on")
        channel.next_message_id = "worker-prompt"
        worker = asyncio.create_task(
            host._request_planner_tool_approval(
                ToolApprovalRequest(
                    conversation_id="worker",
                    interrupt_id="worker",
                    action_requests=({"name": "deploy_fix", "args": {}},),
                )
            )
        )
        await wait_for_prompt("deploy_fix")
        channel.next_message_id = "main-prompt"
        await send("Yes please check the build")
        await wait_for_prompt("check_build")
        if planner_reply:
            await send("deny", quote="worker-prompt")
            assert await asyncio.wait_for(worker, 1) == "reject"
            assert not main_done.done()
        await send("approve")
        assert await asyncio.wait_for(main_done, 1) == "approve"
        if not planner_reply:
            assert not worker.done()
            await channel.receive_reaction(
                "👎", conversation_id="D_HOME", message_id="worker-prompt", sender_id="U_OWNER"
            )
            assert await asyncio.wait_for(worker, 1) == "reject"
    finally:
        await host.stop()


async def test_bare_yes_reaches_main_agent_and_does_not_approve_worker(tmp_path: Path) -> None:
    """Bare text replies in Home DM go to Main Agent; planner approvals need reaction or quote."""
    received_texts: list[str] = []
    turn_done = asyncio.Event()

    class Runtime(_ApprovalTestRuntime):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            received_texts.append(request.text)
            turn_done.set()
            return AgentResult(text=f"heard:{request.text}")

    channel = _owner_channel("U_OWNER")
    host = TalonHost(
        config=TalonConfig(assistant_id="test", home=tmp_path),
        agent=Runtime(),
        channels=[channel],
    )
    await host.start()
    try:
        await host.receive_message(
            channel,
            ChannelMessage("D_HOME", "/planner on", "U_OWNER", metadata={"is_dm": True}),
        )
        channel.sent.clear()
        channel.next_message_id = "worker-prompt-42"
        worker = asyncio.create_task(
            host._request_planner_tool_approval(
                ToolApprovalRequest(
                    conversation_id="subagent-42",
                    interrupt_id="int-42",
                    action_requests=({"name": "send_email", "args": {"to": "ceo@example.com"}},),
                    source_label="Planner Worker `worker` (subagent-42)",
                    goal="outreach",
                )
            )
        )
        for _ in range(100):
            if any("send_email" in text for _, text in channel.sent):
                break
            await asyncio.sleep(0.01)

        prompt_text = next(text for _, text in channel.sent if "send_email" in text)
        assert "React to this message with `👍` or reply to it" in prompt_text

        # Bare approval/denial words and quotes of unrelated messages must reach Main Agent.
        for text, metadata in (
            ("yes", {"is_dm": True}),
            ("approve", {"is_dm": True}),
            ("no", {"is_dm": True}),
            ("deny", {"is_dm": True}),
            ("yes", {"is_dm": True, "quoted_message_id": "unrelated-msg"}),
        ):
            turn_done.clear()
            await host.receive_message(
                channel,
                ChannelMessage("D_HOME", text, "U_OWNER", metadata=metadata),
            )
            await asyncio.wait_for(turn_done.wait(), timeout=2.0)
            assert not worker.done()

        assert received_texts == ["yes", "approve", "no", "deny", "yes"]

        # Quoted reply targeting the exact prompt resolves the Worker approval without a Main turn.
        await host.receive_message(
            channel,
            ChannelMessage(
                "D_HOME",
                "approve",
                "U_OWNER",
                metadata={"is_dm": True, "quoted_message_id": "worker-prompt-42"},
            ),
        )
        assert await asyncio.wait_for(worker, timeout=1.0) == "approve"
        assert len(received_texts) == 5
    finally:
        await host.stop()


async def test_late_worker_callbacks_cannot_target_rebound_home(tmp_path: Path) -> None:
    channel = _owner_channel("U_OWNER")
    release_worker = asyncio.Event()
    stale_approval = ToolApprovalRequest(
        conversation_id="subagent-old",
        interrupt_id="int-old",
        action_requests=({"name": "old_tool", "args": {}},),
        source_label="Planner Worker `worker` (subagent-old)",
    )

    class _LateWorkerRuntime(_ApprovalTestRuntime):
        late_callback: asyncio.Task[ToolApprovalDecision] | None = None

        async def invoke_planner(self, request: AgentRequest) -> AgentResult:
            if self.late_callback is None:
                self.late_callback = asyncio.create_task(self._emit_late_callbacks())
            return await super().invoke_planner(request)

        async def _emit_late_callbacks(self) -> ToolApprovalDecision:
            await release_worker.wait()
            assert self.worker_handler is not None
            assert self.lifecycle_handler is not None
            assert self.approval_handler is not None
            self.lifecycle_handler(
                WorkerLifecycleEvent(kind="resumed", task_id="subagent-old", name="worker")
            )
            self.worker_handler(
                BackgroundJobInfo(
                    "subagent-old", "planner:0", "worker", "finished", result="old result"
                )
            )
            return await self.approval_handler(stale_approval)

    runtime = _LateWorkerRuntime()
    config = TalonConfig(assistant_id="test", home=tmp_path)
    host = TalonHost(config=config, agent=runtime, channels=[channel], planner_debounce_seconds=0)
    await host.start()
    try:
        for target in ("D_OLD", "D_NEW"):
            await host.receive_message(
                channel,
                ChannelMessage(
                    target, "/planner on", sender_id="U_OWNER", metadata={"is_dm": True}
                ),
            )
            if target == "D_OLD":
                assert host.enqueue_planner_event(PlannerEvent(source="wake", text="start worker"))
                await asyncio.wait_for(runtime.planner_called.wait(), 1)
                runtime.planner_called.clear()
        assert runtime.late_callback is not None
        release_worker.set()
        assert await asyncio.wait_for(runtime.late_callback, 1) == "reject"
        assert host.planner_state.in_flight_workers == ()
        assert not any("old_tool" in text for _, text in channel.sent)
        assert host.enqueue_planner_event(PlannerEvent(source="wake", text="new Home wake"))
        await asyncio.wait_for(runtime.planner_called.wait(), 1)
        assert len(runtime.planner_requests) == 2
        assert "old result" not in runtime.planner_requests[1].text
        assert runtime.planner_requests[1].conversation_id == "planner:0"
    finally:
        if runtime.late_callback is not None and not runtime.late_callback.done():
            runtime.late_callback.cancel()
            await asyncio.gather(runtime.late_callback, return_exceptions=True)
        await host.stop()


def _approval_reply(provider: str, prompt_id: str) -> ChannelMessage:
    if provider == "telegram":
        message = telegram._parse_update(
            {
                "message": {
                    "chat": {"id": 1, "type": "private"},
                    "from": {"id": 2},
                    "message_id": 30,
                    "text": "approve",
                    "reply_to_message": {"message_id": int(prompt_id)},
                }
            }
        )
        assert message is not None
        return message
    if provider == "discord":
        inbound = discord._convert_message(
            SimpleNamespace(
                id=30,
                channel=SimpleNamespace(id=1),
                guild=None,
                author=SimpleNamespace(id=2, bot=False),
                content="approve",
                attachments=[],
                reference=SimpleNamespace(message_id=int(prompt_id)),
            ),
            bot_id=None,
        )
        metadata = discord._message_metadata(inbound)
    else:
        event = slack._convert_event(
            {
                "type": "message",
                "channel_type": "im",
                "channel": "1",
                "user": "2",
                "ts": "30",
                "thread_ts": prompt_id,
                "text": "approve",
            },
            bot_id=None,
        )
        assert event is not None
        metadata = slack._message_metadata(event)
    return ChannelMessage("1", "approve", "2", metadata=metadata)


@pytest.mark.parametrize("provider", ["slack", "telegram", "discord"])
async def test_adapter_reply_targets_only_its_approval(tmp_path: Path, provider: str) -> None:
    channel = _owner_channel()
    host = TalonHost(
        config=TalonConfig(assistant_id="test", home=tmp_path),
        agent=_ApprovalTestRuntime(),
        channels=[channel],
    )
    approval = ToolApprovalRequest(
        conversation_id="main", interrupt_id="test", action_requests=({"name": "run"},)
    )
    main = host._create_pending_tool_approval(
        approval, provider=provider, channel_conversation_id="1", sender_id="2"
    )
    worker = host._create_pending_tool_approval(
        approval, provider=provider, channel_conversation_id="1", sender_id="2"
    )
    main.prompt_message_id, worker.prompt_message_id = "10", "20"
    host._approval_broker.register(("main", "main"), main)
    host._approval_broker.register(("planner", "home"), worker)

    assert not await host._intercept_tool_approval_reply(
        channel, _approval_reply(provider, "99"), "main", "home"
    )
    assert await host._intercept_tool_approval_reply(
        channel, _approval_reply(provider, "20"), "main", "home"
    )
    assert worker.future.result() == "approve"
    assert not main.future.done()
    assert await host._intercept_tool_approval_reply(
        channel, _approval_reply(provider, "10"), "main", "home"
    )
    assert main.future.result() == "approve"
