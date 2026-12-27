"""Unit tests for unified pause-and-resume HITL approvals on Planner and Workers."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import PrivateAttr

from deepagents_talon.background import (
    BackgroundSubagents,
)
from deepagents_talon.channels import discord, slack, telegram
from deepagents_talon.config import TalonConfig
from deepagents_talon.cron.jobs import CronJobStore, CronSchedule
from deepagents_talon.cron.scheduler import PersistentCronScheduler
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ChannelReaction,
    SendResult,
    ToolApprovalRequest,
    ToolApprovalTimeoutError,
)
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import (
    TaskTools,
    prepare_subagents,
)
from deepagents_talon.tool_approvals import ToolApprovalStore
from tests.unit_tests.test_planner import _ScriptedChatModel
from tests.unit_tests.test_planner_workers import (
    _make_task_request,
    _owner_channel,
    _unused_handler,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable

    from tests.conftest import RecordingChannel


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
    task_tools.bind({"deploy_fix": deploy_fix, "task": task_tools.tools[0]})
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
    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def invoke(self, request: AgentRequest) -> AgentResult:
        del request
        return AgentResult(text="ok")

    async def recover_interrupted(self, conversation_id: str) -> None:
        del conversation_id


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
        t1 = asyncio.create_task(host._request_planner_tool_approval(req1))
        t2 = asyncio.create_task(host._request_planner_tool_approval(req2))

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

        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/planner",
                sender_id="U_OWNER",
                metadata={"is_dm": True},
            ),
        )
        status = channel.sent[-1][1]
        assert "Needs you:" in status
        assert "security-audit: review deploy_fix" in status
        assert "prod-a" not in status
        assert "rotate_key" not in status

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

        req = ToolApprovalRequest(
            conversation_id="subagent-exp",
            interrupt_id="int-exp",
            action_requests=({"name": "deploy_fix", "args": {}},),
            source_label="Planner Worker `worker` (subagent-exp)",
            goal="expiry-goal",
        )
        timed_out = False
        try:
            await host._request_planner_tool_approval(req)
        except ToolApprovalTimeoutError:
            timed_out = True
        assert timed_out is True
        # Pending prompt was cleaned up so a late "approve" does not get swallowed as an approval.
        assert not host._approval_broker.pending
    finally:
        await host.stop()


async def _trigger_upgrade(host: TalonHost, channel: RecordingChannel, config: TalonConfig) -> None:
    store = CronJobStore(assistant_id=config.assistant_id, cron_dir=config.cron_dir)
    wake = store.create_planner_wake(
        prompt="Check release notes", schedule=CronSchedule.parse("every 10m"), goal="patch-e2e"
    )
    host.scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=lambda job, text: host.deliver_scheduled_result(None, job, text),
        now=lambda: wake.next_run_at,
    )
    await host.scheduler.tick_once()
    # Wait for the Worker's labeled approval prompt in Home Conversation.
    for _ in range(200):
        if any("upgrade" in text for _, text in channel.sent):
            break
        await asyncio.sleep(0.01)
    prompts = [text for chat, text in channel.sent if chat == "D_HOME" and "upgrade" in text]
    assert len(prompts) == 1
    assert "patch-e2e" in prompts[0]


async def _resolve_upgrade(
    host: TalonHost, channel: RecordingChannel, runtime: DeepAgentRuntime, decision: str
) -> None:
    if decision == "cancel":
        home = host.planner_state.home
        assert home
        runtime.background.deliver(home.conversation_root, "unrelated", "Separate report")
        await host.receive_message(
            channel,
            ChannelMessage("D_HOME", "/planner off", "U_OWNER", metadata={"is_dm": True}),
        )
        assert runtime.background.results(home.conversation_root)
    elif decision != "timeout":
        await host.receive_reaction(
            channel,
            ChannelReaction(
                conversation_id="D_HOME",
                message_id="e2e-prompt",
                emoji="👍" if decision == "approve" else "👎",
                sender_id="U_OWNER",
            ),
        )


@pytest.mark.parametrize("decision", ["approve", "reject", "cancel", "timeout"])
async def test_planner_worker_checks_release_notes_then_waits_for_home_approval_to_upgrade(
    tmp_path: Path,
    decision: str,
) -> None:
    executed: list[str] = []

    @tool
    def release_notes() -> str:
        """Read the latest release notes."""
        executed.append("notes")
        return "Version 1.2.3 fixes the synchronization bug."

    @tool
    def upgrade(target: str) -> str:
        """Apply a gated deployment fix."""
        executed.append(target)
        return f"deployed:{target}"

    assistant_dir = tmp_path / "home" / "test"
    assistant_dir.mkdir(parents=True)
    approval_store = ToolApprovalStore(assistant_dir / "tools.json")
    approval_store.ensure()
    snapshot = approval_store.read()
    approval_store.update({"upgrade": True}, snapshot.revision)

    assignment = "Use release_notes and upgrade to install 1.2.3 on staging only. No production."
    planner_model = _BindingFakeModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": assignment,
                            "tools": ["release_notes", "upgrade"],
                            "goal": "patch-e2e",
                        },
                        "id": "call-task-1",
                    }
                ],
            ),
            AIMessage(content=""),
            AIMessage(
                content=json.dumps(
                    {"update": "Installed 1.2.3." if decision == "approve" else "Upgrade blocked."}
                )
            ),
        ]
    )
    worker_model = _ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "release_notes", "args": {}, "id": "call-notes"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "upgrade", "args": {"target": "1.2.3"}, "id": "call-d1"}],
            ),
            AIMessage(content="Deployed." if decision == "approve" else "Approval denied."),
        ]
    )
    runtime = DeepAgentRuntime(
        model=planner_model,
        tools=[release_notes, upgrade],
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
        planner_approval_timeout_seconds=0.4 if decision == "timeout" else 10,
    )
    await host.start()
    try:
        dm = ChannelMessage("D_HOME", "/planner on", "U_OWNER", metadata={"is_dm": True})
        await host.receive_message(channel, dm)
        channel.sent.clear()
        channel.next_message_id = "e2e-prompt"

        await _trigger_upgrade(host, channel, config)
        assert executed == ["notes"]
        assert len(host.planner_state.in_flight_workers) == 1
        # Persisted state recorded the awaiting_approval Worker before approval.
        assert any(
            rec.status == "awaiting_approval" and "upgrade" in rec.pending_tools
            for rec in host.planner_state.in_flight_workers
        )

        initial = worker_model.model_messages[0]
        (opener,) = [message for message in initial if message.type == "human"]
        assert opener.text.startswith(f"{assignment}\n\nCurrent time at turn start:")
        assert set(worker_model.bound_tool_names[0]) == {"release_notes", "upgrade"}
        await _resolve_upgrade(host, channel, runtime, decision)
        async with asyncio.timeout(3):
            await asyncio.gather(
                *(job.worker for job in runtime.background._jobs.values() if job.worker)
            )
        assert executed == (["notes", "1.2.3"] if decision == "approve" else ["notes"])
        assert host.planner_state.in_flight_workers == ()
        if decision != "cancel":
            await host._dispatch_background_results()
            await asyncio.gather(*host._tasks.values())
            assert channel.sent[-1] == (
                "D_HOME",
                "Installed 1.2.3." if decision == "approve" else "Upgrade blocked.",
            )
            assert len(channel.sent) == 2
    finally:
        await host.stop()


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
