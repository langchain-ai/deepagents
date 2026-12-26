from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import ensure_config, set_config_context
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from deepagents_talon.background import BackgroundSubagents
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.channels.slack import _convert_event
from deepagents_talon.commands import COMMANDS_BY_NAME, build_help_message
from deepagents_talon.config import TalonConfig
from deepagents_talon.cron import CronJobStore, CronOrigin, CronSchedule, PersistentCronScheduler
from deepagents_talon.host import (
    _BACKGROUND_FOLLOW_UP,
    TalonHost,
    _BackgroundRoute,
    _format_tool_approval_prompt,
)
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ChannelReaction,
    SendResult,
    ToolApprovalRequest,
)
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_talon.history.records import ArchiveScope

import pytest

from deepagents_talon.authorization import (
    AuthorizationBinding,
    AuthorizationCompleted,
    AuthorizationURL,
    CallbackURLRequested,
    DeviceCode,
    reset_authorization_handler,
    set_authorization_handler,
)
from deepagents_talon.mcp import _run_authorized
from deepagents_talon.mcp_auth import (
    MCPAuthorizationError,
    _channel_handlers,
    _mark_authorization_complete,
    format_login_error,
)


class RecordingScheduler:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


class BlockingAgent:
    def __init__(self) -> None:
        self.started = False
        self.stopped = False
        self.requests: list[AgentRequest] = []
        self.recoveries: list[str] = []
        self.released = asyncio.Event()

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def recover_interrupted(self, conversation_id: str) -> None:
        self.recoveries.append(conversation_id)

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.text == "block":
            await self.released.wait()
        return AgentResult(text=f"reply:{request.text}")


class ExplodingAgent(BlockingAgent):
    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        message = "sensitive upstream detail"
        raise RuntimeError(message)


class FailingStopAgent(BlockingAgent):
    async def stop(self) -> None:
        self.stopped = True
        message = "agent stop failed"
        raise RuntimeError(message)


class StubBackground:
    def __init__(self) -> None:
        self.pending: set[str] = set()
        self.requeued: list[str] = []

    def owners(self) -> set[str]:
        return set(self.pending)

    def results(self, owner: str) -> dict[str, str]:
        return {f"{owner}-task": "result"} if owner in self.pending else {}

    async def cancel(self, owner: str | None = None) -> bool:
        self.pending.discard(owner) if owner else self.pending.clear()
        return True

    def requeue(self, results: object) -> None:
        self.requeued.extend(results)  # type: ignore[arg-type]


class ArchiveAgent(BlockingAgent):
    def __init__(self, *, failures: int = 0) -> None:
        super().__init__()
        self.history_enabled = True
        self.cleared: list[tuple[str, str]] = []
        self.failures = failures

    async def clear_history(self, channel: str, chat: str) -> None:
        if self.failures > 0:
            self.failures -= 1
            message = "archive backend unavailable"
            raise RuntimeError(message)
        self.cleared.append((channel, chat))


class RoutedAgent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.background = StubBackground()


class BackgroundAgent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.background = BackgroundSubagents()


class FailingStartChannel(RecordingChannel):
    async def start(self) -> None:
        message = "channel start failed"
        raise RuntimeError(message)


class PartiallyStartingChannel(RecordingChannel):
    """Channel that acquires a resource and then fails, like the WhatsApp bridge."""

    def __init__(self, provider: str = "broken") -> None:
        super().__init__(provider=provider)
        self.bridge_running = False

    async def start(self) -> None:
        self.started = True
        self.bridge_running = True
        message = "bridge did not become ready"
        raise RuntimeError(message)

    async def stop(self) -> None:
        self.bridge_running = False
        await super().stop()


class FailingRecoveryAgent(BlockingAgent):
    async def recover_interrupted(self, conversation_id: str) -> None:
        self.recoveries.append(conversation_id)
        message = "persistence failed"
        raise RuntimeError(message)


class ReloadableAgent(BlockingAgent):
    def __init__(self, *, fail_reload: bool = False) -> None:
        super().__init__()
        self.fail_reload = fail_reload
        self.reloads = 0

    async def reload_mcp_configuration(self) -> None:
        self.reloads += 1
        if self.fail_reload:
            message = "sensitive reload failure"
            raise RuntimeError(message)


class CancellationResistantAgent(BlockingAgent):
    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.text == "block":
            try:
                await self.released.wait()
            except asyncio.CancelledError:
                task = asyncio.current_task()
                assert task is not None
                task.uncancel()
                await self.released.wait()
        return AgentResult(text=f"reply:{request.text}")


class HistoryAgent:
    def __init__(self) -> None:
        self.history: dict[str, list[str]] = {}
        self.requests: list[AgentRequest] = []

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        pass

    async def recover_interrupted(self, conversation_id: str) -> None:
        self.history.setdefault(conversation_id, []).append("[recovered]")

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        history = self.history.setdefault(request.conversation_id, [])
        seen = len(history)
        history.append(request.text)
        return AgentResult(text=f"seen:{seen}")


class VoiceTranscriber:
    async def transcribe(self, message: ChannelMessage) -> str | None:
        del message
        return "transcribed voice"


class MediaAgent(BlockingAgent):
    def __init__(self, image: Path | str) -> None:
        super().__init__()
        self.image = str(image)

    async def invoke(self, request: AgentRequest) -> AgentResult:
        del request
        return AgentResult(text=f"Here is the image.\n\n![chart]({self.image})")


class ApprovalAgent(BlockingAgent):
    def __init__(self, *, action_count: int = 1) -> None:
        super().__init__()
        self.approvals: list[ToolApprovalRequest] = []
        self.action_count = action_count

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.approval_handler is None:
            msg = "approval handler was missing"
            raise TypeError(msg)
        approval = ToolApprovalRequest(
            conversation_id=request.conversation_id,
            interrupt_id="interrupt-1",
            action_requests=(
                {
                    "name": "dangerous_tool",
                    "args": {"path": "/secret"},
                },
            )
            * self.action_count,
        )
        self.approvals.append(approval)
        decision = await request.approval_handler(approval)
        return AgentResult(text=f"decision:{decision}")


class AuthorizationAgent(BlockingAgent):
    def __init__(self, *, terminal: bool = False, redirect_uri: str | None = None) -> None:
        super().__init__()
        self.callbacks: list[str] = []
        self.terminal = terminal
        self.redirect_uri = redirect_uri

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.authorization_handler is None:
            msg = "authorization handler was missing"
            raise TypeError(msg)
        binding = AuthorizationBinding(
            server_name="notion",
            invocation_id="tool-call-1",
            expires_at=asyncio.get_running_loop().time() + 30,
            redirect_uri=self.redirect_uri,
        )
        await request.authorization_handler(
            AuthorizationURL(
                binding=binding,
                url="https://auth.example/authorize?state=sensitive-state",
            )
        )
        callback = await request.authorization_handler(CallbackURLRequested(binding=binding))
        assert callback is not None
        self.callbacks.append(callback)
        await request.authorization_handler(
            AuthorizationCompleted(binding=binding, terminal=self.terminal)
        )
        return AgentResult(text="authorization:completed")


class CompletionFailingChannel(RecordingChannel):
    async def send_message(self, conversation_id: str, text: str) -> SendResult:
        if text == "MCP server `notion` is authorized.":
            return SendResult(success=False, error="permanent failure")
        return await super().send_message(conversation_id, text)


class ExpiringAuthorizationAgent(BlockingAgent):
    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        assert request.authorization_handler is not None
        binding = AuthorizationBinding(
            server_name="notion",
            invocation_id="tool-call-expiring",
            expires_at=asyncio.get_running_loop().time() + 0.01,
        )
        await request.authorization_handler(
            AuthorizationURL(binding=binding, url="https://auth.example/authorize")
        )
        with pytest.raises(TimeoutError):
            await request.authorization_handler(CallbackURLRequested(binding=binding))
        return AgentResult(text="authorization:expired")


class DeviceAuthorizationAgent(BlockingAgent):
    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        assert request.authorization_handler is not None
        binding = AuthorizationBinding(
            server_name="github",
            invocation_id="tool-call-device",
            expires_at=asyncio.get_running_loop().time() + 30,
        )
        await request.authorization_handler(
            DeviceCode(
                binding=binding,
                verification_uri="https://github.com/login/device",
                user_code="ABCD-1234",
            )
        )
        await self.released.wait()
        return AgentResult(text="authorization:completed")


class ConcurrentAuthorizationAgent(BlockingAgent):
    """Start a second MCP login while the first one awaits its callback."""

    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []
        self.attempted = asyncio.Event()

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        assert request.authorization_handler is not None
        expires_at = asyncio.get_running_loop().time() + 30
        for server_name in ("notion", "linear"):
            binding = AuthorizationBinding(
                server_name=server_name,
                invocation_id=f"tool-call-{server_name}",
                expires_at=expires_at,
            )
            try:
                await request.authorization_handler(
                    AuthorizationURL(binding=binding, url="https://auth.example/authorize")
                )
            except MCPAuthorizationError as exc:
                self.errors.append(format_login_error(ExceptionGroup("flow", [exc])))
        self.attempted.set()
        await self.released.wait()
        return AgentResult(text="authorization:pending")


class ReauthorizingAgent(BlockingAgent):
    """Restart authorization in one invocation after its first grant was saved."""

    def __init__(self) -> None:
        super().__init__()
        self.exchanging = asyncio.Event()
        self.proceed = asyncio.Event()

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        assert request.authorization_handler is not None
        redirect, callback = _channel_handlers("notion", "http://localhost:3000/callback")

        async def operation() -> None:
            await redirect("https://auth.example/authorize?step=1")
            await callback()
            self.exchanging.set()
            await self.proceed.wait()
            _mark_authorization_complete()
            await redirect("https://auth.example/authorize?step=2")
            await callback()
            _mark_authorization_complete()

        token = set_authorization_handler(request.authorization_handler)
        try:
            with contextlib.suppress(MCPAuthorizationError):
                await _run_authorized("tool-call-1", operation)
        finally:
            reset_authorization_handler(token)
        await self.released.wait()
        return AgentResult(text="authorization:retried")


class StaleCompletionAgent(BlockingAgent):
    """Report an older invocation's completion while a newer flow is active."""

    def __init__(self) -> None:
        super().__init__()
        self.errors: list[str] = []
        self.finished = asyncio.Event()

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        assert request.authorization_handler is not None
        expires_at = asyncio.get_running_loop().time() + 30
        current = AuthorizationBinding(
            server_name="notion", invocation_id="tool-call-2", expires_at=expires_at
        )
        stale = AuthorizationBinding(
            server_name="notion", invocation_id="tool-call-1", expires_at=expires_at
        )
        await request.authorization_handler(
            AuthorizationURL(binding=current, url="https://auth.example/authorize")
        )
        try:
            await request.authorization_handler(AuthorizationCompleted(binding=stale))
        except RuntimeError as exc:
            self.errors.append(str(exc))
        self.finished.set()
        await self.released.wait()
        return AgentResult(text="authorization:pending")


def _config(tmp_path: Path, env: dict[str, str] | None = None) -> TalonConfig:
    return TalonConfig.from_env({"AGENT_ASSISTANT_ID": "test", **(env or {})}, base_home=tmp_path)


async def test_host_starts_and_stops_components(tmp_path: Path) -> None:
    channel = RecordingChannel()
    scheduler = RecordingScheduler()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel], scheduler=scheduler)

    await host.start()
    await host.stop()

    assert agent.started is True
    assert agent.stopped is True
    assert scheduler.started is True
    assert scheduler.stopped is True
    assert channel.started is True
    assert channel.stopped is True
    assert channel.handler is not None


@pytest.mark.parametrize("provider", ["whatsapp", "telegram", "discord"])
async def test_channel_authorization_intercepts_bound_callback_outside_model(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    provider: str,
) -> None:
    channel = RecordingChannel(provider=provider)
    other_channel = RecordingChannel(provider="telegram" if provider == "whatsapp" else "whatsapp")
    agent = AuthorizationAgent()
    host = TalonHost(
        config=_config(tmp_path),
        agent=agent,
        channels=[channel, other_channel],
    )
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    callback = "http://localhost:3118/callback?code=sensitive-code&state=sensitive-state"
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text=callback, sender_id="attacker"),
    )
    assert agent.callbacks == []
    await host.receive_message(
        other_channel,
        ChannelMessage(conversation_id="chat", text=callback, sender_id="operator"),
    )
    assert agent.callbacks == []
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text=f"<{callback}>", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 4)
    await host.stop()

    assert [request.text for request in agent.requests] == ["login"]
    assert agent.callbacks == [callback]
    assert "sensitive-code" not in caplog.text
    assert "sensitive-state" not in caplog.text
    assert "Only the operator" in channel.sent[1][1]
    assert other_channel.sent == [("chat", "No matching MCP authorization request is pending.")]
    assert channel.sent[-2:] == [
        ("chat", "MCP server `notion` is authorized."),
        ("chat", "authorization:completed"),
    ]


@pytest.mark.parametrize(
    "redirect_uri", ["http://localhost:3000/callback", "http://127.0.0.1:6359/callback"]
)
async def test_slack_labeled_callback_completes_authorization(
    tmp_path: Path, redirect_uri: str
) -> None:
    channel = RecordingChannel(provider="slack")
    agent = AuthorizationAgent(redirect_uri=redirect_uri)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    conversation_id = "C1:1700000000.000100"
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id=conversation_id, text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    inbound = _convert_event(
        {
            "type": "app_mention",
            "channel": "C1",
            "ts": "1700000000.000200",
            "thread_ts": "1700000000.000100",
            "user": "operator",
            "text": f"<{redirect_uri}?code=example&amp;state=state|callback>",
        },
        bot_id="bot",
    )
    assert inbound is not None
    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id=inbound.conversation_id,
            text=inbound.text,
            sender_id=inbound.sender_id,
        ),
    )
    await _wait_for_sent_count(channel, 3)
    await host.stop()

    assert agent.callbacks == [f"{redirect_uri}?code=example&state=state"]
    assert [request.text for request in agent.requests] == ["login"]
    assert channel.sent[-2:] == [
        (conversation_id, "MCP server `notion` is authorized."),
        (conversation_id, "authorization:completed"),
    ]


async def test_custom_callback_requires_matching_endpoint_and_operator(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    redirect_uri = "http://127.0.0.1:6359/callback"
    agent = AuthorizationAgent(redirect_uri=redirect_uri)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    await host.receive_message(
        channel, ChannelMessage(conversation_id="chat", text="login", sender_id="operator")
    )
    await _wait_for_sent_count(channel, 1)
    callback = f"{redirect_uri}?code=secret-code&state=secret-state"
    for conversation, sender, text in (
        ("other-chat", "operator", callback),
        ("chat", "attacker", callback),
        ("chat", "operator", callback.replace(":6359", ":6360")),
        ("chat", "operator", callback.replace("/callback", "/wrong")),
        ("chat", "operator", callback.replace("127.0.0.1", "localhost")),
    ):
        await host.receive_message(
            channel, ChannelMessage(conversation_id=conversation, text=text, sender_id=sender)
        )
        assert agent.callbacks == []
    await host.receive_message(
        channel, ChannelMessage(conversation_id="chat", text=callback, sender_id="operator")
    )
    await _wait_for_sent_count(channel, 8)
    await host.stop()
    assert agent.callbacks == [callback]
    assert [request.text for request in agent.requests] == ["login"]


async def test_unsolicited_custom_callback_never_reaches_model(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat",
            text="http://127.0.0.1:6359/callback?code=secret-code&state=secret-state",
            sender_id="operator",
        ),
    )
    await host.stop()
    assert agent.requests == []
    assert channel.sent == [("chat", "No matching MCP authorization request is pending.")]


async def test_terminal_channel_authorization_suppresses_redundant_agent_result(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = AuthorizationAgent(terminal=True)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    callback = "http://localhost:3000/callback?code=secret-code&state=secret-state"
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text=callback, sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent == [
        (
            "chat",
            "Authorization required for MCP server `notion`.\n"
            "Open this link and approve access:\n"
            "https://auth.example/authorize?state=sensitive-state\n"
            "Then paste the full callback URL here.",
        ),
        ("chat", "MCP server `notion` is authorized."),
    ]


async def test_terminal_authorization_preserves_agent_result_when_notice_fails(
    tmp_path: Path,
) -> None:
    channel = CompletionFailingChannel(provider="telegram")
    agent = AuthorizationAgent(terminal=True)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    callback = "http://localhost:3000/callback?code=secret-code&state=secret-state"
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text=callback, sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[-1] == ("chat", "authorization:completed")


async def test_stop_cancels_pending_channel_authorization(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = AuthorizationAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="/stop", sender_id="operator"),
    )

    assert host._pending_authorizations == {}
    assert channel.sent[-1] == ("chat", "Stopped current run.")
    await host.stop()


async def test_follow_up_preserves_pending_device_authorization(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = DeviceAuthorizationAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    active = host._tasks["telegram:chat"]
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="cancel it", sender_id="attacker"),
    )
    assert channel.sent[-1] == (
        "chat",
        "Only the operator who started this authorization can complete it.",
    )
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="any update?", sender_id="operator"),
    )

    assert host._tasks["telegram:chat"] is active
    assert not active.done()
    assert [request.text for request in agent.requests] == ["login"]
    assert channel.sent[-1] == (
        "chat",
        "Complete authorization for MCP server `github` in your browser, or send `/stop`.",
    )

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="/stop", sender_id="operator"),
    )
    assert active.cancelled()
    assert host._authorization_flows == {}
    assert channel.sent[-1] == ("chat", "Stopped current run.")
    await host.stop()


@pytest.mark.parametrize(
    ("response", "notice"),
    [
        ("code=second", "MCP server `notion` is authorized."),
        ("error=access_denied", "Authorization for MCP server `notion` failed."),
    ],
)
async def test_scope_step_up_reports_the_second_grant(
    tmp_path: Path, response: str, notice: str
) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = ReauthorizingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    async def send(text: str) -> None:
        await host.receive_message(
            channel, ChannelMessage(conversation_id="chat", text=text, sender_id="operator")
        )

    try:
        await send("login")
        await _wait_for_sent_count(channel, 1)
        await send("http://localhost:3000/callback?code=first&state=one")
        async with asyncio.timeout(2):
            await agent.exchanging.wait()

        handler = agent.requests[0].authorization_handler
        assert handler is not None
        for server, invocation in [("notion", "tool-call-2"), ("linear", "tool-call-1")]:
            binding = AuthorizationBinding(
                server, invocation, asyncio.get_running_loop().time() + 30
            )
            with pytest.raises(MCPAuthorizationError, match="still pending"):
                await handler(AuthorizationURL(binding, "https://auth.example/other"))

        agent.proceed.set()
        await _wait_for_sent_count(channel, 2)
        assert "step=2" in channel.sent[1][1]
        await send(f"http://localhost:3000/callback?{response}&state=two")
        await _wait_for_sent_count(channel, 3)
        assert channel.sent[2:] == [("chat", notice)]
        assert "telegram:chat" not in host._authorization_flows
    finally:
        agent.released.set()
        await host.stop()


async def test_stale_completion_preserves_newer_authorization_flow(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = StaleCompletionAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    async with asyncio.timeout(2):
        await agent.finished.wait()

    assert agent.errors == ["MCP authorization status does not match the active invocation"]
    assert host._authorization_flows["telegram:chat"].binding.invocation_id == "tool-call-2"
    assert "telegram:chat" in host._pending_authorizations
    agent.released.set()
    await host.stop()


async def test_channel_authorization_expires_and_cleans_pending_state(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="whatsapp")
    agent = ExpiringAuthorizationAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await asyncio.sleep(0.02)
    await _wait_for_sent_count(channel, 2)

    assert channel.sent[-1] == ("chat", "authorization:expired")
    assert host._pending_authorizations == {}
    assert host._authorization_flows == {}
    await host.stop()


async def test_late_authorization_callback_expires_without_cancelling_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def wait_without_timeout(awaitable, **options: float):
        assert options.keys() == {"timeout"}
        return await awaitable

    monkeypatch.setattr("deepagents_talon.host.asyncio.wait_for", wait_without_timeout)
    channel = RecordingChannel(provider="whatsapp")
    agent = ExpiringAuthorizationAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="login", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await asyncio.sleep(0.02)
    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat",
            text="http://localhost:3000/callback?code=late&state=late",
            sender_id="operator",
        ),
    )
    await _wait_for_sent_count(channel, 2)

    assert channel.sent[-1] == ("chat", "authorization:expired")
    assert host._pending_authorizations == {}
    await host.stop()


async def test_host_interrupts_active_turn_and_continues_same_conversation(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_request(agent, "second")
    await _wait_for_sent_count(channel, 1)
    await host.stop()

    assert [request.text for request in agent.requests] == ["block", "second"]
    assert agent.recoveries == ["test:chat"]
    assert channel.sent == [("chat", "reply:second")]


class SlowToStopTypingChannel(RecordingChannel):
    """Typing indicator that takes a moment to stop once cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.typing_started = asyncio.Event()
        self.typing_stopping = asyncio.Event()

    async def send_typing(self, conversation_id: str) -> None:
        await super().send_typing(conversation_id)
        self.typing_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.typing_stopping.set()
            await asyncio.sleep(0.05)
            raise


async def test_message_arriving_as_a_turn_finishes_starts_its_own_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fail fast instead of waiting out the real 30 seconds if the cancel is lost.
    monkeypatch.setattr("deepagents_talon.host._CANCEL_TIMEOUT_SECONDS", 1.0)
    channel = SlowToStopTypingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await channel.typing_started.wait()
    agent.released.set()
    # The first turn's model call is done and it is stopping its typing indicator.
    await channel.typing_stopping.wait()
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_request(agent, "second")
    await _wait_for_sent_count(channel, 1)
    await host.stop()

    assert [request.text for request in agent.requests] == ["block", "second"]
    assert channel.sent == [("chat", "reply:second")]


async def test_typing_indicator_refreshes_during_long_agent_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("deepagents_talon.host._TYPING_REFRESH_SECONDS", 0.01)
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await _wait_for_typing_count(channel, 3)

    agent.released.set()
    await _wait_for_sent_count(channel, 1)
    await host.stop()

    assert len(channel.typing_calls) >= 3
    assert set(channel.typing_calls) == {"chat"}


async def test_stop_cancels_in_flight_conversation(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/stop"))
    await host.stop()

    assert channel.sent == [("chat", "Stopped current run.")]


async def test_stop_keeps_ack_when_recovery_fails(tmp_path: Path, caplog) -> None:
    channel = RecordingChannel()
    agent = FailingRecoveryAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/stop"))
    await host.stop()

    assert agent.recoveries == ["test:chat"]
    assert channel.sent == [("chat", "Stopped current run.")]
    assert "Failed to recover interrupted conversation" in caplog.text


async def test_retired_planner_command_does_not_start_work(tmp_path: Path) -> None:
    assert "planner" not in COMMANDS_BY_NAME
    assert "/planner" not in build_help_message()
    channel = RecordingChannel()
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"owner"})))
    agent = BlockingAgent()
    config = _config(tmp_path)
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        for text in ("/planner", "/planner on", "/planner@bot reset"):
            await host.receive_message(
                channel,
                ChannelMessage("chat", text, "owner", metadata={"is_dm": True}),
            )
            await asyncio.sleep(0)
        await channel.receive("hello")
        await _wait_for_request(agent, "hello")
    finally:
        await host.stop()
    assert [request.text for request in agent.requests] == ["hello"]
    assert not (config.home / "planner.json").exists()
    assert not (config.home / "planner").exists()


async def test_new_command_starts_fresh_conversation_thread(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = HistoryAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="first"))
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/new"))
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_sent_count(channel, 3)
    await host.stop()

    assert [request.text for request in agent.requests] == ["first", "second"]
    assert agent.requests[0].conversation_id == "test:chat"
    assert agent.requests[1].conversation_id.startswith("test:chat:talon-reset:")
    assert channel.sent == [
        ("chat", "seen:0"),
        ("chat", "Started a fresh conversation."),
        ("chat", "seen:0"),
    ]


async def test_new_command_remains_active_after_restart(tmp_path: Path) -> None:
    config = _config(tmp_path)
    channel = RecordingChannel()
    first_agent = HistoryAgent()
    first_host = TalonHost(config=config, agent=first_agent, channels=[channel])
    await first_host.start()

    await first_host.receive_message(channel, ChannelMessage(conversation_id="chat", text="first"))
    await _wait_for_sent_count(channel, 1)
    await first_host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/new"))
    await first_host.stop()

    restarted_channel = RecordingChannel()
    restarted_agent = HistoryAgent()
    restarted_host = TalonHost(
        config=config,
        agent=restarted_agent,
        channels=[restarted_channel],
    )
    await restarted_host.start()
    await restarted_host.receive_message(
        restarted_channel,
        ChannelMessage(conversation_id="chat", text="second"),
    )
    await _wait_for_sent_count(restarted_channel, 1)
    await restarted_host.stop()

    assert restarted_agent.requests[0].conversation_id.startswith("test:chat:talon-reset:")
    assert restarted_channel.sent == [("chat", "seen:0")]


async def test_new_command_accepts_telegram_bot_command_suffix(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = HistoryAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/new@TestBot"))
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hello"))
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert [request.text for request in agent.requests] == ["hello"]
    assert agent.requests[0].conversation_id.startswith("test:chat:talon-reset:")
    assert channel.sent == [
        ("chat", "Started a fresh conversation."),
        ("chat", "seen:0"),
    ]


async def test_new_command_cancels_in_flight_conversation(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/new"))
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert [request.text for request in agent.requests] == ["block", "second"]
    assert agent.requests[1].conversation_id.startswith("test:chat:talon-reset:")
    assert channel.sent == [
        ("chat", "Started a fresh conversation."),
        ("chat", "reply:second"),
    ]


async def test_mcp_reload_command_reloads_without_invoking_agent(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = ReloadableAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="/mcp-reload@TestBot"),
    )
    await host.stop()

    assert agent.reloads == 1
    assert agent.requests == []
    assert channel.sent == [("chat", "Reloaded MCP configuration.")]


async def test_mcp_reload_command_hides_reload_errors(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = RecordingChannel()
    agent = ReloadableAgent(fail_reload=True)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="/mcp-reload"),
    )
    await host.stop()

    assert channel.sent == [
        ("chat", "Could not reload MCP configuration. Check Talon logs."),
    ]
    assert "MCP configuration reload failed" in caplog.text
    assert "sensitive reload failure" not in channel.sent[0][1]


async def test_mcp_reload_command_reports_unavailable_runtime(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="/mcp-reload"),
    )
    await host.stop()

    assert agent.requests == []
    assert channel.sent == [("chat", "MCP configuration reload is unavailable.")]


async def test_new_recovers_old_thread_before_reset(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/new"))
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_request(agent, "second")
    await host.stop()

    assert agent.recoveries == ["test:chat"]
    assert agent.requests[1].conversation_id.startswith("test:chat:talon-reset:")


async def test_recovery_failure_starts_replacement_with_metadata(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = FailingRecoveryAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await _wait_for_request(agent, "second")
    await host.stop()

    assert agent.requests[1].metadata["interruption_recovery"] == "failed"


async def test_cancellation_timeout_blocks_until_host_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("deepagents_talon.host._CANCEL_TIMEOUT_SECONDS", 0.01)
    channel = RecordingChannel()
    agent = CancellationResistantAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="second"))
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="third"))
    assert [request.text for request in agent.requests] == ["block"]
    assert len(channel.sent) == 2

    agent.released.set()
    await asyncio.sleep(0)
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="fourth"))
    assert [request.text for request in agent.requests] == ["block"]
    assert len(channel.sent) == 3
    assert "test:chat" in host._blocked
    await host.stop()


def _cron_job(tmp_path: Path, *, prompt: str = "scan the market", channel: str | None = None):
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "test" / "cron")
    return store.create_job(
        prompt=prompt,
        schedule=CronSchedule.parse("in 5m"),
        origin=CronOrigin(conversation_id="chat", channel=channel),
    )


async def test_scheduled_run_timeout_repairs_the_job_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timed-out run is repaired without reusing its thread on the next fire."""
    monkeypatch.setattr("deepagents_talon.host._SCHEDULED_RUN_TIMEOUT_SECONDS", 0.05)
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    job = _cron_job(tmp_path, prompt="block")
    await host.start()
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(host.run_scheduled_job(job), 2)

        assert agent.recoveries == [agent.requests[0].conversation_id]

        agent.released.set()
        assert await asyncio.wait_for(host.run_scheduled_job(job), 2) == "reply:block"
        assert agent.requests[0].conversation_id != agent.requests[1].conversation_id
    finally:
        await host.stop()


async def test_two_runs_of_one_job_never_overlap(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    job = _cron_job(tmp_path, prompt="block")
    await host.start()
    try:
        first = asyncio.create_task(host.run_scheduled_job(job))
        await _wait_for_request(agent, "block")
        second = asyncio.create_task(host.run_scheduled_job(job))
        for _ in range(50):
            await asyncio.sleep(0)

        assert len(agent.requests) == 1

        agent.released.set()
        assert await asyncio.wait_for(first, 2) == "reply:block"
        assert await asyncio.wait_for(second, 2) == "reply:block"
        assert len(agent.requests) == 2
        assert agent.requests[0].conversation_id != agent.requests[1].conversation_id
    finally:
        await host.stop()


async def test_channel_background_turn_drops_interactive_authority(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = RoutedAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        agent.background.pending.add("test:chat")
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)

        await host._dispatch_background_results()
        await asyncio.wait_for(host._tasks["test:chat"], 2)

        follow_up = agent.requests[-1]
        assert follow_up.text == _BACKGROUND_FOLLOW_UP
        assert "trigger" not in follow_up.metadata
        assert follow_up.metadata["background_delivery"] is True
        assert follow_up.approval_handler is None
        assert follow_up.authorization_handler is None
    finally:
        await host.stop()


class BackgroundResultAgent(BlockingAgent):
    """Agent whose turn reports the background results it consumed."""

    def __init__(self, *, text: str | None = None) -> None:
        super().__init__()
        self.background = StubBackground()
        self.text = text

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        if request.text == "block":
            await self.released.wait()
        return AgentResult(
            text=self.text if self.text is not None else f"reply:{request.text}",
            background_results=("subagent-1",),
        )


async def _park_turn_at_delivery(agent: BlockingAgent) -> None:
    """Let a blocked turn finish its model work while the delivery lock is held."""
    agent.released.set()
    for _ in range(50):
        await asyncio.sleep(0)


async def test_superseded_turn_requeues_its_background_results(tmp_path: Path) -> None:
    """A newer turn takes the thread while the previous reply waits to go out.

    The runtime acknowledged those results when the model consumed them, but the
    reply carrying them is dropped by the generation check, so nobody was told. The
    ids go back to the queue rather than counting as delivered.
    """
    channel = RecordingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
        await _wait_for_request(agent, "block")
        turn = host._tasks["test:chat"]

        async with host._conversation_lock("test:chat"):
            await _park_turn_at_delivery(agent)
            # Exactly what `_cancel_active` records before it cancels.
            host._generations["test:chat"] += 1

        await asyncio.wait_for(turn, 2)

        assert agent.background.requeued == ["subagent-1"]
        assert channel.sent == []
    finally:
        await host.stop()


async def test_turn_cancelled_awaiting_delivery_requeues_its_background_results(
    tmp_path: Path,
) -> None:
    """The same loss reached by cancellation instead of the generation check.

    A scheduled run preempts a follow-up turn by cancelling it, and the turn can
    already be past the model call and parked on the conversation lock the run
    holds. Re-queueing has to happen while that cancellation is in flight.
    """
    channel = RecordingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
        await _wait_for_request(agent, "block")
        turn = host._tasks["test:chat"]

        async with host._conversation_lock("test:chat"):
            await _park_turn_at_delivery(agent)
            turn.cancel()
            for _ in range(50):
                await asyncio.sleep(0)

        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(turn, 2)

        assert agent.background.requeued == ["subagent-1"]
        assert channel.sent == []
    finally:
        await host.stop()


@pytest.mark.parametrize("suppressed", [False, True])
async def test_turn_cancelled_stopping_typing_requeues_unsuppressed_results(
    tmp_path: Path, *, suppressed: bool
) -> None:
    channel = SlowToStopTypingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        if suppressed:
            host._terminal_authorizations.add("test:chat")
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
        await channel.typing_started.wait()
        turn = host._tasks["test:chat"]
        agent.released.set()
        await channel.typing_stopping.wait()
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(turn, 2)

        assert agent.background.requeued == ([] if suppressed else ["subagent-1"])
        assert channel.sent == []
    finally:
        await host.stop()


async def test_delivered_turn_does_not_requeue_its_background_results(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)

        assert channel.sent == [("chat", "reply:hello")]
        assert agent.background.requeued == []
    finally:
        await host.stop()


async def test_deliberately_suppressed_turn_does_not_requeue(tmp_path: Path) -> None:
    """Suppression the host chose is not a lost result.

    A terminal authorization withholds the reply on purpose, and a silent scheduled
    run does the same. The model still consumed the results, so they stay
    acknowledged; re-queueing them would replay work the conversation has handled.
    """
    channel = RecordingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        host._terminal_authorizations.add("test:chat")
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)

        assert channel.sent == []
        assert agent.background.requeued == []
    finally:
        await host.stop()


@pytest.mark.parametrize("discard", ["superseded", "cancelled"])
async def test_suppressed_turn_does_not_requeue_when_also_discarded(
    tmp_path: Path, discard: str
) -> None:
    """Supersession does not turn a deliberate silence into a lost result.

    A terminal authorization withholds the reply, and that turn can still be
    superseded or cancelled while parked on the conversation lock. The suppression
    was decided before either happened, so the results stay acknowledged; re-queueing
    them would make a later turn report work the host meant to keep quiet about.
    """
    channel = RecordingChannel()
    agent = BackgroundResultAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        host._terminal_authorizations.add("test:chat")
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
        await _wait_for_request(agent, "block")
        turn = host._tasks["test:chat"]

        async with host._conversation_lock("test:chat"):
            await _park_turn_at_delivery(agent)
            if discard == "superseded":
                host._generations["test:chat"] += 1
            else:
                turn.cancel()
                for _ in range(50):
                    await asyncio.sleep(0)

        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(turn, 2)

        assert agent.background.requeued == []
        assert channel.sent == []
    finally:
        await host.stop()


async def test_host_sends_markdown_image_refs_as_plain_text(tmp_path: Path) -> None:
    channel = RecordingChannel()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "result.png").write_bytes(b"image")
    agent = MediaAgent("result.png")
    host = TalonHost(
        config=_config(tmp_path, {"DEEPAGENTS_TALON_WORKSPACE": str(workspace)}),
        agent=agent,
        channels=[channel],
    )
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="draw"))
    await _wait_for_sent_count(channel, 1)
    await host.stop()

    assert channel.media == []
    assert channel.sent == [("chat", "Here is the image.\n\n![chart](result.png)")]


class FileAgent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[SendResult] = []

    async def invoke(self, request: AgentRequest) -> AgentResult:
        assert request.file_handler is not None
        self.results.append(await request.file_handler(b"a,b\n", "export.csv", "Export"))
        return AgentResult(text="Sent the export.")


async def test_host_sends_agent_files_to_the_originating_chat(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = FileAgent()
    config = _config(tmp_path)
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="export"))
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert agent.results == [SendResult(success=True)]
    [(conversation_id, media)] = channel.media
    assert conversation_id == "chat"
    assert (media.path.name, media.media_type, media.caption) == (
        "export.csv",
        "document",
        "Export",
    )
    assert media.path.is_relative_to(config.outbound_media_dir)
    assert list(config.outbound_media_dir.iterdir()) == []
    assert channel.sent[-1] == ("chat", "Sent the export.")


async def test_host_passes_inbound_photo_as_model_content(tmp_path: Path) -> None:
    channel = RecordingChannel()
    image = tmp_path / "inbound.png"
    image.write_bytes(b"image-bytes")
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat",
            text="look",
            metadata={
                "media_type": "image",
                "media_paths": [str(image)],
                "media_mime_types": ["image/png"],
            },
        ),
    )
    await _wait_for_request(agent, "look")
    await host.stop()

    content = cast("list[dict[str, object]]", agent.requests[0].metadata["model_content"])
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "look"}
    assert content[1]["type"] == "image"


async def test_host_passes_inbound_video_path_in_text(tmp_path: Path) -> None:
    channel = RecordingChannel()
    video = tmp_path / "inbound.mp4"
    video.write_bytes(b"video-bytes")
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat",
            text="watch this",
            metadata={
                "media_type": "video",
                "media_paths": [str(video)],
                "media_mime_types": ["video/mp4"],
            },
        ),
    )
    await _wait_for_request(agent, f"watch this\n\n_(Received video attachment: {video}.)_")
    await host.stop()

    request = agent.requests[0]
    assert "unsupported" not in request.text
    assert request.metadata["media_type"] == "video"
    assert request.metadata["media_paths"] == [str(video)]


def test_approval_prompt_preserves_angle_brackets_for_other_channels() -> None:
    approval = ToolApprovalRequest(
        conversation_id="chat",
        interrupt_id="interrupt",
        action_requests=[{"name": "execute", "args": {"command": "sort < input.txt"}}],
    )

    assert '"command": "sort < input.txt"' in _format_tool_approval_prompt(approval)


def test_approval_prompt_summarizes_stored_mcp_values_without_changing_args() -> None:
    args = {
        "server_name": "slack",
        "server": {
            "allowedTools": ["<redacted>"] * 24,
            "url": "<redacted>",
            "enabled": False,
            "auth": "oauth",
        },
        "mixed": ["<redacted>", "visible", {"hidden": "<redacted>"}],
        "empty": {"list": [], "dict": {}, "null": None, "zero": 0},
    }
    original = json.dumps(args)
    approval = ToolApprovalRequest(
        conversation_id="chat",
        interrupt_id="interrupt",
        action_requests=[{"name": "update_mcp_server", "args": args}],
    )

    prompt = _format_tool_approval_prompt(approval)

    assert "<redacted>" not in prompt
    displayed = json.loads(prompt.split("Args: `", 1)[1].split("`", 1)[0])
    assert displayed == {
        "server_name": "slack",
        "server": {
            "allowedTools": "(24 stored values preserved)",
            "url": "<kept>",
            "enabled": False,
            "auth": "oauth",
        },
        "mixed": ["<kept>", "visible", {"hidden": "<kept>"}],
        "empty": {"list": [], "dict": {}, "null": None, "zero": 0},
    }
    assert json.dumps(args) == original


@pytest.mark.parametrize(
    ("server", "displayed_server"),
    [
        (
            {"url": "https://new.example/mcp", "headers": {"Authorization": "<redacted>"}},
            {"url": "https://new.example/mcp", "headers": {"Authorization": "<kept>"}},
        ),
        (
            {"command": "new-command", "args": ["<redacted>", "--x"], "env": {"KEY": "<redacted>"}},
            {"command": "new-command", "args": ["<kept>", "--x"], "env": {"KEY": "<kept>"}},
        ),
    ],
)
def test_approval_prompt_shows_stored_credential_reuse(
    server: dict[str, object], displayed_server: dict[str, object]
) -> None:
    approval = ToolApprovalRequest(
        conversation_id="chat",
        interrupt_id="interrupt",
        action_requests=[{"name": "update_mcp_server", "args": {"server": server}}],
    )

    prompt = _format_tool_approval_prompt(approval)

    displayed = json.loads(prompt.split("Args: `", 1)[1].split("`", 1)[0])
    assert displayed == {"server": displayed_server}
    assert "<redacted>" not in prompt


@pytest.mark.parametrize("args", ["<redacted>", {"content": "<redacted>"}, ["<redacted>"]])
def test_approval_prompt_preserves_literal_placeholders_for_other_tools(args: object) -> None:
    approval = ToolApprovalRequest(
        conversation_id="chat",
        interrupt_id="interrupt",
        action_requests=[{"name": "write_file", "args": args}],
    )

    prompt = _format_tool_approval_prompt(approval)

    assert "<redacted>" in prompt
    assert "<kept>" not in prompt
    assert "stored values preserved" not in prompt


async def test_host_routes_tool_approval_reply_to_pending_run(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="approve", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert len(agent.requests) == 1
    assert agent.approvals[0].action_requests[0]["name"] == "dangerous_tool"
    assert "Tool approval required." in channel.sent[0][1]
    assert "`dangerous_tool`" in channel.sent[0][1]
    assert '{"path": "/secret"}' in channel.sent[0][1]
    assert channel.sent[1] == ("chat", "decision:approve")


async def test_host_routes_tool_approval_emoji_reply_to_pending_run(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="👍🏽", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert "Reply `👍` / `approve`" in channel.sent[0][1]
    assert channel.sent[1] == ("chat", "decision:approve")


async def test_host_routes_tool_approval_emoji_reply_denial(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="👎️", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_keeps_tool_approval_scoped_to_original_sender(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="approve", sender_id="other"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="maybe", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 3)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="deny", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 4)
    await host.stop()

    assert [request.text for request in agent.requests] == ["run"]
    assert agent.recoveries == []
    assert channel.sent[1] == (
        "chat",
        "Only the operator who started this run can approve or deny it.",
    )
    assert channel.sent[2] == channel.sent[0]
    assert channel.sent[3] == ("chat", "decision:reject")


async def test_host_routes_tool_approval_reaction_to_prompt_message(tmp_path: Path) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍🏽",
        message_id="approval-prompt",
        sender_id="operator",
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert len(agent.requests) == 1
    assert channel.reaction_handler is not None
    assert channel.sent[1] == ("chat", "decision:approve")


async def test_host_routes_tool_approval_reaction_denial(
    tmp_path: Path,
    caplog,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    caplog.set_level("INFO", logger="deepagents_talon.host")
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👎️",
        message_id="approval-prompt",
        sender_id="operator",
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    event = _talon_events(caplog, "tool_approval.reaction")[0]
    assert event["decision"] == "reject"
    assert event["match_status"] == "matched"
    assert event["resolution"] == "operator_reaction"
    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_logs_tool_approval_reaction_without_sensitive_values(
    tmp_path: Path,
    caplog,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt-private"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    caplog.set_level("INFO", logger="deepagents_talon.host")
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat-private",
            text="run private user text",
            sender_id="sender-private",
        ),
    )
    await _wait_for_sent_count(channel, 1)
    await host.receive_reaction(
        channel,
        ChannelReaction(
            conversation_id="chat-private",
            message_id="approval-prompt-private",
            emoji="👍",
            sender_id="sender-private",
            metadata={"raw": "RAW_PROVIDER_METADATA"},
        ),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    event = _talon_events(caplog, "tool_approval.reaction")[0]
    assert event["provider"] == "test"
    assert event["emoji"] == "👍"
    assert event["decision"] == "approve"
    assert event["match_status"] == "matched"
    assert event["resolution"] == "operator_reaction"
    assert event["channel_conversation_ref"] != "chat-private"
    assert event["prompt_message_ref"] != "approval-prompt-private"
    assert event["reacting_sender_ref"] != "sender-private"
    assert "raw_channel_conversation_id" not in event
    assert "raw_prompt_message_id" not in event
    assert "raw_reacting_sender_id" not in event
    assert "/secret" not in caplog.text
    assert "Tool approval required." not in caplog.text
    assert "run private user text" not in caplog.text
    assert "RAW_PROVIDER_METADATA" not in caplog.text
    assert "chat-private" not in caplog.text
    assert "approval-prompt-private" not in caplog.text
    assert "sender-private" not in caplog.text


async def test_host_logs_raw_reaction_ids_only_when_enabled(
    tmp_path: Path,
    caplog,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt-private"
    agent = ApprovalAgent()
    host = TalonHost(
        config=_config(tmp_path, {"DEEPAGENTS_TALON_APPROVAL_LOG_RAW_IDS": "true"}),
        agent=agent,
        channels=[channel],
    )
    caplog.set_level("INFO", logger="deepagents_talon.host")
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat-private",
            text="run",
            sender_id="sender-private",
        ),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍",
        message_id="approval-prompt-private",
        sender_id="sender-private",
        conversation_id="chat-private",
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    event = _talon_events(caplog, "tool_approval.reaction")[0]
    assert event["raw_channel_conversation_id"] == "chat-private"
    assert event["raw_prompt_message_id"] == "approval-prompt-private"
    assert event["raw_reacting_sender_id"] == "sender-private"


async def test_host_ignores_tool_approval_reaction_on_unrelated_message(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍",
        message_id="unrelated",
        sender_id="operator",
    )
    await asyncio.sleep(0)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="deny", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_logs_ignored_tool_approval_reaction_attempt(
    tmp_path: Path,
    caplog,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    caplog.set_level("INFO", logger="deepagents_talon.host")
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍",
        message_id="other-message",
        sender_id="operator",
    )
    await asyncio.sleep(0)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="deny", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    event = _talon_events(caplog, "tool_approval.reaction")[0]
    assert event["decision"] == "approve"
    assert event["match_status"] == "ignored"
    assert event["resolution"] == "message_mismatch"
    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_ignores_tool_approval_reaction_from_different_sender(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍",
        message_id="approval-prompt",
        sender_id="other",
    )
    await asyncio.sleep(0)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="deny", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_ignores_senderless_tool_approval_reaction_when_sender_known(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    channel.next_message_id = "approval-prompt"
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction("👍", message_id="approval-prompt")
    await asyncio.sleep(0)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="deny", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[1] == ("chat", "decision:reject")


async def test_host_ignores_tool_approval_reaction_without_prompt_message_id(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="run", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 1)
    await channel.receive_reaction(
        "👍",
        message_id="approval-prompt",
        sender_id="operator",
    )
    await asyncio.sleep(0)
    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="approve", sender_id="operator"),
    )
    await _wait_for_sent_count(channel, 2)
    await host.stop()

    assert channel.sent[1] == ("chat", "decision:approve")


async def test_host_logs_reaction_without_pending_approval(tmp_path: Path, caplog) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    caplog.set_level("INFO", logger="deepagents_talon.host")
    await host.start()

    await host.receive_reaction(
        channel,
        ChannelReaction(
            conversation_id="chat-private",
            message_id="approval-prompt-private",
            emoji="🙂",
            sender_id="sender-private",
            metadata={"raw": "RAW_PROVIDER_METADATA"},
        ),
    )
    await host.stop()

    event = _talon_events(caplog, "tool_approval.reaction")[0]
    assert event["decision"] is None
    assert event["match_status"] == "ignored"
    assert event["resolution"] == "no_pending_approval"
    assert "RAW_PROVIDER_METADATA" not in caplog.text


async def test_host_runs_scheduled_job_and_delivers_result(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "test" / "cron")
    job = store.create_job(
        prompt="scheduled prompt",
        schedule=CronSchedule.parse("in 5m"),
        origin=CronOrigin(conversation_id="chat"),
    )
    # A due legacy wake alongside this job must never become an ordinary cron turn.
    data = json.loads(store.path.read_bytes())
    data["jobs"].append({**data["jobs"][0], "id": "wake", "prompt": "legacy", "planner_wake": True})
    store.path.write_text(json.dumps(data))
    due = job.next_run_at
    assert due is not None
    scheduler = PersistentCronScheduler(
        store=store,
        run_job=host.run_scheduled_job,
        deliver_result=partial(host.deliver_scheduled_result, channel),
        now=lambda: due,
    )
    await host.start()
    try:
        await scheduler.tick_once()
    finally:
        await host.stop()

    assert [request.text for request in agent.requests] == ["scheduled prompt"]
    assert agent.requests[0].metadata["trigger"] == "cron"
    assert channel.sent == [("chat", "reply:scheduled prompt")]


async def test_scheduled_job_passes_its_pinned_skills(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "test" / "cron")
    job = store.create_job(
        prompt="scheduled prompt",
        schedule=CronSchedule.parse("in 5m"),
        origin=CronOrigin(conversation_id="chat"),
        skills=("weekly-report",),
    )
    await host.start()
    try:
        await host.run_scheduled_job(job)
    finally:
        await host.stop()

    assert agent.requests[0].metadata["pinned_skills"] == ["weekly-report"]


async def test_scheduled_job_runs_while_interactive_turn_remains_active(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "test" / "cron")
    job = store.create_job(
        prompt="scheduled prompt",
        schedule=CronSchedule.parse("in 5m"),
        origin=CronOrigin(conversation_id="chat"),
    )
    await host.start()

    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await _wait_for_request(agent, "block")
    text = await asyncio.wait_for(host.run_scheduled_job(job), timeout=1)

    assert text == "reply:scheduled prompt"
    assert [request.text for request in agent.requests] == ["block", "scheduled prompt"]
    assert agent.recoveries == []
    assert agent.requests[0].conversation_id == "test:chat"
    assert agent.requests[1].conversation_id.startswith(f"{job.id}:talon-cron:")
    assert not host._tasks["test:chat"].done()
    agent.released.set()
    await host.stop()


async def test_host_transcribes_voice_before_agent(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(
        config=_config(tmp_path),
        agent=agent,
        channels=[channel],
        voice_transcriber=VoiceTranscriber(),
    )
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(
            conversation_id="chat",
            text="",
            metadata={"media_type": "voice", "voice_path": "voice.ogg"},
        ),
    )
    await _wait_for_request(agent, "transcribed voice")
    await host.stop()

    assert [request.text for request in agent.requests] == ["transcribed voice"]
    assert agent.requests[0].metadata["voice_transcribed"] is True


async def _wait_for_request(agent: BlockingAgent, text: str) -> None:
    for _ in range(100):
        if any(request.text == text for request in agent.requests):
            return
        await asyncio.sleep(0)
    msg = f"agent did not receive request: {text}"
    raise AssertionError(msg)


async def _wait_for_sent_count(channel: RecordingChannel, count: int) -> None:
    deadline = asyncio.get_running_loop().time() + 2
    while asyncio.get_running_loop().time() < deadline:
        if len(channel.sent) >= count:
            return
        await asyncio.sleep(0)
    msg = f"channel sent {len(channel.sent)} message(s), expected {count}"
    raise AssertionError(msg)


async def _wait_for_typing_count(channel: RecordingChannel, count: int) -> None:
    for _ in range(200):
        if len(channel.typing_calls) >= count:
            return
        await asyncio.sleep(0.01)
    msg = f"channel received {len(channel.typing_calls)} typing call(s), expected {count}"
    raise AssertionError(msg)


def _talon_events(caplog, event: str) -> list[dict[str, object]]:
    return [
        payload
        for message in caplog.messages
        if message.startswith("talon_event ")
        for payload in [json.loads(message.removeprefix("talon_event "))]
        if payload.get("event") == event
    ]


async def test_failed_turn_replies_without_leaking_the_error(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = RecordingChannel()
    agent = ExplodingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    try:
        with caplog.at_level(logging.ERROR, logger="deepagents_talon.host"):
            await host.receive_message(channel, ChannelMessage("chat", "hello"))
            await asyncio.wait_for(host._tasks["test:chat"], 2)

        assert [conversation for conversation, _ in channel.sent] == ["chat"]
        assert channel.sent[0][1] == "Something went wrong while working on that. Check Talon logs."
        assert "sensitive upstream detail" not in channel.sent[0][1]
        assert "sensitive upstream detail" in caplog.text
    finally:
        await host.stop()


async def test_start_unwinds_started_components_when_a_channel_fails(tmp_path: Path) -> None:
    first = RecordingChannel()
    second = FailingStartChannel(provider="broken")
    agent = BlockingAgent()
    scheduler = RecordingScheduler()
    host = TalonHost(
        config=_config(tmp_path),
        agent=agent,
        channels=[first, second],
        scheduler=scheduler,
    )

    with pytest.raises(RuntimeError, match="channel start failed"):
        await host.start()

    assert first.started is True
    assert first.stopped is True
    assert second.stopped is True
    assert agent.stopped is True
    assert scheduler.started is False
    assert host.running is False


async def test_stop_completes_when_a_component_fails_to_stop(tmp_path: Path) -> None:
    channel = RecordingChannel()
    scheduler = RecordingScheduler()
    agent = FailingStopAgent()
    host = TalonHost(
        config=_config(tmp_path),
        agent=agent,
        channels=[channel],
        scheduler=scheduler,
    )
    await host.start()

    await host.stop()

    assert channel.stopped is True
    assert scheduler.stopped is True
    assert host._stopped.is_set()


async def test_stop_completes_when_the_background_loop_already_died(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BackgroundAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    assert host._background_loop is not None
    host._background_loop.cancel()
    await asyncio.sleep(0)

    async def died() -> None:
        message = "dispatcher died"
        raise RuntimeError(message)

    host._background_loop = asyncio.create_task(died())
    await asyncio.sleep(0)

    await host.stop()

    assert channel.stopped is True
    assert agent.stopped is True
    assert host._stopped.is_set()


async def test_background_delivery_survives_a_failing_tick(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=BackgroundAgent(), channels=[channel])
    ticks = 0

    async def dispatch() -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            message = "dispatch exploded"
            raise RuntimeError(message)
        host._running = False

    monkeypatch.setattr(host, "_dispatch_background_results", dispatch)
    with caplog.at_level(logging.ERROR, logger="deepagents_talon.host"):
        await host.start()
        assert host._background_loop is not None
        await asyncio.wait_for(host._background_loop, 5)

    assert ticks == 2
    assert "dispatch exploded" in caplog.text
    await host.stop()


async def test_one_locked_conversation_does_not_stall_delivery_for_others(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    agent = RoutedAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        for owner in ("stuck", "waiting"):
            agent.background.pending.add(owner)
            host._background_routes[owner] = _BackgroundRoute(
                channel=channel,
                message=ChannelMessage(owner, "research", metadata={"history_chat": "100"}),
                conversation_root=owner,
                conversation_id=owner,
                provider="test",
            )
        held = asyncio.Event()
        release = asyncio.Event()

        async def hold() -> None:
            async with host._conversation_lock("stuck"):
                held.set()
                await release.wait()

        holder = asyncio.create_task(hold())
        await asyncio.wait_for(held.wait(), 2)

        await asyncio.wait_for(host._dispatch_background_results(), 2)

        assert "waiting" in host._tasks
        assert "stuck" not in host._tasks
        await host._tasks["waiting"]
        assert agent.requests[0].metadata["history_chat"] == "100"
    finally:
        release.set()
        await asyncio.gather(holder, return_exceptions=True)
        await host.stop()


async def test_finished_conversations_do_not_accumulate_state(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        for index in range(3):
            await host.receive_message(channel, ChannelMessage(f"chat{index}", "hello"))
            await asyncio.wait_for(host._tasks[f"test:chat{index}"], 2)
        await asyncio.sleep(0)

        assert len(channel.sent) == 3
        assert host._locks == {}
        assert host._tasks == {}
        assert dict(host._generations) == {}
    finally:
        await host.stop()


async def test_conversation_root_is_channel_keyed_whatever_the_host_looks_like(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    lone = TalonHost(config=_config(tmp_path), agent=BlockingAgent(), channels=[channel])
    archiving = TalonHost(
        config=_config(tmp_path),
        agent=ArchiveAgent(),
        channels=[channel, RecordingChannel(provider="telegram")],
    )

    # One channel with no history used to key by the bare conversation id, so
    # adding a channel or enabling history re-keyed every thread underneath.
    assert lone._conversation_root("test", "chat") == "test:chat"
    assert archiving._conversation_root("test", "chat") == "test:chat"


async def test_channel_keyed_threads_still_reply_to_the_channel_conversation(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    try:
        await host.receive_message(channel, ChannelMessage("chat", "hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)

        assert agent.requests[0].conversation_id == "test:chat"
        # The channel's own id has to travel separately now that it is not the
        # thread id: cron origins and replies address the conversation, not the thread.
        assert agent.requests[0].metadata["origin_conversation_id"] == "chat"
        assert channel.sent == [("chat", "reply:hello")]
    finally:
        await host.stop()


async def test_start_releases_the_channel_that_failed_partway_through(tmp_path: Path) -> None:
    failing = PartiallyStartingChannel()
    never_reached = RecordingChannel(provider="telegram")
    agent = BlockingAgent()
    host = TalonHost(
        config=_config(tmp_path),
        agent=agent,
        channels=[failing, never_reached],
        scheduler=RecordingScheduler(),
    )

    with pytest.raises(RuntimeError, match="bridge did not become ready"):
        await host.start()

    # The failing channel is the one holding a subprocess, so it is the one that
    # must be stopped; nothing else got as far as starting.
    assert failing.bridge_running is False
    assert failing.stopped is True
    assert never_reached.started is False
    assert agent.stopped is True
    assert host.running is False


@pytest.mark.parametrize("reply", ["approve", "deny"])
async def test_host_batch_reprompts_partial_reply(tmp_path: Path, reply: str) -> None:
    channel = RecordingChannel()
    agent = ApprovalAgent(action_count=2)
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(
            channel, ChannelMessage(conversation_id="chat", text="run", sender_id="operator")
        )
        await _wait_for_sent_count(channel, 1)
        assert "run ALL actions" in channel.sent[0][1]
        await host.receive_message(
            channel, ChannelMessage(conversation_id="chat", text=reply, sender_id="other")
        )
        await _wait_for_sent_count(channel, 2)
        assert "Only the operator" in channel.sent[1][1]
        await host.receive_message(
            channel, ChannelMessage(conversation_id="chat", text=f"{reply} 1", sender_id="operator")
        )
        await _wait_for_sent_count(channel, 3)
        assert channel.sent[2] == channel.sent[0]
        await host.receive_message(
            channel, ChannelMessage(conversation_id="chat", text=reply, sender_id="operator")
        )
        await _wait_for_sent_count(channel, 4)
        decision = "approve" if reply == "approve" else "reject"
        assert channel.sent[3] == ("chat", f"decision:{decision}")
        assert len(agent.requests) == 1
        assert not host._approval_broker.pending
    finally:
        await host.stop()


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize("action", ["/stop", "continue", "shutdown"])
async def test_user_cancellation_feedback(tmp_path: Path, monkeypatch, tracing, action) -> None:
    started = asyncio.Event()
    root_id = uuid4()
    feedback = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: feedback)

    async def block(_payload):
        started.set()
        await asyncio.Event().wait()

    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "key"} if tracing else {},
    )
    builder = StateGraph(MessagesState)
    builder.add_node("agent", block)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    runtime._graph = builder.compile().with_config(run_id=root_id)

    class TracedAgent(BlockingAgent):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            if request.text == "block":
                await runtime._invoke_payload_with_retries({}, request.conversation_id, None)
            return AgentResult(text="done")

    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=TracedAgent(), channels=[channel])
    await host.start()
    await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
    await asyncio.wait_for(started.wait(), timeout=1)
    if action != "shutdown":
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text=action))
    await host.stop()

    await asyncio.to_thread(wait_for_all_tracers)
    if tracing and action != "shutdown":
        roots = [
            call.kwargs
            for call in feedback.create_run.call_args_list
            if not call.kwargs.get("parent_run_id")
        ]
        assert len(roots) == 1
        assert roots[0]["name"] == "talon_turn"
        feedback.create_feedback.assert_called_once_with(
            roots[0]["id"], "user_interrupted", score=1
        )
    else:
        feedback.create_feedback.assert_not_called()


@pytest.mark.parametrize("activity", ["current", "previous", "none", "unavailable"])
async def test_failed_turn_reports_checkpointed_tool_activity(
    tmp_path: Path, activity: str
) -> None:
    builder = StateGraph(MessagesState)
    builder.add_node("agent", lambda _state: {"messages": []})
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    messages = [HumanMessage(content="hello")]
    if activity in {"current", "previous"}:
        messages.extend(
            [
                AIMessage(content="", tool_calls=[{"id": "action", "name": "action", "args": {}}]),
                ToolMessage(content="completed", tool_call_id="action"),
            ]
        )
    if activity == "previous":
        messages.append(HumanMessage(content="next turn"))
    await graph.ainvoke({"messages": messages}, {"configurable": {"thread_id": "test:chat"}})

    class FailedRuntime(DeepAgentRuntime):
        async def start(self) -> None:
            self._graph = graph if activity != "unavailable" else None

        async def invoke(self, _request: AgentRequest) -> AgentResult:
            msg = "sensitive upstream detail"
            raise RuntimeError(msg)

    agent = FailedRuntime(model="test:model", include_web_tools=False)
    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)
        response = channel.sent[0][1]
        if activity == "current":
            assert "Actions may have partially completed" in response
        else:
            assert response == "Something went wrong while working on that. Check Talon logs."
        assert "sensitive upstream detail" not in response
    finally:
        await host.stop()


async def test_second_mcp_authorization_tells_agent_to_wait(tmp_path: Path) -> None:
    channel = RecordingChannel(provider="telegram")
    agent = ConcurrentAuthorizationAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()

    await host.receive_message(
        channel,
        ChannelMessage(conversation_id="chat", text="log in to both", sender_id="operator"),
    )
    async with asyncio.timeout(2):
        await agent.attempted.wait()

    (error,) = agent.errors
    assert "`notion` is still pending" in error
    assert "one MCP server can be authorized at a time" in error
    assert "retry `linear`" in error
    assert len(channel.sent) == 1
    assert "`notion`" in channel.sent[0][1]
    assert host._authorization_flows["telegram:chat"].binding.server_name == "notion"
    await host.stop()


class CompactingAgent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.compactions: list[tuple[str, str | None]] = []
        self.compacted = asyncio.Event()
        self.archive_scope: ArchiveScope | None = None

    async def compact_idle_conversation(
        self,
        conversation_id: str,
        *,
        model: str | None = None,
        archive_scope: ArchiveScope | None = None,
    ) -> bool:
        assert "talon_history_channel" not in ensure_config()["metadata"]
        self.archive_scope = archive_scope
        self.compactions.append((conversation_id, model))
        self.compacted.set()
        return True


async def test_idle_main_thread_compacts_after_inactivity(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = CompactingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    host._idle_compact_seconds = 0.05
    await host.start()
    try:
        with set_config_context(
            {"metadata": {"talon_history_channel": "other", "talon_history_chat": "unrelated"}}
        ):
            await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hi"))
        await asyncio.wait_for(agent.compacted.wait(), timeout=2)
    finally:
        await host.stop()

    assert len(agent.compactions) == 1
    assert agent.compactions[0][0].endswith("chat")
    assert agent.archive_scope == {
        "talon_history_channel": "test",
        "talon_history_chat": "chat",
    }


async def test_activity_restarts_idle_compaction_clock(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = CompactingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    host._idle_compact_seconds = 0.3
    await host.start()
    try:
        for text in ("one", "two", "three"):
            await host.receive_message(channel, ChannelMessage(conversation_id="chat", text=text))
            await asyncio.sleep(0.15)
        assert agent.compactions == []
        await asyncio.wait_for(agent.compacted.wait(), timeout=2)
    finally:
        await host.stop()

    assert len(agent.compactions) == 1


async def test_idle_compaction_skips_running_turn(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = CompactingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    host._idle_compact_seconds = 0.05
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="block"))
        await asyncio.sleep(0.2)
        assert agent.compactions == []
        agent.released.set()
        await asyncio.wait_for(agent.compacted.wait(), timeout=2)
    finally:
        await host.stop()


async def test_command_rearms_idle_compaction(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = CompactingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    host._idle_compact_seconds = 0.3
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hi"))
        await _wait_for_sent_count(channel, 1)
        await asyncio.sleep(0.05)
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="/stop"))
        await asyncio.wait_for(agent.compacted.wait(), timeout=2)
    finally:
        await host.stop()
