from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from deepagents_talon.authorization import (
    AuthorizationBinding,
    AuthorizationCompleted,
    AuthorizationURL,
    CallbackURLRequested,
)
from deepagents_talon.config import TalonConfig
from deepagents_talon.cron import CronJobStore, CronOrigin, CronSchedule
from deepagents_talon.interfaces import AgentResult, ToolApprovalRequest

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_talon.cron import CronJob
    from deepagents_talon.interfaces import AgentRequest, ChannelMessage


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


class RoutedAgent(BlockingAgent):
    def __init__(self) -> None:
        super().__init__()
        self.background = StubBackground()


class VoiceTranscriber:
    async def transcribe(self, message: ChannelMessage) -> str | None:
        del message
        return "transcribed voice"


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


def host_config(tmp_path: Path, env: dict[str, str] | None = None) -> TalonConfig:
    return TalonConfig.from_env({"AGENT_ASSISTANT_ID": "test", **(env or {})}, base_home=tmp_path)


def cron_job(
    tmp_path: Path, *, prompt: str = "scan the market", channel: str | None = None
) -> CronJob:
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "test" / "cron")
    return store.create_job(
        prompt=prompt,
        schedule=CronSchedule.parse("in 5m"),
        origin=CronOrigin(conversation_id="chat", channel=channel),
    )


async def wait_for_request(agent: BlockingAgent, text: str) -> None:
    for _ in range(100):
        if any(request.text == text for request in agent.requests):
            return
        await asyncio.sleep(0)
    msg = f"agent did not receive request: {text}"
    raise AssertionError(msg)
