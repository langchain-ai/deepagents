"""Bind browser tools to one trusted Talon invocation."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from langchain.agents.middleware import AgentMiddleware
from langchain.tools import ToolRuntime  # noqa: TC002  # Tool schemas inspect injected annotations.
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from deepagents_talon.browser_trial import MAX_BROWSER_ACTIONS, BrowserTask
from deepagents_talon.hooks import hook_approval_required

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable

    from langchain.agents.middleware import InterruptOnConfig, ModelRequest, ModelResponse
    from langchain.tools.tool_node import ToolCallRequest
    from langchain_core.tools import BaseTool
    from langgraph.types import Command

    from deepagents_talon.browser_sessions import BrowserSessionManager, WindowSession
    from deepagents_talon.browser_trial import Operation
    from deepagents_talon.interfaces import ScheduledBrowserAccess

JOB_HANDOFF_TOOL = "browser_request_handoff"
BROWSER_NAMES = frozenset(
    {
        "browser_snapshot",
        "browser_run",
        "browser_screenshot",
        "browser_show",
        "browser_handoff",
        JOB_HANDOFF_TOOL,
    }
)
BROWSER_CONTROLS = frozenset({"browser_show", "browser_handoff"})
EXTERNAL_RESEARCH = "external-research"
_DENIED = "Browser denied for this invocation."


@dataclass(slots=True)
class BrowserInvocation:
    """Volatile browser access, independent of model messages and config metadata."""

    manager: BrowserSessionManager
    owner: object
    conversation: str
    public_task: str | None = None
    interactive: Callable[[], bool] | None = None
    session: WindowSession | None = None
    active: bool = True
    actor: str | None = field(default=None, kw_only=True, repr=False)
    scheduled: ScheduledBrowserAccess | None = field(default=None, kw_only=True, repr=False)
    observed: bool = field(default=False, init=False)
    pending: tuple[str, int, str | bytes] | None = field(default=None, init=False, repr=False)
    replay_blocked: asyncio.Event = field(default_factory=asyncio.Event, kw_only=True, repr=False)
    handoff_requested: bool = field(default=False, init=False)
    denial: asyncio.Event = field(default_factory=asyncio.Event)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def permitted(self) -> bool:
        """Check the invocation is still live before provider admission."""
        return not self.denial.is_set() and self.eligible_for_review()

    def eligible_for_review(self) -> bool:
        """Keep HITL batch membership stable when resolving a denial latches execution."""
        return (
            self.active
            and not self.handoff_requested
            and (self.scheduled is None or self.scheduled.can_continue())
            and (self.interactive is None or self.interactive())
        )

    def is_main_operator(self) -> bool:
        """Identify the interactive Main invocation, independent of admission."""
        return self.interactive is not None and self.public_task is None

    def can_control(self) -> bool:
        """Only an active interactive owner may show, hand off or click in Main."""
        return self.is_main_operator() and self.permitted()

    async def binding(self) -> WindowSession | None:
        """Acquire no more than one binding, and never replace a stale binding."""
        if self.session is None:
            self.session = await self.manager.acquire(
                conversation=self.conversation, public_task=self.public_task
            )
        return self.session


BROWSER_INVOCATION: ContextVar[BrowserInvocation | None] = ContextVar(
    "talon_browser_invocation", default=None
)


@asynccontextmanager
async def browser_scope(access: BrowserInvocation | None) -> AsyncGenerator[None]:
    """Clear inherited access and discard disposable state at invocation exit."""
    with BROWSER_INVOCATION.set(access):
        try:
            yield
        finally:
            if access is not None:
                access.active = False
                access.pending = None
                if access.public_task is not None:
                    await access.manager.discard_public(access.owner, access.public_task)


def external_browser_scope(name: str, *, enabled: bool) -> BrowserInvocation | None:
    """Mint a public-only child lease from trusted local subagent selection."""
    parent = BROWSER_INVOCATION.get()
    if not enabled or name != EXTERNAL_RESEARCH or parent is None or not parent.permitted():
        return None
    return BrowserInvocation(
        parent.manager,
        parent.owner,
        "external",
        public_task=uuid4().hex,
        denial=parent.denial,
        replay_blocked=parent.replay_blocked,
    )


def deny_browser_fallback() -> None:
    """Latch authorization denial for the rest of this invocation."""
    if (access := BROWSER_INVOCATION.get()) is not None:
        access.denial.set()
        access.pending = None


def browser_approval_policy(configured: set[str]) -> dict[str, InterruptOnConfig]:
    """Use Talon's approve/reject flow; no edit or allow-always for consequential calls."""

    def run_needs_approval(request: ToolCallRequest) -> bool:
        actions = request.tool_call.get("args", {}).get("actions")
        return eligible(request) and (
            "browser_run" in configured or (isinstance(actions, list) and "click" in actions)
        )

    def eligible(request: ToolCallRequest) -> bool:
        access = BROWSER_INVOCATION.get()
        call = request.tool_call
        if (
            access is None
            or not access.eligible_for_review()
            or not hook_approval_required(request)
        ):
            return False
        actions = call["args"].get("actions")
        if call["name"] in BROWSER_CONTROLS or (isinstance(actions, list) and "click" in actions):
            return access.is_main_operator()
        return True

    return {
        **{
            name: {"allowed_decisions": ["approve", "reject"], "when": eligible}
            for name in BROWSER_CONTROLS | (configured & BROWSER_NAMES - {"browser_run"})
        },
        "browser_run": {"allowed_decisions": ["approve", "reject"], "when": run_needs_approval},
    }


_FIELDS = {"browser_run": {"actions"}, "browser_handoff": {"direction"}}


def _single_call(runtime: ToolRuntime[object]) -> bool:
    for message in reversed(runtime.state.get("messages", [])):
        if isinstance(message, AIMessage):
            if len(message.tool_calls) != 1:
                return False
            call = message.tool_calls[0]
            return call.get("id") == runtime.tool_call_id and not (
                call["args"].keys() - _FIELDS.get(call["name"], set())
            )
    return False


async def _dispatch(
    runtime: ToolRuntime[object],
    *,
    actions: tuple[Operation, ...] = (),
    control: Literal["show", "suspend", "return"] | None = None,
) -> str:
    access = BROWSER_INVOCATION.get()
    if access is None or not runtime.tool_call_id or not _single_call(runtime):
        return _DENIED
    async with access.lock:
        access.pending = None
        if not access.permitted() or ((control or "click" in actions) and not access.can_control()):
            return _DENIED
        if control:
            return await _control(access, control)
        if not 1 <= len(actions) <= MAX_BROWSER_ACTIONS or actions.count("click") > 1:
            return _DENIED
        session = await access.binding()
        if session is None or not access.permitted():
            return _DENIED
        receipt = BrowserTask()
        try:
            result = await access.manager.run(
                session, actions, can_continue=access.permitted, observation=receipt
            )
            access.observed |= result == "ok"
            if (
                result == "ok"
                and access.permitted()
                and (epoch := access.manager.observation_epoch(session)) is not None
                and (value := receipt.take_observation()) is not None
            ):
                access.replay_blocked.set()
                access.pending = (runtime.tool_call_id, epoch, value)
            return result
        finally:
            receipt.end()


async def _control(access: BrowserInvocation, control: Literal["show", "suspend", "return"]) -> str:
    session = access.manager.main_binding(access.owner, access.conversation)
    if session is None:
        return _DENIED
    if control != "return" and access.manager.window_unavailable(session):
        return "lost"
    if control == "show":
        return await access.manager.show(access.owner, session, can_continue=access.permitted)
    if control == "suspend":
        success = await access.manager.suspend(
            access.owner, session, actor=access.actor, can_continue=access.permitted
        )
    else:
        success = await access.manager.return_verified(
            access.owner, session, actor=access.actor, can_continue=access.permitted
        )
        if not success and access.manager.window_unavailable(session):
            return "lost"
    return "ok" if success else "blocked"


@tool
async def browser_snapshot(runtime: ToolRuntime[object]) -> str:
    """Read the bound window into volatile memory; prefer an authorized integration."""
    return await _dispatch(runtime, actions=("text",))


@tool
async def browser_screenshot(runtime: ToolRuntime[object]) -> str:
    """Capture the bound window in memory; there is no path or file output."""
    return await _dispatch(runtime, actions=("image",))


@tool
async def browser_run(
    actions: list[Literal["text", "image", "click"]], runtime: ToolRuntime[object]
) -> str:
    """Run up to eight fixed actions on the bound window. At most one approved Main click."""
    return await _dispatch(runtime, actions=tuple(actions))


@tool
async def browser_show(runtime: ToolRuntime[object]) -> str:
    """Show the bound Main window without changing command ownership."""
    return await _dispatch(runtime, control="show")


@tool
async def browser_handoff(
    direction: Literal["suspend", "return"], runtime: ToolRuntime[object]
) -> str:
    """Suspend Talon commands on Main, or explicitly return control on the same binding."""
    return await _dispatch(runtime, control=direction)


@tool
async def browser_request_handoff(runtime: ToolRuntime[object]) -> str:
    """Request an owner handoff for this scheduled Main window after a successful read."""
    access = BROWSER_INVOCATION.get()
    if access is None or not runtime.tool_call_id or not _single_call(runtime):
        return _DENIED
    async with access.lock:
        if access.scheduled is None or not access.permitted() or not access.observed:
            return _DENIED
        access.handoff_requested = True
        return "Handoff requested; no more browser work in this run."


def browser_tools(*, external: bool = False) -> list[BaseTool]:
    """Expose public research reads without Main control tools."""
    reads = [browser_snapshot, browser_screenshot, browser_run]
    return reads if external else [*reads, browser_show, browser_handoff, browser_request_handoff]


class BrowserBoundary(AgentMiddleware):
    """Hide unavailable tools and latch typed tool failures before any later fallback."""

    def __init__(self, *, main: bool = False) -> None:
        """Attach Main tools as middleware, not to inherited subagent tools."""
        self.tools = browser_tools() if main else []

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ) -> ModelResponse:
        """Expose only the tools for the active invocation."""
        access = BROWSER_INVOCATION.get()
        allowed = BROWSER_NAMES if access is not None and access.permitted() else frozenset()
        if access is not None and not access.can_control():
            allowed -= BROWSER_CONTROLS
        if access is None or access.scheduled is None or not access.observed:
            allowed -= {JOB_HANDOFF_TOOL}
        system = request.system_message
        if allowed:
            blocks = system.content_blocks if system else []
            system = SystemMessage(
                content_blocks=[
                    *blocks,
                    {
                        "type": "text",
                        "text": (
                            "Prefer the authorized integration for the task. "
                            "Use browser tools only when no suitable integration is available, "
                            "never after access or approval is denied."
                        ),
                    },
                ]
            )
        return await handler(
            request.override(
                system_message=system,
                tools=[
                    item
                    for item in request.tools
                    if getattr(item, "name", None) not in BROWSER_NAMES
                    or getattr(item, "name", None) in allowed
                ],
            )
        )

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Block browser fallback after another tool reports an error."""
        call = request.tool_call
        scope = (
            BROWSER_INVOCATION.set(None)
            if call["name"] in {"task", "start_async_task"}
            and call["args"].get("subagent_type") != EXTERNAL_RESEARCH
            else nullcontext()
        )
        try:
            with scope:
                result = await handler(request)
        except Exception:
            deny_browser_fallback()
            raise
        if isinstance(result, ToolMessage) and result.status == "error":
            deny_browser_fallback()
        return result
