"""Protocol interfaces for Talon host integrations.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents_talon.authorization import AuthorizationHandler
    from deepagents_talon.background import (
        BackgroundCompletionHandler,
        BackgroundJobInfo,
        BackgroundSubagents,
        WorkerLifecycleHandler,
    )
    from deepagents_talon.breakout import BreakoutHandler
    from deepagents_talon.commands import BrowserCommand
    from deepagents_talon.config import TalonConfig
    from deepagents_talon.planner import PlannerMessageHandler
    from deepagents_talon.questions import QuestionHandler


@dataclass(frozen=True, slots=True)
class ChannelMessage:
    """Inbound message delivered by a channel adapter.

    Args:
        conversation_id: Stable channel-specific conversation identifier.
        text: Plain text message content for the agent.
        sender_id: Channel-specific sender identifier.
        message_id: Optional channel-specific message identifier.
        metadata: Extra channel values that later adapters may need.
    """

    conversation_id: str
    text: str
    sender_id: str | None = None
    message_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChannelReaction:
    """Inbound reaction delivered by a channel adapter.

    Args:
        conversation_id: Stable channel-specific conversation identifier.
        message_id: Channel-specific message identifier that received the reaction.
        emoji: Provider reaction value.
        sender_id: Channel-specific sender identifier.
        metadata: Extra channel values that later adapters may need.
    """

    conversation_id: str
    message_id: str
    emoji: str
    sender_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ChannelStatus:
    """Connection status reported by a channel adapter.

    Args:
        provider: Channel provider name.
        connected: Whether the channel is ready to receive and send messages.
        detail: Optional human-readable status detail for logs and diagnostics.
    """

    provider: str
    connected: bool
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class ChannelMedia:
    """Outbound media delivered through a channel adapter.

    Args:
        path: Local file path visible to the channel adapter.
        media_type: Channel-level media category.
        caption: Optional text sent with the media payload.
    """

    path: Path
    media_type: Literal["image", "video", "document", "audio", "voice"]
    caption: str | None = None


@dataclass(frozen=True, slots=True)
class SendResult:
    """Result of a channel send operation.

    Args:
        success: Whether the send completed without error.
        message_id: Channel-specific message identifier when available.
        error: Human-readable error description on failure.
        retryable: Whether a transient failure may succeed on retry.
    """

    success: bool
    message_id: str | None = None
    error: str | None = None
    retryable: bool = False


ProgressMessageHandler = Callable[[str], Awaitable[SendResult]]

FileSendHandler = Callable[[bytes, str, str | None], Awaitable[SendResult]]
"""Sends file bytes, a display file name, and an optional caption to the turn's chat."""


ToolApprovalDecision = Literal["approve", "reject"]


class ToolApprovalTimeoutError(TimeoutError):
    """Raised when an Owner approval prompt expires without a response."""


@dataclass(frozen=True, slots=True)
class ToolApprovalRequest:
    """Tool approval request surfaced to a channel operator.

    Args:
        conversation_id: Conversation or Worker thread whose run is waiting for approval.
        interrupt_id: First LangGraph interrupt identifier in this approval batch.
        action_requests: Tool calls awaiting one approve/reject decision.
        source_label: Optional label identifying the requesting Planner or Worker.
        goal: Optional Goal label associated with a Planner or Worker request.
        task_description: Optional concise task summary for Worker approval prompts.
    """

    conversation_id: str
    interrupt_id: str
    action_requests: Sequence[Mapping[str, object]]
    source_label: str | None = field(default=None, kw_only=True)
    goal: str | None = field(default=None, kw_only=True)
    task_description: str | None = field(default=None, kw_only=True)


ToolApprovalHandler = Callable[[ToolApprovalRequest], Awaitable[ToolApprovalDecision]]


@dataclass(frozen=True, slots=True)
class ScheduledBrowserAccess:
    """Owner-authorized Main access and notice route, attached only by the scheduler host."""

    route: tuple[str, str] = field(repr=False)
    can_continue: Callable[[], bool] = field(repr=False)
    notify: Callable[[str, int], Awaitable[None]] = field(repr=False)


@dataclass(frozen=True, slots=True)
class AgentRequest:
    """Agent invocation request from a channel or scheduler.

    Args:
        conversation_id: Conversation whose turns must be serialized.
        text: User or scheduler prompt passed to the agent.
        metadata: Runtime context supplied by the triggering component.
        approval_handler: Optional callback used by runtimes that surface
            tool approval interrupts over the originating channel.
        message_handler: Optional callback for progress updates to the originating chat.
        breakout_handler: Optional host callback for independent channel tasks.
        question_handler: Optional callback that asks the turn's sender clarifying
            questions over the originating chat and waits for the answers.
        file_handler: Optional callback that sends a file to the originating chat.
        authorization_handler: Optional callback used for authorization events
            that must be handled outside model context.
        model: `provider:model` spec the conversation selected with `/model`, or
            `None` for the runtime's default. Set only by the host, never from
            channel metadata.
        effort: Reasoning control captured by the host for this turn's model.
        can_continue: Host check that an interactive turn still owns its conversation.
        browser_operator: Operator authority verified by the host, never channel metadata.
        browser_actor: Verified channel sender for browser handoff, set only by the host.
        scheduled_browser_job_id: Stable job ID set by the scheduler, never a tool argument.
        scheduled_browser: Explicit owner-authorized Main access, or `None` for Public.
    """

    conversation_id: str
    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)
    approval_handler: ToolApprovalHandler | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    authorization_handler: AuthorizationHandler | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )

    message_handler: ProgressMessageHandler | None = field(
        default=None,
        kw_only=True,
        repr=False,
        compare=False,
    )
    breakout_handler: BreakoutHandler | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    question_handler: QuestionHandler | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    file_handler: FileSendHandler | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    planner_home_check: Callable[[], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    planner_message_handler: PlannerMessageHandler | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    planner_main_agent_handler: PlannerMessageHandler | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    model: str | None = field(default=None, kw_only=True)
    effort: str | None = field(default=None, kw_only=True)
    browser_operator: bool = field(default=False, kw_only=True, repr=False, compare=False)
    browser_actor: str | None = field(default=None, kw_only=True, repr=False, compare=False)
    scheduled_browser: ScheduledBrowserAccess | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    scheduled_browser_job_id: str | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    can_continue: Callable[[], bool] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


@dataclass(frozen=True, slots=True)
class AgentResult:
    """Agent invocation result returned to the host.

    Args:
        text: Text to deliver to the triggering channel. Empty text means the
            runtime has no message to send.
        metadata: Runtime metadata for future observability integrations.
        background_results: Background result ids this turn consumed, which the
            runtime has already acknowledged. A host that then discards the turn's
            reply hands these back through `BackgroundSubagents.requeue`, so work
            the user never heard about is offered to the next turn instead.
    """

    text: str
    metadata: Mapping[str, object] = field(default_factory=dict)
    background_results: tuple[str, ...] = ()


MessageHandler = Callable[[ChannelMessage], Awaitable[None]]
ReactionHandler = Callable[[ChannelReaction], Awaitable[None]]


class ChannelAdapter(Protocol):
    """Transport integration managed by the Talon host."""

    async def start(self) -> None:
        """Start the channel connection."""

    async def stop(self) -> None:
        """Stop the channel connection and release resources."""

    def set_message_handler(self, handler: MessageHandler) -> None:
        """Register the host callback for inbound messages.

        Args:
            handler: Coroutine callback invoked for each inbound channel message.
        """

    async def send_message(self, conversation_id: str, text: str) -> SendResult:
        """Send a message to a conversation.

        Args:
            conversation_id: Channel-specific conversation identifier.
            text: Message content to send.

        Returns:
            Result indicating whether the send succeeded.
        """

    async def send_media(self, conversation_id: str, media: ChannelMedia) -> SendResult:
        """Send media to a conversation.

        Args:
            conversation_id: Channel-specific conversation identifier.
            media: Media payload to deliver.

        Returns:
            Result indicating whether the send succeeded.
        """

    async def edit_message(self, conversation_id: str, message_id: str, text: str) -> SendResult:
        """Edit a previously sent channel message.

        Args:
            conversation_id: Channel-specific conversation identifier.
            message_id: Channel-specific message identifier.
            text: Replacement message content.

        Returns:
            Result indicating whether the edit succeeded.
        """

    async def send_typing(self, conversation_id: str) -> None:
        """Send a typing indicator to a conversation.

        Args:
            conversation_id: Channel-specific conversation identifier.
        """

    async def status(self) -> ChannelStatus:
        """Report the channel connection status."""


@runtime_checkable
class ThreadedChannelAdapter(Protocol):
    """Optional channel surface for channels whose conversations can be threads."""

    def top_level_conversation_id(self, conversation_id: str) -> str:
        """Return the conversation that posts to a thread's parent channel.

        Args:
            conversation_id: Conversation id, which may name a thread.

        Returns:
            The parent channel's conversation id, or `conversation_id` itself
                when it is not a thread.
        """


@runtime_checkable
class ReactionChannelAdapter(Protocol):
    """Optional channel surface for inbound reaction events."""

    def set_reaction_handler(self, handler: ReactionHandler) -> None:
        """Register the host callback for inbound reactions.

        Args:
            handler: Coroutine callback invoked for each inbound channel reaction.
        """


class CronScheduler(Protocol):
    """Scheduler integration managed by the Talon host."""

    async def start(self) -> None:
        """Start the scheduler ticker."""

    async def stop(self) -> None:
        """Stop the scheduler ticker and release resources."""


@runtime_checkable
class InboundMediaRuntime(Protocol):
    """Optional runtime preparation of attachments for its execution environment."""

    async def prepare_inbound_media(
        self, message: ChannelMessage, *, config: TalonConfig
    ) -> ChannelMessage:
        """Make downloaded documents accessible before building model content."""


class AgentRuntime(Protocol):
    """Agent runtime invoked by the Talon host."""

    async def start(self) -> None:
        """Initialize the runtime before the host accepts work."""

    async def stop(self) -> None:
        """Release runtime resources."""

    async def invoke(self, request: AgentRequest) -> AgentResult:
        """Invoke the agent for one serialized conversation turn.

        Args:
            request: Agent request supplied by a channel or scheduler.

        Returns:
            Agent output for the host to route back to the trigger.
        """

    async def recover_interrupted(self, conversation_id: str) -> None:
        """Record an interrupted turn after its latest committed checkpoint."""


@runtime_checkable
class BreakoutRuntime(Protocol):
    """Runtime whose breakout tool can be enabled before startup."""

    include_breakout: bool


@runtime_checkable
class BrowserControlRuntime(Protocol):
    """Optional direct controls for an existing Main binding."""

    def browser_status(self, conversation_id: str) -> str:
        """Read cached Main state without acquiring a window."""

    async def browser_control(
        self,
        conversation_id: str,
        action: BrowserCommand,
        *,
        actor: str,
        can_continue: Callable[[], bool],
    ) -> str:
        """Run one owner control without invoking the model."""


@runtime_checkable
class ScheduledBrowserRuntime(Protocol):
    """Optional owner controls and overlap checks for scheduled browser handoffs."""

    def scheduled_browser_overlap(self, job_id: str, *, lateness: float | None) -> bool:
        """Check whether this due occurrence overlaps a reserved launch."""

    async def scheduled_browser_control(
        self,
        token: str,
        *,
        accept: bool,
        route: tuple[str, str],
        can_continue: Callable[[], bool],
    ) -> str:
        """Accept or return an exact scheduled handoff without invoking the model."""


@runtime_checkable
class ContextDoctorRuntime(Protocol):
    """Optional runtime capability for read-only context diagnostics."""

    async def context_doctor(self, conversation_id: str, *, model: str | None = None) -> str:
        """Audit the current conversation without invoking the model.

        Args:
            conversation_id: Host-resolved agent thread to inspect.
            model: Selected model spec, if the host has an override.

        Returns:
            Context token estimates, without prompt or conversation contents.
        """


@runtime_checkable
class ModelSelectableRuntime(Protocol):
    """Optional runtime capability for switching a conversation's model."""

    @property
    def default_model(self) -> str:
        """Model spec every conversation uses until it selects another."""

    async def model_catalog(self) -> dict[str, list[str]]:
        """Return the selectable models keyed by provider."""

    async def select_model(self, spec: str) -> bool:
        """Validate and prepare `spec` so a later turn can use it.

        Args:
            spec: Requested `provider:model` spec.

        Returns:
            Whether `spec` is a selectable model. A model that is selectable but
            cannot be built raises instead.
        """


@runtime_checkable
class MCPReloadableRuntime(Protocol):
    """Optional runtime capability for reloading MCP configuration."""

    async def reload_mcp_configuration(self) -> None:
        """Reload MCP tools without restarting the runtime."""


@runtime_checkable
class BackgroundRuntime(Protocol):
    """Optional runtime capability for expendable background subagents."""

    @property
    def background(self) -> BackgroundSubagents:
        """Workers whose results need a main-agent turn."""


@runtime_checkable
class ConversationDeliveryRuntime(Protocol):
    """Optional runtime support for indexing acknowledged final replies."""

    async def record_delivered_reply(
        self, conversation_id: str, channel: str, chat: str, text: str
    ) -> None:
        """Record text only after successful channel delivery.

        Args:
            conversation_id: Agent thread producing the reply.
            channel: Trusted provider identifier.
            chat: Destination chat identifier.
            text: Delivered reply text.
        """


@runtime_checkable
class ConversationHistoryRuntime(Protocol):
    """Optional runtime support for erasing conversation history."""

    @property
    def history_enabled(self) -> bool:
        """Whether persistent conversation archiving is configured."""

    async def clear_history(self, channel: str, chat: str) -> None:
        """Delete all sessions for a trusted channel/chat pair.

        Args:
            channel: Channel provider identifier.
            chat: Channel-specific conversation identifier.
        """


@runtime_checkable
class PlannerRuntime(Protocol):
    """Optional runtime capability for Talon's persistent Planner thread."""

    async def invoke_planner(self, request: AgentRequest) -> AgentResult:
        """Invoke the orchestrator-only Planner graph for one serialized turn.

        Args:
            request: Planner turn request targeting the persistent Planner thread.

        Returns:
            Optional internal text returned by the Planner turn.
        """

    async def recover_planner_interrupted(self, conversation_id: str) -> None:
        """Record an interrupted Planner turn after its latest committed checkpoint.

        Args:
            conversation_id: Persistent Planner thread identifier to repair.
        """


@dataclass(frozen=True, slots=True)
class PlannerWorkerHandlers:
    """Callbacks for completion, tool approvals, and lifecycle of Planner Workers."""

    on_complete: BackgroundCompletionHandler | None = None
    on_approval: ToolApprovalHandler | None = None
    on_lifecycle: WorkerLifecycleHandler | None = None


@runtime_checkable
class PlannerWorkerRuntime(Protocol):
    """Optional runtime capability for Planner-delegated checkpointed Workers."""

    def set_planner_worker_handlers(self, handlers: PlannerWorkerHandlers | None) -> None:
        """Replace or clear the host callbacks for Planner Workers."""

    def list_planner_workers(self) -> Sequence[BackgroundJobInfo]:
        """Return currently active Planner Workers across all Goals."""

    async def cancel_planner_workers(self) -> bool:
        """Cancel all in-flight Planner Workers without touching Main Agent subagents."""


def normalize_goal(raw: object) -> str | None:
    """Normalize an optional Goal label, stripping whitespace and collapsing empty strings.

    Args:
        raw: Candidate Goal label value.

    Returns:
        Stripped non-empty Goal string, or `None` when absent or blank.
    """
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned or None
