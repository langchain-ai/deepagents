"""Message store for virtualized chat history.

This module provides data structures and management for message virtualization,
allowing the TUI to handle large message histories efficiently by keeping only
a sliding window of widgets in the DOM while storing all message data as
lightweight dataclasses.

The approach is inspired by Textual's `Log` widget, which only keeps `N` lines
in the DOM and recreates older ones on demand.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from time import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from textual.content import Content
    from textual.widget import Widget

    from deepagents_code.client.robin_workers import WorkerResult
    from deepagents_code.diff_utils import DiffStats
    from deepagents_code.file_ops import DiffOutcome

logger = logging.getLogger(__name__)

DEFAULT_HEIGHT_HINT = 5
"""Estimated terminal rows for a message whose rendered height is unknown."""

MIN_HEIGHT_HINT = 1
"""Smallest row estimate for a displayed message in spacer and range math.

A row folded out of view (e.g. a tool hidden behind a `ToolGroupSummary`) may
store a smaller hint, down to 0. See `MessageStore.set_height_hint`.
"""

_ACTIVE_REASON = "active"
"""Protection reason for the currently-streaming message."""

_LIVE_REASON = "live"
"""Protection reason for a pending/running tool row (default for protect_message)."""


_UPDATABLE_FIELDS: frozenset[str] = frozenset(
    {
        "content",
        "tool_status",
        "tool_output",
        "tool_duration",
        "tool_expanded",
        "tool_reject_reason",
        "tool_diff_superseded",
        "tool_display_caveat",
        "tool_group_expanded",
        "skill_expanded",
        "skill_description",
        "skill_body",
        "rubric_expanded",
        "reasoning_expanded",
        "user_expanded",
        "is_streaming",
    }
)
"""Fields on `MessageData` that callers are allowed to update via `update_message`.

Prevents accidental overwriting of identity fields like `id`, `type`, or
`timestamp`.
"""


class MessageType(StrEnum):
    """Types of messages in the chat."""

    USER = "user"
    """Input authored by the human, rendered above the agent's response."""

    ASSISTANT = "assistant"
    """Streamed agent response rendered with markdown."""

    REASONING = "reasoning"
    """Provider-visible reasoning rendered separately from the final answer."""

    TOOL = "tool"
    """Record of a tool invocation, including its args, status, and output."""

    TOOL_GROUP = "tool_group"
    """Lazy summary retaining completed tool rows as data until expanded."""

    ROBIN_REPLY = "robin_reply"
    """Robin channel reply (`slack_reply` / `linear_comment`) shown as a message."""

    SKILL = "skill"
    """Record of a skill invocation, carrying its SKILL.md body and metadata."""

    ERROR = "error"
    """Error surfaced to the user (e.g., a failed tool call or SDK exception)."""

    APP = "app"
    """App-status note from the app itself (version info, command feedback)."""

    WORKER_RESULT = "worker_result"
    """A task completion delivered from a Robin worker."""

    RUBRIC = "rubric"
    """Rubric grader result with a compact summary and expandable details."""

    SUMMARIZATION = "summarization"
    """Notification that the prior conversation was summarized/offloaded."""

    DIFF = "diff"
    """Unified diff preview attached to a file-modifying tool call."""


class ToolStatus(StrEnum):
    """Status of a tool call."""

    PENDING = "pending"
    """Queued for execution, typically awaiting human approval."""

    RUNNING = "running"
    """Currently executing."""

    SUCCESS = "success"
    """Completed without error."""

    ERROR = "error"
    """Raised an exception or returned a non-zero exit status."""

    REJECTED = "rejected"
    """Human explicitly denied the call at the approval prompt."""

    SKIPPED = "skipped"
    """Bypassed without executing (e.g., the agent canceled the call)."""


@dataclass
class MessageData:
    """In-memory message data for virtualization.

    This dataclass holds all information needed to recreate a message widget.
    It is designed to be lightweight so that thousands of messages can be
    stored without meaningful memory overhead.
    """

    type: MessageType
    """The kind of message (user, assistant, tool, etc.)."""

    content: str
    """Primary text content of the message.

    For most message types this is the display text. For TOOL messages it is
    typically empty because the tool's identity comes from `tool_name` /
    `tool_args` instead.
    """

    id: str = field(default_factory=lambda: f"msg-{uuid.uuid4().hex}")
    """Unique identifier used to match the dataclass to its DOM widget.

    Uses the full 128-bit `uuid4` hex (not a truncated prefix) so IDs stay
    unique across large histories and long sessions; a widget-ID collision
    raises `DuplicateIds` when the widget is mounted.
    """

    timestamp: float = field(default_factory=time)
    """Unix epoch timestamp of when the message was created."""

    # TOOL message fields - only populated for TOOL messages
    tool_name: str | None = None
    """Name of the tool that was called."""

    tool_worker_launch: bool = False
    """Whether to render a Robin launch instead of an ordinary tool call."""

    tool_args: dict[str, Any] | None = None
    """Arguments passed to the tool call."""

    tool_status: ToolStatus | None = None
    """Current execution status of the tool call."""

    tool_output: str | None = None
    """Output returned by the tool after execution."""

    tool_duration: float | None = None
    """Elapsed run time in seconds for a completed timed tool call."""

    tool_expanded: bool = False
    """Whether the tool output section is expanded in the UI."""

    tool_reject_reason: str | None = None
    """User-supplied reason attached to a HITL reject decision (if any)."""

    tool_diff_superseded: bool = False
    """Whether a mounted diff replaces this successful tool row."""

    tool_display_caveat: bool = False
    """Whether `tool_output` opens with a caveat that must not be folded away.

    Persisted rather than re-derived from the output text: matching prose would
    tie rehydration to the caveat's exact wording, and the cost of getting it
    wrong is a transcript that folds the change's only account into a summary
    line. See `ToolCallMessage.has_display_caveat`.
    """

    tool_group_messages: list[MessageData] = field(default_factory=list)
    """Completed tool/diff rows retained by a lazy `TOOL_GROUP` summary."""

    tool_group_expanded: bool = False
    """Whether a lazy tool group currently has its detail widgets mounted."""

    # ---

    diff_file_path: str | None = None
    """File path associated with the diff (DIFF messages only)."""

    diff_tool_name: str | None = None
    """Name of the file tool that produced the diff (DIFF messages only)."""

    diff_before_content: str | None = None
    """Content prefix before the change, used to highlight DIFF messages.

    Bounded by `diff.MAX_HIGHLIGHT_CHARS` as trimmed by
    `highlight_source_prefixes` on the way to the widget; `from_widget` reads the
    already-trimmed value.

    `__post_init__` enforces the same *length* limit, but not the same rule: it
    slices characters, so a value it truncates can end mid-line, which
    `highlight_source_prefixes` — keyed on the diff's line numbers — never
    produces. Such a prefix lexes into a partial final line and trips the drift
    check in `_highlighted_rows`. It is a backstop against a direct constructor
    call parking an unbounded copy of a file in a store whose whole point is
    that thousands of messages cost little, not a second way to build a prefix.
    """

    diff_after_content: str | None = None
    """Content prefix after the change, same bound and same caveat."""

    diff_stats: DiffStats | None = None
    """True change counts, which survive a truncated DIFF body."""

    diff_outcome: DiffOutcome = "shown"
    """What the operation could honestly say about what it changed.

    One field rather than a `stats`-plus-"counts unknown" pair, so a rehydrated
    diff cannot come back holding counts it also declares fictional.
    """

    diff_show_numbers: bool = True
    """Whether file-relative line numbers are shown in this DIFF message."""

    diff_show_caveat: bool = True
    """Whether the DIFF renders its outcome's caveat, or leaves it to its row.

    Persisted rather than recomputed because the decision depends on what else
    was mounted at the time, which rehydration cannot see. Without it a diff
    whose row carries the caveat comes back printing the same sentence twice.
    """

    # SKILL message fields - only populated for SKILL messages
    skill_name: str | None = None
    """Name of the skill that was invoked."""

    skill_description: str | None = None
    """Short description of the skill."""

    skill_source: str | None = None
    """Origin of the skill (e.g., `'built-in'`, `'user'`, `'project'`)."""

    skill_args: str | None = None
    """User-provided arguments to the skill invocation."""

    skill_body: str | None = None
    """Full SKILL.md content sent to the agent."""

    skill_expanded: bool = False
    """Whether the skill body is expanded in the UI."""

    rubric_details: str | None = None
    """Complete grader details for RUBRIC messages."""

    rubric_expanded: bool = False
    """Whether the grader details are expanded in the UI."""

    reasoning_expanded: bool = False
    """Whether provider-visible reasoning is expanded in the UI."""

    # USER message fields - only populated for USER messages
    user_expanded: bool = False
    """Whether a collapsed long user message is expanded in the UI."""

    user_detect_mode: bool = True
    """Whether the message renders a leading `/`/`!` trigger as a mode glyph.

    Submitted prompts are constructed with mode detection off (a leading slash
    is literal text there), so this has to survive virtualization or a rehydrated
    message would strip a prefix it should render — changing both its glyph and
    its collapse threshold.
    """

    is_streaming: bool = False
    """Whether the message is still being streamed.

    While `True`, the corresponding widget is actively receiving content
    chunks and should not be pruned or re-hydrated.
    """

    assistant_local_only: bool = False
    """Whether an `ASSISTANT` row holds client-side output, not agent output.

    Set for both `!` and `!!` shell output, which render through
    `AssistantMessage` without invoking the agent. Lets callers ask whether the
    *agent* produced anything in a thread rather than trusting the row type —
    see `_store_has_server_output` and the `/copy` scan in `app.py`.
    Never set on a restored transcript: shell output reaches thread state as a
    `<user_shell_command>` human message, not as an assistant turn.
    """

    is_markdown: bool = False
    """For APP messages, whether `content` is a markdown source string.

    When `True`, rehydration renders the content via Rich markdown instead of
    the plain dim-italic `AppMessage` styling.
    """

    styled_content: Content | None = None
    """The original spans of a pre-styled `AppMessage`, including links."""

    worker_result: WorkerResult | None = None
    """The validated event carried by a worker result row."""

    height_hint: int | None = None
    """Cached rendered widget height in terminal rows, or None if unmeasured.

    Measured after layout by `_measure_message_heights`, and again before a
    prune by `_measure_mounted_rows`, both in `app.py`. Stored via
    `set_height_hint`. Consumed by `estimate_height`/`range_height` to size
    the transcript spacers and to keep the scroll anchor stable across
    hydrate-above/below. When None (not yet measured), `estimate_height` falls
    back to `DEFAULT_HEIGHT_HINT`. Always `>= MIN_HEIGHT_HINT` once set, except
    for a row measured while hidden, which may be 0.
    """

    def __post_init__(self) -> None:
        """Validate type-field coherence after construction.

        Raises:
            ValueError: If a TOOL message is missing `tool_name`, a TOOL_GROUP
                has no detail rows, a SKILL message is missing `skill_name`, or a
                RUBRIC message is missing `rubric_details`.
        """
        if (
            self.type in {MessageType.TOOL, MessageType.ROBIN_REPLY}
            and not self.tool_name
        ):
            msg = f"{self.type.name} messages must have a tool_name"
            raise ValueError(msg)
        if self.type == MessageType.TOOL_GROUP and not self.tool_group_messages:
            msg = "TOOL_GROUP messages must have detail rows"
            raise ValueError(msg)
        if self.type == MessageType.SKILL and not self.skill_name:
            msg = "SKILL messages must have a skill_name"
            raise ValueError(msg)
        # A summary-only grader result stays an AppMessage; a RUBRIC message
        # exists precisely to carry expandable details, so require them.
        if self.type == MessageType.RUBRIC and not self.rubric_details:
            msg = "RUBRIC messages must have rubric_details"
            raise ValueError(msg)
        # Enforce the bound the highlight fields document. `from_widget` already
        # supplies trimmed values, so this only catches direct construction —
        # which is exactly the path that could otherwise park an unbounded copy
        # of a file in a store whose whole point is that thousands of messages
        # cost little. Imported here rather than at module scope to keep the
        # widget module off the startup import path (AGENTS.md).
        from deepagents_code.tui.widgets.diff import MAX_HIGHLIGHT_CHARS

        if self.diff_before_content is not None:
            self.diff_before_content = self.diff_before_content[:MAX_HIGHLIGHT_CHARS]
        if self.diff_after_content is not None:
            self.diff_after_content = self.diff_after_content[:MAX_HIGHLIGHT_CHARS]

    def to_widget(
        self,
        *,
        tool_group_detail_builder: Callable[[MessageData], tuple[Widget, Widget | None]]
        | None = None,
    ) -> Widget:
        """Recreate a widget from this message data.

        Args:
            tool_group_detail_builder: Optional lazy tool-detail widget factory.

        Returns:
            The appropriate message widget for this data.
        """
        # Import here to avoid circular imports
        from deepagents_code.tui.widgets.messages import (
            AppMessage,
            AssistantMessage,
            DiffMessage,
            ErrorMessage,
            LazyToolGroupSummary,
            ReasoningMessage,
            RubricResultMessage,
            SkillMessage,
            SummarizationMessage,
            ToolCallMessage,
            UserMessage,
        )

        match self.type:
            case MessageType.USER:
                widget = UserMessage(
                    self.content,
                    id=self.id,
                    detect_mode=self.user_detect_mode,
                )
                widget._deferred_expanded = self.user_expanded
                return widget

            case MessageType.ASSISTANT:
                # Carry `local_only` back so a row pruned by virtualization and
                # rehydrated does not read as agent output on the next
                # `from_widget` round trip.
                return AssistantMessage(
                    self.content, id=self.id, local_only=self.assistant_local_only
                )

            case MessageType.REASONING:
                widget = ReasoningMessage(self.content, id=self.id)
                widget._deferred_expanded = self.reasoning_expanded
                return widget

            case MessageType.TOOL:
                widget = ToolCallMessage(
                    self.tool_name or "unknown",
                    self.tool_args,
                    id=self.id,
                    worker_launch=self.tool_worker_launch,
                )
                # Deferred state is restored automatically during on_mount
                # via _restore_deferred_state
                widget._deferred_status = self.tool_status
                widget._deferred_output = self.tool_output
                widget._deferred_duration = self.tool_duration
                widget._deferred_expanded = self.tool_expanded
                widget._deferred_reject_reason = self.tool_reject_reason
                if self.tool_display_caveat:
                    widget._mark_display_caveat()
                if self.tool_diff_superseded:
                    # Go through the widget's own setter so a rehydrated row
                    # passes the same tool-name guard as the live path; writing
                    # the flag directly could hide a row no diff can replace.
                    widget.mark_superseded_by_diff()
                return widget

            case MessageType.TOOL_GROUP:
                widget = LazyToolGroupSummary(
                    self.tool_group_messages,
                    detail_builder=tool_group_detail_builder,
                    id=self.id,
                )
                widget._deferred_expanded = self.tool_group_expanded
                return widget

            case MessageType.ROBIN_REPLY:
                from deepagents_code.tui.widgets.robin_reply import RobinReplyMessage

                widget = RobinReplyMessage(
                    self.tool_name or "slack_reply",
                    self.tool_args,
                    body=self.content,
                    id=self.id,
                )
                if self.tool_status is not None:
                    widget._status = self.tool_status.value
                widget._output = self.tool_output or ""
                widget._reject_reason = self.tool_reject_reason
                return widget

            case MessageType.SKILL:
                widget = SkillMessage(
                    skill_name=self.skill_name or "unknown",
                    description=self.skill_description or "",
                    source=self.skill_source or "",
                    body=self.skill_body or "",
                    args=self.skill_args or "",
                    id=self.id,
                )
                widget._deferred_expanded = self.skill_expanded
                return widget

            case MessageType.ERROR:
                return ErrorMessage(self.content, id=self.id)

            case MessageType.APP:
                return AppMessage(
                    self.styled_content
                    if self.styled_content is not None
                    else self.content,
                    markdown=self.is_markdown,
                    id=self.id,
                )

            case MessageType.WORKER_RESULT if self.worker_result is not None:
                from deepagents_code.tui.widgets.worker_result import (
                    WorkerResultMessage,
                )

                return WorkerResultMessage(self.worker_result, widget_id=self.id)

            case MessageType.RUBRIC:
                widget = RubricResultMessage(
                    self.content,
                    self.rubric_details or "",
                    id=self.id,
                )
                widget._deferred_expanded = self.rubric_expanded
                return widget

            case MessageType.SUMMARIZATION:
                return SummarizationMessage(self.content, id=self.id)

            case MessageType.DIFF:
                return DiffMessage(
                    self.content,
                    file_path=self.diff_file_path or "",
                    tool_name=self.diff_tool_name,
                    before=self.diff_before_content or "",
                    after=self.diff_after_content or "",
                    stats=self.diff_stats,
                    outcome=self.diff_outcome,
                    show_caveat=self.diff_show_caveat,
                    show_numbers=self.diff_show_numbers,
                    id=self.id,
                )

            case _:
                logger.warning(
                    "Unknown MessageType %r for message %s, falling back to AppMessage",
                    self.type,
                    self.id,
                )
                return AppMessage(self.content, id=self.id)

    @classmethod
    def from_widget(cls, widget: Widget) -> MessageData:
        """Create MessageData from an existing widget.

        Args:
            widget: The message widget to serialize.

        Returns:
            MessageData containing all the widget's state.
        """
        from textual.content import Content

        # Deferred: prevents import-order issue — both modules live in the
        # widgets package, and messages is re-exported from widgets/__init__.
        from deepagents_code.tui.widgets.messages import (
            AppMessage,
            AssistantMessage,
            DiffMessage,
            ErrorMessage,
            ReasoningMessage,
            RubricResultMessage,
            SkillMessage,
            SummarizationMessage,
            ToolCallMessage,
            UserMessage,
        )
        from deepagents_code.tui.widgets.worker_result import WorkerResultMessage

        widget_id = widget.id or f"msg-{uuid.uuid4().hex}"

        if isinstance(widget, SkillMessage):
            return cls(
                type=MessageType.SKILL,
                content="",
                id=widget_id,
                skill_name=widget._skill_name,
                skill_description=widget._description,
                skill_source=widget._source,
                skill_body=widget._body,
                skill_args=widget._args,
                skill_expanded=widget._expanded,
            )

        if isinstance(widget, UserMessage):
            return cls(
                type=MessageType.USER,
                content=widget._content,
                id=widget_id,
                user_expanded=widget._expanded,
                user_detect_mode=widget._detect_mode,
            )

        if isinstance(widget, AssistantMessage):
            return cls(
                type=MessageType.ASSISTANT,
                content=widget._content,
                id=widget_id,
                is_streaming=widget._stream is not None,
                assistant_local_only=widget._local_only,
            )

        if isinstance(widget, ReasoningMessage):
            return cls(
                type=MessageType.REASONING,
                content=widget._content,
                id=widget_id,
                is_streaming=widget._streaming,
                reasoning_expanded=widget._expanded,
            )

        from deepagents_code.tui.widgets.robin_reply import RobinReplyMessage

        if isinstance(widget, RobinReplyMessage):
            reply_status: ToolStatus | None = None
            if widget._status:
                try:
                    reply_status = ToolStatus(widget._status)
                except ValueError:
                    logger.warning(
                        "Unknown tool status %r for widget %s",
                        widget._status,
                        widget_id,
                    )

            return cls(
                type=MessageType.ROBIN_REPLY,
                content=widget.reply_text,
                id=widget_id,
                tool_name=widget._tool_name,
                tool_args=widget._args,
                tool_status=reply_status,
                tool_output=widget._output,
                tool_reject_reason=widget._reject_reason,
            )

        if isinstance(widget, ToolCallMessage):
            tool_status: ToolStatus | None = None
            if widget._status:
                try:
                    tool_status = ToolStatus(widget._status)
                except ValueError:
                    logger.warning(
                        "Unknown tool status %r for widget %s",
                        widget._status,
                        widget_id,
                    )

            return cls(
                type=MessageType.TOOL,
                content="",  # Tool messages don't have simple content
                id=widget_id,
                tool_name=widget._tool_name,
                tool_worker_launch=widget.worker_launch,
                tool_args=widget._args,
                tool_status=tool_status,
                tool_output=widget._output,
                tool_duration=widget._duration,
                tool_expanded=widget._expanded,
                tool_reject_reason=widget._reject_reason,
                # The raw flag, deliberately, not the `_superseded_by_diff`
                # property: that property conjoins `is_success`, so persisting
                # it would bake the current status into the stored value and a
                # later error-to-success flip would lose the supersession. Do
                # not "fix" this to use the public property.
                tool_diff_superseded=widget._diff_superseded,
                tool_display_caveat=widget.has_display_caveat,
            )

        if isinstance(widget, ErrorMessage):
            return cls(
                type=MessageType.ERROR,
                # `_content` may be `Content` (link spans drop on resume).
                content=str(widget._content),
                id=widget_id,
            )

        # Check specialized subclasses before AppMessage so we keep their type
        # when serializing and can restore their specific styling later.
        if isinstance(widget, DiffMessage):
            return cls(
                type=MessageType.DIFF,
                content=widget._diff_content,
                id=widget_id,
                diff_file_path=widget._file_path,
                diff_tool_name=widget._tool_name,
                diff_before_content=widget._before,
                diff_after_content=widget._after,
                diff_stats=widget._stats,
                diff_outcome=widget._outcome,
                diff_show_caveat=widget._show_caveat,
                diff_show_numbers=widget._show_numbers,
            )

        if isinstance(widget, SummarizationMessage):
            return cls(
                type=MessageType.SUMMARIZATION,
                content=str(widget._content),
                id=widget_id,
            )

        if isinstance(widget, RubricResultMessage):
            return cls(
                type=MessageType.RUBRIC,
                content=widget._summary,
                id=widget_id,
                rubric_details=widget._details,
                rubric_expanded=widget._expanded,
            )

        if isinstance(widget, WorkerResultMessage):
            return cls(
                type=MessageType.WORKER_RESULT,
                content=widget.result.content,
                id=widget_id,
                worker_result=widget.result,
            )

        if isinstance(widget, AppMessage):
            return cls(
                type=MessageType.APP,
                content=str(widget._content),
                id=widget_id,
                is_markdown=widget._is_markdown,
                styled_content=widget._content
                if isinstance(widget._content, Content)
                else None,
            )

        logger.warning(
            "Unknown widget type %s (id=%s), storing as APP message",
            type(widget).__name__,
            widget_id,
        )
        return cls(
            type=MessageType.APP,
            content=f"[Unknown widget: {type(widget).__name__}]",
            id=widget_id,
        )


class MessageStore:
    """Manages message data and widget window for virtualization.

    This class stores all messages as data and manages a sliding window
    of widgets that are actually mounted in the DOM.

    Attributes:
        INITIAL_WINDOW_SIZE: Messages mounted synchronously when resuming a thread.
        WINDOW_SIZE: Soft target for the mounted message window.

            Hydration may temporarily exceed this target while the user scrolls;
            pruning returns to it after scrolling settles. Note each message may
            also mount a timestamp footer, so the live widget count is up to ~2x
            this value.
        HARD_WINDOW_SIZE: Mounted-message limit that triggers immediate pruning.
        HYDRATE_BUFFER: Messages mounted or removed per event-loop slice.
        PREFETCH_VIEWPORTS: Distance from a virtual spacer boundary at which
            hydration starts.
    """

    INITIAL_WINDOW_SIZE: int = 30
    WINDOW_SIZE: int = 350
    HARD_WINDOW_SIZE: int = 400
    HYDRATE_BUFFER: int = 8
    PREFETCH_VIEWPORTS: int = 8

    def __init__(self) -> None:
        """Initialize the message store."""
        self._messages: list[MessageData] = []
        self._index: dict[str, MessageData] = {}
        """ID -> MessageData lookup.

        Must contain exactly one entry per element of `_messages`. Any method
        that adds to or removes from `_messages` must update `_index`
        in lockstep.
        """
        self._visible_start: int = 0
        self._visible_end: int = 0

        self._protection_reasons: dict[str, set[str]] = {}
        """Message ID -> set of reasons it must stay mounted while live.

        A message is protected from virtualization iff it has at least one
        reason. Reasons are independent (`_ACTIVE_REASON` for the streaming
        message, `_LIVE_REASON` for a pending/running tool), so releasing one
        source never revokes another's protection.
        """

        self._active_message_id: str | None = None
        """The single currently-streaming message, mirrored into
        `_protection_reasons` under `_ACTIVE_REASON`. Retained so the
        `is_active`/`set_active_message` API keeps working."""

    @property
    def total_count(self) -> int:
        """Total number of messages stored."""
        return len(self._messages)

    @property
    def turn_count(self) -> int:
        """Number of user-authored rows stored, including local-only commands.

        Counts `USER` and `SKILL` rows. A `/skill` invocation mounts a `SKILL` row
        *instead of* a `USER` row, so each skill turn contributes exactly one;
        everything else (`ASSISTANT`, `TOOL`, `APP`, `ERROR`, ...) is excluded.

        This counts stored transcript rows, not server turns: it spans the whole
        store rather than the rendered window (`visible_count`), and it includes
        local-only flows such as `!shell` and most slash commands, which mount a
        `UserMessage` without ever invoking the server. It is therefore a broader
        population than the "conversation turns" the offload report derives from
        graph state, which counts only non-internal `HumanMessage`s the model
        actually saw. Do not converge the two -- they answer different questions.
        """
        return sum(
            message.type in {MessageType.USER, MessageType.SKILL}
            for message in self._messages
        )

    @property
    def visible_count(self) -> int:
        """Number of messages currently visible (as widgets)."""
        return self._visible_end - self._visible_start

    @property
    def has_messages_above(self) -> bool:
        """Check if there are archived messages above the visible window."""
        return self._visible_start > 0

    @property
    def has_messages_below(self) -> bool:
        """Check if there are archived messages below the visible window."""
        return self._visible_end < len(self._messages)

    def append(self, message: MessageData) -> None:
        """Add a new message to the store.

        Args:
            message: The message data to add.
        """
        was_at_tail = self._visible_end == len(self._messages)
        if message.id in self._index:
            logger.warning(
                "Duplicate message ID %r appended; previous entry will be "
                "unreachable via get_message()",
                message.id,
            )
        self._messages.append(message)
        self._index[message.id] = message
        if was_at_tail:
            self._visible_end = len(self._messages)

    def bulk_load(
        self, messages: list[MessageData]
    ) -> tuple[list[MessageData], list[MessageData]]:
        """Load many messages at once, keeping only the tail visible.

        This is optimized for thread resumption: all messages are stored as
        lightweight data, but only the last `INITIAL_WINDOW_SIZE` entries are
        marked visible. A smaller monkeypatched `WINDOW_SIZE` still caps the
        initial window, which keeps focused virtualization tests deterministic.

        Args:
            messages: Ordered list of message data to load.

        Returns:
            Tuple of (archived, visible) message lists.
        """
        self._messages.extend(messages)
        for msg in messages:
            if msg.id in self._index:
                logger.warning(
                    "Duplicate message ID %r in bulk_load; previous entry "
                    "will be unreachable via get_message()",
                    msg.id,
                )
            self._index[msg.id] = msg
        total = len(self._messages)

        initial_window = min(self.INITIAL_WINDOW_SIZE, self.WINDOW_SIZE)
        if total <= initial_window:
            self._visible_start = 0
        else:
            self._visible_start = total - initial_window

        self._visible_end = total

        archived = self._messages[: self._visible_start]
        visible = self._messages[self._visible_start : self._visible_end]
        return archived, visible

    def replace_run(
        self, message_ids: Sequence[str], replacement: MessageData
    ) -> int | None:
        """Replace a contiguous run of rows with one row, in place.

        Folds finished tool rows into one `TOOL_GROUP` row without a reload.
        The search starts at the tail, where live runs are.

        The visible range keeps the same rows mounted. A run that crosses a
        window edge puts the replacement outside the window, because the
        caller cannot mount half of one row. When every row in the run has a
        measured height, the replacement takes their sum, so the transcript
        spacers do not move.

        Args:
            message_ids: IDs of the run, in store order.
            replacement: Row to store in place of the run.

        Returns:
            Index of the replacement row, or `None` when the IDs are not one
                contiguous run of unprotected rows.
        """
        if replacement.id in self._index or any(
            self.is_protected(message_id) for message_id in message_ids
        ):
            return None
        start = self._find_from_tail(message_ids[0]) if message_ids else None
        if start is None:
            return None
        end = start + len(message_ids)
        run = self._messages[start:end]
        if [m.id for m in run] != list(message_ids):
            return None
        hints = [m.height_hint for m in run]
        if all(hint is not None for hint in hints):
            replacement.height_hint = sum(hint or 0 for hint in hints)
        self._messages[start:end] = [replacement]
        for message_id in message_ids:
            del self._index[message_id]
        self._index[replacement.id] = replacement
        self._shift_visible_range(start, end)
        return start

    def _find_from_tail(self, message_id: str) -> int | None:
        """Return the index of a stored row, scanning from the newest row."""
        message = self._index.get(message_id)
        if message is None:
            return None
        for index in range(len(self._messages) - 1, -1, -1):
            if self._messages[index] is message:
                return index
        return None

    def _shift_visible_range(self, start: int, end: int) -> None:
        """Move the visible range after `[start:end]` became one row at `start`."""
        removed = end - start - 1
        if end <= self._visible_start:
            self._visible_start -= removed
            self._visible_end -= removed
            return
        if start >= self._visible_end:
            return
        if start < self._visible_start:
            # The run crossed the top edge: the replacement is archived above.
            self._visible_start = start + 1
        if end > self._visible_end:
            # The run crossed the bottom edge: the replacement is archived below.
            self._visible_end = start
        else:
            self._visible_end -= removed
        self._visible_end = max(self._visible_end, self._visible_start)

    def get_message(self, message_id: str) -> MessageData | None:
        """Get a message by its ID.

        Args:
            message_id: The ID of the message to find.

        Returns:
            The message data, or None if not found.
        """
        return self._index.get(message_id)

    def update_message(self, message_id: str, **updates: Any) -> bool:
        """Update a message's data.

        Only fields in `_UPDATABLE_FIELDS` may be updated. Unknown field
        names raise `ValueError` to catch typos early.

        Args:
            message_id: The ID of the message to update.
            **updates: Fields to update.

        Returns:
            True if the message was found and updated.

        Raises:
            ValueError: If any key in `updates` is not in the updatable
                allowlist.
        """
        unknown = set(updates) - _UPDATABLE_FIELDS
        if unknown:
            msg = f"Cannot update unknown or protected fields: {unknown}"
            raise ValueError(msg)

        msg_data = self._index.get(message_id)
        if msg_data is None:
            logger.warning(
                "update_message called for unknown ID %r; update discarded",
                message_id,
            )
            return False
        for key, value in updates.items():
            setattr(msg_data, key, value)
        return True

    def set_active_message(self, message_id: str | None) -> None:
        """Set the currently active (streaming) message.

        Active messages are never archived. Only the previous active message's
        `_ACTIVE_REASON` is released, so a message also protected for another
        reason (e.g. a live tool) stays protected.

        Args:
            message_id: The ID of the active message, or None to clear.
        """
        if self._active_message_id is not None:
            self.unprotect_message(self._active_message_id, reason=_ACTIVE_REASON)
        self._active_message_id = message_id
        if message_id is not None:
            self.protect_message(message_id, reason=_ACTIVE_REASON)

    def is_active(self, message_id: str) -> bool:
        """Check if a message is the active streaming message.

        Args:
            message_id: The message ID to check.

        Returns:
            True if this is the active message.
        """
        return message_id == self._active_message_id

    def protect_message(self, message_id: str, *, reason: str = _LIVE_REASON) -> None:
        """Keep a live message mounted during window updates.

        Reasons accumulate independently; a message stays protected until every
        reason is released. Idempotent per reason.

        Args:
            message_id: Message ID to protect.
            reason: Why the message is protected. Defaults to a live tool row.
        """
        self._protection_reasons.setdefault(message_id, set()).add(reason)

    def unprotect_message(self, message_id: str, *, reason: str = _LIVE_REASON) -> None:
        """Release one protection reason from a message.

        The message becomes virtualizable only once it has no remaining
        reasons. Releasing a reason the message does not hold is a no-op.

        Args:
            message_id: Message ID to stop protecting.
            reason: Which reason to release. Defaults to a live tool row.
        """
        reasons = self._protection_reasons.get(message_id)
        if reasons is None:
            return
        reasons.discard(reason)
        if not reasons:
            del self._protection_reasons[message_id]

    def is_protected(self, message_id: str) -> bool:
        """Check whether a message is protected from virtualization.

        Returns:
            Whether the message is protected for at least one reason.
        """
        return message_id in self._protection_reasons

    def window_exceeded(self) -> bool:
        """Check if the visible window exceeds the soft target size.

        Returns:
            True if pruning should eventually return the window to its target.
        """
        return self.visible_count > self.WINDOW_SIZE

    def hard_window_exceeded(self) -> bool:
        """Check if mounted history exceeds the immediate-pruning limit.

        Returns:
            Whether pruning should run without waiting for scroll inactivity.
        """
        return self.visible_count > max(self.WINDOW_SIZE, self.HARD_WINDOW_SIZE)

    def get_messages_to_prune(self, count: int | None = None) -> list[MessageData]:
        """Get the oldest visible messages that should be pruned.

        Returns a contiguous run of messages from the START of the visible
        window. Stops at the first protected message (the active stream or a
        live tool run) to avoid creating gaps in the visible window (which
        would desync store state from the DOM).

        Args:
            count: Number of messages to prune, or None to prune
                enough to get back to WINDOW_SIZE.

        Returns:
            List of messages to prune (remove widgets for).
        """
        if count is None:
            count = max(0, self.visible_count - self.WINDOW_SIZE)

        if count <= 0:
            return []

        to_prune: list[MessageData] = []
        idx = self._visible_start

        while len(to_prune) < count and idx < self._visible_end:
            msg = self._messages[idx]
            # Stop at the first protected message to keep the window contiguous
            if self.is_protected(msg.id):
                break
            to_prune.append(msg)
            idx += 1

        return to_prune

    def get_messages_to_prune_below(
        self, count: int | None = None
    ) -> list[MessageData]:
        """Get newest visible messages that should be pruned below the viewport.

        Args:
            count: Number of messages to prune, or enough to return to
                `WINDOW_SIZE` when omitted.

        Returns:
            Messages to remove from the bottom of the visible window.
        """
        if count is None:
            count = max(0, self.visible_count - self.WINDOW_SIZE)
        if count <= 0:
            return []

        to_prune: list[MessageData] = []
        idx = self._visible_end - 1
        while len(to_prune) < count and idx >= self._visible_start:
            msg = self._messages[idx]
            if self.is_protected(msg.id):
                break
            to_prune.append(msg)
            idx -= 1
        to_prune.reverse()
        return to_prune

    def mark_pruned(self, message_ids: list[str]) -> None:
        """Mark messages as pruned (widgets removed).

        Advances `_visible_start` past consecutive pruned messages at the front
        of the window.

        Args:
            message_ids: IDs of messages that were pruned.
        """
        pruned_set = set(message_ids)
        while (
            self._visible_start < self._visible_end
            and self._messages[self._visible_start].id in pruned_set
        ):
            self._visible_start += 1

    def mark_pruned_below(self, message_ids: list[str]) -> None:
        """Mark bottom-window messages as pruned.

        Args:
            message_ids: IDs removed from the bottom of the mounted window.
        """
        pruned_set = set(message_ids)
        while (
            self._visible_end > self._visible_start
            and self._messages[self._visible_end - 1].id in pruned_set
        ):
            self._visible_end -= 1

    def get_messages_to_hydrate(self, count: int | None = None) -> list[MessageData]:
        """Get messages above the visible window to hydrate.

        Args:
            count: Number of messages to hydrate, or None for `HYDRATE_BUFFER`.

        Returns:
            List of messages to hydrate (create widgets for), in order.
        """
        if count is None:
            count = self.HYDRATE_BUFFER

        if self._visible_start <= 0:
            return []

        hydrate_start = max(0, self._visible_start - count)
        return self._messages[hydrate_start : self._visible_start]

    def mark_hydrated(self, count: int) -> None:
        """Mark that messages above were hydrated.

        Args:
            count: Number of messages that were hydrated.
        """
        self._visible_start = max(0, self._visible_start - count)

    def get_messages_to_hydrate_below(
        self, count: int | None = None
    ) -> list[MessageData]:
        """Get messages below the visible window to hydrate.

        Args:
            count: Number of messages to hydrate; defaults to `HYDRATE_BUFFER`
                when omitted.

        Returns:
            Messages below the mounted window, in order.
        """
        if count is None:
            count = self.HYDRATE_BUFFER
        if self._visible_end >= len(self._messages):
            return []
        hydrate_end = min(len(self._messages), self._visible_end + count)
        return self._messages[self._visible_end : hydrate_end]

    def mark_hydrated_below(self, count: int) -> None:
        """Mark that messages below were hydrated.

        Args:
            count: Number of messages that were hydrated below the window.
        """
        self._visible_end = min(len(self._messages), self._visible_end + count)

    def get_tail_window(self, count: int) -> list[MessageData] | None:
        """Return a bounded tail window when moving there preserves live rows.

        Returns:
            The tail rows, or None when the move would archive a protected row.
        """
        start = max(0, len(self._messages) - max(0, count))
        if any(self.is_protected(message.id) for message in self._messages[:start]):
            return None
        return self._messages[start:]

    def move_visible_window_to_tail(self, count: int) -> list[MessageData] | None:
        """Move the visible range directly to a bounded protected-safe tail.

        Returns:
            The new visible tail, or None when a protected row blocks the move.
        """
        tail = self.get_tail_window(count)
        if tail is None:
            return None
        self._visible_end = len(self._messages)
        self._visible_start = self._visible_end - len(tail)
        return tail

    def should_hydrate_above(
        self,
        scroll_position: float,
        viewport_height: int,
        top_spacer_bottom: int,
    ) -> bool:
        """Check if older messages should hydrate near the mounted-window edge.

        Args:
            scroll_position: Current scroll Y position.
            viewport_height: Height of the viewport.
            top_spacer_bottom: Estimated row where mounted messages begin.

        Returns:
            Whether the viewport is approaching the virtual top spacer.
        """
        if not self.has_messages_above:
            return False

        distance_from_top_spacer = scroll_position - top_spacer_bottom
        threshold = viewport_height * self.PREFETCH_VIEWPORTS
        return distance_from_top_spacer < threshold

    def should_prune_below(
        self, scroll_position: float, viewport_height: int, content_height: int
    ) -> bool:
        """Check if we should prune messages below the current view.

        Note:
            Not yet integrated into the scroll handler. Intended for future
            pruning of messages below the viewport when the user scrolls far up.

        Args:
            scroll_position: Current scroll Y position.
            viewport_height: Height of the viewport.
            content_height: Total height of all content.

        Returns:
            True if we have too many widgets and bottom ones are far from view.
        """
        if self.visible_count <= self.WINDOW_SIZE:
            return False

        # Only prune if user is far from the bottom
        distance_from_bottom = content_height - scroll_position - viewport_height
        threshold = viewport_height * 3
        return distance_from_bottom > threshold

    def should_hydrate_below(
        self,
        scroll_position: float,
        viewport_height: int,
        bottom_spacer_top: int,
        *,
        max_scroll: float | None = None,
    ) -> bool:
        """Check if we should hydrate messages below the current view.

        Args:
            scroll_position: Current scroll Y position.
            viewport_height: Height of the viewport.
            bottom_spacer_top: Estimated row where the bottom spacer begins.
            max_scroll: Maximum scroll offset of the viewport, when known. When
                the view is scrolled to this edge but history is still archived
                below, hydration must run regardless of the spacer-distance
                heuristic: the user cannot scroll any further, and estimated
                spacer heights can drift from the real DOM layout enough to
                leave the distance check just short of its threshold, stranding
                the tail. Mirrors how scrolling to the top (offset 0) always
                hydrates above.

        Returns:
            True if the viewport is near (or at) the bottom spacer.
        """
        if not self.has_messages_below:
            return False
        if max_scroll is not None and scroll_position >= max_scroll:
            return True
        viewport_bottom = scroll_position + viewport_height
        distance_from_bottom_spacer = bottom_spacer_top - viewport_bottom
        threshold = viewport_height * self.PREFETCH_VIEWPORTS
        return distance_from_bottom_spacer < threshold

    def clear(self) -> None:
        """Clear all messages."""
        self._messages.clear()
        self._index.clear()
        self._visible_start = 0
        self._visible_end = 0
        self._protection_reasons.clear()
        self._active_message_id = None

    def get_visible_range(self) -> tuple[int, int]:
        """Get the range of visible message indices.

        Returns:
            Tuple of (start_index, end_index).
        """
        return (self._visible_start, self._visible_end)

    def get_all_messages(self) -> list[MessageData]:
        """Get all stored messages.

        Returns:
            List of all message data (shallow copy).
        """
        return list(self._messages)

    def get_visible_messages(self) -> list[MessageData]:
        """Get messages in the visible window.

        Returns:
            List of visible message data.
        """
        return self._messages[self._visible_start : self._visible_end]

    def set_height_hint(
        self, message_id: str, rows: int, *, hidden: bool = False
    ) -> bool:
        """Update a measured message height, clamped to `MIN_HEIGHT_HINT`.

        The single write path for `height_hint`; `height_hint` is intentionally
        excluded from `update_message`'s allowlist so every write clamps here.

        Args:
            message_id: Message ID to update.
            rows: Rendered height in terminal rows.
            hidden: Whether the row is not displayed, e.g. folded into a tool
                group. A hidden row takes no space, so its hint may drop to 0
                instead of `MIN_HEIGHT_HINT`.

        Returns:
            Whether the message existed and was updated.
        """
        msg_data = self._index.get(message_id)
        if msg_data is None:
            return False
        msg_data.height_hint = max(0 if hidden else MIN_HEIGHT_HINT, rows)
        return True

    def invalidate_height_hints(self, *, scale: float | None = None) -> None:
        """Invalidate or scale cached height hints after terminal reflow.

        Args:
            scale: Optional multiplier used when terminal width changes. When
                omitted, all cached hints are cleared.
        """
        for msg in self._messages:
            if msg.height_hint is None:
                continue
            if scale is None:
                msg.height_hint = None
            else:
                # Never lift a hidden row's sub-floor hint up to the floor.
                floor = min(MIN_HEIGHT_HINT, msg.height_hint)
                msg.height_hint = max(floor, round(msg.height_hint * scale))

    @staticmethod
    def estimate_height(message: MessageData) -> int:
        """Return the best available row estimate for a message."""
        if message.height_hint is None:
            return DEFAULT_HEIGHT_HINT
        return max(0, message.height_hint)

    def range_height(self, start: int, end: int) -> int:
        """Estimate rows in `[start:end]`.

        Returns:
            Estimated row count in the range.
        """
        bounded_start = max(0, min(start, len(self._messages)))
        bounded_end = max(bounded_start, min(end, len(self._messages)))
        return sum(
            self.estimate_height(msg)
            for msg in self._messages[bounded_start:bounded_end]
        )
