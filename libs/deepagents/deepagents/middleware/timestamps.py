"""Middleware that stamps message timestamps into state and renders them for the model."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypeVar

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ExtendedModelResponse,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    ResponseT,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.runtime import Runtime

_TURN_CONTEXT_PREFIX = "<turn_context "
_SKIPPED_HUMAN_SOURCES = frozenset({"pinned_skill", "summarization"})
_MessageT = TypeVar("_MessageT", bound=BaseMessage)


def _default_clock() -> datetime:
    """Return the current UTC instant."""
    return datetime.now(UTC)


def _format_utc_iso(instant: datetime) -> str:
    """Format a `datetime` as an RFC 3339 / ISO-8601 UTC string with millisecond precision."""
    utc_dt = instant.replace(tzinfo=UTC) if instant.tzinfo is None else instant.astimezone(UTC)
    return utc_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def get_message_timestamp(message: BaseMessage) -> str | None:
    """Read a non-empty string timestamp from `response_metadata`."""
    value = message.response_metadata.get("created_at")
    return value if isinstance(value, str) and value else None


def _with_timestamp(message: _MessageT, timestamp: str) -> _MessageT:
    """Return a copy of `message` with `response_metadata.created_at` set."""
    return message.model_copy(update={"response_metadata": {**message.response_metadata, "created_at": timestamp}})


def format_turn_context_tag(timestamp: str) -> str:
    """Render a deterministic `<turn_context ... />` tag from an ISO-8601 timestamp string.

    Args:
        timestamp: Message timestamp string (typically RFC 3339 / ISO-8601).

    Returns:
        Compact XML tag carrying the second-precision timestamp and weekday name.
    """
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError:
        escaped = timestamp.replace('"', "&quot;")
        return f'<turn_context timestamp="{escaped}" />'

    rendered_ts = parsed.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    day = parsed.strftime("%A")
    return f'<turn_context timestamp="{rendered_ts}" day="{day}" />'


def _has_turn_context_tag(content: str | list[str | dict[Any, Any]]) -> bool:
    """Return whether `content` already contains a `<turn_context ` tag."""
    if isinstance(content, str):
        return content.startswith(_TURN_CONTEXT_PREFIX)
    if isinstance(content, list) and content:
        last = content[-1]
        if isinstance(last, str):
            return last.startswith(_TURN_CONTEXT_PREFIX)
        if isinstance(last, dict) and last.get("type") == "text":
            text = last.get("text")
            return isinstance(text, str) and text.startswith(_TURN_CONTEXT_PREFIX)
    return False


def _is_skipped_human_message(message: HumanMessage) -> bool:
    """Return whether a synthetic `HumanMessage` should bypass timestamping and rendering."""
    kwargs = message.additional_kwargs
    if kwargs.get("read_file_media_result") or kwargs.get("skill"):
        return True
    return kwargs.get("lc_source") in _SKIPPED_HUMAN_SOURCES


def _render_human_message(message: HumanMessage) -> HumanMessage:
    """Return a copy of `message` carrying its `<turn_context ... />` tag."""
    if _is_skipped_human_message(message):
        return message
    timestamp = get_message_timestamp(message)
    if timestamp is None or _has_turn_context_tag(message.content):
        return message

    tag = format_turn_context_tag(timestamp)
    content = message.content
    if isinstance(content, str):
        new_content: str | list[str | dict[Any, Any]] = f"{tag}\n{content}" if content else tag
    elif isinstance(content, list):
        new_content = [*content, {"type": "text", "text": tag}]
    else:
        return message
    return message.model_copy(update={"content": new_content})


def _stamp_message_sequence(
    messages: list[_MessageT],
    *,
    matches: Callable[[_MessageT], bool],
    clock: Callable[[], str],
) -> tuple[list[_MessageT], str | None]:
    """Stamp matching messages with one lazily generated timestamp."""
    timestamp: str | None = None
    stamped: list[_MessageT] = []
    for msg in messages:
        if matches(msg) and get_message_timestamp(msg) is None:
            if timestamp is None:
                timestamp = clock()
            stamped.append(_with_timestamp(msg, timestamp))
        else:
            stamped.append(msg)
    return stamped, timestamp


class _TimestampState(AgentState[ResponseT]):
    _pending_human_timestamps: NotRequired[Annotated[dict[str, str] | None, PrivateStateAttr]]


class MessageTimestampMiddleware(AgentMiddleware[_TimestampState[ResponseT], ContextT, ResponseT]):
    """Record `response_metadata.created_at` and render human turn times for the model.

    Timestamps are UTC ISO 8601 strings. Existing non-empty strings are preserved;
    numeric provider values are not treated as agent timestamps.

    - `wrap_model_call`: runs after all `before_model` hooks, stamps trailing unstamped
      `HumanMessage`s after the last `AIMessage` (leaving pre-existing unstamped
      checkpoint history untouched), projects each stamped `HumanMessage` into a
      deterministic `<turn_context ... />` prefix on request copies (leaving stored
      content untouched and keeping prompt-cache prefixes stable), stamps returned
      `AIMessage`s, and queues human timestamps for persistence.
    - `after_model`: applies queued timestamps to stored `HumanMessage`s after
      other model-call middleware state updates have been applied.
    - `wrap_tool_call`: stamps returned `ToolMessage`s (including those inside a
      `Command.update["messages"]`).
    """

    state_schema = _TimestampState

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    def __init__(
        self,
        *,
        include_in_prompt: bool = True,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the middleware.

        Args:
            include_in_prompt: Whether to prepend `<turn_context ... />` to
                `HumanMessage` copies sent to the model.
            clock: Callable returning the current UTC `datetime`.
        """
        super().__init__()
        self._include_in_prompt = include_in_prompt
        self._clock = clock or _default_clock

    def _now(self) -> str:
        """Return the current timestamp formatted as RFC 3339 / ISO-8601 UTC."""
        return _format_utc_iso(self._clock())

    def _prepare_request(
        self,
        request: ModelRequest[ContextT],
    ) -> tuple[ModelRequest[ContextT], dict[str, str]]:
        """Stamp trailing unstamped `HumanMessage`s and project `<turn_context />` tags."""
        messages = request.messages
        tail_start = next((idx + 1 for idx in range(len(messages) - 1, -1, -1) if isinstance(messages[idx], AIMessage)), 0)
        tail = messages[tail_start:]
        stamped_tail, timestamp = _stamp_message_sequence(
            tail,
            matches=lambda msg: isinstance(msg, HumanMessage) and not _is_skipped_human_message(msg),
            clock=self._now,
        )
        pending: dict[str, str] = {}
        if timestamp is not None:
            state_ids = {msg.id for msg in request.state.get("messages", [])}
            pending = {
                msg.id: timestamp
                for original, msg in zip(tail, stamped_tail, strict=True)
                if msg is not original and msg.id is not None and msg.id in state_ids
            }
            messages = [*messages[:tail_start], *stamped_tail]

        if self._include_in_prompt:
            rendered = [_render_human_message(msg) if isinstance(msg, HumanMessage) else msg for msg in messages]
            if any(new is not old for new, old in zip(rendered, messages, strict=True)):
                messages = rendered
        return (request if messages is request.messages else request.override(messages=messages)), pending

    def _stamp_model_response(self, response: ModelCallResult[ResponseT]) -> ModelCallResult[ResponseT]:
        """Stamp any unstamped `AIMessage`s returned by the model."""
        result: ModelCallResult[ResponseT] = response
        if isinstance(response, AIMessage):
            if get_message_timestamp(response) is None:
                result = _with_timestamp(response, self._now())
        elif isinstance(response, ModelResponse):
            stamped, timestamp = _stamp_message_sequence(
                response.result,
                matches=lambda msg: isinstance(msg, AIMessage),
                clock=self._now,
            )
            if timestamp is not None:
                result = ModelResponse(result=stamped, structured_response=response.structured_response)
        elif isinstance(response, ExtendedModelResponse):
            stamped_inner = self._stamp_model_response(response.model_response)
            if stamped_inner is not response.model_response and isinstance(stamped_inner, ModelResponse):
                result = ExtendedModelResponse(model_response=stamped_inner, command=response.command)
        return result

    def _finalize_model_response(
        self,
        response: ModelCallResult[ResponseT],
        pending: dict[str, str],
    ) -> ModelCallResult[ResponseT]:
        """Stamp returned `AIMessage`s and queue human timestamps, not prompt copies."""
        stamped = self._stamp_model_response(response)
        if not pending:
            return stamped

        update = {"_pending_human_timestamps": pending}
        if isinstance(stamped, AIMessage):
            stamped = ModelResponse(result=[stamped])
        if isinstance(stamped, ModelResponse):
            return ExtendedModelResponse(model_response=stamped, command=Command(update=update))
        if stamped.command is None:
            return ExtendedModelResponse(model_response=stamped.model_response, command=Command(update=update))
        if isinstance(stamped.command.update, Mapping) or stamped.command.update is None:
            return ExtendedModelResponse(
                model_response=stamped.model_response,
                command=replace(stamped.command, update={**(stamped.command.update or {}), **update}),
            )
        return stamped

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelCallResult[ResponseT]:
        """Stamp trailing `HumanMessage`s, render timestamps, and stamp returned `AIMessage`s."""
        prepared, pending = self._prepare_request(request)
        response = handler(prepared)
        return self._finalize_model_response(response, pending)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelCallResult[ResponseT]:
        """Stamp trailing `HumanMessage`s, render timestamps, and stamp returned `AIMessage`s (async)."""
        prepared, pending = self._prepare_request(request)
        response = await handler(prepared)
        return self._finalize_model_response(response, pending)

    def after_model(self, state: _TimestampState[ResponseT], runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002
        """Apply queued timestamps to the current state version of each message."""
        pending = state.get("_pending_human_timestamps")
        if not pending:
            return None
        messages = [
            _with_timestamp(msg, pending[msg.id])
            for msg in state["messages"]
            if isinstance(msg, HumanMessage)
            and msg.id is not None
            and msg.id in pending
            and not _is_skipped_human_message(msg)
            and get_message_timestamp(msg) is None
        ]
        return {"_pending_human_timestamps": None, "messages": messages} if messages else {"_pending_human_timestamps": None}

    async def aafter_model(self, state: _TimestampState[ResponseT], runtime: Runtime[ContextT]) -> dict[str, Any] | None:
        """Apply queued timestamps to current state messages (async)."""
        return self.after_model(state, runtime)

    def _stamp_tool_result(self, result: ToolMessage | Command[Any]) -> ToolMessage | Command[Any]:
        """Stamp unstamped `ToolMessage`s returned directly or inside a `Command`."""
        stamped_result: ToolMessage | Command[Any] = result
        if isinstance(result, ToolMessage):
            if get_message_timestamp(result) is None:
                stamped_result = _with_timestamp(result, self._now())
        elif isinstance(result, Command) and isinstance(result.update, Mapping) and "messages" in result.update:
            raw_messages = result.update["messages"]
            if isinstance(raw_messages, ToolMessage) and get_message_timestamp(raw_messages) is None:
                stamped_result = replace(result, update={**result.update, "messages": _with_timestamp(raw_messages, self._now())})
            elif isinstance(raw_messages, (list, tuple)):
                stamped, timestamp = _stamp_message_sequence(
                    list(raw_messages),
                    matches=lambda msg: isinstance(msg, ToolMessage),
                    clock=self._now,
                )
                if timestamp is not None:
                    stamped_result = replace(result, update={**result.update, "messages": stamped})
        return stamped_result

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Stamp returned `ToolMessage`s after tool execution."""
        return self._stamp_tool_result(handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Stamp returned `ToolMessage`s after tool execution (async)."""
        return self._stamp_tool_result(await handler(request))
