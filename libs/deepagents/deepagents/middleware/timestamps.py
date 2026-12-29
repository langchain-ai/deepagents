"""Middleware that stamps message timestamps into state and renders them for the model."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, TypeVar

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ExtendedModelResponse,
    ModelCallResult,
    ModelRequest,
    ModelResponse,
    ResponseT,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.types import Command

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest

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
    messages: list[BaseMessage],
    *,
    message_cls: type[BaseMessage],
    timestamp: str,
) -> tuple[list[BaseMessage], bool]:
    """Stamp any unstamped messages matching `message_cls` in a list."""
    changed = False
    stamped: list[BaseMessage] = []
    for msg in messages:
        if isinstance(msg, message_cls) and get_message_timestamp(msg) is None:
            stamped.append(_with_timestamp(msg, timestamp))
            changed = True
        else:
            stamped.append(msg)
    return stamped, changed


class MessageTimestampMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Record `response_metadata.created_at` and render human turn times for the model.

    Timestamps are UTC ISO 8601 strings. Existing non-empty strings are preserved;
    numeric provider values are not treated as agent timestamps.

    - `wrap_model_call`: runs after all `before_model` hooks, stamps trailing unstamped
      `HumanMessage`s after the last `AIMessage` (leaving pre-existing unstamped
      checkpoint history untouched), projects each stamped `HumanMessage` into a
      deterministic `<turn_context ... />` prefix on request copies (leaving stored
      content untouched and keeping prompt-cache prefixes stable), stamps returned
      `AIMessage`s, and persists newly stamped `HumanMessage`s back into state.
    - `wrap_tool_call`: stamps returned `ToolMessage`s (including those inside a
      `Command.update["messages"]`).
    """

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
    ) -> tuple[ModelRequest[ContextT], list[AnyMessage]]:
        """Stamp trailing unstamped `HumanMessage`s and project `<turn_context />` tags."""
        messages = request.messages
        if not messages:
            return request, []

        last_ai_idx = -1
        for idx, msg in enumerate(messages):
            if isinstance(msg, AIMessage):
                last_ai_idx = idx

        state_messages = request.state.get("messages", []) if isinstance(request.state, Mapping) else []
        state_message_ids = {msg.id for msg in state_messages if msg.id is not None}

        now: str | None = None
        stamped_for_state: list[AnyMessage] = []
        rendered: list[AnyMessage] = []
        changed = False

        for idx, msg in enumerate(messages):
            if isinstance(msg, HumanMessage):
                current = msg
                if idx > last_ai_idx and not _is_skipped_human_message(current) and get_message_timestamp(current) is None:
                    if now is None:
                        now = self._now()
                    current = _with_timestamp(current, now)
                    changed = True
                    if current.id is not None and current.id in state_message_ids:
                        stamped_for_state.append(current)
                if self._include_in_prompt:
                    projected = _render_human_message(current)
                    changed = changed or projected is not current
                    current = projected
                rendered.append(current)
            else:
                rendered.append(msg)

        prepared = request.override(messages=rendered) if changed else request
        return prepared, stamped_for_state

    def _stamp_model_response(self, response: ModelCallResult[ResponseT]) -> ModelCallResult[ResponseT]:
        """Stamp any unstamped `AIMessage`s returned by the model."""
        result: ModelCallResult[ResponseT] = response
        if isinstance(response, AIMessage):
            if get_message_timestamp(response) is None:
                result = _with_timestamp(response, self._now())
        elif isinstance(response, ModelResponse):
            stamped, changed = _stamp_message_sequence(
                response.result,
                message_cls=AIMessage,
                timestamp=self._now(),
            )
            if changed:
                result = ModelResponse(result=stamped, structured_response=response.structured_response)
        elif isinstance(response, ExtendedModelResponse):
            stamped_inner = self._stamp_model_response(response.model_response)
            if stamped_inner is not response.model_response and isinstance(stamped_inner, ModelResponse):
                result = ExtendedModelResponse(model_response=stamped_inner, command=response.command)
        return result

    def _finalize_model_response(
        self,
        response: ModelCallResult[ResponseT],
        stamped_for_state: list[AnyMessage],
    ) -> ModelCallResult[ResponseT]:
        """Stamp returned `AIMessage`s and persist newly stamped `HumanMessage`s."""
        stamped = self._stamp_model_response(response)
        if not stamped_for_state:
            return stamped

        if isinstance(stamped, AIMessage):
            return ExtendedModelResponse(
                model_response=ModelResponse(result=[stamped]),
                command=Command(update={"messages": stamped_for_state}),
            )
        if isinstance(stamped, ModelResponse):
            return ExtendedModelResponse(
                model_response=stamped,
                command=Command(update={"messages": stamped_for_state}),
            )
        if isinstance(stamped, ExtendedModelResponse):
            existing_cmd = stamped.command
            if existing_cmd is None:
                return ExtendedModelResponse(
                    model_response=stamped.model_response,
                    command=Command(update={"messages": stamped_for_state}),
                )
            if isinstance(existing_cmd.update, Mapping):
                existing_msgs = existing_cmd.update.get("messages")
                if isinstance(existing_msgs, (list, tuple)):
                    merged: list[AnyMessage] = [*stamped_for_state, *existing_msgs]
                elif isinstance(existing_msgs, BaseMessage):
                    merged = [*stamped_for_state, existing_msgs]
                else:
                    merged = stamped_for_state
                return ExtendedModelResponse(
                    model_response=stamped.model_response,
                    command=replace(existing_cmd, update={**existing_cmd.update, "messages": merged}),
                )
        return stamped

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelCallResult[ResponseT]:
        """Stamp trailing `HumanMessage`s, render timestamps, and stamp returned `AIMessage`s."""
        prepared, stamped_for_state = self._prepare_request(request)
        response = handler(prepared)
        return self._finalize_model_response(response, stamped_for_state)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelCallResult[ResponseT]:
        """Stamp trailing `HumanMessage`s, render timestamps, and stamp returned `AIMessage`s (async)."""
        prepared, stamped_for_state = self._prepare_request(request)
        response = await handler(prepared)
        return self._finalize_model_response(response, stamped_for_state)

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
                stamped, changed = _stamp_message_sequence(
                    list(raw_messages),
                    message_cls=ToolMessage,
                    timestamp=self._now(),
                )
                if changed:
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
