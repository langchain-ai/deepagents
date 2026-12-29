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
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

if TYPE_CHECKING:
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.runtime import Runtime

_TURN_CONTEXT_PREFIX = "<turn_context "
_MessageT = TypeVar("_MessageT", bound=BaseMessage)


def _default_clock() -> datetime:
    """Return the current UTC instant."""
    return datetime.now(UTC)


def _format_utc_iso(instant: datetime) -> str:
    """Format a `datetime` as an RFC 3339 / ISO-8601 UTC string with millisecond precision."""
    utc_dt = instant.replace(tzinfo=UTC) if instant.tzinfo is None else instant.astimezone(UTC)
    return utc_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def get_message_timestamp(message: BaseMessage) -> str | None:
    """Read the `timestamp` attribute from a message when present and non-empty."""
    value = getattr(message, "timestamp", None)
    return value if isinstance(value, str) and value else None


def _with_timestamp(message: _MessageT, timestamp: str) -> _MessageT:
    """Return a copy of `message` with `timestamp` set."""
    return message.model_copy(update={"timestamp": timestamp})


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


def _render_human_message(message: HumanMessage) -> HumanMessage:
    """Return a copy of `message` carrying its `<turn_context ... />` tag."""
    if message.additional_kwargs.get("read_file_media_result"):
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
    """Stamp `timestamp` onto unstamped messages in state and render `HumanMessage` times for the model.

    Stamps are applied once per message (never overwriting caller- or channel-supplied
    timestamps):

    - `before_model`: stamps unstamped `HumanMessage`s (including mid-run steered or
      injected messages) into state so every turn's time is frozen across tool loops.
    - `wrap_model_call`: projects each `HumanMessage`'s frozen `timestamp` into a
      deterministic `<turn_context ... />` prefix on request copies (leaving stored
      content untouched and keeping prompt-cache prefixes stable), and stamps returned
      `AIMessage`s.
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

    def _stamp_human_messages(self, state: AgentState[ResponseT]) -> dict[str, Any] | None:
        """Stamp any unstamped `HumanMessage`s in `state`."""
        messages: list[AnyMessage] = state.get("messages", [])
        if not messages:
            return None

        now: str | None = None
        updated_only: list[AnyMessage] = []
        all_messages: list[AnyMessage] = []

        for msg in messages:
            if isinstance(msg, HumanMessage) and get_message_timestamp(msg) is None:
                if now is None:
                    now = self._now()
                stamped = _with_timestamp(msg, now)
                updated_only.append(stamped)
                all_messages.append(stamped)
            else:
                all_messages.append(msg)

        if not updated_only:
            return None

        if all(msg.id is not None for msg in updated_only):
            return {"messages": updated_only}
        return {"messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *all_messages]}

    def before_model(self, state: AgentState[ResponseT], runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """Stamp unstamped `HumanMessage`s before the model runs."""
        return self._stamp_human_messages(state)

    async def abefore_model(self, state: AgentState[ResponseT], runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """Stamp unstamped `HumanMessage`s before the model runs (async)."""
        return self._stamp_human_messages(state)

    def _prepare_request(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        """Project `HumanMessage` timestamps onto copies for the model request."""
        if not self._include_in_prompt:
            return request

        rendered: list[AnyMessage] = []
        changed = False
        for msg in request.messages:
            if isinstance(msg, HumanMessage):
                updated = _render_human_message(msg)
                changed = changed or updated is not msg
                rendered.append(updated)
            else:
                rendered.append(msg)
        return request.override(messages=rendered) if changed else request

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

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelCallResult[ResponseT]:
        """Render `HumanMessage` timestamps on the request and stamp returned `AIMessage`s."""
        response = handler(self._prepare_request(request))
        return self._stamp_model_response(response)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelCallResult[ResponseT]:
        """Render `HumanMessage` timestamps on the request and stamp returned `AIMessage`s (async)."""
        response = await handler(self._prepare_request(request))
        return self._stamp_model_response(response)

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
