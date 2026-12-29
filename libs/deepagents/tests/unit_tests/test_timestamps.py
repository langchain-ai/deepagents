"""Unit tests for `MessageTimestampMiddleware`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import ExtendedModelResponse, ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command

from deepagents import create_deep_agent
from deepagents.middleware import MessageTimestampMiddleware
from deepagents.middleware.timestamps import format_turn_context_tag, get_message_timestamp

if TYPE_CHECKING:
    from langchain_core.outputs import ChatResult


class _SteppingClock:
    """Deterministic UTC clock advancing by one second per call."""

    def __init__(self, start: datetime) -> None:
        self._current = start

    def __call__(self) -> datetime:
        value = self._current
        self._current += timedelta(seconds=1)
        return value


def _make_request(messages: list[Any]) -> ModelRequest[Any]:
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="ok")])),
        messages=messages,
    )


def test_format_turn_context_tag_utc_and_offset() -> None:
    assert format_turn_context_tag("2026-12-29T18:59:00.123Z") == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />'
    assert format_turn_context_tag("2026-12-29T18:59:00Z") == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />'
    assert format_turn_context_tag("2026-12-29T10:59:00.500-08:00") == '<turn_context timestamp="2026-12-29T10:59:00-08:00" day="Tuesday" />'
    assert format_turn_context_tag("not-a-timestamp") == '<turn_context timestamp="not-a-timestamp" />'


def test_before_model_stamps_unstamped_human_messages_and_preserves_existing() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    existing = HumanMessage(content="earlier", id="h-1", timestamp="2026-12-29T10:00:00Z")
    fresh = HumanMessage(content="now", id="h-2")
    ai = AIMessage(content="reply", id="a-1")

    update = mw.before_model({"messages": [existing, ai, fresh]}, None)  # type: ignore[arg-type]
    assert update is not None
    assert len(update["messages"]) == 1
    stamped = update["messages"][0]
    assert isinstance(stamped, HumanMessage)
    assert stamped.id == "h-2"
    assert get_message_timestamp(stamped) == "2026-12-29T18:59:00.000Z"
    assert get_message_timestamp(fresh) is None

    # Second call with already-stamped messages is a no-op.
    assert mw.before_model({"messages": [existing, ai, stamped]}, None) is None  # type: ignore[arg-type]

    # Mid-run steered HumanMessage gets stamped without changing earlier timestamps.
    steered = HumanMessage(content="follow up", id="h-3")
    update2 = mw.before_model({"messages": [existing, ai, stamped, steered]}, None)  # type: ignore[arg-type]
    assert update2 is not None
    assert [m.id for m in update2["messages"]] == ["h-3"]
    assert get_message_timestamp(update2["messages"][0]) == "2026-12-29T18:59:01.000Z"


def test_before_model_falls_back_to_replace_all_when_id_missing() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    no_id = HumanMessage(content="hi", id=None)
    update = mw.before_model({"messages": [no_id]}, None)  # type: ignore[arg-type]
    assert update is not None
    assert isinstance(update["messages"][0], RemoveMessage)
    assert update["messages"][0].id == REMOVE_ALL_MESSAGES
    assert get_message_timestamp(update["messages"][1]) == "2026-12-29T18:59:00.000Z"


def test_wrap_model_call_renders_human_messages_and_stamps_ai_response() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    human_str = HumanMessage(content="what time is it?", id="h-1", timestamp="2026-12-29T18:59:00.123Z")
    human_blocks = HumanMessage(
        content=[{"type": "text", "text": "describe this"}],
        id="h-2",
        timestamp="2026-12-29T19:00:00Z",
    )
    ai_prev = AIMessage(content="hi", id="a-1", timestamp="2026-12-29T18:59:05Z")
    tool_prev = ToolMessage(content="result", tool_call_id="tc-1", id="t-1", timestamp="2026-12-29T18:59:06Z")
    sys_msg = SystemMessage(content="system")

    seen_requests: list[ModelRequest[Any]] = []

    def handler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_requests.append(req)
        return ModelResponse(result=[AIMessage(content="answer")])

    result = mw.wrap_model_call(_make_request([sys_msg, human_str, ai_prev, tool_prev, human_blocks]), handler)

    # Stored messages are never mutated.
    assert human_str.content == "what time is it?"
    assert human_blocks.content == [{"type": "text", "text": "describe this"}]

    sent = seen_requests[0].messages
    assert sent[0] is sys_msg
    assert sent[1].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nwhat time is it?'
    assert sent[2] is ai_prev
    assert sent[3] is tool_prev
    assert sent[4].content == [
        {"type": "text", "text": "describe this"},
        {"type": "text", "text": '<turn_context timestamp="2026-12-29T19:00:00Z" day="Tuesday" />'},
    ]

    # Returned AIMessage is stamped.
    assert isinstance(result, ModelResponse)
    assert get_message_timestamp(result.result[0]) == "2026-12-29T18:59:00.000Z"


def test_wrap_model_call_idempotent_and_respects_include_in_prompt_false() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw_prompt = MessageTimestampMiddleware(clock=clock, include_in_prompt=True)
    mw_silent = MessageTimestampMiddleware(clock=clock, include_in_prompt=False)

    already_prefixed = HumanMessage(
        content='<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nhello',
        timestamp="2026-12-29T18:59:00Z",
    )
    plain = HumanMessage(content="hello", timestamp="2026-12-29T18:59:00Z")

    captured: list[ModelRequest[Any]] = []

    def handler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        captured.append(req)
        return ModelResponse(result=[AIMessage(content="ok", timestamp="2026-12-29T18:00:00Z")])

    res1 = mw_prompt.wrap_model_call(_make_request([already_prefixed]), handler)
    assert captured[-1].messages[0] is already_prefixed
    # Existing AIMessage timestamp is preserved.
    assert isinstance(res1, ModelResponse)
    assert get_message_timestamp(res1.result[0]) == "2026-12-29T18:00:00Z"

    mw_silent.wrap_model_call(_make_request([plain]), handler)
    assert captured[-1].messages[0] is plain


def test_wrap_model_call_stamps_extended_model_response() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    def handler(_req: ModelRequest[Any]) -> ExtendedModelResponse[Any]:
        return ExtendedModelResponse(
            model_response=ModelResponse(result=[AIMessage(content="hi")]),
            command=Command(update={"extra": 1}),
        )

    res = mw.wrap_model_call(_make_request([]), handler)  # type: ignore[arg-type]
    assert isinstance(res, ExtendedModelResponse)
    assert get_message_timestamp(res.model_response.result[0]) == "2026-12-29T18:59:00.000Z"
    assert res.command is not None
    assert res.command.update == {"extra": 1}


def test_wrap_tool_call_stamps_tool_message_and_command() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    tool_msg = ToolMessage(content="ok", tool_call_id="1")
    stamped = mw.wrap_tool_call(None, lambda _req: tool_msg)
    assert isinstance(stamped, ToolMessage)
    assert get_message_timestamp(stamped) == "2026-12-29T18:59:00.000Z"
    assert get_message_timestamp(tool_msg) is None

    pre_stamped = ToolMessage(content="ok", tool_call_id="2", timestamp="2026-12-29T12:00:00Z")
    same = mw.wrap_tool_call(None, lambda _req: pre_stamped)
    assert same is pre_stamped

    cmd = Command(update={"messages": [ToolMessage(content="from cmd", tool_call_id="3")], "other": True})
    stamped_cmd = mw.wrap_tool_call(None, lambda _req: cmd)
    assert isinstance(stamped_cmd, Command)
    assert isinstance(stamped_cmd.update, dict)
    assert stamped_cmd.update["other"] is True
    assert get_message_timestamp(stamped_cmd.update["messages"][0]) == "2026-12-29T18:59:01.000Z"


async def test_async_hooks_stamp_and_render() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    human = HumanMessage(content="async hi", id="h-async")
    update = await mw.abefore_model({"messages": [human]}, None)  # type: ignore[arg-type]
    assert update is not None
    stamped_human = update["messages"][0]
    assert get_message_timestamp(stamped_human) == "2026-12-29T18:59:00.000Z"

    seen: list[ModelRequest[Any]] = []

    async def ahandler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(req)
        return ModelResponse(result=[AIMessage(content="async reply")])

    res = await mw.awrap_model_call(_make_request([stamped_human]), ahandler)
    assert seen[0].messages[0].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nasync hi'
    assert isinstance(res, ModelResponse)
    assert get_message_timestamp(res.result[0]) == "2026-12-29T18:59:01.000Z"

    async def atool(_req: object) -> ToolMessage:
        return ToolMessage(content="async tool", tool_call_id="tc-async")

    tool_res = await mw.awrap_tool_call(None, atool)  # type: ignore[arg-type]
    assert isinstance(tool_res, ToolMessage)
    assert get_message_timestamp(tool_res) == "2026-12-29T18:59:02.000Z"


def test_create_deep_agent_stamps_and_renders_by_default() -> None:
    captured_inputs: list[list[BaseMessage]] = []

    class _RecordingModel(GenericFakeChatModel):
        def bind_tools(self, tools: object, **kwargs: object) -> _RecordingModel:
            return self

        def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
            captured_inputs.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    model = _RecordingModel(messages=iter([AIMessage(content="done")]))
    agent = create_deep_agent(model=model)
    result = agent.invoke({"messages": [HumanMessage(content="hello")]})

    messages = result["messages"]
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert get_message_timestamp(messages[0]) is not None
    assert get_message_timestamp(messages[1]) is not None
    # State content stays clean while the model saw the rendered tag.
    assert messages[0].content == "hello"
    human_seen = [m for m in captured_inputs[0] if isinstance(m, HumanMessage)]
    assert len(human_seen) == 1
    assert str(human_seen[0].content).startswith("<turn_context timestamp=")
    assert str(human_seen[0].content).endswith("\nhello")
