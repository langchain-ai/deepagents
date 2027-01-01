"""Unit tests for `MessageTimestampMiddleware`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from langchain.agents.middleware.types import AgentMiddleware, AgentState, ExtendedModelResponse, ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage, add_notification_metadata
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents import create_deep_agent
from deepagents.middleware import MessageTimestampMiddleware
from deepagents.middleware._message_eviction import _build_evicted_tool_message
from deepagents.middleware.timestamps import format_turn_context_tag, get_message_timestamp

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.outputs import ChatResult
    from langchain_core.runnables import RunnableConfig
    from langgraph.runtime import Runtime


class _SteppingClock:
    """Deterministic UTC clock advancing by one second per call."""

    def __init__(self, start: datetime) -> None:
        self._current = start

    def __call__(self) -> datetime:
        value = self._current
        self._current += timedelta(seconds=1)
        return value


def _make_request(messages: list[Any], *, state_messages: list[Any] | None = None) -> ModelRequest[Any]:
    return ModelRequest(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="ok")])),
        messages=messages,
        state={"messages": messages if state_messages is None else state_messages},
    )


def _recording_model(captured_inputs: list[list[BaseMessage]], *replies: str) -> GenericFakeChatModel:
    class _RecordingModel(GenericFakeChatModel):
        def bind_tools(self, tools: object, **kwargs: object) -> _RecordingModel:
            return self

        def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
            captured_inputs.append(list(messages))
            return super()._generate(messages, *args, **kwargs)

    return _RecordingModel(messages=iter([AIMessage(content=reply) for reply in replies]))


def test_format_turn_context_tag_utc_and_offset() -> None:
    assert format_turn_context_tag("2026-12-29T18:59:00.123Z") == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />'
    assert format_turn_context_tag("2026-12-29T18:59:00Z") == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />'
    assert format_turn_context_tag("2026-12-29T10:59:00.500-08:00") == '<turn_context timestamp="2026-12-29T10:59:00-08:00" day="Tuesday" />'
    assert format_turn_context_tag("not-a-timestamp") == '<turn_context timestamp="not-a-timestamp" />'


def test_wrap_model_call_stamps_only_trailing_human_messages_and_preserves_history() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    legacy_old = HumanMessage(content="days ago", id="h-old")
    ai_old = AIMessage(content="old reply", id="a-old")
    fresh = HumanMessage(content="now", id="h-new")

    provider_reply = AIMessage(content="reply", id="a-new", response_metadata={"created_at": 1798570740, "model_provider": "openai"})
    seen: list[ModelRequest[Any]] = []

    def handler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(req)
        return ModelResponse(result=[provider_reply], structured_response={"answer": "reply"})

    res = mw.wrap_model_call(_make_request([legacy_old, ai_old, fresh]), handler)

    # Historical unstamped HumanMessage before the last AIMessage is left untouched.
    assert seen[0].messages[0] is legacy_old
    assert seen[0].messages[0].content == "days ago"
    assert get_message_timestamp(seen[0].messages[0]) is None

    # Trailing unstamped HumanMessage is stamped and rendered on its first model call.
    assert seen[0].messages[2].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nnow'
    assert get_message_timestamp(seen[0].messages[2]) == "2026-12-29T18:59:00.000Z"
    assert get_message_timestamp(fresh) is None

    # The response writes an unrendered human message and stamps the AIMessage.
    assert isinstance(res, ExtendedModelResponse)
    assert res.model_response.result[0].response_metadata == {"created_at": "2026-12-29T18:59:01.000Z", "model_provider": "openai"}
    assert res.model_response.structured_response == {"answer": "reply"}
    assert isinstance(provider_reply.response_metadata["created_at"], int)
    assert res.command is not None
    assert isinstance(res.command.update, dict)
    [stored] = res.command.update["messages"]
    assert stored.id == "h-new"
    assert stored.content == "now"
    assert get_message_timestamp(stored) == "2026-12-29T18:59:00.000Z"


def test_wrap_model_call_skips_synthetic_messages_and_tags_notifications() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    user = HumanMessage(content="run skill", id="h-1")
    pinned = HumanMessage(
        content='<skill name="crm" path="/skills/crm/SKILL.md">\nBody\n</skill>',
        id="h-skill",
        additional_kwargs={"lc_source": "pinned_skill", "skill": {"name": "crm"}},
    )
    media = HumanMessage(
        content=[{"type": "text", "text": "frame"}],
        id="h-media",
        additional_kwargs={"read_file_media_result": True},
    )
    summary = add_notification_metadata(HumanMessage(content="summary", id="h-sum"), source="summarization")
    notif = add_notification_metadata(HumanMessage(content="subagent done", id="h-notif"), source="async_subagent")

    seen: list[ModelRequest[Any]] = []

    def handler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(req)
        return ModelResponse(result=[AIMessage(content="ok")])

    res = mw.wrap_model_call(_make_request([summary, user, pinned, media, notif]), handler)
    sent = seen[0].messages

    assert sent[0] is summary
    assert sent[1].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nrun skill'
    assert sent[2] is pinned
    assert sent[3] is media
    assert sent[4].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nsubagent done'

    assert isinstance(res, ExtendedModelResponse)
    assert res.command is not None
    assert isinstance(res.command.update, dict)
    assert {m.id: get_message_timestamp(m) for m in res.command.update["messages"]} == {
        "h-1": "2026-12-29T18:59:00.000Z",
        "h-notif": "2026-12-29T18:59:00.000Z",
    }


def test_wrap_model_call_renders_human_messages_and_stamps_ai_response() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    human_str = HumanMessage(content="what time is it?", id="h-1", response_metadata={"created_at": "2026-12-29T18:59:00.123Z"})
    human_blocks = HumanMessage(
        content=[{"type": "text", "text": "describe this"}],
        id="h-2",
        response_metadata={"created_at": "2026-12-29T19:00:00Z"},
    )
    ai_prev = AIMessage(content="hi", id="a-1", response_metadata={"created_at": "2026-12-29T18:59:05Z"})
    tool_prev = ToolMessage(content="result", tool_call_id="tc-1", id="t-1", response_metadata={"created_at": "2026-12-29T18:59:06Z"})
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
        {"type": "text", "text": '<turn_context timestamp="2026-12-29T19:00:00Z" day="Tuesday" />'},
        {"type": "text", "text": "describe this"},
    ]

    # Returned AIMessage is stamped and no unnecessary state command is emitted.
    assert isinstance(result, ModelResponse)
    assert get_message_timestamp(result.result[0]) == "2026-12-29T18:59:00.000Z"


@pytest.mark.parametrize("content_blocks", [False, True])
def test_wrap_model_call_idempotent_and_respects_include_in_prompt_false(*, content_blocks: bool) -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw_prompt = MessageTimestampMiddleware(clock=clock, include_in_prompt=True)
    mw_silent = MessageTimestampMiddleware(clock=clock, include_in_prompt=False)

    tag = '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />'
    already_prefixed = HumanMessage(
        content=[{"type": "text", "text": tag}, {"type": "text", "text": "hello"}] if content_blocks else f"{tag}\nhello",
        response_metadata={"created_at": "2026-12-29T18:59:00Z"},
    )
    plain = HumanMessage(content="hello", response_metadata={"created_at": "2026-12-29T18:59:00Z"})

    captured: list[ModelRequest[Any]] = []

    def handler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        captured.append(req)
        return ModelResponse(result=[AIMessage(content="ok", response_metadata={"created_at": "2026-12-29T18:00:00Z"})])

    res1 = mw_prompt.wrap_model_call(_make_request([already_prefixed]), handler)
    assert captured[-1].messages[0] is already_prefixed
    # Existing AIMessage timestamp is preserved.
    assert isinstance(res1, ModelResponse)
    assert get_message_timestamp(res1.result[0]) == "2026-12-29T18:00:00Z"

    mw_silent.wrap_model_call(_make_request([plain]), handler)
    assert captured[-1].messages[0] is plain


def test_wrap_model_call_preserves_inner_middleware_command() -> None:
    class _AppendNotice(AgentMiddleware):
        def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ExtendedModelResponse:
            notice = HumanMessage(content="notice", id="notice")
            return ExtendedModelResponse(model_response=handler(request), command=Command(update={"messages": [notice]}))

    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    agent = create_deep_agent(
        model=_recording_model([], "reply"),
        middleware=[MessageTimestampMiddleware(clock=clock), _AppendNotice()],
    )
    result = agent.invoke({"messages": [HumanMessage(content="original", id="h-1")]})

    human, reply, notice = result["messages"]
    assert human.content == "original"
    assert notice.content == "notice"
    assert get_message_timestamp(human) == "2026-12-29T18:59:00.000Z"
    assert get_message_timestamp(reply) == "2026-12-29T18:59:01.000Z"


def test_wrap_tool_call_stamps_tool_message_and_command() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    tool_msg = ToolMessage(content="ok", tool_call_id="1")
    stamped = mw.wrap_tool_call(None, lambda _req: tool_msg)
    assert isinstance(stamped, ToolMessage)
    assert get_message_timestamp(stamped) == "2026-12-29T18:59:00.000Z"
    assert get_message_timestamp(tool_msg) is None

    pre_stamped = ToolMessage(content="ok", tool_call_id="2", response_metadata={"created_at": "2026-12-29T12:00:00Z"})
    same = mw.wrap_tool_call(None, lambda _req: pre_stamped)
    assert same is pre_stamped

    cmd = Command(update={"messages": [ToolMessage(content="from cmd", tool_call_id="3")], "other": True})
    stamped_cmd = mw.wrap_tool_call(None, lambda _req: cmd)
    assert isinstance(stamped_cmd, Command)
    assert isinstance(stamped_cmd.update, dict)
    assert stamped_cmd.update["other"] is True
    assert get_message_timestamp(stamped_cmd.update["messages"][0]) == "2026-12-29T18:59:01.000Z"


def test_evicted_tool_message_preserves_timestamp() -> None:
    original = ToolMessage(
        content="huge output", tool_call_id="tc-1", name="read_file", id="t-1", response_metadata={"created_at": "2026-12-29T18:59:00.000Z"}
    )
    evicted = _build_evicted_tool_message(original, "offloaded preview")
    assert evicted.content == "offloaded preview"
    assert get_message_timestamp(evicted) == "2026-12-29T18:59:00.000Z"


async def test_async_hooks_stamp_and_render() -> None:
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    mw = MessageTimestampMiddleware(clock=clock)

    human = HumanMessage(content="async hi", id="h-async")
    seen: list[ModelRequest[Any]] = []

    async def ahandler(req: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(req)
        return ModelResponse(result=[AIMessage(content="async reply")])

    res = await mw.awrap_model_call(_make_request([human]), ahandler)
    assert seen[0].messages[0].content == '<turn_context timestamp="2026-12-29T18:59:00Z" day="Tuesday" />\nasync hi'
    assert isinstance(res, ExtendedModelResponse)
    assert get_message_timestamp(res.model_response.result[0]) == "2026-12-29T18:59:01.000Z"
    assert res.command is not None
    assert isinstance(res.command.update, dict)
    [stored] = res.command.update["messages"]
    assert stored.content == "async hi"
    assert get_message_timestamp(stored) == "2026-12-29T18:59:00.000Z"

    async def atool(_req: object) -> ToolMessage:
        return ToolMessage(content="async tool", tool_call_id="tc-async")

    tool_res = await mw.awrap_tool_call(None, atool)  # type: ignore[arg-type]
    assert isinstance(tool_res, ToolMessage)
    assert get_message_timestamp(tool_res) == "2026-12-29T18:59:02.000Z"


@pytest.mark.parametrize("enabled", [False, True])
def test_create_deep_agent_timestamps_are_opt_in(*, enabled: bool) -> None:
    captured_inputs: list[list[BaseMessage]] = []

    model = _recording_model(captured_inputs, "done")
    agent = create_deep_agent(model=model, middleware=[MessageTimestampMiddleware()] if enabled else None)
    result = agent.invoke({"messages": [HumanMessage(content="hello")]})

    messages = result["messages"]
    assert isinstance(messages[0], HumanMessage)
    assert isinstance(messages[1], AIMessage)
    assert (get_message_timestamp(messages[0]) is not None) == enabled
    assert (get_message_timestamp(messages[1]) is not None) == enabled
    assert messages[0].content == "hello"
    human_seen = [m for m in captured_inputs[0] if isinstance(m, HumanMessage)]
    assert len(human_seen) == 1
    if enabled:
        assert str(human_seen[0].content).startswith("<turn_context timestamp=")
        assert str(human_seen[0].content).endswith("\nhello")
    else:
        assert human_seen[0].content == "hello"


def test_before_model_injected_human_message_stamped_on_first_call_and_stable() -> None:
    captured_inputs: list[list[BaseMessage]] = []

    class _NoticeInjector(AgentMiddleware):
        def __init__(self) -> None:
            super().__init__()
            self._injected = False

        def before_model(self, state: AgentState[Any], runtime: Runtime[Any]) -> dict[str, Any] | None:
            if self._injected:
                return None
            self._injected = True
            return {"messages": [HumanMessage(content="injected notice", id="notice-1")]}

    model = _recording_model(captured_inputs, "reply 1", "reply 2")
    agent = create_deep_agent(model=model, middleware=[MessageTimestampMiddleware(), _NoticeInjector()], checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "inject-test"}}

    agent.invoke({"messages": [HumanMessage(content="turn 1", id="u-1")]}, config)
    agent.invoke({"messages": [HumanMessage(content="turn 2", id="u-2")]}, config)

    checkpoint_messages = agent.get_state(config).values["messages"]
    stored_notice = next(m for m in checkpoint_messages if m.id == "notice-1")
    assert stored_notice.content == "injected notice"

    # Notice injected by user `before_model` was stamped on call 1 and stayed byte-identical on call 2.
    call1_notice = next(m for m in captured_inputs[0] if isinstance(m, HumanMessage) and m.id == "notice-1")
    call2_notice = next(m for m in captured_inputs[1] if isinstance(m, HumanMessage) and m.id == "notice-1")
    assert str(call1_notice.content).startswith("<turn_context timestamp=")
    assert str(call1_notice.content).endswith("\ninjected notice")
    assert call1_notice == call2_notice
    assert stored_notice.response_metadata["created_at"] == call1_notice.response_metadata["created_at"]


async def test_timestamp_and_filesystem_eviction_survive_checkpoint_replay() -> None:
    captured_inputs: list[list[BaseMessage]] = []
    clock = _SteppingClock(datetime(2026, 12, 29, 18, 59, 0, tzinfo=UTC))
    agent = create_deep_agent(
        model=_recording_model(captured_inputs, "first", "second"),
        middleware=[MessageTimestampMiddleware(clock=clock)],
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "evicted-timestamp"}}
    content = "word " * 80_000
    await agent.ainvoke({"messages": [HumanMessage(content=content, id="evicted")]}, config)
    checkpoint = await agent.aget_state(config)
    stored = next(m for m in checkpoint.values["messages"] if m.id == "evicted")
    assert stored.additional_kwargs["lc_evicted_to"]
    assert stored.content == content
    assert get_message_timestamp(stored) == "2026-12-29T18:59:00.000Z"

    await agent.ainvoke({"messages": [HumanMessage(content="follow-up")]}, config)
    first, second = (next(m for m in messages if m.id == "evicted") for messages in captured_inputs)
    assert len(str(first.content)) < len(content)
    assert str(first.content).startswith(format_turn_context_tag("2026-12-29T18:59:00.000Z"))
    assert first == second
