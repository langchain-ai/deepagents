"""A host asks for compaction on the next model call through thread state."""

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest
from langchain.agents.middleware.types import AgentMiddleware, AgentState, ExtendedModelResponse, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from deepagents import create_deep_agent
from deepagents.middleware.summarization import (
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_REQUESTED_KEY,
    SummarizationMiddleware,
)
from tests.unit_tests.chat_model import GenericFakeChatModel
from tests.unit_tests.middleware.test_summarization_middleware import MockBackend, make_mock_model, make_mock_runtime

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig

_TAIL = "x" * 2000


def _count(messages: list[AnyMessage], *, tools: list | None = None) -> int:
    """Deterministic units, including system text and tool schemas."""
    return sum(len(str(message.content)) for message in messages) + len(str(tools or ""))


def _request(*, requested: bool | None) -> ModelRequest:
    """A thread far below its trigger and its model's input budget."""
    model = make_mock_model("summary")
    model.profile = {"max_input_tokens": 1_000_000}
    messages = [
        HumanMessage(content="old context " * 100, id="old"),
        AIMessage(content="old answer", id="answer"),
        HumanMessage(content="run the tool", id="user"),
        AIMessage(content="", tool_calls=[{"id": "call", "name": "search", "args": {}}], id="ai"),
        ToolMessage(content=_TAIL, tool_call_id="call", id="result"),
    ]
    state: dict[str, object] = {"messages": messages}
    if requested is not None:
        state[SUMMARIZATION_REQUESTED_KEY] = requested
    return ModelRequest(model=model, messages=messages, state=cast("AgentState", state), runtime=make_mock_runtime())


def _middleware(request: ModelRequest, backend: MockBackend, *, keep: int = 3) -> SummarizationMiddleware:
    return SummarizationMiddleware(model=request.model, backend=backend, trigger=("messages", 100), keep=("messages", keep), token_counter=_count)


async def _invoke(
    middleware: SummarizationMiddleware,
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
    *,
    asynchronous: bool,
) -> ModelResponse | ExtendedModelResponse:
    if asynchronous:

        async def async_handler(current: ModelRequest) -> ModelResponse:
            return handler(current)

        return await middleware.awrap_model_call(request, async_handler)
    return middleware.wrap_model_call(request, handler)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_compacts_a_thread_below_its_trigger(*, asynchronous: bool) -> None:
    request = _request(requested=True)
    backend = MockBackend()
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, backend), request, handler, asynchronous=asynchronous)

    assert len(sent) == 1
    assert [message.id for message in sent[0].messages[1:]] == ["user", "ai", "result"]
    assert "summary" in str(sent[0].messages[0].content)
    assert isinstance(result, ExtendedModelResponse)
    update = result.command.update
    assert update[SUMMARIZATION_EVENT_KEY]["cutoff_message_id"] == "user"
    assert update[SUMMARIZATION_REQUESTED_KEY] is False


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_keeps_the_newest_tool_result_inline(*, asynchronous: bool) -> None:
    request = _request(requested=True)
    backend = MockBackend()
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, backend), request, handler, asynchronous=asynchronous)

    assert sent[0].messages[-1].content == _TAIL
    assert isinstance(result, ExtendedModelResponse)
    assert "messages" not in result.command.update


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_with_nothing_to_cut_sends_the_thread_and_is_cleared(*, asynchronous: bool) -> None:
    request = _request(requested=True)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend(), keep=100), request, handler, asynchronous=asynchronous)

    assert len(sent) == 1
    assert [message.id for message in sent[0].messages] == ["old", "answer", "user", "ai", "result"]
    assert isinstance(result, ExtendedModelResponse)
    assert result.command.update == {SUMMARIZATION_REQUESTED_KEY: False}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("requested", [None, False])
async def test_thread_without_a_request_is_sent_unchanged(*, asynchronous: bool, requested: bool | None) -> None:
    request = _request(requested=requested)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend()), request, handler, asynchronous=asynchronous)

    assert [message.id for message in sent[0].messages] == ["old", "answer", "user", "ai", "result"]
    assert not isinstance(result, ExtendedModelResponse)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_compacts_a_thread_that_was_compacted_before(*, asynchronous: bool) -> None:
    first = _request(requested=True)
    backend = MockBackend()

    def handler(current: ModelRequest) -> ModelResponse:  # noqa: ARG001
        return ModelResponse(result=[AIMessage(content="done")])

    earlier = await _invoke(_middleware(first, backend), first, handler, asynchronous=asynchronous)
    assert isinstance(earlier, ExtendedModelResponse)
    messages = [
        *first.messages,
        AIMessage(content="done", id="done"),
        HumanMessage(content="a later question", id="later"),
        AIMessage(content="a later answer", id="later-answer"),
        HumanMessage(content="the newest question", id="newest"),
    ]
    state = {"messages": messages, **earlier.command.update, SUMMARIZATION_REQUESTED_KEY: True}
    resumed = first.override(messages=messages, state=cast("AgentState", state))
    sent: list[ModelRequest] = []

    def recording(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(resumed, backend), resumed, recording, asynchronous=asynchronous)

    assert [message.id for message in sent[0].messages[1:]] == ["later", "later-answer", "newest"]
    assert isinstance(result, ExtendedModelResponse)
    update = result.command.update
    assert update[SUMMARIZATION_EVENT_KEY]["cutoff_message_id"] == "later"
    assert update[SUMMARIZATION_REQUESTED_KEY] is False


class _RequestCompaction(AgentMiddleware):
    """A host policy that asks for compaction when a run starts."""

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, bool]:
        return {SUMMARIZATION_REQUESTED_KEY: True}


def test_host_middleware_request_compacts_the_first_model_call_of_a_run() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="the summary"), AIMessage(content="done")]))
    agent = create_deep_agent(model=model, middleware=[_RequestCompaction()], checkpointer=InMemorySaver())
    history: list[AnyMessage] = []
    for turn in range(6):
        history += [HumanMessage(content=f"question {turn}"), AIMessage(content=f"answer {turn}")]
    history.append(HumanMessage(content="latest question"))
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}

    result = agent.invoke({"messages": history}, config)

    assert result["messages"][-1].content == "done"
    values = agent.get_state(config).values
    assert "the summary" in str(values[SUMMARIZATION_EVENT_KEY]["summary_message"].content)
    assert values[SUMMARIZATION_REQUESTED_KEY] is False
    assert [message.content for message in values["messages"][:-1]] == [message.content for message in history]
