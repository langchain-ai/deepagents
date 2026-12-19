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
    CompactionPrompt,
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


def _request(*, requested: object, finished: bool = False) -> ModelRequest:
    """A thread far below its trigger and its model's input budget.

    A finished thread ends in the agent's final reply, as it does between turns.
    """
    model = make_mock_model("summary")
    model.profile = {"max_input_tokens": 1_000_000}
    messages: list[AnyMessage] = [
        HumanMessage(content="old context " * 100, id="old"),
        AIMessage(content="old answer", id="answer"),
        HumanMessage(content="run the tool", id="user"),
        AIMessage(content="", tool_calls=[{"id": "call", "name": "search", "args": {}}], id="ai"),
        ToolMessage(content=_TAIL, tool_call_id="call", id="result"),
    ]
    if finished:
        messages.append(AIMessage(content="final answer", id="final"))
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
    request = _request(requested="standalone")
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
    assert update[SUMMARIZATION_REQUESTED_KEY] is None


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_agent_prompt_request_summarizes_through_the_agent_request(*, asynchronous: bool) -> None:
    request = _request(requested="agent_prompt")
    backend = MockBackend()
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="shared summary" if len(sent) == 1 else "done")])

    result = await _invoke(_middleware(request, backend), request, handler, asynchronous=asynchronous)

    assert len(sent) == 2
    assert [message.id for message in sent[0].messages[:-1]] == ["old", "answer", "user", "ai", "result"]
    assert "shared summary" in str(sent[1].messages[0].content)
    assert [message.id for message in sent[1].messages[1:]] == ["user", "ai", "result"]
    assert isinstance(result, ExtendedModelResponse)
    assert result.command.update[SUMMARIZATION_REQUESTED_KEY] is None


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_standalone_request_on_a_finished_thread_ends_without_a_reply(*, asynchronous: bool) -> None:
    request = _request(requested="standalone", finished=True)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend()), request, handler, asynchronous=asynchronous)

    assert sent == []
    assert isinstance(result, ExtendedModelResponse)
    assert result.model_response.result == []
    update = result.command.update
    assert "summary" in str(update[SUMMARIZATION_EVENT_KEY]["summary_message"].content)
    assert update[SUMMARIZATION_REQUESTED_KEY] is None


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_agent_prompt_request_on_a_finished_thread_sends_only_the_summary_call(*, asynchronous: bool) -> None:
    request = _request(requested="agent_prompt", finished=True)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="shared summary")])

    result = await _invoke(_middleware(request, MockBackend()), request, handler, asynchronous=asynchronous)

    assert len(sent) == 1
    assert sent[0].messages[-2].id == "final"
    assert isinstance(result, ExtendedModelResponse)
    assert result.model_response.result == []
    assert "shared summary" in str(result.command.update[SUMMARIZATION_EVENT_KEY]["summary_message"].content)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_on_a_finished_thread_with_nothing_to_cut_makes_no_call(*, asynchronous: bool) -> None:
    request = _request(requested="standalone", finished=True)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend(), keep=100), request, handler, asynchronous=asynchronous)

    assert sent == []
    assert isinstance(result, ExtendedModelResponse)
    assert result.model_response.result == []
    assert result.command.update == {SUMMARIZATION_REQUESTED_KEY: None}


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_keeps_the_newest_tool_result_inline(*, asynchronous: bool) -> None:
    request = _request(requested="standalone")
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
    request = _request(requested="standalone")
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend(), keep=100), request, handler, asynchronous=asynchronous)

    assert len(sent) == 1
    assert [message.id for message in sent[0].messages] == ["old", "answer", "user", "ai", "result"]
    assert isinstance(result, ExtendedModelResponse)
    assert result.command.update == {SUMMARIZATION_REQUESTED_KEY: None}


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("finished", [False, True])
async def test_thread_without_a_request_is_sent_unchanged(*, asynchronous: bool, finished: bool) -> None:
    request = _request(requested=None, finished=finished)
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        return ModelResponse(result=[AIMessage(content="done")])

    result = await _invoke(_middleware(request, MockBackend()), request, handler, asynchronous=asynchronous)

    assert [message.id for message in sent[0].messages] == [message.id for message in request.messages]
    assert not isinstance(result, ExtendedModelResponse)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_with_an_unknown_prompt_is_rejected(*, asynchronous: bool) -> None:
    request = _request(requested=True)

    def handler(current: ModelRequest) -> ModelResponse:  # noqa: ARG001
        return ModelResponse(result=[AIMessage(content="done")])

    with pytest.raises(ValueError, match=SUMMARIZATION_REQUESTED_KEY):
        await _invoke(_middleware(request, MockBackend()), request, handler, asynchronous=asynchronous)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_request_compacts_a_thread_that_was_compacted_before(*, asynchronous: bool) -> None:
    first = _request(requested="standalone")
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
    state = {"messages": messages, **earlier.command.update, SUMMARIZATION_REQUESTED_KEY: "standalone"}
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
    assert update[SUMMARIZATION_REQUESTED_KEY] is None


class _RequestCompaction(AgentMiddleware):
    """A host policy that asks for compaction when a run starts."""

    def __init__(self, prompt: CompactionPrompt = "standalone") -> None:
        super().__init__()
        self.prompt = prompt

    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, CompactionPrompt]:
        return {SUMMARIZATION_REQUESTED_KEY: self.prompt}


def _history() -> list[AnyMessage]:
    history: list[AnyMessage] = []
    for turn in range(6):
        history += [HumanMessage(content=f"question {turn}"), AIMessage(content=f"answer {turn}")]
    return history


def test_host_middleware_request_compacts_the_first_model_call_of_a_run() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="the summary"), AIMessage(content="done")]))
    agent = create_deep_agent(model=model, middleware=[_RequestCompaction()], checkpointer=InMemorySaver())
    history = [*_history(), HumanMessage(content="latest question")]
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}

    result = agent.invoke({"messages": history}, config)

    assert result["messages"][-1].content == "done"
    values = agent.get_state(config).values
    assert "the summary" in str(values[SUMMARIZATION_EVENT_KEY]["summary_message"].content)
    assert values[SUMMARIZATION_REQUESTED_KEY] is None
    assert [message.content for message in values["messages"][:-1]] == [message.content for message in history]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("prompt", ["standalone", "agent_prompt"])
async def test_run_between_turns_compacts_and_ends_without_a_reply(*, asynchronous: bool, prompt: CompactionPrompt) -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="the summary")]))
    agent = create_deep_agent(model=model, middleware=[_RequestCompaction(prompt)], checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    agent.update_state(config, {"messages": _history()})

    if asynchronous:
        await agent.ainvoke({"messages": []}, config)
    else:
        agent.invoke({"messages": []}, config)

    values = agent.get_state(config).values
    assert [message.content for message in values["messages"]] == [message.content for message in _history()]
    assert "the summary" in str(values[SUMMARIZATION_EVENT_KEY]["summary_message"].content)
    assert values[SUMMARIZATION_REQUESTED_KEY] is None
