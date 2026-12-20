"""Automatic summaries continue the agent's own request, so prompt caching covers the history."""

from collections.abc import Callable
from typing import cast

import pytest
from langchain.agents.middleware.types import AgentState, ExtendedModelResponse, ModelRequest, ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from deepagents.middleware.summarization import SummarizationMiddleware
from tests.unit_tests.middleware.test_summarization_middleware import MockBackend, make_mock_model, make_mock_runtime


class Answer(BaseModel):
    answer: str


class GeminiWithReplyLimitAlias(ChatGoogleGenerativeAI):
    @property
    def max_tokens(self) -> int | None:
        return self.max_output_tokens


TOOLS = [{"name": "search", "description": "Search the web.", "input_schema": {"type": "object"}}]


def _request(*, limit: int = 100000, words: int = 200) -> ModelRequest:
    model = make_mock_model("standalone summary")
    type(model).model_fields = {"max_tokens": None}
    model.profile = {"max_input_tokens": limit}
    messages = [HumanMessage(content=f"turn {index} " + "word " * words, id=f"m{index}") for index in range(8)]
    return ModelRequest(
        model=model,
        messages=messages,
        system_message=SystemMessage(content="agent instructions"),
        tools=TOOLS,
        state=cast("AgentState", {"messages": messages}),
        runtime=make_mock_runtime(),
    )


def _middleware(request: ModelRequest, **kwargs: object) -> SummarizationMiddleware:
    return SummarizationMiddleware(model=request.model, backend=MockBackend(), trigger=("messages", 4), keep=("messages", 2), **kwargs)


def _replying(*replies: AIMessage) -> tuple[list[ModelRequest], Callable[[ModelRequest], ModelResponse]]:
    sent: list[ModelRequest] = []

    def handler(current: ModelRequest) -> ModelResponse:
        sent.append(current)
        reply = replies[len(sent) - 1] if len(sent) <= len(replies) else AIMessage(content="done")
        return ModelResponse(result=[reply])

    return sent, handler


async def _invoke(
    middleware: SummarizationMiddleware,
    request: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse],
    *,
    asynchronous: bool,
) -> ExtendedModelResponse:
    if asynchronous:

        async def async_handler(current: ModelRequest) -> ModelResponse:
            return handler(current)

        result = await middleware.awrap_model_call(request, async_handler)
    else:
        result = middleware.wrap_model_call(request, handler)
    assert isinstance(result, ExtendedModelResponse)
    return result


def _summary(result: ExtendedModelResponse) -> str:
    return result.command.update["_summarization_event"]["summary_message"].text


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_summary_request_extends_the_agent_request(*, asynchronous: bool) -> None:
    request = _request()
    sent, handler = _replying(AIMessage(content="shared summary"))

    result = await _invoke(_middleware(request), request, handler, asynchronous=asynchronous)

    summary_request, agent_request = sent
    assert summary_request.system_message == request.system_message
    assert summary_request.tools == request.tools
    *history, instructions = summary_request.messages
    assert history == request.messages
    assert "Do not call any tools" in instructions.text
    assert "shared summary" in _summary(result)
    assert "shared summary" in agent_request.messages[0].text
    request.model.ainvoke.assert_not_called()
    request.model.invoke.assert_not_called()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "reply",
    [AIMessage(content="", tool_calls=[{"id": "call", "name": "search", "args": {}}]), AIMessage(content="  ")],
    ids=["tool_call", "empty"],
)
async def test_summary_falls_back_when_the_reply_is_not_a_summary(*, asynchronous: bool, reply: AIMessage) -> None:
    request = _request()
    sent, handler = _replying(reply)

    result = await _invoke(_middleware(request), request, handler, asynchronous=asynchronous)

    assert len(sent) == 2
    assert "standalone summary" in _summary(result)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "summarizer",
        "other_model",
        "over_budget",
        "little_reply_room",
        "reasoning_budget",
        "disabled",
        "response_format",
        "tool_choice",
        "dict_tool_choice",
    ],
)
async def test_summary_stays_standalone_when_it_cannot_share_the_prompt(*, asynchronous: bool, case: str) -> None:
    request = _request(limit=3000 if case == "over_budget" else 100000, words={"little_reply_room": 9000, "reasoning_budget": 5000}.get(case, 200))
    if case in {"little_reply_room", "reasoning_budget"}:
        request.model.max_tokens = 64000
    if case == "reasoning_budget":
        request.model.thinking = {"type": "enabled", "budget_tokens": 40000}
    kwargs: dict[str, object] = {}
    if case == "summarizer":
        kwargs["summarizer"] = lambda _messages: "custom summary"
    elif case == "disabled":
        kwargs["reuse_agent_prompt"] = False
    middleware = _middleware(request, **kwargs)
    if case == "other_model":
        request = request.override(model=make_mock_model("other"))
    elif case == "response_format":
        request = request.override(response_format=ToolStrategy(Answer))
    elif case == "tool_choice":
        request = request.override(tool_choice="any")
    elif case == "dict_tool_choice":
        request = request.override(tool_choice={"type": "tool", "name": "search"})
    sent, handler = _replying()

    result = await _invoke(middleware, request, handler, asynchronous=asynchronous)

    assert len(sent) == 1
    assert "summary" in _summary(result)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("limit_key", ["max_tokens", "max_output_tokens"])
async def test_summary_lowers_a_reply_limit_that_leaves_no_input_budget(*, asynchronous: bool, limit_key: str) -> None:
    request = _request(words=5000)
    if limit_key == "max_output_tokens":
        model = GeminiWithReplyLimitAlias(
            model="gemini-2.5-flash",
            api_key="test",
            max_output_tokens=64000,
            profile={"max_input_tokens": 100000},
        )
        request = request.override(model=model)
    else:
        request.model.max_tokens = 64000
    sent, handler = _replying(AIMessage(content="shared summary"))

    result = await _invoke(_middleware(request), request, handler, asynchronous=asynchronous)

    summary_request, agent_request = sent
    assert summary_request.model_settings.keys() == {limit_key}
    assert 8192 <= summary_request.model_settings[limit_key] < 64000
    assert limit_key not in agent_request.model_settings
    assert "shared summary" in _summary(result)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("words", "reply_limit"), [(200, 1000), (9000, None)], ids=["limit_fits", "no_limit_and_little_room"])
async def test_summary_shares_the_prompt_unchanged_when_no_reply_limit_needs_lowering(
    *, asynchronous: bool, words: int, reply_limit: int | None
) -> None:
    request = _request(words=words)
    if reply_limit is not None:
        request.model.max_tokens = reply_limit
    sent, handler = _replying(AIMessage(content="shared summary"))

    result = await _invoke(_middleware(request), request, handler, asynchronous=asynchronous)

    assert len(sent) == 2
    assert "max_tokens" not in sent[0].model_settings
    assert "shared summary" in _summary(result)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_summary_falls_back_when_the_reply_used_its_whole_limit(*, asynchronous: bool) -> None:
    request = _request(words=5000)
    request.model.max_tokens = 64000

    def handler(current: ModelRequest) -> ModelResponse:
        limit = current.model_settings.get("max_tokens", 0)
        usage = {"input_tokens": 1, "output_tokens": limit, "total_tokens": limit + 1}
        return ModelResponse(result=[AIMessage(content="a summary that stops mid", usage_metadata=usage)])

    middleware = _middleware(request, trim_tokens_to_summarize=None)
    result = await _invoke(middleware, request, handler, asynchronous=asynchronous)

    assert "standalone summary" in _summary(result)
    assert "stops mid" not in _summary(result)


def _write(index: int) -> list[AnyMessage]:
    """A `write_file` call with a large argument, and its result."""
    call = {"id": f"call{index}", "name": "write_file", "args": {"file_path": f"/app/{index}.py", "content": "line\n" * 100}}
    return [
        AIMessage(content="", tool_calls=[call], id=f"write{index}"),
        ToolMessage(content="Updated file", tool_call_id=f"call{index}", id=f"result{index}"),
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("summarize_at", "truncate_at", "first_call"),
    [
        (5, 5, [HumanMessage(content="write the app", id="h0"), *_write(0)]),
        (7, 4, [HumanMessage(content="write the app", id="h0"), *_write(0), *_write(1)]),
    ],
    ids=["truncation_starts_on_the_summarizing_call", "truncation_reaches_a_newer_write"],
)
async def test_summary_request_extends_the_previous_request_when_arguments_are_truncated(
    *, asynchronous: bool, summarize_at: int, truncate_at: int, first_call: list[AnyMessage]
) -> None:
    model = make_mock_model("standalone summary")
    model.profile = {"max_input_tokens": 100000}
    middleware = SummarizationMiddleware(
        model=model,
        backend=MockBackend(),
        trigger=("messages", summarize_at),
        keep=("messages", 2),
        truncate_args_settings={"trigger": ("messages", truncate_at), "keep": ("messages", 2), "max_length": 50},
    )
    sent, handler = _replying(AIMessage(content="written", id="a0"), AIMessage(content="shared summary"))

    def request(messages: list[AnyMessage]) -> ModelRequest:
        state = cast("AgentState", {"messages": messages})
        return ModelRequest(
            model=model,
            messages=messages,
            system_message=SystemMessage(content="agent instructions"),
            tools=TOOLS,
            state=state,
            runtime=make_mock_runtime(),
        )

    if asynchronous:

        async def async_handler(current: ModelRequest) -> ModelResponse:
            return handler(current)

        await middleware.awrap_model_call(request(first_call), async_handler)
    else:
        middleware.wrap_model_call(request(first_call), handler)
    later = [*first_call, AIMessage(content="written", id="a0"), HumanMessage(content="now the tests", id="h1")]

    await _invoke(middleware, request(later), handler, asynchronous=asynchronous)

    previous_request, summary_request = sent[0], sent[1]
    assert "Do not call any tools" in summary_request.messages[-1].text
    assert summary_request.messages[: len(previous_request.messages)] == previous_request.messages
