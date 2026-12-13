"""Automatic summaries continue the agent's own request, so prompt caching covers the history."""

from collections.abc import Callable
from typing import cast

import pytest
from langchain.agents.middleware.types import AgentState, ExtendedModelResponse, ModelRequest, ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from deepagents.middleware.summarization import SummarizationMiddleware
from tests.unit_tests.middleware.test_summarization_middleware import MockBackend, make_mock_model, make_mock_runtime


class Answer(BaseModel):
    answer: str


TOOLS = [{"name": "search", "description": "Search the web.", "input_schema": {"type": "object"}}]


def _request(*, limit: int = 100000) -> ModelRequest:
    model = make_mock_model("standalone summary")
    model.profile = {"max_input_tokens": limit}
    messages = [HumanMessage(content=f"turn {index} " + "word " * 200, id=f"m{index}") for index in range(8)]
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
@pytest.mark.parametrize("case", ["summarizer", "other_model", "over_budget", "disabled", "response_format", "tool_choice", "dict_tool_choice"])
async def test_summary_stays_standalone_when_it_cannot_share_the_prompt(*, asynchronous: bool, case: str) -> None:
    request = _request(limit=3000 if case == "over_budget" else 100000)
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
