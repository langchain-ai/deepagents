"""Tests for carrying reasoning effort changes in `configuration_update` blocks."""

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from langchain.agents.middleware.types import AgentMiddleware, ExtendedModelResponse, ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_openai import ChatOpenAI

from deepagents import create_deep_agent, graph
from deepagents.middleware.configuration_update import (
    EFFECTIVE_EFFORT_METADATA_KEY,
    ConfigurationUpdateMiddleware,
    without_configuration_updates,
)


def _block(effort: str) -> dict[str, Any]:
    return {"type": "configuration_update", "reasoning": {"effort": effort}}


def _gpt(effort: str | None = None, model: str = "gpt-6.2-sol", **kwargs: Any) -> ChatOpenAI:
    return ChatOpenAI(model=model, api_key="test", use_responses_api=True, reasoning_effort=effort, **kwargs)


def _history() -> list[AnyMessage]:
    return [HumanMessage("first", id="h1"), AIMessage("done", id="a1"), HumanMessage("second", id="h2")]


def _pin(effort: str | None, model: str = "gpt-6.2-sol") -> dict[str, Any]:
    return {"_effort_pin": {"model": model, "effort": effort}}


async def _call(
    model: Any,  # noqa: ANN401
    messages: list[AnyMessage],
    *,
    state: dict[str, Any] | None = None,
    settings: dict[str, Any] | None = None,
    asynchronous: bool = False,
) -> tuple[ModelRequest, dict[str, Any]]:
    """Run one model call; return the request sent and the state update."""
    sent: list[ModelRequest] = []
    request = ModelRequest(
        model=model,
        messages=messages,
        tools=[],
        model_settings=settings or {},
        runtime=cast("Any", SimpleNamespace(context=None)),
        state=cast("Any", {"messages": messages, **(state or {})}),
    )

    def handler(req: ModelRequest) -> ModelResponse:
        sent.append(req)
        return ModelResponse(result=[AIMessage("ok")])

    async def ahandler(req: ModelRequest) -> ModelResponse:
        return handler(req)

    middleware = ConfigurationUpdateMiddleware()
    if asynchronous:
        result = await middleware.awrap_model_call(request, ahandler)
    else:
        result = middleware.wrap_model_call(request, handler)
    update = result.command.update if isinstance(result, ExtendedModelResponse) and result.command else {}
    return sent[0], cast("dict[str, Any]", update)


def _sent_reasoning(request: ModelRequest) -> object:
    """Return the request-level reasoning settings the call sends."""
    model = cast("ChatOpenAI", request.model)
    assert "reasoning_effort" not in request.model_settings
    return request.model_settings.get("reasoning", model.reasoning)


def _in_force(request: ModelRequest) -> object:
    return (request.model.metadata or {}).get(EFFECTIVE_EFFORT_METADATA_KEY)


async def test_first_call_pins_its_effort() -> None:
    sent, update = await _call(_gpt("medium"), _history())

    assert _sent_reasoning(sent) == {"effort": "medium"}
    assert update == _pin("medium")
    assert "messages" not in update


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_effort_on_the_model_rides_a_block(asynchronous: bool) -> None:  # noqa: FBT001
    """A model built at a new effort (as Robin does per run) keeps the pinned one."""
    sent, update = await _call(_gpt("high"), _history(), state=_pin("medium"), asynchronous=asynchronous)

    assert _sent_reasoning(sent) == {"effort": "medium"}
    assert _in_force(sent) == "high"
    assert sent.messages[-1].content == [_block("high"), {"type": "text", "text": "second"}]
    assert sent.messages[0].content == "first"
    assert update == {"messages": [sent.messages[-1]]}
    assert update["messages"][0].id == "h2"


async def test_block_goes_on_a_saved_message() -> None:
    """A context message added only to the request never carries the block."""
    saved = _history()
    request_only = HumanMessage("<dynamic-context>...</dynamic-context>", id="ctx")
    sent: list[ModelRequest] = []
    request = ModelRequest(
        model=_gpt("high"),
        messages=[*saved, request_only],
        tools=[],
        model_settings={},
        runtime=cast("Any", SimpleNamespace(context=None)),
        state=cast("Any", {"messages": saved, **_pin("medium")}),
    )
    result = ConfigurationUpdateMiddleware().wrap_model_call(request, lambda req: sent.append(req) or ModelResponse(result=[]))

    assert sent[0].messages[-1] is request_only
    assert sent[0].messages[-2].content[0] == _block("high")
    assert isinstance(result, ExtendedModelResponse)
    assert result.command is not None
    assert [m.id for m in result.command.update["messages"]] == ["h2"]


async def test_block_is_saved_on_the_stored_copy() -> None:
    """A request-only rewrite of a saved message (an eviction preview) never reaches state."""
    stored = _history()
    preview = HumanMessage("[preview of a large message]", id="h2")
    sent, update = await _call(_gpt("high"), [*stored[:2], preview], state={"messages": stored, **_pin("medium")})

    assert sent.messages[-1].content == [_block("high"), {"type": "text", "text": "[preview of a large message]"}]
    assert update["messages"][0].content == [_block("high"), {"type": "text", "text": "second"}]
    assert update["messages"][0].id == "h2"


async def test_effort_in_call_settings_rides_a_block() -> None:
    sent, update = await _call(_gpt(), _history(), state=_pin("medium"), settings={"reasoning_effort": "high"})

    assert _sent_reasoning(sent) == {"effort": "medium"}
    assert sent.messages[-1].content[0] == _block("high")
    assert update["messages"] == [sent.messages[-1]]


async def test_nested_reasoning_keeps_other_keys() -> None:
    model = ChatOpenAI(model="gpt-6.2-sol", api_key="test", reasoning={"effort": "high", "summary": "auto"})
    sent, _ = await _call(model, _history(), state=_pin("medium"))

    assert _sent_reasoning(sent) == {"effort": "medium", "summary": "auto"}


async def _history_with_managed_update() -> list[AnyMessage]:
    _, update = await _call(_gpt("high"), [HumanMessage("a", id="h1")], state=_pin("medium"))
    return [update["messages"][0], AIMessage("done", id="a1"), HumanMessage("b", id="h2")]


async def test_same_effort_on_a_later_turn_adds_nothing() -> None:
    messages = await _history_with_managed_update()
    sent, update = await _call(_gpt("high"), messages, state=_pin("medium"))

    assert _sent_reasoning(sent) == {"effort": "medium"}
    assert sent.messages == messages
    assert update == {}


async def test_returning_to_the_pinned_effort_adds_a_block() -> None:
    messages = await _history_with_managed_update()
    sent, update = await _call(_gpt("medium"), messages, state=_pin("medium"))

    assert sent.messages[-1].content[0] == _block("medium")
    assert update["messages"] == [sent.messages[-1]]


async def test_caller_update_disables_pinning_for_visible_history() -> None:
    messages = await _history_with_managed_update()
    caller_message = HumanMessage([_block("low"), {"type": "text", "text": "b"}], id="h2")
    messages[-1] = caller_message
    model = _gpt("medium")
    sent, update = await _call(model, messages, state=_pin("high"))

    assert sent.messages == messages
    assert sent.model is model
    assert update == {"_effort_pin": None}

    sent, update = await _call(model, [*messages, AIMessage("done", id="a2"), HumanMessage("c", id="h3")], state=update)

    assert sent.messages[-3] == caller_message
    assert sent.messages[-1].content == "c"
    assert sent.model is model
    assert update == {}


async def test_default_effort_uses_the_profile_default() -> None:
    model = _gpt(profile={"reasoning_effort_default": "medium"})
    sent, _ = await _call(model, _history(), state=_pin("high"))

    assert _sent_reasoning(sent) == {"effort": "high"}
    assert sent.messages[-1].content[0] == _block("medium")


async def test_unknown_default_falls_back_to_request_level() -> None:
    model = _gpt(profile={})
    sent, update = await _call(model, _history(), state=_pin("high"))

    assert _sent_reasoning(sent) is None
    assert update == _pin(None)


async def test_pinned_default_sends_no_effort() -> None:
    sent, _ = await _call(_gpt("high"), _history(), state=_pin(None))

    assert _sent_reasoning(sent) is None
    assert sent.messages[-1].content[0] == _block("high")


async def test_switching_gpt6_models_restates_the_effort() -> None:
    """Blocks saved for one model still apply after switching to another."""
    messages = await _history_with_managed_update()
    sent, update = await _call(_gpt("low", model="gpt-6.3-astra"), messages, state=_pin("medium"))

    assert _sent_reasoning(sent) == {"effort": "low"}
    assert sent.messages[-1].content[0] == _block("low")
    assert update["_effort_pin"] == {"model": "gpt-6.3-astra", "effort": "low"}


@pytest.mark.parametrize(
    "model",
    [
        _gpt("high", model="gpt-5.4"),
        ChatOpenAI(model="gpt-6.2-sol", api_key="test", use_responses_api=False, reasoning_effort="high"),
        _gpt("high", truncation="auto"),
        ChatAnthropic(model="claude-opus-5-5", api_key="test"),
    ],
    ids=["gpt-5", "chat-completions", "auto-truncation", "anthropic"],
)
async def test_unsupported_requests_get_no_blocks(model: Any) -> None:  # noqa: ANN401
    messages: list[AnyMessage] = [
        HumanMessage([_block("high"), {"type": "text", "text": "a"}], id="h1"),
        AIMessage("done", id="a1"),
        HumanMessage([_block("low")], id="h2"),
        HumanMessage("c", id="h3"),
    ]
    sent, update = await _call(model, messages, state=_pin("medium"))

    assert [m.content for m in sent.messages] == [[{"type": "text", "text": "a"}], "done", "c"]
    assert sent.model is model
    assert update == {}


@pytest.mark.parametrize(("tools", "supported"), [([], False), ([{"type": "function"}], True)])
async def test_unset_responses_api_follows_tools(tools: list[Any], supported: bool) -> None:  # noqa: FBT001
    """With `use_responses_api` unset, GPT-6 uses the Responses API only with tools."""
    model = ChatOpenAI(model="gpt-6.2-sol", api_key="test", reasoning_effort="high")
    request = ModelRequest(
        model=model,
        messages=_history(),
        tools=tools,
        model_settings={},
        runtime=cast("Any", SimpleNamespace(context=None)),
        state=cast("Any", {"messages": _history(), **_pin("medium")}),
    )
    sent: list[ModelRequest] = []
    ConfigurationUpdateMiddleware().wrap_model_call(request, lambda req: sent.append(req) or ModelResponse(result=[]))

    assert (sent[0].messages[-1].content[0] == _block("high")) is supported


@pytest.mark.parametrize(
    ("responses", "settings", "profile"),
    [
        (None, {"reasoning": {"effort": "low"}}, {}),
        (True, {}, {}),
        (True, {}, {"reasoning_effort_default": "medium"}),
    ],
)
def test_toolless_responses_preserves_caller_update(*, responses: bool | None, settings: dict[str, Any], profile: dict[str, Any]) -> None:
    class NoTools(AgentMiddleware):
        def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
            return handler(request.override(tools=[], model_settings=settings))

    update = _block("high")

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/v1/responses"
        assert not payload.get("tools")
        assert payload.get("reasoning") == settings.get("reasoning")
        assert [item for item in payload["input"] if item["type"] == "configuration_update"] == [update]
        return httpx.Response(200, json={"id": "resp_test", "model": "gpt-6.2-sol", "object": "response", "output": []})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = ChatOpenAI(model="gpt-6.2-sol", api_key="test", use_responses_api=responses, profile=profile, http_client=client, max_retries=0)
        agent = create_deep_agent(model=model, middleware=[NoTools()])
        agent.invoke({"messages": [HumanMessage([update, {"type": "text", "text": "Say ok."}])]})


def test_without_configuration_updates_returns_the_same_list_when_clean() -> None:
    messages = _history()
    assert without_configuration_updates(messages) is messages


def test_create_deep_agent_runs_it_innermost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Caller middleware that picks the model or effort runs before it."""
    captured: list[Any] = []
    real = graph.create_agent

    def spy(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        if not captured:
            captured.extend(kwargs["middleware"])
        return real(*args, **kwargs)

    monkeypatch.setattr(graph, "create_agent", spy)

    class Picker(AgentMiddleware):
        pass

    create_deep_agent(model=_gpt(), middleware=[Picker()])
    names = [type(m).__name__ for m in captured]
    assert names.index("Picker") < names.index("ConfigurationUpdateMiddleware")
    summarization = next(i for i, name in enumerate(names) if "Summarization" in name)
    assert summarization < names.index("ConfigurationUpdateMiddleware")
