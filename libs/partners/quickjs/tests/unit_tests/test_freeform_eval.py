"""OpenAI Responses models get `eval` as a free-form custom tool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import Field

from langchain_quickjs import CodeInterpreterMiddleware

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

_OPENAI = "https://api.openai.com/v1"
_CODE = "const s = 'say \"hi\"';\ns.length"


class _ScriptedChatOpenAI(ChatOpenAI):
    """`ChatOpenAI` that replies from a script and records the tools it was sent."""

    replies: list[AIMessage] = Field(default_factory=list)
    sent_tools: list[list[dict[str, Any]]] = Field(default_factory=list)

    def _generate(
        self, messages: list[BaseMessage], *_: Any, **kwargs: Any
    ) -> ChatResult:
        self.sent_tools.append(kwargs.get("tools", []))
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        return self._generate(messages, *args, **kwargs)


def _openai(**kwargs: Any) -> ChatOpenAI:
    options = {"base_url": _OPENAI, "use_responses_api": True, **kwargs}
    return ChatOpenAI(model="gpt-5.5", api_key="test", **options)


def _custom_call(
    call_id: str, code: str, *, status: str | None = "completed"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A custom `eval` call as `langchain-openai` returns it: block and tool call."""
    block = {"type": "custom_tool_call", "call_id": call_id, "name": "eval"}
    block |= {"input": code} | ({"status": status} if status else {})
    call = {"name": "eval", "args": {"__arg1": code}, "id": call_id}
    return block, {**call, "type": "tool_call"}


def _reply(*calls: tuple[dict[str, Any], dict[str, Any]], status: str) -> AIMessage:
    return AIMessage(
        content=[block for block, _ in calls],
        tool_calls=[call for _, call in calls],
        response_metadata={"status": status},
    )


async def _call(
    mw: CodeInterpreterMiddleware,
    request: ModelRequest,
    reply: AIMessage,
    *,
    use_async: bool,
) -> tuple[ModelRequest, AIMessage]:
    """Run one model call through `mw`; return what the model got and the reply."""
    sent: list[ModelRequest] = []

    def handler(request: ModelRequest) -> ModelResponse:
        sent.append(request)
        return ModelResponse(result=[reply])

    async def ahandler(request: ModelRequest) -> ModelResponse:
        return handler(request)

    if use_async:
        response = await mw.awrap_model_call(request, ahandler)
    else:
        response = mw.wrap_model_call(request, handler)
    message = response.result[0]
    assert isinstance(message, AIMessage)
    return sent[0], message


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_openai_responses_model_sends_eval_code_as_raw_text(
    *, use_async: bool
) -> None:
    block, call = _custom_call("call_1", _CODE)
    model = _ScriptedChatOpenAI(
        model="gpt-5.5",
        api_key="test",
        base_url=_OPENAI,
        use_responses_api=True,
        replies=[_reply((block, call), status="completed"), AIMessage("done")],
    )
    mw = CodeInterpreterMiddleware()
    agent = create_agent(model, middleware=[mw])
    state = {"messages": [HumanMessage("Count the characters.")]}

    result = await agent.ainvoke(state) if use_async else agent.invoke(state)

    _, ai, tool_message, _ = result["messages"]
    assert ai.tool_calls == [{**call, "args": {"code": _CODE}}]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.status == "success"
    assert "8" in tool_message.text
    sent = model.sent_tools[0]
    assert [tool["type"] for tool in sent] == ["custom"]
    assert sent[0]["name"] == "eval"
    assert sent[0]["description"].startswith(mw.tools[0].description)


@pytest.mark.parametrize(
    "base_url",
    [None, "https://gateway.smith.langchain.com/openai/v1"],
    ids=["default", "gateway"],
)
async def test_openai_endpoints_get_eval_as_custom_tool(
    base_url: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    mw = CodeInterpreterMiddleware()
    request = ModelRequest(
        model=_openai(base_url=base_url),
        messages=[HumanMessage("Count.")],
        tools=mw.tools,
        state={"_quickjs_slot_id": "freeform-endpoints"},
    )

    sent, _ = await _call(mw, request, AIMessage("done"), use_async=False)

    assert [convert_to_openai_tool(tool)["type"] for tool in sent.tools] == ["custom"]


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "model",
    [
        _openai(use_responses_api=False),
        _openai(use_responses_api=None),
        _openai(base_url="https://api.x.ai/v1"),
        FakeMessagesListChatModel(responses=[]),
    ],
    ids=["chat-completions", "api-unset", "other-host", "other-provider"],
)
async def test_other_models_keep_structured_eval_without_custom_call_blocks(
    model: BaseChatModel, *, use_async: bool
) -> None:
    mw = CodeInterpreterMiddleware()
    block, call = _custom_call("call_1", _CODE)
    earlier = AIMessage(
        content=[{"type": "text", "text": "Counting."}, block],
        tool_calls=[{**call, "args": {"code": _CODE}}],
    )
    request = ModelRequest(
        model=model,
        messages=[
            HumanMessage("Count."),
            earlier,
            ToolMessage("8", tool_call_id="call_1"),
        ],
        tools=mw.tools,
        state={"_quickjs_slot_id": "freeform-structured"},
    )

    sent, _ = await _call(mw, request, AIMessage("done"), use_async=use_async)

    assert sent.tools == mw.tools
    assert convert_to_openai_tool(mw.tools[0])["type"] == "function"
    replayed = sent.messages[1]
    assert replayed.content == [{"type": "text", "text": "Counting."}]
    assert replayed.tool_calls == earlier.tool_calls


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_cut_off_custom_call_does_not_run(*, use_async: bool) -> None:
    mw = CodeInterpreterMiddleware()
    request = ModelRequest(
        model=_openai(),
        messages=[HumanMessage("Count twice.")],
        tools=mw.tools,
        state={"_quickjs_slot_id": "freeform-cut-off"},
    )
    done = _custom_call("call_done", "1 + 1")
    cut = _custom_call("call_cut", "const s = 'say", status="incomplete")
    unfinished = _custom_call("call_unfinished", "const t", status=None)

    sent, reply = await _call(
        mw,
        request,
        _reply(done, cut, unfinished, status="incomplete"),
        use_async=use_async,
    )

    assert isinstance(sent.tools[0], BaseTool)
    assert convert_to_openai_tool(sent.tools[0])["type"] == "custom"
    assert reply.tool_calls == [{**done[1], "args": {"code": "1 + 1"}}]
    assert [(c["id"], c["args"]) for c in reply.invalid_tool_calls] == [
        ("call_cut", "const s = 'say"),
        ("call_unfinished", "const t"),
    ]
