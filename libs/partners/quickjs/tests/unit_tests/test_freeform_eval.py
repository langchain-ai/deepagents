"""OpenAI Responses models get `eval` as a free-form custom tool."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI

from langchain_quickjs import CodeInterpreterMiddleware

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

_OPENAI = "https://api.openai.com/v1"
_CODE = "const s = 'say \"hi\"';\ns.length"


def _responses_payload(
    *output: dict[str, Any], status: str = "completed", response_id: str = "resp_1"
) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": 1_700_000_000,
        "status": status,
        "model": "gpt-5.4",
        "output": list(output),
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }


def _custom_output_item(
    call_id: str, code: str, *, status: str | None = "completed"
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "id": f"ctc_{call_id}",
        "type": "custom_tool_call",
        "call_id": call_id,
        "name": "eval",
        "input": code,
    }
    if status is not None:
        item["status"] = status
    return item


def _text_output_item(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _stub_openai(
    payloads: list[dict[str, Any]], **kwargs: Any
) -> tuple[ChatOpenAI, list[dict[str, Any]]]:
    """Build a real `ChatOpenAI` over stubbed HTTP transport recording JSON bodies."""
    bodies: list[dict[str, Any]] = []
    queue = list(payloads)

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode()))
        payload = dict(queue.pop(0))
        payload["id"] = f"resp_{len(bodies)}"
        return httpx.Response(200, json=payload)

    options = {
        "base_url": _OPENAI,
        "use_responses_api": True,
        "http_client": httpx.Client(transport=httpx.MockTransport(handle)),
        "http_async_client": httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        **kwargs,
    }
    return ChatOpenAI(model="gpt-5.4", api_key="test", **options), bodies


def _openai(**kwargs: Any) -> ChatOpenAI:
    options = {"base_url": _OPENAI, "use_responses_api": True, **kwargs}
    return ChatOpenAI(model="gpt-5.4", api_key="test", **options)


def _custom_call(
    call_id: str, code: str, *, status: str | None = "completed"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A custom `eval` call as `langchain-openai` returns it: block and tool call."""
    block = {"type": "custom_tool_call", "call_id": call_id, "name": "eval"}
    block |= {"input": code} | ({"status": status} if status else {})
    call = {"name": "eval", "args": {"__arg1": code}, "id": call_id}
    return block, {**call, "type": "tool_call"}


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
    quoted = (
        "const parts = ["
        + ", ".join(f'"q{i}"' for i in range(100))
        + "];\nparts.length"
    )
    model, bodies = _stub_openai(
        [
            _responses_payload(_custom_output_item("call_1", quoted)),
            _responses_payload(_text_output_item("done")),
        ]
    )
    mw = CodeInterpreterMiddleware()
    agent = create_agent(model, middleware=[mw])
    state = {"messages": [HumanMessage("Count the items.")]}

    result = await agent.ainvoke(state) if use_async else agent.invoke(state)

    _, ai, tool_message, _ = result["messages"]
    assert ai.tool_calls == [
        {"name": "eval", "args": {"code": quoted}, "id": "call_1", "type": "tool_call"}
    ]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.status == "success"
    assert isinstance(tool_message.content, str)
    assert "100" in tool_message.text

    first, second = bodies
    assert [tool["type"] for tool in first["tools"]] == ["custom"]
    assert first["tools"][0]["name"] == "eval"
    assert first["tools"][0]["description"].startswith(mw.tools[0].description)

    items = second["input"]
    custom_calls = [item for item in items if item.get("type") == "custom_tool_call"]
    custom_outputs = [
        item for item in items if item.get("type") == "custom_tool_call_output"
    ]
    assert [item["call_id"] for item in custom_calls] == ["call_1"]
    assert custom_calls[0]["input"] == quoted
    assert [item["call_id"] for item in custom_outputs] == ["call_1"]
    assert "100" in custom_outputs[0]["output"]
    assert not any(
        item.get("type") in {"function_call", "function_call_output"} for item in items
    )


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_openai_responses_replays_multimodal_eval_image_as_custom_output(
    *, use_async: bool
) -> None:
    code = '[{ type: "image", mime_type: "image/png", base64: "AAAA" }, "chart"]'
    model, bodies = _stub_openai(
        [
            _responses_payload(_custom_output_item("call_img", code)),
            _responses_payload(_text_output_item("seen")),
        ]
    )
    agent = create_agent(model, middleware=[CodeInterpreterMiddleware()])
    state = {"messages": [HumanMessage("Render a chart.")]}

    result = await agent.ainvoke(state) if use_async else agent.invoke(state)

    tool_message = result["messages"][2]
    assert isinstance(tool_message, ToolMessage)
    assert isinstance(tool_message.content, list)
    assert any(
        isinstance(b, dict) and b.get("type") == "image" for b in tool_message.content
    )

    outputs = [
        item
        for item in bodies[1]["input"]
        if item.get("type") == "custom_tool_call_output"
    ]
    assert len(outputs) == 1
    assert outputs[0]["call_id"] == "call_img"
    parts = outputs[0]["output"]
    assert isinstance(parts, list)
    assert {"type": "input_image", "image_url": "data:image/png;base64,AAAA"} in parts
    assert {"type": "input_text", "text": "chart"} in parts


@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
async def test_openai_responses_converts_prior_structured_eval_history(
    *, use_async: bool
) -> None:
    model, bodies = _stub_openai([_responses_payload(_text_output_item("done"))])
    agent = create_agent(model, middleware=[CodeInterpreterMiddleware()])
    prior_ai = AIMessage(
        content=[{"type": "text", "text": "Checking."}],
        tool_calls=[
            {
                "name": "eval",
                "args": {"code": "1 + 1"},
                "id": "toolu_1",
                "type": "tool_call",
            }
        ],
    )
    prior_tool = ToolMessage(
        content="<result>2</result>", tool_call_id="toolu_1", name="eval"
    )
    state = {"messages": [HumanMessage("Add."), prior_ai, prior_tool]}

    await agent.ainvoke(state) if use_async else agent.invoke(state)

    items = bodies[0]["input"]
    custom_calls = [item for item in items if item.get("type") == "custom_tool_call"]
    custom_outputs = [
        item for item in items if item.get("type") == "custom_tool_call_output"
    ]
    assert [(c["call_id"], c["input"]) for c in custom_calls] == [("toolu_1", "1 + 1")]
    assert [(o["call_id"], o["output"]) for o in custom_outputs] == [
        ("toolu_1", "<result>2</result>")
    ]
    assert not any(
        item.get("type") in {"function_call", "function_call_output"} for item in items
    )
    assert prior_ai.content == [{"type": "text", "text": "Checking."}]
    assert prior_tool.content == "<result>2</result>"


@pytest.mark.parametrize(
    ("base_url", "wrapped"),
    [
        (None, False),
        ("https://gateway.smith.langchain.com/openai/v1", False),
        (_OPENAI, True),
    ],
    ids=["default", "gateway", "bound-model"],
)
async def test_openai_endpoints_get_eval_as_custom_tool(
    base_url: str | None, *, wrapped: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    mw = CodeInterpreterMiddleware()
    base = _openai(base_url=base_url)
    model = base.bind(temperature=0) if wrapped else base
    request = ModelRequest(
        model=model,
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
    model, bodies = _stub_openai(
        [
            _responses_payload(
                _custom_output_item("call_done", "1 + 1", status="completed"),
                _custom_output_item("call_cut", "const s = 'say", status="incomplete"),
                _custom_output_item("call_unfinished", "const t", status=None),
                status="incomplete",
            ),
            _responses_payload(_text_output_item("recovered")),
        ]
    )
    agent = create_agent(model, middleware=[CodeInterpreterMiddleware()])
    state = {"messages": [HumanMessage("Count twice.")]}

    result = await agent.ainvoke(state) if use_async else agent.invoke(state)

    ai = result["messages"][1]
    assert isinstance(ai, AIMessage)
    assert ai.tool_calls == [
        {
            "name": "eval",
            "args": {"code": "1 + 1"},
            "id": "call_done",
            "type": "tool_call",
        }
    ]
    assert [(c["id"], c["args"]) for c in ai.invalid_tool_calls] == [
        ("call_cut", "const s = 'say"),
        ("call_unfinished", "const t"),
    ]
    tool_msgs = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    by_id = {m.tool_call_id: m for m in tool_msgs}
    assert by_id["call_done"].status == "success"
    assert "2" in by_id["call_done"].text
    assert by_id["call_cut"].status == "error"
    assert by_id["call_unfinished"].status == "error"

    outputs = {
        item["call_id"]: item["type"]
        for item in bodies[1]["input"]
        if item.get("type") in {"custom_tool_call_output", "function_call_output"}
    }
    assert outputs == {
        "call_done": "custom_tool_call_output",
        "call_cut": "custom_tool_call_output",
        "call_unfinished": "custom_tool_call_output",
    }


def _sse(*events: dict[str, Any]) -> bytes:
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


async def test_streaming_responses_replays_custom_tool_call_and_cut_off() -> None:
    done_item = _custom_output_item("call_done", "1 + 1", status="completed")
    cut_item = _custom_output_item("call_cut", "const s = 'cut", status="incomplete")
    turn1 = _sse(
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": _responses_payload(status="in_progress", response_id="resp_1"),
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {**done_item, "input": "", "status": "in_progress"},
        },
        {
            "type": "response.custom_tool_call_input.delta",
            "sequence_number": 2,
            "item_id": done_item["id"],
            "output_index": 0,
            "delta": "1 + 1",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 3,
            "output_index": 0,
            "item": done_item,
        },
        {
            "type": "response.output_item.added",
            "sequence_number": 4,
            "output_index": 1,
            "item": {**cut_item, "input": "", "status": "in_progress"},
        },
        {
            "type": "response.custom_tool_call_input.delta",
            "sequence_number": 5,
            "item_id": cut_item["id"],
            "output_index": 1,
            "delta": "const s = 'cut",
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 6,
            "output_index": 1,
            "item": cut_item,
        },
        {
            "type": "response.incomplete",
            "sequence_number": 7,
            "response": _responses_payload(
                done_item, cut_item, status="incomplete", response_id="resp_1"
            ),
        },
    )
    msg_item = _text_output_item("recovered")
    turn2 = _sse(
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": _responses_payload(status="in_progress", response_id="resp_2"),
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 1,
            "output_index": 0,
            "item": msg_item,
        },
        {
            "type": "response.completed",
            "sequence_number": 2,
            "response": _responses_payload(
                msg_item, status="completed", response_id="resp_2"
            ),
        },
    )
    bodies: list[dict[str, Any]] = []
    queue = [turn1, turn2]

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode()))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=queue.pop(0)
        )

    model = _openai(
        streaming=True,
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    agent = create_agent(model, middleware=[CodeInterpreterMiddleware()])

    final = list(
        agent.stream({"messages": [HumanMessage("Go.")]}, stream_mode="values")
    )[-1]

    ai = final["messages"][1]
    assert isinstance(ai, AIMessage)
    assert [c["id"] for c in ai.tool_calls] == ["call_done"]
    assert [c["id"] for c in ai.invalid_tool_calls] == ["call_cut"]
    outputs = {
        item["call_id"]: item["type"]
        for item in bodies[1]["input"]
        if item.get("type") in {"custom_tool_call_output", "function_call_output"}
    }
    assert outputs == {
        "call_done": "custom_tool_call_output",
        "call_cut": "custom_tool_call_output",
    }
