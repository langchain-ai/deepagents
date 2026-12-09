"""`freeform_input`: `eval` bound as an OpenAI custom tool, run as the JSON tool."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import Tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from langchain_quickjs import CodeInterpreterMiddleware
from tests._common import FakeChatModel

_SCRIPT = r"""const s = "say \"hi\" to C:\\dir";
const t = `tick \` and ${1 + 1} and \${literal}`;
[s, t].join("|")
"""


class _RecordingModel(FakeChatModel):
    """Fake model that records each binding's tools in OpenAI format."""

    bound: list[list[dict[str, Any]]] = Field(default_factory=list, exclude=True)

    def bind_tools(self, tools: Any, **_: Any) -> _RecordingModel:
        self.bound.append([convert_to_openai_tool(tool) for tool in tools])
        return self


class _FakeChatOpenAI(_RecordingModel):
    """Stands in for `langchain_openai`'s `BaseChatOpenAI`."""

    use_responses_api: bool | None = None


@pytest.fixture(autouse=True)
def _fake_langchain_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("langchain_openai.chat_models.base")
    module.BaseChatOpenAI = _FakeChatOpenAI  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _eval_tool_type(model: _RecordingModel, *, freeform_input: bool) -> str:
    agent = create_agent(
        model=model,
        middleware=[CodeInterpreterMiddleware(freeform_input=freeform_input)],
    )
    agent.invoke({"messages": [HumanMessage("hi")]})
    (tools,) = model.bound
    return next(
        tool["type"]
        for tool in tools
        if tool.get("name", tool.get("function", {}).get("name")) == "eval"
    )


@pytest.mark.parametrize(
    ("model_cls", "model_kwargs", "freeform_input", "expected"),
    [
        (_FakeChatOpenAI, {"use_responses_api": True}, True, "custom"),
        (_FakeChatOpenAI, {"use_responses_api": True}, False, "function"),
        (_FakeChatOpenAI, {"use_responses_api": False}, True, "function"),
        (_RecordingModel, {}, True, "function"),
    ],
)
def test_eval_is_custom_only_for_openai_responses_when_opted_in(
    model_cls: type[_RecordingModel],
    model_kwargs: dict[str, Any],
    freeform_input: bool,
    expected: str,
) -> None:
    model = model_cls(messages=iter([AIMessage("done")]), **model_kwargs)
    assert _eval_tool_type(model, freeform_input=freeform_input) == expected


def _freeform_agent() -> Any:
    calls = [
        {"name": "eval", "args": {"__arg1": _SCRIPT}, "id": "call_eval"},
        {"name": "echo", "args": {"__arg1": "raw"}, "id": "call_echo"},
    ]
    model = _FakeChatOpenAI(
        messages=iter([AIMessage("", tool_calls=calls), AIMessage("done")]),
        use_responses_api=True,
    )
    echo = Tool(name="echo", func=lambda text: f"echo:{text}", description="Echo.")
    return create_agent(
        model=model,
        tools=[echo],
        middleware=[CodeInterpreterMiddleware(freeform_input=True)],
    )


def _assert_ran_raw_script(messages: list[Any]) -> None:
    outputs = {m.tool_call_id: m.text for m in messages if isinstance(m, ToolMessage)}
    assert 'say "hi" to C:\\dir|tick ` and 2 and ${literal}' in outputs["call_eval"]
    assert outputs["call_echo"] == "echo:raw"
    eval_call, echo_call = messages[1].tool_calls
    assert eval_call["args"] == {"code": _SCRIPT}
    assert echo_call["args"] == {"__arg1": "raw"}


def test_freeform_call_runs_script_unescaped() -> None:
    result = _freeform_agent().invoke({"messages": [HumanMessage("go")]})
    _assert_ran_raw_script(result["messages"])


async def test_freeform_call_runs_script_unescaped_async() -> None:
    result = await _freeform_agent().ainvoke({"messages": [HumanMessage("go")]})
    _assert_ran_raw_script(result["messages"])
