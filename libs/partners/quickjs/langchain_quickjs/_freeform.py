"""Send the REPL tool to OpenAI's Responses API as a custom tool taking raw code."""

import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, TypeGuard
from urllib.parse import urlsplit

from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import AIMessage, AnyMessage, InvalidToolCall, ToolCall
from langchain_core.messages.tool import invalid_tool_call
from langchain_core.tools import BaseTool

_CUSTOM_CALL = "custom_tool_call"
# `langchain-openai` returns a custom call's raw input under this argument.
_RAW_INPUT = "__arg1"
_CUT_OFF_ERROR = "The reply was cut off before this code was complete."


def offers_custom_tool(model: object) -> bool:
    """Whether `model` calls OpenAI's own Responses API, which takes custom tools.

    That is OpenAI's API, or a gateway path for it ending in `/openai/v1`. Reads
    `sys.modules` rather than importing `langchain_openai`, which this package
    does not depend on: a `ChatOpenAI` instance implies it is loaded.
    """
    module = sys.modules.get("langchain_openai")
    if module is None or not isinstance(model, module.ChatOpenAI):
        return False
    url = urlsplit(str(getattr(model.root_client, "base_url", "")))
    return model.use_responses_api is True and (
        url.hostname == "api.openai.com" or url.path.rstrip("/").endswith("/openai/v1")
    )


def as_custom_tool(tool: BaseTool) -> BaseTool:
    """Build the custom tool sent in place of `tool`; `ToolNode` still runs `tool`."""
    from langchain_openai import custom_tool  # noqa: PLC0415  # optional dependency

    @custom_tool
    def definition(code: str) -> str:
        """Never runs: only the definition is sent."""
        raise NotImplementedError

    description = f"{tool.description}\n\nPass the JavaScript as raw text, not JSON."
    return definition.model_copy(update={"name": tool.name, "description": description})


def with_custom_tool(
    tools: Sequence[BaseTool | dict[str, Any]], custom: BaseTool
) -> list[BaseTool | dict[str, Any]]:
    """Replace the tool named like `custom` with `custom`."""
    return [
        custom if isinstance(tool, BaseTool) and tool.name == custom.name else tool
        for tool in tools
    ]


def without_custom_calls(
    messages: Sequence[AnyMessage], tool_name: str
) -> list[AnyMessage]:
    """Drop `tool_name`'s custom call blocks, which only OpenAI accepts.

    Each call still replays from its message's `tool_calls`.
    """
    return [
        message.model_copy(
            update={
                "content": [
                    block
                    for block in message.content
                    if not _is_custom_call(block, tool_name)
                ]
            }
        )
        if isinstance(message, AIMessage) and _custom_calls(message, tool_name)
        else message
        for message in messages
    ]


def as_code_calls(response: ModelResponse, tool_name: str) -> ModelResponse:
    """Turn `tool_name`'s custom calls into calls with a `code` argument.

    A call the reply was cut off in the middle of is made invalid, so it never
    runs.
    """
    return replace(
        response,
        result=[
            _as_code_calls(message, tool_name)
            if isinstance(message, AIMessage)
            else message
            for message in response.result
        ],
    )


def _as_code_calls(message: AIMessage, tool_name: str) -> AIMessage:
    cut_off = message.response_metadata.get("status") == "incomplete"
    completed = {
        block.get("call_id")
        for block in _custom_calls(message, tool_name)
        if block.get("status") == "completed"
    }
    calls: list[ToolCall] = []
    invalid: list[InvalidToolCall] = list(message.invalid_tool_calls)
    for call in message.tool_calls:
        code = call["args"].get(_RAW_INPUT) if call["name"] == tool_name else None
        if not isinstance(code, str):
            calls.append(call)
        elif cut_off and call["id"] not in completed:
            invalid.append(
                invalid_tool_call(
                    name=tool_name, args=code, id=call["id"], error=_CUT_OFF_ERROR
                )
            )
        else:
            calls.append({**call, "args": {"code": code}})
    if calls == message.tool_calls:
        return message
    return message.model_copy(
        update={"tool_calls": calls, "invalid_tool_calls": invalid}
    )


def _custom_calls(message: AIMessage, tool_name: str) -> list[dict[str, Any]]:
    if isinstance(message.content, str):
        return []
    return [block for block in message.content if _is_custom_call(block, tool_name)]


def _is_custom_call(block: object, tool_name: str) -> TypeGuard[dict[str, Any]]:
    return (
        isinstance(block, dict)
        and block.get("type") == _CUSTOM_CALL
        and block.get("name") == tool_name
    )
