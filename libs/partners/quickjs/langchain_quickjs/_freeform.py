"""Send the REPL tool to OpenAI's Responses API as a custom tool taking raw code."""

import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, TypeGuard
from urllib.parse import urlsplit

from langchain.agents.middleware.types import ModelResponse
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    InvalidToolCall,
    ToolCall,
    ToolMessage,
)
from langchain_core.messages.tool import invalid_tool_call
from langchain_core.tools import BaseTool

_CUSTOM_CALL = "custom_tool_call"
_CUSTOM_OUTPUT = "custom_tool_call_output"
# `langchain-openai` returns a custom call's raw input under this argument.
_RAW_INPUT = "__arg1"
_CUT_OFF_ERROR = "The reply was cut off before this code was complete."
_MAX_BINDINGS = 10


def _unwrap_model(model: object) -> object:
    for _ in range(_MAX_BINDINGS):
        bound = getattr(model, "bound", None)
        if bound is None or bound is model:
            break
        model = bound
    return model


def offers_custom_tool(model: object) -> bool:
    """Whether `model` calls OpenAI's own Responses API, which takes custom tools.

    That is OpenAI's API, or a gateway path for it ending in `/openai/v1`. Reads
    `sys.modules` rather than importing `langchain_openai`, which this package
    does not depend on: a `ChatOpenAI` instance implies it is loaded.
    """
    model = _unwrap_model(model)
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


def with_custom_calls(
    messages: Sequence[AnyMessage], tool_name: str, *, offered: bool
) -> list[AnyMessage]:
    """Pair custom `tool_name` calls with `custom_tool_call_output` for OpenAI.

    When `offered` is True, prior structured `tool_name` turns (for example from
    another provider) are also rewritten as `custom_tool_call` blocks so OpenAI
    Responses sees uniform custom call/output pairs without mutating state.
    """
    rewritten: list[AnyMessage] = []
    custom_ids: set[str] = set()
    for message in messages:
        current = message
        if isinstance(current, AIMessage):
            if offered:
                current = _as_custom_call_message(current, tool_name)
            custom_ids.update(
                cid
                for block in _custom_calls(current, tool_name)
                if isinstance(cid := block.get("call_id"), str) and cid
            )
        elif isinstance(current, ToolMessage) and current.tool_call_id in custom_ids:
            current = _as_custom_output_message(current)
        rewritten.append(current)
    return rewritten


def _as_custom_call_message(message: AIMessage, tool_name: str) -> AIMessage:
    present = {block.get("call_id") for block in _custom_calls(message, tool_name)}
    missing = {
        call_id: call
        for call in message.tool_calls
        if call["name"] == tool_name
        and (call_id := call.get("id"))
        and call_id not in present
    }
    if not missing:
        return message
    content: list[str | dict[str, Any]] = (
        list(message.content)
        if isinstance(message.content, list)
        else [{"type": "text", "text": message.content}]
        if message.content
        else []
    )
    kept = [
        block
        for block in content
        if not (
            isinstance(block, dict)
            and block.get("type") == "function_call"
            and block.get("call_id") in missing
        )
    ]
    added: list[str | dict[str, Any]] = [
        {
            "type": _CUSTOM_CALL,
            "call_id": call_id,
            "name": tool_name,
            "input": code if isinstance(code := call["args"].get("code"), str) else "",
        }
        for call_id, call in missing.items()
    ]
    return message.model_copy(update={"content": [*kept, *added]})


def _as_custom_output_message(message: ToolMessage) -> ToolMessage:
    if isinstance(message.content, list) and any(
        isinstance(block, dict) and block.get("type") == _CUSTOM_OUTPUT
        for block in message.content
    ):
        return message
    output = _custom_output_payload(message)
    return message.model_copy(
        update={"content": [{"type": _CUSTOM_OUTPUT, "output": output}]}
    )


def _custom_output_payload(message: ToolMessage) -> str | list[dict[str, Any]]:
    if isinstance(message.content, str):
        return message.content
    parts: list[dict[str, Any]] = []
    has_media = False
    for block in message.content:
        part, is_media = _to_responses_output_part(block)
        if part is not None:
            parts.append(part)
            has_media = has_media or is_media
    return parts if has_media else message.text


def _to_responses_output_part(
    block: str | dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    if isinstance(block, str):
        return {"type": "input_text", "text": block}, False
    kind = block.get("type")
    if kind in ("input_text", "input_image", "input_file"):
        return dict(block), kind != "input_text"
    if kind == "text" and isinstance(text := block.get("text"), str):
        return {"type": "input_text", "text": text}, False
    if kind == "image":
        url = _image_block_url(block)
        if url is not None:
            return {"type": "input_image", "image_url": url}, True
    if kind == "image_url":
        raw = block.get("image_url")
        url = raw.get("url") if isinstance(raw, dict) else raw
        if isinstance(url, str) and url:
            return {"type": "input_image", "image_url": url}, True
    return None, False


def _image_block_url(block: dict[str, Any]) -> str | None:
    if isinstance(b64 := block.get("base64"), str) and b64:
        mime = block.get("mime_type") or "image/png"
        return f"data:{mime};base64,{b64}"
    if isinstance(url := block.get("url"), str) and url:
        return url
    return None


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
