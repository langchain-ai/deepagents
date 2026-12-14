"""Replay Anthropic tool changes at stable message positions without editing history."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict, override

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableBinding
from langchain_core.tools import BaseTool
from langgraph.types import Command
from pydantic import TypeAdapter, ValidationError

from deepagents_code.mcp_tools import _MCP_STAND_IN_KEY

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_anthropic import ChatAnthropic
    from langchain_core.messages import AnyMessage

_STATE_KEY = "_mcp_tool_changes"


class ToolChange(TypedDict):
    """Tools withdrawn and re-offered in one system message."""

    anchor: str
    """ID of the user or tool-result message the change is placed after."""

    removed: list[str]
    added: list[str]


class MCPToolChangesState(AgentState):
    """The tool changes this thread's model has been sent, in order."""

    _mcp_tool_changes: Annotated[NotRequired[list[ToolChange]], PrivateStateAttr]


_CHANGES = TypeAdapter(list[ToolChange])


def _seen_tool_names(messages: Sequence[AnyMessage]) -> set[str]:
    """Return tools the model has called or had surfaced by tool search."""
    names = _referenced_names(messages)
    for message in messages:
        if isinstance(message, AIMessage):
            names.update(call["name"] for call in message.tool_calls)
    return names


def _referenced_names(messages: Sequence[AnyMessage]) -> set[str]:
    """Return tools named by `tool_reference` blocks Anthropic will resolve."""
    names: set[str] = set()
    for message in messages:
        if not isinstance(message, SystemMessage):
            _collect_tool_references(message.content, names)
    return names


def _collect_tool_references(value: object, names: set[str]) -> None:
    if isinstance(value, list):
        for item in value:
            _collect_tool_references(item, names)
    elif isinstance(value, dict):
        if value.get("type") == "tool_reference":
            name = value.get("tool_name") or value.get("name")
            if isinstance(name, str):
                names.add(name)
        for item in value.values():
            _collect_tool_references(item, names)


def _declared_names(
    tools: Sequence[BaseTool | dict[str, Any]], candidates: set[str]
) -> set[str]:
    """Return names excluding root unions dropped by Anthropic."""
    from langchain_anthropic import convert_to_anthropic_tool

    declared: set[str] = set()
    for tool in tools:
        if isinstance(tool, BaseTool):
            if tool.name not in candidates:
                continue
            schema = convert_to_anthropic_tool(tool).get("input_schema")
            if isinstance(schema, dict) and ("oneOf" in schema or "anyOf" in schema):
                continue
            declared.add(tool.name)
        else:
            function = tool.get("function")
            name = tool.get("name") or (
                function.get("name") if isinstance(function, dict) else None
            )
            if name:
                declared.add(name)
    return declared


def _is_deferred(tool: BaseTool | dict[str, Any]) -> bool:
    extras = tool.extras if isinstance(tool, BaseTool) else tool
    return bool((extras or {}).get("defer_loading"))


def missing_tool_definitions(
    messages: Sequence[AnyMessage], tools: Sequence[BaseTool | dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return definitions for referenced tools a healthy server stopped offering.

    Anthropic rejects the whole request when history references a tool that
    is not in `tools`.
    """
    referenced = _referenced_names(messages)
    if not referenced:
        return []
    missing = referenced - _declared_names(tools, referenced)
    defer = any(not _is_deferred(tool) for tool in tools)
    return [
        {
            "name": name,
            "description": "No longer available. Do not call this tool.",
            "input_schema": {"type": "object"},
            **({"defer_loading": True} if defer else {}),
        }
        for name in sorted(missing)
    ]


def _replay(
    stored: Sequence[ToolChange], messages: Sequence[AnyMessage], declared: set[str]
) -> tuple[list[ToolChange], set[str]]:
    """Return surviving changes and withdrawals after compaction or tool edits."""
    visible = {message.id for message in messages if message.id}
    changes: list[ToolChange] = []
    withdrawn: set[str] = set()
    for change in stored:
        if change["anchor"] not in visible:
            continue
        removed = [name for name in change["removed"] if name in declared]
        added = [name for name in change["added"] if name in declared]
        if removed or added:
            changes.append(
                ToolChange(anchor=change["anchor"], removed=removed, added=added)
            )
            withdrawn.update(removed)
            withdrawn.difference_update(added)
    return changes, withdrawn


def plan_tool_changes(
    stored: Sequence[ToolChange],
    messages: Sequence[AnyMessage],
    tools: Sequence[BaseTool | dict[str, Any]],
    unavailable: Collection[str] = (),
) -> list[ToolChange]:
    """Return changes to withdraw visible stand-ins and re-offer live tools."""
    stand_ins = {
        tool.name
        for tool in tools
        if isinstance(tool, BaseTool) and (tool.metadata or {}).get(_MCP_STAND_IN_KEY)
    } | set(unavailable)
    if not stand_ins and not stored:
        return []
    named = {name for change in stored for name in change["removed"] + change["added"]}
    declared = _declared_names(tools, stand_ins | named)
    changes, withdrawn = _replay(stored, messages, declared)
    last = next((m for m in reversed(messages) if m.type != "system"), None)
    if not isinstance(last, HumanMessage | ToolMessage) or last.id is None:
        return changes

    removed = (stand_ins & declared) - withdrawn
    deferred = {
        tool.name if isinstance(tool, BaseTool) else tool.get("name")
        for tool in tools
        if _is_deferred(tool)
    }
    if removed & deferred:
        seen = _seen_tool_names(messages)
        removed = {name for name in removed if name not in deferred or name in seen}
    added = withdrawn - stand_ins
    if removed or added:
        changes.append(
            ToolChange(anchor=last.id, removed=sorted(removed), added=sorted(added))
        )
    return changes


def insert_tool_changes(
    messages: Sequence[AnyMessage], changes: Sequence[ToolChange]
) -> list[AnyMessage]:
    """Return messages with changes after complete user/tool-result batches."""
    positions = {message.id: index for index, message in enumerate(messages)}
    by_index: dict[int, list[str | dict[Any, Any]]] = {}
    for change in changes:
        index = positions[change["anchor"]] + 1
        while index < len(messages):
            message = messages[index]
            if not isinstance(message, HumanMessage | ToolMessage) and not (
                isinstance(message, AIMessage)
                and not message.content
                and not message.tool_calls
            ):
                break
            index += 1
        by_index.setdefault(index, []).extend(
            [_block("tool_removal", name) for name in change["removed"]]
            + [_block("tool_addition", name) for name in change["added"]]
        )
    result = list(messages)
    for index in sorted(by_index, reverse=True):
        result.insert(index, SystemMessage(content=by_index[index]))
    return result


def _block(kind: str, name: str) -> dict[str, Any]:
    return {"type": kind, "tool": {"type": "tool_reference", "name": name}}


def _anthropic_model(model: object) -> ChatAnthropic | None:
    chat_model = model.bound if isinstance(model, RunnableBinding) else model
    anthropic = sys.modules.get("langchain_anthropic.chat_models")
    if anthropic is None or not isinstance(chat_model, anthropic.ChatAnthropic):
        return None
    return chat_model


def supports_tool_changes(model: object) -> bool:
    """Return whether `model` takes `tool_removal` and `tool_addition` in place."""
    chat_model = _anthropic_model(model)
    if chat_model is None:
        return False
    profile = chat_model.profile or {}
    return bool(
        profile.get("mid_conversation_tools")
        and profile.get("mid_conversation_system_messages")
    )


class MCPToolChangesMiddleware(AgentMiddleware):
    """Run after tool search so only visible stand-ins are withdrawn."""

    state_schema = MCPToolChangesState

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Return the sync response with any new transitions to checkpoint."""
        request, changes = _prepare(request)
        return _respond(handler(request), changes)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Return the async response with any new transitions to checkpoint."""
        request, changes = _prepare(request)
        return _respond(await handler(request), changes)


def _prepare(
    request: ModelRequest[Any],
) -> tuple[ModelRequest[Any], list[ToolChange] | None]:
    """Return the request to send, and the changes to record if they changed."""
    if _anthropic_model(request.model) is None:
        return request, None
    missing = missing_tool_definitions(request.messages, request.tools)
    if missing:
        request = request.override(tools=[*request.tools, *missing])
    if not supports_tool_changes(request.model):
        return request, None
    try:
        stored = _CHANGES.validate_python(
            request.state.get(_STATE_KEY, []), strict=True
        )
    except ValidationError:
        stored = []
    changes = plan_tool_changes(
        stored,
        request.messages,
        request.tools,
        unavailable=[tool["name"] for tool in missing],
    )
    if changes:
        request = request.override(
            messages=insert_tool_changes(request.messages, changes)
        )
    return request, None if changes == stored else changes


def _respond(
    response: ModelResponse[Any], changes: list[ToolChange] | None
) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
    if changes is None:
        return response
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={_STATE_KEY: changes}),
    )
