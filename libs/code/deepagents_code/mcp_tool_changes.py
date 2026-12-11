"""Tell Anthropic models when an MCP server's tools stop or start working.

A server that fails to load keeps its tools declared as stand-ins (see
`mcp_tools._stand_in_tools`), so `tools` and the prompt cache stay put. On
models that take mid-conversation tool changes, this withdraws those tools
with a `tool_removal` block, and offers them again with a `tool_addition` once
the server is back. Anthropic's documented way to change tool availability
without editing `tools`:
https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#mid-conversation-tool-changes

Each change is recorded against the message it follows and re-inserted at the
same index with the same bytes on every later call, like the SDK's inline
tool disclosures, so nothing is written into the thread's messages.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict, cast, override

# Private SDK modules: `deepagents-code` pins an exact `deepagents` version.
from deepagents.middleware._tool_disclosure import (  # noqa: PLC2701
    DEFER_LOADING,
    insertion_point,
    tool_name,
    unwrap_bound,
)
from deepagents.middleware._utils import is_anthropic_chat_model  # noqa: PLC2701
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

from deepagents_code.mcp_tools import _MCP_STAND_IN_KEY

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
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


def _stored_changes(state: Mapping[str, object]) -> list[ToolChange]:
    """Return the recorded changes; a malformed record reads as none."""
    record = state.get(_STATE_KEY)
    if not isinstance(record, list):
        return []
    changes: list[ToolChange] = []
    for entry in record:
        if not isinstance(entry, dict):
            return []
        anchor, removed, added = (
            entry.get("anchor"),
            entry.get("removed"),
            entry.get("added"),
        )
        if not (isinstance(anchor, str) and _is_names(removed) and _is_names(added)):
            return []
        changes.append(
            ToolChange(
                anchor=anchor,
                removed=list(cast("list[str]", removed)),
                added=list(cast("list[str]", added)),
            )
        )
    return changes


def _is_names(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(name, str) for name in value)


def _withdrawn(changes: Iterable[ToolChange]) -> set[str]:
    """Return the tools withdrawn after replaying `changes` in order."""
    withdrawn: set[str] = set()
    for change in changes:
        withdrawn |= set(change["removed"])
        withdrawn -= set(change["added"])
    return withdrawn


def _seen_tool_names(messages: Sequence[AnyMessage]) -> set[str]:
    """Return tools the model has called or had surfaced by tool search."""
    names: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            names.update(call["name"] for call in message.tool_calls)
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


def _anchor(messages: Sequence[AnyMessage]) -> str | None:
    """Return the message a new change can follow, if this call allows one.

    Anthropic takes tool changes only right after a user turn, which tool
    results count as.
    """
    last = next(
        (message for message in reversed(messages) if message.type != "system"),
        None,
    )
    if isinstance(last, HumanMessage | ToolMessage):
        return last.id
    return None


def plan_tool_changes(
    stored: Sequence[ToolChange],
    messages: Sequence[AnyMessage],
    tools: Sequence[BaseTool | dict[str, Any]],
) -> list[ToolChange]:
    """Return every change the model should see, adding one for this call if due.

    A recorded change is dropped once its anchor is compacted away, and names
    no longer declared in `tools` are dropped from it, since the API rejects a
    reference to an undeclared tool. Stand-ins are withdrawn once the model can
    see them: when they are sent up front, or a deferred one has been surfaced
    by search or called. Withdrawn tools that are live again are re-offered.

    Args:
        stored: Changes recorded on earlier calls, in order.
        messages: The request's messages.
        tools: The request's tools, after tool-search deferral.

    Returns:
        The changes to send and record.
    """
    visible = {message.id for message in messages if message.id}
    stand_ins = {
        tool.name
        for tool in tools
        if isinstance(tool, BaseTool) and (tool.metadata or {}).get(_MCP_STAND_IN_KEY)
    }
    named = {name for change in stored for name in change["removed"] + change["added"]}
    declared = _declared_names(tools, stand_ins | named)
    changes = [
        ToolChange(
            anchor=change["anchor"],
            removed=[name for name in change["removed"] if name in declared],
            added=[name for name in change["added"] if name in declared],
        )
        for change in stored
        if change["anchor"] in visible
    ]
    changes = [change for change in changes if change["removed"] or change["added"]]
    withdrawn = _withdrawn(changes)
    stand_ins &= declared
    deferred = {
        tool.name
        for tool in tools
        if isinstance(tool, BaseTool) and (tool.extras or {}).get(DEFER_LOADING)
    }
    seen = _seen_tool_names(messages)
    removed = sorted(
        name for name in stand_ins - withdrawn if name not in deferred or name in seen
    )
    added = sorted(withdrawn - stand_ins)
    anchor = _anchor(messages)
    if (removed or added) and anchor is not None:
        changes.append(ToolChange(anchor=anchor, removed=removed, added=added))
    return changes


def _declared_names(
    tools: Sequence[BaseTool | dict[str, Any]], candidates: set[str]
) -> set[str]:
    """Return the names `ChatAnthropic` will send in `tools`.

    `bind_tools` drops a tool whose root schema is a `oneOf` or `anyOf`, and a
    change naming it would be rejected. Only `candidates`, the names a change
    can carry, are converted to check.
    """
    return {
        name
        for tool in tools
        if (name := tool_name(tool))
        and not (
            name in candidates
            and isinstance(tool, BaseTool)
            and _has_root_combinator(tool)
        )
    }


def _has_root_combinator(tool: BaseTool) -> bool:
    from langchain_anthropic import convert_to_anthropic_tool

    schema = convert_to_anthropic_tool(tool).get("input_schema")
    return isinstance(schema, dict) and any(key in schema for key in ("oneOf", "anyOf"))


def insert_tool_changes(
    messages: Sequence[AnyMessage], changes: Sequence[ToolChange]
) -> list[AnyMessage]:
    """Return `messages` with one system message per change, after its anchor.

    Every anchor must be among `messages`; `plan_tool_changes` drops the rest.
    """
    positions = {message.id: index for index, message in enumerate(messages)}
    by_index: dict[int, list[str | dict[Any, Any]]] = {}
    for change in changes:
        index = insertion_point(messages, positions[change["anchor"]])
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


def supports_tool_changes(model: object) -> bool:
    """Return whether `model` takes `tool_removal` and `tool_addition` in place."""
    chat_model = unwrap_bound(model)
    if not is_anthropic_chat_model(chat_model):
        return False
    profile = chat_model.profile or {}
    return bool(
        profile.get("mid_conversation_tools")
        and profile.get("mid_conversation_system_messages")
    )


class MCPToolChangesMiddleware(AgentMiddleware):
    """Withdraw a failed MCP server's tools and re-offer them once it is back.

    Place it after `MCPProviderToolSearchMiddleware`, so it sees which tools
    are deferred.
    """

    state_schema = MCPToolChangesState

    trace_policy = TracePolicy(process_inputs=omit_payload)

    @override
    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Send the thread's tool changes with a sync model call.

        Returns:
            The model response, recording the changes if they changed.
        """
        request, changes = _prepare(request)
        return _respond(handler(request), changes)

    @override
    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Send the thread's tool changes with an async model call.

        Returns:
            The model response, recording the changes if they changed.
        """
        request, changes = _prepare(request)
        return _respond(await handler(request), changes)


def _prepare(
    request: ModelRequest[Any],
) -> tuple[ModelRequest[Any], list[ToolChange] | None]:
    """Return the request to send, and the changes to record if they changed."""
    if not supports_tool_changes(request.model):
        return request, None
    stored = _stored_changes(request.state)
    changes = plan_tool_changes(stored, request.messages, request.tools)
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
