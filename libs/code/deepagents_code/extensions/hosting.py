"""Host startup and runtime extension registrations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict, cast

from deepagents.backends.filesystem import FilesystemBackend

# Private SDK module: `deepagents-code` pins an exact `deepagents` version.
from deepagents.middleware._tool_disclosure import (  # noqa: PLC2701
    ToolDisclosure,
    disclose_tools,
    tool_name,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command

from deepagents_code.extensions.registry import ExtensionError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    from langchain.agents.middleware.types import (
        ModelRequest,
        ModelResponse,
        ToolCallRequest,
    )
    from langchain_core.messages import AIMessage, AnyMessage

    from deepagents_code.extensions.registry import ExtensionRegistry, RegisteredUnit

_DISCLOSURES_KEY = "_extension_tool_disclosures"
"""Private state key recording what the model was shown of each runtime tool."""


class _Disclosure(TypedDict):
    """Where a runtime extension tool reaches the model, and the schema it was shown."""

    anchor: str | None
    """ID of the message the tool is disclosed after, or `None` if it is in `tools`."""

    schema: dict[str, Any]
    """The tool's OpenAI function schema when first disclosed."""


_Disclosures = dict[str, _Disclosure]


class ExtensionToolsState(AgentState):
    """What the model was shown of each extension tool missing from the built graph."""

    _extension_tool_disclosures: Annotated[NotRequired[_Disclosures], PrivateStateAttr]
    """Tools registered by the thread's first model call are anchored to `None`
    and stay in `tools`; later ones are anchored to the message they were first
    disclosed after. Each keeps the schema it was first shown with, so a tool
    changed or removed mid-thread doesn't rewrite the cached prefix."""


def _schema(tool: BaseTool) -> dict[str, Any]:
    """Return the function schema that identifies what the model is shown of `tool`."""
    return convert_to_openai_tool(tool)["function"]


def _stored_disclosures(state: Mapping[str, object]) -> _Disclosures | None:
    """Return the recorded disclosures, or `None` before the thread's first model call.

    A malformed record reads as missing, so every live tool is bound in `tools`.
    """
    record = state.get(_DISCLOSURES_KEY)
    if not isinstance(record, dict):
        return None
    disclosures: _Disclosures = {}
    for name, entry in record.items():
        if not (isinstance(name, str) and isinstance(entry, dict)):
            return None
        anchor, schema = entry.get("anchor"), entry.get("schema")
        if not (anchor is None or isinstance(anchor, str)) or not isinstance(
            schema, dict
        ):
            return None
        disclosures[name] = _Disclosure(
            anchor=anchor, schema=cast("dict[str, Any]", schema)
        )
    return disclosures


def _next_disclosures(
    stored: _Disclosures | None,
    live: Mapping[str, BaseTool],
    messages: Sequence[AnyMessage],
) -> _Disclosures:
    """Record each tool the model is shown, keeping entries whose anchor is visible.

    A kept entry keeps its schema even if the live tool changed or was removed,
    so the model's view and the cached prefix stay put; calls to it are rejected
    at tool time instead. A tool new to the record, or whose anchor message was
    compacted away (so the cache past it is lost anyway), is recorded afresh at
    the latest message, and dropped if it is no longer registered.

    Returns:
        The disclosures to expose.
    """
    if stored is None:
        return {
            name: _Disclosure(anchor=None, schema=_schema(tool))
            for name, tool in live.items()
        }
    visible = {message.id for message in messages if message.id}
    tail = next((message.id for message in reversed(messages) if message.id), None)
    disclosures: _Disclosures = {}
    for name, entry in stored.items():
        if entry["anchor"] is None or entry["anchor"] in visible:
            disclosures[name] = entry
    for name, tool in live.items():
        if name not in disclosures:
            disclosures[name] = _Disclosure(anchor=tail, schema=_schema(tool))
    return disclosures


def _stale_reason(
    entry: _Disclosure | None, live: RegisteredUnit[BaseTool] | None
) -> str | None:
    """Return why a call to a disclosed tool can't run, or `None` if it can."""
    if entry is None:
        return None
    if live is None:
        return "was unregistered"
    if _schema(live.unit) != entry["schema"]:
        return "changed"
    return None


def _withdrawn(**_: object) -> str:
    msg = "A withdrawn extension tool is rejected before it is run"
    raise RuntimeError(msg)


def _shown(name: str, entry: _Disclosure, live: Mapping[str, BaseTool]) -> BaseTool:
    """Return the live tool if it still matches what was shown, else a stand-in."""
    tool = live.get(name)
    if tool is not None and _schema(tool) == entry["schema"]:
        return tool
    schema = entry["schema"]
    return StructuredTool(
        name=name,
        description=schema.get("description", ""),
        args_schema=schema.get("parameters", {}),
        func=_withdrawn,
    )


class ExtensionRuntimeMiddleware(AgentMiddleware):
    """Expose tools registered after the agent graph was built.

    Tools registered by a thread's first model call are bound in `tools`. Later
    ones are disclosed inline after the message they first appeared at, when the
    model supports it, so the request's tool list and cached prefix stay stable.
    A tool changed or unregistered mid-thread keeps the schema it was shown,
    and calls to it are rejected.
    """

    name = "__deepagents_extension_runtime__"

    state_schema = ExtensionToolsState

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    def __init__(self, registry: ExtensionRegistry) -> None:
        """Bind dynamic model and tool dispatch to `registry`."""
        self._registry = registry

    def _prepare(
        self, request: ModelRequest[Any]
    ) -> tuple[ModelRequest[Any], _Disclosures | None]:
        """Expose the extension tools the thread has been shown to `request`.

        Returns:
            The request to send, and the disclosures to record if they changed.
        """
        live = {item.name: item.unit for item in self._registry.tool_units()}
        bound = {tool_name(tool) for tool in request.tools}
        stored = _stored_disclosures(request.state)
        # A name now bound in the graph's tools is shown live from there, so its
        # entry is pruned from the record and its calls aren't checked against it.
        kept = (
            None
            if stored is None
            else {name: entry for name, entry in stored.items() if name not in bound}
        )
        unbound = {name: tool for name, tool in live.items() if name not in bound}
        disclosures = _next_disclosures(kept, unbound, request.messages)
        request = _expose(request, live, disclosures)
        return request, None if disclosures == stored else disclosures

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | AIMessage | ExtendedModelResponse[Any]:
        """Expose the latest extension-tool snapshot to a sync model call.

        Returns:
            The wrapped model response, recording any new disclosures.
        """
        request, disclosures = self._prepare(request)
        return _respond(handler(request), disclosures)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | AIMessage | ExtendedModelResponse[Any]:
        """Expose the latest extension-tool snapshot to an async model call.

        Returns:
            The wrapped model response, recording any new disclosures.
        """
        request, disclosures = self._prepare(request)
        return _respond(await handler(request), disclosures)

    def _tool_request(self, request: ToolCallRequest) -> ToolCallRequest | ToolMessage:
        """Route a call to the registry, or reject one to a withdrawn tool.

        Returns:
            The request to run, or the error result for a withdrawn tool.
        """
        call = request.tool_call
        registered = self._registry.find_tool(call["name"])
        stored = _stored_disclosures(request.state) or {}
        reason = _stale_reason(stored.get(call["name"]), registered)
        if reason is not None:
            return ToolMessage(
                f"Tool {call['name']!r} {reason} after this conversation was "
                "shown it, so the call was not run. Don't call it again.",
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        return request if registered is None else request.override(tool=registered.unit)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Execute a sync runtime tool through LangChain's normal handler.

        Returns:
            The wrapped tool result.
        """
        routed = self._tool_request(request)
        return routed if isinstance(routed, ToolMessage) else handler(routed)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Execute an async runtime tool through LangChain's normal handler.

        Returns:
            The wrapped tool result.
        """
        routed = self._tool_request(request)
        return routed if isinstance(routed, ToolMessage) else await handler(routed)


def _expose(
    request: ModelRequest[Any],
    live: Mapping[str, BaseTool],
    disclosures: _Disclosures,
) -> ModelRequest[Any]:
    """Bind the graph's and initial extension tools, and disclose the later ones.

    A registered tool replaces a bound tool of the same name in place, so its
    current schema reaches the model. Every other extension tool is shown as it
    was first disclosed.

    Returns:
        The request with the extension tools exposed.
    """
    tools = list(request.tools)
    indexes = {tool_name(tool): index for index, tool in enumerate(tools)}
    for name, tool in live.items():
        if name in indexes:
            tools[indexes[name]] = tool
    positions = {message.id: i for i, message in enumerate(request.messages)}
    disclosure = ToolDisclosure()
    for name, entry in disclosures.items():
        shown = _shown(name, entry, live)
        if entry["anchor"] is None:
            tools.append(shown)
        else:
            disclosure.added[name] = shown
            disclosure.anchors[name] = positions[entry["anchor"]]
    return disclose_tools(request.override(tools=tools), disclosure)


def _respond(
    response: ModelResponse[Any], disclosures: _Disclosures | None
) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
    """Return `response`, recording `disclosures` in state when they changed."""
    if disclosures is None:
        return response
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={_DISCLOSURES_KEY: disclosures}),
    )


def validate_backend_route(
    item: RegisteredUnit[Any],
    protected_routes: Collection[str],
    *,
    sandbox_active: bool,
) -> None:
    """Reject a backend route that violates host storage boundaries.

    The sandbox check is deliberately shallow. Wrapping a filesystem backend
    in another `BackendProtocol` implementation changes who owns that safety
    contract, so dcode does not inspect arbitrary backend object graphs.

    Args:
        item: Backend route registration to validate.
        protected_routes: Internal route prefixes unavailable to extensions.
        sandbox_active: Whether the default execution backend is sandboxed.

    Raises:
        ExtensionError: If the route overlaps internal storage or directly
            exposes a host filesystem backend to a sandboxed agent.
    """
    if any(
        item.name.startswith(prefix) or prefix.startswith(item.name)
        for prefix in protected_routes
    ):
        msg = (
            f"Extension backend route {item.name!r} from {item.source.label} "
            "overlaps an internal route"
        )
        raise ExtensionError(msg)
    if sandbox_active and isinstance(item.unit, FilesystemBackend):
        msg = (
            f"Extension backend route {item.name!r} from {item.source.label} "
            f"cannot mount {type(item.unit).__name__} in sandbox mode"
        )
        raise ExtensionError(msg)


def bind_runtime_host_policy(
    registry: ExtensionRegistry,
    protected_routes: Collection[str],
    *,
    sandbox_active: bool = False,
) -> None:
    """Validate late routes and flag graph-bound registrations for restart."""

    def apply(kind: str, item: RegisteredUnit[Any]) -> None:
        if kind == "middleware":
            registry.require_restart()
            return
        if kind == "backend_route":
            validate_backend_route(
                item, protected_routes, sandbox_active=sandbox_active
            )
            registry.require_restart()

    registry.subscribe_to_registrations(apply)
