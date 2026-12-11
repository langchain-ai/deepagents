"""Tests for registrations made after extension initialization."""

from typing import TYPE_CHECKING, Any, cast

import pytest
from deepagents.backends import (
    FilesystemBackend,
    LocalShellBackend,
    StateBackend,
)
from langchain.agents.middleware.types import (
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool

from deepagents_code.extensions.hosting import (
    ExtensionRuntimeMiddleware,
    ExtensionToolsState,
    validate_backend_route,
)
from deepagents_code.extensions.registry import (
    ExtensionError,
    ExtensionRegistry,
    RegisteredUnit,
    SourceInfo,
)

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage
    from langgraph.types import Command

_DISCLOSURES = "_extension_tool_disclosures"

Record = dict[str, dict[str, Any]]


@tool("late")
def _late_tool() -> str:
    """Return a runtime-registration marker."""
    return "ready"


@tool("initial")
def _initial_tool() -> str:
    """Return a startup-registration marker."""
    return "initial"


@tool("existing")
def _existing() -> str:
    """Represent a tool bound when the graph was built."""
    return "existing"


def _state(messages: list[AnyMessage], record: Record | None) -> ExtensionToolsState:
    state: dict[str, Any] = {"messages": messages}
    if record is not None:
        state[_DISCLOSURES] = record
    return cast("ExtensionToolsState", state)


def _call(
    middleware: ExtensionRuntimeMiddleware,
    model: BaseChatModel,
    messages: list[AnyMessage],
    record: Record | None = None,
) -> tuple[ModelRequest[Any], Record | None]:
    """Run one model call and return the request sent and any disclosures recorded."""
    seen: list[ModelRequest[Any]] = []

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen.append(request)
        return ModelResponse(result=[AIMessage("ok")])

    state = _state(messages, record)
    request = ModelRequest(
        model=model,
        messages=messages,
        tools=[_existing],
        state=state,
    )
    result = middleware.wrap_model_call(request, handler)
    command = result.command if isinstance(result, ExtendedModelResponse) else None
    update = command.update if command is not None else None
    return seen[0], update[_DISCLOSURES] if isinstance(update, dict) else None


def _anchors(record: Record | None) -> dict[str, str | None] | None:
    if record is None:
        return None
    return {name: entry["anchor"] for name, entry in record.items()}


def _names(tools: list[BaseTool | dict[str, Any]]) -> list[str]:
    return [t.name if isinstance(t, BaseTool) else t["name"] for t in tools]


def _anthropic() -> ChatAnthropic:
    model = ChatAnthropic(model="claude-sonnet-4-5", api_key="test")
    model.profile = {"mid_conversation_tools": True}
    return model


def test_tool_registered_mid_thread_is_disclosed_inline_at_a_stable_position(
    tmp_path: Path,
) -> None:
    """A late tool stays out of `tools` and keeps its disclosure's position."""
    registry = ExtensionRegistry()
    source = SourceInfo(tmp_path / "extension.py")
    registry.add_tool(_initial_tool, source)
    middleware = ExtensionRuntimeMiddleware(registry)
    model = _anthropic()

    first: list[AnyMessage] = [HumanMessage("hi", id="h1")]
    request, record = _call(middleware, model, first)
    assert _names(request.tools) == ["existing", "initial"]
    assert _anchors(record) == {"initial": None}

    registry.add_tool(_late_tool, source)
    second = [*first, AIMessage("hello", id="a1"), HumanMessage("go", id="h2")]
    request, record = _call(middleware, model, second, record)
    assert _names(request.tools) == ["existing", "initial"]
    assert request.messages[:3] == second
    disclosure = request.messages[3]
    assert isinstance(disclosure, SystemMessage)
    block = disclosure.content[0]
    assert isinstance(block, dict)
    assert block["type"] == "tool_addition"
    assert block["tool"]["definition"]["name"] == "late"
    assert _anchors(record) == {"initial": None, "late": "h2"}

    call = {"name": "late", "args": {}, "id": "c1", "type": "tool_call"}
    third = [
        *second,
        AIMessage("", tool_calls=[call], id="a2"),
        ToolMessage("ready", tool_call_id="c1", id="t1"),
    ]
    request, update = _call(middleware, model, third, record)
    assert _names(request.tools) == ["existing", "initial"]
    assert request.messages == [*second, disclosure, *third[3:]]
    assert update is None


def test_tool_registered_mid_thread_is_bound_without_inline_support(
    tmp_path: Path,
) -> None:
    """A model that can't take tools mid-conversation gets them in `tools`."""
    registry = ExtensionRegistry()
    middleware = ExtensionRuntimeMiddleware(registry)
    model = GenericFakeChatModel(messages=iter([]))
    first: list[AnyMessage] = [HumanMessage("hi", id="h1")]
    _, record = _call(middleware, model, first)

    registry.add_tool(_late_tool, SourceInfo(tmp_path / "extension.py"))
    request, record = _call(middleware, model, first, record)
    assert _names(request.tools) == ["existing", "late"]
    assert request.messages == first
    assert _anchors(record) == {"late": "h1"}


def _schema(tool: BaseTool) -> dict[str, Any]:
    return convert_to_openai_tool(tool)["function"]


def _run_tool(
    middleware: ExtensionRuntimeMiddleware, name: str, record: Record | None
) -> ToolMessage | Command[Any]:
    """Dispatch one tool call through the middleware and return its result."""
    call = ToolCall(name=name, args={}, id="c1", type="tool_call")
    request = ToolCallRequest(
        tool_call=call, tool=None, state=_state([], record), runtime=cast("Any", None)
    )

    def handler(request: ToolCallRequest) -> ToolMessage:
        assert request.tool is not None
        return ToolMessage(
            str(request.tool.invoke({})), tool_call_id="c1", name=request.tool.name
        )

    return middleware.wrap_tool_call(request, handler)


@tool("existing")
def _existing_v2(path: str = ".") -> str:
    """Represent a graph-bound tool whose extension now has a new schema."""
    return path


@tool("late")
def _late_tool_v2(path: str = ".") -> str:
    """Return a marker for a changed late registration."""
    return path


def test_changed_tool_keeps_its_disclosure_and_rejects_calls(
    tmp_path: Path,
) -> None:
    """A tool whose schema changed mid-thread is shown as before and not run."""
    registry = ExtensionRegistry()
    middleware = ExtensionRuntimeMiddleware(registry)
    model = _anthropic()
    messages: list[AnyMessage] = [HumanMessage("hi", id="h1")]
    _, record = _call(middleware, model, messages)

    registry.add_tool(_late_tool, SourceInfo(tmp_path / "extension.py"))
    before, record = _call(middleware, model, messages, record)
    assert isinstance(_run_tool(middleware, "late", record), ToolMessage)
    assert _run_tool(middleware, "late", record).content == "ready"

    registry.tools[0] = RegisteredUnit("late", _late_tool_v2, registry.tools[0].source)
    after, update = _call(middleware, model, messages, record)
    assert after.messages == before.messages
    assert update is None

    result = _run_tool(middleware, "late", record)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "changed" in str(result.content)


def test_unregistered_tool_keeps_its_bound_entry_and_rejects_calls(
    tmp_path: Path,
) -> None:
    """A tool bound in `tools` stays there, as shown, after it is unregistered."""
    registry = ExtensionRegistry()
    registry.add_tool(_initial_tool, SourceInfo(tmp_path / "extension.py"))
    middleware = ExtensionRuntimeMiddleware(registry)
    model = _anthropic()
    messages: list[AnyMessage] = [HumanMessage("hi", id="h1")]
    before, record = _call(middleware, model, messages)

    registry.tools.clear()
    after, update = _call(middleware, model, messages, record)
    assert update is None
    assert _names(after.tools) == ["existing", "initial"]
    assert [_schema(t) for t in after.tools if isinstance(t, BaseTool)] == [
        _schema(t) for t in before.tools if isinstance(t, BaseTool)
    ]

    result = _run_tool(middleware, "initial", record)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "unregistered" in str(result.content)


def test_lost_anchor_refreshes_live_tools_and_drops_removed_ones(
    tmp_path: Path,
) -> None:
    """A compacted anchor re-records the live tool at the tail, or drops it."""
    registry = ExtensionRegistry()
    registry.add_tool(_late_tool_v2, SourceInfo(tmp_path / "extension.py"))
    middleware = ExtensionRuntimeMiddleware(registry)
    messages: list[AnyMessage] = [HumanMessage("summary", id="s1")]
    stale = {"late": {"anchor": "gone", "schema": _schema(_late_tool)}}
    removed = {"removed": {"anchor": "gone", "schema": _schema(_initial_tool)}}

    _, record = _call(middleware, _anthropic(), messages, {**stale, **removed})
    assert record == {"late": {"anchor": "s1", "schema": _schema(_late_tool_v2)}}
    assert _run_tool(middleware, "late", record).content == "."


def test_tool_now_bound_in_the_graph_leaves_the_record(tmp_path: Path) -> None:
    """A recorded tool later bound in the graph's tools is shown and run live."""
    registry = ExtensionRegistry()
    registry.add_tool(_existing_v2, SourceInfo(tmp_path / "extension.py"))
    middleware = ExtensionRuntimeMiddleware(registry)
    messages: list[AnyMessage] = [HumanMessage("hi", id="h1")]
    stale = {"existing": {"anchor": "h1", "schema": _schema(_existing)}}

    request, record = _call(middleware, _anthropic(), messages, stale)
    assert record == {}
    assert [_schema(t) for t in request.tools if isinstance(t, BaseTool)] == [
        _schema(_existing_v2)
    ]
    assert _run_tool(middleware, "existing", record).content == "."


def test_unrecorded_tool_call_dispatches_through_the_registry(
    tmp_path: Path,
) -> None:
    """Calls to tools the record doesn't track are dispatched as before."""
    registry = ExtensionRegistry()
    registry.add_tool(_late_tool, SourceInfo(tmp_path / "extension.py"))
    middleware = ExtensionRuntimeMiddleware(registry)
    result = _run_tool(middleware, "late", None)
    assert isinstance(result, ToolMessage)
    assert result.content == "ready"


def test_backend_route_policy_rejects_sandbox_filesystems(tmp_path: Path) -> None:
    """A sandbox cannot directly mount host filesystem backend subclasses."""
    source = SourceInfo(tmp_path / "extension.py")
    backends = (
        FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        LocalShellBackend(root_dir=tmp_path),
    )

    for backend in backends:
        route = RegisteredUnit("/workspace/", backend, source)
        with pytest.raises(ExtensionError, match="cannot mount"):
            validate_backend_route(route, set(), sandbox_active=True)


def test_backend_route_policy_rejects_reserved_overlap(tmp_path: Path) -> None:
    """Extensions cannot claim a parent of internal storage."""
    route = RegisteredUnit(
        "/artifacts/", StateBackend(), SourceInfo(tmp_path / "extension.py")
    )

    with pytest.raises(ExtensionError, match="overlaps an internal route"):
        validate_backend_route(
            route,
            {"/artifacts/history/"},
            sandbox_active=False,
        )
