"""Talon middleware for MCP model binding and tool invocation."""

from __future__ import annotations

import base64
import json
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, NotRequired

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain.tools import ToolRuntime  # noqa: TC002  # tool schemas inspect injected annotations
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai.chat_models.base import BaseChatOpenAI
from langgraph.types import Command, Overwrite
from mcp.shared.exceptions import MCPError

from deepagents_talon._mcp_search import MCPKeywordIndex
from deepagents_talon.mcp import _normalize_mcp_arguments, _run_authorized

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable

    from langchain.agents.middleware import InterruptOnConfig
    from langchain.agents.middleware.types import ToolCallRequest
    from langgraph.runtime import Runtime

MAX_TEXT_DOCUMENT_BYTES = 100 * 1024
MCP_TOOL_METADATA_KEY = "_deepagents_talon_mcp"
MCP_SKILL_ONLY_METADATA_KEY = "_deepagents_talon_skill_only"
_IDLE_OPERATOR_TURNS = 3


def _ordinary_mcp_tools(tools: Iterable[object]) -> list[BaseTool]:
    return [
        item
        for item in tools
        if isinstance(item, BaseTool)
        and (metadata := item.metadata or {}).get(MCP_TOOL_METADATA_KEY)
        and not metadata.get(MCP_SKILL_ONLY_METADATA_KEY)
    ]


def _eligible_for_read_carryover(tool: BaseTool) -> bool:
    annotations = tool.metadata or {}
    for key in ("mcp", "tool", "annotations"):
        annotations = annotations.get(key)
        if not isinstance(annotations, dict):
            return False
    return (
        annotations.get("read_only_hint") is True
        and annotations.get("destructive_hint", False) is False
        and all(
            isinstance(annotations.get(key, False), bool)
            for key in ("idempotent_hint", "open_world_hint")
        )
    )


def deferred_mcp_middleware(
    tools: Iterable[object],
    *,
    enabled: bool,
    eager_tool_limit: int = 0,
    server_statuses: Callable[[], tuple[dict[str, object], ...]] | None = None,
) -> DeferredMCPMiddleware | None:
    """Install local discovery for deferred tools or configured server status."""
    if not enabled:
        return None
    tools = list(tools)
    defer = len(_ordinary_mcp_tools(tools)) > eager_tool_limit
    if not defer and not (server_statuses and server_statuses()):
        return None
    return DeferredMCPMiddleware(tools, server_statuses=server_statuses, defer=defer)


def _merge_selections(current: dict[str, int] | list[str], added: dict[str, int]) -> dict[str, int]:
    merged = dict.fromkeys(current, 0) if isinstance(current, list) else current.copy()
    for name, turn in added.items():
        merged[name] = max(merged.get(name, turn), turn)
    return merged


class _DeferredMCPState(AgentState):
    talon_mcp_selection: NotRequired[
        Annotated[dict[str, int] | list[str], PrivateStateAttr, _merge_selections]
    ]
    talon_mcp_operator_turn: NotRequired[Annotated[int, PrivateStateAttr]]
    talon_mcp_operator_message: NotRequired[Annotated[str, PrivateStateAttr]]


@dataclass
class DeferredMCPTurn:
    """Hold the last model binding for one invocation."""

    active: frozenset[str] = frozenset()
    available: frozenset[str] | None = None


DEFERRED_MCP_TURN: ContextVar[DeferredMCPTurn | None] = ContextVar(
    "talon_deferred_mcp_turn", default=None
)


class DeferredMCPMiddleware(AgentMiddleware[_DeferredMCPState]):
    """Discover and select ordinary MCP tools without binding their schemas upfront."""

    state_schema = _DeferredMCPState

    def __init__(
        self,
        tools: Iterable[object],
        *,
        server_statuses: Callable[[], tuple[dict[str, object], ...]] | None = None,
        defer: bool = True,
    ) -> None:
        super().__init__()
        self._server_statuses = server_statuses
        self.catalog: dict[str, list[str]] = {}
        self._catalog_names: set[str] = set()
        self.names: set[str] = set()
        self._read_carryover: set[str] = set()
        eligible = []
        for item in _ordinary_mcp_tools(tools):
            server = (item.metadata or {}).get("_deepagents_talon_mcp_server", "MCP")
            self.catalog.setdefault(server, []).append(item.name)
            self._catalog_names.add(item.name)
            if defer and _eligible_for_read_carryover(item):
                self._read_carryover.add(item.name)
            eligible.append((item, server))
        self.names = self._catalog_names.copy() if defer else set()
        self._discovery_tools = (
            [self._list_tool(), self._search_tool(eligible)] if eligible or server_statuses else []
        )
        self.tools = (
            [*self._discovery_tools, self._select_tool()] if self.names else self._discovery_tools
        )

    def _unavailable_servers(self) -> list[dict[str, object]]:
        statuses = self._server_statuses() if self._server_statuses else ()
        return [
            {key: status[key] for key in ("server_name", "status", "reason")}
            for status in statuses
            if status["status"] != "ok"
        ]

    def _visible_names(self) -> set[str] | frozenset[str]:
        turn = DEFERRED_MCP_TURN.get()
        return (
            turn.available
            if turn is not None and turn.available is not None
            else self._catalog_names
        )

    def _list_tool(self) -> BaseTool:
        @tool
        def list_mcp_tools() -> dict[str, object]:
            """List MCP tools by server and include unavailable server notices."""
            visible = self._visible_names()
            catalog = {
                server: matches
                for server, names in self.catalog.items()
                if (matches := [name for name in names if name in visible])
            }
            unavailable = self._unavailable_servers()
            if unavailable:
                return {"tools_by_server": catalog, "unavailable_servers": unavailable}
            return dict(catalog)

        return list_mcp_tools

    def _search_tool(self, eligible: list[tuple[BaseTool, str]]) -> BaseTool:
        index = MCPKeywordIndex(eligible)

        @tool
        def search_mcp_tools(query: str, limit: int = 5) -> list[dict[str, object]]:
            """Find MCP tools by keyword (+term required) and include unavailable server notices."""
            visible = self._visible_names()
            scoped_index = (
                index
                if visible == self._catalog_names
                else MCPKeywordIndex(
                    [(item, server) for item, server in eligible if item.name in visible]
                )
            )
            matches: list[dict[str, object]] = [
                dict(match) for match in scoped_index.search(query, limit)
            ]
            terms = {word.removeprefix("+").casefold() for word in query.split()}
            notices = [
                {"type": "unavailable_server", **status}
                for status in self._unavailable_servers()
                if not matches or str(status["server_name"]).casefold() in terms
            ]
            return [*matches, *notices]

        return search_mcp_tools

    def _select_tool(self) -> BaseTool:
        @tool
        async def select_mcp_tools(names: list[str], runtime: ToolRuntime) -> Command:
            """Load exact tool names from search or listing on the next request."""
            selected = runtime.state.get("talon_mcp_selection", {})
            visible = self._visible_names()
            results = {
                name: "unavailable"
                if name not in visible
                else "already selected"
                if name in selected
                else "selected"
                for name in dict.fromkeys(names)
            }
            return Command(
                update={
                    "talon_mcp_selection": {
                        name: runtime.state.get("talon_mcp_operator_turn", 0)
                        for name, result in results.items()
                        if result != "unavailable"
                    },
                    "messages": [
                        ToolMessage(content=json.dumps(results), tool_call_id=runtime.tool_call_id)
                    ],
                }
            )

        return select_mcp_tools

    async def abefore_agent(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, int | str | Overwrite] | None:
        del runtime
        message = next(
            (item for item in reversed(state["messages"]) if isinstance(item, HumanMessage)), None
        )
        if (
            message is None
            or message.additional_kwargs.get("talon_history_source") != "user"
            or message.id is None
            or message.id == state.get("talon_mcp_operator_message")
        ):
            return None
        turn = state.get("talon_mcp_operator_turn", 0) + 1
        selected = state.get("talon_mcp_selection", {})
        ages = dict.fromkeys(selected, turn) if isinstance(selected, list) else selected
        retained = {
            name: last_used for name, last_used in ages.items() if name in self._read_carryover
        }
        update: dict[str, int | str | Overwrite] = {
            "talon_mcp_operator_turn": turn,
            "talon_mcp_operator_message": message.id,
        }
        if retained != selected:
            update["talon_mcp_selection"] = Overwrite(retained)
        return update

    async def abefore_model(
        self, state: _DeferredMCPState, runtime: Runtime
    ) -> dict[str, Overwrite] | None:
        del runtime
        selected = state.get("talon_mcp_selection", {})
        turn = state.get("talon_mcp_operator_turn", 0)
        ages = dict.fromkeys(selected, turn) if isinstance(selected, list) else selected
        eligible = {
            name: last_used
            for name, last_used in ages.items()
            if name in self.names and turn - last_used < _IDLE_OPERATOR_TURNS
        }
        return {"talon_mcp_selection": Overwrite(eligible)} if eligible != selected else None

    def is_pending(self, name: str) -> bool:
        """Check whether a deferred name was absent from the last model binding."""
        turn = DEFERRED_MCP_TURN.get()
        return name in self.names and (turn is None or name not in turn.active)

    def guard_approval(self, *, config: bool | InterruptOnConfig) -> InterruptOnConfig:
        """Keep the existing approval predicate for tools actually bound to the model."""
        policy: InterruptOnConfig = (
            config.copy()
            if isinstance(config, dict)
            else {"allowed_decisions": ["approve", "edit", "reject", "respond"]}
        )
        when = policy.get("when")

        def required(request: ToolCallRequest) -> bool:
            return not self.is_pending(request.tool_call["name"]) and (
                when is None or when(request)
            )

        policy["when"] = required
        return policy

    def bind_request(self, request: ModelRequest, *, record: bool = True) -> ModelRequest:
        """Filter deferred schemas, recording the model binding only on dispatch."""
        tools = []
        deferred = {}
        for item in request.tools:
            if isinstance(item, BaseTool) and item.name in self.names:
                deferred[item.name] = item
            else:
                tools.append(item)
        if (turn := DEFERRED_MCP_TURN.get()) is not None:
            selected = request.state.get("talon_mcp_selection", {})
            bindings = [deferred[name] for name in selected if name in deferred]
            if record:
                turn.available = frozenset(
                    item.name
                    for item in request.tools
                    if isinstance(item, BaseTool) and item.name in self._catalog_names
                )
                turn.active = frozenset(item.name for item in bindings)
            tools.extend(bindings)
        if not deferred:
            discovery = self._discovery_tools if self._unavailable_servers() else ()
            tools = [item for item in tools if item not in self.tools or item in discovery]
        return request.override(tools=tools)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self.bind_request(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        name = request.tool_call["name"]
        if self.is_pending(name):
            return ToolMessage(
                content=f"Select {name} with select_mcp_tools before calling it.",
                name=name,
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        result = await handler(request)
        if name not in self.names or not isinstance(result, ToolMessage):
            return result
        return Command(
            update={
                "talon_mcp_selection": {name: request.state.get("talon_mcp_operator_turn", 0)},
                "messages": [result],
            }
        )


def _preserve_mcp_schemas(request: ModelRequest) -> ModelRequest:
    if not isinstance(request.model, BaseChatOpenAI):
        return request
    if not request.model.use_responses_api:
        return request
    tools = []
    for item in request.tools:
        if isinstance(item, BaseTool) and (item.metadata or {}).get(MCP_TOOL_METADATA_KEY):
            tools.append(convert_to_openai_tool(item, strict=False))
        else:
            tools.append(item)
    return request.override(tools=tools)


def _decode_text_attachment(block: str | dict[str, object]) -> str | dict[str, object]:
    if (
        not isinstance(block, dict)
        or block.get("type") != "file"
        or block.get("mime_type") != "application/octet-stream"
    ):
        return block
    payload = block.get("base64", block.get("data"))
    if not isinstance(payload, str) or len(payload) > 4 * ((MAX_TEXT_DOCUMENT_BYTES + 2) // 3):
        return block
    try:
        decoded = base64.b64decode(payload, validate=True)
        if len(decoded) > MAX_TEXT_DOCUMENT_BYTES:
            return block
        text = decoded.decode("utf-8")
    except ValueError:
        return block
    if any(char < " " and char not in "\t\r\n" for char in text):
        return block
    return {"type": "text", "text": text}


class TalonMCPMiddleware(AgentMiddleware):
    """Bind MCP schemas and authorize remote tool calls."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    name = "TalonMCPMiddleware"

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(_preserve_mcp_schemas(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(_preserve_mcp_schemas(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage]],
    ) -> ToolMessage:
        tool = request.tool
        if tool is None or not (tool.metadata or {}).get(MCP_TOOL_METADATA_KEY):
            return await handler(request)

        arguments = _normalize_mcp_arguments(
            request.tool_call.get("args") or {},
            tool.args_schema,
        )
        request = request.override(tool_call={**request.tool_call, "args": arguments})
        try:
            result = await _run_authorized(
                request.tool_call["id"],
                lambda: handler(request),
            )
        except MCPError as exc:
            return ToolMessage(
                content=f"MCP protocol error {exc.code}: {exc.message}",
                name=request.tool_call["name"],
                tool_call_id=request.tool_call["id"],
                status="error",
            )
        if isinstance(result.content, list):
            return result.model_copy(
                update={"content": [_decode_text_attachment(block) for block in result.content]}
            )
        return result


def talon_mcp_middleware() -> AgentMiddleware:
    """Preserve MCP schemas and bind authorization state to MCP tool calls."""
    return TalonMCPMiddleware()


__all__ = ["MCP_TOOL_METADATA_KEY", "talon_mcp_middleware"]
