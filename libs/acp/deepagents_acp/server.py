"""ACP server implementation for Deep Agents."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, TypeGuard
from uuid import uuid4

from acp import (
    Agent as ACPAgent,
    InitializeResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    run_agent as run_acp_agent,
    schema as _acp_schema,
)
from acp.exceptions import RequestError
from acp.schema import (
    AcpMcpServer,
    AgentCapabilities,
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AudioContentBlock,
    ClientCapabilities,
    ContentToolCallContent,
    EmbeddedResourceContentBlock,
    FileEditToolCallContent,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    McpServerStdio,
    PermissionOption,
    PlanEntry,
    PromptCapabilities,
    ResourceContentBlock,
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionModeState,
    SseMcpServer,
    TextContentBlock,
    ToolCallLocation,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    ToolKind,
    UserMessageChunk,
)
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from deepagents_acp.utils import (
    convert_audio_block_to_content_blocks,
    convert_embedded_resource_block_to_content_blocks,
    convert_image_block_to_content_blocks,
    convert_resource_block_to_content_blocks,
    convert_text_block_to_content_blocks,
    format_execute_result,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from acp.interfaces import Client
    from deepagents.graph import Checkpointer
    from langchain_core.runnables import RunnableConfig
    from langgraph.types import Interrupt

# agent-client-protocol v0.9.0+ removed the SessionConfigOption wrapper; config
# options are now bare SessionConfigOptionSelect instances. Resolve dynamically
# so the module imports cleanly under both v0.8.x and v0.9+.
SessionConfigOption: Any = getattr(_acp_schema, "SessionConfigOption", None)
"""Compatibility alias for the optional ACP `SessionConfigOption` wrapper."""

McpServer: TypeAlias = HttpMcpServer | SseMcpServer | AcpMcpServer | McpServerStdio
"""Type alias for ACP MCP server configuration variants."""

_MCP_SERVER_TYPES = (HttpMcpServer, SseMcpServer, AcpMcpServer, McpServerStdio)
"""Runtime MCP server classes used to detect legacy positional `new_session` calls."""

_ACP_MODE_METADATA_KEY = "acp_mode"
_ACP_MODEL_METADATA_KEY = "acp_model"
_ACP_SESSION_METADATA_KEY = "acp_session"


def _normalize_new_session_args(
    additional_directories: list[str] | list[McpServer] | None,
    mcp_servers: list[McpServer] | None,
) -> tuple[list[str] | None, list[McpServer]]:
    """Normalize `new_session` arguments while preserving old positional calls."""
    if mcp_servers is not None:
        return (
            additional_directories if _is_additional_directories(additional_directories) else None,
            mcp_servers,
        )
    if additional_directories is None:
        return None, []
    if _is_additional_directories(additional_directories):
        return additional_directories, []
    if _is_mcp_servers(additional_directories):
        return None, additional_directories
    return None, []


def _is_additional_directories(
    additional_directories: list[str] | list[McpServer] | None,
) -> TypeGuard[list[str]]:
    """Return whether a value is the ACP `additional_directories` argument."""
    return additional_directories is not None and all(
        isinstance(directory, str) for directory in additional_directories
    )


def _is_mcp_servers(
    mcp_servers: list[str] | list[McpServer],
) -> TypeGuard[list[McpServer]]:
    """Return whether a value is the ACP `mcp_servers` argument."""
    return all(isinstance(server, _MCP_SERVER_TYPES) for server in mcp_servers)


def _content_block(
    block: Mapping[str, Any],
) -> TextContentBlock | ImageContentBlock | AudioContentBlock | None:
    """Convert one normalized LangChain content block into an ACP block.

    Returns `None` when the block has no ACP equivalent, so callers skip it.
    Empty text is dropped because it renders nothing.
    """
    block_type = block.get("type")
    if block_type == "text":
        text = block.get("text")
        return TextContentBlock(type="text", text=text) if isinstance(text, str) and text else None
    data = block.get("base64")
    mime_type = block.get("mime_type")
    if not (isinstance(data, str) and isinstance(mime_type, str)):
        return None
    if block_type == "image":
        return ImageContentBlock(type="image", data=data, mime_type=mime_type, uri=block.get("url"))
    if block_type == "audio":
        return AudioContentBlock(type="audio", data=data, mime_type=mime_type)
    return None


def _content_blocks(
    message: Any,
) -> list[TextContentBlock | ImageContentBlock | AudioContentBlock]:
    """Convert normalized user-message content into ACP blocks.

    Reasoning blocks are not expected on user messages. They have no ACP
    equivalent here and are dropped.
    """
    return [block for item in message.content_blocks if (block := _content_block(item))]


def _visible_reasoning(block: Mapping[str, Any]) -> str | None:
    """Return reasoning text a provider exposed in plaintext, or `None`.

    Redacted or encrypted reasoning arrives as a `non_standard` block with no
    `reasoning` string, so it never returns here. Whitespace is kept: reasoning
    streams one delta at a time, and a delta that holds only a space or a line
    break carries the word and paragraph breaks of the finished thought.
    """
    reasoning = block.get("reasoning")
    if block.get("type") != "reasoning" or not isinstance(reasoning, str):
        return None
    return reasoning or None


def _content_updates(
    message: Any,
    message_id: str | None = None,
) -> list[AgentMessageChunk | AgentThoughtChunk]:
    """Convert normalized assistant content into ordered ACP updates.

    Both the live stream and session replay project through this function, so
    block ordering and block-type support cannot drift between them. Live
    chunks carry no message ID; replay passes the persisted one.
    """
    if message.additional_kwargs.get("lc_source") == "local_context":
        return []
    updates: list[AgentMessageChunk | AgentThoughtChunk] = []
    for block in message.content_blocks:
        if reasoning := _visible_reasoning(block):
            updates.append(
                AgentThoughtChunk(
                    session_update="agent_thought_chunk",
                    content=TextContentBlock(type="text", text=reasoning),
                    message_id=message_id,
                )
            )
        elif content := _content_block(block):
            updates.append(
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=content,
                    message_id=message_id,
                )
            )
    return updates


@dataclass(frozen=True, slots=True)
class AgentSessionContext:
    """Context for an agent session, including working directory, mode, and model."""

    cwd: str
    mode: str
    model: str | None = None


class AgentServerACP(ACPAgent):
    """ACP agent server that bridges Deep Agents with the Agent Client Protocol."""

    _conn: Client

    def __init__(
        self,
        agent: CompiledStateGraph | Callable[[AgentSessionContext], CompiledStateGraph],
        *,
        modes: SessionModeState | None = None,
        models: list[dict[str, str]] | None = None,
        load_sessions: bool = False,
    ) -> None:
        """Initialize the ACP agent server with the given agent factory or compiled graph.

        Args:
            agent: Either a compiled state graph or a factory function that creates one
            modes: Optional mode configuration (deprecated, use config_options instead)
            models: Optional list of available models with 'value', 'name', and optionally
              'description'
            load_sessions: Advertise and implement durable `session/load`. The agent graph
              must use a checkpointer that survives server restarts.
        """
        super().__init__()
        self._cwd = ""
        self._agent_factory = agent
        self._agent: CompiledStateGraph | None = None
        self._agent_session_id: str | None = None
        self._load_sessions = load_sessions

        if isinstance(agent, CompiledStateGraph):
            if modes is not None:
                msg = "modes can only be provided when agent is a factory"
                raise ValueError(msg)
            if models is not None:
                msg = "models can only be provided when agent is a factory"
                raise ValueError(msg)
            self._modes: SessionModeState | None = None
            self._models: list[dict[str, str]] | None = None
        else:
            self._modes = modes
            self._models = models

        self._session_modes: dict[str, str] = {}
        self._session_mode_states: dict[str, SessionModeState] = {}
        self._session_models: dict[str, str] = {}  # Track current model per session
        self._cancelled_sessions: set[str] = set()  # Session ids with a pending cancel
        self._cancel_events: dict[str, asyncio.Event] = {}  # Per-session Event set by cancel()
        self._session_plans: dict[str, list[dict[str, Any]]] = {}
        self._session_cwds: dict[str, str] = {}
        self._session_mcp_servers: dict[str, list[McpServer]] = {}
        self._allowed_command_types: dict[
            str, set[tuple[str, str | None]]
        ] = {}  # Track allowed command types per session
        self._allowed_execute_commands: dict[str, set[tuple[AgentSessionContext, str]]] = {}

    def on_connect(self, conn: Client) -> None:
        """Store the client connection for sending session updates."""
        self._conn = conn

    def _build_config_options(
        self,
        session_id: str,
    ) -> list[SessionConfigOptionSelect | SessionConfigOptionBoolean]:
        """Build the list of session configuration options.

        Returns a list combining mode and model selectors if available.
        Modes are mapped to config options with category='mode'.
        Models are exposed as config options with category='model'.
        """
        config_options: list[SessionConfigOptionSelect | SessionConfigOptionBoolean] = []

        # Add mode selector if modes are configured
        if self._modes is not None:
            current_mode = self._session_modes.get(session_id, self._modes.current_mode_id)
            mode_options = [
                SessionConfigSelectOption(
                    value=mode.id,
                    name=mode.name,
                    description=mode.description,
                )
                for mode in self._modes.available_modes
            ]

            mode_select = SessionConfigOptionSelect(
                id="mode",
                name="Session Mode",
                description="Controls how the agent requests permission",
                category="mode",
                type="select",
                current_value=current_mode,
                options=mode_options,
            )
            config_options.append(
                SessionConfigOption(root=mode_select) if SessionConfigOption else mode_select,
            )

        # Add model selector if models are configured
        if self._models is not None and len(self._models) > 0:
            current_model = self._session_models.get(session_id, self._models[0]["value"])
            model_options = [
                SessionConfigSelectOption(
                    value=model["value"],
                    name=model["name"],
                    description=model.get("description", ""),
                )
                for model in self._models
            ]

            model_select = SessionConfigOptionSelect(
                id="model",
                name="Model",
                description="The LLM model to use for this session",
                category="model",
                type="select",
                current_value=current_model,
                options=model_options,
            )
            config_options.append(
                SessionConfigOption(root=model_select) if SessionConfigOption else model_select,
            )

        return config_options

    async def initialize(
        self,
        protocol_version: int,
        client_capabilities: ClientCapabilities | None = None,  # noqa: ARG002  # ACP protocol interface parameter
        client_info: Implementation | None = None,  # noqa: ARG002  # ACP protocol interface parameter
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> InitializeResponse:
        """Return server capabilities to the ACP client."""
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=self._load_sessions,
                prompt_capabilities=PromptCapabilities(
                    image=True,
                ),
            ),
        )

    async def new_session(
        self,
        cwd: str,
        additional_directories: list[str] | list[McpServer] | None = None,
        mcp_servers: list[McpServer] | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> NewSessionResponse:
        """Create a new agent session with the given working directory."""
        _, mcp_servers = _normalize_new_session_args(additional_directories, mcp_servers)
        session_id = uuid4().hex
        self._session_cwds[session_id] = cwd
        self._session_mcp_servers[session_id] = mcp_servers

        self._initialize_session_options(session_id)

        if self._load_sessions:
            await self._persist_session(session_id)

        # Build config options if we have modes or models
        config_options = None
        if self._modes is not None or self._models is not None:
            config_options = self._build_config_options(session_id)

        # Return response with both modes (for backward compatibility) and config_options
        return NewSessionResponse(
            session_id=session_id,
            modes=self._modes if self._modes is not None else None,
            config_options=config_options,
        )

    async def load_session(  # ty: ignore[invalid-method-override]  # Keep our public positional order; the ACP router calls by keyword
        self,
        cwd: str,
        session_id: str,
        additional_directories: list[str] | None = None,  # noqa: ARG002  # capability is not advertised
        mcp_servers: list[McpServer] | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> LoadSessionResponse:
        """Restore and replay a persisted ACP session."""
        if not self._load_sessions:
            method = "session/load"
            raise RequestError.method_not_found(method)

        self._session_cwds[session_id] = cwd
        agent = self._checkpointed_agent(session_id)
        metadata = (await agent.aget_state(self._session_config(session_id))).metadata or {}
        if metadata.get(_ACP_SESSION_METADATA_KEY) is not True:
            self._forget_session(session_id)
            raise RequestError.resource_not_found(session_id)
        if metadata.get("cwd") != cwd:
            self._forget_session(session_id)
            raise RequestError.invalid_params(
                {"cwd": "must match the working directory used to create the session"}
            )

        self._session_mcp_servers[session_id] = list(mcp_servers or [])
        self._initialize_session_options(session_id)
        if self._restore_session_options(session_id, metadata):
            self._reset_agent(session_id)

        await self._replay_session(session_id, agent)
        return LoadSessionResponse(
            modes=self._session_mode_states.get(session_id),
            config_options=self._build_config_options(session_id) or None,
        )

    async def set_session_mode(  # ty: ignore[invalid-method-override]  # Keep our public positional order; the ACP router calls by keyword
        self,
        mode_id: str,
        session_id: str,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> SetSessionModeResponse:
        """Switch the session to a different mode, resetting the agent."""
        if self._modes is not None and session_id in self._session_mode_states:
            state = self._session_mode_states[session_id]
            self._session_modes[session_id] = mode_id
            self._session_mode_states[session_id] = SessionModeState(
                available_modes=state.available_modes,
                current_mode_id=mode_id,
            )
            self._reset_agent(session_id)
            if self._load_sessions:
                await self._persist_session(session_id)
        return SetSessionModeResponse()

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,  # noqa: FBT001  # signature fixed by ACP protocol interface
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> SetSessionConfigOptionResponse:
        """Update a configuration option for the session.

        Handles both mode and model switching. When switching models,
        the agent is reset to use the new model.
        """
        # Only select-type options (mode, model) are supported; reject boolean values.
        if not isinstance(value, str):
            msg = f"Config option {config_id!r} expects a string value, got {type(value).__name__}"
            raise RequestError(-32602, msg)

        if config_id == "mode":
            # Handle mode switching
            if self._modes is not None and session_id in self._session_mode_states:
                # Validate the mode exists
                valid_mode = any(mode.id == value for mode in self._modes.available_modes)
                if not valid_mode:
                    msg = f"Invalid mode: {value}"
                    raise RequestError(-32602, msg)

                state = self._session_mode_states[session_id]
                self._session_modes[session_id] = value
                self._session_mode_states[session_id] = SessionModeState(
                    available_modes=state.available_modes,
                    current_mode_id=value,
                )
                self._reset_agent(session_id)
                if self._load_sessions:
                    await self._persist_session(session_id)

        elif config_id == "model":
            # Handle model switching
            if self._models is not None:
                # Validate the model exists
                valid_model = any(model["value"] == value for model in self._models)
                if not valid_model:
                    msg = f"Invalid model: {value}"
                    raise RequestError(-32602, msg)

                # Update the session's model
                self._session_models[session_id] = value
                # Reset the agent to use the new model
                self._reset_agent(session_id)
                if self._load_sessions:
                    await self._persist_session(session_id)
        else:
            msg = f"Unknown config option: {config_id}"
            raise RequestError(-32602, msg)

        # Return the updated config options
        config_options = self._build_config_options(session_id)
        return SetSessionConfigOptionResponse(config_options=config_options)

    async def cancel(self, session_id: str, **kwargs: Any) -> None:  # noqa: ARG002  # ACP protocol interface parameters
        """Cancel the current execution for the given session."""
        self._cancelled_sessions.add(session_id)
        if event := self._cancel_events.get(session_id):
            event.set()

    async def _log_text(self, session_id: str, text: str) -> None:
        """Send a text message update to the client."""
        update = AgentMessageChunk(
            session_update="agent_message_chunk", content=TextContentBlock(type="text", text=text)
        )
        await self._conn.session_update(session_id=session_id, update=update, source="DeepAgent")

    def _all_tasks_completed(self, plan: list[dict[str, Any]]) -> bool:
        """Check if all tasks in a plan are completed.

        Args:
            plan: List of todo dictionaries

        Returns:
            True if all tasks have status 'completed', False otherwise
        """
        if not plan:
            return True

        return all(todo.get("status") == "completed" for todo in plan)

    async def _clear_plan(self, session_id: str) -> None:
        """Clear the plan by sending an empty plan update.

        Args:
            session_id: The session ID
        """
        update = AgentPlanUpdate(
            session_update="plan",
            entries=[],
        )
        await self._conn.session_update(
            session_id=session_id,
            update=update,
            source="DeepAgent",
        )
        # Clear the stored plan for this session
        self._session_plans[session_id] = []

    async def _handle_todo_update(
        self,
        session_id: str,
        todos: list[dict[str, Any]],
        *,
        log_plan: bool = True,
    ) -> None:
        """Handle todo list updates from write_todos tool.

        Args:
            session_id: The session ID
            todos: List of todo dictionaries with 'content' and 'status' fields
            log_plan: Whether to log the plan as a visible text message
        """
        # Convert todos to PlanEntry objects
        entries = []
        for todo in todos:
            # Extract fields from todo dict
            content = todo.get("content", "")
            status = todo.get("status", "pending")

            # Validate and cast status to PlanEntryStatus
            if status not in ("pending", "in_progress", "completed"):
                status = "pending"

            # Create PlanEntry with default priority of "medium"
            entry = PlanEntry(
                content=content,
                status=status,
                priority="medium",
            )
            entries.append(entry)

        # Send plan update notification
        update = AgentPlanUpdate(
            session_update="plan",
            entries=entries,
        )
        await self._conn.session_update(
            session_id=session_id,
            update=update,
            source="DeepAgent",
        )

        # Optionally send a visible text message showing the plan
        if log_plan:
            plan_text = "## Plan\n\n"
            for i, todo in enumerate(todos, 1):
                content = todo.get("content", "")
                plan_text += f"{i}. {content}\n"

            await self._log_text(session_id=session_id, text=plan_text)

    async def _process_tool_call_chunks(
        self,
        session_id: str,
        message_chunk: Any,
        active_tool_calls: dict,
        tool_call_accumulator: dict,
    ) -> None:
        """Process tool call chunks and start tool calls when complete."""
        if (
            not isinstance(message_chunk, str)
            and hasattr(message_chunk, "tool_call_chunks")
            and message_chunk.tool_call_chunks
        ):
            for chunk in message_chunk.tool_call_chunks:
                chunk_id = chunk.get("id")
                chunk_name = chunk.get("name")
                chunk_args = chunk.get("args", "")
                chunk_index = chunk.get("index", 0)

                # Initialize accumulator for this index if we have id and name
                is_new_tool_call = (
                    chunk_index not in tool_call_accumulator
                    or chunk_id != tool_call_accumulator[chunk_index].get("id")
                )
                if chunk_id and chunk_name and is_new_tool_call:
                    tool_call_accumulator[chunk_index] = {
                        "id": chunk_id,
                        "name": chunk_name,
                        "args_str": "",
                    }

                # Accumulate args string chunks using index
                if chunk_args and chunk_index in tool_call_accumulator:
                    tool_call_accumulator[chunk_index]["args_str"] += chunk_args

            # After processing chunks, try to start any tool calls with complete args
            for _index, acc in list(tool_call_accumulator.items()):
                tool_id = acc.get("id")
                tool_name = acc.get("name")
                args_str = acc.get("args_str", "")

                # Only start if we haven't started yet and have parseable args
                if tool_id and tool_id not in active_tool_calls and args_str:
                    try:
                        tool_args = json.loads(args_str)

                        # Mark as started and store args for later reference
                        active_tool_calls[tool_id] = {
                            "name": tool_name,
                            "args": tool_args,
                        }

                        # Create the appropriate tool call start
                        update = self._create_tool_call_start(tool_id, tool_name, tool_args)

                        await self._conn.session_update(
                            session_id=session_id,
                            update=update,
                            source="DeepAgent",
                        )

                        # If this is write_todos, send the plan update immediately
                        if tool_name == "write_todos" and isinstance(tool_args, dict):
                            todos = tool_args.get("todos", [])
                            await self._handle_todo_update(session_id, todos, log_plan=False)
                    except json.JSONDecodeError:
                        pass

    def _create_tool_call_start(
        self, tool_id: str, tool_name: str, tool_args: dict[str, Any]
    ) -> ToolCallStart:
        """Create a tool call update based on tool type and arguments."""
        kind_map: dict[str, ToolKind] = {
            "read_file": "read",
            "edit_file": "edit",
            "write_file": "edit",
            "ls": "search",
            "glob": "search",
            "grep": "search",
            "execute": "execute",
        }
        tool_kind = kind_map.get(tool_name, "other")

        # Determine title and create appropriate update based on tool type
        if tool_name == "read_file" and isinstance(tool_args, dict):
            path = tool_args.get("file_path")
            title = f"Read `{path}`" if path else tool_name
            return ToolCallStart(
                session_update="tool_call",
                tool_call_id=tool_id,
                title=title,
                kind=tool_kind,
                status="pending",
                raw_input=tool_args,
            )
        if tool_name == "edit_file" and isinstance(tool_args, dict):
            path = tool_args.get("file_path", "")
            old_string = tool_args.get("old_string", "")
            new_string = tool_args.get("new_string", "")
            title = f"Edit `{path}`" if path else tool_name

            # Only create diff if we have both old and new strings
            if path and old_string and new_string:
                diff_content = FileEditToolCallContent(
                    type="diff",
                    path=path,
                    new_text=new_string,
                    old_text=old_string,
                )
                return ToolCallStart(
                    session_update="tool_call",
                    tool_call_id=tool_id,
                    title=title,
                    kind="edit",
                    status="pending",
                    content=[diff_content],
                    locations=[ToolCallLocation(path=path)],
                    raw_input={"path": path, "content": diff_content},
                )
            # Fallback to generic tool call if data incomplete
            return ToolCallStart(
                session_update="tool_call",
                tool_call_id=tool_id,
                title=title,
                kind=tool_kind,
                status="pending",
                raw_input=tool_args,
            )
        if tool_name == "write_file" and isinstance(tool_args, dict):
            path = tool_args.get("file_path")
            title = f"Write `{path}`" if path else tool_name
            return ToolCallStart(
                session_update="tool_call",
                tool_call_id=tool_id,
                title=title,
                kind=tool_kind,
                status="pending",
                raw_input=tool_args,
            )
        if tool_name == "execute" and isinstance(tool_args, dict):
            command = tool_args.get("command", "")
            return ToolCallStart(
                session_update="tool_call",
                tool_call_id=tool_id,
                title=command or "Execute command",
                kind=tool_kind,
                status="pending",
                raw_input=tool_args,
            )
        title = tool_name
        return ToolCallStart(
            session_update="tool_call",
            tool_call_id=tool_id,
            title=title,
            kind=tool_kind,
            status="pending",
            raw_input=tool_args,
        )

    def _initialize_session_options(self, session_id: str) -> None:
        """Initialize mode and model state for a new or loaded session."""
        if self._modes is not None:
            self._session_modes[session_id] = self._modes.current_mode_id
            self._session_mode_states[session_id] = self._modes
        if self._models:
            self._session_models[session_id] = self._models[0]["value"]

    def _restore_session_options(self, session_id: str, metadata: Mapping[str, Any]) -> bool:
        """Restore persisted mode and model selections.

        Returns:
            Whether restoring the selections requires rebuilding a factory agent.
        """
        changed = False
        saved_mode = metadata.get(_ACP_MODE_METADATA_KEY)
        if (
            self._modes is not None
            and isinstance(saved_mode, str)
            and any(mode.id == saved_mode for mode in self._modes.available_modes)
        ):
            state = self._session_mode_states[session_id]
            self._session_modes[session_id] = saved_mode
            self._session_mode_states[session_id] = SessionModeState(
                available_modes=state.available_modes,
                current_mode_id=saved_mode,
            )
            changed = saved_mode != self._modes.current_mode_id

        saved_model = metadata.get(_ACP_MODEL_METADATA_KEY)
        if (
            self._models
            and isinstance(saved_model, str)
            and any(model["value"] == saved_model for model in self._models)
        ):
            self._session_models[session_id] = saved_model
            changed = changed or saved_model != self._models[0]["value"]
        return changed

    def _session_config(self, session_id: str) -> RunnableConfig:
        """Build the LangGraph config and durable metadata for an ACP session."""
        metadata = {
            _ACP_SESSION_METADATA_KEY: True,
            "cwd": self._session_cwds[session_id],
        }
        if session_id in self._session_modes:
            metadata[_ACP_MODE_METADATA_KEY] = self._session_modes[session_id]
        if session_id in self._session_models:
            metadata[_ACP_MODEL_METADATA_KEY] = self._session_models[session_id]
        return {"configurable": {"thread_id": session_id}, "metadata": metadata}

    def _checkpointed_agent(self, session_id: str) -> CompiledStateGraph:
        """Return the session agent, requiring a configured checkpointer."""
        if self._agent is None or self._agent_session_id != session_id:
            self._reset_agent(session_id)
        if self._agent is None or getattr(self._agent, "checkpointer", None) is None:
            msg = "session/load requires an agent compiled with a checkpointer"
            raise RuntimeError(msg)
        return self._agent

    async def _persist_session(self, session_id: str) -> None:
        """Write the current ACP session metadata to its checkpoint thread."""
        agent = self._checkpointed_agent(session_id)
        await agent.aupdate_state(self._session_config(session_id), {}, as_node="__start__")

    async def _replay_session(
        self,
        session_id: str,
        agent: CompiledStateGraph,
    ) -> None:
        """Replay persisted conversation entries before `session/load` returns."""
        snapshots = [
            snapshot
            async for snapshot in agent.aget_state_history(self._session_config(session_id))
        ]
        messages: dict[str, Any] = {}
        for snapshot in reversed(snapshots):
            for message in snapshot.values.get("messages", []):
                messages[message.id] = message

        active_tool_calls: dict[str, dict[str, Any]] = {}
        for message in messages.values():
            if message.type == "human":
                await self._replay_human_message(session_id, message.id, message)
            elif message.type == "ai":
                await self._replay_ai_message(session_id, message.id, message, active_tool_calls)
            elif message.type == "tool":
                await self._replay_tool_message(session_id, message, active_tool_calls)

    async def _replay_human_message(
        self,
        session_id: str,
        message_id: str,
        message: Any,
    ) -> None:
        """Replay one persisted user message."""
        if message.additional_kwargs.get("lc_source") == "local_context":
            return
        for block in _content_blocks(message):
            await self._conn.session_update(
                session_id=session_id,
                update=UserMessageChunk(
                    session_update="user_message_chunk",
                    content=block,
                    message_id=message_id,
                ),
                source="DeepAgent",
            )

    async def _replay_ai_message(
        self,
        session_id: str,
        message_id: str,
        message: Any,
        active_tool_calls: dict[str, dict[str, Any]],
    ) -> None:
        """Replay one persisted assistant message and its tool calls."""
        for update in _content_updates(message, message_id):
            await self._conn.session_update(
                session_id=session_id,
                update=update,
                source="DeepAgent",
            )
        for tool_call in message.tool_calls:
            tool_id = tool_call.get("id")
            if tool_id is None:
                continue
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            active_tool_calls[tool_id] = {"name": tool_name, "args": tool_args}
            await self._conn.session_update(
                session_id=session_id,
                update=self._create_tool_call_start(tool_id, tool_name, tool_args),
                source="DeepAgent",
            )
            if tool_name == "write_todos":
                await self._handle_todo_update(
                    session_id,
                    tool_args.get("todos", []),
                    log_plan=False,
                )

    async def _replay_tool_message(
        self,
        session_id: str,
        message: Any,
        active_tool_calls: dict[str, dict[str, Any]],
    ) -> None:
        """Replay one persisted tool result."""
        tool_info = active_tool_calls.get(message.tool_call_id)
        if tool_info is None or tool_info["name"] == "edit_file":
            return
        content = "".join(
            block["text"] for block in message.content_blocks if block.get("type") == "text"
        )
        if tool_info["name"] == "execute":
            content = format_execute_result(
                command=str(tool_info["args"].get("command", "")),
                result=content,
            )
        await self._conn.session_update(
            session_id=session_id,
            update=ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=message.tool_call_id,
                status="failed" if message.status == "error" else "completed",
                content=[
                    ContentToolCallContent(
                        type="content", content=TextContentBlock(type="text", text=content)
                    )
                ],
            ),
            source="DeepAgent",
        )

    def _forget_session(self, session_id: str) -> None:
        """Discard state created while validating a session."""
        self._session_cwds.pop(session_id, None)
        self._allowed_execute_commands.pop(session_id, None)
        if self._agent_session_id == session_id:
            self._agent = None
            self._agent_session_id = None

    def _reset_agent(self, session_id: str) -> None:
        """Reset the agent instance, re-creating it from the factory if applicable."""
        cwd = self._session_cwds.get(session_id)
        if cwd is not None:
            self._cwd = cwd
        if isinstance(self._agent_factory, CompiledStateGraph):
            self._agent = self._agent_factory
        else:
            mode = self._session_modes.get(
                session_id,
                self._modes.current_mode_id if self._modes is not None else "auto",
            )
            model = self._session_models.get(session_id) if self._models is not None else None
            context = AgentSessionContext(cwd=self._cwd, mode=mode, model=model)
            self._agent = self._agent_factory(context)
        self._agent_session_id = session_id

    async def prompt(  # noqa: C901, PLR0912, PLR0915  # ty: ignore[invalid-method-override]  # Complex streaming handler; keeps public positional order, ACP calls by keyword
        self,
        prompt: list[
            TextContentBlock
            | ImageContentBlock
            | AudioContentBlock
            | ResourceContentBlock
            | EmbeddedResourceContentBlock
        ],
        session_id: str,
        message_id: str | None = None,  # noqa: ARG002  # ACP protocol interface parameter
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> PromptResponse:
        """Process a user prompt and stream the agent response."""
        if self._agent is None or (
            self._agent_session_id is not None and self._agent_session_id != session_id
        ):
            self._reset_agent(session_id)

        if self._agent is None:
            msg = "Agent initialization failed"
            raise RuntimeError(msg)

        if getattr(self._agent, "checkpointer", None) is None:
            self._agent.checkpointer = MemorySaver()  # Guarded by getattr check above
        agent = self._agent

        # Reset cancellation flag for new prompt
        self._cancelled_sessions.discard(session_id)
        cancel_event = asyncio.Event()
        self._cancel_events[session_id] = cancel_event

        # Convert ACP content blocks to LangChain multimodal content format
        content_blocks = []

        for block in prompt:
            if isinstance(block, TextContentBlock):
                content_blocks.extend(convert_text_block_to_content_blocks(block))
            elif isinstance(block, ImageContentBlock):
                content_blocks.extend(convert_image_block_to_content_blocks(block))
            elif isinstance(block, AudioContentBlock):
                content_blocks.extend(convert_audio_block_to_content_blocks(block))
            elif isinstance(block, ResourceContentBlock):
                content_blocks.extend(
                    convert_resource_block_to_content_blocks(block, root_dir=self._cwd)
                )
            elif isinstance(block, EmbeddedResourceContentBlock):
                content_blocks.extend(convert_embedded_resource_block_to_content_blocks(block))
        # Stream the deep agent response with multimodal content
        config = self._session_config(session_id)

        # Track active tool calls and accumulate chunks by index
        active_tool_calls = {}
        tool_call_accumulator = {}  # index -> {id, name, args_str}

        current_state = None
        user_decisions = []

        try:
            while current_state is None or current_state.interrupts:
                # Check for cancellation
                if session_id in self._cancelled_sessions:
                    self._cancelled_sessions.discard(session_id)  # Reset for next prompt
                    return PromptResponse(stop_reason="cancelled")

                pending_interrupts: Sequence[Interrupt] = ()
                _stream_iter = agent.astream(
                    Command(resume={"decisions": user_decisions})
                    if user_decisions
                    else {"messages": [{"role": "user", "content": content_blocks}]},
                    config=config,
                    stream_mode=["messages", "updates"],
                    subgraphs=True,
                ).__aiter__()
                while True:
                    # Race between the next stream chunk and the cancel event
                    # so that a long-running tool/LLM call with no chunks can
                    # be interrupted promptly instead of only at boundaries.
                    _next_chunk_task = asyncio.ensure_future(_stream_iter.__anext__())
                    _cancel_wait_task = asyncio.ensure_future(cancel_event.wait())
                    _done, _pending = await asyncio.wait(
                        {_next_chunk_task, _cancel_wait_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if _cancel_wait_task in _done:
                        _next_chunk_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, BaseException):
                            await _next_chunk_task
                        self._cancelled_sessions.discard(session_id)
                        return PromptResponse(stop_reason="cancelled")
                    _cancel_wait_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await _cancel_wait_task
                    try:
                        stream_chunk = _next_chunk_task.result()
                    except StopAsyncIteration:
                        break

                    _expected_len = 3  # (namespace, stream_mode, data)
                    if not isinstance(stream_chunk, tuple) or len(stream_chunk) != _expected_len:
                        continue

                    _namespace, stream_mode, data = stream_chunk

                    if stream_mode == "updates":
                        updates = data
                        if isinstance(updates, dict) and "__interrupt__" in updates:
                            interrupt_objs = updates.get("__interrupt__")
                            if interrupt_objs:
                                for interrupt_obj in interrupt_objs:
                                    interrupt_value = interrupt_obj.value
                                    if not isinstance(interrupt_value, dict):
                                        raise RequestError(
                                            -32600,
                                            (
                                                "ACP limitation: this agent raised a free-form "
                                                "LangGraph interrupt(), which ACP cannot display.\n\n"
                                                "ACP only supports human-in-the-loop permission "
                                                "prompts with a fixed set of decisions "
                                                "(approve/reject/edit).\n"
                                                "Spec: https://agentclientprotocol.com/protocol/overview\n\n"
                                                "Fix: use LangChain HumanInTheLoopMiddleware-style "
                                                "interrupts (action_requests/review_configs).\n"
                                                "Docs: https://docs.langchain.com/oss/python/langchain/"
                                                "human-in-the-loop\n\n"
                                                "This is a protocol limitation, not a bug in the agent."
                                            ),
                                            {"interrupt_value": interrupt_value},
                                        )

                                # The checkpoint backing this update may not be visible until
                                # the stream iterator has closed. Defer reading state until
                                # after leaving the async iterator so persistent checkpointers
                                # do not return a stale, pre-interrupt snapshot.
                                pending_interrupts = interrupt_objs
                                continue

                        for node_name, update in updates.items():
                            if node_name == "tools" and isinstance(update, dict) and "todos" in update:
                                todos = update.get("todos", [])
                                if todos:
                                    await self._handle_todo_update(session_id, todos, log_plan=False)

                        continue

                    message_chunk, _metadata = data

                    if isinstance(message_chunk, str):
                        if not _namespace:
                            await self._log_text(text=message_chunk, session_id=session_id)
                    # Check for tool results (ToolMessage responses)
                    elif hasattr(message_chunk, "type") and message_chunk.type == "tool":
                        # This is a tool result message
                        tool_call_id = getattr(message_chunk, "tool_call_id", None)
                        if (
                            tool_call_id
                            and tool_call_id in active_tool_calls
                            and active_tool_calls[tool_call_id].get("name") != "edit_file"
                        ):
                            # Update the tool call with completion status and result
                            content = getattr(message_chunk, "content", "")
                            tool_info = active_tool_calls[tool_call_id]
                            tool_name = tool_info.get("name")

                            # Format execute tool results specially
                            if tool_name == "execute":
                                tool_args = tool_info.get("args", {})
                                command = tool_args.get("command", "")
                                formatted_content = format_execute_result(
                                    command=command, result=str(content)
                                )
                            else:
                                formatted_content = str(content)
                            update = ToolCallProgress(
                                session_update="tool_call_update",
                                tool_call_id=tool_call_id,
                                status="completed",
                                content=[
                                    ContentToolCallContent(
                                        type="content",
                                        content=TextContentBlock(type="text", text=formatted_content),
                                    )
                                ],
                            )
                            await self._conn.session_update(
                                session_id=session_id, update=update, source="DeepAgent"
                            )

                    # Only the top-level graph reports to the client. Subagent text
                    # and reasoning stay internal.
                    elif not _namespace:
                        for update in _content_updates(message_chunk):
                            await self._conn.session_update(
                                session_id=session_id,
                                update=update,
                                source="DeepAgent",
                            )

                    # Emitted after the content above so a chunk that carries both
                    # keeps the block order that session replay uses.
                    await self._process_tool_call_chunks(
                        session_id,
                        message_chunk,
                        active_tool_calls,
                        tool_call_accumulator,
                    )

                # After streaming completes, check if we need to exit the loop
                # The loop continues while there are interrupts
                # We get the current state to check the loop condition
                current_state = await agent.aget_state(config)
                if pending_interrupts:
                    user_decisions = await self._handle_interrupts(
                        current_state=current_state,
                        session_id=session_id,
                        pending_interrupts=pending_interrupts,
                    )
                    if user_decisions:
                        # A stale snapshot has no interrupts and would otherwise end
                        # the loop before the selected decisions can resume the graph.
                        current_state = None

        finally:
            self._cancel_events.pop(session_id, None)

        return PromptResponse(stop_reason="end_turn")

    def _execute_permission_key(
        self, session_id: str, tool_args: object
    ) -> tuple[AgentSessionContext, str] | None:
        """Identify an exact execute request in its current ACP session context."""
        if not isinstance(tool_args, dict) or session_id not in self._session_cwds:
            return None
        command = tool_args.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        context = AgentSessionContext(
            cwd=self._session_cwds[session_id],
            mode=self._session_modes.get(session_id, "auto"),
            model=self._session_models.get(session_id),
        )
        try:
            arguments = json.dumps(tool_args, sort_keys=True, allow_nan=False)
            if json.loads(arguments) != tool_args:
                return None
        except (TypeError, ValueError):
            return None
        return context, arguments

    async def _handle_interrupts(  # noqa: C901, PLR0912, PLR0915  # Complex HITL permission handling with many branches
        self,
        *,
        current_state: StateSnapshot,
        session_id: str,
        pending_interrupts: Sequence[Interrupt] | None = None,
    ) -> list[dict[str, Any]]:
        """Handle agent interrupts by requesting permission from the client."""
        user_decisions: list[dict[str, Any]] = []
        interrupts = pending_interrupts or current_state.interrupts
        if (pending_interrupts or current_state.next) and interrupts:
            # Agent is interrupted, request permission from user
            for interrupt in interrupts:
                # Get the tool call info from the interrupt
                tool_call_id = interrupt.id
                interrupt_value = interrupt.value

                # Extract action requests from interrupt_value
                action_requests = []
                if isinstance(interrupt_value, dict):
                    # Deep Agents wraps tool calls in action_requests
                    action_requests = interrupt_value.get("action_requests", [])

                # Process each action request
                for action in action_requests:
                    tool_name = action.get("name", "tool")
                    tool_args = action.get("args", {})

                    # Check if this is write_todos - auto-approve updates to existing plan
                    if tool_name == "write_todos" and isinstance(tool_args, dict):
                        new_todos = tool_args.get("todos", [])

                        # Auto-approve if there's an existing plan that's not fully completed
                        if session_id in self._session_plans:
                            existing_plan = self._session_plans[session_id]
                            all_completed = self._all_tasks_completed(existing_plan)

                            if not all_completed:
                                # Plan is in progress, auto-approve updates
                                # Store the updated plan (status and content may have changed)
                                self._session_plans[session_id] = new_todos
                                user_decisions.append({"type": "approve"})
                                continue

                    execute_key = (
                        self._execute_permission_key(session_id, tool_args)
                        if tool_name == "execute"
                        else None
                    )
                    allowed = (
                        execute_key in self._allowed_execute_commands.get(session_id, set())
                        if tool_name == "execute"
                        else (tool_name, None) in self._allowed_command_types.get(session_id, set())
                    )
                    if allowed:
                        user_decisions.append({"type": "approve"})
                        continue

                    # Create a title for the permission request
                    if tool_name == "write_todos":
                        title = "Review Plan"
                        # Log the plan text when requesting approval
                        todos = tool_args.get("todos", [])
                        plan_text = "## Plan\n\n"
                        for i, todo in enumerate(todos, 1):
                            content = todo.get("content", "")
                            plan_text += f"{i}. {content}\n"
                        await self._log_text(session_id=session_id, text=plan_text)
                    elif tool_name == "edit_file" and isinstance(tool_args, dict):
                        file_path = tool_args.get("file_path", "file")
                        title = f"Edit `{file_path}`"
                    elif tool_name == "write_file" and isinstance(tool_args, dict):
                        file_path = tool_args.get("file_path", "file")
                        title = f"Write `{file_path}`"
                    elif tool_name == "execute" and isinstance(tool_args, dict):
                        command = tool_args.get("command", "")
                        title = f"Execute: `{command}`" if command else "Execute command"
                    else:
                        title = tool_name

                    # Create permission options
                    options = [
                        PermissionOption(
                            option_id="approve",
                            name="Approve",
                            kind="allow_once",
                        ),
                        PermissionOption(
                            option_id="reject",
                            name="Reject",
                            kind="reject_once",
                        ),
                    ]
                    if tool_name != "execute" or execute_key is not None:
                        options.append(
                            PermissionOption(
                                option_id="approve_always",
                                name=(
                                    "Always allow this exact command in this session"
                                    if tool_name == "execute"
                                    else f"Always allow {tool_name} commands"
                                ),
                                kind="allow_always",
                            )
                        )

                    # Request permission from the client
                    tool_call_update = ToolCallUpdate(
                        tool_call_id=tool_call_id, title=title, raw_input=tool_args
                    )
                    response = await self._conn.request_permission(
                        session_id=session_id,
                        tool_call=tool_call_update,
                        options=options,
                    )
                    # Handle the user's decision
                    if response.outcome.outcome == "selected":
                        decision_type = response.outcome.option_id

                        if decision_type not in {option.option_id for option in options}:
                            decision_type = "reject"
                        if decision_type == "approve_always":
                            if tool_name == "execute" and execute_key is not None:
                                self._allowed_execute_commands.setdefault(session_id, set()).add(
                                    execute_key
                                )
                            elif tool_name != "execute":
                                self._allowed_command_types.setdefault(session_id, set()).add(
                                    (tool_name, None)
                                )
                            user_decisions.append({"type": "approve"})
                        elif tool_name == "write_todos" and decision_type == "reject":
                            await self._clear_plan(session_id)
                            user_decisions.append(
                                {
                                    "type": decision_type,
                                    "feedback": (
                                        "The user rejected the plan. Please ask them for feedback "
                                        "on how the plan can be improved, then create a new "
                                        "and improved plan using this same write_todos tool."
                                    ),
                                }
                            )
                        elif tool_name == "write_todos" and decision_type == "approve":
                            # Store the approved plan for future comparisons
                            self._session_plans[session_id] = tool_args.get("todos", [])
                            user_decisions.append({"type": decision_type})
                        else:
                            user_decisions.append({"type": decision_type})
                    else:
                        # User cancelled, treat as rejection
                        user_decisions.append({"type": "reject"})

                        # If cancelling a plan, clear it
                        if tool_name == "write_todos":
                            await self._clear_plan(session_id)
        return user_decisions


async def _serve_test_agent() -> None:
    """Run test agent from the root of the repository with ACP integration."""
    from dotenv import load_dotenv  # noqa: PLC0415  # lazy import for dev-only entry point

    load_dotenv()

    checkpointer: Checkpointer = MemorySaver()

    def build_agent(context: AgentSessionContext) -> CompiledStateGraph:
        """Agent factory based in the given root directory."""
        agent_root_dir = context.cwd

        ephemeral_backend = StateBackend()
        backend = CompositeBackend(
            default=FilesystemBackend(root_dir=agent_root_dir, virtual_mode=True),
            routes={
                "/memories/": ephemeral_backend,
                "/conversation_history/": ephemeral_backend,
            },
        )

        return create_deep_agent(
            model="openai:gpt-5.2",
            checkpointer=checkpointer,
            backend=backend,
        )

    acp_agent = AgentServerACP(agent=build_agent)
    await run_acp_agent(acp_agent)
