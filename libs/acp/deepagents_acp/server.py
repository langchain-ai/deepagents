"""ACP server implementation for Deep Agents."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, TypeGuard, cast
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
    AudioContentBlock,
    ClientCapabilities,
    EmbeddedResourceContentBlock,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    McpServerStdio,
    PermissionOption,
    PromptCapabilities,
    ResourceContentBlock,
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionModeState,
    SseMcpServer,
    TextContentBlock,
    ToolCallUpdate,
)
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain_core.exceptions import ModelRefusalError
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot

from deepagents_acp._errors import turn_error
from deepagents_acp._messages import _content_updates, _prompt_content, _stop_reason
from deepagents_acp._replay import _history_messages, _replay_updates
from deepagents_acp._session import _Turn
from deepagents_acp._tool_calls import (
    _fail_open_calls,
    _finish_tool_call,
    _plan_update,
    _start_message_tool_calls,
    _start_streamed_tool_calls,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterable, Mapping, Sequence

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

logger = logging.getLogger(__name__)

_ACP_MODE_METADATA_KEY = "acp_mode"
_ACP_MODEL_METADATA_KEY = "acp_model"
_ACP_SESSION_METADATA_KEY = "acp_session"

_UNSUPPORTED_INTERRUPT = (
    "ACP limitation: this agent raised a free-form LangGraph interrupt(), which ACP "
    "cannot display.\n\n"
    "ACP only supports human-in-the-loop permission prompts with a fixed set of "
    "decisions (approve/reject/edit).\n"
    "Spec: https://agentclientprotocol.com/protocol/overview\n\n"
    "Fix: use LangChain HumanInTheLoopMiddleware-style interrupts "
    "(action_requests/review_configs).\n"
    "Docs: https://docs.langchain.com/oss/python/langchain/human-in-the-loop\n\n"
    "This is a protocol limitation, not a bug in the agent."
)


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
        self._turns: dict[str, asyncio.Task[PromptResponse]] = {}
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
        """Cancel the session's running turn; its `session/prompt` returns `cancelled`."""
        turn = self._turns.get(session_id)
        # A turn already cancelling is closing its graph; a second cancel would cut that short.
        if turn is not None and not turn.done() and not turn.cancelling():
            turn.cancel()

    async def _log_text(self, session_id: str, text: str) -> None:
        """Send a text message update to the client."""
        update = AgentMessageChunk(
            session_update="agent_message_chunk", content=TextContentBlock(type="text", text=text)
        )
        await self._send(session_id, update)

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
        await self._send(session_id, _plan_update([]))
        # Clear the stored plan for this session
        self._session_plans[session_id] = []

    async def _send(self, session_id: str, update: Any) -> None:  # any ACP session update
        """Send one session update to the client."""
        await self._conn.session_update(session_id=session_id, update=update, source="DeepAgent")

    async def _send_all(self, session_id: str, updates: Iterable[Any]) -> None:
        """Send session updates one at a time, taking each only once the last is sent."""
        for update in updates:
            await self._send(session_id, update)

    async def _fail_open_tool_calls(self, session_id: str, turn: _Turn) -> None:
        """Close every tool call left open when a turn ends."""
        for update in _fail_open_calls(turn.calls):
            with contextlib.suppress(Exception):
                await self._send(session_id, update)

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
        history = agent.aget_state_history(self._session_config(session_id))
        await self._send_all(session_id, _replay_updates(await _history_messages(history)))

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

    async def prompt(  # ty: ignore[invalid-method-override]  # keeps public positional order; ACP calls by keyword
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
        """Run one turn and stream it to the client.

        The turn runs as its own task so `session/cancel` can stop it at any
        await, including inside a long tool call.
        """
        if session_id in self._turns:
            raise RequestError.invalid_request(
                {"message": "A prompt is already running in this session"}
            )
        turn = self._turns[session_id] = asyncio.create_task(self._run_turn(prompt, session_id))
        try:
            return await turn
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if turn.cancelled() and (current is None or not current.cancelling()):
                return PromptResponse(stop_reason="cancelled")
            raise
        finally:
            del self._turns[session_id]

    async def _run_turn(self, prompt: Sequence[Any], session_id: str) -> PromptResponse:
        """Run one turn, reporting any failure as a readable `RequestError`."""
        try:
            return await self._stream_turn(prompt, session_id)
        except RequestError:
            raise
        except Exception as exc:
            # Raising a `RequestError` skips the SDK's own logging, so log the traceback here.
            logger.exception("Turn failed in session %s", session_id)
            raise turn_error(exc) from exc

    async def _stream_turn(self, prompt: Sequence[Any], session_id: str) -> PromptResponse:
        """Stream the agent until it finishes, resolving interrupts along the way."""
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

        turn = _Turn()
        config = self._session_config(session_id)
        graph_input: Any = {
            "messages": [{"role": "user", "content": _prompt_content(prompt, self._cwd)}]
        }
        try:
            while True:
                interrupts = await self._stream(session_id, agent, graph_input, config, turn)
                if not interrupts:
                    return PromptResponse(stop_reason=turn.stop_reason)
                decisions = await self._handle_interrupts(
                    current_state=await agent.aget_state(config),
                    session_id=session_id,
                    pending_interrupts=interrupts,
                )
                graph_input = Command(resume={"decisions": decisions})
        except ModelRefusalError:
            # Deep Agents raises on a refusal block; its text has already streamed.
            return PromptResponse(stop_reason="refusal")
        except asyncio.CancelledError:
            # The client marks open calls cancelled itself; `failed` would overwrite that.
            turn.calls.clear()
            raise
        finally:
            # Also closes calls a graph ended without running, such as after a hook jumps to end.
            await self._fail_open_tool_calls(session_id, turn)

    async def _stream(
        self,
        session_id: str,
        agent: CompiledStateGraph,
        graph_input: Any,  # graph input or resume `Command`
        config: RunnableConfig,
        turn: _Turn,
    ) -> list[Interrupt]:
        """Stream one graph run to the client and return the interrupts it raised."""
        interrupts: list[Interrupt] = []
        stream = cast(
            "AsyncGenerator[Any, None]",
            agent.astream(
                graph_input, config=config, stream_mode=["messages", "updates"], subgraphs=True
            ),
        )
        # Closed explicitly, so a cancelled turn stops the graph's running nodes before it returns.
        async with contextlib.aclosing(stream) as chunks:
            async for chunk in chunks:
                if not isinstance(chunk, tuple) or len(chunk) != 3:  # noqa: PLR2004  # (namespace, mode, data)
                    continue
                namespace, stream_mode, data = chunk
                if stream_mode == "updates":
                    await self._handle_updates(session_id, turn, tuple(namespace), data, interrupts)
                else:
                    await self._handle_message(session_id, turn, tuple(namespace), data)
        return interrupts

    async def _handle_updates(
        self,
        session_id: str,
        turn: _Turn,
        namespace: tuple[str, ...],
        updates: Any,  # LangGraph node updates
        interrupts: list[Interrupt],
    ) -> None:
        """Collect interrupts and the tool calls of finished model messages."""
        if not isinstance(updates, dict):
            return
        for interrupt in updates.get("__interrupt__") or ():
            if not isinstance(interrupt.value, dict):
                raise RequestError(
                    -32600, _UNSUPPORTED_INTERRUPT, {"interrupt_value": interrupt.value}
                )
            interrupts.append(interrupt)
        model = updates.get("model")
        messages = model.get("messages") if isinstance(model, dict) else None
        for message in messages if isinstance(messages, list) else ():
            if getattr(message, "type", None) != "ai":
                continue
            await self._send_all(session_id, _start_message_tool_calls(turn.calls, message))
            if not namespace:
                turn.stop_reason = _stop_reason(message) or "end_turn"

    async def _handle_message(
        self,
        session_id: str,
        turn: _Turn,
        namespace: tuple[str, ...],
        data: Any,  # (message chunk, metadata) from the messages stream
    ) -> None:
        """Forward a streamed message chunk or tool result to the client."""
        message_chunk, _ = data
        if isinstance(message_chunk, str):
            if not namespace:
                await self._log_text(text=message_chunk, session_id=session_id)
            return
        if getattr(message_chunk, "type", None) == "tool":
            await self._send_all(session_id, _finish_tool_call(turn.calls, message_chunk))
            return
        # Only the top-level graph reports text to the client. Subagent text and
        # reasoning stay internal; their tool calls are still shown.
        if not namespace:
            await self._send_all(session_id, _content_updates(message_chunk))
        # Emitted after the content above so a chunk that carries both keeps
        # the block order that session replay uses.
        started = _start_streamed_tool_calls(turn.chunks, turn.calls, message_chunk, namespace)
        await self._send_all(session_id, started)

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
