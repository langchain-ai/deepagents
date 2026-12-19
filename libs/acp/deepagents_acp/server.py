"""ACP server implementation for Deep Agents."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from typing import TYPE_CHECKING, Any, TypeGuard, cast
from uuid import uuid4

from acp import (
    Agent as ACPAgent,
    DeleteSessionResponse,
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
    CloseSessionResponse,
    EmbeddedResourceContentBlock,
    HttpMcpServer,
    ImageContentBlock,
    Implementation,
    ListSessionsResponse,
    McpServerStdio,
    PromptCapabilities,
    ResourceContentBlock,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionConfigOptionBoolean,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SessionModeState,
    SessionResumeCapabilities,
    SseMcpServer,
    TextContentBlock,
)
from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain_core.exceptions import ModelRefusalError
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from deepagents_acp._errors import turn_error
from deepagents_acp._messages import _content_updates, _prompt_content, _stop_reason
from deepagents_acp._permissions import (
    _PLAN_REJECTED,
    _execute_arguments,
    _permission_options,
    _permission_request,
    _permission_tool_call_id,
    _plan_text,
)
from deepagents_acp._replay import _history_messages, _replay_updates
from deepagents_acp._session import AgentSessionContext, McpServer, _Session, _Turn
from deepagents_acp._tool_calls import (
    _fail_open_calls,
    _finish_tool_call,
    _plan_entries,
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

    from deepagents_acp._permissions import _ExecuteKey

# agent-client-protocol v0.9.0+ removed the SessionConfigOption wrapper; config
# options are now bare SessionConfigOptionSelect instances. Resolve dynamically
# so the module imports cleanly under both v0.8.x and v0.9+.
SessionConfigOption: Any = getattr(_acp_schema, "SessionConfigOption", None)
"""Compatibility alias for the optional ACP `SessionConfigOption` wrapper."""

_MCP_SERVER_TYPES = (HttpMcpServer, SseMcpServer, AcpMcpServer, McpServerStdio)
"""Runtime MCP server classes used to detect legacy positional `new_session` calls."""

logger = logging.getLogger(__name__)

_ACP_MODE_METADATA_KEY = "acp_mode"
_ACP_MODEL_METADATA_KEY = "acp_model"
_ACP_SESSION_METADATA_KEY = "acp_session"
_SESSION_PAGE_SIZE = 50
_CLOSE_DEADLINE_SECONDS = 5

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


def _same_cwd(saved: object, cwd: str) -> bool:
    """Return whether a saved cwd names `cwd` once both paths are normalized."""
    if not isinstance(saved, str):
        return False
    return os.path.normcase(os.path.normpath(saved)) == os.path.normcase(os.path.normpath(cwd))


def _check_saved_session(session_id: str, cwd: str, metadata: Mapping[str, Any]) -> None:
    """Refuse to load a thread that isn't an ACP session or belongs to another cwd.

    Raises:
        RequestError: `resource_not_found` or `invalid_params`.
    """
    if metadata.get(_ACP_SESSION_METADATA_KEY) is not True:
        raise RequestError.resource_not_found(session_id)
    if not _same_cwd(metadata.get("cwd"), cwd):
        raise RequestError.invalid_params(
            {"cwd": "must match the working directory used to create the session"}
        )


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
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        """Initialize the ACP agent server with the given agent factory or compiled graph.

        Args:
            agent: Either a compiled state graph or a factory function that creates one
            modes: Optional mode configuration (deprecated, use config_options instead)
            models: Optional list of available models with 'value', 'name', and optionally
              'description'
            load_sessions: Advertise and implement durable `session/load`. The agent graph
              must use a checkpointer that survives server restarts.
            checkpointer: The checkpointer the agent graphs share, if any. Lets the
              server list, read, and delete saved sessions without building an agent.
        """
        super().__init__()
        self._checkpointer = checkpointer
        self._lists_sessions = load_sessions and checkpointer is not None
        self._agent_factory = agent
        self._sessions: dict[str, _Session] = {}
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
        session = self._peek(session_id)

        # Add mode selector if modes are configured
        if self._modes is not None:
            current_mode = session.mode or self._modes.current_mode_id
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
            current_model = session.model or self._models[0]["value"]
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
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(),
                    resume=SessionResumeCapabilities() if self._load_sessions else None,
                    list=SessionListCapabilities() if self._lists_sessions else None,
                    delete=SessionDeleteCapabilities() if self._lists_sessions else None,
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
        session = self._begin_session(session_id, cwd)
        session.mcp_servers = mcp_servers
        self._initialize_session_options(session)

        # Build config options if we have modes or models
        config_options = None
        if self._modes is not None or self._models is not None:
            config_options = self._build_config_options(session_id)

        # Return response with both modes (for backward compatibility) and config_options
        response = NewSessionResponse(
            session_id=session_id,
            modes=self._modes if self._modes is not None else None,
            config_options=config_options,
        )
        # Last, so a session that fails to set up leaves nothing in history.
        if self._load_sessions:
            try:
                await self._persist_session(session_id)
            except BaseException:
                await self._discard_session(session_id)
                raise
        return response

    async def load_session(  # ty: ignore[invalid-method-override]  # Keep our public positional order; the ACP router calls by keyword
        self,
        cwd: str,
        session_id: str,
        additional_directories: list[str] | None = None,  # noqa: ARG002  # capability is not advertised
        mcp_servers: list[McpServer] | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> LoadSessionResponse:
        """Restore and replay a persisted ACP session."""
        session = await self._open_saved_session(
            "session/load", cwd, session_id, mcp_servers, replay=True
        )
        return LoadSessionResponse(
            modes=session.mode_state,
            config_options=self._build_config_options(session_id) or None,
        )

    async def resume_session(
        self,
        session_id: str,
        cwd: str,
        additional_directories: list[str] | None = None,  # noqa: ARG002  # capability is not advertised
        mcp_servers: list[McpServer] | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> ResumeSessionResponse:
        """Reopen a persisted ACP session without replaying its history."""
        session = await self._open_saved_session("session/resume", cwd, session_id, mcp_servers)
        return ResumeSessionResponse(
            modes=session.mode_state,
            config_options=self._build_config_options(session_id) or None,
        )

    async def _open_saved_session(
        self,
        method: str,
        cwd: str,
        session_id: str,
        mcp_servers: list[McpServer] | None,
        *,
        replay: bool = False,
    ) -> _Session:
        """Restore a saved session's options, build its agent, and optionally replay it.

        Raises:
            RequestError: `method_not_found` without durable sessions, `invalid_request`
                for a session that is already open, or the saved-session errors.
        """
        if not self._load_sessions:
            raise RequestError.method_not_found(method)
        session = self._begin_session(session_id, cwd)
        # A close meanwhile cancels this task, which discards the session below.
        session.opening = asyncio.current_task()
        try:
            session.mcp_servers = list(mcp_servers or [])
            self._initialize_session_options(session)
            metadata = await self._session_metadata(session_id)
            _check_saved_session(session_id, cwd, metadata)
            context = self._session_context(session_id)
            self._restore_session_options(session, metadata)
            if self._session_context(session_id) != context:
                session.agent = None
            agent = self._checkpointed_agent(session_id)
            if replay:
                await self._replay_session(session_id, agent)
        except BaseException:
            await self._discard_session(session_id)
            raise
        session.opening = None
        return session

    def _begin_session(self, session_id: str, cwd: str) -> _Session:
        """Add a record for a session that is not open.

        Raises:
            RequestError: `invalid_request` when the session is already open here.
        """
        if session_id in self._sessions:
            raise RequestError.invalid_request(
                {"message": "The session is already open; close it first"}
            )
        session = self._sessions[session_id] = _Session(cwd=cwd)
        return session

    async def _discard_session(self, session_id: str) -> None:
        """Release and forget a session; a failing `session_closed` is logged, not raised."""
        try:
            await self.session_closed(session_id)
        except Exception:  # noqa: BLE001  # cleanup must not mask the error being handled
            logger.warning("Releasing session %s failed", session_id, exc_info=True)
        finally:
            self._forget_session(session_id)

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> ListSessionsResponse:
        """List saved ACP sessions, newest first, a page at a time."""
        if not self._lists_sessions:
            method = "session/list"
            raise RequestError.method_not_found(method)
        if cursor is not None and not (cursor.isascii() and cursor.isdigit()):
            raise RequestError.invalid_params({"cursor": cursor})
        sessions = await self.saved_sessions(cwd)
        start = int(cursor or 0)
        end = start + _SESSION_PAGE_SIZE
        return ListSessionsResponse(
            sessions=sessions[start:end],
            next_cursor=str(end) if end < len(sessions) else None,
        )

    async def saved_sessions(self, cwd: str | None) -> list[SessionInfo]:
        """Return the sessions created over ACP, newest first, optionally for one cwd.

        Only threads this server marked as ACP sessions are listed, so every
        listed session can be loaded. Override to read a faster index.
        """
        if self._checkpointer is None:
            return []
        latest: dict[str, Any] = {}
        async for saved in self._checkpointer.alist(None, filter={_ACP_SESSION_METADATA_KEY: True}):
            configurable = saved.config["configurable"]
            thread_id = configurable["thread_id"]
            if configurable.get("checkpoint_ns") or thread_id in latest:
                continue
            latest[thread_id] = saved
        sessions = [
            SessionInfo(
                session_id=thread_id,
                cwd=saved.metadata["cwd"],
                updated_at=saved.checkpoint.get("ts"),
            )
            for thread_id, saved in latest.items()
            if isinstance(saved.metadata.get("cwd"), str)
            and (cwd is None or _same_cwd(saved.metadata["cwd"], cwd))
        ]
        return sorted(sessions, key=lambda info: info.updated_at or "", reverse=True)

    async def close_session(
        self,
        session_id: str,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> CloseSessionResponse:
        """Cancel the session's running turn and release everything it holds.

        Waits for the turn to end, so nothing from this session runs after the
        close returns. A session still opening is closed by cancelling its load
        or resume, which then fails.
        """
        session = self._sessions.get(session_id)
        if session is None:
            return CloseSessionResponse()
        if session.closing:
            raise RequestError.invalid_request({"message": "The session is closing"})
        if session.opening is not None:
            session.opening.cancel()
            await asyncio.wait({session.opening})
            return CloseSessionResponse()
        session.closing = True
        try:
            if (turn := session.turn) is not None:
                await self.cancel(session_id)
                await asyncio.wait({turn})
            await self._save_before_close(session_id)
        finally:
            await self._discard_session(session_id)
        return CloseSessionResponse()

    async def aclose(self) -> None:
        """Close every open session, for when the client connection ends.

        Clients often exit without `session/close`. Await this after
        `run_agent` returns and before closing what sessions use, such as the
        checkpointer.
        """
        for session_id, session in list(self._sessions.items()):
            if not session.closing:
                await self.close_session(session_id)

    async def _save_before_close(self, session_id: str) -> None:
        """Save option changes a closing session hasn't written yet, within the deadline."""
        if not self._sessions[session_id].unsaved_options:
            return
        try:
            await asyncio.wait_for(
                self._persist_session(session_id), timeout=_CLOSE_DEADLINE_SECONDS
            )
        except Exception:  # noqa: BLE001  # a failed save must not stop the close
            logger.warning("Could not save options for closing session", exc_info=True)

    async def delete_session(
        self,
        session_id: str,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> DeleteSessionResponse:
        """Close a saved ACP session and delete its history."""
        if not self._lists_sessions:
            method = "session/delete"
            raise RequestError.method_not_found(method)
        metadata = await self._session_metadata(session_id)
        if metadata.get(_ACP_SESSION_METADATA_KEY) is not True:
            raise RequestError.resource_not_found(session_id)
        await self.close_session(session_id)
        # Held as closing while deleting, so the session can't be reopened meanwhile.
        self._begin_session(session_id, str(metadata.get("cwd", ""))).closing = True
        try:
            await self.delete_saved_session(session_id)
        finally:
            self._forget_session(session_id)
        return DeleteSessionResponse()

    async def delete_saved_session(self, session_id: str) -> None:
        """Delete a saved session's history. Override to clean up related records too."""
        if self._checkpointer is not None:
            await self._checkpointer.adelete_thread(session_id)

    async def session_closed(self, session_id: str) -> None:
        """Release resources an override holds for a session that is closing."""
        del session_id

    async def set_session_mode(  # ty: ignore[invalid-method-override]  # Keep our public positional order; the ACP router calls by keyword
        self,
        mode_id: str,
        session_id: str,
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> SetSessionModeResponse:
        """Switch the session's mode from the next turn on."""
        await self._change_option(session_id, "mode", mode_id)
        return SetSessionModeResponse()

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,  # noqa: FBT001  # signature fixed by ACP protocol interface
        **kwargs: Any,  # noqa: ARG002  # ACP protocol interface parameter
    ) -> SetSessionConfigOptionResponse:
        """Change a config option from the next turn on and return all options."""
        # Only select-type options (mode, model) are supported; reject boolean values.
        if not isinstance(value, str):
            msg = f"Config option {config_id!r} expects a string value, got {type(value).__name__}"
            raise RequestError(-32602, msg)
        config_options = await self._change_option(session_id, config_id, value)
        return SetSessionConfigOptionResponse(config_options=config_options)

    async def _change_option(
        self, session_id: str, config_id: str, value: str
    ) -> list[SessionConfigOptionSelect | SessionConfigOptionBoolean]:
        """Validate and apply one option, then save it.

        Raises:
            RequestError: `invalid_params` for an unknown option or a value the
                server doesn't offer, `resource_not_found` for a session that is
                not open.
        """
        session = self._require_open(session_id)
        if config_id == "mode" and self._modes is not None:
            state = session.mode_state or self._modes
            if not any(mode.id == value for mode in state.available_modes):
                msg = f"Invalid mode: {value}"
                raise RequestError(-32602, msg)
            session.mode = value
            session.mode_state = SessionModeState(
                available_modes=state.available_modes, current_mode_id=value
            )
        elif config_id == "model" and self._models is not None:
            if not any(model["value"] == value for model in self._models):
                msg = f"Invalid model: {value}"
                raise RequestError(-32602, msg)
            session.model = value
        else:
            msg = f"Unknown config option: {config_id}"
            raise RequestError(-32602, msg)
        # The next use rebuilds the agent; a turn already running keeps its own.
        session.agent = None
        await self._persist_options(session_id)
        return self._build_config_options(session_id)

    def _require_open(self, session_id: str) -> _Session:
        """Return an open session's record, refusing one that is closing or still being restored.

        Raises:
            RequestError: `resource_not_found` for a session that is not open,
                `invalid_request` while it closes or opens.
        """
        session = self._sessions.get(session_id)
        if session is None:
            raise RequestError.resource_not_found(session_id)
        if session.closing:
            raise RequestError.invalid_request({"message": "The session is closing"})
        if session.opening is not None:
            raise RequestError.invalid_request({"message": "The session is still opening"})
        return session

    def _peek(self, session_id: str) -> _Session:
        """Return the session's record, or a blank one when the session isn't open.

        Changes to a blank record are not kept.
        """
        return self._sessions.get(session_id) or _Session(cwd="")

    async def cancel(self, session_id: str, **kwargs: Any) -> None:  # noqa: ARG002  # ACP protocol interface parameters
        """Cancel the session's running turn; its `session/prompt` returns `cancelled`."""
        session = self._peek(session_id)
        turn = session.turn
        # A turn already cancelling is closing its graph, and one saving options has finished
        # its graph; cancelling either would only cut that work short.
        if turn is not None and not turn.done() and not turn.cancelling() and not session.saving:
            turn.cancel()

    async def _log_text(self, session_id: str, text: str) -> None:
        """Send a text message update to the client."""
        update = AgentMessageChunk(
            session_update="agent_message_chunk", content=TextContentBlock(type="text", text=text)
        )
        await self._send(session_id, update)

    async def _clear_plan(self, session_id: str) -> None:
        """Clear the plan by sending an empty plan update.

        Args:
            session_id: The session ID
        """
        await self._send(session_id, _plan_update([]))
        # Clear the stored plan for this session
        self._peek(session_id).plan = []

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

    def _initialize_session_options(self, session: _Session) -> None:
        """Initialize mode and model state for a new or loaded session."""
        if self._modes is not None:
            session.mode = self._modes.current_mode_id
            session.mode_state = self._modes
        if self._models:
            session.model = self._models[0]["value"]

    def _restore_session_options(self, session: _Session, metadata: Mapping[str, Any]) -> None:
        """Restore persisted mode and model selections."""
        saved_mode = metadata.get(_ACP_MODE_METADATA_KEY)
        if self._modes is not None and isinstance(saved_mode, str):
            offered = [mode.id for mode in self._modes.available_modes]
            # A mode no longer offered falls back to the first mode, the most
            # restrictive by convention, not the launch default.
            saved_mode = saved_mode if saved_mode in offered else offered[0]
            session.mode = saved_mode
            session.mode_state = SessionModeState(
                available_modes=self._modes.available_modes,
                current_mode_id=saved_mode,
            )

        saved_model = metadata.get(_ACP_MODEL_METADATA_KEY)
        if (
            self._models
            and isinstance(saved_model, str)
            and any(model["value"] == saved_model for model in self._models)
        ):
            session.model = saved_model

    def _session_config(self, session_id: str) -> RunnableConfig:
        """Build the LangGraph config and durable metadata for an ACP session."""
        session = self._sessions[session_id]
        metadata = {_ACP_SESSION_METADATA_KEY: True, "cwd": session.cwd}
        if session.mode is not None:
            metadata[_ACP_MODE_METADATA_KEY] = session.mode
        if session.model is not None:
            metadata[_ACP_MODEL_METADATA_KEY] = session.model
        return {"configurable": {"thread_id": session_id}, "metadata": metadata}

    def _checkpointed_agent(self, session_id: str) -> CompiledStateGraph:
        """Return the session agent, requiring a configured checkpointer."""
        agent = self._agent_for(session_id)
        if not isinstance(getattr(agent, "checkpointer", None), BaseCheckpointSaver):
            msg = "Durable sessions require an agent compiled with a checkpointer"
            raise RuntimeError(msg)  # noqa: TRY004  # A missing checkpointer is misconfiguration, not a bad argument
        return agent

    async def _session_metadata(self, session_id: str) -> Mapping[str, Any]:
        """Read a session's saved ACP metadata, from the shared checkpointer when there is one."""
        if self._checkpointer is not None:
            saved = await self._checkpointer.aget_tuple(
                {"configurable": {"thread_id": session_id, "checkpoint_ns": ""}}
            )
            return saved.metadata if saved is not None else {}
        agent = self._checkpointed_agent(session_id)
        return (await agent.aget_state(self._session_config(session_id))).metadata or {}

    async def _persist_options(self, session_id: str) -> None:
        """Save option changes now, or when the session's running turn ends.

        Writing a checkpoint while a turn waits on an interrupt would move the
        thread past the interrupt that turn is about to resume.
        """
        if not self._load_sessions:
            return
        session = self._sessions[session_id]
        if session.turn is not None and not session.turn.done():
            session.unsaved_options = True
        else:
            await self._persist_session(session_id)

    async def _save_held_options(self, session_id: str) -> None:
        """Save option changes held back during a turn, and any made while saving.

        A failure keeps them for the next try.
        """
        session = self._sessions[session_id]
        session.saving = True
        try:
            while session.unsaved_options:
                session.unsaved_options = False
                try:
                    await self._persist_session(session_id)
                except Exception:  # noqa: BLE001  # the turn's own outcome must not be replaced
                    session.unsaved_options = True
                    logger.warning(
                        "Could not save options for session %s", session_id, exc_info=True
                    )
                    return
                except BaseException:
                    session.unsaved_options = True
                    raise
        finally:
            session.saving = False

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
        """Discard everything the server holds for a session."""
        self._sessions.pop(session_id, None)

    def _session_context(self, session_id: str) -> AgentSessionContext:
        """Return the context a session's agent is built from."""
        session = self._sessions[session_id]
        default_mode = self._modes.current_mode_id if self._modes is not None else "auto"
        return AgentSessionContext(
            cwd=session.cwd,
            mode=session.mode or default_mode,
            model=session.model if self._models is not None else None,
        )

    def _agent_for(self, session_id: str) -> CompiledStateGraph:
        """Return the session's cached agent, building it on first use."""
        agent = self._sessions[session_id].agent
        return agent if agent is not None else self._reset_agent(session_id)

    def _reset_agent(self, session_id: str) -> CompiledStateGraph:
        """Build the session's agent from its current options and cache it."""
        if isinstance(self._agent_factory, CompiledStateGraph):
            agent = self._agent_factory
        else:
            agent = self._agent_factory(self._session_context(session_id))
        self._sessions[session_id].agent = agent
        return agent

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
        session = self._require_open(session_id)
        if session.turn is not None:
            raise RequestError.invalid_request(
                {"message": "A prompt is already running in this session"}
            )
        turn = session.turn = asyncio.create_task(self._run_turn(prompt, session_id))

        # Released when the task ends, not this request: a turn can outlive a cancelled request.
        def release(task: asyncio.Task[PromptResponse]) -> None:
            if session.turn is task:
                session.turn = None

        turn.add_done_callback(release)
        try:
            return await turn
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if turn.cancelled() and (current is None or not current.cancelling()):
                return PromptResponse(stop_reason="cancelled")
            raise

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
        finally:
            # Inside the turn's task, so a close that waits for the turn also waits for this.
            session = self._peek(session_id)
            if session.unsaved_options and not session.closing:
                await self._save_held_options(session_id)

    async def _stream_turn(self, prompt: Sequence[Any], session_id: str) -> PromptResponse:
        """Stream the agent until it finishes, resolving interrupts along the way."""
        agent = self._agent_for(session_id)
        if getattr(agent, "checkpointer", None) is None:
            agent.checkpointer = MemorySaver()  # Guarded by getattr check above
        turn = _Turn(context=self._session_context(session_id))
        config = self._session_config(session_id)
        graph_input: Any = {
            "messages": [{"role": "user", "content": _prompt_content(prompt, turn.context.cwd)}]
        }
        try:
            while True:
                interrupts = await self._stream(session_id, agent, graph_input, config, turn)
                if not interrupts:
                    return PromptResponse(stop_reason=turn.stop_reason)
                resume = {
                    interrupt.id: await self._resolve_interrupt(session_id, interrupt, turn)
                    for interrupt in interrupts
                }
                graph_input = Command(resume=resume)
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
        interrupts: dict[str, Interrupt] = {}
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
        return list(interrupts.values())

    async def _handle_updates(
        self,
        session_id: str,
        turn: _Turn,
        namespace: tuple[str, ...],
        updates: Any,  # LangGraph node updates
        interrupts: dict[str, Interrupt],
    ) -> None:
        """Collect interrupts and the tool calls of finished model messages."""
        if not isinstance(updates, dict):
            return
        for interrupt in updates.get("__interrupt__") or ():
            interrupts.setdefault(interrupt.id, interrupt)
            turn.interrupt_scopes.setdefault(interrupt.id, namespace[:1])
        model = updates.get("model")
        messages = model.get("messages") if isinstance(model, dict) else None
        for message in messages if isinstance(messages, list) else ():
            if getattr(message, "type", None) != "ai":
                continue
            started = _start_message_tool_calls(turn.calls, message, namespace[:1])
            await self._send_all(session_id, started)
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

    async def _resolve_interrupt(
        self, session_id: str, interrupt: Interrupt, turn: _Turn
    ) -> Any:  # resume value for this interrupt
        """Return the resume value for one human-in-the-loop interrupt.

        Raises:
            RequestError: For any other interrupt, since ACP has no generic way to show it.
        """
        value = interrupt.value
        if not (isinstance(value, dict) and isinstance(value.get("action_requests"), list)):
            # The value is not echoed: it can carry private data a tool put in it.
            raise RequestError(-32600, _UNSUPPORTED_INTERRUPT)
        scope = turn.interrupt_scopes[interrupt.id]
        decisions = [
            await self._hitl_decision(session_id, action, turn, scope)
            for action in value["action_requests"]
        ]
        return {"decisions": decisions}

    async def _hitl_decision(
        self,
        session_id: str,
        action: Mapping[str, Any],
        turn: _Turn,
        scope: tuple[str, ...],
    ) -> dict[str, Any]:
        """Decide one action from an earlier answer, or by asking the client."""
        tool_name = action.get("name", "tool")
        tool_args = action.get("args", {})
        if tool_name == "write_todos" and self._continue_plan(session_id, tool_args):
            return {"type": "approve"}
        # Keyed to the turn's options, the ones that actually run the command.
        arguments = _execute_arguments(tool_args) if tool_name == "execute" else None
        execute_key = (turn.context, arguments) if arguments is not None else None
        permissions = self._peek(session_id).permissions
        remembered = permissions.remembered(tool_name, execute_key)
        if remembered is not None:
            return remembered
        choice = await self._ask_permission(session_id, action, execute_key, turn, scope)
        if choice in {"approve_always", "reject_always"}:
            allow = choice == "approve_always"
            permissions.remember(tool_name, execute_key, allow=allow)
            choice = "approve" if allow else "reject"
        if tool_name == "write_todos":
            return await self._plan_decision(session_id, tool_args, approved=choice == "approve")
        return {"type": choice}

    def _continue_plan(
        self,
        session_id: str,
        tool_args: Any,  # whatever the middleware put in the action
    ) -> bool:
        """Accept an update to a plan the user already approved and that is in progress."""
        session = self._peek(session_id)
        if (
            not isinstance(tool_args, dict)
            or session.plan is None
            or all(entry.status == "completed" for entry in session.plan)
        ):
            return False
        session.plan = _plan_entries(tool_args)
        return True

    async def _ask_permission(
        self,
        session_id: str,
        action: Mapping[str, Any],
        execute_key: _ExecuteKey | None,
        turn: _Turn,
        scope: tuple[str, ...],
    ) -> str:
        """Show the client one action and return the option it picked, `reject` if none."""
        tool_name = action.get("name", "tool")
        tool_args = action.get("args", {})
        if tool_name == "write_todos":
            await self._log_text(session_id=session_id, text=_plan_text(_plan_entries(tool_args)))
        options = _permission_options(tool_name, execute_key)
        tool_call_id = _permission_tool_call_id(turn.calls, action, scope)
        response = await self._conn.request_permission(
            session_id=session_id,
            tool_call=_permission_request(tool_call_id, tool_name, tool_args),
            options=options,
        )
        outcome = response.outcome
        offered = {option.option_id for option in options}
        if outcome.outcome == "selected" and outcome.option_id in offered:
            return outcome.option_id
        return "reject"

    async def _plan_decision(
        self,
        session_id: str,
        tool_args: Any,  # `write_todos` arguments
        *,
        approved: bool,
    ) -> dict[str, Any]:
        """Keep an approved plan, or clear a rejected one and ask the agent for another."""
        if approved:
            self._peek(session_id).plan = _plan_entries(tool_args)
            return {"type": "approve"}
        await self._clear_plan(session_id)
        return {"type": "reject", "message": _PLAN_REJECTED}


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
