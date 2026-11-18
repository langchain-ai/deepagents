"""dcode's ACP server: the `deepagents-acp` server with dcode's hooks."""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast, override
from uuid import uuid4

from acp.exceptions import RequestError
from acp.schema import McpCapabilities, PromptResponse, SessionInfo
from deepagents_acp.server import (
    AgentFactory,
    AgentServerACP,
    AgentSessionContext,
    ToolCallDisplay,
)
from langchain_core.messages import HumanMessage

from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.approval_mode import (
    APPROVAL_MODE_NAMESPACE,
    ApprovalMode,
    approval_mode_key,
    approval_mode_payload,
)
from deepagents_code.auto_mode import USER_PROMPT_METADATA_KEY, user_prompt_metadata

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from acp.schema import (
        AvailableCommand,
        ClientCapabilities,
        SessionConfigOptionSelect,
        TerminalAuthMethod,
    )
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import BaseTool
    from langgraph.pregel import Pregel
    from langgraph.store.base import BaseStore
    from langgraph.types import Command, Interrupt

    from deepagents_code.mcp_tools import MCPServerInfo, MCPSessionManager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _PromptTurn:
    """The user's text for one ACP prompt, and the Auto turn id its runs share."""

    text: str
    turn_id: str


_prompt: ContextVar[_PromptTurn | None] = ContextVar("acp_auto_prompt", default=None)


class _AutoGraph:
    """Add trusted Auto control state to ACP graph runs."""

    def __init__(self, graph: Pregel[Any, Any, Any, Any], store: BaseStore) -> None:
        self._graph = graph
        self._store = store
        self.checkpointer = graph.checkpointer
        self._turn_id = ""

    async def astream(
        self,
        value: dict[str, Any] | Command,
        *,
        config: RunnableConfig,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        session_id = config["configurable"]["thread_id"]
        prompt = _prompt.get()
        if prompt is not None:
            # Resumes keep the prompt's id: `ask_user` answers count within one turn.
            self._turn_id = prompt.turn_id
        key = approval_mode_key(session_id)
        self._store.put(
            APPROVAL_MODE_NAMESPACE,
            key,
            dict(approval_mode_payload(mode=ApprovalMode.AUTO)),
        )
        if prompt is not None and isinstance(value, dict):
            messages = list(value.get("messages", []))
            if messages:
                messages[-1] = HumanMessage(
                    content=messages[-1]["content"],
                    additional_kwargs={
                        # Keep markers such as a skill invocation's `__skill`.
                        **messages[-1].get("additional_kwargs", {}),
                        USER_PROMPT_METADATA_KEY: user_prompt_metadata(
                            prompt.text, [], turn_id=self._turn_id
                        ),
                    },
                )
                value = {**value, "messages": messages}
        context = CLIContextSchema(
            approval_mode=ApprovalMode.AUTO.value,
            auto_approve=True,
            approval_mode_key=key,
            thread_id=session_id,
            turn_id=self._turn_id,
        )
        graph = cast("Any", self._graph)
        async for chunk in graph.astream(
            value, config=config, context=context, **kwargs
        ):
            yield chunk

    async def aget_state(self, config: RunnableConfig) -> object:
        return await self._graph.aget_state(config)

    async def aupdate_state(
        self,
        config: RunnableConfig,
        values: dict[str, Any],
        *,
        as_node: str | None = None,
    ) -> RunnableConfig:
        return await self._graph.aupdate_state(config, values, as_node=as_node)

    def aget_state_history(self, config: RunnableConfig) -> AsyncIterator[Any]:
        return self._graph.aget_state_history(config)


@dataclass(frozen=True, slots=True)
class AcpLaunch:
    """What dcode's ACP server needs from the launch command line."""

    model_name: str | None
    """Launch `--model`, which outranks saved models."""
    model_params: dict[str, Any] | None
    profile_override: dict[str, Any] | None
    adopt_launch_model: Callable[[], list[dict[str, str]]]
    """Create the launch model and return the catalog; raises until one resolves."""
    launch_model: Callable[[], str | None]
    """The resolved launch model spec, or `None` before sign-in."""
    assistant_id: str = "agent"
    """Agent whose user skill directory the `/` menu lists."""
    no_mcp: bool = False
    """`--no-mcp`: connect no MCP servers, including the ones a client supplies."""


@dataclass(frozen=True, slots=True)
class ClientMcp:
    """Connections to the MCP servers one opening of a session's client supplied."""

    tools: list[BaseTool] = field(default_factory=list)
    manager: MCPSessionManager | None = None
    infos: list[MCPServerInfo] = field(default_factory=list)

    async def close(self) -> None:
        """Close the connections."""
        if self.manager is not None:
            try:
                await self.manager.cleanup()
            except Exception:
                logger.warning("Client MCP cleanup failed", exc_info=True)


@dataclass(frozen=True, slots=True)
class SessionBuild:
    """A session's agent graph and what building it decided."""

    graph: Pregel[Any, Any, Any, Any]
    context_limit: int | None
    """The session model's context window, if its profile has one."""
    model_params: dict[str, Any] | None
    """The model params the session uses, for side calls such as titles."""
    tool_displays: Mapping[str, ToolCallDisplay] = field(default_factory=dict)
    """How to show calls to the session's MCP tools, by the agent's name for each."""


SessionFactory = Callable[[AgentSessionContext, ClientMcp], SessionBuild]
"""Builds a session's agent given the session and its client's MCP connections."""


async def _load_client_mcp(context: AgentSessionContext, *, no_mcp: bool) -> ClientMcp:
    """Connect the MCP servers the session's client supplied.

    Returns:
        The connections; empty when there is nothing to connect or the client's
        config is invalid.
    """
    from deepagents_code.acp_host import client_mcp_config, redact_client_errors
    from deepagents_code.mcp_tools import load_mcp_tools_from_config

    config = None if no_mcp else client_mcp_config(context.mcp_servers)
    if config is None:
        return ClientMcp()
    try:
        tools, manager, infos = await load_mcp_tools_from_config(
            config, cwd=context.cwd
        )
    except (TypeError, ValueError) as exc:
        # The message can quote client config, which may hold tokens.
        logger.warning("Ignoring client MCP servers: %s", type(exc).__name__)
        return ClientMcp()
    return ClientMcp(tools, manager, redact_client_errors(infos))


class DcodeAgentServer(AgentServerACP):
    """dcode over ACP: sign-in, readiness, modes, effort, questions, skills, and MCP.

    Sessions in Auto mode run through `_AutoGraph`, which supplies the trusted
    classifier context the TUI would. Each opening of a session gets its own
    connections to the client's MCP servers, closed with the session.
    """

    internal_model_sources = AgentServerACP.internal_model_sources | {
        "auto_mode_classifier"
    }

    def __init__(
        self,
        agent: SessionFactory,
        *,
        launch: AcpLaunch,
        store: BaseStore,
        **kwargs: Any,
    ) -> None:
        """Wrap dcode's session factory with client MCP and Auto-mode handling."""
        self._launch = launch
        self._builds: dict[str, SessionBuild] = {}
        self._client_mcp: dict[str, ClientMcp] = {}

        async def build(
            context: AgentSessionContext,
        ) -> Pregel[Any, Any, Any, Any] | _AutoGraph:
            built = agent(context, await self._connect_client_mcp(context))
            self._builds[context.session_id] = built
            graph = built.graph
            return _AutoGraph(graph, store) if context.mode == "auto" else graph

        super().__init__(cast("AgentFactory", build), **kwargs)

    async def _connect_client_mcp(self, context: AgentSessionContext) -> ClientMcp:
        """Return the session's client MCP connections, made once per opening.

        `session_closed` drops them, and the server never reopens a session it
        still holds or builds for one after closing it, so the session ID keys
        one opening.
        """
        cached = self._client_mcp.get(context.session_id)
        if cached is not None:
            return cached
        loaded = await _load_client_mcp(context, no_mcp=self._launch.no_mcp)
        # Keep the first of two concurrent connects; an agent may already use it.
        cached = self._client_mcp.get(context.session_id)
        if cached is not None:
            await loaded.close()
            return cached
        self._client_mcp[context.session_id] = loaded
        return loaded

    async def close_client_connections(self) -> None:
        """Close every session's client MCP connections, at server shutdown."""
        for client in self._client_mcp.values():
            await client.close()
        self._client_mcp.clear()

    @override
    def auth_methods(
        self, client_capabilities: ClientCapabilities
    ) -> list[TerminalAuthMethod]:
        from deepagents_code.acp_host import sign_in_methods

        return sign_in_methods(client_capabilities)

    @override
    def default_model(self) -> str | None:
        # Never default new sessions to a catalog entry the user didn't choose.
        return self._launch.launch_model()

    @override
    async def check_ready(self, context: AgentSessionContext) -> None:
        from deepagents_code.acp_host import readiness_error
        from deepagents_code.model_config import ModelConfigError, clear_caches
        from deepagents_code.model_readiness import readiness_problem

        if context.model is None:
            # `dcode auth login` runs in another process; reread what it saved.
            clear_caches()
        problem = readiness_problem(
            model_override=context.model or self._launch.model_name
        )
        if problem is not None:
            raise readiness_error(problem)
        if context.model is not None:
            return
        try:
            self.set_models(self._launch.adopt_launch_model())
        except ModelConfigError as exc:
            raise RequestError.invalid_params({"message": str(exc)}) from exc

    @override
    def context_window(self, context: AgentSessionContext) -> int | None:
        built = self._builds.get(context.session_id)
        return built.context_limit if built is not None else None

    @override
    def tool_call_display(
        self, context: AgentSessionContext, *, name: str, args: Mapping[str, Any]
    ) -> ToolCallDisplay | None:
        built = self._builds.get(context.session_id)
        return built.tool_displays.get(name) if built is not None else None

    @override
    def session_cost(self, values: Mapping[str, Any]) -> float | None:
        cost = values.get("_session_cost_usd")
        return float(cost) if isinstance(cost, int | float) and cost > 0 else None

    @override
    async def session_title(
        self, context: AgentSessionContext, messages: Sequence[Any]
    ) -> str | None:
        from deepagents_code.thread_titles import generate_thread_name

        spec = context.model or self._launch.launch_model()
        if spec is None:
            return await super().session_title(context, messages)
        built = self._builds.get(context.session_id)
        return await generate_thread_name(
            spec,
            messages,
            thread_id=context.session_id,
            model_params=built.model_params if built is not None else None,
        )

    @override
    def available_commands(
        self, context: AgentSessionContext
    ) -> list[AvailableCommand]:
        from deepagents_code.acp_host import skill_commands

        return skill_commands(self._launch.assistant_id, context.cwd)

    @override
    async def command_input(
        self, context: AgentSessionContext, name: str, args: str
    ) -> dict[str, Any] | None:
        from deepagents_code.skills.invocation import build_skill_invocation_envelope

        envelope = build_skill_invocation_envelope(name.lower(), args)
        message = {"role": "user", "content": envelope.prompt}
        return {
            "messages": [{**message, **envelope.message_kwargs}],
            "pinned_skills": [envelope.skill_name],
        }

    @override
    async def session_closed(self, session_id: str) -> None:
        self._builds.pop(session_id, None)
        if client := self._client_mcp.pop(session_id, None):
            await client.close()

    @override
    async def saved_sessions(self, cwd: str | None) -> list[SessionInfo]:
        from deepagents_code.sessions import list_acp_sessions

        return [
            SessionInfo(
                session_id=row.thread_id,
                cwd=row.cwd,
                title=row.title or None,
                updated_at=row.updated_at,
            )
            for row in await list_acp_sessions(cwd)
        ]

    @override
    async def delete_saved_session(self, session_id: str) -> None:
        from deepagents_code.sessions import delete_thread

        await delete_thread(session_id)

    @override
    def mcp_capabilities(self) -> McpCapabilities:
        if self._launch.no_mcp:
            return McpCapabilities()
        return McpCapabilities(http=True, sse=True)

    @override
    def extra_config_options(
        self, context: AgentSessionContext
    ) -> list[SessionConfigOptionSelect]:
        from deepagents_code.acp_host import effort_option

        option = effort_option(
            context.model,
            self._launch.model_params,
            picked=context.option("effort"),
            profile_override=self._launch.profile_override,
        )
        return [option] if option is not None else []

    @override
    async def handle_interrupt(self, session_id: str, interrupt: Interrupt) -> object:
        from deepagents_code.acp_host import ask_user_via_elicitation

        value = interrupt.value
        if isinstance(value, dict) and value.get("type") == "ask_user":
            return await ask_user_via_elicitation(
                self.client, self.client_capabilities, session_id, value
            )
        return await super().handle_interrupt(session_id, interrupt)

    async def prompt(
        self,
        prompt: Sequence[Any],
        session_id: str,
        message_id: str | None = None,
        **kwargs: Any,
    ) -> PromptResponse:
        """Run an ACP prompt with trusted classifier metadata.

        Returns:
            The ACP prompt response.
        """
        from deepagents_code.acp_host import typed_prompt_text

        text = typed_prompt_text(prompt)
        token = _prompt.set(_PromptTurn(text=text, turn_id=uuid4().hex))
        try:
            return await super().prompt(
                list(prompt), session_id, message_id=message_id, **kwargs
            )
        finally:
            _prompt.reset(token)
