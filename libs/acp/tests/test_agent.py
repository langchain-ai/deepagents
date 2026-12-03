from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pytest
from acp.exceptions import RequestError
from acp.interfaces import Client
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AllowedOutcome,
    EmbeddedResourceContentBlock,
    ImageContentBlock,
    McpServerStdio,
    PermissionOption,
    RequestPermissionResponse,
    ResourceContentBlock,
    SessionConfigOptionSelect,
    SessionMode,
    SessionModeState,
    TextContentBlock,
    TextResourceContents,
    ToolCallUpdate,
    UserMessageChunk,
)
from deepagents import create_deep_agent
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools import ToolRuntime
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from deepagents_acp import server as server_module
from deepagents_acp.server import AgentServerACP, AgentSessionContext
from tests.chat_model import GenericFakeChatModel

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


class FakeACPClient(Client):
    def __init__(
        self, *, permission_outcomes: list[Literal["approve", "reject"]] | None = None
    ) -> None:
        self.events: list[dict[str, Any]] = []
        self.permission_outcomes: list[Literal["approve", "reject"]] = list(
            permission_outcomes or ["approve"]
        )

    async def session_update(self, session_id: str, update: Any, source: str) -> None:
        self.events.append(
            {
                "type": "session_update",
                "session_id": session_id,
                "update": update,
                "source": source,
            }
        )

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        self.events.append(
            {
                "type": "request_permission",
                "session_id": session_id,
                "tool_call": tool_call,
                "options": options,
            }
        )
        outcome: Literal["approve", "reject"] = (
            self.permission_outcomes.pop(0) if self.permission_outcomes else "approve"
        )
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=outcome)
        )


class DelayedMemorySaver(MemorySaver):
    """Simulate a persistent checkpointer whose async writes are not immediate."""

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Delay checkpoint visibility until the async write completes."""
        await asyncio.sleep(0.05)
        return await super().aput(config, checkpoint, metadata, new_versions)


async def test_acp_agent_prompt_streams_text() -> None:
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="Hello!")]), stream_delimiter=r"(\s)"
    )
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    session_id = session.session_id

    resp = await agent.prompt([TextContentBlock(type="text", text="Hi")], session_id=session_id)
    assert resp.stop_reason == "end_turn"

    texts: list[str] = []
    for entry in client.events:
        if entry["type"] != "session_update":
            continue
        update = entry["update"]
        if update == AgentMessageChunk(
            session_update="agent_message_chunk",
            content=TextContentBlock(type="text", text="Hello!"),
        ):
            texts.append("Hello!")
    assert texts == ["Hello!"]


async def test_acp_agent_prompt_streams_visible_reasoning_in_block_order() -> None:
    class Graph:
        @staticmethod
        async def astream(*args: Any, **kwargs: Any):
            chunk = AIMessageChunk(
                content=[
                    {"type": "text", "text": "Before"},
                    {"type": "reasoning", "reasoning": "Considering options"},
                    {"type": "text", "text": "After"},
                    {"type": "reasoning", "reasoning": ""},
                    {"type": "reasoning", "reasoning": {"not": "a string"}},
                    {"type": "non_standard", "value": {"type": "redacted_thinking"}},
                ]
            )
            yield ((), "messages", (chunk, {}))
            yield (
                ("subagent",),
                "messages",
                (AIMessageChunk(content=[{"type": "reasoning", "reasoning": "Nested secret"}]), {}),
            )

        async def aget_state(self, config: Any) -> Any:
            class State:
                next = ()
                interrupts: list[Any] = []

            return State()

    agent = AgentServerACP(
        agent=create_deep_agent(
            model=GenericFakeChatModel(messages=iter([])), checkpointer=MemorySaver()
        )
    )
    agent._agent = Graph()  # type: ignore[assignment]
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    response = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )

    assert response.stop_reason == "end_turn"
    updates = [event["update"] for event in client.events]
    assert [update.session_update for update in updates] == [
        "agent_message_chunk",
        "agent_thought_chunk",
        "agent_message_chunk",
    ]
    assert [update.content.text for update in updates] == [
        "Before",
        "Considering options",
        "After",
    ]
    assert isinstance(updates[1], AgentThoughtChunk)


def _streaming_server(chunks: list[tuple[tuple[str, ...], Any]]) -> tuple[Any, FakeACPClient]:
    """Build a server whose graph streams `chunks` as (namespace, message)."""

    class Graph:
        @staticmethod
        async def astream(*args: Any, **kwargs: Any):
            for namespace, chunk in chunks:
                yield (namespace, "messages", (chunk, {}))

        async def aget_state(self, config: Any) -> Any:
            class State:
                next = ()
                interrupts: list[Any] = []

            return State()

    agent = AgentServerACP(
        agent=create_deep_agent(
            model=GenericFakeChatModel(messages=iter([])), checkpointer=MemorySaver()
        )
    )
    agent._agent = Graph()  # type: ignore[assignment]
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]
    return agent, client


async def test_acp_agent_prompt_hides_local_context() -> None:
    agent, client = _streaming_server(
        [
            (
                (),
                HumanMessage(content="internal", additional_kwargs={"lc_source": "local_context"}),
            ),
            ((), AIMessageChunk(content="visible")),
        ]
    )
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    await agent.prompt([TextContentBlock(type="text", text="Hi")], session_id=session.session_id)
    assert [event["update"].content.text for event in client.events] == ["visible"]


async def test_acp_agent_prompt_keeps_whitespace_between_reasoning_deltas() -> None:
    """Reasoning streams one delta at a time, so whitespace-only deltas matter.

    Dropping them concatenates words and collapses paragraph breaks.
    """
    deltas = ["Considering", " ", "options.", "\n\n", "Now deciding."]
    agent, client = _streaming_server(
        [((), AIMessageChunk(content=[{"type": "reasoning", "reasoning": d}])) for d in deltas]
    )
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    response = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )

    assert response.stop_reason == "end_turn"
    updates = [event["update"] for event in client.events]
    assert all(isinstance(update, AgentThoughtChunk) for update in updates)
    assert "".join(update.content.text for update in updates) == (
        "Considering options.\n\nNow deciding."
    )


async def test_acp_agent_prompt_streams_image_and_audio_blocks() -> None:
    """The live path forwards every block type that session replay forwards."""
    agent, client = _streaming_server(
        [
            (
                (),
                AIMessageChunk(
                    content=[
                        {"type": "image", "base64": "aW1n", "mime_type": "image/png"},
                        {"type": "audio", "base64": "c25k", "mime_type": "audio/wav"},
                    ]
                ),
            )
        ]
    )
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    response = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )

    assert response.stop_reason == "end_turn"
    contents = [event["update"].content for event in client.events]
    assert [content.type for content in contents] == ["image", "audio"]
    assert [content.data for content in contents] == ["aW1n", "c25k"]


async def test_acp_agent_prompt_streams_content_before_tool_calls() -> None:
    """Live block order matches replay, which emits content before tool calls."""
    chunk = AIMessageChunk(
        content=[{"type": "text", "text": "Calling a tool"}],
        tool_call_chunks=[
            {
                "name": "ls",
                "args": '{"path": "."}',
                "id": "call-1",
                "index": 0,
                "type": "tool_call_chunk",
            }
        ],
    )
    agent, client = _streaming_server([((), chunk)])
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    response = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )

    assert response.stop_reason == "end_turn"
    kinds = [event["update"].session_update for event in client.events]
    assert kinds.index("agent_message_chunk") < kinds.index("tool_call")


async def test_acp_agent_cancel_stops_prompt() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="Should not appear")]))
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    async def cancel_during_prompt() -> None:
        await agent.cancel(session_id=session.session_id)

    task = asyncio.create_task(
        agent.prompt([TextContentBlock(type="text", text="Hi")], session_id=session.session_id)
    )
    await asyncio.sleep(0)
    await cancel_during_prompt()
    resp = await task
    assert resp.stop_reason in {"cancelled", "end_turn"}


async def test_acp_agent_cancel_only_cancels_target_session() -> None:
    """cancel(session_id) must only stop that session's prompt, not other sessions'."""
    started = [asyncio.Event(), asyncio.Event()]
    gates = [asyncio.Event(), asyncio.Event()]
    invocations: list[int] = []

    class GatedFakeChatModel(GenericFakeChatModel):
        """Streams one token, then blocks until that invocation's gate is opened."""

        async def _astream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: AsyncCallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            index = len(invocations)
            invocations.append(index)
            started[index].set()
            first = ChatGenerationChunk(message=AIMessageChunk(content="Working"))
            if run_manager:
                await run_manager.on_llm_new_token("Working", chunk=first)
            yield first
            await gates[index].wait()
            last = ChatGenerationChunk(
                message=AIMessageChunk(content=" done", chunk_position="last")
            )
            if run_manager:
                await run_manager.on_llm_new_token(" done", chunk=last)
            yield last

    model = GatedFakeChatModel(messages=iter([AIMessage(content="unused")]))
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session_a = await agent.new_session(cwd="/tmp", mcp_servers=[])
    session_b = await agent.new_session(cwd="/tmp", mcp_servers=[])

    task_a = asyncio.create_task(
        agent.prompt([TextContentBlock(type="text", text="A")], session_id=session_a.session_id)
    )
    await asyncio.wait_for(started[0].wait(), timeout=5)
    task_b = asyncio.create_task(
        agent.prompt([TextContentBlock(type="text", text="B")], session_id=session_b.session_id)
    )
    await asyncio.wait_for(started[1].wait(), timeout=5)

    # Cancel only session A while both prompts are in flight.
    await agent.cancel(session_id=session_a.session_id)

    # Session B finishes first: it must not observe (or consume) session A's cancellation.
    gates[1].set()
    resp_b = await asyncio.wait_for(task_b, timeout=5)

    gates[0].set()
    resp_a = await asyncio.wait_for(task_a, timeout=5)

    assert resp_b.stop_reason == "end_turn"
    assert resp_a.stop_reason == "cancelled"


async def test_acp_agent_cancel_during_long_await_without_chunks() -> None:
    """cancel() during a long LLM await with no stream chunks should still fire promptly.

    Regression test for #7767: ``AgentServerACP.cancel()`` previously only set a
    flag that was checked at stream-chunk boundaries.  When the agent blocked
    inside a long ``astream`` call that produced no chunks, cancellation never
    fired and the session remained occupied indefinitely.

    The fix races the next-chunk await against an ``asyncio.Event`` so that
    cancel is observed even when no chunks arrive.
    """
    started = asyncio.Event()

    class BlockingFakeChatModel(GenericFakeChatModel):
        """A model whose _astream never yields a chunk (simulates a long LLM call)."""

        async def _astream(
            self,
            messages: list[BaseMessage],
            stop: list[str] | None = None,
            run_manager: AsyncCallbackManagerForLLMRun | None = None,
            **kwargs: Any,
        ) -> AsyncIterator[ChatGenerationChunk]:
            started.set()
            # Block for a very long time without yielding any chunks.
            await asyncio.sleep(60)
            # If we ever get here the test should fail.
            yield ChatGenerationChunk(message=AIMessageChunk(content="should not appear"))

    model = BlockingFakeChatModel(messages=iter([AIMessage(content="unused")]))
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    task = asyncio.create_task(
        agent.prompt([TextContentBlock(type="text", text="Hi")], session_id=session.session_id)
    )

    # Wait until the model is actually blocking inside _astream.
    await asyncio.wait_for(started.wait(), timeout=10)

    # Cancel should interrupt the long await within a few seconds.
    await agent.cancel(session_id=session.session_id)
    resp = await asyncio.wait_for(task, timeout=10)
    assert resp.stop_reason == "cancelled"



async def test_acp_agent_prompt_streams_list_content_blocks() -> None:
    def list_content_message() -> AIMessageChunk:
        """Mixed list content, so `content_blocks` normalization is exercised."""
        return AIMessageChunk(
            content=[
                {"type": "text", "text": "Hello"},
                " ",
                {"type": "text", "text": "world"},
            ]
        )

    class Graph:
        @staticmethod
        async def astream(*args: Any, **kwargs: Any):
            yield ((), "messages", (list_content_message(), {}))

        async def aget_state(self, config: Any) -> Any:
            class S:
                next = ()
                interrupts: list[Any] = []

            return S()

    agent = AgentServerACP(
        agent=create_deep_agent(
            model=GenericFakeChatModel(
                messages=iter([AIMessage(content="ok")]), stream_delimiter=None
            ),
            checkpointer=MemorySaver(),
        ),
    )
    agent._agent = Graph()  # type: ignore[assignment]
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    resp = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    assert [
        event["update"].content.text
        for event in client.events
        if event["type"] == "session_update" and isinstance(event["update"], AgentMessageChunk)
    ] == ["Hello", " ", "world"]


async def test_acp_agent_initialize_and_modes() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="OK")]), stream_delimiter=None)
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    init = await agent.initialize(protocol_version=1)
    assert init.agent_capabilities.prompt_capabilities.image is True
    assert init.agent_capabilities.load_session is False
    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    assert session.session_id
    assert session.modes is None


def _persistent_graph(checkpointer: MemorySaver, *replies: str) -> CompiledStateGraph:
    """Compile a deep agent over `checkpointer` that answers with `replies`."""
    return create_deep_agent(
        model=GenericFakeChatModel(messages=iter([AIMessage(content=reply) for reply in replies])),
        checkpointer=checkpointer,
    )


def _persistent_server(graph: CompiledStateGraph) -> tuple[AgentServerACP, FakeACPClient]:
    """Build a `load_sessions` server for `graph` with a connected fake client."""
    server = AgentServerACP(agent=graph, load_sessions=True)
    client = FakeACPClient()
    server.on_connect(client)  # type: ignore[arg-type]
    return server, client


async def test_acp_agent_load_session_replays_persisted_history() -> None:
    checkpointer = MemorySaver()
    first_server, _ = _persistent_server(_persistent_graph(checkpointer, "Pong"))

    session = await first_server.new_session(cwd="/tmp", mcp_servers=[])
    await first_server.prompt(
        [TextContentBlock(type="text", text="Ping")],
        session_id=session.session_id,
    )

    restarted_server, client = _persistent_server(_persistent_graph(checkpointer))
    init = await restarted_server.initialize(protocol_version=1)
    assert init.agent_capabilities.load_session is True
    await restarted_server.load_session(
        cwd="/tmp",
        session_id=session.session_id,
        mcp_servers=[],
    )

    updates = [event["update"] for event in client.events]
    user_updates = [update for update in updates if isinstance(update, UserMessageChunk)]
    agent_updates = [update for update in updates if isinstance(update, AgentMessageChunk)]
    assert [update.content.text for update in user_updates] == ["Ping"]
    assert [update.content.text for update in agent_updates] == ["Pong"]


async def test_acp_agent_load_session_replays_visible_reasoning_in_order() -> None:
    checkpointer = MemorySaver()
    graph = _persistent_graph(checkpointer)
    server, _ = _persistent_server(graph)
    session = await server.new_session(cwd="/tmp", mcp_servers=[])
    await graph.aupdate_state(
        server._session_config(session.session_id),
        {
            "messages": [
                AIMessage(
                    id="agent-message",
                    content=[
                        {"type": "text", "text": "Before"},
                        {"type": "reasoning", "reasoning": "Considering options"},
                        {"type": "non_standard", "value": {"type": "redacted_thinking"}},
                        {"type": "text", "text": "After"},
                    ],
                )
            ]
        },
        as_node="__start__",
    )

    restarted_server, client = _persistent_server(_persistent_graph(checkpointer))
    await restarted_server.load_session(cwd="/tmp", session_id=session.session_id, mcp_servers=[])

    updates = [event["update"] for event in client.events]
    assert [update.session_update for update in updates] == [
        "agent_message_chunk",
        "agent_thought_chunk",
        "agent_message_chunk",
    ]
    assert [update.content.text for update in updates] == [
        "Before",
        "Considering options",
        "After",
    ]
    assert isinstance(updates[1], AgentThoughtChunk)
    assert [update.message_id for update in updates] == ["agent-message"] * 3


async def test_acp_agent_load_session_replays_tool_calls() -> None:
    checkpointer = MemorySaver()
    graph = _persistent_graph(checkpointer)
    server, _ = _persistent_server(graph)
    session = await server.new_session(cwd="/tmp", mcp_servers=[])
    await graph.aupdate_state(
        server._session_config(session.session_id),
        {
            "messages": [
                AIMessage(
                    content="",
                    id="agent-message",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": {"command": "echo hi"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                ToolMessage(content="hi", id="tool-message", tool_call_id="call_1"),
            ]
        },
        as_node="__start__",
    )

    restarted_server, client = _persistent_server(_persistent_graph(checkpointer))
    await restarted_server.load_session(
        cwd="/tmp",
        session_id=session.session_id,
        mcp_servers=[],
    )

    updates = [event["update"] for event in client.events]
    tool_updates = [
        update for update in updates if getattr(update, "tool_call_id", None) == "call_1"
    ]
    assert [update.session_update for update in tool_updates] == [
        "tool_call",
        "tool_call_update",
    ]
    assert tool_updates[0].raw_input == {"command": "echo hi"}
    assert tool_updates[1].status == "completed"


async def test_acp_agent_load_session_replays_compacted_messages() -> None:
    checkpointer = MemorySaver()
    graph = _persistent_graph(checkpointer)
    server, _ = _persistent_server(graph)
    session = await server.new_session(cwd="/tmp", mcp_servers=[])
    config = server._session_config(session.session_id)
    await graph.aupdate_state(
        config,
        {
            "messages": [
                HumanMessage(content="old", id="old-user"),
                HumanMessage(
                    content="internal context",
                    id="local-context",
                    additional_kwargs={"lc_source": "local_context"},
                ),
                AIMessage(content="old reply", id="old-agent"),
            ]
        },
        as_node="__start__",
    )
    await graph.aupdate_state(
        config,
        {
            "messages": [
                RemoveMessage(id="old-user"),
                RemoveMessage(id="local-context"),
                RemoveMessage(id="old-agent"),
                HumanMessage(content="new", id="new-user"),
            ]
        },
        as_node="model",
    )

    restarted_server, client = _persistent_server(_persistent_graph(checkpointer))
    await restarted_server.load_session(
        cwd="/tmp",
        session_id=session.session_id,
        mcp_servers=[],
    )

    updates = [event["update"] for event in client.events]
    assert [
        update.content.text
        for update in updates
        if isinstance(update, (UserMessageChunk, AgentMessageChunk))
    ] == ["old", "old reply", "new"]


async def test_acp_agent_load_session_restores_config_options() -> None:
    checkpointer = MemorySaver()
    contexts: list[AgentSessionContext] = []
    modes = SessionModeState(
        current_mode_id="auto",
        available_modes=[
            SessionMode(id="auto", name="Auto"),
            SessionMode(id="manual", name="Manual"),
        ],
    )
    models = [
        {"value": "model-a", "name": "Model A"},
        {"value": "model-b", "name": "Model B"},
    ]

    def build_agent(context: AgentSessionContext) -> CompiledStateGraph:
        contexts.append(context)
        return create_deep_agent(
            model=GenericFakeChatModel(messages=iter([])),
            checkpointer=checkpointer,
        )

    server = AgentServerACP(
        agent=build_agent,
        modes=modes,
        models=models,
        load_sessions=True,
    )
    server.on_connect(FakeACPClient())  # type: ignore[arg-type]
    session = await server.new_session(cwd="/tmp", mcp_servers=[])
    await server.set_config_option(
        config_id="mode",
        session_id=session.session_id,
        value="manual",
    )
    await server.set_config_option(
        config_id="model",
        session_id=session.session_id,
        value="model-b",
    )

    restarted_server = AgentServerACP(
        agent=build_agent,
        modes=modes,
        models=models,
        load_sessions=True,
    )
    restarted_server.on_connect(FakeACPClient())  # type: ignore[arg-type]
    response = await restarted_server.load_session(
        cwd="/tmp",
        session_id=session.session_id,
        mcp_servers=[],
    )

    assert response.modes is not None
    assert response.modes.current_mode_id == "manual"
    options = [getattr(option, "root", option) for option in response.config_options or []]
    model_option = next(option for option in options if option.id == "model")
    assert model_option.current_value == "model-b"
    assert contexts[-1] == AgentSessionContext(cwd="/tmp", mode="manual", model="model-b")


async def test_acp_agent_load_session_rejects_sessions_it_did_not_create() -> None:
    graph = _persistent_graph(MemorySaver())
    await graph.aupdate_state(
        {"configurable": {"thread_id": "other"}, "metadata": {"cwd": "/tmp"}},
        {},
        as_node="__start__",
    )
    server, _ = _persistent_server(graph)

    for session_id in ("missing", "other"):
        with pytest.raises(RequestError) as exc_info:
            await server.load_session(cwd="/tmp", session_id=session_id, mcp_servers=[])
        assert exc_info.value.code == -32002


async def test_acp_agent_load_session_rejects_different_cwd() -> None:
    checkpointer = MemorySaver()
    contexts: list[AgentSessionContext] = []

    def build_agent(context: AgentSessionContext) -> CompiledStateGraph:
        contexts.append(context)
        return _persistent_graph(checkpointer)

    server = AgentServerACP(agent=build_agent, load_sessions=True)
    server.on_connect(FakeACPClient())  # type: ignore[arg-type]
    session = await server.new_session(cwd="/tmp/original", mcp_servers=[])

    with pytest.raises(RequestError) as exc_info:
        await server.load_session(
            cwd="/tmp/different",
            session_id=session.session_id,
            mcp_servers=[],
        )

    assert exc_info.value.code == -32602
    await server.load_session(cwd="/tmp/original", session_id=session.session_id, mcp_servers=[])
    assert contexts[-1].cwd == "/tmp/original"


async def test_new_session_preserves_positional_mcp_servers_slot() -> None:
    graph = create_deep_agent(
        model=GenericFakeChatModel(messages=iter([AIMessage(content="OK")])),
        checkpointer=MemorySaver(),
    )
    agent = AgentServerACP(agent=graph)
    mcp_servers = [
        McpServerStdio(name="test-server", command="mcp-test", args=[], env=[]),
    ]

    session = await agent.new_session("/tmp", mcp_servers)

    assert agent._session_mcp_servers[session.session_id] == mcp_servers


@tool(description="Write a file")
def write_file_tool(file_path: str, content: str) -> str:
    return "ok"


async def test_acp_agent_hitl_requests_permission_via_public_api() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file_tool",
                            "args": {"file_path": "/tmp/x.txt", "content": "hi"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        tools=[write_file_tool],
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_file_tool": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert permission_requests
    assert permission_requests[0]["tool_call"].title == "write_file_tool"


async def test_acp_deep_agent_hitl_interrupt_on_edit_file_requests_permission() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/tmp/x.txt",
                                "old_string": "a",
                                "new_string": "b",
                            },
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        checkpointer=MemorySaver(),
        interrupt_on={"edit_file": True},
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert permission_requests
    assert permission_requests[0]["tool_call"].title == "Edit `/tmp/x.txt`"


async def test_acp_agent_tool_call_chunk_starts_tool_call() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]), stream_delimiter=None)
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    msg = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {
                "id": "call_123",
                "name": "read_file",
                "args": '{"file_path": "/tmp/x.txt"}',
                "index": 0,
            }
        ],
    )

    active_tool_calls: dict[str, Any] = {}
    tool_call_accumulator: dict[int, Any] = {}

    await agent._process_tool_call_chunks(
        session_id=session.session_id,
        message_chunk=msg,
        active_tool_calls=active_tool_calls,
        tool_call_accumulator=tool_call_accumulator,
    )

    assert active_tool_calls == {
        "call_123": {"name": "read_file", "args": {"file_path": "/tmp/x.txt"}}
    }


async def test_acp_agent_tool_result_completes_tool_call() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]), stream_delimiter=None)
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    tool_start = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {
                "id": "call_1",
                "name": "execute",
                "args": '{"command": "echo hi"}',
                "index": 0,
            }
        ],
    )
    tool_result = ToolMessage(
        content="hi\n[Command succeeded with exit code 0]",
        tool_call_id="call_1",
    )

    async def graph_astream(*args: Any, **kwargs: Any):
        yield ((), "messages", (tool_start, {}))
        yield ((), "messages", (tool_result, {}))

    class Graph:
        astream = graph_astream

        async def aget_state(self, config: Any) -> Any:
            class S:
                next = ()
                interrupts: list[Any] = []

            return S()

    agent._agent = Graph()  # type: ignore[assignment]

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    tool_call_events = [
        e
        for e in client.events
        if e["type"] == "session_update" and getattr(e["update"], "tool_call_id", None) == "call_1"
    ]
    assert tool_call_events


async def test_acp_agent_multimodal_prompt_blocks_do_not_error() -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]), stream_delimiter=None)
    graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/root", mcp_servers=[])

    blocks = [
        TextContentBlock(type="text", text="hi"),
        ImageContentBlock(type="image", mime_type="image/png", data="AAAA"),
        ResourceContentBlock(
            type="resource_link",
            name="file",
            uri="file:///root/a.txt",
            description="d",
            mime_type="text/plain",
        ),
        EmbeddedResourceContentBlock(
            type="resource",
            resource=TextResourceContents(
                mime_type="text/plain",
                text="hello",
                uri="file:///mem.txt",
            ),
        ),
    ]

    resp = await agent.prompt(blocks, session_id=session.session_id)
    assert resp.stop_reason == "end_turn"


async def test_acp_agent_end_to_end_clears_plan() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_todos",
                            "args": {
                                "todos": [
                                    {"content": "a", "status": "in_progress"},
                                    {"content": "b", "status": "pending"},
                                ]
                            },
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_todos": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["reject"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert permission_requests
    assert permission_requests[0]["tool_call"].title == "Review Plan"

    plan_updates = [
        e["update"]
        for e in client.events
        if e["type"] == "session_update" and getattr(e["update"], "session_update", None) == "plan"
    ]
    assert plan_updates

    plan_clear_updates = [u for u in plan_updates if getattr(u, "entries", None) == []]
    assert plan_clear_updates


async def test_acp_agent_hitl_approve_always_execute_auto_approves_next_time() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "execute",
                            "args": {"command": "python -m pytest -q"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"execute": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve_always"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert len(permission_requests) == 1
    assert permission_requests[0]["tool_call"].title.startswith("Execute:")

    assert session.session_id in agent._allowed_execute_commands
    assert permission_requests[0]["options"][-1].name == (
        "Always allow this exact command in this session"
    )

    client.events = []
    state = type("S", (), {"next": ("x",), "interrupts": []})()
    interrupt = type(
        "I",
        (),
        {
            "id": "int_2",
            "value": {
                "action_requests": [{"name": "execute", "args": {"command": "python -m pytest -q"}}]
            },
        },
    )()
    state.interrupts = [interrupt]
    decisions = await agent._handle_interrupts(current_state=state, session_id=session.session_id)
    assert decisions == [{"type": "approve"}]
    assert [e for e in client.events if e["type"] == "request_permission"] == []


async def test_acp_agent_hitl_approve_always_tool_auto_approves_next_time() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/tmp/x.txt", "content": "hi"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_file": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve_always"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    assert session.session_id in agent._allowed_command_types
    assert ("write_file", None) in agent._allowed_command_types[session.session_id]

    client.events = []
    state = type("S", (), {"next": ("x",), "interrupts": []})()
    interrupt = type(
        "I",
        (),
        {"id": "int_2", "value": {"action_requests": [{"name": "write_file", "args": {}}]}},
    )()
    state.interrupts = [interrupt]
    decisions = await agent._handle_interrupts(current_state=state, session_id=session.session_id)
    assert decisions == [{"type": "approve"}]
    assert [e for e in client.events if e["type"] == "request_permission"] == []


async def test_acp_agent_hitl_client_cancel_raises_request_error() -> None:
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_todos",
                            "args": {
                                "todos": [
                                    {"content": "a", "status": "in_progress"},
                                    {"content": "b", "status": "pending"},
                                ]
                            },
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_todos": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=[])

    async def request_permission_cancel(*args: Any, **kwargs: Any) -> RequestPermissionResponse:
        raise RequestError(400, "cancelled")

    client.request_permission = request_permission_cancel  # type: ignore[assignment]
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    with pytest.raises(RequestError):
        await agent.prompt(
            [TextContentBlock(type="text", text="hi")], session_id=session.session_id
        )


async def test_acp_agent_nested_agent_tool_call_returns_final_text() -> None:
    subagent_model = GenericFakeChatModel(messages=iter([AIMessage(content="blue")]))
    subagent = create_deep_agent(model=subagent_model, checkpointer=MemorySaver())

    @tool
    async def call_agent1(question: str) -> str:
        """Invoke subagent1 with the provided question."""
        resp = await subagent.ainvoke({"messages": [{"role": "user", "content": question}]})
        return resp["messages"][-1].content

    outer_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "call_agent1",
                            "args": {"question": "what is bobs favorite color"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="blue"),
            ]
        ),
        stream_delimiter=None,
    )
    outer = create_deep_agent(model=outer_model, tools=[call_agent1], checkpointer=MemorySaver())

    agent = AgentServerACP(agent=outer)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    assert any(
        e["update"]
        == AgentMessageChunk(
            session_update="agent_message_chunk", content=TextContentBlock(type="text", text="blue")
        )
        for e in client.events
        if e["type"] == "session_update"
    )


async def test_acp_agent_with_prebuilt_langchain_agent_end_to_end() -> None:
    model = GenericFakeChatModel(
        messages=iter([AIMessage(content="Hello!")]), stream_delimiter=r"(\s)"
    )
    prebuilt = create_agent(model, tools=[], checkpointer=MemorySaver())

    agent = AgentServerACP(agent=prebuilt)
    client = FakeACPClient()
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    resp = await agent.prompt(
        [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    assert any(
        e["update"]
        == AgentMessageChunk(
            session_update="agent_message_chunk",
            content=TextContentBlock(type="text", text="Hello!"),
        )
        for e in client.events
        if e["type"] == "session_update"
    )


async def test_acp_langchain_create_agent_nested_agent_tool_call_messages() -> None:
    @tool
    async def ask_user(question: str, runtime: ToolRuntime) -> str:
        """Ask the user a question via interrupt."""
        return interrupt(question)

    subagent_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ask_user",
                            "args": {"question": "what is bobs favorite color?"},
                            "id": "call_ask",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="blue"),
            ]
        ),
        stream_delimiter=None,
    )
    subagent = create_agent(subagent_model, tools=[ask_user], checkpointer=MemorySaver())

    @tool
    async def call_agent1(question: str, runtime: ToolRuntime) -> str:
        """Invoke subagent1 with the provided question."""
        resp = await subagent.ainvoke({"messages": [{"role": "user", "content": question}]})
        return resp["messages"][-1].content

    outer_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "call_agent1",
                            "args": {"question": "what is bobs favorite color"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="blue"),
            ]
        ),
        stream_delimiter=None,
    )
    outer = create_agent(outer_model, tools=[call_agent1], checkpointer=MemorySaver())

    agent = AgentServerACP(agent=outer)
    client = FakeACPClient(permission_outcomes=["approve"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    with pytest.raises(RequestError):
        await agent.prompt(
            [TextContentBlock(type="text", text="hi")], session_id=session.session_id
        )


async def test_set_session_mode_resets_agent_with_new_mode() -> None:
    """Test that changing session mode properly resets the agent with the new mode context."""
    # Track which mode was used to create each agent instance
    created_agents: list[dict[str, Any]] = []

    def agent_factory(context: AgentSessionContext) -> CompiledStateGraph:
        """Factory that tracks the mode used to create each agent instance."""
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content=f"Response in {context.mode} mode")]),
            stream_delimiter=None,
        )
        agent = create_deep_agent(model=model, checkpointer=MemorySaver())
        created_agents.append({"mode": context.mode, "cwd": context.cwd, "agent": agent})
        return agent

    modes = SessionModeState(
        current_mode_id="mode_a",
        available_modes=[
            SessionMode(id="mode_a", name="Mode A", description="First mode"),
            SessionMode(id="mode_b", name="Mode B", description="Second mode"),
        ],
    )

    agent_server = AgentServerACP(agent=agent_factory, modes=modes)
    client = FakeACPClient()
    agent_server.on_connect(client)  # type: ignore[arg-type]

    # Create a new session - should use default mode "mode_a"
    session = await agent_server.new_session(cwd="/tmp", mcp_servers=[])
    session_id = session.session_id
    assert session.modes is not None
    assert session.modes.current_mode_id == "mode_a"

    # Trigger agent creation with first prompt
    await agent_server.prompt(
        [TextContentBlock(type="text", text="Test in mode A")], session_id=session_id
    )

    # Verify first agent was created with mode_a
    assert len(created_agents) == 1
    assert created_agents[0]["mode"] == "mode_a"
    assert created_agents[0]["cwd"] == "/tmp"

    # Change the session mode to mode_b
    await agent_server.set_session_mode(mode_id="mode_b", session_id=session_id)

    # Verify that changing mode created a new agent instance with mode_b
    assert len(created_agents) == 2
    assert created_agents[1]["mode"] == "mode_b"
    assert created_agents[1]["cwd"] == "/tmp"

    # Verify the agent was actually reset (not the same instance)
    assert created_agents[0]["agent"] is not created_agents[1]["agent"]

    # Make another prompt to ensure the new agent is being used
    await agent_server.prompt(
        [TextContentBlock(type="text", text="Test in mode B")], session_id=session_id
    )

    # Should still be 2 agents (no new one created, just using the existing mode_b agent)
    assert len(created_agents) == 2


async def test_reset_agent_with_compiled_state_graph() -> None:
    """Test that _reset_agent works correctly when agent_factory is a CompiledStateGraph."""
    model = GenericFakeChatModel(messages=iter([AIMessage(content="Hello")]), stream_delimiter=None)
    compiled_graph = create_deep_agent(model=model, checkpointer=MemorySaver())

    agent_server = AgentServerACP(agent=compiled_graph)
    client = FakeACPClient()
    agent_server.on_connect(client)  # type: ignore[arg-type]

    session = await agent_server.new_session(cwd="/tmp", mcp_servers=[])
    session_id = session.session_id

    # Initially agent is None
    assert agent_server._agent is None

    # Call _reset_agent
    agent_server._reset_agent(session_id)

    # Agent should now be set to the compiled graph
    assert agent_server._agent is compiled_graph


async def test_reset_agent_preserves_session_cwd() -> None:
    """Test that _reset_agent uses the correct cwd from session context."""
    created_cwds: list[str] = []

    def agent_factory(context: AgentSessionContext) -> CompiledStateGraph:
        """Factory that tracks the cwd used to create each agent instance."""
        created_cwds.append(context.cwd)
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="OK")]), stream_delimiter=None
        )
        return create_deep_agent(model=model, checkpointer=MemorySaver())

    modes = SessionModeState(
        current_mode_id="default",
        available_modes=[SessionMode(id="default", name="Default", description="Default mode")],
    )

    agent_server = AgentServerACP(agent=agent_factory, modes=modes)
    client = FakeACPClient()
    agent_server.on_connect(client)  # type: ignore[arg-type]

    # Create session with custom cwd
    session = await agent_server.new_session(cwd="/custom/path", mcp_servers=[])
    session_id = session.session_id

    # Trigger agent creation
    await agent_server.prompt([TextContentBlock(type="text", text="Test")], session_id=session_id)

    # Verify the agent was created with the correct cwd
    assert len(created_cwds) == 1
    assert created_cwds[0] == "/custom/path"

    # Change mode (which calls _reset_agent)
    await agent_server.set_session_mode(mode_id="default", session_id=session_id)

    # Verify the new agent was also created with the same cwd
    assert len(created_cwds) == 2
    assert created_cwds[1] == "/custom/path"


async def test_acp_agent_hitl_requests_permission_only_once() -> None:
    """Test that tools requiring approval only prompt the user once, not twice.

    This is a regression test for a bug where _handle_interrupts was called twice
    for the same interrupt: once during streaming when an __interrupt__ update was
    detected (line ~515), and again after the stream ended (line ~593). The fix
    removes the redundant post-stream call since all interrupts are properly handled
    during streaming via __interrupt__ updates.
    """
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/tmp/test.txt", "content": "hello"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="File written successfully"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"write_file": True})],
        checkpointer=MemorySaver(),
    )

    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])

    resp = await agent.prompt(
        [TextContentBlock(type="text", text="Write a test file")], session_id=session.session_id
    )
    assert resp.stop_reason == "end_turn"

    # Count permission requests - should be exactly 1, not 2
    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert len(permission_requests) == 1, (
        f"Expected exactly 1 permission request, got {len(permission_requests)}. "
        "This indicates the double approval bug has regressed."
    )
    assert permission_requests[0]["tool_call"].title == "Write `/tmp/test.txt`"


async def test_acp_agent_hitl_waits_for_interrupt_checkpoint() -> None:
    """Test that permission state is read after the interrupt stream closes."""
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/tmp/test.txt", "content": "hello"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="File written successfully"),
            ]
        ),
        stream_delimiter=None,
    )
    graph = create_deep_agent(
        model=model,
        interrupt_on={"write_file": True},
        checkpointer=DelayedMemorySaver(),
    )
    agent = AgentServerACP(agent=graph)
    client = FakeACPClient(permission_outcomes=["approve"])
    agent.on_connect(client)  # type: ignore[arg-type]

    session = await agent.new_session(cwd="/tmp", mcp_servers=[])
    response = await agent.prompt(
        [TextContentBlock(type="text", text="Write a test file")],
        session_id=session.session_id,
    )

    assert response.stop_reason == "end_turn"
    permission_requests = [e for e in client.events if e["type"] == "request_permission"]
    assert len(permission_requests) == 1
    assert permission_requests[0]["tool_call"].title == "Write `/tmp/test.txt`"
    assert any(
        e["update"]
        == AgentMessageChunk(
            session_update="agent_message_chunk",
            content=TextContentBlock(type="text", text="File written successfully"),
        )
        for e in client.events
        if e["type"] == "session_update"
    )


def _make_server(*, with_modes: bool = True, with_models: bool = True) -> AgentServerACP:
    """Build a server with optional mode and/or model selectors configured."""

    def factory(
        context: AgentSessionContext,  # noqa: ARG001  # ACP factory signature requires context
    ) -> CompiledStateGraph:
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="OK")]), stream_delimiter=None
        )
        return create_deep_agent(model=model, checkpointer=MemorySaver())

    modes = (
        SessionModeState(
            current_mode_id="mode_a",
            available_modes=[
                SessionMode(id="mode_a", name="Mode A", description="First mode"),
                SessionMode(id="mode_b", name="Mode B", description="Second mode"),
            ],
        )
        if with_modes
        else None
    )
    models = (
        [
            {"value": "m1", "name": "Model One", "description": "first"},
            {"value": "m2", "name": "Model Two", "description": "second"},
        ]
        if with_models
        else None
    )
    return AgentServerACP(agent=factory, modes=modes, models=models)


def test_build_config_options_bare_when_wrapper_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: when the v0.9+ import fallback sets SessionConfigOption to None,
    `_build_config_options` must emit bare SessionConfigOptionSelect instances. A future
    change that drops the `else mode_select` branch in server.py would fail this test.
    """
    monkeypatch.setattr(server_module, "SessionConfigOption", None)

    agent = _make_server()
    options = agent._build_config_options("session-1")

    assert len(options) == 2
    for opt in options:
        assert isinstance(opt, SessionConfigOptionSelect)
    assert [opt.category for opt in options] == ["mode", "model"]


def test_build_config_options_wrapped_when_wrapper_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: when SessionConfigOption is importable (acp v0.8.x), each option
    must be wrapped via `root=<Select>`. Dropping the wrapper branch in server.py would
    break v0.8 clients; this test pins the behavior.
    """

    @dataclass
    class FakeWrapper:
        root: SessionConfigOptionSelect

    monkeypatch.setattr(server_module, "SessionConfigOption", FakeWrapper)

    agent = _make_server()
    options = agent._build_config_options("session-1")

    assert len(options) == 2
    for opt in options:
        assert isinstance(opt, FakeWrapper)
        assert isinstance(opt.root, SessionConfigOptionSelect)
    assert [opt.root.category for opt in options] == ["mode", "model"]


def test_build_config_options_modes_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """When only modes are configured, `_build_config_options` emits a single mode entry."""
    monkeypatch.setattr(server_module, "SessionConfigOption", None)

    agent = _make_server(with_modes=True, with_models=False)
    options = agent._build_config_options("session-1")

    assert len(options) == 1
    assert options[0].category == "mode"


def test_build_config_options_models_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """When only models are configured, `_build_config_options` emits a single model entry."""
    monkeypatch.setattr(server_module, "SessionConfigOption", None)

    agent = _make_server(with_modes=False, with_models=True)
    options = agent._build_config_options("session-1")

    assert len(options) == 1
    assert options[0].category == "model"


def test_build_config_options_empty_models_list_omits_entry() -> None:
    """An empty models list must be treated as "no models" — not a crash on models[0]."""

    def factory(
        context: AgentSessionContext,  # noqa: ARG001  # ACP factory signature requires context
    ) -> CompiledStateGraph:
        model = GenericFakeChatModel(
            messages=iter([AIMessage(content="OK")]), stream_delimiter=None
        )
        return create_deep_agent(model=model, checkpointer=MemorySaver())

    agent = AgentServerACP(agent=factory, models=[])
    options = agent._build_config_options("session-1")

    assert options == []
