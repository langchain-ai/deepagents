"""Unit tests for searchable Planner history and Home Conversation archive access."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, ToolException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.store.memory import InMemoryStore
from pydantic import Field

from deepagents_talon.archive import (
    ArchiveCursorError,
    ArchiveScope,
    ScanLimitError,
    conversation_tools,
)
from deepagents_talon.background import _IN_SUBAGENT
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.config import TalonConfig
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    ToolApprovalRequest,
)
from deepagents_talon.planner import (
    PLANNER_ARCHIVE_SCOPE,
    PLANNER_HOME_CHECK,
    PLANNER_TURN_ACTIVE,
    InFlightWorkerRecord,
    PlannerEvent,
    PlannerState,
    current_planner_history_scope,
    planner_thread_id,
    save_planner_state,
)
from deepagents_talon.runtime import DeepAgentRuntime, _history_context, _planner_home_scope
from tests.archive_helpers import make_runtime, make_saver, open_vector_archive
from tests.conftest import RecordingChannel
from tests.store_archive_contract import StaticEmbeddings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable

    from deepagents_talon.archive import ArchiveEntry, SearchPage
    from deepagents_talon.history.archive import StoreConversationArchive
    from deepagents_talon.interfaces import PlannerWorkerHandlers


_CONVERSATION_TOOLS = {"search_conversations", "read_conversation", "list_conversations"}


class _RecordingModel(BaseChatModel):
    history_sources: dict[str, dict[str, object]] = Field(default_factory=dict)
    reply: str = "ack"

    def __hash__(self) -> int:
        return object.__hash__(self)

    @property
    def _llm_type(self) -> str:
        return "recording-planner-history"

    def bind_tools(
        self,
        tools: Sequence[dict[str, object] | type | object | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: object,
    ) -> Runnable:
        del tool_choice, kwargs
        self.history_sources = {
            item.name: item.args.get("source", {})
            for item in tools
            if isinstance(item, BaseTool)
            and (item.name in _CONVERSATION_TOOLS or item.name.endswith("_planner_history"))
        }
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object = None,
        **kwargs: object,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


async def _wait_for_vectors(archive: StoreConversationArchive) -> None:
    assert archive.vectors is not None
    async with asyncio.timeout(3):
        while True:
            if not await archive.index_pending(PLANNER_ARCHIVE_SCOPE):
                break
            await asyncio.sleep(0.01)
    async with archive.vectors.lock:
        pass


async def _wait_for_host_turns(host: TalonHost) -> None:
    tasks = list(host._tasks.values())
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_planner_turns_archive_under_planner_scope_and_survive_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def planner_factory(**kwargs: object):
        async def reply(state: MessagesState):
            prompt = state["messages"][-1].text
            return {"messages": [AIMessage(f"planned: {prompt}")]}

        graph = StateGraph(MessagesState)
        graph.add_node("reply", reply)
        graph.add_edge(START, "reply")
        graph.add_edge("reply", END)
        return graph.compile(checkpointer=kwargs["checkpointer"])

    monkeypatch.setattr("deepagents_talon.runtime.create_agent", planner_factory)
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", planner_factory)

    async with make_saver(tmp_path / "history.sqlite") as saver:
        runtime = make_runtime(saver, tmp_path)
        runtime.env = {}
        await runtime.start()
        try:
            gen0 = planner_thread_id(PlannerState(enabled=True, thread_generation=0))
            gen1 = planner_thread_id(PlannerState(enabled=True, thread_generation=1))
            home_meta = {
                "trigger": "planner",
                "history_channel": "slack",
                "history_chat": "DHOME",
            }
            await runtime.invoke_planner(
                AgentRequest(gen0, "[main_agent]\nTrack CVE-2026-0001", metadata=home_meta)
            )
            await runtime.invoke_planner(
                AgentRequest(gen1, "[worker | goal: cve]\nPatched in v2", metadata=home_meta)
            )
        finally:
            await runtime.stop()

        sessions = await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE)
        assert set(sessions) == {gen0, gen1}
        # Planner turns must not leak into the Home Conversation archive.
        home_scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
        assert await saver.archive.sessions(home_scope) == []

        page = await saver.archive.search_page(PLANNER_ARCHIVE_SCOPE, query="CVE-2026-0001")
        assert any("CVE-2026-0001" in hit["text"] for hit in page["results"])
        assert any(hit["session_id"] == gen0 for hit in page["results"])

        entries = await saver.archive.entries(PLANNER_ARCHIVE_SCOPE, session_id=gen1)
        assert any("Patched in v2" in entry["text"] for entry in entries)
        assert any("planned:" in entry["text"] for entry in entries)
        assert PLANNER_HOME_CHECK.get() is None


async def test_planner_history_vector_search_indexes_planner_turns(tmp_path: Path) -> None:
    index = {"dims": 2, "embed": StaticEmbeddings(), "fields": ["text"]}
    vector_store = InMemoryStore(index=index)
    async with open_vector_archive(tmp_path / "archive.sqlite", store=vector_store) as archive:
        saver = ConversationSaver(InMemorySaver(), archive=archive)
        model = _RecordingModel(reply="scheduled garage inspection for the vehicle")
        runtime = DeepAgentRuntime(
            model=model,
            checkpointer=saver,
            assistant_dir=tmp_path,
            include_web_tools=False,
            skills=(),
            memory=(),
            env={},
        )
        await runtime.start()
        try:
            gen0 = planner_thread_id(PlannerState(enabled=True, thread_generation=0))
            await runtime.invoke_planner(
                AgentRequest(
                    gen0,
                    "[main_agent]\nTrack automobile maintenance",
                    metadata={
                        "trigger": "planner",
                        "history_channel": "slack",
                        "history_chat": "DHOME",
                    },
                )
            )
            await _wait_for_vectors(archive)
            page = await archive.search_page(PLANNER_ARCHIVE_SCOPE, query="car")
            assert page["semantic_status"] == "completed"
            assert any("automobile maintenance" in hit["text"] for hit in page["results"])
        finally:
            await runtime.stop()


async def test_planner_history_tools_are_home_only_and_search_across_reset(tmp_path: Path) -> None:
    async with make_saver(tmp_path / "history.sqlite") as saver:
        model = _RecordingModel(reply="ok")
        runtime = DeepAgentRuntime(
            model=model,
            checkpointer=saver,
            assistant_dir=tmp_path,
            include_web_tools=False,
            skills=(),
            memory=(),
            env={},
        )
        await runtime.start()
        try:
            gen0 = planner_thread_id(PlannerState(enabled=True, thread_generation=0))
            gen1 = planner_thread_id(PlannerState(enabled=True, thread_generation=1))
            meta = {"trigger": "planner", "history_channel": "slack", "history_chat": "DHOME"}
            await runtime.invoke_planner(
                AgentRequest(gen0, "[main_agent]\nalpha goal", metadata=meta)
            )
            await runtime.invoke_planner(AgentRequest(gen1, "[worker]\nbeta result", metadata=meta))

            assert model.history_sources.keys() == _CONVERSATION_TOOLS
            assert all(
                schema["const"] == "conversation" for schema in model.history_sources.values()
            )
            home = AgentRequest(
                "slack:DHOME:0",
                "what did the planner do?",
                metadata={"history_channel": "slack", "history_chat": "DHOME"},
                planner_home_check=lambda: True,
            )
            await runtime.invoke(home)
            assert model.history_sources.keys() == _CONVERSATION_TOOLS
            assert all(
                schema["enum"] == ["conversation", "planner"]
                for schema in model.history_sources.values()
            )
            other = AgentRequest(
                "slack:CGROUP:0",
                "status?",
                metadata={"history_channel": "slack", "history_chat": "CGROUP"},
            )
            await runtime.invoke(other)
            assert model.history_sources.keys() == _CONVERSATION_TOOLS
            assert all(
                schema["const"] == "conversation" for schema in model.history_sources.values()
            )

            # Resume a checkpoint containing both old and current tool names.
            calls = [
                {"name": "list_planner_history", "id": "legacy", "args": {}},
                {"name": "list_conversations", "id": "list", "args": {"source": "planner"}},
                {
                    "name": "search_conversations",
                    "id": "search",
                    "args": {"source": "planner", "query": "alpha"},
                },
                {
                    "name": "read_conversation",
                    "id": "read",
                    "args": {"source": "planner", "session_id": gen1},
                },
                {"name": "list_conversations", "id": "default", "args": {}},
            ]
            graph = runtime._graph
            for request in (home, other):
                config = {"configurable": {"thread_id": request.conversation_id}}
                with _history_context(request), _planner_home_scope(request):
                    await graph.aupdate_state(
                        config, {"messages": [AIMessage("", tool_calls=calls)]}, as_node="model"
                    )
                    state = await graph.ainvoke(None, config)
                results = {
                    m.tool_call_id: m for m in state["messages"] if isinstance(m, ToolMessage)
                }
                assert {s["session_id"] for s in json.loads(results["default"].text)} == {
                    request.conversation_id
                }
                assert results["legacy"].status == "error"
                assert "not a valid tool" in results["legacy"].text
                if request is other:
                    assert all(
                        "Home Conversation" in results[key].text
                        for key in ("list", "read", "search")
                    )
                    continue
                assert {s["session_id"] for s in json.loads(results["list"].text)} == {gen0, gen1}
                assert [
                    hit["session_id"] for hit in json.loads(results["search"].text)["results"]
                ] == [gen0]
                assert "beta result" in results["read"].text
        finally:
            await runtime.stop()


async def test_source_selection_and_pagination(tmp_path: Path) -> None:
    scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
    async with make_saver(tmp_path / "history.sqlite") as saver:
        tools = {
            t.name: t
            for t in conversation_tools(
                saver.archive,
                lambda: scope,
                planner_scope=current_planner_history_scope,
            )
        }
        for session in ("planner:0", "planner:1"):
            await saver.archive.record_delivery(PLANNER_ARCHIVE_SCOPE, session, session)
        await saver.archive.record_delivery(scope, "home", "ordinary history")
        search = tools["search_conversations"]
        with PLANNER_HOME_CHECK.set(lambda: True):
            page = await search.ainvoke({"source": "planner", "limit": 1})
            token = page["next_after"]
            assert token
            assert (await search.ainvoke({"after": token}))["pagination_status"] == "expired"
            next_page = await search.ainvoke({"source": "planner", "after": token})
            assert [e["session_id"] for e in next_page["results"]] == ["planner:0"]
            for unavailable in (_IN_SUBAGENT, PLANNER_TURN_ACTIVE):
                with unavailable.set(True):
                    assert "Home Conversation" in await search.ainvoke(
                        {"source": "planner", "after": token}
                    )


@pytest.mark.parametrize("revoke", [False, True], ids=["bound", "revoked"])
@pytest.mark.parametrize(
    ("error_type", "scoped_message"),
    [
        (ValueError, None),
        (ArchiveCursorError, "Cursor 7 is not a chunk"),
        (ScanLimitError, "call again with after=42"),
    ],
    ids=["unexpected", "cursor", "scan-limit"],
)
async def test_planner_history_rechecks_binding_after_archive_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    revoke: bool,
    error_type: type[Exception],
    scoped_message: str | None,
) -> None:
    bound = True
    detail = "private archive detail"
    error = (
        ScanLimitError(detail, resume=42) if error_type is ScanLimitError else error_type(detail)
    )
    expected = (
        "Planner history is only available in the bound Home Conversation."
        if revoke
        else scoped_message
    )

    async def failing_entries(*_args: object, **_kwargs: object) -> list[ArchiveEntry]:
        nonlocal bound
        await asyncio.sleep(0)
        bound = not revoke
        raise error

    async with make_saver(tmp_path / "history.sqlite") as saver:
        monkeypatch.setattr(saver.archive, "entries", failing_entries)
        read = next(
            item
            for item in conversation_tools(
                saver.archive,
                lambda: PLANNER_ARCHIVE_SCOPE,
                planner_scope=current_planner_history_scope,
            )
            if item.name == "read_conversation"
        )
        args = {"source": "planner", "session_id": "planner:0", "after": 7}
        with PLANNER_HOME_CHECK.set(lambda: bound):
            if expected is None:
                with pytest.raises(ValueError, match=detail) as exc:
                    await read.ainvoke(args)
                assert exc.value is error
                return

            response = await read.ainvoke(args)
            assert expected in response
            assert detail not in response
            bound = True
            read.handle_tool_error = False
            with pytest.raises(ToolException, match=expected) as exc:
                await read.ainvoke(args)
            assert exc.value.__cause__ is error


async def test_planner_reads_home_conversation_archive_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools: dict[str, BaseTool] = {}
    search_hits: list[dict[str, object]] = []
    listed_sessions: list[dict[str, object]] = []
    foreign_entries: list[object] = []

    def planner_factory(**kwargs: object):
        tools.update({item.name: item for item in kwargs["tools"]})

        async def reply(_state: MessagesState):
            page = await tools["search_conversations"].ainvoke({"query": "roadmap"})
            search_hits.extend(page["results"])
            listed_sessions.extend(await tools["list_conversations"].ainvoke({"limit": 10}))
            foreign_entries.extend(
                await tools["read_conversation"].ainvoke({"session_id": "slack:COTHER:0"})
            )
            return {"messages": [AIMessage("checked home context")]}

        graph = StateGraph(MessagesState)
        graph.add_node("reply", reply)
        graph.add_edge(START, "reply")
        graph.add_edge("reply", END)
        return graph.compile(checkpointer=kwargs["checkpointer"])

    monkeypatch.setattr("deepagents_talon.runtime.create_agent", planner_factory)

    async with make_saver(tmp_path / "history.sqlite") as saver:
        home_scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
        other_scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="COTHER")
        model = _RecordingModel(reply="got it")
        runtime = DeepAgentRuntime(
            model=model,
            checkpointer=saver,
            assistant_dir=tmp_path,
            include_web_tools=False,
            skills=(),
            memory=(),
            env={},
        )
        await runtime.start()
        try:
            await runtime.invoke(
                AgentRequest(
                    "slack:DHOME:0",
                    "Our Q3 security roadmap prioritizes Talon planner",
                    metadata={"history_channel": "slack", "history_chat": "DHOME"},
                )
            )
            await runtime.invoke(
                AgentRequest(
                    "slack:COTHER:0",
                    "Secret roadmap in another channel",
                    metadata={"history_channel": "slack", "history_chat": "COTHER"},
                )
            )
            await runtime.invoke_planner(
                AgentRequest(
                    planner_thread_id(PlannerState(enabled=True)),
                    "[main_agent]\nReview Q3 roadmap",
                    metadata={
                        "trigger": "planner",
                        "history_channel": "slack",
                        "history_chat": "DHOME",
                    },
                )
            )
        finally:
            await runtime.stop()

        for name in ("search_conversations", "read_conversation", "list_conversations"):
            main_tool = runtime._full_tool_catalog[name]
            assert tools[name].description == main_tool.description
            assert (
                tools[name].get_input_schema().model_json_schema()
                == main_tool.get_input_schema().model_json_schema()
            )
        assert "delete_conversations" not in tools
        assert not foreign_entries
        assert [hit["session_id"] for hit in search_hits] == ["slack:DHOME:0"]
        assert all("Secret roadmap" not in str(hit["text"]) for hit in search_hits)
        assert [item["session_id"] for item in listed_sessions] == ["slack:DHOME:0"]
        assert await saver.archive.sessions(home_scope) == ["slack:DHOME:0"]
        assert await saver.archive.sessions(other_scope) == ["slack:COTHER:0"]


async def test_reset_all_history_in_home_wipes_planner_history_but_other_chat_does_not(
    tmp_path: Path,
) -> None:
    channel = RecordingChannel(provider="slack")
    channel.config = type(
        "Cfg",
        (),
        {"exposure": ChannelExposure(operator_ids=frozenset({"UOWNER"}))},
    )()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    async with make_saver(tmp_path / "history.sqlite") as saver:
        model = _RecordingModel(reply="recorded")
        runtime = DeepAgentRuntime(
            model=model,
            checkpointer=saver,
            assistant_dir=tmp_path,
            include_web_tools=False,
            skills=(),
            memory=(),
            env={},
        )
        host = TalonHost(config=config, agent=runtime, channels=[channel])
        await host.start()
        try:
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="DHOME",
                    text="/planner on",
                    sender_id="UOWNER",
                    metadata={"is_dm": True},
                ),
            )
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="DHOME",
                    text="Keep an eye on quarterly audits",
                    sender_id="UOWNER",
                    metadata={"is_dm": True},
                ),
            )
            await _wait_for_host_turns(host)
            await host._run_planner_turn([PlannerEvent(source="main_agent", text="Audit gen 0")])
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="DHOME",
                    text="/planner reset",
                    sender_id="UOWNER",
                    metadata={"is_dm": True},
                ),
            )
            await host._run_planner_turn([PlannerEvent(source="worker", text="Audit gen 1")])

            assert set(await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE)) == {
                "planner:0",
                "planner:1",
            }

            # Resetting an unrelated chat must not wipe the Owner's Planner history.
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="COTHER",
                    text="/reset-all-history",
                    sender_id="UOTHER",
                    metadata={"is_dm": False},
                ),
            )
            assert set(await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE)) == {
                "planner:0",
                "planner:1",
            }

            # Resetting the bound Home Conversation wipes both chat and Planner history.
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="DHOME",
                    text="/reset-all-history",
                    sender_id="UOWNER",
                    metadata={"is_dm": True},
                ),
            )
            home_scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
            assert await saver.archive.sessions(home_scope) == []
            assert await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE) == []
            assert await saver.aget({"configurable": {"thread_id": "planner:0"}}) is None
            assert await saver.aget({"configurable": {"thread_id": "planner:1"}}) is None
            assert host.planner_state.thread_generation == 2
        finally:
            await host.stop()


async def test_host_planner_turn_passes_home_history_scope_and_reloads_history_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_hits: list[str] = []
    scope_errors: list[str] = []

    def planner_factory(**kwargs: object):
        tools = {item.name: item for item in kwargs["tools"]}

        async def reply(_state: MessagesState):
            page = await tools["search_conversations"].ainvoke({"query": "compliance"})
            if isinstance(page, str):
                scope_errors.append(page)
            else:
                seen_hits.extend(hit["text"] for hit in page["results"])
            return {"messages": [AIMessage("reviewed compliance context")]}

        graph = StateGraph(MessagesState)
        graph.add_node("reply", reply)
        graph.add_edge(START, "reply")
        graph.add_edge("reply", END)
        return graph.compile(checkpointer=kwargs["checkpointer"])

    monkeypatch.setattr("deepagents_talon.runtime.create_agent", planner_factory)
    channel = RecordingChannel(provider="discord")
    channel.config = type(
        "Cfg",
        (),
        {"exposure": ChannelExposure(operator_ids=frozenset({"UOWNER"}))},
    )()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})

    async with make_saver(tmp_path / "history.sqlite") as saver:
        model = _RecordingModel(reply="noted")
        runtime = DeepAgentRuntime(
            model=model,
            checkpointer=saver,
            assistant_dir=tmp_path,
            include_web_tools=False,
            skills=(),
            memory=(),
            env={},
        )
        host = TalonHost(config=config, agent=runtime, channels=[channel])
        await host.start()
        try:
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="dm-1",
                    text="/planner on",
                    sender_id="UOWNER",
                    metadata={"is_dm": True, "history_chat": "987654"},
                ),
            )
            assert host.planner_state.home is not None
            assert host.planner_state.home.archive_chat == "987654"
            await host.receive_message(
                channel,
                ChannelMessage(
                    conversation_id="dm-1",
                    text="SOC2 compliance evidence is due Friday",
                    sender_id="UOWNER",
                    metadata={"is_dm": True, "history_chat": "987654"},
                ),
            )
            await _wait_for_host_turns(host)
            events = [PlannerEvent(source="main_agent", text="check due date")]
            await host._run_planner_turn(events)
            assert any("SOC2 compliance evidence" in text for text in seen_hits)
            seen_hits.clear()

            search_page = saver.archive.search_page

            async def search_across_reset(
                scope: ArchiveScope, *, query: str, after: str, limit: int
            ) -> SearchPage:
                page = await search_page(scope, query=query, after=after, limit=limit)
                await host.receive_message(
                    channel,
                    ChannelMessage(
                        "dm-1", "/planner reset", sender_id="UOWNER", metadata={"is_dm": True}
                    ),
                )
                return page

            with monkeypatch.context() as patch:
                patch.setattr(saver.archive, "search_page", search_across_reset)
                await host._run_planner_turn(events)
            assert not seen_hits
            assert scope_errors == [
                "Planner history is only available in the bound Home Conversation."
            ]

            await host._run_planner_turn(events)
            assert any("SOC2 compliance evidence" in text for text in seen_hits)
        finally:
            await host.stop()

        # Reloading planner state preserves history_chat.
        reloaded = TalonHost(config=config, agent=runtime, channels=[channel])
        assert reloaded.planner_state.home is not None
        assert reloaded.planner_state.home.archive_chat == "987654"


class _FakeResetRuntime:
    history_enabled = True
    default_model = "test:model"

    def __init__(self) -> None:
        self.cleared: list[tuple[str, str]] = []
        self.cancelled_workers = 0

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def invoke(self, _request: AgentRequest) -> object:
        return type("R", (), {"text": "ok", "background_results": ()})()

    async def clear_history(self, channel: str, chat: str) -> None:
        self.cleared.append((channel, chat))

    def set_planner_worker_handlers(self, handlers: PlannerWorkerHandlers | None) -> None:
        del handlers

    def list_planner_workers(self) -> list[object]:
        return []

    async def cancel_planner_workers(self) -> bool:
        self.cancelled_workers += 1
        return True


async def test_reset_all_history_cancels_planner_workers_approvals_and_preserves_last_wake(
    tmp_path: Path,
) -> None:
    """`/reset-all-history` cancels Planner Workers/approvals and preserves `last_wake_at`."""
    channel = RecordingChannel(provider="slack")
    channel.config = type(
        "Cfg",
        (),
        {"exposure": ChannelExposure(operator_ids=frozenset({"UOWNER"}))},
    )()
    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    runtime = _FakeResetRuntime()
    host = TalonHost(config=config, agent=runtime, channels=[channel])  # type: ignore[arg-type]
    await host.start()
    try:
        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/planner on",
                sender_id="UOWNER",
                metadata={"is_dm": True},
            ),
        )
        last_wake = "2026-06-01T12:00:00+00:00"
        state = PlannerState(
            enabled=True,
            home=host.planner_state.home,
            thread_generation=0,
            last_wake_at=last_wake,
            in_flight_workers=(
                InFlightWorkerRecord(
                    task_id="w-1",
                    name="worker",
                    goal="g1",
                    status="awaiting_approval",
                    pending_tools=("deploy",),
                ),
            ),
            pending_planner_approval_tools=("deploy",),
        )
        save_planner_state(config.planner_state_path, state)
        host._planner_state = state
        approval_task = asyncio.create_task(
            host._request_planner_tool_approval(
                ToolApprovalRequest(
                    conversation_id="w-1",
                    interrupt_id="int-reset",
                    action_requests=({"name": "deploy", "args": {}},),
                    source_label="Planner Worker `worker` (w-1)",
                    goal="g1",
                )
            )
        )
        for _ in range(50):
            if host._approval_broker.pending:
                break
            await asyncio.sleep(0.01)
        assert host._approval_broker.pending

        await host.receive_message(
            channel,
            ChannelMessage(
                conversation_id="D_HOME",
                text="/reset-all-history",
                sender_id="UOWNER",
                metadata={"is_dm": True},
            ),
        )
        with pytest.raises(asyncio.CancelledError):
            await approval_task

        assert runtime.cancelled_workers == 1
        assert not host._approval_broker.pending
        assert host.planner_state.thread_generation == 1
        assert host.planner_state.last_wake_at == last_wake
        assert host.planner_state.in_flight_workers == ()
        assert host.planner_state.pending_planner_approval_tools == ()
        assert ("planner", "planner") in runtime.cleared
    finally:
        await host.stop()


@pytest.mark.parametrize("failure", ["worker", "runner"])
async def test_home_history_reset_keeps_fence_through_quiesce_and_both_archive_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    channel = RecordingChannel(provider="slack")
    channel.config = type(
        "Cfg", (), {"exposure": ChannelExposure(operator_ids=frozenset({"UOWNER"}))}
    )()
    worker_cancelling = asyncio.Event()
    release_worker = asyncio.Event()
    retry = asyncio.Event()
    chat_clear_started = asyncio.Event()
    planner_clear_started = asyncio.Event()
    release_chat_clear = asyncio.Event()
    release_planner_clear = asyncio.Event()

    class _BlockedResetRuntime(_FakeResetRuntime):
        async def cancel_planner_workers(self) -> bool:
            worker_cancelling.set()
            await release_worker.wait()
            return failure != "worker" or retry.is_set()

        async def invoke_planner(self, request: AgentRequest) -> AgentResult:
            return AgentResult(text=request.text)

        async def recover_planner_interrupted(self, conversation_id: str) -> None:
            del conversation_id

        async def clear_history(self, channel: str, chat: str) -> None:
            if channel == "planner":
                planner_clear_started.set()
                await release_planner_clear.wait()
            else:
                chat_clear_started.set()
                await release_chat_clear.wait()
            await super().clear_history(channel, chat)

    config = TalonConfig(assistant_id="test", home=tmp_path, env={})
    runtime = _BlockedResetRuntime()
    host = TalonHost(config=config, agent=runtime, channels=[channel], planner_debounce_seconds=0)  # type: ignore[arg-type]
    cancel_in_flight = host.planner_runner.cancel_in_flight

    async def cancel_runner() -> bool:
        return await cancel_in_flight() and (failure != "runner" or retry.is_set())

    monkeypatch.setattr(host.planner_runner, "cancel_in_flight", cancel_runner)

    async def dm(command: str) -> None:
        await host.receive_message(
            channel, ChannelMessage("D_HOME", command, sender_id="UOWNER", metadata={"is_dm": True})
        )

    await host.start()
    try:
        await dm("/planner on")
        initial_state = config.planner_state_path.read_bytes()
        reset = asyncio.create_task(dm("/reset-all-history"))
        await asyncio.wait_for(worker_cancelling.wait(), 1)
        event = PlannerEvent(source="wake", text="due wake")
        assert not host.enqueue_planner_event(event)
        release_worker.set()
        await asyncio.wait_for(reset, 1)
        assert not host.enqueue_planner_event(event)
        assert not chat_clear_started.is_set()
        assert config.planner_state_path.read_bytes() == initial_state
        assert "Planner is paused" in channel.sent[-1][1]

        retry.set()
        reset = asyncio.create_task(dm("/reset-all-history"))
        await asyncio.wait_for(chat_clear_started.wait(), 1)
        assert not host.enqueue_planner_event(event)
        release_chat_clear.set()
        await asyncio.wait_for(planner_clear_started.wait(), 1)
        assert not host.enqueue_planner_event(event)
        release_planner_clear.set()
        await asyncio.wait_for(reset, 1)

        assert runtime.cleared == [("slack", "D_HOME"), ("planner", "planner")]
        assert host.planner_state.thread_generation == 1
        assert host.enqueue_planner_event(event)
    finally:
        for signal in (retry, release_worker, release_chat_clear, release_planner_clear):
            signal.set()
        await host.stop()
