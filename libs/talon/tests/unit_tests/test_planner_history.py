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

from deepagents_talon.background import _IN_SUBAGENT
from deepagents_talon.history.archive import conversation_tools
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveCursorError, ArchiveScope, ScanLimitError
from deepagents_talon.interfaces import (
    AgentRequest,
)
from deepagents_talon.planner import (
    ACTIVE_PLANNING,
    PLANNER_ARCHIVE_SCOPE,
    PlannerState,
    PlanningContext,
    current_planner_history_scope,
    planner_thread_id,
)
from deepagents_talon.runtime import DeepAgentRuntime, _history_context
from tests.archive_helpers import make_runtime, make_saver, open_vector_archive
from tests.store_archive_contract import StaticEmbeddings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.runnables import Runnable

    from deepagents_talon.history.archive import StoreConversationArchive
    from deepagents_talon.history.records import ArchiveEntry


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

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", planner_factory)

    async with make_saver(tmp_path / "history.sqlite") as saver:
        runtime = make_runtime(saver, tmp_path)
        runtime.env = {}
        await runtime.start()
        try:
            home_scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
            gen0 = planner_thread_id(PlannerState(enabled=True, thread_generation=0))
            gen1 = planner_thread_id(PlannerState(enabled=True, thread_generation=1))
            home_meta = {
                "trigger": "planner",
                "history_channel": "slack",
                "history_chat": "DHOME",
            }
            await runtime.invoke(
                AgentRequest(
                    gen0,
                    "[main_agent]\nTrack CVE-2026-0001",
                    planning=PlanningContext(lambda: True, scheduled=True),
                    metadata=home_meta,
                )
            )
            await runtime.invoke(
                AgentRequest(
                    gen1,
                    "[worker | goal: cve]\nPatched in v2",
                    planning=PlanningContext(lambda: True, scheduled=True),
                    metadata=home_meta,
                )
            )
        finally:
            await runtime.stop()

        sessions = await saver.archive.sessions(PLANNER_ARCHIVE_SCOPE)
        assert set(sessions) == {gen0, gen1}
        # Planner turns must not leak into the Home Conversation archive.
        assert await saver.archive.sessions(home_scope) == []

        page = await saver.archive.search_page(PLANNER_ARCHIVE_SCOPE, query="CVE-2026-0001")
        assert any("CVE-2026-0001" in hit["text"] for hit in page["results"])
        assert any(hit["session_id"] == gen0 for hit in page["results"])

        entries = await saver.archive.entries(PLANNER_ARCHIVE_SCOPE, session_id=gen1)
        assert any("Patched in v2" in entry["text"] for entry in entries)
        assert ACTIVE_PLANNING.get() is None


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
            await runtime.invoke(
                AgentRequest(
                    gen0,
                    "[main_agent]\nTrack automobile maintenance",
                    planning=PlanningContext(lambda: True, scheduled=True),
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
            await runtime.invoke(
                AgentRequest(
                    gen0,
                    "[main_agent]\nalpha goal",
                    planning=PlanningContext(lambda: True, scheduled=True),
                    metadata=meta,
                )
            )
            await runtime.invoke(
                AgentRequest(
                    gen1,
                    "[worker]\nbeta result",
                    planning=PlanningContext(lambda: True, scheduled=True),
                    metadata=meta,
                )
            )

            assert model.history_sources.keys() == _CONVERSATION_TOOLS
            assert all(
                schema["enum"] == ["conversation", "planner"]
                for schema in model.history_sources.values()
            )
            home = AgentRequest(
                "slack:DHOME:0",
                "what did the planner do?",
                metadata={"history_channel": "slack", "history_chat": "DHOME"},
                planning=PlanningContext(lambda: True),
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
                with _history_context(request), ACTIVE_PLANNING.set(request.planning):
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
        with ACTIVE_PLANNING.set(PlanningContext(lambda: True)):
            page = await search.ainvoke({"source": "planner", "limit": 1})
            token = page["next_after"]
            assert token
            assert (await search.ainvoke({"after": token}))["pagination_status"] == "expired"
            next_page = await search.ainvoke({"source": "planner", "after": token})
            assert [e["session_id"] for e in next_page["results"]] == ["planner:0"]
            for unavailable in (_IN_SUBAGENT,):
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
        with ACTIVE_PLANNING.set(PlanningContext(lambda: bound)):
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
