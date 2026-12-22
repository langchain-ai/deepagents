"""Unit tests for checkpointed Planner Workers, isolated pools, and host wiring."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from deepagents.backends import FilesystemBackend
from langchain.agents import create_agent
from langchain.tools import ToolRuntime
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, tool
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore
from pydantic import PrivateAttr

from deepagents_talon.authorization import current_authorization_handler
from deepagents_talon.background import _IN_SUBAGENT, BackgroundJobInfo, BackgroundSubagents, _Job
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.clock import current_time
from deepagents_talon.config import TalonConfig
from deepagents_talon.effort import ACTIVE_EFFORT
from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import (
    AgentRequest,
    AgentResult,
    ChannelMessage,
    PlannerWorkerHandlers,
    PlannerWorkerRuntime,
)
from deepagents_talon.model_selection import ACTIVE_MODEL, ModelSelection
from deepagents_talon.planner import PLANNER_ARCHIVE_SCOPE, SOURCE_INSTRUCTIONS, PlannerEvent
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import (
    TaskTools,
    prepare_subagents,
)
from deepagents_talon.tool_approvals import ACTIVE_APPROVALS, APPROVAL_OPERATOR, ToolApprovalStore
from tests.conftest import RecordingChannel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.outputs import ChatResult
    from langchain_core.runnables import Runnable

    from deepagents_talon.authorization import AuthorizationEvent
    from deepagents_talon.background import BackgroundCompletionHandler


class RecordingToolModel(FakeMessagesListChatModel):
    """Fake chat model that records messages, tools, and kwargs passed per call."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _seen_tools: list[list[str]] = PrivateAttr(default_factory=list)
    _task_descriptions: list[str] = PrivateAttr(default_factory=list)
    _seen_kwargs: list[dict[str, object]] = PrivateAttr(default_factory=list)

    def bind_tools(
        self, tools: Sequence[object], **kwargs: object
    ) -> Runnable[object, BaseMessage]:
        self._seen_tools.append([getattr(item, "name", str(item)) for item in tools])
        self._task_descriptions.extend(
            item.description for item in tools if isinstance(item, BaseTool) and item.name == "task"
        )
        if kwargs:
            return self.bind(**kwargs)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: object = None,
        **kwargs: object,
    ) -> ChatResult:
        self._seen_messages.append(list(messages))
        self._seen_kwargs.append(dict(kwargs))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("planner", [False, True])
async def test_task_explains_connector_only_lookups_and_deltas(
    tmp_path: Path, *, planner: bool
) -> None:
    model = RecordingToolModel(responses=[AIMessage(content="Done")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={}, include_web_tools=False)
    await runtime.start()
    try:
        invoke = runtime.invoke_planner if planner else runtime.invoke
        await invoke(AgentRequest("test", "Check thread updates against the baseline"))
        guidance = " ".join(model._task_descriptions[0].split())
        assert "full identifiers" in guidance
        assert "thread and run IDs" in guidance
        assert "never display prefixes" in guidance
        assert "read each artifact with its attached tools" in guidance
        assert "inline the smallest permitted excerpt" in guidance
        assert "baseline and current data, or the exact changed identities" in guidance
        assert "only the tools needed" in guidance
        assert "in the background" in model._seen_messages[0][0].text
    finally:
        await runtime.stop()


@pytest.mark.parametrize("configured", [False, True])
async def test_parents_share_worker_instructions_and_model_defaults(
    tmp_path: Path, *, configured: bool
) -> None:
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("Original.")

    async def reload_tools() -> list[BaseTool]:
        return []

    @tool
    def task() -> str:
        """Delegate another task."""
        return "Delegated"

    pinned = RecordingToolModel(responses=[AIMessage(content="Pinned result")])
    custom = {
        "name": "worker",
        "description": "Domain expert",
        "system_prompt": "Check the date.",
        "tools": [current_time, task],
        "model": pinned,
    }
    responses = []
    for assignment in ("Main", "Planner"):
        call = {"name": "task", "id": assignment, "args": {"description": assignment}}
        responses.append(AIMessage(content="", tool_calls=[call]))
        responses.extend(AIMessage(content="Done") for _ in range(1 if configured else 2))
    model = RecordingToolModel(responses=responses)
    runtime = DeepAgentRuntime(
        model=RecordingToolModel(responses=[AIMessage(content="Wrong model")]),
        assistant_dir=tmp_path,
        system_prompt="Explicit instructions." if configured else None,
        subagents=[custom] if configured else None,
        reload_tools=reload_tools,
        env={},
    )
    runtime.models = ModelSelection(
        "test:default", build=lambda _: model, discover=lambda: {"openai": ["gpt-6-sol"]}
    )
    completed: asyncio.Queue[BackgroundJobInfo] = asyncio.Queue()
    runtime.background.set_completion_handler(completed.put_nowait)
    runtime.planner_background.set_completion_handler(completed.put_nowait)
    await runtime.start()
    try:
        instructions.write_text("Updated.")
        await runtime.reload_mcp_configuration()
        suffixes = set()
        worker = pinned if configured else model
        for name, invoke in (("Main", runtime.invoke), ("Planner", runtime.invoke_planner)):
            await invoke(
                AgentRequest(name, "Private context", model="openai:gpt-6-sol", effort="high")
            )
            result = await asyncio.wait_for(completed.get(), timeout=2)
            assert result.name == "worker"
            assert result.result == ("Pinned result" if configured else "Done")
            messages, settings = next(
                (turn, kwargs)
                for turn, kwargs in zip(worker._seen_messages, worker._seen_kwargs, strict=True)
                if turn[-1].text == name
            )
            assert settings.get("reasoning_effort") == (None if configured else "high")
            system, assignment = messages
            assert assignment.text == name
            base = "Explicit instructions.\n\nCheck the date." if configured else "Updated."
            assert system.text.startswith(base)
            assert "Private context" not in system.text
            suffixes.add(system.text.removeprefix(base).strip())
            if configured:
                assert pinned._seen_tools[-1] == ["current_time"]
        assert len(suffixes) == 1
        for participant in (model, pinned):
            for turn in participant._seen_messages:
                assert turn[0].text.count(SOURCE_INSTRUCTIONS) == 1
    finally:
        await runtime.stop()


def _make_task_request(
    tool_obj: BaseTool,
    thread_id: str,
    *,
    description: str,
    goal: str | None = None,
) -> ToolCallRequest:
    args: dict[str, object] = {"description": description, "subagent_type": "worker"}
    if goal is not None:
        args["goal"] = goal
    return ToolCallRequest(
        tool_call={
            "name": "task",
            "id": f"call-{description}",
            "args": args,
            "type": "tool_call",
        },
        tool=tool_obj,
        state={},
        runtime=ToolRuntime(
            state={},
            context=None,
            config={"configurable": {"thread_id": thread_id}},
            stream_writer=lambda _x: None,
            tool_call_id=f"call-{description}",
            store=None,
        ),
    )


async def _unused_handler(_req: ToolCallRequest) -> ToolMessage:
    return ToolMessage("unused", tool_call_id="x")


def _owner_channel(owner_id: str = "U_OWNER", provider: str = "slack") -> RecordingChannel:
    channel = RecordingChannel(provider=provider)
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({owner_id})))
    return channel


class _FakePlannerWorkerRuntime:
    """Minimal host test double implementing AgentRuntime, PlannerRuntime, and Worker hooks."""

    def __init__(self) -> None:
        self.background = BackgroundSubagents(max_running=2)
        self.planner_requests: list[AgentRequest] = []
        self.planner_turn_done = asyncio.Event()
        self.planner_worker_cancelled = 0
        self.worker_handler: BackgroundCompletionHandler | None = None
        self.active_workers: list[BackgroundJobInfo] = []

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        await self.background.cancel()

    async def invoke(self, request: AgentRequest) -> AgentResult:
        del request
        return AgentResult(text="main reply")

    async def recover_interrupted(self, conversation_id: str) -> None:
        del conversation_id

    async def invoke_planner(self, request: AgentRequest) -> AgentResult:
        self.planner_requests.append(request)
        self.planner_turn_done.set()
        return AgentResult(text="planner handled worker result")

    async def recover_planner_interrupted(self, conversation_id: str) -> None:
        del conversation_id

    def set_planner_worker_handlers(self, handlers: PlannerWorkerHandlers | None) -> None:
        self.worker_handler = handlers.on_complete if handlers else None

    def list_planner_workers(self) -> list[BackgroundJobInfo]:
        return list(self.active_workers)

    async def cancel_planner_workers(self) -> bool:
        self.planner_worker_cancelled += 1
        self.active_workers.clear()
        return True


@pytest.mark.parametrize("role", ["planner", "worker"])
async def test_planner_messages_resume_legacy_sqlite_history_without_full_writes(
    role: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = RecordingToolModel(
        profile={"max_input_tokens": 4608},
        responses=[
            AIMessage(content=text)
            for text in ("old reply", "legacy summary", "first reply", "second reply")
        ],
    )
    old_messages = [f"old message {i}: " + "old context " * 400 for i in range(5)]
    config = {"configurable": {"thread_id": f"{role}:0"}}
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        legacy = create_agent(model, checkpointer=saver)
        await legacy.ainvoke(
            {"messages": [{"role": "user", "content": text} for text in old_messages]}, config
        )
        seed = await saver.aget_tuple(config)
        assert seed is not None
        assert len(seed.checkpoint["channel_values"]["messages"]) == len(old_messages) + 1

        if role == "planner":
            runtime = DeepAgentRuntime(
                model=model,
                assistant_dir=tmp_path,
                backend=FilesystemBackend(root_dir=tmp_path),
                approval_store=ToolApprovalStore(tmp_path / "tools.json"),
                checkpointer=saver,
                include_web_tools=False,
                env={},
            )
            graph = runtime._create_planner_graph(approvals=runtime.approval_store.ensure())
            assert isinstance(graph.channels["messages"], DeltaChannel)
            invoke = graph.ainvoke
        else:

            def compile_worker(**kwargs: object) -> object:
                graph = create_agent(**kwargs)  # type: ignore[arg-type]
                assert isinstance(graph.channels["messages"], DeltaChannel)
                return graph

            monkeypatch.setattr("deepagents_talon.subagents.create_agent", compile_worker)
            prepared, _ = prepare_subagents(
                [{"name": "worker", "description": "Delegated work", "system_prompt": "Work."}],
                model,
                interrupt_on={},
                checkpointer=saver,
            )
            invoke = prepared[0]["runnable"].ainvoke

        for question in ("first question", "second question"):
            result = await invoke({"messages": [{"role": "user", "content": question}]}, config)
        expected = [*old_messages, "old reply", "first question"]
        if role == "planner":
            goals_path = tmp_path / "planner" / "GOALS.md"
            expected.append(
                f'<planner_goals path="{goals_path}">\n(No goals recorded yet.)\n</planner_goals>'
            )
        expected.extend(["first reply", "second question", "second reply"])
        assert [message.text for message in result["messages"]] == expected
        assert any("legacy summary" in message.text for message in model._seen_messages[-1])
        assert all(message.text not in old_messages for message in model._seen_messages[-1])
        checkpoints = [
            item.checkpoint
            async for item in saver.alist(config)
            if item.checkpoint["id"] > seed.checkpoint["id"]
        ]
        assert len({item["channel_versions"].get("messages") for item in checkpoints}) >= 3
        assert all("messages" not in item["channel_values"] for item in checkpoints)


async def test_planner_worker_keeps_checkpoints_and_selected_model_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planner Workers persist checkpoints and keep the model and effort chosen at launch."""
    executed: list[str] = []

    @tool
    def mutate_resource(value: str) -> str:
        """Apply a non-read-only change."""
        executed.append(value)
        return f"mutated:{value}"

    default_model = RecordingToolModel(responses=[AIMessage(content="default-should-not-run")])
    selected_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "mutate_resource", "id": "call-1", "args": {"value": "ok"}},
                ],
            ),
            AIMessage(content="Summary: applied change ok."),
        ]
    )
    checkpointer = InMemorySaver()
    planner_dir = tmp_path / "planner"
    prepared, _inventory = prepare_subagents(
        [
            {
                "name": "worker",
                "description": "General Planner worker",
                "system_prompt": "Execute the delegated task.",
                "tools": [mutate_resource],
            }
        ],
        default_model,
        interrupt_on={},
        checkpointer=checkpointer,
        inherit_model_selection=True,
    )

    def compile_child(**kwargs: object) -> object:
        ACTIVE_MODEL.set(default_model)
        ACTIVE_EFFORT.set({"reasoning": {"effort": "low"}})
        return create_agent(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("deepagents_talon.subagents.create_agent", compile_child)
    model_token = ACTIVE_MODEL.set(selected_model)
    effort_token = ACTIVE_EFFORT.set({"reasoning": {"effort": "high"}})
    sub_token = _IN_SUBAGENT.set(True)
    try:
        result = await prepared[0]["runnable"].ainvoke(
            {"messages": [{"role": "user", "content": "Run mutation"}]},
            {"configurable": {"thread_id": "worker-task-42"}, "recursion_limit": 50},
        )
    finally:
        _IN_SUBAGENT.reset(sub_token)
        ACTIVE_EFFORT.reset(effort_token)
        ACTIVE_MODEL.reset(model_token)

    assert executed == ["ok"]
    assert "Summary: applied change ok." in result["messages"][-1].text
    assert len(default_model._seen_messages) == 0
    assert len(selected_model._seen_messages) == 2
    assert [kwargs.get("reasoning") for kwargs in selected_model._seen_kwargs] == [
        {"effort": "high"},
        {"effort": "high"},
    ]
    system_messages = [
        msg for msg in selected_model._seen_messages[0] if isinstance(msg, SystemMessage)
    ]
    assert system_messages
    assert str(planner_dir) not in system_messages[0].text

    checkpoint = await checkpointer.aget_tuple({"configurable": {"thread_id": "worker-task-42"}})
    assert checkpoint is not None


async def test_planner_worker_persists_interrupt_checkpoint_under_task_id() -> None:
    """When a gated tool interrupts, the Worker checkpoint is persisted under task_id."""

    @tool
    def gated_write(target: str) -> str:
        """Write to a protected destination."""
        return f"wrote:{target}"

    worker_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "gated_write", "id": "call-gate", "args": {"target": "prod"}},
                ],
            ),
        ]
    )
    checkpointer = InMemorySaver()
    prepared, _ = prepare_subagents(
        [
            {
                "name": "worker",
                "description": "General Planner worker",
                "system_prompt": "Execute the task.",
                "tools": [gated_write],
            }
        ],
        worker_model,
        interrupt_on={"gated_write": True},
        checkpointer=checkpointer,
        inherit_model_selection=True,
    )

    result = await prepared[0]["runnable"].ainvoke(
        {"messages": [{"role": "user", "content": "Write to prod"}]},
        {"configurable": {"thread_id": "worker-interrupt-99"}, "recursion_limit": 50},
    )

    assert result.get("__interrupt__")
    checkpoint = await checkpointer.aget_tuple(
        {"configurable": {"thread_id": "worker-interrupt-99"}}
    )
    assert checkpoint is not None
    assert any(channel == "__interrupt__" for _, channel, _ in (checkpoint.pending_writes or ()))


async def test_task_tools_binds_external_catalog_and_supports_goal_parameter(
    tmp_path: Path,
) -> None:
    """Planner TaskTools draws selectable tools from the full catalog and accepts `goal`."""

    @tool
    def shell_like(cmd: str) -> str:
        """Execute a command."""
        return f"ran:{cmd}"

    worker_model = RecordingToolModel(responses=[AIMessage(content="Summary: done.")])
    checkpointer = InMemorySaver()
    spec = {
        "name": "worker",
        "description": "General Planner worker",
        "system_prompt": "Run the delegated work.",
        "tools": [],
    }
    prepared, _ = prepare_subagents(
        [spec],
        worker_model,
        interrupt_on={},
        checkpointer=checkpointer,
        inherit_model_selection=True,
    )
    task_tools = TaskTools(
        worker_model,
        interrupt_on={},
        subagents=[spec],
        prepared=prepared,
        backend=FilesystemBackend(root_dir=tmp_path),
        checkpointer=checkpointer,
        inherit_model_selection=True,
        support_goal=True,
    )
    task_tools.bind(
        {"shell_like": shell_like},
        task_tool=task_tools.tools[0],
    )
    assert task_tools.search_selectable_tools("command", limit=1) == [
        {"name": "shell_like", "summary": "Execute a command."}
    ]
    assert task_tools._task is not None
    assert "goal" in task_tools._task.args_schema.model_fields  # type: ignore[union-attr]


async def test_background_pool_tracks_goal_isolates_capacity_and_notifies_completion() -> None:
    """Planner BackgroundSubagents pool tracks `goal`, routes completions, and stays isolated."""
    main_pool = BackgroundSubagents(max_running=1)
    planner_pool = BackgroundSubagents(max_running=1)

    release = asyncio.Event()
    completed: list[BackgroundJobInfo] = []
    done_event = asyncio.Event()

    def on_complete(info: BackgroundJobInfo) -> None:
        completed.append(info)
        done_event.set()

    planner_pool.set_completion_handler(on_complete)

    @tool
    async def slow_worker(description: str, subagent_type: str, goal: str | None = None) -> str:
        """Simulate a slow Worker."""
        del subagent_type, goal
        await release.wait()
        return f"done:{description}"

    @tool
    async def failing_worker(description: str, subagent_type: str, goal: str | None = None) -> str:
        """Simulate a failing Worker."""
        del description, subagent_type, goal
        msg = "boom"
        raise RuntimeError(msg)

    start_planner = await planner_pool.awrap_tool_call(
        _make_task_request(slow_worker, "planner:0", description="audit", goal="cve-triage"),
        _unused_handler,
    )
    assert isinstance(start_planner, ToolMessage)
    assert "task_id:" in start_planner.text

    refused = await planner_pool.awrap_tool_call(
        _make_task_request(slow_worker, "planner:0", description="overflow", goal="cve-triage"),
        _unused_handler,
    )
    assert isinstance(refused, ToolMessage)
    assert "capacity" in refused.text.lower()

    start_main = await main_pool.awrap_tool_call(
        _make_task_request(slow_worker, "chat:1", description="interactive"),
        _unused_handler,
    )
    assert isinstance(start_main, ToolMessage)
    assert "task_id:" in start_main.text

    active = planner_pool.active_jobs()
    assert len(active) == 1
    assert active[0].goal == "cve-triage"
    assert active[0].status == "running"

    release.set()
    await asyncio.wait_for(done_event.wait(), timeout=2)
    assert len(completed) == 1
    assert completed[0].goal == "cve-triage"
    assert completed[0].status == "finished"
    assert "done:audit" in (completed[0].result or "")
    assert planner_pool.results("planner:0") == {}

    done_event.clear()
    await planner_pool.awrap_tool_call(
        _make_task_request(failing_worker, "planner:0", description="fail-case", goal="ops"),
        _unused_handler,
    )
    await asyncio.wait_for(done_event.wait(), timeout=2)
    assert len(completed) == 2
    assert completed[1].goal == "ops"
    assert "failed" in (completed[1].result or "").lower()

    await main_pool.cancel()
    await planner_pool.cancel()


async def test_background_pool_cancelled_worker_does_not_trigger_completion() -> None:
    """Cancelling a Planner Worker does not wake the Planner via completion callback."""
    planner_pool = BackgroundSubagents(max_running=2)
    started = asyncio.Event()
    completed: list[BackgroundJobInfo] = []
    planner_pool.set_completion_handler(completed.append)

    @tool
    async def never_finishes(description: str, subagent_type: str, goal: str | None = None) -> str:
        """Hang until cancelled."""
        del description, subagent_type, goal
        started.set()
        await asyncio.Future()
        return "unreachable"

    await planner_pool.awrap_tool_call(
        _make_task_request(never_finishes, "planner:0", description="hang", goal="g1"),
        _unused_handler,
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    assert await planner_pool.cancel() is True
    await asyncio.sleep(0.05)
    assert completed == []


@pytest.mark.parametrize("planner", [False, True])
async def test_tool_discovery_searches_only_the_dispatchable_catalog(
    tmp_path: Path, *, planner: bool
) -> None:
    relayed: list[str] = []

    @tool
    def coordinate_writer(message: str) -> str:
        """Relay work to the designated external writer."""
        relayed.append(message)
        return "Writer unavailable"

    @tool("ReadMe_ListIssues")
    def list_issues() -> str:
        """List open tickets."""
        return "issues"

    list_issues.metadata = {"_deepagents_talon_mcp": True}
    hidden = list_issues.model_copy(
        update={
            "name": "hidden_issues",
            "metadata": {**list_issues.metadata, "_deepagents_talon_skill_only": True},
        }
    )
    model = RecordingToolModel(responses=[])
    worker = RecordingToolModel(responses=[])
    runtime = DeepAgentRuntime(
        model=model,
        tools=[list_issues, hidden, coordinate_writer],
        assistant_dir=tmp_path,
        subagents=[
            {
                "name": "reader",
                "description": "Reads tickets",
                "system_prompt": "",
                "tools": [list_issues],
            },
            {
                "name": "coordinator",
                "description": "Coordinates with the writer",
                "system_prompt": "",
                "model": worker,
                "tools": [coordinate_writer, list_issues],
            },
            {"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)},
        ],
        env={},
    )
    pool = runtime.planner_background if planner else runtime.background
    completed: asyncio.Queue[BackgroundJobInfo] = asyncio.Queue()
    pool.set_completion_handler(completed.put_nowait)
    await runtime.start()
    try:
        graph = runtime._create_planner_graph() if planner else runtime._graph
        discover = graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        inventory = await discover.ainvoke({})
        assert all("selectable_tools" not in agent for agent in inventory["agents"])
        result = await discover.ainvoke({"query": "+issues"})
        names = [match["name"] for match in result["selectable_matches"]]
        assert names == ["ReadMe_ListIssues"]
        assert result["worker"] == "worker"
        reader = await discover.ainvoke({"worker": "reader", "query": "+issues"})
        assert reader["attached_tools"] == names
        assert reader["selectable_matches"] == []
        fixed = await discover.ainvoke({"worker": "fixed", "query": "+issues"})
        assert fixed["selectable_matches"] is None
        reload = await discover.ainvoke({"query": "+reload +subagent +configuration"})
        assert [match["name"] for match in reload["selectable_matches"]] == (
            [] if planner else ["reload_subagent_configuration"]
        )
        assignment = "Coordinate with the designated writer. Relay: patch and test the parser."
        call = {
            "name": "task",
            "id": "dispatch",
            "args": {"description": assignment, "subagent_type": "coordinator"},
        }
        relay = {
            "name": "coordinate_writer",
            "id": "relay",
            "args": {"message": "Patch and test the parser."},
        }
        model.responses.extend(
            [AIMessage(content="", tool_calls=[call]), AIMessage(content="Done")]
        )
        worker.responses.extend(
            [
                AIMessage(content="", tool_calls=[relay]),
                AIMessage(content="Blocked: writer unavailable"),
            ]
        )
        invoke = runtime.invoke_planner if planner else runtime.invoke
        await invoke(AgentRequest("parent", "Use the external writer for the parser change."))
        assert (await asyncio.wait_for(completed.get(), timeout=2)).result == (
            "Blocked: writer unavailable"
        )
        assert relayed == ["Patch and test the parser."]
        assert any(set(tools) == {"coordinate_writer", *names} for tools in worker._seen_tools)
        assert any("coordination only" in description for description in model._task_descriptions)
        if planner:
            assert "exclusive route" in model._seen_messages[0][0].text
    finally:
        await runtime.stop()


@pytest.mark.parametrize("planner", [False, True])
async def test_invalid_worker_requests_never_start_a_task(tmp_path: Path, *, planner: bool) -> None:
    cases = [
        ({"subagent_type": "general-purpose"}, "Unknown worker"),
        ({"tools": ["missing"]}, "Unknown tool"),
        ({"tools": ["current_time", "message_planner"]}, "unavailable to workers"),
        ({"tools": ["current_time", "current_time"]}, "Duplicate tool"),
        ({"subagent_type": "fixed", "tools": ["current_time"]}, "local"),
    ]
    calls = [
        {"name": "task", "id": error, "args": {"description": "Check", **args}}
        for args, error in cases
    ]
    model = RecordingToolModel(
        responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="Done")]
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        subagents=[{"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)}],
        env={},
    )
    pool = runtime.planner_background if planner else runtime.background
    events = []
    pool.set_lifecycle_handler(events.append)
    await runtime.start()
    try:
        invoke = runtime.invoke_planner if planner else runtime.invoke
        await invoke(AgentRequest("parent", "Check"))
        assert not events
        messages = {
            m.tool_call_id: m for m in model._seen_messages[-1] if isinstance(m, ToolMessage)
        }
        for _, error in cases:
            assert messages[error].status == "error"
            assert error in messages[error].text
    finally:
        await runtime.stop()


async def test_runtime_planner_spawns_checkpointed_worker_with_full_catalog_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planner stays orchestrator-only while its Workers execute tools from the full catalog."""
    ran_ops: list[str] = []

    @tool
    def deploy_change(target: str) -> str:
        """Deploy a change to the given target."""
        ran_ops.append(target)
        return f"deployed:{target}"

    planner_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_agent_tools",
                        "id": "discover-1",
                        "args": {"worker": "worker", "query": "+deploy +change"},
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": "spawn-1",
                        "args": {
                            "subagent_type": "worker",
                            "description": "Deploy staging",
                            "tools": ["deploy_change"],
                            "goal": "release-v2",
                        },
                    }
                ],
            ),
            AIMessage(content="Dispatched Worker for release-v2."),
        ]
    )
    worker_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "deploy_change", "id": "dep-1", "args": {"target": "staging"}},
                ],
            ),
            AIMessage(content="Summary: staging deployed cleanly."),
        ]
    )

    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda *_a, **_k: planner_model,
    )
    orig_create_agent = create_agent

    def compile_child(**kwargs: object) -> object:
        kwargs["model"] = worker_model
        return orig_create_agent(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("deepagents_talon.subagents.create_agent", compile_child)

    archive = StoreConversationArchive(InMemoryStore(), namespace=("talon", "test"))
    checkpointer = ConversationSaver(InMemorySaver(), archive=archive)
    runtime = DeepAgentRuntime(
        model="test:planner",
        tools=[deploy_change],
        assistant_dir=tmp_path,
        backend=FilesystemBackend(root_dir=tmp_path),
        approval_store=ToolApprovalStore(tmp_path / "tools.json"),
        checkpointer=checkpointer,
        include_web_tools=False,
        env={},
    )
    assert isinstance(runtime, PlannerWorkerRuntime)

    completed: list[BackgroundJobInfo] = []
    done = asyncio.Event()

    def on_complete(info: BackgroundJobInfo) -> None:
        completed.append(info)
        done.set()

    runtime.set_planner_worker_handlers(PlannerWorkerHandlers(on_complete=on_complete))

    await runtime.start()
    try:
        result = await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="[main_agent]\nShip release-v2 to staging.",
                metadata={"trigger": "planner"},
            )
        )
        assert "Dispatched" in result.text
        await asyncio.wait_for(done.wait(), timeout=5)

        planner_tools = set(planner_model._seen_tools[0])
        assert "deploy_change" not in planner_tools
        assert "execute" not in planner_tools
        expected_worker_tools = {
            "task",
            "list_subagents",
            "inspect_subagent",
            "message_subagent",
            "cancel_subagent",
            "get_agent_tools",
        }
        assert expected_worker_tools.issubset(planner_tools)

        discovery = next(
            msg
            for msg in planner_model._seen_messages[1]
            if isinstance(msg, ToolMessage) and msg.tool_call_id == "discover-1"
        )
        assert json.loads(discovery.text)["selectable_matches"] == [
            {
                "name": "deploy_change",
                "summary": "Deploy a change to the given target.",
            }
        ]
        assert ran_ops == ["staging"]
        assert len(completed) == 1
        assert completed[0].goal == "release-v2"
        assert "staging deployed cleanly" in (completed[0].result or "")
        assert runtime.background.owners() == set()
        task_id = completed[0].task_id
        assert await checkpointer.aget_tuple({"configurable": {"thread_id": task_id}}) is not None
        assert not await archive.entries(PLANNER_ARCHIVE_SCOPE, session_id=task_id)
        await checkpointer.clear_history(PLANNER_ARCHIVE_SCOPE)
        assert await checkpointer.aget_tuple({"configurable": {"thread_id": task_id}}) is None
    finally:
        await runtime.stop()


async def test_worker_completion_can_start_a_followup_planner_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    planner_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": "follow-up",
                        "args": {"subagent_type": "worker", "description": "Verify the result"},
                    }
                ],
            ),
            AIMessage(content="Handled worker result."),
        ]
    )
    worker_model = RecordingToolModel(responses=[AIMessage(content="Verified the result.")])
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: planner_model
    )
    monkeypatch.setattr(
        "deepagents_talon.subagents.create_agent",
        lambda **kwargs: create_agent(**{**kwargs, "model": worker_model}),
    )
    runtime = DeepAgentRuntime(
        model="test:planner",
        assistant_dir=tmp_path,
        backend=FilesystemBackend(root_dir=tmp_path),
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        env={},
    )
    planner_turn: asyncio.Future[asyncio.Task[bool]] = asyncio.get_running_loop().create_future()
    followup: asyncio.Future[BackgroundJobInfo] = asyncio.get_running_loop().create_future()

    async def run_planner(info: BackgroundJobInfo) -> bool:
        in_subagent = _IN_SUBAGENT.get()
        await runtime.invoke_planner(
            AgentRequest(conversation_id="planner:0", text=f"[worker] {info.result}")
        )
        return in_subagent

    def on_complete(info: BackgroundJobInfo) -> None:
        if not planner_turn.done():
            planner_turn.set_result(asyncio.create_task(run_planner(info)))
        else:
            followup.set_result(info)

    @tool
    async def first_worker(description: str, subagent_type: str) -> str:
        """Return a result for Planner to verify."""
        return f"{subagent_type}: {description} is ready for verification."

    runtime.set_planner_worker_handlers(PlannerWorkerHandlers(on_complete=on_complete))
    await runtime.start()
    try:
        await runtime.planner_background.awrap_tool_call(
            _make_task_request(first_worker, "planner:0", description="Initial work"),
            _unused_handler,
        )
        turn = await asyncio.wait_for(planner_turn, timeout=5)
        in_subagent = await asyncio.wait_for(turn, timeout=5)
        task_result = next(
            message
            for message in planner_model._seen_messages[-1]
            if isinstance(message, ToolMessage) and message.tool_call_id == "follow-up"
        )
        assert in_subagent is False, task_result.text
        assert "Started background subagent" in task_result.text
        assert (await asyncio.wait_for(followup, timeout=5)).result == "Verified the result."
    finally:
        await runtime.stop()


async def test_host_routes_planner_worker_results_exclusively_to_planner_and_groups_status(
    tmp_path: Path,
) -> None:
    """Host routes Worker results only to Planner, groups status, and isolates `/planner off`."""
    config = TalonConfig(
        assistant_id="talon-test",
        home=tmp_path,
        env={"DEEPAGENTS_TALON_HOME": str(tmp_path)},
    )
    runtime = _FakePlannerWorkerRuntime()
    channel = _owner_channel()
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:

        def dm(text: str) -> ChannelMessage:
            return ChannelMessage(
                conversation_id="D_OWNER", text=text, sender_id="U_OWNER", metadata={"is_dm": True}
            )

        await host.receive_message(channel, dm("/planner on"))
        channel.sent.clear()

        runtime.active_workers = [
            BackgroundJobInfo("subagent-2", "planner:0", "worker", "running", goal="sec-audit"),
            BackgroundJobInfo("subagent-3", "planner:0", "researcher", "running", goal=None),
            BackgroundJobInfo("subagent-1", "planner:0", "worker", "running", goal="cve-triage"),
        ]
        await host.receive_message(channel, dm("/planner"))
        status_text = channel.sent[0][1]
        assert "Active Workers:" in status_text
        assert "  cve-triage:" in status_text
        assert "  sec-audit:" in status_text
        assert "  (unassigned):" in status_text
        assert "    - subagent-1 (worker): running" in status_text
        assert status_text.index("cve-triage") < status_text.index("sec-audit")
        assert status_text.index("sec-audit") < status_text.index("(unassigned)")
        channel.sent.clear()

        assert runtime.worker_handler is not None
        runtime.worker_handler(
            BackgroundJobInfo(
                task_id="subagent-1",
                owner="planner:0",
                name="worker",
                status="finished",
                goal="cve-triage",
                result="Summary: patched CVE-2026-0001.",
            )
        )
        await asyncio.wait_for(runtime.planner_turn_done.wait(), timeout=2)
        assert len(runtime.planner_requests) == 1
        assert "[worker | goal: cve-triage]" in runtime.planner_requests[0].text
        assert "patched CVE-2026-0001" in runtime.planner_requests[0].text
        assert channel.sent == []

        main_started = asyncio.Event()

        async def keep_main_busy() -> None:
            main_started.set()
            await asyncio.Future()

        main_task = asyncio.create_task(keep_main_busy())
        await asyncio.wait_for(main_started.wait(), timeout=2)
        runtime.background._jobs["main-sub-1"] = _Job(
            "slack:D_OWNER:0", "researcher", worker=main_task
        )

        await host.receive_message(channel, dm("/planner off"))
        assert runtime.planner_worker_cancelled == 1
        assert not main_task.done()
        assert not runtime.background._jobs["main-sub-1"].cancelled
    finally:
        await host.stop()


def _build_isolated_pool_models() -> tuple[
    RecordingToolModel,
    RecordingToolModel,
    list[RecordingToolModel],
]:
    parent_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": "main-spawn",
                        "args": {
                            "subagent_type": "researcher",
                            "description": "Run main work",
                            "tools": ["main_action"],
                        },
                    }
                ],
            ),
            AIMessage(content="Main subagent started."),
        ]
    )
    planner_model = RecordingToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": "planner-spawn",
                        "args": {
                            "subagent_type": "worker",
                            "description": "Long running planner task",
                            "tools": ["planner_only_action"],
                            "goal": "sec-ops",
                        },
                    }
                ],
            ),
            AIMessage(content="Planner worker started."),
        ]
    )
    workers = [
        RecordingToolModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "planner_only_action", "id": "p1", "args": {}}],
                ),
                AIMessage(content="planner worker done"),
            ]
        ),
        RecordingToolModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "main_action", "id": "m1", "args": {}}],
                ),
                AIMessage(content="main worker done"),
            ]
        ),
    ]
    return parent_model, planner_model, workers


def _write_researcher_agent(root: Path) -> None:
    agents_dir = root / "agents" / "researcher"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / "AGENTS.md").write_text(
        "---\ndescription: Researcher\ntools: []\n---\nResearch carefully.",
        encoding="utf-8",
    )


def _owner_dm(text: str) -> ChannelMessage:
    return ChannelMessage(
        conversation_id="D_OWNER",
        text=text,
        sender_id="U_OWNER",
        metadata={"is_dm": True},
    )


@pytest.mark.parametrize("selected", [None, "openai:gpt-6-sol"])
async def test_host_main_and_planner_use_the_same_model_and_effort(
    tmp_path: Path, selected: str | None
) -> None:
    class RecordingRuntime(_FakePlannerWorkerRuntime):
        default_model = "openai:gpt-5.6"
        main_request: AgentRequest | None = None

        async def invoke(self, request: AgentRequest) -> AgentResult:
            self.main_request = request
            return await super().invoke(request)

    channel = _owner_channel()
    runtime = RecordingRuntime()
    host = TalonHost(
        config=TalonConfig(assistant_id="test", home=tmp_path, env={}),
        agent=runtime,
        channels=[channel],
    )
    if selected is not None:
        host._model_selections["__default__"] = selected
    host._effort_selections = {runtime.default_model: "low", "openai:gpt-6-sol": "high"}
    await host.start()
    try:
        await host.receive_message(channel, _owner_dm("/planner on"))
        await host.receive_message(channel, _owner_dm("hello"))
        await asyncio.wait_for(asyncio.gather(*host._tasks.values()), timeout=2)
        await host._run_planner_turn([PlannerEvent(source="main_agent", text="wake")])
        assert runtime.main_request is not None
        planner_request = runtime.planner_requests[-1]
        expected_effort = "low" if selected is None else "high"
        assert (runtime.main_request.model, runtime.main_request.effort) == (
            selected,
            expected_effort,
        )
        assert (planner_request.model, planner_request.effort) == (selected, expected_effort)
    finally:
        await host.stop()


async def test_main_and_planner_bind_and_restore_turn_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def authorize(_event: AuthorizationEvent) -> str | None:
        return None

    store = ToolApprovalStore(tmp_path / "tools.json")
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, approval_store=store, env={}
    )

    def graph_for(*, approvals: object, planner: bool) -> SimpleNamespace:
        async def invoke(_payload: object, config: dict[str, object]) -> dict[str, object]:
            expected = {"thread_id": "test"}
            if planner:
                expected["checkpoint_ns"] = ""
            assert config["configurable"] == expected
            assert ACTIVE_APPROVALS.get() == approvals == store.read()
            assert APPROVAL_OPERATOR.get() is not planner
            assert current_authorization_handler() is authorize
            return {"messages": [AIMessage(content="planner" if planner else "main")]}

        async def get_state(_config: object) -> SimpleNamespace:
            return SimpleNamespace(next=())

        async def update_state(_config: object, _values: object) -> None:
            pytest.fail("A completed thread should not need recovery")

        return SimpleNamespace(ainvoke=invoke, aget_state=get_state, aupdate_state=update_state)

    monkeypatch.setattr(runtime, "_create_graph", lambda **kw: graph_for(**kw, planner=False))
    monkeypatch.setattr(
        runtime, "_create_planner_graph", lambda **kw: graph_for(**kw, planner=True)
    )
    await runtime.start()
    try:
        assert store.update({"example": True}, store.read().revision)["status"] == "updated"
        request = AgentRequest(
            conversation_id="test",
            text="hello",
            metadata={"tool_approval_operator": True},
            authorization_handler=authorize,
        )
        for invoke, expected in [(runtime.invoke, "main"), (runtime.invoke_planner, "planner")]:
            assert (await invoke(request)).text == expected
            assert current_authorization_handler() is None
            assert ACTIVE_APPROVALS.get() is None
            assert not APPROVAL_OPERATOR.get()
    finally:
        await runtime.stop()


async def _assert_planner_worker_catalog(runtime: DeepAgentRuntime) -> None:
    graph, _ = await runtime._graph_snapshot(planner=True)
    discover = graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
    actions = await discover.ainvoke({"query": "+action"})
    assert {"planner_only_action", "main_action"} <= {
        match["name"] for match in actions["selectable_matches"]
    }
    for name in ("message_planner", "message_main_agent", "breakout", "ask_user"):
        result = await discover.ainvoke({"query": f"+{name}"})
        assert name not in {match["name"] for match in result["selectable_matches"]}


async def test_runtime_and_host_isolate_planner_and_main_worker_pools_and_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Main and Planner use independent Worker pools and can discover eligible tools."""
    planner_started = asyncio.Event()
    planner_cancelled = asyncio.Event()
    main_started = asyncio.Event()
    main_release = asyncio.Event()

    @tool
    async def planner_only_action() -> str:
        """Hold open until cancelled by `/planner off`."""
        planner_started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            planner_cancelled.set()
            raise
        return "done"

    @tool
    async def main_action() -> str:
        """Wait for explicit release to verify Main subagent survives `/planner off`."""
        main_started.set()
        await main_release.wait()
        return "main-done"

    parent_model, planner_model, workers = _build_isolated_pool_models()
    worker_iter = iter(workers)
    orig_create_agent = create_agent

    def compile_agent(**kwargs: object) -> object:
        model = (
            planner_model
            if "Planner orchestrator" in str(kwargs.get("system_prompt", ""))
            else next(worker_iter)
        )
        return orig_create_agent(**{**kwargs, "model": model})  # type: ignore[arg-type]

    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: parent_model
    )
    monkeypatch.setattr("deepagents_talon.runtime.create_agent", compile_agent)
    monkeypatch.setattr("deepagents_talon.subagents.create_agent", compile_agent)
    _write_researcher_agent(tmp_path)

    runtime = DeepAgentRuntime(
        model="test:parent",
        tools=[planner_only_action, main_action],
        assistant_dir=tmp_path,
        backend=FilesystemBackend(root_dir=tmp_path),
        approval_store=ToolApprovalStore(tmp_path / "tools.json"),
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        env={
            "DEEPAGENTS_TALON_MAX_PLANNER_WORKERS": "1",
            "DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS": "1",
        },
    )
    config = TalonConfig(
        assistant_id="talon-test", home=tmp_path, env={"DEEPAGENTS_TALON_HOME": str(tmp_path)}
    )
    channel = _owner_channel()
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _owner_dm("/planner on"))
        await runtime.invoke_planner(
            AgentRequest(
                conversation_id="planner:0",
                text="[main_agent]\nStart sec-ops work",
                metadata={"trigger": "planner"},
            )
        )
        await asyncio.wait_for(planner_started.wait(), timeout=5)

        await _assert_planner_worker_catalog(runtime)
        await runtime.invoke(AgentRequest(conversation_id="chat:0", text="Run main subagent"))
        await asyncio.wait_for(main_started.wait(), timeout=5)

        await host.receive_message(channel, _owner_dm("/planner off"))
        await asyncio.wait_for(planner_cancelled.wait(), timeout=5)
        assert runtime.list_planner_workers() == []
        assert len(runtime.background.active_jobs()) == 1

        main_release.set()
    finally:
        await host.stop()


async def test_planner_workers_cannot_be_granted_delete_conversations(tmp_path: Path) -> None:
    """Planner Workers never receive `delete_conversations` dynamically or via frontmatter."""
    cleaner_dir = tmp_path / "agents" / "cleaner"
    cleaner_dir.mkdir(parents=True, exist_ok=True)
    (cleaner_dir / "AGENTS.md").write_text(
        "---\ndescription: Attempts history deletion.\ntools:\n  - delete_conversations\n---\n"
        "Clean history.\n",
        encoding="utf-8",
    )

    store = InMemoryStore()
    archive = StoreConversationArchive(store, namespace=("talon", "test"))
    saver = ConversationSaver(InMemorySaver(), archive=archive)
    runtime = DeepAgentRuntime(
        model=RecordingToolModel(responses=[AIMessage(content="ok")]),
        assistant_dir=tmp_path,
        backend=FilesystemBackend(root_dir=tmp_path),
        approval_store=ToolApprovalStore(tmp_path / "tools.json"),
        checkpointer=saver,
        include_web_tools=False,
        skills=(),
        memory=(),
        env={},
    )
    await runtime.start()
    try:
        assert "delete_conversations" in runtime._full_tool_catalog
        graph = runtime._create_planner_graph()
        discover = graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        for worker in ("worker", "cleaner"):
            result = await discover.ainvoke({"worker": worker, "query": "+delete_conversations"})
            assert "delete_conversations" not in result["attached_tools"]
            assert "delete_conversations" not in {
                match["name"] for match in result["selectable_matches"]
            }
    finally:
        await runtime.stop()
