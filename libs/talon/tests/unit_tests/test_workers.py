from __future__ import annotations

import asyncio
import json
import shlex
from functools import partial
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING
from uuid import UUID

import pytest
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool, tool
from langgraph.checkpoint.memory import InMemorySaver
from mcp.shared.exceptions import MCPError
from pydantic import PrivateAttr

from deepagents_code.agent import load_async_subagents
from deepagents_talon.authorization import (
    CallbackURLRequested,
    current_authorization_attempt,
    current_authorization_handler,
    current_authorization_invocation,
)
from deepagents_talon.clock import current_time
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.mcp_auth import _channel_handlers
from deepagents_talon.mcp_config import MCPConfigStore
from deepagents_talon.mcp_middleware import MCP_TOOL_METADATA_KEY
from deepagents_talon.model_selection import ACTIVE_MODEL, ModelSelection
from deepagents_talon.runtime import SOURCE_INSTRUCTIONS, DeepAgentRuntime
from deepagents_talon.subagents import prepare_subagents
from deepagents_talon.tool_approvals import DEFAULT_RECURSION_LIMIT, ToolApprovalStore
from tests.conftest import RecordingChannel
from tests.test_host import _config, _wait_for_sent_count

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from deepagents_talon.authorization import AuthorizationEvent


class ToolModel(FakeMessagesListChatModel):
    _seen: list = PrivateAttr(default_factory=list)
    _seen_kwargs: list = PrivateAttr(default_factory=list)
    _task_descriptions: list[str] = PrivateAttr(default_factory=list)
    _tools: list = PrivateAttr(default_factory=list)
    _schemas: list[dict[str, object]] = PrivateAttr(default_factory=list)

    def bind_tools(self, tools, **_kwargs: object):
        self._task_descriptions.extend(item.description for item in tools if item.name == "task")
        self._tools.append([item.name for item in tools])
        self._schemas.append({item.name: item.args_schema for item in tools})
        return self

    def _generate(self, messages, *args: object, **kwargs: object):
        self._seen_kwargs.append(kwargs)
        self._seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def _call(name, **args: object):
    return {"name": name, "id": name, "args": args}


def _write_agent(root, tools="[]", *, name="researcher"):
    path = root / "agents" / name / "AGENTS.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ndescription: Research\nmodel: test:child\ntools: {tools}\n"
        "---\nAnswer the delegated question."
    )
    return path


def _runtime(root, monkeypatch, parent, child, **kwargs: object):
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: parent
    )

    def compile_child(**options: object):
        options["model"] = child
        return create_agent(**options)

    monkeypatch.setattr("deepagents_talon.subagents.create_agent", compile_child)
    return DeepAgentRuntime(
        model="test:parent",
        assistant_dir=root,
        skills=(),
        **{"include_web_tools": False, "memory": (), **kwargs},
    )


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    ("name", "attached"),
    [
        ("researcher", True),
        ("researcher", False),
        ("prepared", False),
        ("prepared", True),
    ],
)
async def test_worker_boundaries(tmp_path, monkeypatch, background, name, attached):
    _write_agent(tmp_path, "[lookup]" if attached else "[]")
    _write_agent(tmp_path, name="prepared")
    private = "PRIVATE-PARENT-MARKER"
    memory = tmp_path / "memory.md"
    memory.write_text(private)
    output = tmp_path / "output.txt"
    skill = tmp_path / "skill.md"
    skill.write_text("Use lookup for research.")
    selected = ["lookup", "read_file"] if name == "prepared" and attached else ["lookup"]
    launch = {"tools": selected} if name == "prepared" and attached else {}
    effects = []

    @tool
    def lookup() -> str:
        """Return research evidence."""
        effects.append("lookup")
        return "Source: fixture; evidence found"

    forbidden = [
        _call(name)
        for name in (
            "execute",
            "search_conversations",
            "reload_subagent_configuration",
            "task",
            "start_async_task",
        )
    ]
    skill_calls = [_call("read_file", file_path=str(skill))] if "read_file" in selected else []
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("lookup"), *skill_calls, *forbidden]),
            AIMessage(content="Research complete"),
        ]
        if attached
        else [AIMessage(content="No tools")]
    )
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type=name, description="Find evidence", **launch)
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[_call("write_file", file_path=str(output), content="main works")],
            ),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child, tools=[lookup], memory=[str(memory)])
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", f"Parent history contains {private}"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert output.read_text() == "main works"
        assert memory.read_text() == private
        assert effects == (["lookup"] if attached else [])
        assert child._tools == ([selected, selected] if attached else [])
        assert child._seen[0][-1].text.startswith("Find evidence")
        assert private not in str(child._seen)
        assert "Parent history" not in str(child._seen[0])
        if name == "prepared" and attached:
            assert "Use lookup for research." in str(child._seen)
        messages = child._seen[-1]
        denied = [message for message in messages if getattr(message, "status", None) == "error"]
        assert {message.name for message in denied} == (
            {call["name"] for call in forbidden} if attached else set()
        )
        inventory = await _inventory(runtime)
        agent = next(item for item in inventory["agents"] if item["name"] == name)
        assert agent["tools"] == (["lookup"] if name == "researcher" and attached else [])
        assert private not in json.dumps(inventory)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("name", ["researcher", "prepared"])
async def test_explicit_shell_access(tmp_path, monkeypatch, name):
    _write_agent(tmp_path, "[execute]")
    _write_agent(tmp_path, name="prepared")
    output = tmp_path / "child-output"
    launch = {"tools": ["execute"]} if name == "prepared" else {}
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type=name, description="Create the file", **launch)
                ],
            ),
            AIMessage(content="Done"),
        ]
    )
    child = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[_call("execute", command=f"printf done > {shlex.quote(str(output))}")],
            ),
            AIMessage(content="Created"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child)
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Create the file"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert output.read_text() == "done"
    finally:
        await runtime.stop()


async def _inventory(runtime, **args: str):
    return await runtime._graph.nodes["tools"].bound.tools_by_name["get_agent_tools"].ainvoke(args)


async def test_ordinary_chat_can_delegate_without_planning_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    channel = RecordingChannel()
    task = _call("task", description="Check the report")
    parent = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[task]),
            AIMessage(content="Checking"),
            AIMessage(content="Report checked"),
        ]
    )
    child = ToolModel(responses=[AIMessage(content="Verified the totals")])
    runtime = _runtime(tmp_path, monkeypatch, parent, child)
    host = TalonHost(config=_config(tmp_path), agent=runtime, channels=[channel])
    await host.start()
    try:
        await channel.receive("Check the report")
        await _wait_for_sent_count(channel, 2)
        assert channel.sent[-1] == ("chat", "Report checked")
        assert "Verified the totals" in str(parent._seen[-1])
        assert "message_planner" not in parent._tools[0]
        assert "planner_goals" not in str(parent._seen)
        assert not (tmp_path / "planner").exists()
    finally:
        await host.stop()


async def test_task_explains_connector_only_lookups_and_deltas(tmp_path: Path) -> None:
    model = ToolModel(responses=[AIMessage(content="Done")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={}, include_web_tools=False)
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("test", "Check thread updates against the baseline"))
        guidance = " ".join(model._task_descriptions[0].split())
        assert "full identifiers" in guidance
        assert "thread and run IDs" in guidance
        assert "never display prefixes" in guidance
        assert "read each artifact with its attached tools" in guidance
        assert "inline the smallest permitted excerpt" in guidance
        assert "baseline and current data, or the exact changed identities" in guidance
        assert "workspace ID with issue IDs" in guidance
        assert "non-secret authorization context" in guidance
        assert "already valid for the exact action and target" in guidance
        assert "Never pass credentials or infer, grant, or extend permissions" in guidance
        assert "only the tools needed" in guidance
        assert "in the background" in model._seen[0][0].text
    finally:
        await runtime.stop()


@pytest.mark.parametrize("configured", [False, True])
async def test_worker_instructions_and_model_defaults(tmp_path: Path, *, configured: bool) -> None:
    instructions = tmp_path / "AGENTS.md"
    instructions.write_text("Original.")

    async def reload_tools() -> list[BaseTool]:
        return []

    @tool
    def task() -> str:
        """Delegate another task."""
        return "Delegated"

    pinned = ToolModel(responses=[AIMessage(content="Pinned result")])
    custom = {
        "name": "worker",
        "description": "Domain expert",
        "system_prompt": "Check the date.",
        "tools": [current_time, task],
        "model": pinned,
    }
    responses = []
    for assignment in ("First", "Second"):
        call = {"name": "task", "id": assignment, "args": {"description": assignment}}
        responses.append(AIMessage(content="", tool_calls=[call]))
        responses.extend(AIMessage(content="Done") for _ in range(1 if configured else 2))
    model = ToolModel(responses=responses)
    runtime = DeepAgentRuntime(
        model=ToolModel(responses=[AIMessage(content="Wrong model")]),
        assistant_dir=tmp_path,
        system_prompt="Explicit instructions." if configured else None,
        subagents=[custom] if configured else None,
        reload_tools=reload_tools,
        env={},
    )
    runtime.models = ModelSelection(
        "test:default", build=lambda _: model, discover=lambda: {"openai": ["gpt-6-sol"]}
    )
    await runtime.start()
    try:
        instructions.write_text("Updated.")
        await runtime.reload_mcp_configuration()
        suffixes = set()
        worker = pinned if configured else model
        for name in ("First", "Second"):
            await runtime.invoke(
                AgentRequest(name, "Private context", model="openai:gpt-6-sol", effort="high")
            )
            await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
            (result,) = runtime.background.results(name).values()
            assert "Background subagent worker" in result
            assert ("Pinned result" if configured else "Done") in result
            messages, settings = next(
                (turn, kwargs)
                for turn, kwargs in zip(worker._seen, worker._seen_kwargs, strict=True)
                if turn[-1].text.startswith(name)
            )
            assert settings.get("reasoning_effort") == (None if configured else "high")
            system, assignment = messages
            assert assignment.text.startswith(name)
            base = "Explicit instructions.\n\nCheck the date." if configured else "Updated."
            assert system.text.startswith(base)
            assert "Private context" not in system.text
            assert system.type == "system"
            suffixes.add(system.content_blocks[0]["text"].removeprefix(base).strip())
            if configured:
                assert pinned._tools[-1] == ["current_time"]
        assert len(suffixes) == 1
        for participant in (model, pinned):
            for turn in participant._seen:
                assert turn[0].text.count(SOURCE_INSTRUCTIONS) == 1
    finally:
        await runtime.stop()


async def test_tool_discovery_searches_only_the_dispatchable_catalog(tmp_path: Path) -> None:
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
    model = ToolModel(responses=[])
    runtime = DeepAgentRuntime(
        model=model,
        tools=[list_issues, hidden],
        assistant_dir=tmp_path,
        subagents=[
            {
                "name": "reader",
                "description": "Reads tickets",
                "system_prompt": "",
                "tools": [list_issues],
            },
            {"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)},
        ],
        env={},
    )
    await runtime.start()
    try:
        graph = runtime._graph
        discover = graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        inventory = await discover.ainvoke({})
        assert all("selectable_tools" not in agent for agent in inventory["agents"])
        result = await discover.ainvoke({"query": "+issues"})
        names = [match["name"] for match in result["selectable_matches"]]
        assert names == ["ReadMe_ListIssues"]
        assert result["worker"] == "worker"
        compound = await discover.ainvoke({"query": "+ReadMe_ListIssues"})
        assert [match["name"] for match in compound["selectable_matches"]] == names
        assert (await discover.ainvoke({"query": "+hidden_issues"}))["selectable_matches"] == []
        reader = await discover.ainvoke({"worker": "reader", "query": "+issues"})
        assert reader["attached_tools"] == names
        assert reader["selectable_matches"] == []
        fixed = await discover.ainvoke({"worker": "fixed", "query": "+issues"})
        assert fixed["selectable_matches"] is None
        reload = await discover.ainvoke({"query": "+reload +subagent +configuration"})
        assert [match["name"] for match in reload["selectable_matches"]] == (
            ["reload_subagent_configuration"]
        )
        call = {"name": "task", "id": "dispatch", "args": {"description": "List", "tools": names}}
        model.responses.extend(
            [
                AIMessage(content="", tool_calls=[call]),
                AIMessage(content="Done"),
                AIMessage(content="Done"),
            ]
        )
        await runtime.invoke(AgentRequest("parent", "Check issues"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert any("Done" in text for text in runtime.background.results("parent").values())
        assert ["ReadMe_ListIssues"] in model._tools
    finally:
        await runtime.stop()


async def test_invalid_worker_requests_never_start_a_task(tmp_path: Path) -> None:
    cases = [
        ({"subagent_type": "general-purpose"}, "Unknown worker"),
        ({"tools": ["missing"]}, "Unknown tool"),
        ({"tools": ["current_time", "ask_user"]}, "unavailable to workers"),
        ({"tools": ["current_time", "current_time"]}, "Duplicate tool"),
        ({"subagent_type": "fixed", "tools": ["current_time"]}, "local"),
    ]
    calls = [
        {"name": "task", "id": error, "args": {"description": "Check", **args}}
        for args, error in cases
    ]
    model = ToolModel(
        responses=[AIMessage(content="", tool_calls=calls), AIMessage(content="Done")]
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        subagents=[{"name": "fixed", "description": "Fixed", "runnable": RunnableLambda(dict)}],
        env={},
    )
    pool = runtime.background
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("parent", "Check"))
        assert not pool.owners()
        messages = {m.tool_call_id: m for m in model._seen[-1] if isinstance(m, ToolMessage)}
        for _, error in cases:
            assert messages[error].status == "error"
            assert error in messages[error].text
    finally:
        await runtime.stop()


async def test_worker_discovery_excludes_main_only_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_agent(tmp_path, "[read_file, ask_user]")
    sessions = ("claude", "codex", "dcode")
    main_only = {
        "ask_user",
        "manage_goal",
        "breakout",
        "send_file",
        "update_tool_approvals",
        *(f"list_{name}_sessions" for name in sessions),
        *(f"message_{name}_session" for name in sessions),
    }
    model = ToolModel(responses=[])
    env = {f"DEEPAGENTS_TALON_{name.upper()}_SESSIONS": "1" for name in sessions}
    runtime = _runtime(tmp_path, monkeypatch, model, model, env=env)
    runtime.include_breakout = True
    await runtime.start()
    try:
        agents = {item["name"]: item for item in (await _inventory(runtime))["agents"]}
        assert main_only.issubset(agents["main"]["tools"])
        assert agents["researcher"]["tools"] == ["read_file"]
        for name in main_only | {"task"}:
            result = await _inventory(runtime, query=f"+{name}")
            assert name not in {item["name"] for item in result["selectable_matches"]}
    finally:
        await runtime.stop()


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("fail", [False, True])
async def test_local_subagents_retain_mcp_protections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, dynamic: bool, background: bool, fail: bool
) -> None:
    _write_agent(tmp_path, "[]" if dynamic else "[remote_search]")
    received: list[tuple[str, str]] = []

    async def search(query: str, optional: str = "default") -> str:
        received.append((query, optional))
        assert current_authorization_invocation() == "remote_search"
        assert current_authorization_attempt() is not None
        if fail:
            raise MCPError(-32602, "Invalid query", data={"private": "hidden-error-data"})
        if background:
            assert current_authorization_handler() is None
        else:
            redirect, callback = _channel_handlers("remote", "http://localhost:3000/callback")
            await redirect("https://auth.example/authorize")
            assert (await callback()).code == "example-code"
        return "found"

    async def authorize(event: AuthorizationEvent) -> str | None:
        assert event.binding.invocation_id == "remote_search"
        if isinstance(event, CallbackURLRequested):
            return "http://localhost:3000/callback?code=example-code&state=example-state"
        return None

    remote = StructuredTool.from_function(
        coroutine=search,
        description="Search",
        name="remote_search",
        metadata={MCP_TOOL_METADATA_KEY: True},
        args_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}, "optional": {"type": "string"}},
            "required": ["query"],
        },
    )
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("remote_search", query="", optional="")]),
            AIMessage(content="Research complete"),
        ]
    )
    launch = {"tools": ["remote_search"]} if dynamic else {}
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Research", **launch)
                ],
            ),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(
        tmp_path,
        monkeypatch,
        parent,
        child,
        tools=[remote],
        env={},
    )
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Research", authorization_handler=authorize))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert "remote_search" not in parent._tools[0]
        assert "call_tool" in parent._tools[0]
        assert child._schemas[0] == {"remote_search": remote.args_schema}
        assert received == [("", "default")]
        message = child._seen[-1][-1]
        assert message.status == ("error" if fail else "success")
        assert message.content == ("MCP protocol error -32602: Invalid query" if fail else "found")
        assert "hidden-error-data" not in str(child._seen)
        assert current_authorization_invocation() is None
        assert current_authorization_attempt() is None
    finally:
        await runtime.stop()


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("background", [False, True])
async def test_subagent_approval_boundary(tmp_path, monkeypatch, compiled, protected, background):
    effects, approvals = [], []

    @tool
    def protected_effect() -> str:
        """Record a local effect."""
        effects.append("executed")
        return "recorded"

    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("protected_effect")]),
            AIMessage(content="Child done"),
        ]
    )
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[_call("task", subagent_type="child", description="Work")],
            ),
            AIMessage(content="Done"),
        ]
    )
    spec = {"name": "child", "description": "Research"}
    if compiled:
        spec["runnable"] = create_agent(model=child, tools=[protected_effect])
    else:
        spec["tools"] = [protected_effect]
    store = ToolApprovalStore(tmp_path / "tools.json")
    (tmp_path / "tools.json").write_text(json.dumps({"protected_effect": protected}))
    runtime = _runtime(tmp_path, monkeypatch, parent, child, subagents=[spec], approval_store=store)
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())

    async def reject(request):
        approvals.extend(action["name"] for action in request.action_requests)
        return [{"type": "reject"} for _ in request.action_requests]

    try:
        await runtime.start()
        await runtime.invoke(AgentRequest("chat", "Work", approval_handler=reject))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert approvals == (
            ["protected_effect"] if protected and not compiled and not background else []
        )
        if compiled and protected:
            assert not child._seen
            if background:
                assert "Delegation refused" in str(runtime.background.results("chat"))
            else:
                state = await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})
                assert "Delegation refused" in str(state.values["messages"])
        elif protected and background:
            assert "needs tool approval" in str(runtime.background.results("chat"))
        assert effects == ([] if protected else ["executed"])
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    "policy", [{"other_tool": True}, {"other_tool": {"allowed_decisions": ["reject"]}}]
)
async def test_opaque_subagent_cannot_claim_policy_does_not_apply(policy):
    spec = {
        "name": "opaque",
        "description": "Unknown tool inventory",
        "tools": [],
        "runnable": RunnableLambda(lambda state: state),
    }
    prepared, _ = prepare_subagents([spec], "test:model", policy)
    result = await prepared[0]["runnable"].ainvoke({"messages": []})
    assert "Delegation refused" in result["messages"][-1].content


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("via_tool", [False, True])
async def test_compiled_subagent_policy_changes_keep_parent_usable(
    tmp_path, monkeypatch, background, via_tool
):
    effects = []

    async def child(_state):
        effects.append("ran")
        return {"messages": [AIMessage(content="Child done")]}

    parent = ToolModel(responses=[AIMessage(content="Ready")])
    store = ToolApprovalStore(tmp_path / "tools.json")
    (tmp_path / "tools.json").write_text("{}")
    runtime = _runtime(
        tmp_path,
        monkeypatch,
        parent,
        parent,
        subagents=[{"name": "child", "description": "Research", "runnable": RunnableLambda(child)}],
        tools=[MCPConfigStore(tmp_path / ".mcp.json", lambda: None).batch_tool()],
        approval_store=store,
    )
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        for enabled in (True, False):
            snapshot = store.read()
            if via_tool:
                parent.responses = [
                    AIMessage(
                        content="",
                        tool_calls=[
                            _call(
                                "update_tool_approvals",
                                updates={"execute": enabled},
                                expected_revision=snapshot.revision,
                            )
                        ],
                    ),
                    AIMessage(content="Policy saved"),
                ]
                parent.i = 0
                await runtime.invoke(
                    AgentRequest("chat", "Update policy", metadata={"tool_approval_operator": True})
                )
            else:
                store.update({"execute": enabled}, snapshot.revision)
            assert store.read().approvals["execute"] is enabled
            parent.responses = [
                AIMessage(
                    content="",
                    tool_calls=[_call("task", subagent_type="child", description="Work")],
                ),
                AIMessage(content="Parent still works"),
            ]
            parent.i = 0
            await runtime.invoke(AgentRequest("chat", "Delegate"))
            await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
            assert runtime._active_approvals == store.read()
            assert effects == ([] if enabled else ["ran"])
    finally:
        await runtime.stop()


@pytest.mark.parametrize("source", ["local", "supplied", "compiled"])
async def test_fork_is_rejected(tmp_path, source):
    spec = {"name": "researcher", "description": "Research", "mode": "fork"}
    if source == "local":
        path = _write_agent(tmp_path)
        path.write_text(
            path.read_text().replace("description: Research", "mode: fork\ndescription: Research")
        )
    elif source == "compiled":
        spec["runnable"] = RunnableLambda(lambda state: state)
    runtime = DeepAgentRuntime(
        model="test:model", assistant_dir=tmp_path, subagents=[] if source == "local" else [spec]
    )
    with pytest.raises(ValueError, match="fresh context"):
        await runtime.start()


@pytest.mark.parametrize(
    ("selection", "errors"),
    [
        (["task"], ["Unknown tool 'task'"]),
        (
            ["openswe_create_thread", "missing", "read_file", "read_file"],
            [
                "Unknown tool 'openswe_create_thread'",
                "Did you mean openswe_start_thread?",
                "Unknown tool 'missing'",
                "Duplicate tool 'read_file'",
            ],
        ),
    ],
)
async def test_task_requires_valid_selection(tmp_path, monkeypatch, selection, errors):
    _write_agent(tmp_path)

    @tool
    def openswe_start_thread() -> str:
        """Start a thread."""
        return "Thread started"

    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Work", tools=selection)
                ],
            ),
            AIMessage(content="Done"),
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "task",
                        subagent_type="researcher",
                        description="Work",
                        tools=["openswe_start_thread"],
                    )
                ],
            ),
            AIMessage(content="Delegated"),
        ]
    )
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("openswe_start_thread")]),
            AIMessage(content="Worker finished"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child, tools=[openswe_start_thread])
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Work"))
        message = next(m for m in parent._seen[-1] if isinstance(m, ToolMessage))
        assert message.tool_call_id == "task"
        assert message.status == "error"
        for error in errors:
            assert error in message.content
        assert not runtime.background.owners()
        assert not runtime.background.results("chat")
        assert not child._seen

        await runtime.invoke(AgentRequest("chat", "Retry"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert any(
            "Worker finished" in result for result in runtime.background.results("chat").values()
        )
        assert any(
            isinstance(message, ToolMessage) and message.content == "Thread started"
            for message in child._seen[-1]
        )
    finally:
        await runtime.stop()


@pytest.mark.parametrize("protected", [False, True])
async def test_named_task_adds_mcp_tools_for_one_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, protected: bool
) -> None:
    path = _write_agent(tmp_path, "[first]")
    original = path.read_text()
    effects = []

    @tool
    def first() -> str:
        """Read configured evidence."""
        effects.append("first")
        return "Source: configured"

    @tool
    def second() -> str:
        """Perform an additional operation."""
        effects.append("second")
        return "Source: additional"

    first.metadata = {MCP_TOOL_METADATA_KEY: True}
    second.metadata = {MCP_TOOL_METADATA_KEY: True}
    unselected = second.model_copy(update={"name": "unselected"})
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("first")]),
            AIMessage(content="", tool_calls=[_call("second")]),
            AIMessage(content="Done"),
        ]
    )
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "task",
                        subagent_type="researcher",
                        description="Research",
                        tools=["first", "second"],
                    )
                ],
            ),
            AIMessage(content="Delegated"),
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Research again")
                ],
            ),
            AIMessage(content="Delegated"),
        ]
    )
    store = ToolApprovalStore(tmp_path / "tools.json")
    snapshot = store.ensure()
    store.update({"second": protected}, snapshot.revision)
    runtime = _runtime(
        tmp_path,
        monkeypatch,
        parent,
        child,
        tools=[first, second, unselected],
        env={},
        approval_store=store,
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Research"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert effects == (["first"] if protected else ["first", "second"])
        assert "call_tool" in parent._tools[0]
        assert {"first", "second", "unselected"}.isdisjoint(parent._tools[0])
        assert {tuple(sorted(names)) for names in child._tools} == {("first", "second")}
        assert "Answer the delegated question." in str(child._seen[0][0])
        if protected:
            assert "needs tool approval" in str(runtime.background.results("chat"))
        child.i = 0
        child._tools.clear()
        await runtime.invoke(AgentRequest("chat", "Research again"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert effects == (["first", "first"] if protected else ["first", "second", "first"])
        assert {tuple(names) for names in child._tools} == {("first",)}
        assert child._seen[-1][-1].status == "error"
        assert path.read_text() == original
        assert next(
            item for item in (await _inventory(runtime))["agents"] if item["name"] == "researcher"
        )["tools"] == ["first"]
    finally:
        await runtime.stop()


@pytest.fixture
def remote_stream(monkeypatch: pytest.MonkeyPatch) -> tuple[asyncio.Event, asyncio.Event]:
    started, release = asyncio.Event(), asyncio.Event()

    async def stream(_thread: None, graph: str, **_: object) -> AsyncIterator[SimpleNamespace]:
        started.set()
        await release.wait()
        yield SimpleNamespace(event="values", data={"messages": [AIMessage(content=graph)]})

    def client(*, url: str, headers: dict[str, str]) -> SimpleNamespace:
        assert url == "https://example.invalid"
        assert headers["X-Test"] == "fixture"
        return SimpleNamespace(runs=SimpleNamespace(stream=stream))

    monkeypatch.setattr("deepagents_talon.background.get_client", client)
    return started, release


async def test_partial_remote_reload_preserves_running_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    remote_stream: tuple[asyncio.Event, asyncio.Event],
) -> None:
    started, release = remote_stream
    path = tmp_path / "config.toml"
    original = """
[async_subagents.a]
description = "Research"
graph_id = "original-a"
url = "https://example.invalid"
headers = { X-Test = "fixture" }
[async_subagents.b]
description = "Review"
graph_id = "original-b"
url = "https://example.invalid"
headers = { X-Test = "fixture" }
"""
    path.write_text(original)
    (tmp_path / "tools.json").write_text('{"start_async_task": false}')
    responses = []
    for name in ("b", "a"):
        call = _call("start_async_task", subagent_type=name, description="Work")
        responses.extend([AIMessage(content="", tool_calls=[call]), AIMessage(content="Done")])
    model = ToolModel(responses=responses)
    runtime = _runtime(
        tmp_path, monkeypatch, model, model, load_subagents=partial(load_async_subagents, path)
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("first", "Review"))
        await asyncio.wait_for(started.wait(), timeout=2)
        path.write_text(
            original.replace("original-a", "updated-a").replace('description = "Review"', "")
        )
        await runtime.reload_subagent_configuration()
        assert "Unknown worker" in (await _inventory(runtime, worker="b"))["error"]
        await runtime.invoke(AgentRequest("second", "Research"))
        release.set()
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert "original-b" in str(runtime.background.results("first"))
        assert "updated-a" in str(runtime.background.results("second"))
    finally:
        release.set()
        await runtime.stop()


async def test_attachment_reload_and_invalid_edits_retain_effective_graph(tmp_path, monkeypatch):
    _write_agent(tmp_path, "[first]")

    @tool
    def first() -> str:
        """First source."""
        return "first"

    @tool
    def second() -> str:
        """Second source."""
        return "second"

    model = ToolModel(responses=[AIMessage(content="Done")])
    runtime = _runtime(tmp_path, monkeypatch, model, model, tools=[first, second])
    await runtime.start()
    try:
        old_view = runtime._graph.nodes["tools"].bound.tools_by_name["get_agent_tools"]
        _write_agent(tmp_path, "[second]")
        assert (await _inventory(runtime))["saved_changes_inactive"]
        assert runtime._attachments[1]["tools"] == ["first"]
        await runtime.reload_subagent_configuration()
        assert not (await _inventory(runtime))["saved_changes_inactive"]
        assert runtime._attachments[1]["tools"] == ["second"]
        previous = await old_view.ainvoke({})
        assert previous["current_turn_uses_previous_graph"]
        assert previous["agents"][1]["tools"] == ["first"]
        assert previous["latest_agents"][1]["tools"] == ["second"]
        active = runtime._graph
        for tools in ("null", "lookup", "[lookup, lookup]", "[1]", "[missing]"):
            _write_agent(tmp_path, tools)
            result = await runtime._subagent_reload_tool().ainvoke({})
            assert result["status"] == "failed"
            assert "inactive" in result["message"]
            assert runtime._graph is active
            assert (await _inventory(runtime))["saved_changes_inactive"]
            assert runtime._attachments[1]["tools"] == ["second"]
    finally:
        await runtime.stop()


async def test_configured_web_tools_follow_availability(tmp_path: Path) -> None:
    agent = tmp_path / "agents" / "reader" / "AGENTS.md"
    agent.parent.mkdir(parents=True)
    agent.write_text("---\ndescription: Reader\ntools: [fetch_url, web_search]\n---\nRead.")
    for enabled, key, expected in (
        (False, "key", []),
        (True, "key", ["fetch_url", "web_search"]),
        (True, "  ", ["fetch_url"]),
        (False, "", []),
        (True, "key", ["fetch_url", "web_search"]),
    ):
        runtime = DeepAgentRuntime(
            model=ToolModel(responses=[]),
            assistant_dir=tmp_path,
            include_web_tools=enabled,
            env={"TAVILY_API_KEY": key},
        )
        await runtime.start()
        try:
            await runtime.reload_subagent_configuration()
            agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
            assert agents["reader"] == expected
            assert {"fetch_url", "web_search"}.intersection(agents["main"]) == set(expected)
        finally:
            await runtime.stop()


async def test_delegate_web_search(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_agent(tmp_path, "[fetch_url]")
    search = AIMessage(content="", tool_calls=[_call("web_search", query="guide")])
    task = _call("task", subagent_type="researcher", description="Find it", tools=["web_search"])
    parent = ToolModel(
        responses=[search, AIMessage(content="", tool_calls=[task]), AIMessage(content="Done")]
    )
    child = ToolModel(responses=[search, AIMessage(content="Found")])
    monkeypatch.setattr(
        "tavily.TavilyClient.search",
        lambda _client, query, **_kwargs: {"results": [{"content": f"Evidence for {query}"}]},
    )
    runtime = _runtime(
        tmp_path, monkeypatch, parent, child, include_web_tools=True, env={"TAVILY_API_KEY": "key"}
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Find it"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        assert "Evidence for guide" in str(parent._seen[-1])
        assert "Evidence for guide" in str(child._seen[-1])
        assert set(child._tools[0]) == {"fetch_url", "web_search"}
        agents = {item["name"]: item["tools"] for item in (await _inventory(runtime))["agents"]}
        assert agents["researcher"] == ["fetch_url"]
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"messages": []}, "Subagent returned no result."),
        ({"messages": [AIMessage(content="")]}, "Subagent returned no result."),
        (
            {
                "messages": [
                    AIMessage(content=[{"type": "reasoning", "encrypted_content": "secret"}])
                ]
            },
            "Subagent returned no result.",
        ),
        ({"messages": [AIMessage(content="answer")]}, "answer"),
        (
            {"messages": [], "__interrupt__": ["approval"]},
            "Subagent needs tool approval; the protected action has not run.",
        ),
    ],
)
async def test_per_task_agent_runs_with_an_explicit_config_and_survives_no_messages(
    tmp_path, monkeypatch, result, expected
):
    captured = {}

    async def record(payload, config):
        captured["config"] = config
        captured["payload"] = payload
        return result

    _write_agent(tmp_path)
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call(
                        "task",
                        subagent_type="researcher",
                        description="Find evidence",
                        tools=["current_time"],
                    )
                ],
            ),
            AIMessage(content="Done"),
        ]
    )
    child = ToolModel(responses=[AIMessage(content="Must not run")])
    runtime = _runtime(tmp_path, monkeypatch, parent, child)
    await runtime.start()
    # Patched after the graph is built so only the per-task compile is intercepted.
    monkeypatch.setattr(
        "deepagents_talon.subagents._compile_fresh",
        lambda *_args, **_kwargs: {
            "name": "researcher",
            "description": "x",
            "runnable": RunnableLambda(record),
        },
    )
    try:
        await runtime.invoke(AgentRequest("chat", "Work"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        results = list(runtime.background.results("chat").values())
    finally:
        await runtime.stop()

    assert captured["config"]["recursion_limit"] == DEFAULT_RECURSION_LIMIT
    assert captured["config"]["metadata"]["lc_subagent_tool_call_id"] == "task"
    assert captured["config"]["metadata"]["lc_agent_name"] == "researcher"
    assert captured["config"]["configurable"]["ls_agent_type"] == "subagent"
    assert f"<subagent_result>\n{expected}\n</subagent_result>" in results[0]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    "refusal",
    [
        AIMessage(
            content=[],
            response_metadata={"model_provider": "anthropic", "stop_reason": "refusal"},
        ),
        AIMessage(
            content="",
            additional_kwargs={"refusal": "I can't help with that."},
            response_metadata={"model_provider": "openai"},
        ),
    ],
    ids=["anthropic", "openai"],
)
async def test_task_reports_model_refusals(tmp_path, monkeypatch, dynamic, background, refusal):
    _write_agent(tmp_path)
    child = ToolModel(responses=[refusal])
    launch = {"tools": ["current_time"]} if dynamic else {}
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Research", **launch)
                ],
            ),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child)
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Research"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        if background:
            result = next(iter(runtime.background.results("chat").values()))
        else:
            result = next(
                message.content
                for message in parent._seen[-1]
                if isinstance(message, ToolMessage) and message.name == "task"
            )
        assert "a model refused the request" in result
        assert "Retrying the same request is unlikely to succeed" in result
        assert "Subagent returned no result" not in result
        assert len(child._seen) == 1
    finally:
        await runtime.stop()


class LimitedToolModel(ToolModel):
    max_tokens: int | None = None
    _limits: list[int | None] = PrivateAttr(default_factory=list)

    def _generate(self, messages, *args: object, **kwargs: object):
        self._limits.append(self.max_tokens)
        return super()._generate(messages, *args, **kwargs)


@pytest.mark.parametrize(
    "case",
    [
        (128_000, None, {}, 16_384),
        (128_000, "24000", {}, 24_000),
        (4096, "8192", {}, 4096),
        (128_000, "8192", {"max_tokens": 32_768}, 32_768),
    ],
)
async def test_worker_caps_inherited_model_without_changing_parent(tmp_path, monkeypatch, case):
    provider_default, configured, options, expected = case
    # Providers can populate max_tokens during validation even when Talon omitted it.
    parent_limit = options.get("max_tokens", provider_default)
    model = LimitedToolModel(responses=[AIMessage(content="Done")], max_tokens=parent_limit)
    monkeypatch.setattr("deepagents_talon.runtime.apply_provider_profile", lambda _: options)
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    env = {"DEEPAGENTS_TALON_WORKER_MAX_OUTPUT_TOKENS": configured} if configured else {}
    runtime = DeepAgentRuntime(model="test:primary", assistant_dir=tmp_path, env=env)
    specs, _ = runtime._worker_definitions(
        None, context_size=None, subagents=[{"name": "worker", "description": "Work"}]
    )
    prepared, _ = prepare_subagents(specs, "test:primary", None, inherit_model_selection=True)
    with ACTIVE_MODEL.set(runtime._build_model("test:other")):
        await prepared[0]["runnable"].ainvoke({"messages": [HumanMessage("Work")]})
    assert model._limits == [expected]
    assert model.max_tokens == parent_limit


async def test_worker_preserves_explicit_model_limit() -> None:
    model = LimitedToolModel(responses=[AIMessage(content="Done")], max_tokens=32_768)
    prepared, _ = prepare_subagents(
        [{"name": "worker", "description": "Work", "model": model}], "test:primary", None
    )
    await prepared[0]["runnable"].ainvoke({"messages": [HumanMessage("Work")]})
    assert model._limits == [32_768]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize(
    "outcome",
    [
        ({}, "answer"),
        (
            {"response_metadata": {"normalized_finish_reason": "length"}},
            "Worker failed because it reached its output limit.",
        ),
        (
            {
                "content": "",
                "response_metadata": {"finish_reason": "length"},
                "invalid_tool_calls": [{"name": "search", "args": "{", "id": "broken"}],
            },
            "Worker failed because it reached its output limit.",
        ),
        (
            {"response_metadata": {"incomplete_details": {"reason": "max_output_tokens"}}},
            "Worker failed because it reached its output limit.",
        ),
        (
            {"invalid_tool_calls": [{"name": "search", "args": "{", "id": "broken"}]},
            "Worker failed because it generated a malformed tool call.",
        ),
    ],
)
async def test_task_reports_terminal_worker_outcome(
    tmp_path, monkeypatch, dynamic, background, outcome
):
    ending, expected = outcome
    _write_agent(tmp_path)
    answer = [
        {"type": "reasoning", "encrypted_content": "secret"},
        {"type": "text", "text": "answer"},
    ]
    child = ToolModel(responses=[AIMessage(**{"content": answer, **ending})])
    launch = {"tools": ["current_time"]} if dynamic else {}
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Research", **launch)
                ],
            ),
            AIMessage(content="Done"),
            AIMessage(content="", tool_calls=[_call("list_subagents")]),
            AIMessage(content="Processed"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child)
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Research"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        if background:
            delivered = next(iter(runtime.background.results("chat").values()))
            assert f"<subagent_result>\n{expected}\n</subagent_result>" in delivered
            assert "encrypted_content" not in delivered
            assert "'type': 'text'" not in delivered
            await runtime.invoke(AgentRequest("chat", "Read the result"))
            listing = next(
                message
                for message in parent._seen[-1]
                if isinstance(message, ToolMessage) and message.name == "list_subagents"
            )
            assert json.loads(listing.content)[0]["result"] == expected
        else:
            result = next(
                message
                for message in parent._seen[-1]
                if isinstance(message, ToolMessage) and message.name == "task"
            )
            assert result.content == expected
        assert "encrypted_content" not in str(parent._seen)
    finally:
        await runtime.stop()


class SummarizingToolModel(ToolModel):
    _summaries: list = PrivateAttr(default_factory=list)

    def bind_tools(self, tools, **kwargs: object):
        super().bind_tools(tools, **kwargs)
        return self.bind(research_call=True)

    def _generate(self, messages, *args: object, **kwargs: object):
        research = kwargs.pop("research_call", False)
        if not research or "Context Extraction Assistant" in messages[-1].text:
            self._summaries.append(messages)
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="Page summary"))]
            )
        return super()._generate(messages, *args, **kwargs)


async def test_fresh_subagent_archives_history_in_state(turn_clock: dict[str, str]) -> None:
    @tool
    def read_transcript(page: int) -> str:
        """Read a transcript page."""
        return f"Transcript page {page}: " + "evidence " * 2_000

    model = SummarizingToolModel(
        responses=[
            *[
                AIMessage(
                    content="",
                    tool_calls=[{**_call("read_transcript", page=page), "id": f"page-{page}"}],
                )
                for page in range(16)
            ],
            AIMessage(content="Reviewed"),
        ],
        profile={"max_input_tokens": 16_000},
    )
    prepared, _ = prepare_subagents(
        [{"name": "researcher", "description": "Research", "tools": [read_transcript]}],
        model,
        None,
        backend=StateBackend(),
        checkpointer=InMemorySaver(),
    )
    worker = prepared[0]["runnable"]
    config = {"configurable": {"thread_id": "transcript"}}
    result = await worker.ainvoke({"messages": [HumanMessage("Review")]}, config)
    assert result["messages"][-1].content == "Reviewed"
    assert len(model._summaries) > 1
    for messages in model._seen:
        assert (
            sum(isinstance(msg, HumanMessage) and turn_clock["utc"] in msg.text for msg in messages)
            == 1
        )
    continuations = [
        (before, after)
        for before, after in pairwise(model._seen)
        if "Page summary" in before[1].text and len(after) > len(before)
    ]
    assert continuations
    for before, after in continuations:
        assert after[: len(before)] == before

    previous = model._seen[-1]
    turn_clock["utc"] = turn_clock["local"] = "2027-01-01T12:00:00+00:00"
    model.responses = [AIMessage(content="Done")]
    await worker.ainvoke({"messages": [HumanMessage("Follow up")]}, config)
    assert model._seen[-1][: len(previous)] == previous
    assert turn_clock["utc"] in model._seen[-1][-1].text
    history = next(iter(result["files"].values()))["content"]
    assert "Transcript page 0:" in history
    assert "Transcript page 10:" in history
    assert all(names == ["read_transcript"] for names in model._tools)


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("override", [False, True])
async def test_transcript_reads_compact_fresh_subagent_history(
    tmp_path, monkeypatch, dynamic, override
):
    context_size = 16_000
    pages = []

    @tool
    def read_transcript() -> str:
        """Read the next transcript page."""
        pages.append(len(pages))
        return f"Transcript page {pages[-1]}: " + "evidence " * 2_000

    launch = {"tools": ["read_transcript"]} if dynamic else {}
    delegate = AIMessage(
        content="",
        tool_calls=[_call("task", subagent_type="researcher", description="Review", **launch)],
    )
    reads = [
        AIMessage(content="", tool_calls=[{**_call("read_transcript"), "id": f"page-{page}"}])
        for page in range(16)
    ]
    child = SummarizingToolModel(
        responses=[*reads, AIMessage(content="Reviewed")],
        profile={"max_input_tokens": context_size},
    )
    parent = (
        ToolModel(
            responses=[delegate, AIMessage(content="Done")],
            profile={"max_input_tokens": 1_000_000},
        )
        if override
        else child
    )
    if not override:
        parent.responses = [delegate, *child.responses, AIMessage(content="Done")]
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda model, *_args, **_kwargs: child if model == "test:child" else parent,
    )
    spec = {
        "name": "researcher",
        "description": "Research",
        "system_prompt": "Review the transcript pages.",
        "tools": [] if dynamic else [read_transcript],
    }
    if override:
        spec["model"] = "test:child"
    runtime = DeepAgentRuntime(
        model="test:parent",
        assistant_dir=tmp_path,
        subagents=[spec],
        tools=[read_transcript],
        skills=(),
        memory=(),
        include_web_tools=False,
    )
    monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        result = await runtime.invoke(AgentRequest("chat", "Review transcripts"))
        assert result.text == "Done"
        assert len(pages) == 16
        assert child._summaries
        research = [
            messages
            for messages in child._seen
            if "Review the transcript pages." in str(messages[0].content)
        ]
        sizes = [count_tokens_approximately(messages) for messages in research]
        assert len(sizes) == 17
        assert max(sizes) < context_size
        assert any(after < before for before, after in pairwise(sizes))
        assert "Page summary" in str(research[-1])
        assert "Transcript page 0:" not in str(research[-1])
        assert list((tmp_path / "artifacts").rglob("*.md"))
    finally:
        await runtime.stop()


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("background", [False, True])
async def test_task_can_page_and_hand_off_its_own_result(
    tmp_path, monkeypatch, dynamic, background
):
    _write_agent(tmp_path, "[]" if dynamic else "[lookup]")
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    backend.write("/large_tool_results/another-task", "private result")
    content = "evidence\n" * 6000 + "MIDDLE\n" + "evidence\n" * 6000

    @tool
    def lookup() -> str:
        """Look up evidence."""
        return content

    archive_id = UUID(int=1)
    monkeypatch.setattr("deepagents_talon.result_paging.uuid4", lambda: archive_id)
    path = f"/large_tool_results/{archive_id.hex}"
    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("lookup")]),
            AIMessage(
                content="",
                tool_calls=[
                    {**_call("read_file", file_path=path, offset=6000, limit=1), "id": "own"},
                    {
                        **_call("read_file", file_path="/large_tool_results/another-task"),
                        "id": "other",
                    },
                ],
            ),
            AIMessage(content=path),
        ],
        profile={"max_input_tokens": 1_000_000},
    )
    launch = {"tools": ["lookup"]} if dynamic else {}
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    _call("task", subagent_type="researcher", description="Find evidence", **launch)
                ],
            ),
            AIMessage(content="Done"),
        ]
    )
    runtime = _runtime(tmp_path, monkeypatch, parent, child, tools=[lookup], backend=backend)
    if not background:
        monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "Research"))
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        answer = (
            next(iter(runtime.background.results("chat").values()))
            if background
            else next(
                m.text for m in parent._seen[-1] if isinstance(m, ToolMessage) and m.name == "task"
            )
        )
        assert path in answer
        assert path in child._seen[1][-1].text
        assert backend.download_files([path])[0].content == content.encode()
        assert child._tools == [
            ["lookup"],
            ["lookup", "read_file"],
            ["lookup", "read_file"],
        ]
        assert "MIDDLE" not in str(child._seen[1])
        replies = {m.tool_call_id: m for m in child._seen[-1] if isinstance(m, ToolMessage)}
        assert "MIDDLE" in replies["own"].text
        assert replies["other"].status == "error"
        assert "private result" not in replies["other"].text
    finally:
        await runtime.stop()


@pytest.mark.parametrize("storage", ["fallback", "state", "routed-state", "write-error"])
async def test_fresh_result_stays_inline_without_a_durable_archive(tmp_path, storage):
    backend = None
    if storage == "state":
        backend = StateBackend()
    elif storage == "routed-state":
        backend = CompositeBackend(
            default=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
            routes={"/large_tool_results/": StateBackend()},
        )
    elif storage == "write-error":
        (tmp_path / "large_tool_results").touch()
        backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    content = "x" * 85_000

    @tool
    def lookup() -> str:
        """Retrieve research evidence."""
        return content

    model = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("lookup")]),
            AIMessage(content="Reviewed"),
        ],
        profile={"max_input_tokens": 1_000_000},
    )
    prepared, _ = prepare_subagents(
        [{"name": "researcher", "description": "Research", "tools": [lookup]}],
        model,
        None,
        backend=backend,
    )
    result = await prepared[0]["runnable"].ainvoke({"messages": [HumanMessage("Review")]})
    assert next(m.text for m in model._seen[-1] if isinstance(m, ToolMessage)) == content
    assert not result.get("files")
    assert model._tools[-1] == ["lookup"]


@pytest.mark.parametrize(
    ("name", "size"), [("lookup", 79_999), ("lookup", 80_000), ("read_file", 100_000)]
)
async def test_fresh_subagent_retains_small_and_excluded_results(tmp_path, name, size) -> None:
    content = "x" * size
    lookup = StructuredTool.from_function(lambda: content, name=name, description="Read evidence")
    model = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call(name)]),
            AIMessage(content="Reviewed"),
        ],
        profile={"max_input_tokens": 1_000_000},
    )
    prepared, _ = prepare_subagents(
        [{"name": "researcher", "description": "Research", "tools": [lookup]}],
        model,
        None,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
    )
    result = await prepared[0]["runnable"].ainvoke({"messages": [HumanMessage("Review")]})
    message = next(item for item in model._seen[-1] if isinstance(item, ToolMessage))
    assert message.content == content
    assert not result.get("files")
    assert all(names == [name] for names in model._tools)


async def test_fresh_subagent_filters_binary_attachments() -> None:
    @tool
    def attachment() -> list[dict[str, str]]:
        """Read a binary attachment."""
        return [{"type": "file", "mime_type": "application/octet-stream", "base64": "/w=="}]

    model = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[_call("attachment")]),
            AIMessage(content="Attachment unavailable"),
        ]
    )
    prepared, _ = prepare_subagents(
        [{"name": "researcher", "description": "Research", "tools": [attachment]}], model, None
    )
    result = await prepared[0]["runnable"].ainvoke({"messages": [HumanMessage("Read attachment")]})
    assert result["messages"][-1].content == "Attachment unavailable"
    message = next(item for item in model._seen[-1] if isinstance(item, ToolMessage))
    assert "application/octet-stream" in str(message.content)
    assert "/w==" not in str(message.content)
    assert not any(
        isinstance(block, dict) and block.get("type") == "file" for block in message.content
    )
