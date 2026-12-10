"""Exercise skill-scoped MCP disclosure through Talon's real runtime."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import anyio
import pytest
from deepagents.backends import StateBackend
from deepagents.middleware import SummarizationMiddleware, SummarizationToolMiddleware
from fastmcp import FastMCP
from fastmcp.client.transports import FastMCPTransport
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import Field

from deepagents_talon import mcp
from deepagents_talon.authorization import current_authorization_invocation
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import AgentRequest, ToolApprovalRequest
from deepagents_talon.mcp_config import MCPConfigStore
from deepagents_talon.mcp_middleware import (
    DEFERRED_MCP_TURN,
    MCP_SKILL_ONLY_METADATA_KEY,
    MCP_TOOL_METADATA_KEY,
    DeferredMCPApprovalMiddleware,
    DeferredMCPMiddleware,
    DeferredMCPTurn,
    talon_mcp_middleware,
)
from deepagents_talon.runtime import DeepAgentRuntime

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.outputs import ChatResult


class ToolRecorder(FakeMessagesListChatModel):
    bindings: list[list[dict]] = Field(default_factory=list)
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    @property
    def schemas(self) -> list[list[str]]:
        return [[item["function"]["name"] for item in binding] for binding in self.bindings]

    def bind_tools(self, tools: list, **_kwargs: object) -> ToolRecorder:
        self.bindings.append([convert_to_openai_tool(item) for item in tools])
        return self

    def _generate(self, messages: list[BaseMessage], *args: object, **kwargs: object) -> ChatResult:
        self.seen.append(messages)
        return super()._generate(messages, *args, **kwargs)


def call(name: str, **args: object) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "id": name, "args": args}])


def _mcp_env(setting: str | None) -> dict[str, str]:
    """Always defer MCP tools unless the setting selects the default eager limit."""
    if setting == "default-limit":
        return {}
    env = {"DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT": "0"}
    if setting is not None:
        env["DEEPAGENTS_TALON_DEFER_MCP_TOOLS"] = setting
    return env


async def test_large_mcp_schema_stays_out_of_bound_tools_after_selection(tmp_path: Path) -> None:
    @tool(description="x" * 160_000)
    def lookup() -> str:
        return "found"

    lookup.metadata = {"_deepagents_talon_mcp": True}
    model = ToolRecorder(
        profile={"max_input_tokens": 32_000},
        responses=[
            AIMessage(content="ready"),
            call("select_mcp_tools", names=["lookup"]),
            AIMessage(content="selected"),
        ],
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        tools=[lookup],
        env=_mcp_env(None),
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    await runtime.start()
    try:
        assert (await runtime.invoke(AgentRequest("chat", "hello"))).text == "ready"
        assert (await runtime.invoke(AgentRequest("chat", "select lookup"))).text == "selected"
        assert model.bindings == [model.bindings[0]] * 3
    finally:
        await runtime.stop()


@pytest.mark.parametrize("activation", ["read", "pin", "none", "disabled", "eager"])
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_disclosure_preserves_approval_and_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activation: str, decision: str
) -> None:
    server = FastMCP("records")
    effects: list[str] = []

    @server.tool
    async def search() -> str:
        assert current_authorization_invocation() is not None
        effects.append("searched")
        return "found"

    async def connection(*_args: object) -> tuple[FastMCPTransport, str]:
        return FastMCPTransport(server), "stdio"

    monkeypatch.setattr(mcp, "_connection", connection)
    config_path = tmp_path / "mcp.json"
    config_path.write_text(
        json.dumps(
            {"mcpServers": {"records": {"command": "unused", "skillOnly": activation != "eager"}}}
        )
    )
    config = TalonConfig.from_env(
        {"DEEPAGENTS_TALON_MCP_CONFIG": str(config_path)}, base_home=tmp_path
    )
    loaded = await mcp.load_mcp_tools(config)
    skill = tmp_path / "skills" / "records" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        "---\nname: records\ndescription: Find records\n"
        "metadata:\n  include_tools: records_search\n---\nSearch records."
    )

    @tool
    def ordinary() -> str:
        """Find records using a public MCP tool."""
        return "ordinary"

    ordinary.metadata = {"_deepagents_talon_mcp": True}
    discovery = activation in {"read", "pin"}
    responses = [call("records_search"), AIMessage(content="done")]
    if discovery:
        responses[:0] = [
            call("list_mcp_tools"),
            call("search_mcp_tools", query="records"),
            call("select_mcp_tools", names=["records_search"]),
        ]
    if activation == "read":
        responses.insert(0, call("read_file", file_path=str(skill)))
    model = ToolRecorder(responses=responses)
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=[*loaded.tools, ordinary] if discovery else loaded.tools,
        middleware=(talon_mcp_middleware(),),
        env={"DEEPAGENTS_TALON_DEFER_MCP_TOOLS": "0"}
        if activation == "eager"
        else {"DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT": "0"},
        skills=() if activation == "disabled" else None,
        include_web_tools=False,
        memory=(),
    )
    policy = runtime.approval_store.ensure()
    runtime.approval_store.update({"records_search": True}, policy.revision)
    approvals: list[str] = []

    async def decide(request: object) -> str:
        approvals.extend(action["name"] for action in request.action_requests)
        assert not effects
        return decision

    await runtime.start()
    try:
        result = await runtime.invoke(
            AgentRequest(
                "chat",
                "find records",
                metadata={"trigger": "cron", "pinned_skills": ["records"]}
                if activation == "pin"
                else {},
                approval_handler=decide,
            )
        )
        assert result.text == "done"
    finally:
        await runtime.stop()
    if discovery:
        outputs = {
            msg.tool_call_id: json.loads(msg.content)
            for msg in model.seen[-1]
            if isinstance(msg, ToolMessage)
            and msg.tool_call_id in {"list_mcp_tools", "search_mcp_tools", "select_mcp_tools"}
        }
        assert outputs == {
            "list_mcp_tools": {"MCP": ["ordinary"]},
            "search_mcp_tools": [{"name": "ordinary", "summary": ordinary.description}],
            "select_mcp_tools": {"status": {"records_search": "unavailable"}, "tools": []},
        }
        assert "records_search" in model.schemas[-2]
    elif activation != "eager":
        assert not {"list_mcp_tools", "search_mcp_tools", "select_mcp_tools"}.intersection(
            model.schemas[0]
        )
    activated = activation in {"read", "pin", "eager"}
    assert ("records_search" in model.schemas[0]) is (activation in {"pin", "eager"})
    assert any("records_search" in names for names in model.schemas) is activated
    assert effects == (
        ["searched"] if activation in {"read", "eager"} and decision == "approve" else []
    )
    assert approvals == ([] if activation == "pin" else ["records_search"])


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_exact_mcp_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    server = FastMCP("records")
    effects: list[tuple[str, str, str | None]] = []

    @server.tool
    async def search(query: str, optional: str = "default") -> str:
        effects.append((query, optional, current_authorization_invocation()))
        return "found"

    async def connection(*_args: object) -> tuple[FastMCPTransport, str]:
        return FastMCPTransport(server), "stdio"

    monkeypatch.setattr(mcp, "_connection", connection)
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "records_archive": {"command": "unused"},
                    "records": {"command": "unused"},
                    "hidden": {"command": "unused", "skillOnly": True},
                }
            }
        )
    )
    config = TalonConfig.from_env({"DEEPAGENTS_TALON_MCP_CONFIG": str(path)}, base_home=tmp_path)
    loaded = await mcp.load_mcp_tools(config)
    first_selection = call("select_mcp_tools", names=["records_search"])
    premature = {
        "name": "call_mcp_tool",
        "args": {"name": "records_search", "arguments": {"query": "premature"}},
    }
    first_selection.tool_calls.append({**premature, "id": "premature", "type": "tool_call"})
    second_selection = call(
        "select_mcp_tools",
        names=[
            "records_archive_search",
            "records_search",
            "hidden_search",
            "unknown",
            "records_archive_search",
        ],
    )
    second_selection.tool_calls[0]["id"] = "second_selection"
    model = ToolRecorder(
        responses=[
            call("list_mcp_tools"),
            first_selection,
            second_selection,
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_mcp_tool",
                        "id": "invalid",
                        "args": {"name": "records_search", "arguments": {"query": []}},
                    },
                    {
                        "name": "call_mcp_tool",
                        "id": "valid",
                        "args": {
                            "name": "records_search",
                            "arguments": {"query": "real", "optional": ""},
                        },
                    },
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=loaded.tools,
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    policy = runtime.approval_store.ensure()
    runtime.approval_store.update(
        {"records_search": True, "select_mcp_tools": True}, policy.revision
    )
    approvals = []

    async def decide(request: ToolApprovalRequest) -> str:
        approvals.extend(action["args"] for action in request.action_requests)
        assert not effects
        return decision

    await runtime.start()
    try:
        result = await runtime.invoke(AgentRequest("chat", "find records", approval_handler=decide))
        assert result.text == "done"
        state = await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})
    finally:
        await runtime.stop()

    messages = {
        msg.tool_call_id: msg for msg in state.values["messages"] if isinstance(msg, ToolMessage)
    }
    assert json.loads(messages["list_mcp_tools"].content) == {
        "records_archive": ["records_archive_search"],
        "records": ["records_search"],
    }
    assert "select_mcp_tools" in messages["premature"].content
    assert json.loads(messages["second_selection"].content)["status"] == {
        "records_archive_search": "selected",
        "records_search": "already selected",
        "hidden_search": "unavailable",
        "unknown": "unavailable",
    }
    schema = json.loads(messages["second_selection"].content)["tools"]
    target = next(item for item in loaded.tools if item.name == "records_archive_search")
    assert schema == [
        {"name": target.name, "description": target.description, "parameters": target.args_schema}
    ]
    assert messages["premature"].status == messages["invalid"].status == "error"
    assert "is not of type" in messages["invalid"].content
    assert model.bindings == [model.bindings[0]] * 5
    assert approvals == [{"query": "real"}]
    assert effects == ([("real", "default", "valid")] if decision == "approve" else [])


@pytest.mark.parametrize("edit_target", ["write_record", "delete_record"])
async def test_dispatcher_approval_edit_stays_on_reviewed_tool(edit_target: str) -> None:
    effects = []

    @tool
    async def write_record(value: str) -> str:
        """Save the record."""
        effects.append(value)
        return value

    @tool
    async def delete_record(value: str) -> str:
        """Delete the record."""
        pytest.fail(f"Redirected approval executed delete_record with {value!r}")

    tools = [write_record, delete_record]
    for item in tools:
        item.metadata = {MCP_TOOL_METADATA_KEY: True}
    model = ToolRecorder(
        responses=[
            call("select_mcp_tools", names=["write_record", "delete_record"]),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_mcp_tool",
                        "id": "dispatch",
                        "args": {"name": "write_record", "arguments": {"value": "original"}},
                    }
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    deferred = DeferredMCPMiddleware(tools)
    approvals = DeferredMCPApprovalMiddleware(
        interrupt_on={
            "write_record": {
                "allowed_decisions": ["edit", "reject"],
                "when": lambda request: request.tool_call["args"] == {"value": "original"},
            },
        }
    )
    agent = create_agent(
        model,
        tools,
        middleware=[deferred, approvals, talon_mcp_middleware()],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "chat"}}
    with DEFERRED_MCP_TURN.set(DeferredMCPTurn()):
        state = await agent.ainvoke(
            {"messages": [{"role": "user", "content": "Save a record"}]}, config
        )
        interrupt = state["__interrupt__"][0].value
        assert interrupt["action_requests"][0]["name"] == "write_record"
        assert interrupt["review_configs"][0]["allowed_decisions"] == ["edit", "reject"]
        assert effects == []
        resume = Command(
            resume={
                "decisions": [
                    {
                        "type": "edit",
                        "edited_action": {"name": edit_target, "args": {"value": "edited"}},
                    }
                ]
            }
        )
        if edit_target == "write_record":
            result = await agent.ainvoke(resume, config)
            assert effects == ["edited"]
            message = next(
                msg
                for msg in result["messages"]
                if isinstance(msg, ToolMessage) and msg.tool_call_id == "dispatch"
            )
            assert message.status == "success"
        else:
            with pytest.raises(ValueError, match="must keep the reviewed tool name"):
                await agent.ainvoke(resume, config)
            assert effects == []


async def test_keyword_mcp_search_does_not_load_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @tool
    def find_records(query: str) -> str:
        """Search customer records."""
        return query

    @tool
    def export_records(format_name: str) -> str:
        """Export customer records."""
        return format_name

    for item in (find_records, export_records):
        item.metadata = {"_deepagents_talon_mcp": True, "_deepagents_talon_mcp_server": "crm"}
    model = ToolRecorder(
        responses=[
            call("search_mcp_tools", query="customer records"),
            call("select_mcp_tools", names=["find_records"]),
            AIMessage(content="done"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=[find_records, export_records],
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "find tools for customer records"))
        state = await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})
    finally:
        await runtime.stop()

    search = next(
        msg
        for msg in state.values["messages"]
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "search_mcp_tools"
    )
    assert sorted(json.loads(search.content), key=lambda match: match["name"]) == [
        {"name": "export_records", "summary": "Export customer records."},
        {"name": "find_records", "summary": "Search customer records."},
    ]
    before, after_search, after_selection = model.bindings
    assert not {"find_records", "export_records"}.intersection(model.schemas[0])
    assert before == after_search
    assert after_selection == before


@pytest.fixture
def mcp_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    server = FastMCP("records")

    @server.tool
    async def lookup(query: str) -> str:
        return query

    async def connection(*_args: object) -> tuple[FastMCPTransport, str]:
        return FastMCPTransport(server), "stdio"

    monkeypatch.setattr(mcp, "_connection", connection)
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    name: {"command": "unused"}
                    for name in ("first", "second", "removed", "disabled", "skill")
                }
            }
        )
    )
    return path


async def test_deferred_selection_expires_across_checkpoint_and_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mcp_catalog: Path
) -> None:
    config = TalonConfig.from_env(
        {"DEEPAGENTS_TALON_MCP_CONFIG": str(mcp_catalog)}, base_home=tmp_path
    )
    tools = (await mcp.load_mcp_tools(config)).tools
    selected = ["second_lookup", "first_lookup"]
    compact = SummarizationToolMiddleware(
        SummarizationMiddleware(
            FakeMessagesListChatModel(responses=[AIMessage(content="Summary of prior turns")]),
            backend=StateBackend(),
            trigger=("messages", 6),
            keep=("messages", 2),
        )
    )
    checkpointer = InMemorySaver()
    model = ToolRecorder(responses=[AIMessage(content="legacy")])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)

    def make_runtime(*, deferred: bool = True) -> DeepAgentRuntime:
        return DeepAgentRuntime(
            model="test:model",
            assistant_dir=tmp_path,
            tools=tools,
            middleware=(compact,),
            checkpointer=checkpointer,
            include_web_tools=False,
            memory=(),
            skills=(),
            env={"DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT": "0"}
            if deferred
            else {"DEEPAGENTS_TALON_DEFER_MCP_TOOLS": "0"},
        )

    runtime = make_runtime(deferred=False)
    await runtime.start()
    await runtime.invoke(AgentRequest("legacy", "before deferred loading"))
    await runtime.stop()

    selection = AIMessage(
        content="",
        tool_calls=[
            {"name": "select_mcp_tools", "id": name, "args": {"names": [name]}} for name in selected
        ],
    )
    expired_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "call_mcp_tool",
                "id": "expired_call",
                "args": {"name": "first_lookup", "arguments": {"query": "expired"}},
            }
        ],
    )
    model = ToolRecorder(
        responses=[
            selection,
            AIMessage(content="selected"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_mcp_tool",
                        "id": "refresh",
                        "args": {"name": "second_lookup", "arguments": {"query": "refresh"}},
                    }
                ],
            ),
            AIMessage(content="continued"),
            call("compact_conversation"),
            AIMessage(content="compacted"),
            expired_call,
            call("select_mcp_tools", names=["first_lookup"]),
            AIMessage(content="reselected"),
            AIMessage(content="refresh expired"),
            AIMessage(content="new thread"),
            AIMessage(content="legacy thread"),
        ]
    )
    runtime = make_runtime()
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "select tools"))
        await runtime.invoke(AgentRequest("chat", "continue"))
    finally:
        await runtime.stop()

    resumed = make_runtime()
    await resumed.start()
    try:
        await resumed.invoke(AgentRequest("chat", "compact and continue"))
        await resumed.invoke(AgentRequest("chat", "try the now expired tool"))
        await resumed.invoke(AgentRequest("chat", "continue after reselection"))
        await resumed.invoke(AgentRequest("new", "new thread"))
        await resumed._graph.aupdate_state(
            {"configurable": {"thread_id": "legacy"}},
            {"talon_mcp_selection": selected},
        )
        await resumed.invoke(AgentRequest("legacy", "resume a legacy selection"))
        state = await resumed._graph.aget_state({"configurable": {"thread_id": "chat"}})
    finally:
        await resumed.stop()

    assert any(
        msg.content.startswith("Conversation compacted.")
        for msg in state.values["messages"]
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "compact_conversation"
    )
    assert len(model.bindings) == 12
    assert "call_mcp_tool" in model.schemas[0]
    assert all(binding == model.bindings[0] for binding in model.bindings)
    expired = next(
        msg
        for msg in state.values["messages"]
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "expired_call"
    )
    assert expired.content == "Select first_lookup with select_mcp_tools before calling it."


async def test_deferred_selection_prunes_tools_after_mcp_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mcp_catalog: Path
) -> None:
    config = TalonConfig.from_env(
        {"DEEPAGENTS_TALON_MCP_CONFIG": str(mcp_catalog)}, base_home=tmp_path
    )

    async def reload_tools() -> tuple:
        return (await mcp.load_mcp_tools(config)).tools

    tools = await reload_tools()
    names = ["second_lookup", "removed_lookup", "disabled_lookup", "first_lookup", "skill_lookup"]
    unavailable = ["removed_lookup", "disabled_lookup", "skill_lookup"]
    reselect = call("select_mcp_tools", names=unavailable)
    reselect.tool_calls[0]["id"] = "reselect"
    model = ToolRecorder(
        responses=[
            call("select_mcp_tools", names=names),
            AIMessage(content="selected"),
            reselect,
            AIMessage(content="reloaded"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "call_mcp_tool",
                        "id": "restored-call",
                        "args": {"name": "removed_lookup", "arguments": {"query": "restored"}},
                    }
                ],
            ),
            AIMessage(content="restored"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=tools,
        reload_tools=reload_tools,
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "select all"))
        path = anyio.Path(mcp_catalog)
        original = await path.read_text()
        edited = json.loads(original)
        servers = edited["mcpServers"]
        del servers["removed"]
        servers["disabled"]["enabled"] = False
        servers["skill"]["skillOnly"] = True
        await path.write_text(json.dumps(edited))
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "retry the unavailable selections"))
        await path.write_text(original)
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "continue after restoring the catalog"))
        state = await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})
    finally:
        await runtime.stop()

    response = next(
        msg
        for msg in state.values["messages"]
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "reselect"
    )
    assert json.loads(response.content) == {
        "status": dict.fromkeys(unavailable, "unavailable"),
        "tools": [],
    }
    assert all(not set(names).intersection(binding) for binding in model.schemas)
    restored_call = next(
        msg
        for msg in state.values["messages"]
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "restored-call"
    )
    assert restored_call.status == "error"
    assert restored_call.content == "Select removed_lookup with select_mcp_tools before calling it."


@pytest.mark.parametrize("value", ["true", 1, None, []])
def test_skill_only_requires_a_boolean(tmp_path: Path, value: object) -> None:
    path = tmp_path / "mcp.json"
    path.write_text(
        json.dumps({"mcpServers": {"records": {"command": "unused", "skillOnly": value}}})
    )
    with pytest.raises(mcp.MCPConfigError, match="skillOnly must be a boolean"):
        mcp._load_config(path, {})


@pytest.mark.parametrize("value", [True, False, "true"])
def test_config_management_validates_and_preserves_skill_only(
    tmp_path: Path, value: object
) -> None:
    path = tmp_path / "mcp.json"
    store = MCPConfigStore(path, lambda: None)
    view, update = store.tools()
    result = update.invoke(
        {
            "server_name": "records",
            "server": {"command": "unused", "skillOnly": value},
            "expected_revision": view.invoke({})["revision"],
        }
    )
    if isinstance(value, bool):
        assert result["status"] == "updated"
        assert view.invoke({})["mcpServers"]["records"]["skillOnly"] is value
    else:
        assert result["status"] != "updated"
        assert not path.exists()


@pytest.mark.parametrize("remove", [False, True])
async def test_skill_only_tool_is_withdrawn_on_next_turn(tmp_path: Path, *, remove: bool) -> None:
    @tool
    def records_search() -> str:
        """Find records."""
        return "found"

    records_search.metadata = {MCP_SKILL_ONLY_METADATA_KEY: True}
    skill = tmp_path / "skills" / "records" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    manifest = "---\nname: records\ndescription: Find records\n{}---\nSearch records."
    skill.write_text(manifest.format("metadata:\n  include_tools: records_search\n"))
    model = ToolRecorder(
        responses=[
            call("read_file", file_path=str(skill)),
            AIMessage(content="loaded"),
            AIMessage(content="done"),
        ]
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        tools=[records_search],
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        memory=(),
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "load the skill"))
        assert "records_search" in model.schemas[-1]
        if remove:
            skill.unlink()
        else:
            skill.write_text(manifest.format(""))
        await runtime.invoke(AgentRequest("chat", "continue"))
        assert "records_search" not in model.schemas[-1]
    finally:
        await runtime.stop()


async def test_reload_reclassifies_tools_for_an_existing_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @tool
    def records_search() -> str:
        """Find records."""
        return "found"

    model = ToolRecorder(responses=[AIMessage(content="done")])
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    replacement = [records_search]

    async def reload_tools() -> list:
        return replacement

    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=[records_search],
        reload_tools=reload_tools,
        include_web_tools=False,
        memory=(),
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "before"))
        assert "records_search" in model.schemas[-1]
        replacement = [
            records_search.model_copy(update={"metadata": {"_deepagents_talon_skill_only": True}})
        ]
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "after"))
        assert "records_search" not in model.schemas[-1]
        replacement = []
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "removed"))
        assert "records_search" not in model.schemas[-1]
    finally:
        await runtime.stop()


@pytest.mark.parametrize("planner", [False, True])
@pytest.mark.parametrize("setting", [None, "0", "default-limit"])
async def test_worker_catalog_uses_only_attached_tools(
    tmp_path: Path, setting: str | None, *, planner: bool
) -> None:
    @tool
    def worker_records() -> str:
        """Find worker records."""
        return "worker"

    @tool
    def other_records() -> str:
        """Find other records."""
        return "other"

    @tool
    def hidden_records() -> str:
        """Find skill records."""
        return "hidden"

    for item in (worker_records, other_records, hidden_records):
        item.metadata = {"_deepagents_talon_mcp": True, "_deepagents_talon_mcp_server": "crm"}
    hidden_records.metadata["_deepagents_talon_skill_only"] = True

    responses = [AIMessage(content="worker done")]
    if setting is None:
        responses[:0] = [
            call("list_mcp_tools"),
            call("search_mcp_tools", query="records"),
            call("select_mcp_tools", names=["worker_records", "other_records", "hidden_records"]),
        ]
    first = ToolRecorder(responses=[AIMessage(content="no MCP attachments")])
    second = ToolRecorder(responses=responses)
    parent = ToolRecorder(
        responses=[
            call("task", subagent_type="first", description="Use only built-ins"),
            call(
                "task",
                subagent_type="second",
                description="Use the attached tool",
                tools=["worker_records"],
            ),
            AIMessage(content="finished"),
        ]
    )
    parent.responses[1].tool_calls[0]["id"] = "second-task"
    runtime = DeepAgentRuntime(
        model=parent,
        assistant_dir=tmp_path,
        tools=[worker_records, other_records, hidden_records],
        subagents=[
            {
                "name": "first",
                "description": "Configured Worker",
                "model": first,
                "tool_names": ["read_file"],
            },
            {
                "name": "second",
                "description": "Task-specific Worker",
                "model": second,
                "tool_names": ["read_file"],
            },
        ],
        env=_mcp_env(setting),
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    await runtime.start()
    try:
        invoke = runtime.invoke_planner if planner else runtime.invoke
        pool = runtime.planner_background if planner else runtime.background
        assert (await invoke(AgentRequest("chat", "delegate"))).text == "finished"
        for job in pool._jobs.values():
            await job.worker
    finally:
        await runtime.stop()

    assert first.schemas == [["read_file"]]
    assert all("read_file" in binding for binding in second.schemas)
    assert all(
        not {"other_records", "hidden_records"}.intersection(binding) for binding in second.schemas
    )
    if setting in {"0", "default-limit"}:
        assert second.schemas == [["read_file", "worker_records"]]
    else:
        initial = {
            "read_file",
            "list_mcp_tools",
            "search_mcp_tools",
            "select_mcp_tools",
            "call_mcp_tool",
        }
        assert [set(binding) for binding in second.schemas] == [initial] * 4
        outputs = {
            msg.tool_call_id: json.loads(msg.content)
            for msg in second.seen[-1]
            if isinstance(msg, ToolMessage)
        }
        assert outputs == {
            "list_mcp_tools": {"crm": ["worker_records"]},
            "search_mcp_tools": [{"name": "worker_records", "summary": worker_records.description}],
            "select_mcp_tools": {
                "status": {
                    "worker_records": "selected",
                    "other_records": "unavailable",
                    "hidden_records": "unavailable",
                },
                "tools": [convert_to_openai_tool(worker_records)["function"]],
            },
        }
    if planner:
        assert all(
            "current_time" in binding and "search_mcp_tools" not in binding
            for binding in parent.schemas
        )
