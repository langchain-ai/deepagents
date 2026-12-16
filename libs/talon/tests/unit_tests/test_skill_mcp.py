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
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from deepagents_talon import mcp
from deepagents_talon.authorization import current_authorization_invocation
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import AgentRequest, ToolApprovalRequest
from deepagents_talon.mcp_config import MCPConfigStore
from deepagents_talon.mcp_middleware import MCP_SKILL_ONLY_METADATA_KEY, talon_mcp_middleware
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


def call(name: str, /, **args: object) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "id": name, "args": args}])


def dispatch(target: str, **arguments: object) -> AIMessage:
    message = call("call_mcp_tool", name=target, arguments=arguments)
    message.tool_calls[0]["id"] = target
    return message


@pytest.mark.parametrize(
    ("activation", "decision"),
    [
        ("read", "approve"),
        ("read", "reject"),
        ("eager", "approve"),
        ("eager", "reject"),
        ("pin", None),
        ("none", None),
        ("disabled", None),
    ],
)
async def test_disclosure_preserves_approval_and_authorization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activation: str, decision: str | None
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

    discovery = activation in {"read", "pin"}
    responses = [
        call("records_search") if activation == "eager" else dispatch("records_search"),
        AIMessage(content="done"),
    ]
    if discovery:
        responses.insert(0, call("list_mcp_tools"))
    if activation == "read":
        responses.insert(0, call("read_file", file_path=str(skill)))
    model = ToolRecorder(responses=responses)
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        tools=loaded.tools,
        middleware=(talon_mcp_middleware(),),
        env={"DEEPAGENTS_TALON_DEFER_MCP_TOOLS": "0"} if activation == "eager" else {},
        skills=() if activation == "disabled" else None,
        include_web_tools=False,
        memory=(),
    )
    policy = runtime.approval_store.ensure()
    runtime.approval_store.update({"records_search": True}, policy.revision)
    approvals: list[str] = []

    async def decide(request: ToolApprovalRequest) -> str:
        assert decision is not None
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
        listing = next(
            msg
            for msg in model.seen[-1]
            if isinstance(msg, ToolMessage) and msg.tool_call_id == "list_mcp_tools"
        )
        assert json.loads(listing.content) == {"records": ["records_search"]}
    assert ("call_mcp_tool" in model.schemas[-1]) is discovery
    assert any("records_search" in names for names in model.schemas) is (activation == "eager")
    assert effects == (["searched"] if decision == "approve" else [])
    assert approvals == (["records_search"] if decision else [])


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_mcp_dispatch_uses_target_approval(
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
    describe = call(
        "describe_mcp_tools",
        names=[
            "records_archive_search",
            "records_search",
            "hidden_search",
            "unknown",
            "records_archive_search",
        ],
    )
    model = ToolRecorder(
        responses=[
            dispatch("records_search", query="real", optional=""),
            call("list_mcp_tools"),
            describe,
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
        {"records_search": True, "describe_mcp_tools": True, "call_mcp_tool": True}, policy.revision
    )
    approvals = []

    async def decide(request: ToolApprovalRequest) -> str:
        approvals.extend((action["name"], action["args"]) for action in request.action_requests)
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
    described = json.loads(messages["describe_mcp_tools"].content)
    for name in ("records_archive_search", "records_search"):
        assert described["tools"][name]["input_schema"]["properties"]["query"]["type"] == "string"
    for name in ("hidden_search", "unknown"):
        assert described["tools"][name] == {"status": "unavailable"}
    assert "read_file" in model.schemas[0]
    assert "call_mcp_tool" in model.schemas[0]
    assert not {item.name for item in loaded.tools}.intersection(model.schemas[0])
    assert len({json.dumps(binding) for binding in model.bindings}) == 1
    assert approvals == [("records_search", {"query": "real", "optional": ""})]
    assert effects == ([("real", "default", "records_search")] if decision == "approve" else [])


@pytest.mark.parametrize(
    "schema", [{"pattern": r"^\p{L}+$"}, {"type": "any"}, {"$ref": "#/missing"}]
)
async def test_unsupported_schemas_still_dispatch_after_approval(
    tmp_path: Path, schema: dict[str, str]
) -> None:
    events: list[str] = []

    @tool(args_schema={"type": "object", "properties": {"query": schema}})
    def lookup(query: str) -> str:
        """Find records."""
        events.append(query)
        return query

    lookup.metadata = {"_deepagents_talon_mcp": True}
    model = ToolRecorder(responses=[dispatch("lookup", query="records"), AIMessage(content="done")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, tools=[lookup])
    runtime.approval_store.update({"lookup": True}, runtime.approval_store.ensure().revision)

    async def approve(request: ToolApprovalRequest) -> str:
        events.extend(action["name"] for action in request.action_requests)
        return "approve"

    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "find records", approval_handler=approve))
    finally:
        await runtime.stop()

    assert events == ["lookup", "records"]


async def test_mixed_mcp_calls_only_prompt_for_valid_gated_targets(tmp_path: Path) -> None:
    effects: list[str] = []

    @tool
    def lookup(query: str) -> str:
        """Find records."""
        effects.append(query)
        return query

    lookup.metadata = {"_deepagents_talon_mcp": True}
    update = lookup.model_copy(update={"name": "update_record"})
    batch = AIMessage(
        content="",
        tool_calls=[
            dispatch("lookup", query="read").tool_calls[0],
            dispatch("update_record", query="write").tool_calls[0],
            {**dispatch("update_record", query=42).tool_calls[0], "id": "invalid"},
            {**call("update_record", query="raw").tool_calls[0], "id": "raw"},
            dispatch("read_file", file_path="missing").tool_calls[0],
        ],
    )
    model = ToolRecorder(responses=[batch, AIMessage(content="done")])
    runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, tools=[lookup, update])
    runtime.approval_store.update(
        {"update_record": True, "call_mcp_tool": True}, runtime.approval_store.ensure().revision
    )
    approvals = []

    async def reject(request: ToolApprovalRequest) -> str:
        approvals.extend((action["name"], action["args"]) for action in request.action_requests)
        return "reject"

    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "find and update", approval_handler=reject))
    finally:
        await runtime.stop()

    assert approvals == [("update_record", {"query": "write"})]
    assert effects == ["read"]
    results = {msg.tool_call_id: msg for msg in model.seen[-1] if isinstance(msg, ToolMessage)}
    assert results["lookup"].name == "call_mcp_tool"
    assert all(results[key].status == "error" for key in ("invalid", "raw", "read_file"))
    assert "$.query" in results["invalid"].content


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
            call("list_mcp_tools", query="customer records"),
            call("describe_mcp_tools", names=["find_records"]),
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
        if isinstance(msg, ToolMessage) and msg.tool_call_id == "list_mcp_tools"
    )
    assert sorted(json.loads(search.content), key=lambda match: match["name"]) == [
        {"name": "export_records", "summary": "Export customer records."},
        {"name": "find_records", "summary": "Search customer records."},
    ]
    before, after_search, after_description = model.bindings
    assert not {"find_records", "export_records"}.intersection(model.schemas[0])
    assert before == after_search
    assert after_description == before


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


async def test_compaction_can_drop_schemas_without_disabling_calls(tmp_path: Path) -> None:
    @tool
    def lookup(query: str) -> str:
        """Find records."""
        return query

    lookup.metadata = {"_deepagents_talon_mcp": True}
    compact = SummarizationToolMiddleware(
        SummarizationMiddleware(
            FakeMessagesListChatModel(responses=[AIMessage(content="Summary of prior turns")]),
            backend=StateBackend(),
            trigger=("messages", 6),
            keep=("messages", 2),
        )
    )
    model = ToolRecorder(
        responses=[
            call("describe_mcp_tools", names=["lookup"]),
            AIMessage(content="described"),
            AIMessage(content="continued"),
            call("compact_conversation"),
            AIMessage(content="compacted"),
            dispatch("lookup", query="after compaction"),
            AIMessage(content="done"),
        ]
    )
    runtime = DeepAgentRuntime(
        model=model,
        assistant_dir=tmp_path,
        tools=[lookup],
        middleware=(compact,),
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        memory=(),
        skills=(),
    )
    await runtime.start()
    try:
        for text in ("inspect lookup", "continue", "compact", "look up a record"):
            await runtime.invoke(AgentRequest("chat", text))
    finally:
        await runtime.stop()

    assert any(
        isinstance(msg, ToolMessage) and "input_schema" in msg.content for msg in model.seen[1]
    )
    results = {
        msg.tool_call_id: msg.content for msg in model.seen[-1] if isinstance(msg, ToolMessage)
    }
    assert "describe_mcp_tools" not in results
    assert results["lookup"] == "after compaction"
    assert all(binding == model.bindings[0] for binding in model.bindings)


async def test_dispatch_uses_current_catalog_after_mcp_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mcp_catalog: Path
) -> None:
    config = TalonConfig.from_env(
        {"DEEPAGENTS_TALON_MCP_CONFIG": str(mcp_catalog)}, base_home=tmp_path
    )

    async def reload_tools() -> tuple:
        return (await mcp.load_mcp_tools(config)).tools

    tools = await reload_tools()
    unavailable = ["removed_lookup", "disabled_lookup", "skill_lookup"]
    model = ToolRecorder(
        responses=[
            dispatch("first_lookup", query="before"),
            AIMessage(content="ready"),
            call("describe_mcp_tools", names=unavailable),
            *(dispatch(name, query="hidden") for name in unavailable),
            AIMessage(content="reloaded"),
            dispatch("removed_lookup", query="restored"),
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
        await runtime.invoke(AgentRequest("chat", "look up a record"))
        path = anyio.Path(mcp_catalog)
        original = await path.read_text()
        edited = json.loads(original)
        servers = edited["mcpServers"]
        del servers["removed"]
        servers["disabled"]["enabled"] = False
        servers["skill"]["skillOnly"] = True
        await path.write_text(json.dumps(edited))
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "retry the unavailable tools"))
        await path.write_text(original)
        await runtime.reload_mcp_configuration()
        await runtime.invoke(AgentRequest("chat", "continue after restoring the catalog"))
        state = await runtime._graph.aget_state({"configurable": {"thread_id": "chat"}})
    finally:
        await runtime.stop()

    results = [msg for msg in state.values["messages"] if isinstance(msg, ToolMessage)]
    assert json.loads(results[1].content)["tools"] == {
        name: {"status": "unavailable"} for name in unavailable
    }
    assert [msg.status for msg in results[2:]] == ["error"] * len(unavailable) + ["success"]
    assert len({json.dumps(binding) for binding in model.bindings}) == 1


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
@pytest.mark.parametrize(
    ("size", "limit", "eager"), [(10, 0, True), (11, 0, False), (11, 11, True)]
)
async def test_worker_catalog_uses_only_attached_tools(
    tmp_path: Path, *, size: int, limit: int, eager: bool, planner: bool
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

    extra = [
        worker_records.model_copy(update={"name": f"worker_records_{index}"})
        for index in range(size - 1)
    ]
    names = ["worker_records", *(item.name for item in extra)]
    responses = [AIMessage(content="worker done")]
    if not eager:
        responses[:0] = [
            call("list_mcp_tools"),
            call("describe_mcp_tools", names=["worker_records", "other_records", "hidden_records"]),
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
                tools=[names[0], *names[2:]],
            ),
            AIMessage(content="finished"),
        ]
    )
    parent.responses[1].tool_calls[0]["id"] = "second-task"
    runtime = DeepAgentRuntime(
        model=parent,
        assistant_dir=tmp_path,
        tools=[worker_records, other_records, hidden_records, *extra],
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
                "tool_names": ["read_file", *names[:2]],
            },
        ],
        env={"DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT": str(limit)},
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
    if eager:
        assert [set(binding) for binding in second.schemas] == [{"read_file", *names}]
        expected = convert_to_openai_tool(worker_records)
        assert expected in second.bindings[0]
    else:
        initial = {
            "read_file",
            "list_mcp_tools",
            "describe_mcp_tools",
            "call_mcp_tool",
        }
        assert [set(binding) for binding in second.schemas] == [initial] * 3
        outputs = {
            msg.tool_call_id: json.loads(msg.content)
            for msg in second.seen[-1]
            if isinstance(msg, ToolMessage)
        }
        assert outputs["list_mcp_tools"] == {"crm": names}
        described = outputs["describe_mcp_tools"]["tools"]
        assert described["worker_records"]["input_schema"]["type"] == "object"
        assert (
            described["other_records"] == described["hidden_records"] == {"status": "unavailable"}
        )
    if planner:
        assert all(
            "current_time" in binding and "list_mcp_tools" not in binding
            for binding in parent.schemas
        )
