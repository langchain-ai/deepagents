from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol, cast
from unittest.mock import Mock

import httpx
import pytest
from deepagents.backends import CompositeBackend
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
from langchain_core.outputs import ChatResult
from langchain_core.runnables.config import set_config_context
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore
from langsmith import tracing_context
from pydantic import Field

from deepagents_talon.authorization import AuthorizationEvent, current_authorization_handler
from deepagents_talon.cron import CronJobStore
from deepagents_talon.cron.errors import CronOwnerActionRequiredError
from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.history.records import ArchiveScope
from deepagents_talon.interfaces import (
    AgentRequest,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from deepagents_talon.observability import USER_INTERRUPTED
from deepagents_talon.planner import PLANNER_ARCHIVE_SCOPE
from deepagents_talon.runtime import (
    _SAFE_BACKEND_PATH,
    DeepAgentRuntime,
    _is_retryable,
    _split_path_env,
    _status_code,
)
from deepagents_talon.tool_approvals import DEFAULT_RECURSION_LIMIT

if TYPE_CHECKING:
    from collections.abc import Callable

    from langchain_core.outputs import ChatResult
    from langchain_core.runnables import RunnableConfig
    from langgraph.types import Command


class InvokableTool(Protocol):
    def invoke(self, payload: dict[str, object]) -> dict[str, object]:
        """Invoke a tool with a structured payload."""


class RecordingGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
        self.history: dict[str, list[object]] = {}

    async def ainvoke(self, payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((payload, config))
        thread_id = config["configurable"]["thread_id"]
        messages = self.history.setdefault(thread_id, [])
        messages.extend(payload["messages"])
        response = SimpleNamespace(content=f"seen:{len(messages)}")
        messages.append(response)
        return {"messages": list(messages)}


class RecoverableGraph:
    def __init__(self, messages: list[object] | None = None) -> None:
        self.config = {"configurable": {"thread_id": "chat", "checkpoint_id": "latest"}}
        self.values = {"messages": messages or []}
        self.update: tuple[dict[str, Any], dict[str, Any]] | None = None

    async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
        assert config == {"configurable": {"thread_id": "chat"}}
        return SimpleNamespace(config=self.config, values=self.values)

    async def aupdate_state(self, config: dict[str, Any], values: dict[str, Any]) -> None:
        self.update = (config, values)


class CronCallingGraph:
    def __init__(self, create_job: InvokableTool) -> None:
        self.create_job = create_job

    async def ainvoke(
        self,
        _payload: dict[str, Any],
        config: dict[str, Any],  # noqa: ARG002  # Matches graph invocation signature.
    ) -> dict[str, Any]:
        result = self.create_job.invoke({"prompt": "later", "schedule": "in 5m"})
        return {"messages": [SimpleNamespace(content=result["id"])]}


class InterruptingGraph:
    def __init__(self) -> None:
        self.calls: list[tuple[object, dict[str, Any]]] = []
        self.executed = False

    async def ainvoke(self, payload: object, config: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((payload, config))
        if len(self.calls) == 1:
            return {
                "messages": [SimpleNamespace(content="")],
                "__interrupt__": [
                    SimpleNamespace(
                        id="interrupt-1",
                        value={
                            "action_requests": [
                                {
                                    "name": "dangerous_tool",
                                    "args": {"path": "/secret"},
                                }
                            ],
                            "review_configs": [],
                        },
                    )
                ],
            }

        resume = getattr(payload, "resume", {})
        decision = resume["interrupt-1"]["decisions"][0]
        self.executed = decision["type"] == "approve"
        content = "approved" if self.executed else "denied"
        return {"messages": [SimpleNamespace(content=content)]}


class StatusError(Exception):
    def __init__(self, status_code: int, message: str = "request failed") -> None:
        super().__init__(message)
        self.status_code = status_code


def custom_tool() -> str:
    """Custom runtime tool."""
    return "ok"


def fetch_url() -> str:
    """Fetch URL tool stub."""
    return "fetched"


def web_search() -> str:
    """Web search tool stub."""
    return "searched"


def refreshed_tool() -> str:
    """Refreshed runtime tool stub."""
    return "refreshed"


async def test_runtime_refreshes_tools_between_turns_and_binds_authorization_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[list[str]] = []

    class AuthorizationGraph(RecordingGraph):
        async def ainvoke(self, payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            assert current_authorization_handler() is authorization_handler
            return await super().ainvoke(payload, config)

    def fake_create_deep_agent(**kwargs: Any) -> AuthorizationGraph:
        created.append([_tool_name(item) for item in kwargs["tools"]])
        return AuthorizationGraph()

    refreshed = False

    async def refresh_tools() -> list[Callable[..., object]] | None:
        nonlocal refreshed
        if refreshed:
            return None
        refreshed = True
        return [refreshed_tool]

    async def authorization_handler(_event: AuthorizationEvent) -> str | None:
        return None

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    runtime = DeepAgentRuntime(
        model="test:model",
        tools=[custom_tool],
        refresh_tools=refresh_tools,
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    await runtime.invoke(
        AgentRequest(
            conversation_id="chat",
            text="hello",
            authorization_handler=authorization_handler,
        )
    )

    assert "custom_tool" in created[0]
    assert "refreshed_tool" not in created[0]
    assert "refreshed_tool" in created[-1]
    assert "custom_tool" not in created[-1]
    assert current_authorization_handler() is None


async def test_runtime_reloads_mcp_tools_transactionally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[RecordingGraph] = []

    def fake_create_deep_agent(**_kwargs: Any) -> RecordingGraph:
        graph = RecordingGraph()
        created.append(graph)
        if len(created) == 3:
            msg = "invalid replacement graph"
            raise RuntimeError(msg)
        return graph

    async def reload_tools() -> list[Callable[..., object]]:
        return [refreshed_tool]

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    runtime = DeepAgentRuntime(
        model="test:model",
        tools=[custom_tool],
        reload_tools=reload_tools,
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    await runtime.reload_mcp_configuration()

    assert runtime.tools == (refreshed_tool,)
    assert runtime._graph is created[1]

    previous_graph = runtime._graph
    with pytest.raises(RuntimeError, match="invalid replacement graph"):
        await runtime.reload_mcp_configuration()

    assert runtime.tools == (refreshed_tool,)
    assert runtime._graph is previous_graph


async def test_runtime_wires_backend_checkpointer_tools_skills_and_memory(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    graph = RecordingGraph()
    assistant_dir = tmp_path / "assistant"
    assistant_dir.mkdir()
    (assistant_dir / "AGENTS.md").write_text("assistant instructions", encoding="utf-8")

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    monkeypatch.setattr("deepagents_talon.runtime.fetch_url", fetch_url)
    monkeypatch.setattr("deepagents_talon.runtime.create_web_search_tool", lambda _: web_search)
    monkeypatch.chdir(tmp_path)

    runtime = DeepAgentRuntime(
        model="test:model",
        tools=[custom_tool],
        env={"TAVILY_API_KEY": "test-key"},
        assistant_dir=assistant_dir,
        cron_store=CronJobStore(assistant_id="test", cron_dir=tmp_path / "cron"),
    )

    await runtime.start()

    assert isinstance(captured["backend"], CompositeBackend)
    assert captured["checkpointer"] is runtime.checkpointer
    assert captured["system_prompt"].startswith("assistant instructions\n\n")
    assert "uv run python" in captured["system_prompt"]
    assert "uvx" in captured["system_prompt"]
    assert captured["skills"] == [str(assistant_dir / "skills")]
    assert captured["memory"] == [str(assistant_dir / "memory" / "AGENTS.md")]
    assert (assistant_dir / "memory" / "AGENTS.md").is_file()
    assert captured["backend"].default.cwd == tmp_path.resolve()

    tool_names = {_tool_name(tool) for tool in captured["tools"]}
    assert {
        "fetch_url",
        "web_search",
        "current_time",
        "create_job",
        "list_jobs",
        "edit_job",
        "remove_job",
        "custom_tool",
    } <= tool_names


async def test_runtime_merges_local_and_async_subagents(
    tmp_path: Path,
) -> None:
    assistant_dir = tmp_path / "agent-home" / "agent"
    researcher_dir = assistant_dir / "agents" / "researcher"
    researcher_dir.mkdir(parents=True)
    (researcher_dir / "AGENTS.md").write_text(
        "---\ndescription: Research tasks\nmodel: openai:model\n---\nResearch carefully.",
        encoding="utf-8",
    )
    async_subagent = {
        "name": "remote_reviewer",
        "description": "Remote review tasks",
        "graph_id": "review",
    }

    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=assistant_dir,
        subagents=cast("Any", [async_subagent]),
        include_web_tools=False,
        skills=(),
        memory=(),
        env={},
    )

    resolved = runtime._resolve_subagents()

    assert {agent["name"] for agent in resolved} == {"researcher", "remote_reviewer", "worker"}
    assert [agent for agent in resolved if agent["name"] != "worker"] == [
        {
            "name": "researcher",
            "description": "Research tasks",
            "system_prompt": "Research carefully.",
            "tool_names": [],
            "model": "openai:model",
        },
        async_subagent,
    ]


async def test_runtime_ignores_agents_outside_assistant_dir(
    tmp_path: Path,
) -> None:
    assistant_dir = tmp_path / "agent-home" / "agent"
    assistant_dir.mkdir(parents=True)
    shared_dir = tmp_path / "agent-home" / "agents" / "researcher"
    shared_dir.mkdir(parents=True)
    (shared_dir / "AGENTS.md").write_text(
        "---\ndescription: Research tasks\n---\nResearch carefully.", encoding="utf-8"
    )

    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=assistant_dir,
        include_web_tools=False,
        skills=(),
        memory=(),
        env={},
    )

    assert [agent["name"] for agent in runtime._resolve_subagents()] == ["worker"]


async def test_runtime_uses_user_defined_general_purpose_subagent(
    tmp_path: Path,
) -> None:
    assistant_dir = tmp_path / "agent-home" / "agent"
    general_dir = assistant_dir / "agents" / "general-purpose"
    general_dir.mkdir(parents=True)
    (general_dir / "AGENTS.md").write_text(
        "---\ndescription: Custom general agent\n---\nUse custom instructions.",
        encoding="utf-8",
    )

    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=assistant_dir,
        include_web_tools=False,
        skills=(),
        memory=(),
    )

    resolved = runtime._resolve_subagents()

    by_name = {agent["name"]: agent for agent in resolved}
    assert set(by_name) == {"general-purpose", "worker"}
    assert by_name["general-purpose"]["system_prompt"] == "Use custom instructions."
    assert by_name["general-purpose"]["description"] == "Custom general agent"


async def test_runtime_rejects_invalid_local_subagent_definitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    captured: dict[str, Any] = {}
    assistant_dir = tmp_path / "agent-home" / "agent"
    invalid_dir = assistant_dir / "agents" / "invalid"
    invalid_dir.mkdir(parents=True)
    (invalid_dir / "AGENTS.md").write_text(
        "---\ndescription: [not, text]\n---\nInvalid instructions.",
        encoding="utf-8",
    )

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return RecordingGraph()

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    caplog.set_level(logging.WARNING, logger="deepagents_talon.runtime")
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=assistant_dir,
        include_web_tools=False,
        skills=(),
        memory=(),
    )

    with pytest.raises(ValueError, match="Invalid or duplicate local subagent"):
        await runtime.start()

    assert not captured
    assert "invalid name, description, or model" in caplog.text


async def test_runtime_uses_configured_workspace_for_default_backend(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return RecordingGraph()

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)

    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"DEEPAGENTS_TALON_WORKSPACE": str(tmp_path)},
    )

    await runtime.start()

    assert captured["backend"].default.cwd == tmp_path.resolve()


def test_runtime_default_backend_scrubs_credentials_from_shell_env(tmp_path: Path) -> None:
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={
            "DEEPAGENTS_TALON_WORKSPACE": str(tmp_path),
            "LANGSMITH_API_KEY": "langsmith-key",
            "LANGSMITH_TENANT_ID": "tenant",
            "LANGSMITH_ORGANIZATION_ID": "org",
            "LANGSMITH_USER_ID": "user",
            "LANGCHAIN_API_KEY": "legacy-langsmith-key",
            "OPENAI_API_KEY": "openai-key",
            "ANTHROPIC_API_KEY": "anthropic-key",
            "OAUTH_ACCESS_TOKEN": "oauth-token",
            "MCP_BEARER_TOKEN": "bearer-token",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "AWS_SESSION_TOKEN": "aws-session",
        },
    )
    backend = cast("CompositeBackend", runtime.backend)

    result = backend.execute(
        "printf '<%s><%s><%s><%s><%s><%s><%s><%s><%s><%s><%s><%s>' "
        '"$LANGSMITH_API_KEY" '
        '"$LANGSMITH_TENANT_ID" '
        '"$LANGSMITH_ORGANIZATION_ID" '
        '"$LANGSMITH_USER_ID" '
        '"$LANGCHAIN_API_KEY" '
        '"$OPENAI_API_KEY" '
        '"$ANTHROPIC_API_KEY" '
        '"$OAUTH_ACCESS_TOKEN" '
        '"$MCP_BEARER_TOKEN" '
        '"$AWS_SECRET_ACCESS_KEY" '
        '"$AWS_SESSION_TOKEN" '
        '"$DEEPAGENTS_TALON_WORKSPACE"'
    )

    assert result.exit_code == 0
    assert result.output == "<><><><><><><><><><><><>"


@pytest.mark.parametrize(("mode", "available"), [(0o755, True), (0o775, False), (0o757, False)])
def test_default_backend_local_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: int, *, available: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    system_bin = tmp_path / "system-bin"
    system_bin.mkdir()
    monkeypatch.setattr("deepagents_talon.runtime._SAFE_BACKEND_PATH", str(system_bin))
    local_bin = tmp_path / "resolved-bin"
    local_bin.mkdir()
    (tmp_path / ".local").mkdir()
    (tmp_path / ".local" / "bin").symlink_to(local_bin, target_is_directory=True)
    for tool in (system_bin / "probe", local_bin / "probe", local_bin / "uv"):
        tool.touch(mode=0o755)
    local_bin.chmod(mode)
    runtime = DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={})
    backend = cast("CompositeBackend", runtime.backend)

    result = backend.execute("command -v probe; command -v uv")

    assert result.output.splitlines()[0] == str(system_bin / "probe")
    assert (result.exit_code == 0) is available
    if available:
        assert result.output.splitlines()[1] == str(local_bin / "uv")


def test_runtime_default_backend_hardens_shell_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={
            "DEEPAGENTS_TALON_WORKSPACE": str(tmp_path),
            "PATH": str(tmp_path / "evil-bin"),
            "LD_PRELOAD": str(tmp_path / "libevil.so"),
            "PYTHONPATH": str(tmp_path / "evil-python"),
            "HOME": str(tmp_path / "home"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C",
        },
    )
    backend = cast("CompositeBackend", runtime.backend)

    result = backend.execute(
        'printf "%s\\n%s\\n%s\\n%s\\n%s\\n%s" '
        '"$PATH" "$LD_PRELOAD" "$PYTHONPATH" "$HOME" "$LANG" "$LC_ALL"'
    )

    assert result.exit_code == 0
    assert result.output.splitlines() == [
        _SAFE_BACKEND_PATH,
        "",
        "",
        str(tmp_path / "home"),
        "C.UTF-8",
        "C",
    ]


async def test_runtime_passes_openai_base_url_to_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    model = object()

    def fake_init_chat_model(*args: Any, **kwargs: Any) -> object:
        captured["init_args"] = args
        captured["init_kwargs"] = kwargs
        return model

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return RecordingGraph()

    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", fake_init_chat_model)
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)

    runtime = DeepAgentRuntime(
        model="openai:gpt-5.2",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"OPENAI_BASE_URL": "https://openai-compatible.example.com/v1"},
    )

    await runtime.start()

    assert captured["init_args"] == ("openai:gpt-5.2",)
    assert captured["init_kwargs"] == {
        "base_url": "https://openai-compatible.example.com/v1",
        "use_responses_api": True,
    }
    assert captured["model"] is model


async def test_runtime_leaves_non_openai_model_string_with_openai_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return RecordingGraph()

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)

    runtime = DeepAgentRuntime(
        model="anthropic:claude-sonnet-4-6",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"OPENAI_BASE_URL": "https://openai-compatible.example.com/v1"},
    )

    await runtime.start()

    assert captured["model"] == "anthropic:claude-sonnet-4-6"


async def test_runtime_applies_context_size_without_exposing_compact_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeListChatModel(responses=["ok"], profile={"max_input_tokens": 200_000})
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        skills=(),
        memory=(),
        env={"DEEPAGENTS_TALON_CONTEXT_SIZE": "75000"},
    )

    await runtime.start()

    assert model.profile["max_input_tokens"] == 75_000
    main = runtime._attachments[0]
    assert main["name"] == "main"
    assert main["tools"]
    assert "compact_conversation" not in main["tools"]


class _RecordingToolModel(FakeListChatModel):
    seen: list[list[BaseMessage]] = Field(default_factory=list)

    def bind_tools(self, tools: object, **kwargs: object) -> _RecordingToolModel:  # noqa: ARG002
        return self

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(list(messages))
        return await super()._agenerate(messages, *args, **kwargs)


@pytest.mark.parametrize(
    ("request_text", "responses", "expected"),
    [
        ("What did you start?", ["", "The worker started."], "The worker started."),
        ("Run this without sending an update.", ["", ""], ""),
    ],
)
async def test_runtime_allows_at_most_one_status_follow_up(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    request_text: str,
    responses: list[str],
    expected: str,
) -> None:
    model = _RecordingToolModel(responses=responses)
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    runtime = DeepAgentRuntime(
        model="test:model",
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        skills=(),
        memory=(),
        assistant_dir=tmp_path,
        env={"DEEPAGENTS_TALON_CONTEXT_SIZE": "30000"},
    )
    await runtime.start()

    result = await runtime.invoke(AgentRequest(conversation_id="chat", text=request_text))

    assert result.text == expected
    assert len(model.seen) == 2


async def test_compact_idle_conversation_summarizes_history_outside_retention(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _RecordingToolModel(responses=["reply " * 200])
    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", lambda *_a, **_kw: model)
    archive = StoreConversationArchive(InMemoryStore(), namespace=("test",))
    scope = ArchiveScope(talon_history_channel="slack", talon_history_chat="DHOME")
    runtime = DeepAgentRuntime(
        model="test:model",
        checkpointer=ConversationSaver(InMemorySaver(), archive=archive),
        include_web_tools=False,
        skills=(),
        memory=(),
        assistant_dir=tmp_path,
        env={"DEEPAGENTS_TALON_HOME": str(tmp_path), "DEEPAGENTS_TALON_CONTEXT_SIZE": "30000"},
    )
    await runtime.start()
    for index in range(3):
        await runtime.invoke(
            AgentRequest(
                conversation_id="chat",
                text=f"question {index} " + "word " * 1500,
                metadata={"history_channel": "slack", "history_chat": "DHOME"},
            )
        )

    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    with monkeypatch.context() as tracing:
        tracing.setitem(runtime.env, "LANGSMITH_TRACING", "true")
        tracing.setitem(runtime.env, "LANGSMITH_API_KEY", "key")
        tracing.setitem(runtime.env, "AGENT_ASSISTANT_ID", "assistant")
        with (
            tracing_context(client=client),
            set_config_context({"metadata": {**PLANNER_ARCHIVE_SCOPE}}),
        ):
            assert await runtime.compact_idle_conversation("chat", archive_scope=scope) is True

    await asyncio.to_thread(wait_for_all_tracers)
    runs = [call.kwargs for call in client.create_run.call_args_list]
    roots = [run for run in runs if not run.get("parent_run_id")]
    assert len(roots) == 1
    root = roots[0]
    assert root["name"] == "talon_idle_compaction"
    assert root["run_type"] == "chain"
    assert (
        root["extra"]["metadata"].items()
        >= {
            "assistant_id": "assistant",
            "conversation_id": "chat",
            "trigger": "idle_compaction",
        }.items()
    )
    children = {run["id"] for run in runs if run.get("parent_run_id") == root["id"]}
    assert any(
        run["run_type"] == "llm" and run.get("parent_run_id") in children | {root["id"]}
        for run in runs
    )

    await runtime.invoke(AgentRequest(conversation_id="chat", text="after"))
    # Everything older now sits inside the retention window, so a second pass is a no-op.
    assert await runtime.compact_idle_conversation("chat") is False

    first = next(m for m in model.seen[-1] if m.type == "human")
    assert "conversation that has been summarized" in first.text
    assert "question 0" not in "".join(m.text for m in model.seen[-1])


async def test_runtime_rejects_invalid_context_size() -> None:
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"DEEPAGENTS_TALON_CONTEXT_SIZE": "0"},
    )

    with pytest.raises(ValueError, match="DEEPAGENTS_TALON_CONTEXT_SIZE"):
        await runtime.start()


async def test_runtime_recursion_limit_defaults_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = RecordingGraph()
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: graph)
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    result = await runtime.invoke(AgentRequest(conversation_id="chat", text="hi"))
    assert graph.calls[0][1]["recursion_limit"] == DEFAULT_RECURSION_LIMIT
    assert "callbacks" not in graph.calls[0][1]
    assert result.text == "seen:1"


async def test_runtime_adds_activity_callback_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = RecordingGraph()
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: graph)
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"DEEPAGENTS_TALON_AGENT_ACTIVITY_LOGGING": "true"},
    )
    await runtime.start()

    with caplog.at_level(logging.INFO, logger="deepagents_talon.runtime"):
        result = await runtime.invoke(AgentRequest(conversation_id="private-chat", text="hi"))

    callbacks = cast("list[object]", graph.calls[0][1]["callbacks"])
    assert len(callbacks) == 1
    assert result.text == "seen:1"
    assert "agent.run.started" in caplog.text
    assert "agent.run.completed" in caplog.text
    assert "private-chat" not in caplog.text


async def test_runtime_recursion_limit_env_overrides_explicit_arg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = RecordingGraph()
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: graph)
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        recursion_limit=200,
        env={"DEEPAGENTS_TALON_RECURSION_LIMIT": "750"},
    )
    await runtime.start()

    await runtime.invoke(AgentRequest(conversation_id="chat", text="hi"))
    assert graph.calls[0][1]["recursion_limit"] == 750


async def test_runtime_rejects_invalid_recursion_limit_env() -> None:
    with pytest.raises(ValueError, match="DEEPAGENTS_TALON_RECURSION_LIMIT"):
        DeepAgentRuntime(
            model="test:model",
            include_web_tools=False,
            skills=(),
            memory=(),
            env={"DEEPAGENTS_TALON_RECURSION_LIMIT": "0"},
        )


async def test_runtime_recovers_with_exact_human_message_after_latest_checkpoint() -> None:
    graph = RecoverableGraph()
    graph.config["tags"] = ["existing"]
    graph.config["metadata"] = {"existing": "value"}
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph

    await runtime.recover_interrupted("chat")

    assert graph.update is not None
    config, values = graph.update
    assert config["configurable"] == graph.config["configurable"]
    assert "existing" in config["tags"]
    assert config["metadata"]["existing"] == "value"
    assert "run_name" not in graph.config
    assert config["run_name"] == "talon_interrupt_recovery"
    assert "deepagents-talon" in config["tags"]
    assert any(tag.startswith("assistant:") for tag in config["tags"])
    assert "talon:interrupt-recovery" in config["tags"]
    assert config["metadata"]["conversation_id"] == "chat"
    messages = values["messages"]
    assert len(messages) == 1
    assert messages[0].type == "human"
    assert messages[0].content == (
        "[SYSTEM] Task interrupted by user. Previous operation was cancelled."
    )


async def test_runtime_repairs_dangling_tool_call_before_interruption_marker() -> None:
    tool_call = {"name": "search", "args": {"query": "test"}, "id": "call-1"}
    graph = RecoverableGraph([AIMessage(content="", tool_calls=[tool_call])])
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph

    await runtime.recover_interrupted("chat")

    assert graph.update is not None
    messages = graph.update[1]["messages"]
    assert isinstance(messages[0], RemoveMessage)
    assert isinstance(messages[-2], ToolMessage)
    assert messages[-2].tool_call_id == "call-1"
    assert messages[-1].type == "human"
    assert messages[-1].content == (
        "[SYSTEM] Task interrupted by user. Previous operation was cancelled."
    )


async def test_runtime_preserves_conversation_thread_across_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = RecordingGraph()
    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: graph)
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    first = await runtime.invoke(AgentRequest(conversation_id="chat", text="first"))
    second = await runtime.invoke(AgentRequest(conversation_id="chat", text="second"))

    assert first.text == "seen:1"
    assert second.text == "seen:3"
    assert [call[1]["configurable"]["thread_id"] for call in graph.calls] == ["chat", "chat"]


async def test_cron_tools_use_current_request_origin(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "cron")

    def fake_create_deep_agent(**kwargs: Any) -> CronCallingGraph:
        captured.update(kwargs)
        tools = cast("list[object]", kwargs["tools"])
        create_job = cast(
            "InvokableTool",
            next(tool for tool in tools if _tool_name(tool) == "create_job"),
        )
        return CronCallingGraph(create_job)

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    runtime = DeepAgentRuntime(
        model="test:model",
        cron_store=store,
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    result = await runtime.invoke(
        AgentRequest(
            conversation_id="chat",
            text="schedule it",
            metadata={"channel": "whatsapp", "message_id": "msg-1"},
        ),
    )

    job = store.list_jobs()[0]
    assert result.text == job.id
    assert job.origin.conversation_id == "chat"
    assert job.origin.channel == "whatsapp"
    assert job.origin.message_id == "msg-1"
    assert any(_tool_name(tool) == "create_job" for tool in captured["tools"])


@pytest.mark.parametrize(
    "metadata",
    [
        {"channel": "slack", "sender_id": "U1"},
        # A scheduled run has no sender; jobs it creates inherit its job's creator.
        {"channel": "slack", "trigger": "cron", "cron_origin_sender_id": "U1"},
    ],
)
async def test_cron_jobs_record_their_creator(
    tmp_path, monkeypatch: pytest.MonkeyPatch, metadata: dict[str, object]
) -> None:
    store = CronJobStore(assistant_id="test", cron_dir=tmp_path / "cron")

    def fake_create_deep_agent(**kwargs: Any) -> CronCallingGraph:
        tools = cast("list[object]", kwargs["tools"])
        return CronCallingGraph(
            cast("InvokableTool", next(tool for tool in tools if _tool_name(tool) == "create_job"))
        )

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)
    runtime = DeepAgentRuntime(
        model="test:model", cron_store=store, include_web_tools=False, skills=(), memory=()
    )
    await runtime.start()

    await runtime.invoke(
        AgentRequest(conversation_id="C1:1.1", text="schedule it", metadata=metadata)
    )

    assert store.list_jobs()[0].origin.sender_id == "U1"


async def test_runtime_approves_tool_interrupt_with_channel_handler() -> None:
    graph = InterruptingGraph()
    approvals: list[ToolApprovalRequest] = []
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph
    runtime._active_approvals = runtime.approval_store.ensure()

    async def approve(request: ToolApprovalRequest) -> ToolApprovalDecision:
        approvals.append(request)
        return "approve"

    result = await runtime.invoke(
        AgentRequest(
            conversation_id="chat",
            text="run",
            approval_handler=approve,
        )
    )

    assert result.text == "approved"
    assert graph.executed is True
    assert approvals[0].conversation_id == "chat"
    assert approvals[0].interrupt_id == "interrupt-1"
    assert approvals[0].action_requests[0]["name"] == "dangerous_tool"


async def test_runtime_keeps_graph_stable_while_waiting_for_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = InterruptingGraph()
    replacement = RecordingGraph()
    approval_started = asyncio.Event()
    release_approval = asyncio.Event()
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph
    runtime._active_approvals = runtime.approval_store.ensure()

    async def approve(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        approval_started.set()
        await release_approval.wait()
        return "approve"

    invocation = asyncio.create_task(
        runtime.invoke(
            AgentRequest(
                conversation_id="chat",
                text="run",
                approval_handler=approve,
            )
        )
    )
    await approval_started.wait()
    monkeypatch.setattr(runtime, "_create_graph", lambda _tools: replacement)
    runtime._replace_runtime_tools(())
    release_approval.set()

    result = await invocation

    assert result.text == "approved"
    assert graph.executed is True
    assert runtime._graph is replacement
    assert replacement.calls == []


async def test_runtime_logs_tool_approval_without_argument_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = InterruptingGraph()
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph
    runtime._active_approvals = runtime.approval_store.ensure()

    async def approve(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        return "approve"

    caplog.set_level("INFO", logger="deepagents_talon.runtime")

    result = await runtime.invoke(
        AgentRequest(
            conversation_id="chat",
            text="run",
            approval_handler=approve,
        )
    )

    events = _talon_events(caplog)
    interrupt = next(event for event in events if event["event"] == "tool_approval.interrupt")
    resolved = next(event for event in events if event["event"] == "tool_approval.resolved")
    assert result.text == "approved"
    assert interrupt["action_names"] == ["dangerous_tool"]
    assert interrupt["action_count"] == 1
    assert interrupt["conversation_ref"] != "chat"
    assert resolved["decision"] == "approved"
    assert resolved["resolution"] == "operator"
    assert "/secret" not in caplog.text
    assert "chat" not in caplog.text


async def test_runtime_rejects_tool_interrupt_without_running_tool(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = InterruptingGraph()
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    runtime._graph = graph
    runtime._active_approvals = runtime.approval_store.ensure()

    async def reject(_request: ToolApprovalRequest) -> ToolApprovalDecision:
        return "reject"

    caplog.set_level("INFO", logger="deepagents_talon.runtime")

    result = await runtime.invoke(
        AgentRequest(
            conversation_id="chat",
            text="run",
            approval_handler=reject,
        )
    )

    resume = cast(
        "dict[str, dict[str, list[dict[str, str]]]]",
        cast("Command", graph.calls[1][0]).resume,
    )
    assert result.text == "denied"
    assert graph.executed is False
    assert resume["interrupt-1"]["decisions"] == [
        {"type": "reject", "message": "Denied by operator."}
    ]
    resolved = next(
        event for event in _talon_events(caplog) if event["event"] == "tool_approval.resolved"
    )
    assert resolved["decision"] == "denied"
    assert resolved["resolution"] == "operator"


@pytest.mark.parametrize("occurrence", [False, True])
async def test_runtime_stops_cron_tool_interrupt(monkeypatch, *, occurrence: bool) -> None:
    graph = InterruptingGraph()
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "key"},
    )
    runtime._graph = graph
    runtime._active_approvals = runtime.approval_store.ensure()
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    request = AgentRequest(
        conversation_id="chat",
        text="run",
        metadata={
            "trigger": "cron",
            **({"cron_occurrence_id": "occurrence"} if occurrence else {}),
        },
    )
    with tracing_context(enabled=True, client=client):
        if occurrence:
            with pytest.raises(CronOwnerActionRequiredError, match="approve the gated work"):
                await runtime.invoke(request)
        else:
            result = await runtime.invoke(request)

    if occurrence:
        assert not graph.executed
        (root,) = [
            call.kwargs
            for call in client.create_run.call_args_list
            if call.kwargs["name"] == "talon_turn" and not call.kwargs.get("parent_run_id")
        ]
        assert any(
            call.kwargs.get("run_id") == root["id"]
            and "cron_stopped" in (call.kwargs.get("tags") or [])
            for call in client.update_run.call_args_list
        )
        return

    resume = cast(
        "dict[str, dict[str, list[dict[str, str]]]]",
        cast("Command", graph.calls[1][0]).resume,
    )
    auto_reject_message = (
        "Tool approval is unavailable for scheduled runs; skipped the gated tool call."
    )
    assert result.text == "denied"
    assert graph.executed is False
    assert resume["interrupt-1"]["decisions"] == [
        {
            "type": "reject",
            "message": auto_reject_message,
        }
    ]


def test_is_retryable_matches_known_transient_errors() -> None:
    errors = [
        StatusError(408),
        StatusError(429),
        StatusError(503),
        StatusError(529, "Overloaded"),
        StatusError(400, "maximum context length exceeded"),
        RuntimeError("failed to parse model response"),
        RuntimeError("invalid tool_call payload"),
        ConnectionError("connection reset by peer"),
        TimeoutError("operation timed out"),
        RuntimeError("service temporarily unavailable"),
    ]

    for error in errors:
        assert _is_retryable(error)


def test_is_retryable_matches_statusless_provider_overload_errors() -> None:
    """Providers that return HTTP 200 with an error body raise a bare ValueError.

    ``langchain_openai`` surfaces such bodies as ``ValueError(response["error"])``
    with no status attribute, so classification falls back to message markers.
    """
    errors = [
        ValueError(
            {
                "message": (
                    "We were unable to start processing your request within the "
                    "900-second timeout limit. Please try again later."
                )
            }
        ),
        RuntimeError("The server is overloaded. Please try again later."),
        RuntimeError("Overloaded"),
    ]

    for error in errors:
        assert _status_code(error) is None
        assert _is_retryable(error)


@pytest.mark.parametrize("sdk", ["anthropic", "openai"])
def test_is_retryable_matches_provider_sdk_transport_errors(sdk: str) -> None:
    """Provider SDKs raise their own transport errors, which are not `ConnectionError`s.

    Their default message is just "Connection error.", so no text marker catches them.
    """
    module = pytest.importorskip(sdk)
    request = httpx.Request("POST", "https://api.example.test")

    assert _is_retryable(module.APIConnectionError(request=request))
    assert _is_retryable(module.APITimeoutError(request=request))


def test_is_retryable_matches_transport_errors_by_class_name() -> None:
    """Detection must not depend on which provider packages are installed."""

    class APIConnectionError(Exception):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    assert _is_retryable(APITimeoutError("Connection error."))


def test_is_retryable_rejects_unrelated_context_and_client_errors() -> None:
    errors = [
        StatusError(400, "invalid request: unknown field"),
        StatusError(404, "not found"),
        StatusError(501, "not implemented"),
        RuntimeError("invalid context manager"),
        RuntimeError("missing context variable"),
        RuntimeError("invalid connection setting"),
        ValueError("timeout must be positive"),
    ]

    for error in errors:
        assert not _is_retryable(error)


def _tool_name(tool: object) -> str:
    name = getattr(tool, "name", None)
    if isinstance(name, str):
        return name
    function_name = getattr(tool, "__name__", None)
    if isinstance(function_name, str):
        return function_name
    msg = f"tool has no name: {tool!r}"
    raise AssertionError(msg)


def _talon_events(caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
    return [
        json.loads(message.removeprefix("talon_event "))
        for message in caplog.messages
        if message.startswith("talon_event ")
    ]


async def test_runtime_registers_clock_tool_without_web_or_cron_tools(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    graph = RecordingGraph()

    def fake_create_deep_agent(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return graph

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", fake_create_deep_agent)

    runtime = DeepAgentRuntime(
        model="test:model",
        cron_store=None,
        include_web_tools=False,
    )

    await runtime.start()

    names = {_tool_name(tool) for tool in captured["tools"]}
    assert "current_time" in names
    assert not names.intersection({"web_search", "fetch_url", "create_cron_job"})


async def test_stop_keeps_resources_open_while_a_worker_may_still_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class Checkpointer(InMemorySaver):
        def close(self) -> None:
            closed.append("closed")

    monkeypatch.setattr(
        "deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: RecordingGraph()
    )
    runtime = DeepAgentRuntime(
        model="test:model",
        checkpointer=Checkpointer(),
        include_web_tools=False,
        skills=(),
        memory=(),
    )
    await runtime.start()

    async def refuse(_owner: str | None = None) -> bool:
        return False

    async def accept(_owner: str | None = None) -> bool:
        return True

    monkeypatch.setattr(runtime.background, "cancel", refuse)

    with pytest.raises(RuntimeError, match="Background subagents did not stop"):
        await runtime.stop()

    # A worker outlived its wait, so it may still write: the saver stays open and
    # the graph stays bound rather than being torn down underneath it.
    assert closed == []
    assert runtime._graph is not None

    monkeypatch.setattr(runtime.background, "cancel", accept)
    await runtime.stop()

    assert closed == ["closed"]
    assert runtime._graph is None


async def test_missing_tool_node_is_reported_instead_of_silently_disabling_task_tools(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        "deepagents_talon.runtime.create_deep_agent", lambda **_kwargs: RecordingGraph()
    )
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
    )

    with caplog.at_level(logging.ERROR, logger="deepagents_talon.runtime"):
        await runtime.start()

    assert "exposes no tool node" in caplog.text
    assert runtime._attachments[0] == {"name": "main", "mode": "conversation", "tools": None}


async def test_agent_tools_inspection_does_not_block_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def create(**kwargs: Any) -> RecordingGraph:
        captured.update(kwargs)
        return RecordingGraph()

    def slow_resolve() -> list[Any]:
        time.sleep(0.2)
        return []

    monkeypatch.setattr("deepagents_talon.runtime.create_deep_agent", create)
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        load_subagents=slow_resolve,
        skills=(),
        memory=(),
    )
    await runtime.start()
    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    inspect = next(t for t in captured["tools"] if _tool_name(t) == "get_agent_tools")
    beat = asyncio.create_task(ticker())
    try:
        assert (await inspect.ainvoke({}))["worker"] == "worker"
    finally:
        beat.cancel()
        await asyncio.gather(beat, return_exceptions=True)
        await runtime.stop()

    assert ticks > 1


@pytest.mark.parametrize("separator", [",", ";", os.pathsep])
def test_split_path_env_trims_and_expands_entries(separator: str) -> None:
    raw = f"  ~/skills {separator} {separator} Users/john/skills/ {separator} "

    assert _split_path_env(raw) == [str(Path.home() / "skills"), "Users/john/skills"]


@pytest.mark.parametrize("raw", [None, "", "  ", ", ,", "; ;"])
def test_split_path_env_empty_entries(raw: str | None) -> None:
    assert _split_path_env(raw) == []


def test_split_path_env_separator_precedence() -> None:
    assert _split_path_env("first,second;third") == ["first,second", "third"]
    assert _split_path_env("first:second,third") == ["first:second", "third"]


def test_runtime_resolves_comma_separated_skills(tmp_path, monkeypatch, caplog) -> None:
    monkeypatch.chdir(tmp_path)
    shared = tmp_path / "shared"
    shared.mkdir()
    relative = Path("Users/john/.deepagents/talon-local/skills")
    relative.mkdir(parents=True)
    missing = tmp_path / "missing"
    file = tmp_path / "file"
    file.touch()
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path / "assistant",
        env={
            "DEEPAGENTS_TALON_SKILLS_DIRS": f" {shared}, {relative}/, {missing}, {file}, {shared}"
        },
    )

    with caplog.at_level(logging.WARNING, logger="deepagents_talon.runtime"):
        sources = runtime._resolve_skills()

    assert sources == [str(tmp_path / "assistant" / "skills"), str(shared), str(relative)]
    assert len(caplog.records) == 2
    assert str(missing) in caplog.text
    assert str(file) in caplog.text


def test_runtime_resolves_comma_separated_memory_files(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / "existing.md"
    existing.write_text("remember this", encoding="utf-8")
    new = Path("memory/new.md")
    runtime = DeepAgentRuntime(
        model="test:model",
        env={"DEEPAGENTS_TALON_MEMORY_PATHS": f" {existing}, {new}, "},
    )

    assert runtime._resolve_memory() == [str(existing), str(new)]
    assert existing.read_text(encoding="utf-8") == "remember this"
    assert new.is_file()
    assert new.read_text(encoding="utf-8") == ""


def test_split_path_env_preserves_absolute_and_relative_skills_paths() -> None:
    assert _split_path_env(
        "/Users/john/.agents/skills/,Users/john/.deepagents/talon-local/skills/"
    ) == ["/Users/john/.agents/skills", "Users/john/.deepagents/talon-local/skills"]


async def test_recovery_trace_has_named_root_and_conversation_metadata(monkeypatch) -> None:
    builder = StateGraph(MessagesState)
    builder.add_node("agent", lambda _state: {"messages": []})
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    with tracing_context(enabled=False):
        await graph.ainvoke(
            {"messages": [("user", "hello")]}, {"configurable": {"thread_id": "chat"}}
        )
    runtime = DeepAgentRuntime(
        model="test:model",
        include_web_tools=False,
        skills=(),
        memory=(),
        env={
            "AGENT_ASSISTANT_ID": "assistant",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "key",
        },
    )
    runtime._graph = graph
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    with tracing_context(enabled=True, client=client):
        await runtime.recover_interrupted("chat")

    await asyncio.to_thread(wait_for_all_tracers)
    runs = [call.kwargs for call in client.create_run.call_args_list]
    roots = [run for run in runs if not run.get("parent_run_id")]
    assert len(roots) == 1
    assert roots[0]["name"] == "talon_interrupt_recovery"
    assert set(roots[0]["tags"]) >= {
        "deepagents-talon",
        "assistant:assistant",
        "talon:interrupt-recovery",
    }
    assert roots[0]["extra"]["metadata"]["conversation_id"] == "chat"
    state = await graph.aget_state({"configurable": {"thread_id": "chat"}})
    assert state.values["messages"][-1].content.startswith("[SYSTEM] Task interrupted")


@pytest.mark.parametrize("tracing", [False, True])
@pytest.mark.parametrize("failures", [0, 2, 3])
async def test_retry_traces_group_attempts_by_final_outcome(monkeypatch, tracing, failures) -> None:
    attempts = 0
    sleep = Mock()

    async def backoff(delay):
        sleep(delay)

    async def respond(_state):
        nonlocal attempts
        attempts += 1
        if attempts <= failures:
            msg = f"connection reset {attempts}"
            raise ConnectionError(msg)
        return {"messages": [("assistant", "done")]}

    builder = StateGraph(MessagesState)
    builder.add_node("agent", respond)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    runtime = DeepAgentRuntime(
        model="test:model",
        max_retries=3,
        env={"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "key"} if tracing else {},
    )
    runtime._graph = builder.compile()
    client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    monkeypatch.setattr("deepagents_talon.runtime.asyncio.sleep", backoff)
    with tracing_context(
        enabled=tracing,
        client=client,
        tags=["deepagents-talon", "trigger:channel"],
        metadata={"conversation_id": "chat", "message_id": "message"},
    ):
        if failures == 3:
            with pytest.raises(ConnectionError, match="connection reset 3"):
                await runtime._invoke_payload_with_retries({}, "chat", None)
        else:
            state = await runtime._invoke_payload_with_retries({}, "chat", None)
            assert state["messages"][-1].content == "done"

    await asyncio.to_thread(wait_for_all_tracers)
    assert attempts == min(failures + 1, 3)
    assert [call.args[0] for call in sleep.call_args_list] == [1, 2][: attempts - 1]
    runs = [call.kwargs for call in client.create_run.call_args_list]
    if not tracing:
        assert not runs
        return
    roots = [run for run in runs if not run.get("parent_run_id")]
    assert len(roots) == 1
    root = roots[0]
    assert root["name"] == "talon_turn"
    assert set(root["tags"]) >= {"deepagents-talon", "trigger:channel"}
    assert root["extra"]["metadata"]["message_id"] == "message"
    children = [run for run in runs if run.get("parent_run_id") == root["id"]]
    assert len(children) == attempts
    assert {run["name"] for run in children} == {"LangGraph"}
    assert sorted(run["extra"]["metadata"]["retry_attempt"] for run in children) == list(
        range(1, attempts + 1)
    )
    final = next(
        call.kwargs
        for call in client.update_run.call_args_list
        if call.kwargs.get("run_id") == root["id"]
    )
    assert final["extra"]["metadata"]["retry_attempts"] == attempts - 1
    if failures == 3:
        assert "connection reset 3" in final["error"]
    else:
        assert not final.get("error")
        assert final["outputs"]["messages"][-1].content == "done"


@pytest.mark.parametrize("reason", [None, USER_INTERRUPTED])
async def test_cancelled_turn_closes_only_pending_model_run(
    monkeypatch, reason: str | None
) -> None:
    started = asyncio.Event()

    class BlockingChatModel(FakeListChatModel):
        async def _agenerate(self, *_args: object, **_kwargs: object) -> ChatResult:
            started.set()
            return await asyncio.Future["ChatResult"]()

    completed = FakeListChatModel(responses=["done"])
    pending = BlockingChatModel(responses=["unused"])

    async def respond(state: MessagesState, config: RunnableConfig) -> MessagesState:
        await completed.ainvoke(state["messages"], config)
        await pending.ainvoke(state["messages"], config)
        return state

    builder = StateGraph(MessagesState)
    builder.add_node("agent", respond)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    runtime = DeepAgentRuntime(
        model="test:model", env={"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "key"}
    )
    runtime._graph = builder.compile()
    client = Mock()
    feedback_client = Mock()
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: feedback_client)
    with tracing_context(enabled=True, client=client):
        task = asyncio.create_task(
            runtime._invoke_payload_with_retries({"messages": [("user", "hello")]}, "chat", None)
        )
        await started.wait()
        task.cancel(reason)
        with pytest.raises(asyncio.CancelledError) as caught:
            await task

    assert caught.value.args == ((reason,) if reason else ())
    await asyncio.to_thread(wait_for_all_tracers)
    runs = {call.kwargs["name"]: call.kwargs for call in client.create_run.call_args_list}
    for name, error in (
        ("FakeListChatModel", None),
        ("BlockingChatModel", reason or "CancelledError"),
    ):
        updates = [
            call.kwargs
            for call in client.update_run.call_args_list
            if call.kwargs["run_id"] == runs[name]["id"]
        ]
        (update,) = updates
        assert update["end_time"] >= runs[name]["start_time"]
        if error:
            assert error in update["error"]
        else:
            assert not update.get("error")
    if reason:
        feedback_client.create_feedback.assert_called_once_with(
            runs["talon_turn"]["id"], "user_interrupted", score=1
        )
    else:
        feedback_client.create_feedback.assert_not_called()


async def test_retry_preserves_checkpointed_user_message_and_completed_tool() -> None:
    actions: list[str] = []
    failed = False

    def model(state: MessagesState) -> dict[str, list[AIMessage]]:
        nonlocal failed
        if state["messages"][-1].type == "human":
            return {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "complete_action", "args": {}, "id": "action"}],
                    )
                ]
            }
        if not failed:
            failed = True
            msg = "connection reset by peer"
            raise ConnectionError(msg)
        return {"messages": [AIMessage(content="done")]}

    def complete_action() -> str:
        """Complete the requested action."""
        actions.append("completed")
        return "completed"

    builder = StateGraph(MessagesState)
    builder.add_node("model", model)
    builder.add_node("tools", ToolNode([complete_action]))
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", tools_condition)
    builder.add_edge("tools", "model")
    graph = builder.compile(checkpointer=InMemorySaver())
    runtime = DeepAgentRuntime(model="test:model", include_web_tools=False)
    runtime._graph = graph

    with tracing_context(enabled=False):
        request = AgentRequest(conversation_id="chat", text="perform action")
        result = await runtime._invoke_until_unblocked(request.text, request, None)
        state = await graph.aget_state({"configurable": {"thread_id": "chat"}})

    assert isinstance(result, dict)
    assert result["messages"][-1].content == "done"
    assert [m.content for m in state.values["messages"] if m.type == "human"] == ["perform action"]
    assert actions == ["completed"]


@pytest.mark.parametrize("text", ["blocked by gateway policies", "Blocked by Gateway Policies"])
def test_gateway_policy_429_is_not_retryable(text: str) -> None:
    assert not _is_retryable(StatusError(429, text))
    assert _is_retryable(StatusError(429, "rate limit exceeded"))
