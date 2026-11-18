"""Unit tests for Hooks v2 server-owned lifecycle integration."""

from __future__ import annotations

import json
import shlex
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, NotRequired
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import pytest
from deepagents import create_deep_agent
from deepagents.middleware import CompiledSubAgent, SubAgent
from deepagents.middleware._state import private_state_field_names
from langchain.agents import create_agent
from langchain.agents.middleware.types import AgentMiddleware, AgentState
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.agent import _should_interrupt_tool_call, create_cli_agent
from deepagents_code.approval_mode import ApprovalMode
from deepagents_code.hooks.client import fulfill_hook_invocation
from deepagents_code.hooks.interrupt import (
    HOOK_INVOCATION_INTERRUPT_TYPE,
    build_hook_interrupt_payload,
    build_hook_resume_value,
    is_hook_interrupt_payload,
    parse_hook_interrupt_payload,
    parse_hook_resume_value,
)
from deepagents_code.hooks.models.domain import (
    HookContext,
    HookDecision,
    HookEvent,
    HookInvocation,
    PermissionEffect,
    PostToolUseDecision,
    PostToolUseEvent,
    PostToolUseFailureDecision,
    PostToolUseFailureEvent,
    PreToolUseDecision,
    PreToolUseEvent,
    ToolCallData,
)
from deepagents_code.hooks.models.transport import (
    HookInvocationRequest,
    HookInvocationResponse,
)
from deepagents_code.hooks.runtime import HooksRuntime
from deepagents_code.hooks.server_middleware import (
    HookTransportInterruptError,
    ServerHooksMiddleware,
    ServerHooksState,
    _ask_permission_via_hitl,
    _denied_tool_message,
    _invocation_id,
    _invoke_hook,
    _session_gate,
    _SessionHookGate,
    _tool_result_error,
    operation_hook_responses,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain_core.language_models import LanguageModelInput
    from langchain_core.runnables import Runnable, RunnableConfig
    from langchain_core.tools import BaseTool


class _ReplayState(BaseModel):
    completed: bool


class _ToolCallingFakeChatModel(GenericFakeChatModel):
    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        _ = tools, tool_choice, kwargs
        return self


class _PublicHookState(AgentState[Any]):
    """Mirror of `ServerHooksState`'s keys *without* the privacy marker.

    Used only by the `CompiledSubAgent` fixtures below, which need to write the
    hook keys from outside the middleware. `_hook_state_keys` checks this mirror
    against `ServerHooksState` so it cannot silently drift.
    """

    _hooks_session_gate: NotRequired[_SessionHookGate | None]
    _hooks_stop_continuation_count: NotRequired[int]
    _hooks_pre_tool_outcomes: NotRequired[dict[str, Any]]
    _hooks_pending_post_tools: NotRequired[dict[str, int | None]]


def _hook_state_keys() -> frozenset[str]:
    """Return the private hook keys, asserting the local mirror matches."""
    private_fields = private_state_field_names(ServerHooksState)
    hook_keys = frozenset(name for name in private_fields if name.startswith("_hooks_"))
    mirrored = frozenset(_PublicHookState.__annotations__) & hook_keys
    assert mirrored == hook_keys, (
        f"_PublicHookState is missing hook keys {sorted(hook_keys - mirrored)}; "
        "update the fixture when ServerHooksState gains a private field."
    )
    return hook_keys


def _hook_state_subagent(*, name: str, content: str) -> CompiledSubAgent:
    """Subagent that writes every hook key directly as a compiled runnable.

    `CompiledSubAgent` is the weaker of the two outbound layers: a raw `SubAgent`
    also gets filtered by its own graph's output schema, so only this shape
    exercises `SubAgentMiddleware`'s explicit `private_state_keys` strip.
    """

    def finish(_state: _PublicHookState) -> dict[str, Any]:
        return {
            "_hooks_session_gate": {
                "snapshot_id": name,
                "events": frozenset({HookEvent.PRE_TOOL_USE.value}),
            },
            "_hooks_stop_continuation_count": 1,
            "_hooks_pre_tool_outcomes": {name: {"behavior": "none", "context": []}},
            "_hooks_pending_post_tools": {name: 1},
            "messages": [AIMessage(content=content)],
        }

    return CompiledSubAgent(
        name=name,
        description=f"Return {content}.",
        runnable=RunnableLambda(finish),
    )


def _real_hook_subagent(*, name: str, content: str, cwd: Path) -> SubAgent:
    """Subagent built the way production builds them, with its own hook middleware.

    This is the shape that actually triggered the reported crash: every real
    subagent carries `ServerHooksMiddleware`, whose `_after_model` writes
    `_hooks_pre_tool_outcomes` unconditionally -- even with no hooks configured --
    so two parallel `task` calls both write that channel in one step.
    """
    middleware: list[AgentMiddleware[Any, Any]] = [
        ServerHooksMiddleware(cwd=cwd, emit_stop=False)
    ]
    return SubAgent(
        name=name,
        description=f"Return {content}.",
        system_prompt=f"Say {content}.",
        model=_ToolCallingFakeChatModel(
            messages=iter([AIMessage(content=content)]),
        ),
        middleware=middleware,
    )


def test_task_omits_private_server_hook_state_from_subagent_update(
    tmp_path: Path,
) -> None:
    """A single `task` must not clobber the parent's hook state.

    One subagent cannot trip `InvalidUpdateError`, so this covers the silent half
    of the bug. Built through `create_deep_agent` so the private-key derivation in
    `deepagents.graph` is exercised rather than reimplemented.
    """
    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "description": "Run the child",
                                "subagent_type": "child",
                            },
                            "id": "call-child",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="parent complete"),
            ]
        )
    )
    agent = create_deep_agent(
        model=model,
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        subagents=[_hook_state_subagent(name="child", content="child complete")],
    )

    result = agent.invoke({"messages": [HumanMessage(content="delegate")]})

    assert "_hooks_pre_tool_outcomes" not in result
    assert "_hooks_stop_continuation_count" not in result
    tool_messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].content == "child complete"


@pytest.mark.parametrize("subagent_kind", ["compiled", "real"])
def test_parallel_tasks_do_not_merge_subagent_server_hook_state(
    tmp_path: Path,
    subagent_kind: str,
) -> None:
    """Two `task` calls completing in one step must not both write hook channels.

    Covers both subagent shapes: `compiled` writes the keys by hand and exercises
    `SubAgentMiddleware`'s strip, while `real` carries its own
    `ServerHooksMiddleware` and reproduces the production trigger
    (`_hooks_pre_tool_outcomes`, written unconditionally by `_after_model`).
    """
    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "task",
                            "args": {
                                "description": "Run the first child",
                                "subagent_type": "first",
                            },
                            "id": "call-first",
                            "type": "tool_call",
                        },
                        {
                            "name": "task",
                            "args": {
                                "description": "Run the second child",
                                "subagent_type": "second",
                            },
                            "id": "call-second",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="parent complete"),
            ]
        )
    )
    subagents: list[Any] = (
        [
            _hook_state_subagent(name="first", content="first complete"),
            _hook_state_subagent(name="second", content="second complete"),
        ]
        if subagent_kind == "compiled"
        else [
            _real_hook_subagent(name="first", content="first complete", cwd=tmp_path),
            _real_hook_subagent(name="second", content="second complete", cwd=tmp_path),
        ]
    )
    checkpointer = InMemorySaver()
    agent = create_deep_agent(
        model=model,
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        subagents=subagents,
        checkpointer=checkpointer,
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    result = agent.invoke(
        {"messages": [HumanMessage(content="run both children")]},
        config=config,
    )

    tool_messages = {
        message.tool_call_id: message.content
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    }
    assert tool_messages == {
        "call-first": "first complete",
        "call-second": "second complete",
    }
    state = agent.get_state(config).values
    assert "first" not in state.get("_hooks_pre_tool_outcomes", {})
    assert "second" not in state.get("_hooks_pre_tool_outcomes", {})
    assert "first" not in state.get("_hooks_pending_post_tools", {})
    assert "second" not in state.get("_hooks_pending_post_tools", {})
    assert "_hooks_stop_continuation_count" not in state


@pytest.mark.parametrize("resume_round_trip", [False, True])
def test_pretool_deny_blocks_tool_through_real_graph(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    resume_round_trip: bool,
) -> None:
    """A `deny` must survive the real node-to-node channel and block the tool.

    The other deny tests call `_after_model`/`wrap_tool_call` directly and copy the
    update between them by hand, so none of them would notice if the outcome stopped
    reaching the tools node. This drives a compiled graph instead, which is what
    marking the state private could plausibly have broken.
    """
    executed: list[str] = []

    @tool
    def danger(target: str) -> str:
        """Do something that hooks should be able to block."""
        executed.append(target)
        return f"ran on {target}"

    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "danger",
                            "args": {"target": "prod"},
                            "id": "call-danger",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="stopped"),
            ]
        )
    )

    def _deny(*_args: object, **_kwargs: object) -> PreToolUseDecision:
        return PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="deny", reason="blocked by policy"),
        )

    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        _deny,
    )
    agent = create_agent(
        model=model,
        tools=[danger],
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    context = CLIContextSchema(
        hooks_snapshot_id="snap",
        hooks_server_events=[HookEvent.PRE_TOOL_USE.value],
        thread_id="t1",
        approval_mode=ApprovalMode.MANUAL.value,
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}

    if resume_round_trip:
        # Prove the outcome survives a checkpoint round trip, not just one step.
        agent.invoke(
            {"messages": [HumanMessage(content="go")]},
            config=config,
            context=context,
        )
        result = agent.invoke(None, config=config, context=context)
    else:
        result = agent.invoke(
            {"messages": [HumanMessage(content="go")]},
            config=config,
            context=context,
        )

    assert executed == []
    denied = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(denied) == 1
    assert denied[0].status == "error"
    assert "blocked by policy" in str(denied[0].content)


@pytest.mark.filterwarnings(
    "ignore:`langchain.mcp` is in beta:langchain_core._api.LangChainBetaWarning"
)
@pytest.mark.parametrize("original_name", ["slack_send_message", "send_" + "x" * 100])
@pytest.mark.parametrize("hook_decision", ["allow", "deny", "none"])
async def test_headless_mcp_hooks_match_original_names_and_gate_calls(
    tmp_path: Path, original_name: str, hook_decision: str
) -> None:
    from mcp.types import Tool

    from deepagents_code.auto_mode import HeadlessMCPGuardMiddleware
    from deepagents_code.mcp_tools import _build_mcp_tool

    server = "slack"
    calls: list[str] = []
    payloads = tmp_path / "payloads.jsonl"
    wire_decision = "defer" if hook_decision == "none" else hook_decision
    output = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": wire_decision,
            }
        }
    )
    code = (
        "import json,sys; from pathlib import Path; "
        "data=json.load(sys.stdin); "
        f"p=Path({str(payloads)!r}); "
        "f=p.open('a'); f.write(json.dumps(data)+'\\n'); f.close(); "
        f"print({output!r})"
    )
    hook_command = f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": f"mcp__{server}__{original_name}",
                            "hooks": [{"type": "command", "command": hook_command}],
                        }
                    ]
                }
            }
        )
    )
    hooks = HooksRuntime.create(
        cwd=tmp_path, config_dir=config_dir, transcript_root=tmp_path / "transcripts"
    )
    mcp_tool = await _build_mcp_tool(
        mcp_tool=Tool(name=original_name, input_schema={"type": "object"}),
        server_name=server,
        client=MagicMock(),
    )

    async def execute() -> tuple[str, None]:  # noqa: RUF029
        calls.append("executed")
        return "sent", None

    mcp_tool.coroutine = execute
    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": mcp_tool.name, "args": {}, "id": "call-1"}],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    agent = create_agent(  # ty: ignore[no-matching-overload]
        model=model,
        tools=[mcp_tool],
        middleware=[
            HeadlessMCPGuardMiddleware({mcp_tool.name}),
            ServerHooksMiddleware(cwd=tmp_path, mcp_tools=[mcp_tool]),
        ],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    context = CLIContextSchema(
        hooks_snapshot_id=hooks.snapshot_id,
        hooks_server_events=[HookEvent.PRE_TOOL_USE.value],
        thread_id="headless",
        approval_mode=ApprovalMode.MANUAL.value,
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="send")]}, config=config, context=context
    )
    request = parse_hook_interrupt_payload(result["__interrupt__"][0].value)
    assert request is not None
    resume = await fulfill_hook_invocation(hooks, request)
    result = await agent.ainvoke(Command(resume=resume), config=config, context=context)
    assert not result.get("__interrupt__")
    assert [
        json.loads(line)["tool_name"] for line in payloads.read_text().splitlines()
    ] == [f"mcp__{server}__{original_name}"]
    assert calls == (["executed"] if hook_decision == "allow" else [])
    messages = [
        message for message in result["messages"] if isinstance(message, ToolMessage)
    ]
    assert len(messages) == 1
    assert messages[0].status == ("success" if hook_decision == "allow" else "error")


@pytest.mark.parametrize("failure", [False, True])
async def test_post_tool_hook_receives_original_mcp_identity(
    tmp_path: Path, failure: bool
) -> None:
    from langchain_core.tools import ToolException

    from deepagents_code.hooks.projection import project_hook_input

    original_name = "send_" + "x" * 100

    @tool
    def routed_tool() -> str:
        """Return or fail with a tool result."""
        if failure:
            message = "failed"
            raise ToolException(message)
        return "sent"

    routed_tool.name = "slack_send_abbreviated"
    routed_tool.handle_tool_error = True
    routed_tool.metadata = {
        "_deepagents_code_mcp_server": "slack",
        "_deepagents_code_mcp_tool": original_name,
    }
    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": routed_tool.name, "args": {}, "id": "call-1"}],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    agent = create_agent(
        model=model,
        tools=[routed_tool],
        middleware=[ServerHooksMiddleware(cwd=tmp_path, mcp_tools=[routed_tool])],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    event_kind = HookEvent.POST_TOOL_USE_FAILURE if failure else HookEvent.POST_TOOL_USE
    context = CLIContextSchema(
        hooks_snapshot_id="snap", hooks_server_events=[event_kind.value]
    )
    config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="send")]}, config=config, context=context
    )
    request = parse_hook_interrupt_payload(result["__interrupt__"][0].value)
    assert request is not None
    assert request.invocation.event.event is event_kind
    projected = project_hook_input(
        request.invocation, transcript_path=tmp_path / "transcript"
    )
    assert projected.model_dump()["tool_name"] == f"mcp__slack__{original_name}"
    decision = (
        PostToolUseFailureDecision(event=HookEvent.POST_TOOL_USE_FAILURE)
        if failure
        else PostToolUseDecision(event=HookEvent.POST_TOOL_USE)
    )
    response = HookInvocationResponse(
        protocol_version=1,
        invocation_id=request.invocation_id,
        snapshot_id="snap",
        decision=decision,
    )
    result = await agent.ainvoke(
        Command(resume=build_hook_resume_value(response)),
        config=config,
        context=context,
    )
    assert not result.get("__interrupt__")


async def test_post_tool_resumes_do_not_reexecute_parallel_tools(
    tmp_path: Path,
) -> None:
    executed: list[str] = []

    @tool
    def side_effect(value: str) -> str:
        """Record one visible side effect."""
        executed.append(value)
        return f"recorded {value}"

    tool_calls = [
        {
            "name": "side_effect",
            "args": {"value": value},
            "id": f"call-{value}",
            "type": "tool_call",
        }
        for value in ("first", "second")
    ]
    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=tool_calls),
                AIMessage(content="done"),
            ]
        )
    )
    agent = create_agent(
        model=model,
        tools=[side_effect],
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    context = CLIContextSchema(
        hooks_snapshot_id="snap",
        hooks_server_events=[HookEvent.POST_TOOL_USE.value],
        thread_id="thread-post-tool",
        approval_mode=ApprovalMode.MANUAL.value,
    )
    config: RunnableConfig = {"configurable": {"thread_id": "thread-post-tool"}}

    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="run both")]},
        config=config,
        context=context,
    )

    assert sorted(executed) == ["first", "second"]
    assert "_hooks_pending_post_tools" not in result
    checkpoint = agent.get_state(config).values
    assert checkpoint["_hooks_pending_post_tools"].keys() == {
        "call-first",
        "call-second",
    }
    invoked: set[str] = set()
    while result.get("__interrupt__"):
        pending = result["__interrupt__"][0]
        request = parse_hook_interrupt_payload(pending.value)
        assert request is not None
        event = request.invocation.event
        assert isinstance(event, PostToolUseEvent)
        assert event.duration_ms is not None
        invoked.add(event.call.id)
        response = HookInvocationResponse(
            protocol_version=1,
            invocation_id=request.invocation_id,
            snapshot_id=request.snapshot_id,
            decision=PostToolUseDecision(
                event=HookEvent.POST_TOOL_USE,
                feedback=[f"reviewed {event.call.id}"],
            ),
        )
        result = await agent.ainvoke(
            Command(resume=build_hook_resume_value(response)),
            config=config,
            context=context,
        )
        assert sorted(executed) == ["first", "second"]

    assert invoked == {"call-first", "call-second"}
    tool_results = {
        message.tool_call_id: str(message.content)
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    }
    for value in ("first", "second"):
        assert f"recorded {value}" in tool_results[f"call-{value}"]
        assert f"reviewed call-{value}" in tool_results[f"call-{value}"]
    assert agent.get_state(config).values.get("_hooks_pending_post_tools") == {}


@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize(
    "resume_context", ["missing", "snapshot", "events", "matching"]
)
async def test_pre_tool_resume_requires_original_hook_context(
    tmp_path: Path, async_mode: bool, resume_context: str
) -> None:
    executed: list[str] = []

    @tool
    def side_effect() -> str:
        """Record a visible side effect."""
        executed.append("called")
        return "done"

    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "side_effect", "args": {}, "id": "call-1"}],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    agent = create_agent(
        model=model,
        tools=[side_effect],
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "gate-resume"}}
    context = CLIContextSchema(
        hooks_snapshot_id="snap",
        hooks_server_events=[HookEvent.PRE_TOOL_USE.value, HookEvent.PRE_COMPACT.value],
    )

    async def invoke(
        value: dict[str, list[HumanMessage]] | Command,
        ctx: CLIContextSchema | None,
    ) -> dict[str, Any]:
        if async_mode:
            return await agent.ainvoke(value, config=config, context=ctx)
        return agent.invoke(value, config=config, context=ctx)

    result = await invoke({"messages": [HumanMessage(content="run tool")]}, context)
    request = parse_hook_interrupt_payload(result["__interrupt__"][0].value)
    assert request is not None
    assert not executed
    response = HookInvocationResponse(
        protocol_version=1,
        invocation_id=request.invocation_id,
        snapshot_id=request.snapshot_id,
        decision=PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="deny", reason="blocked"),
        ),
    )
    resumed_context = CLIContextSchema(
        hooks_snapshot_id="other" if resume_context == "snapshot" else "snap",
        hooks_server_events=(
            [HookEvent.PRE_COMPACT.value]
            if resume_context == "events"
            else list(reversed(context.hooks_server_events))
        ),
    )
    command = Command(resume=build_hook_resume_value(response))
    if resume_context == "matching":
        result = await invoke(command, resumed_context)
        assert any(
            isinstance(message, ToolMessage) and "blocked" in str(message.content)
            for message in result["messages"]
        )
    else:
        with pytest.raises(RuntimeError, match=r"hooks_snapshot_id.*every resume"):
            await invoke(
                command, None if resume_context == "missing" else resumed_context
            )
    assert not executed


@pytest.mark.parametrize("initial_hooks", [False, True])
async def test_hook_free_turn_after_completed_turn(
    tmp_path: Path, initial_hooks: bool
) -> None:
    executed: list[str] = []

    @tool
    def side_effect() -> str:
        """Record a visible side effect."""
        executed.append("called")
        return "done"

    model = _ToolCallingFakeChatModel(
        messages=iter(
            [
                AIMessage(content="first turn complete"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "side_effect", "args": {}, "id": "call-1"}],
                ),
                AIMessage(content="second turn complete"),
            ]
        )
    )
    agent = create_agent(
        model=model,
        tools=[side_effect],
        middleware=[ServerHooksMiddleware(cwd=tmp_path)],
        context_schema=CLIContextSchema,
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "fresh-turn"}}
    context = CLIContextSchema(
        hooks_snapshot_id="snap",
        hooks_server_events=[HookEvent.PRE_TOOL_USE.value],
    )
    await agent.ainvoke(
        {"messages": [HumanMessage(content="first turn")]},
        config=config,
        context=context if initial_hooks else None,
    )
    result = await agent.ainvoke(
        {"messages": [HumanMessage(content="run tool without hooks")]}, config=config
    )
    assert "__interrupt__" not in result
    assert executed == ["called"]


def _request(event: PreToolUseEvent | None = None) -> HookInvocationRequest:
    invocation = HookInvocation(
        context=HookContext(
            thread_id="thread-1",
            cwd=Path("/tmp"),
            approval_mode=ApprovalMode.MANUAL,
        ),
        event=event
        or PreToolUseEvent(
            event=HookEvent.PRE_TOOL_USE,
            call=ToolCallData(id="call-1", name="execute", args={"command": "ls"}),
        ),
    )
    return HookInvocationRequest(
        protocol_version=1,
        invocation_id=uuid4(),
        snapshot_id="snapshot-1",
        run_id="run-1",
        invocation=invocation,
        deadline=datetime(2026, 7, 23, tzinfo=UTC),
    )


def test_hook_interrupt_payload_round_trip() -> None:
    request = _request()
    payload = build_hook_interrupt_payload(request)

    assert payload["type"] == HOOK_INVOCATION_INTERRUPT_TYPE
    assert is_hook_interrupt_payload(payload)
    assert parse_hook_interrupt_payload(payload) == request
    assert parse_hook_interrupt_payload({"type": "ask_user"}) is None


def test_hook_resume_value_validates_identity() -> None:
    request = _request()
    response = HookInvocationResponse(
        protocol_version=1,
        invocation_id=request.invocation_id,
        snapshot_id=request.snapshot_id,
        decision=PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="allow"),
        ),
    )
    resume = build_hook_resume_value(response)
    parsed = parse_hook_resume_value(
        resume,
        invocation_id=request.invocation_id,
        snapshot_id=request.snapshot_id,
    )
    assert parsed == response

    with pytest.raises(ValueError, match="invocation_id mismatch"):
        parse_hook_resume_value(
            resume,
            invocation_id=uuid4(),
            snapshot_id=request.snapshot_id,
        )


def test_operation_hook_transport_requests_then_consumes_response() -> None:
    """HTTP operations replay a deterministic hook from supplied responses."""
    request = _request()
    event = request.invocation.event
    assert isinstance(event, PreToolUseEvent)
    gate = _session_gate(
        {
            "hooks_snapshot_id": request.snapshot_id,
            "hooks_server_events": [HookEvent.PRE_TOOL_USE.value],
        }
    )
    assert gate is not None

    with (
        operation_hook_responses({}),
        pytest.raises(HookTransportInterruptError) as exc_info,
    ):
        _invoke_hook(
            request.invocation.context,
            event,
            gate=gate,
            config={"configurable": {"thread_id": "thread-1"}},
            deadline=timedelta(seconds=1),
        )

    pending = exc_info.value.request
    resume = build_hook_resume_value(
        HookInvocationResponse(
            protocol_version=1,
            invocation_id=pending.invocation_id,
            snapshot_id=pending.snapshot_id,
            decision=PreToolUseDecision(
                event=HookEvent.PRE_TOOL_USE,
                permission=PermissionEffect(behavior="allow"),
            ),
        )
    )
    with operation_hook_responses({str(pending.invocation_id): resume}):
        decision = _invoke_hook(
            request.invocation.context,
            event,
            gate=gate,
            config={"configurable": {"thread_id": "thread-1"}},
            deadline=timedelta(seconds=1),
        )

    assert isinstance(decision, PreToolUseDecision)
    assert decision.permission.behavior == "allow"


def _invoke_pre_tool_hook(
    monkeypatch: pytest.MonkeyPatch,
    request: HookInvocationRequest,
    resume: object,
) -> HookDecision:
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware.interrupt", lambda _payload: resume
    )
    event = request.invocation.event
    assert isinstance(event, PreToolUseEvent)
    gate = _session_gate(
        {
            "hooks_snapshot_id": request.snapshot_id,
            "hooks_server_events": [HookEvent.PRE_TOOL_USE.value],
        }
    )
    assert gate is not None
    return _invoke_hook(
        request.invocation.context,
        event,
        gate=gate,
        config={"configurable": {"thread_id": request.invocation.context.thread_id}},
        deadline=timedelta(seconds=1),
    )


def test_malformed_hook_resume_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    decision = _invoke_pre_tool_hook(monkeypatch, _request(), {"invalid": True})

    assert isinstance(decision, PreToolUseDecision)
    assert decision.permission.behavior == "none"
    assert [item.code for item in decision.diagnostics] == ["invalid_resume"]


def test_mismatched_hook_resume_stays_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A well-formed response for another request must not fail open."""
    request = _request()
    resume = build_hook_resume_value(
        HookInvocationResponse(
            protocol_version=1,
            invocation_id=uuid4(),
            snapshot_id=request.snapshot_id,
            decision=PreToolUseDecision(
                event=HookEvent.PRE_TOOL_USE,
                permission=PermissionEffect(behavior="allow"),
            ),
        )
    )

    with pytest.raises(ValueError, match="invocation_id mismatch"):
        _invoke_pre_tool_hook(monkeypatch, request, resume)


def test_real_checkpointer_resume_replays_stable_hook_identity() -> None:
    context = HookContext(
        thread_id="thread-1",
        cwd=Path("/tmp"),
        approval_mode=ApprovalMode.MANUAL,
        prompt_id=uuid4(),
    )
    event = PreToolUseEvent(
        event=HookEvent.PRE_TOOL_USE,
        call=ToolCallData(id="call-1", name="execute", args={"command": "ls"}),
    )
    gate = _session_gate(
        {
            "hooks_snapshot_id": "snapshot-1",
            "hooks_server_events": [HookEvent.PRE_TOOL_USE.value],
        }
    )
    assert gate is not None

    def invoke_hook(state: _ReplayState) -> dict[str, bool]:
        assert state.completed is False
        decision = _invoke_hook(
            context,
            event,
            gate=gate,
            config={"configurable": {"thread_id": "thread-1"}},
            deadline=timedelta(minutes=1),
        )
        assert isinstance(decision, PreToolUseDecision)
        return {"completed": decision.permission.behavior == "allow"}

    builder = StateGraph(_ReplayState)
    builder.add_node("hook", invoke_hook)
    builder.add_edge(START, "hook")
    graph = builder.compile(checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": "thread-1"}}

    interrupted = graph.invoke(_ReplayState(completed=False), config)
    pending = interrupted["__interrupt__"][0]
    request = parse_hook_interrupt_payload(pending.value)
    assert request is not None
    response = HookInvocationResponse(
        protocol_version=1,
        invocation_id=request.invocation_id,
        snapshot_id=request.snapshot_id,
        decision=PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="allow"),
        ),
    )

    resumed = graph.invoke(Command(resume=build_hook_resume_value(response)), config)

    assert resumed["completed"] is True


def test_invocation_id_separates_turns_that_reuse_a_tool_call_id() -> None:
    """A tool-call id reused by a later turn must not inherit its decision.

    The fulfillment ledger caches completed responses by
    `(snapshot_id, invocation_id)`, so colliding ids would replay the earlier
    allow/block without running the hook.
    """
    event = PreToolUseEvent(
        event=HookEvent.PRE_TOOL_USE,
        call=ToolCallData(id="call-1", name="execute", args={"command": "ls"}),
    )

    def context_for_turn(prompt_id: UUID | None) -> HookContext:
        return HookContext(
            thread_id="thread-1",
            cwd=Path("/tmp"),
            approval_mode=ApprovalMode.MANUAL,
            prompt_id=prompt_id,
        )

    first_turn = context_for_turn(uuid4())
    second_turn = context_for_turn(uuid4())

    first = _invocation_id(snapshot_id="snapshot-1", context=first_turn, event=event)
    replayed = _invocation_id(snapshot_id="snapshot-1", context=first_turn, event=event)
    second = _invocation_id(snapshot_id="snapshot-1", context=second_turn, event=event)

    assert replayed == first
    assert second != first


def test_denied_tool_message_for_deny() -> None:
    call = ToolCallData(id="c1", name="execute", args={})
    denied = _denied_tool_message(
        call, PermissionEffect(behavior="deny", reason="nope")
    )
    assert isinstance(denied, ToolMessage)
    assert denied.status == "error"
    assert "nope" in str(denied.content)


def _multi_result_command() -> Command[Any]:
    return Command(
        update={
            "messages": [
                ToolMessage(content="mine", name="execute", tool_call_id="c1"),
                ToolMessage(
                    content="theirs",
                    name="execute",
                    tool_call_id="c2",
                    status="error",
                ),
            ]
        }
    )


def test_tool_result_error_ignores_unrelated_failure() -> None:
    result = _multi_result_command()

    assert (
        _tool_result_error(result, ToolCallData(id="c1", name="execute", args={}))
        is None
    )
    assert (
        _tool_result_error(
            result,
            ToolCallData(id="c2", name="execute", args={}),
        )
        == "theirs"
    )


def test_failed_execute_routes_to_post_tool_use_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = ServerHooksMiddleware(cwd=Path("/tmp"))
    result = ToolMessage(
        content="[Command failed with exit code 42]",
        name="execute",
        tool_call_id="c1",
        artifact={"exit_code": 42},
        status="success",
    )
    invoke = MagicMock(
        return_value=PostToolUseFailureDecision(
            event=HookEvent.POST_TOOL_USE_FAILURE,
        )
    )
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        invoke,
    )

    updated = middleware._maybe_post_tool_use(
        ToolCallData(id="c1", name="execute", args={}),
        HookContext(
            thread_id="thread-1",
            cwd=Path("/tmp"),
            approval_mode=ApprovalMode.MANUAL,
        ),
        {"snapshot_id": "snap", "events": frozenset({"PostToolUseFailure"})},
        {"configurable": {"thread_id": "thread-1"}},
        result,
        5,
    )

    assert updated is result
    event = invoke.call_args.args[1]
    assert isinstance(event, PostToolUseFailureEvent)
    assert event.error == "Command exited with non-zero status code 42"
    assert event.duration_ms == 5


def _pre_tool_runtime() -> MagicMock:
    runtime = MagicMock()
    runtime.context = {
        "hooks_snapshot_id": "snap",
        "hooks_server_events": ["PreToolUse"],
        "thread_id": "thread-1",
        "approval_mode": "manual",
    }
    return runtime


def _pre_tool_state() -> ServerHooksState:
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute",
                        "args": {"command": "ls"},
                        "id": "call-1",
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


def _tool_request(state: ServerHooksState, runtime: MagicMock) -> MagicMock:
    request = MagicMock()
    request.state = state
    request.runtime = runtime
    request.tool = None
    request.tool_call = {
        "name": "execute",
        "args": {"command": "ls"},
        "id": "call-1",
        "type": "tool_call",
    }
    return request


def test_pre_tool_allow_bypasses_hitl_and_preserves_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = ServerHooksMiddleware(cwd=Path("/tmp"))
    runtime = _pre_tool_runtime()
    state = _pre_tool_state()
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        lambda *_args, **_kwargs: PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="allow"),
            context=["hook context"],
        ),
    )

    update = middleware._after_model(state, runtime)
    state["_hooks_pre_tool_outcomes"] = update["_hooks_pre_tool_outcomes"]
    request = _tool_request(state, runtime)
    handler = MagicMock(
        return_value=ToolMessage(
            content="ran",
            name="execute",
            tool_call_id="call-1",
        )
    )

    assert _should_interrupt_tool_call(request) is False
    result = middleware.wrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    assert "hook context" in str(result.content)
    handler.assert_called_once_with(request)


def test_server_pre_tool_node_runs_before_stock_hitl(tmp_path: Path) -> None:
    model = GenericFakeChatModel(messages=iter([AIMessage(content="done")]))
    model.profile = {"max_input_tokens": 200000}
    graph, _backend = create_cli_agent(
        model,
        "hooks-order-test",
        cwd=tmp_path,
        enable_memory=False,
        enable_skills=False,
        enable_shell=False,
    )
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}

    assert ("model", "ServerHooksMiddleware.after_model") in edges
    assert (
        "ServerHooksMiddleware.after_model",
        "HumanInTheLoopMiddleware.after_model",
    ) in edges


def test_pre_tool_ask_reaches_hitl_before_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = ServerHooksMiddleware(cwd=Path("/tmp"))
    runtime = _pre_tool_runtime()
    state = _pre_tool_state()
    order: list[str] = []

    def invoke(*_args: object, **_kwargs: object) -> PreToolUseDecision:
        order.append("hook")
        return PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="ask", reason="review"),
        )

    def ask(*_args: object, **_kwargs: object) -> None:
        order.append("hitl")

    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        invoke,
    )
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._ask_permission_via_hitl",
        ask,
    )

    update = middleware._after_model(state, runtime)
    state["_hooks_pre_tool_outcomes"] = update["_hooks_pre_tool_outcomes"]
    request = _tool_request(state, runtime)

    assert order == ["hook", "hitl"]
    assert _should_interrupt_tool_call(request) is False


def test_pre_tool_deny_skips_hitl_and_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware = ServerHooksMiddleware(cwd=Path("/tmp"))
    runtime = _pre_tool_runtime()
    state = _pre_tool_state()
    ask = MagicMock()
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        lambda *_args, **_kwargs: PreToolUseDecision(
            event=HookEvent.PRE_TOOL_USE,
            permission=PermissionEffect(behavior="deny", reason="blocked"),
        ),
    )
    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._ask_permission_via_hitl",
        ask,
    )

    update = middleware._after_model(state, runtime)
    state["_hooks_pre_tool_outcomes"] = update["_hooks_pre_tool_outcomes"]
    request = _tool_request(state, runtime)
    handler = MagicMock()

    assert _should_interrupt_tool_call(request) is False
    result = middleware.wrap_tool_call(request, handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "blocked" in str(result.content)
    ask.assert_not_called()
    handler.assert_not_called()


def test_ask_permission_via_hitl_approve(monkeypatch: pytest.MonkeyPatch) -> None:
    call = ToolCallData(id="c1", name="execute", args={"command": "ls"})

    def _fake_interrupt(payload: object) -> dict[str, object]:
        assert isinstance(payload, dict)
        # ACP clients pair the approval with the rendered tool call by this id.
        requests = payload.get("action_requests")
        assert isinstance(requests, list)
        request = requests[0]
        assert isinstance(request, dict)
        assert request.get("tool_call_id") == "c1"
        return {"decisions": [{"type": "approve"}]}

    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware.interrupt",
        _fake_interrupt,
    )
    assert (
        _ask_permission_via_hitl(call, PermissionEffect(behavior="ask", reason="sure?"))
        is None
    )


def test_ask_permission_via_hitl_reject(monkeypatch: pytest.MonkeyPatch) -> None:
    call = ToolCallData(id="c1", name="execute", args={})

    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware.interrupt",
        lambda _payload: {"decisions": [{"type": "reject", "message": "no"}]},
    )
    blocked = _ask_permission_via_hitl(call, PermissionEffect(behavior="ask"))
    assert isinstance(blocked, ToolMessage)
    assert blocked.status == "error"
    assert "no" in str(blocked.content)


def test_subagent_start_deny_returns_error_tool_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.hooks.models.domain import SubagentStartDecision

    middleware = ServerHooksMiddleware(cwd=Path("/tmp"))
    request = MagicMock()
    request.tool_call = {
        "name": "task",
        "args": {"subagent_type": "researcher", "description": "go"},
        "id": "call-1",
        "type": "tool_call",
    }
    request.tool = None
    request.state = {}
    request.runtime.context = {
        "hooks_snapshot_id": "snap",
        "hooks_server_events": ["SubagentStart"],
        "thread_id": "t1",
        "approval_mode": "manual",
    }
    request.runtime.config = {"configurable": {"thread_id": "t1"}}

    monkeypatch.setattr(
        "deepagents_code.hooks.server_middleware._invoke_hook",
        lambda *_args, **_kwargs: SubagentStartDecision(
            event=HookEvent.SUBAGENT_START,
            continue_processing=False,
            stop_reason="no subagents",
        ),
    )

    handler = MagicMock()
    blocked = middleware.wrap_tool_call(request, handler)
    assert isinstance(blocked, ToolMessage)
    assert blocked.status == "error"
    assert "no subagents" in str(blocked.content)
    handler.assert_not_called()


async def test_fulfill_hook_invocation_runs_engine(tmp_path: Path) -> None:
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "hooks.json").write_text('{"hooks":{}}', encoding="utf-8")
    runtime = HooksRuntime.create(
        cwd=tmp_path,
        config_dir=config_dir,
        transcript_root=tmp_path / "transcripts",
    )
    request = _request()
    request = request.model_copy(update={"snapshot_id": runtime.snapshot_id})

    resume = await fulfill_hook_invocation(runtime, request)
    response = parse_hook_resume_value(
        resume,
        invocation_id=request.invocation_id,
        snapshot_id=runtime.snapshot_id,
    )
    assert isinstance(response.decision, PreToolUseDecision)
    assert response.decision.permission.behavior in {"allow", "none"}


class TestAskDecisionInServerOperation:
    """`ask` cannot prompt on the server-operation path, so it fails closed."""

    @staticmethod
    def _ask_call() -> tuple[ToolCallData, PermissionEffect]:
        """Build a compaction call and an `ask` permission for it."""
        call = ToolCallData(
            id="call-1", name="compact_conversation", args={"force": True}
        )
        return call, PermissionEffect(behavior="ask", reason="please confirm")

    def test_ask_denies_instead_of_raising_a_scratchpad_keyerror(self) -> None:
        """In operation mode there is no Pregel task for `interrupt()` to use.

        Without this branch `interrupt()` raises `KeyError` on LangGraph's
        internal scratchpad config key, which the compaction chain's broad
        handler turns into "Offload hooks failed: KeyError: ...".
        """
        from deepagents_code.hooks.server_middleware import (
            _ask_permission_via_hitl,
            operation_hook_responses,
        )

        call, permission = self._ask_call()
        with operation_hook_responses({}):
            blocked = _ask_permission_via_hitl(call, permission)

        assert blocked is not None
        assert blocked.status == "error"
        assert "cannot prompt for approval" in str(blocked.content)
        assert "compact_conversation" in str(blocked.content)
