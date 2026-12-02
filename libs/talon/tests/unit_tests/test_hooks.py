"""Exercise shared hooks through real Talon graphs without a model service."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from deepagents_code.hooks.loading import load_hooks_config
from deepagents_code.hooks.models.domain import (
    ApprovalMode,
    HookContext,
    HookEvent,
    HookInvocation,
    UserPromptSubmitEvent,
)
from deepagents_talon.hooks import ACTIVE_HOOKS, TalonHooks
from deepagents_talon.interfaces import AgentRequest, ToolApprovalRequest
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import _compile_fresh

if TYPE_CHECKING:
    from deepagents_talon.interfaces import ToolApprovalDecision


class ToolModel(FakeMessagesListChatModel):
    def bind_tools(self, _tools: object, **_kwargs: object) -> ToolModel:
        return self


def configure_hooks(
    home: Path,
    events: list[str],
    response: dict[str, object] | None = None,
    *,
    matcher: str = "Bash",
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    script = home / "hook.py"
    script.write_text(
        "import json, sys\n"
        "with open(sys.argv[1], 'a') as log:\n"
        "    log.write(json.dumps(json.load(sys.stdin)) + '\\n')\n"
        "print(sys.argv[2])\n"
    )
    log = home / "events.jsonl"
    command = shlex.join([sys.executable, str(script), str(log), json.dumps(response or {})])
    (home / "hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    event: [
                        {
                            **({"matcher": matcher} if event != "Stop" else {}),
                            "hooks": [{"type": "command", "command": command}],
                        }
                    ]
                    for event in events
                }
            }
        )
    )
    return log


def make_runtime(
    home: Path, monkeypatch: pytest.MonkeyPatch, *, command: str = "printf original"
) -> DeepAgentRuntime:
    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "execute", "args": {"command": command}, "id": "shell"}],
            ),
            AIMessage(content="done"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    return DeepAgentRuntime(
        model="test:hooks",
        assistant_dir=home,
        include_web_tools=False,
        skills=(),
        memory=(),
        max_retries=1,
        env={"DEEPAGENTS_TALON_WORKSPACE": str(home)},
    )


async def tool_results(runtime: DeepAgentRuntime, thread_id: str = "chat") -> list[ToolMessage]:
    state = await runtime._graph.aget_state({"configurable": {"thread_id": thread_id}})
    return [message for message in state.values["messages"] if isinstance(message, ToolMessage)]


async def test_tool_and_stop_hooks_receive_wire_payloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = configure_hooks(tmp_path, ["PreToolUse", "PostToolUse", "Stop"])
    target = tmp_path / "effect"
    command = "echo original | tee -a " + shlex.quote(str(target))
    runtime = make_runtime(tmp_path, monkeypatch, command=command)
    await runtime.start()
    result = await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert result.text == "done"
    assert [event["hook_event_name"] for event in events] == ["PreToolUse", "PostToolUse", "Stop"]
    assert events[0]["tool_name"] == "Bash"
    assert events[0]["tool_input"]["command"] == command
    assert {event["session_id"] for event in events} == {"chat"}
    assert all(event["transcript_path"] for event in events)
    assert "original" in (await tool_results(runtime))[0].content
    assert target.read_text() == "original\n"


async def test_pre_tool_hook_can_block_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}},
    )
    target = tmp_path / "effect"
    runtime = make_runtime(tmp_path, monkeypatch, command=shlex.join(["touch", str(target)]))
    snapshot = runtime.approval_store.ensure()
    runtime.approval_store.update({"execute": True}, snapshot.revision)
    approvals: list[ToolApprovalRequest] = []

    async def decide(request: ToolApprovalRequest) -> ToolApprovalDecision:
        approvals.append(request)
        return "approve"

    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run", approval_handler=decide))

    assert approvals == []
    assert not target.exists()
    assert (await tool_results(runtime))[0].status == "error"


@pytest.mark.parametrize("decision", ["approve", "reject"])
@pytest.mark.parametrize("obsolete_value", ["", " , ", "bash, execute,custom/mcp"])
async def test_hook_allow_does_not_bypass_talon_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decision: ToolApprovalDecision,
    obsolete_value: str,
) -> None:
    log = configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}},
    )
    target = tmp_path / "effect"
    runtime = make_runtime(tmp_path, monkeypatch, command=shlex.join(["touch", str(target)]))
    runtime.env.update(
        {
            "DEEPAGENTS_TALON_INTERRUPT_ON_TOOLS": obsolete_value,
            "DEEPAGENTS_TALON_MCP_CONFIG_AUTO_APPROVE": "true",
        }
    )
    snapshot = runtime.approval_store.ensure()
    runtime.approval_store.update({"execute": True}, snapshot.revision)
    approvals: list[ToolApprovalRequest] = []

    async def decide(request: ToolApprovalRequest) -> ToolApprovalDecision:
        assert log.exists()
        assert len(log.read_text().splitlines()) == 1
        approvals.append(request)
        return decision

    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run", approval_handler=decide))

    assert len(approvals) == 1
    assert approvals[0].action_requests[0]["name"] == "execute"
    assert target.exists() is (decision == "approve")
    assert len(log.read_text().splitlines()) == 1


async def test_hook_denial_does_not_skip_approval_for_other_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}},
    )
    blocked = tmp_path / "blocked"
    allowed = tmp_path / "allowed"
    runtime = make_runtime(tmp_path, monkeypatch)
    model = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "execute",
                        "args": {"command": shlex.join(["touch", str(blocked)])},
                        "id": "blocked",
                    },
                    {
                        "name": "write_file",
                        "args": {"file_path": str(allowed), "content": "approved"},
                        "id": "allowed",
                    },
                ],
            ),
            AIMessage(content="done"),
        ]
    )
    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: model)
    snapshot = runtime.approval_store.ensure()
    runtime.approval_store.update({"execute": True, "write_file": True}, snapshot.revision)
    approvals: list[ToolApprovalRequest] = []

    async def decide(request: ToolApprovalRequest) -> ToolApprovalDecision:
        approvals.append(request)
        return "approve"

    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run", approval_handler=decide))
    assert [action["name"] for request in approvals for action in request.action_requests] == [
        "write_file"
    ]
    assert not blocked.exists()
    assert allowed.read_text() == "approved"


async def test_post_failure_hook_receives_failed_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = configure_hooks(tmp_path, ["PostToolUseFailure"])
    runtime = make_runtime(tmp_path, monkeypatch, command="exit 1")
    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert [event["hook_event_name"] for event in events] == ["PostToolUseFailure"]


async def test_workspace_hooks_are_not_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = configure_hooks(tmp_path / ".deepagents", ["PreToolUse"])
    configure_hooks(tmp_path, [])
    runtime = make_runtime(tmp_path, monkeypatch)
    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    assert not log.exists()
    assert "original" in (await tool_results(runtime))[0].content


@pytest.mark.parametrize("target_dir", ["workspace/.deepagents", "outside"])
async def test_symlinked_home_hooks_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_dir: str
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    source = tmp_path / target_dir
    log = configure_hooks(source, ["PreToolUse"])
    (home / "hooks.json").symlink_to(source / "hooks.json")
    runtime = make_runtime(home, monkeypatch)
    runtime.env["DEEPAGENTS_TALON_WORKSPACE"] = str(tmp_path / "workspace")
    (tmp_path / "workspace").mkdir(exist_ok=True)
    await runtime.start()

    with pytest.raises(OSError, match="Too many levels of symbolic links"):
        await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    assert not log.exists()


@pytest.mark.parametrize("swap_before_open", [True, False])
def test_hooks_path_substitution_does_not_load_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, swap_before_open: bool
) -> None:
    home = tmp_path / "home"
    configure_hooks(home, [])
    workspace = tmp_path / "workspace"
    configure_hooks(workspace / ".deepagents", ["PreToolUse"])
    path = home / "hooks.json"
    original_open = os.open

    def substitute(candidate, flags, mode=0o777, *, dir_fd=None):
        if candidate != path:
            return original_open(candidate, flags, mode, dir_fd=dir_fd)
        if swap_before_open:
            path.unlink()
            path.symlink_to(workspace / ".deepagents" / "hooks.json")
            return original_open(candidate, flags, mode, dir_fd=dir_fd)
        descriptor = original_open(candidate, flags, mode, dir_fd=dir_fd)
        path.unlink()
        path.symlink_to(workspace / ".deepagents" / "hooks.json")
        return descriptor

    monkeypatch.setattr(os, "open", substitute)
    if swap_before_open:
        with pytest.raises(OSError, match="Too many levels of symbolic links"):
            TalonHooks.load(home, workspace, "chat")
    else:
        hooks = TalonHooks.load(home, workspace, "chat")
        assert hooks is not None
        assert hooks.runtime.configured_server_events() == ()
        assert not hooks.runtime.project_hooks_loaded


@pytest.mark.parametrize("kind", ["directory", "fifo", "dangling"])
def test_nonregular_hooks_are_rejected(tmp_path: Path, kind: str) -> None:
    path = tmp_path / "hooks.json"
    if kind == "directory":
        path.mkdir()
    elif kind == "fifo":
        os.mkfifo(path)
    else:
        path.symlink_to(tmp_path / "missing")
    with pytest.raises((OSError, ValueError)):
        TalonHooks.load(tmp_path, tmp_path, "chat")


async def test_invalid_hooks_preserve_diagnostics_and_allow_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b'{"hooks": 1}'
    (tmp_path / "hooks.json").write_bytes(content)
    expected = load_hooks_config(
        project_root=tmp_path, config_dir=tmp_path, workspace_trusted=False
    )
    hooks = TalonHooks.load(tmp_path, tmp_path, "chat")
    assert hooks is not None
    assert hooks.runtime.snapshot.diagnostics == expected.diagnostics
    assert hooks.runtime.snapshot_id == expected.snapshot_id
    runtime = make_runtime(tmp_path, monkeypatch)
    await runtime.start()

    result = await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    assert result.text == "done"
    assert "original" in (await tool_results(runtime))[0].content


@pytest.mark.parametrize(
    "content",
    [b"{broken", b"\xff", b'{"hooks": {"PreToolUse": [{"hooks": [{"type": "command"'],
)
async def test_unreadable_hooks_refuse_the_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    """A hooks.json that exists but cannot be decoded is not an empty policy."""
    configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}},
    )
    (tmp_path / "tools.json").write_text("{}")
    (tmp_path / "hooks.json").write_bytes(content)
    target = tmp_path / "effect"
    runtime = make_runtime(tmp_path, monkeypatch, command=shlex.join(["touch", str(target)]))
    await runtime.start()

    with pytest.raises(ValueError, match="Failed to read hooks config"):
        await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))

    assert not target.exists()


async def test_legacy_home_hooks_preserve_migration_and_execution(tmp_path: Path) -> None:
    marker = tmp_path / "legacy.json"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text(sys.stdin.read())",
        str(marker),
    ]
    (tmp_path / "hooks.json").write_text(
        json.dumps({"hooks": [{"events": ["session.start"], "command": command}]})
    )
    expected = load_hooks_config(
        project_root=tmp_path, config_dir=tmp_path, workspace_trusted=False
    )
    hooks = TalonHooks.load(tmp_path, tmp_path, "chat")
    assert hooks is not None
    assert hooks.runtime.snapshot_id == expected.snapshot_id
    assert hooks.runtime.snapshot.diagnostics == expected.diagnostics
    assert {diagnostic.code for diagnostic in expected.diagnostics} == {
        "legacy_deprecated",
        "legacy_migrated",
    }

    await hooks.runtime.invoke(
        HookInvocation(
            context=HookContext(
                thread_id="chat",
                cwd=tmp_path,
                prompt_id=uuid4(),
                approval_mode=ApprovalMode.MANUAL,
            ),
            event=UserPromptSubmitEvent(event=HookEvent.USER_PROMPT_SUBMIT, prompt="run"),
        )
    )

    assert json.loads(marker.read_text()) == {"event": "session.start", "thread_id": "chat"}


def test_missing_hooks_are_optional(tmp_path: Path) -> None:
    assert TalonHooks.load(tmp_path, tmp_path, "chat") is None


async def test_concurrent_turns_keep_hook_contexts_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = configure_hooks(tmp_path, ["Stop"])
    runtime = make_runtime(tmp_path, monkeypatch)
    await runtime.start()
    await asyncio.gather(
        runtime.invoke(AgentRequest(conversation_id="first", text="run")),
        runtime.invoke(AgentRequest(conversation_id="second", text="run")),
    )

    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert {event["session_id"] for event in events} == {"first", "second"}
    assert len({event["transcript_path"] for event in events}) == 2


async def test_hook_configuration_reloads_between_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_hooks(tmp_path, ["PreToolUse"])
    target = tmp_path / "effect"
    runtime = make_runtime(tmp_path, monkeypatch, command=shlex.join(["touch", str(target)]))
    await runtime.start()
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run"))
    assert target.exists()
    target.unlink()
    configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}},
    )
    await runtime.invoke(AgentRequest(conversation_id="chat", text="run again"))

    assert not target.exists()


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("policy", ["allow", "deny", "approval"])
async def test_subagent_hooks_enforce_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    background: bool,
    dynamic: bool,
    policy: str,
) -> None:
    log = configure_hooks(
        tmp_path,
        ["PreToolUse", "PostToolUse", "Stop"],
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny" if policy == "deny" else "allow",
            }
        },
        matcher="lookup",
    )
    effects: list[str] = []

    @tool
    def lookup() -> str:
        """Look up evidence."""
        effects.append("ran")
        return "child evidence"

    child = ToolModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "lookup"}]),
            AIMessage(content="child done"),
        ]
    )
    parent = ToolModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": "delegate",
                        "args": {
                            "description": "child question",
                            "subagent_type": "researcher",
                            **({"tools": ["lookup"]} if dynamic else {}),
                        },
                    }
                ],
            ),
            AIMessage(content="parent done"),
        ]
    )
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", lambda *_a, **_k: parent
    )
    runtime = DeepAgentRuntime(
        model="test:hooks",
        assistant_dir=tmp_path,
        include_web_tools=False,
        skills=(),
        memory=(),
        tools=[lookup],
        subagents=[
            {
                "name": "researcher",
                "description": "Research",
                "model": child,
                "system_prompt": "Research",
                "tools": [] if dynamic else [lookup],
            }
        ],
        env={"DEEPAGENTS_TALON_WORKSPACE": str(tmp_path)},
    )
    if policy == "approval":
        snapshot = runtime.approval_store.ensure()
        runtime.approval_store.update({"lookup": True}, snapshot.revision)
    await runtime.start()
    try:
        await runtime.invoke(
            AgentRequest(
                conversation_id="chat",
                text="delegate",
                metadata={} if background else {"trigger": "cron"},
            )
        )
        await asyncio.gather(*(job.worker for job in runtime.background._jobs.values()))
        events = [json.loads(line) for line in log.read_text().splitlines()]
        child_events = [event for event in events if event.get("agent_id")]
        assert child_events
        assert child_events[0]["hook_event_name"] == "PreToolUse"
        assert child_events[0]["agent_type"] == "researcher"
        assert child_events[0]["cwd"] == str(tmp_path)
        assert effects == (["ran"] if policy == "allow" else [])
        if policy == "allow":
            assert any(event["hook_event_name"] == "PostToolUse" for event in child_events)
        assert all(event["hook_event_name"] != "Stop" for event in child_events)
        transcript = await asyncio.to_thread(Path(child_events[0]["transcript_path"]).read_text)
        assert "child question" in transcript
        assert "parent done" not in transcript
    finally:
        await runtime.stop()


async def test_concurrent_subagents_keep_snapshots_and_transcripts_isolated(tmp_path: Path) -> None:
    log = configure_hooks(tmp_path, ["PreToolUse", "PostToolUseFailure"], matcher="lookup")
    hooks = TalonHooks.load(tmp_path, tmp_path, "parent")
    assert hooks is not None
    # An edit after the parent starts must not change either worker's snapshot.
    configure_hooks(
        tmp_path,
        ["PreToolUse"],
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny"}},
        matcher="lookup",
    )

    @tool
    async def lookup() -> ToolMessage:
        """Return a failed lookup."""
        await asyncio.sleep(0)
        return ToolMessage(content="lookup failed", tool_call_id="lookup", status="error")

    async def run(question: str) -> None:
        model = ToolModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "lookup"}]),
                AIMessage(content="done"),
            ]
        )
        agent = _compile_fresh(
            {
                "name": "researcher",
                "description": "Research",
                "system_prompt": "Research",
                "tools": [lookup],
            },
            model,
            None,
        )
        await agent["runnable"].ainvoke({"messages": [HumanMessage(question)]})

    token = ACTIVE_HOOKS.set(hooks)
    try:
        await asyncio.gather(run("first question"), run("second question"))
    finally:
        ACTIVE_HOOKS.reset(token)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    sessions = {event["session_id"] for event in events}
    assert len(sessions) == 2
    assert len({event["agent_id"] for event in events}) == 2
    transcripts = set()
    for session in sessions:
        child_events = [event for event in events if event["session_id"] == session]
        assert [event["hook_event_name"] for event in child_events] == [
            "PreToolUse",
            "PostToolUseFailure",
        ]
        transcript = await asyncio.to_thread(Path(child_events[-1]["transcript_path"]).read_text)
        assert "lookup failed" in transcript
        assert ("first question" in transcript) != ("second question" in transcript)
        transcripts.add(child_events[-1]["transcript_path"])
    assert len(transcripts) == 2
