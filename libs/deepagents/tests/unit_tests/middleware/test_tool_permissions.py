"""Tool permission rules applied through `create_deep_agent`."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol
from deepagents.backends.state import StateBackend
from deepagents.graph import create_deep_agent
from deepagents.middleware.filesystem import FilesystemPermission
from deepagents.middleware.tool_permissions import (
    ToolPermission,
    _ToolRules,
    load_tool_permissions,
)
from tests.unit_tests.chat_model import GenericFakeChatModel

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig


def _model(*turns: AIMessage) -> GenericFakeChatModel:
    """Return a fake model that plays `turns`, then answers "done"."""
    return GenericFakeChatModel(messages=iter([*turns, AIMessage(content="done")]))


def _ai(*calls: dict[str, Any]) -> AIMessage:
    """Return an assistant turn making `calls`."""
    return AIMessage(content="", tool_calls=list(calls))


def _call(name: str, call_id: str = "call_1", **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _tool_messages(result: dict[str, Any], name: str) -> list[Any]:
    return [message for message in result["messages"] if message.type == "tool" and message.name == name]


class TestRuleResolution:
    def test_allow_first_stops_a_later_deny(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="first"))),
            tools=[recorder],
            permissions=[
                {"tool": "recorder", "mode": "allow"},
                {"tool": "recorder", "mode": "deny"},
            ],
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert calls == ["first"]
        assert _tool_messages(result, "recorder")[0].content == "recorded first"

    def test_deny_returns_an_error_without_running_the_tool(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="first"))),
            tools=[recorder],
            permissions=[{"tool": "recorder", "mode": "deny"}],
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert calls == []
        [message] = _tool_messages(result, "recorder")
        assert message.status == "error"
        assert "permission denied" in message.content

    async def test_deny_blocks_in_async_runs(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="first"))),
            tools=[recorder],
            permissions=[{"tool": "recorder", "mode": "deny"}],
        )

        result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

        assert calls == []
        assert _tool_messages(result, "recorder")[0].status == "error"


@pytest.mark.parametrize(
    ("rule", "tool_name", "args", "expected"),
    [
        ({"tool": "run", "mode": "deny"}, "run", {"command": "git status"}, "deny"),
        ({"tool": "run", "mode": "deny"}, "other", {"command": "git status"}, "allow"),
        ({"tool": "*", "mode": "deny"}, "anything", {}, "deny"),
        # Whole-value match: no partial or prefix matching.
        ({"tool": "run", "args": {"command": "git status"}, "mode": "deny"}, "run", {"command": "git status --short"}, "allow"),
        # `*` spans any characters, including `/`.
        ({"tool": "run", "args": {"command": "git *"}, "mode": "deny"}, "run", {"command": "git push /remote"}, "deny"),
        ({"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "allow"}, "read_file", {"file_path": "docs/sub/a.txt"}, "allow"),
        ({"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "deny"}, "read_file", {"file_path": "src/a.txt"}, "allow"),
        # `?` matches exactly one character.
        ({"tool": "run", "args": {"command": "a?c"}, "mode": "deny"}, "run", {"command": "abc"}, "deny"),
        ({"tool": "run", "args": {"command": "a?c"}, "mode": "deny"}, "run", {"command": "abbc"}, "allow"),
        # Consecutive and trailing stars match zero or more characters.
        ({"tool": "run", "args": {"command": "a**b"}, "mode": "deny"}, "run", {"command": "ab"}, "deny"),
        ({"tool": "run", "args": {"command": "git *"}, "mode": "deny"}, "run", {"command": "git "}, "deny"),
        ({"tool": "run", "args": {"command": "*"}, "mode": "deny"}, "run", {"command": ""}, "deny"),
        # Regex metacharacters are literal.
        ({"tool": "run", "args": {"command": "a.b"}, "mode": "deny"}, "run", {"command": "axb"}, "allow"),
        ({"tool": "run", "args": {"command": "a[1]"}, "mode": "deny"}, "run", {"command": "a[1]"}, "deny"),
        # Every listed argument must match.
        ({"tool": "run", "args": {"command": "git *", "cwd": "/repo"}, "mode": "deny"}, "run", {"command": "git push", "cwd": "/repo"}, "deny"),
        ({"tool": "run", "args": {"command": "git *", "cwd": "/repo"}, "mode": "deny"}, "run", {"command": "git push", "cwd": "/elsewhere"}, "allow"),
        # Missing and non-string argument values never match.
        ({"tool": "run", "args": {"cwd": "/repo"}, "mode": "deny"}, "run", {"command": "ls"}, "allow"),
        ({"tool": "run", "args": {"count": "5"}, "mode": "deny"}, "run", {"count": 5}, "allow"),
    ],
)
def test_argument_matching(rule: ToolPermission, tool_name: str, args: dict[str, Any], expected: str) -> None:
    assert _ToolRules([rule]).decision(tool_name, args) == expected


class TestInterrupt:
    def test_wildcard_interrupt_pauses_a_caller_tool_and_resumes(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="hello"))),
            tools=[recorder],
            permissions=[{"tool": "*", "mode": "interrupt"}],
            checkpointer=InMemorySaver(),
        )
        config: RunnableConfig = {"configurable": {"thread_id": "tool-permission-wildcard"}}

        paused = agent.invoke({"messages": [HumanMessage(content="go")]}, config)

        [interrupt] = paused["__interrupt__"]
        [request] = interrupt.value["action_requests"]
        assert request["name"] == "recorder"
        assert request["args"] == {"text": "hello"}
        assert calls == []

        resumed = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)

        assert calls == ["hello"]
        assert _tool_messages(resumed, "recorder")[0].content == "recorded hello"

    def test_allow_rule_skips_the_interrupt_for_a_builtin_tool(self) -> None:
        """An argument-scoped allow before a catch-all interrupt exempts `read_file`.

        Rules are first-match-wins, so the exempting rule must be declared
        before the `*` rule it carves out of.
        """
        agent = create_deep_agent(
            model=_model(_ai(_call("read_file", file_path="docs/guide.md"))),
            permissions=[
                {"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "allow"},
                {"tool": "*", "mode": "interrupt"},
            ],
            checkpointer=InMemorySaver(),
        )

        config: RunnableConfig = {"configurable": {"thread_id": "tool-permission-docs"}}

        result = agent.invoke({"messages": [HumanMessage(content="read")]}, config)

        assert "__interrupt__" not in result
        assert _tool_messages(result, "read_file")

    def test_wildcard_interrupt_still_pauses_outside_the_allow_rule(self) -> None:
        agent = create_deep_agent(
            model=_model(_ai(_call("read_file", file_path="src/guide.md"))),
            permissions=[
                {"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "allow"},
                {"tool": "*", "mode": "interrupt"},
            ],
            checkpointer=InMemorySaver(),
        )

        config: RunnableConfig = {"configurable": {"thread_id": "tool-permission-src"}}

        paused = agent.invoke({"messages": [HumanMessage(content="read")]}, config)

        [interrupt] = paused["__interrupt__"]
        assert interrupt.value["action_requests"][0]["name"] == "read_file"

    def test_a_catch_all_interrupt_first_overrides_a_later_allow(self) -> None:
        """First match wins, so a later allow can't exempt a call the `*` rule caught."""
        agent = create_deep_agent(
            model=_model(_ai(_call("read_file", file_path="docs/guide.md"))),
            permissions=[
                {"tool": "*", "mode": "interrupt"},
                {"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "allow"},
            ],
            checkpointer=InMemorySaver(),
        )

        config: RunnableConfig = {"configurable": {"thread_id": "tool-permission-order"}}

        paused = agent.invoke({"messages": [HumanMessage(content="read")]}, config)

        assert paused["__interrupt__"][0].value["action_requests"][0]["name"] == "read_file"

    def test_wildcard_interrupt_gates_a_plain_callable_tool(self) -> None:
        def recorder(text: str) -> str:
            """Record a call."""
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="hello"))),
            tools=[recorder],
            permissions=[{"tool": "*", "mode": "interrupt"}],
            checkpointer=InMemorySaver(),
        )

        config: RunnableConfig = {"configurable": {"thread_id": "tool-permission-callable"}}

        paused = agent.invoke({"messages": [HumanMessage(content="go")]}, config)

        assert paused["__interrupt__"][0].value["action_requests"][0]["name"] == "recorder"

    def test_subagent_inherits_tool_rules(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        parent_agent = create_deep_agent(
            model=_model(
                _ai(
                    _call(
                        "task",
                        call_id="call_task",
                        description="Record something.",
                        subagent_type="worker",
                    )
                )
            ),
            permissions=[{"tool": "recorder", "mode": "interrupt"}],
            checkpointer=InMemorySaver(),
            subagents=[
                {
                    "name": "worker",
                    "description": "Records calls.",
                    "model": _model(_ai(_call("recorder", text="delegated"))),
                    "tools": [recorder],
                }
            ],
        )

        interrupts = []
        for chunk in parent_agent.stream(
            {"messages": [HumanMessage(content="delegate")]},
            {"configurable": {"thread_id": "tool-permission-subagent"}},
            stream_mode="updates",
        ):
            if "__interrupt__" in chunk:
                interrupts.extend(chunk["__interrupt__"])

        assert interrupts
        assert interrupts[0].value["action_requests"][0]["name"] == "recorder"
        assert calls == []


class TestMixedRuleKinds:
    def test_tool_rules_build_with_a_sandbox_backend(self) -> None:
        """Tool rules must not trip `FilesystemMiddleware`'s sandbox permission guard."""

        class Sandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ASYNC109  # mirrors the backend protocol signature
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self) -> str:
                return "sandbox"

        agent = create_deep_agent(
            model=_model(),
            backend=Sandbox(),
            permissions=[{"tool": "execute", "mode": "deny"}],
        )

        assert "execute" in agent.nodes["tools"].bound._tools_by_name

    def test_filesystem_and_tool_rules_in_one_list(self) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        agent = create_deep_agent(
            model=_model(
                _ai(
                    _call("recorder", call_id="call_recorder", text="first"),
                    _call("write_file", call_id="call_write", file_path="/secrets/key.txt", content="data"),
                )
            ),
            tools=[recorder],
            permissions=[
                FilesystemPermission(operations=["write"], paths=["/secrets/**"], mode="deny"),
                {"tool": "recorder", "mode": "deny"},
            ],
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert calls == []
        assert _tool_messages(result, "recorder")[0].status == "error"
        [write] = _tool_messages(result, "write_file")
        assert write.status == "error"
        assert "permission denied" in write.content


class TestLoader:
    def test_loads_a_json_array(self, tmp_path: Path) -> None:
        rules: list[ToolPermission] = [
            {"tool": "*", "mode": "interrupt"},
            {"tool": "read_file", "args": {"file_path": "docs/*"}, "mode": "allow"},
        ]
        path = tmp_path / "permissions.json"
        path.write_text(json.dumps(rules), encoding="utf-8")

        assert load_tool_permissions(path) == rules

    def test_loads_a_permissions_object(self, tmp_path: Path) -> None:
        rules: list[ToolPermission] = [{"tool": "recorder", "mode": "deny"}]
        path = tmp_path / "permissions.json"
        path.write_text(json.dumps({"$schema": "https://example.test/config.json", "permissions": rules}), encoding="utf-8")

        assert load_tool_permissions(path) == rules

    def test_loaded_rules_gate_a_tool(self, tmp_path: Path) -> None:
        calls: list[str] = []

        @tool
        def recorder(text: str) -> str:
            """Record a call."""
            calls.append(text)
            return f"recorded {text}"

        path = tmp_path / "permissions.json"
        path.write_text(json.dumps([{"tool": "recorder", "mode": "deny"}]), encoding="utf-8")
        agent = create_deep_agent(
            model=_model(_ai(_call("recorder", text="first"))),
            tools=[recorder],
            permissions=load_tool_permissions(path),
        )

        result = agent.invoke({"messages": [HumanMessage(content="go")]})

        assert calls == []
        assert _tool_messages(result, "recorder")[0].status == "error"

    def test_rejects_invalid_json(self, tmp_path: Path) -> None:
        path = tmp_path / "permissions.json"
        path.write_text("{", encoding="utf-8")

        with pytest.raises(ValueError, match="not valid JSON"):
            load_tool_permissions(path)

    def test_rejects_an_unexpected_shape(self, tmp_path: Path) -> None:
        path = tmp_path / "permissions.json"
        path.write_text(json.dumps({"rules": []}), encoding="utf-8")

        with pytest.raises(TypeError, match="'permissions' array"):
            load_tool_permissions(path)

    def test_rejects_unknown_fields(self, tmp_path: Path) -> None:
        path = tmp_path / "permissions.json"
        path.write_text(json.dumps([{"tool": "recorder", "effect": "deny"}]), encoding="utf-8")

        with pytest.raises(ValueError, match="unknown field"):
            load_tool_permissions(path)

    def test_rejects_non_string_argument_patterns(self, tmp_path: Path) -> None:
        path = tmp_path / "permissions.json"
        path.write_text(json.dumps([{"tool": "recorder", "args": {"text": 1}, "mode": "deny"}]), encoding="utf-8")

        with pytest.raises(TypeError, match="must be a string"):
            load_tool_permissions(path)
