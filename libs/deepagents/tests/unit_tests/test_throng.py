from __future__ import annotations

import json
import os
import sys
from typing import TYPE_CHECKING
from unittest.mock import create_autospec

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents import create_deep_agent
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol
from deepagents.throng import create_throng_subagent
from tests.unit_tests.chat_model import GenericFakeChatModel

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.skipif(sys.platform == "win32", reason="Exercises a POSIX sandbox")
@pytest.mark.parametrize(("asynchronous", "install"), [(False, False), (True, True)])
async def test_delegated_plan(tmp_path: Path, *, asynchronous: bool, install: bool) -> None:
    result = {"type": "result", "exit_code": 0, "outcome": {"text": "Check the parser."}}
    executable = tmp_path / ("mise" if install else "throng")
    executable.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$@\" > args\n"
        "cat > prompt\n"
        "echo 'progress on stderr' >&2\n"
        'echo \'{"type":"session.message","text":"partial"}\'\n'
        f"echo '{json.dumps(result)}'\n"
    )
    executable.chmod(0o700)
    backend = LocalShellBackend(root_dir=tmp_path, env={"PATH": f"{tmp_path}:{os.defpath}"})
    task = "--yes '$(touch unexpected)'\nRead the parser → plan changes"
    model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[{"name": "task", "args": {"description": task, "subagent_type": "throng"}, "id": "plan"}]),
                AIMessage(content="Done"),
            ]
        )
    )
    agent = create_deep_agent(model=model, subagents=[create_throng_subagent(backend=backend, install=install)])
    assert not (tmp_path / "args").exists()
    inputs = {"messages": [HumanMessage("Plan an update")]}
    state = await agent.ainvoke(inputs) if asynchronous else agent.invoke(inputs)
    assert [m.content for m in state["messages"] if isinstance(m, ToolMessage)] == ["Check the parser."]
    assert (tmp_path / "prompt").read_text() == task
    assert not (tmp_path / "unexpected").exists()
    prefix = ["--no-config", "x", "aqua:Mattbusel/throng@0.5.20", "--", "throng"] if install else []
    assert (tmp_path / "args").read_text().splitlines() == [*prefix, "--repo", ".", "--mode", "plan", "--json", "-p", "-"]


@pytest.mark.parametrize(
    "response",
    [
        ExecuteResponse(output="private stderr", exit_code=1),
        ExecuteResponse(output="partial", exit_code=0, truncated=True),
        ExecuteResponse(output='{"type":"session.message","text":"partial"}', exit_code=0),
        ExecuteResponse(output='{"type":"result","exit_code":1,"error":"private stderr"}', exit_code=0),
        ExecuteResponse(output='{"type":"result","exit_code":0,"outcome":{"stopped":"budget","text":"partial"}}', exit_code=0),
    ],
)
def test_unsuccessful_plan(response: ExecuteResponse) -> None:
    backend = create_autospec(SandboxBackendProtocol, instance=True)
    backend.execute.return_value = response
    planner = create_throng_subagent(backend=backend)["runnable"]
    with pytest.raises(RuntimeError, match="Throng") as exc:
        planner.invoke({"messages": [HumanMessage("Plan")]})
    assert "private stderr" not in str(exc.value)


def test_empty_task_never_starts_a_process() -> None:
    backend = create_autospec(SandboxBackendProtocol, instance=True)
    planner = create_throng_subagent(backend=backend)["runnable"]
    with pytest.raises(ValueError, match="non-empty"):
        planner.invoke({"messages": []})
    backend.execute.assert_not_called()
