from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.memory import TalonMemoryMiddleware
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.sandbox import sandbox_backend
from tests.unit_tests.test_sandbox import _FakeSandbox
from tests.unit_tests.test_skill_reload import PromptRecorder, _patch_model
from tests.unit_tests.test_tool_approval_runtime import call

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_memory_reloads_all_sources_on_checkpointed_turns(
    tmp_path: Path, *, asynchronous: bool
) -> None:
    sources = [tmp_path / "first.md", tmp_path / "second.md"]
    for index, path in enumerate(sources):
        path.write_text(f"original preference {index}")
    model = PromptRecorder(responses=[AIMessage(content="ok")])
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=False)
    graph = create_deep_agent(
        model=model,
        backend=backend,
        memory=[str(path) for path in sources],
        middleware=[
            TalonMemoryMiddleware(backend=backend, sources=[str(path) for path in sources])
        ],
        checkpointer=InMemorySaver(),
    )
    for turn, thread in enumerate(["chat", "chat", "chat", "fresh"]):
        if turn == 1:
            for index, path in enumerate(sources):
                path.write_text(f"updated preference {index}")
        config = {"configurable": {"thread_id": thread}}
        payload = {"messages": [{"role": "user", "content": "hello"}]}
        if asynchronous:
            await graph.ainvoke(payload, config)
        else:
            graph.invoke(payload, config)

    for index in range(len(sources)):
        assert f"original preference {index}" in model.prompts[0]
        for prompt in model.prompts[1:]:
            assert f"updated preference {index}" in prompt
            assert f"original preference {index}" not in prompt
    assert all(prompt.count("</agent_memory>") == 1 for prompt in model.prompts)
    assert model.prompts[1] == model.prompts[2] == model.prompts[3]


async def test_planner_reloads_default_core_memory_on_the_same_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "memory" / "AGENTS.md"
    source.parent.mkdir()
    source.write_text("Prefer weekly reports.", encoding="utf-8")
    model = PromptRecorder(responses=[AIMessage(content="ok")])
    _patch_model(monkeypatch, model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("main", "What cadence should I use?"))
        await runtime.invoke_planner(AgentRequest("planner:0", "Plan the reporting cadence."))
        source.write_text("Prefer monthly reports.", encoding="utf-8")
        await runtime.invoke_planner(AgentRequest("planner:0", "Revisit the reporting cadence."))
    finally:
        await runtime.stop()

    main_prompt, first_planner_prompt, second_planner_prompt = model.prompts
    assert "Prefer weekly reports." in main_prompt
    assert "Prefer weekly reports." in first_planner_prompt
    assert "Prefer monthly reports." in second_planner_prompt
    assert "Prefer weekly reports." not in second_planner_prompt


@pytest.mark.parametrize("tool_name", ["edit_file", "write_file"])
async def test_runtime_sees_file_tool_memory_edits_on_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool_name: str
) -> None:
    source = tmp_path / "memory.md"
    if tool_name == "edit_file":
        source.write_text("retired destination")
        args = {
            "file_path": str(source),
            "old_string": "retired destination",
            "new_string": "current destination",
        }
    else:
        args = {"file_path": str(source), "content": "current destination"}
    model = PromptRecorder(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": tool_name, "args": args, "id": "save-memory"}]
            ),
            AIMessage(content="saved"),
            AIMessage(content="next turn"),
        ]
    )
    _patch_model(monkeypatch, model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        memory=[str(source)],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=False),
        checkpointer=InMemorySaver(),
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("chat", "save the preference"))
        assert source.read_text() == "current destination"
        await runtime.invoke(AgentRequest("chat", "use the preference"))
    finally:
        await runtime.stop()

    assert "current destination" in model.prompts[-1]
    assert "retired destination" not in model.prompts[-1]
    assert model.prompts[-1].count("</agent_memory>") == 1


@pytest.mark.parametrize("sandbox", [False, True])
async def test_only_private_turns_read_memory_without_updating_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, sandbox: bool
) -> None:
    memory = tmp_path / "memory"
    memory.mkdir()
    source = memory / "AGENTS.md" if sandbox else tmp_path / "preferences.md"
    source.write_text("Prefer weekly reports.")
    notes = memory / "notes.md"
    edit = call("edit_file", file_path=str(source), old_string="weekly", new_string="daily")
    write = call("write_file", file_path=str(notes), content="new preference")
    ordinary = tmp_path / "skills" / "draft.md"
    draft = call("write_file", file_path=str(ordinary), content="draft")
    model = PromptRecorder(responses=[edit, write, draft, AIMessage("ok")])
    _patch_model(monkeypatch, model)
    runtime = DeepAgentRuntime(
        model="test:model",
        assistant_dir=tmp_path,
        memory=None if sandbox else [str(source)],
        backend=sandbox_backend(_FakeSandbox(), tmp_path) if sandbox else None,
        include_web_tools=False,
        env={},
    )
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("talon-private:chat:1", "save the preference"))
        assert source.read_text() == "Prefer weekly reports."
        assert not notes.exists()
        assert ordinary.read_text() == "draft"
        await runtime.invoke(AgentRequest("chat", "save the preference"))
    finally:
        await runtime.stop()

    assert source.read_text() == "Prefer daily reports."
    assert notes.read_text() == "new preference"
    assert "Prefer weekly reports." in model.prompts[0]
    assert "To persist new knowledge" not in model.prompts[0]
    assert "To persist new knowledge" in model.prompts[-1]
