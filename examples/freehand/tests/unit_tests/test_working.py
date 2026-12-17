"""Exercise transcript edits through a real graph and checkpoint saver."""

import json
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.channels import DeltaChannel

import runner
import working


@pytest.mark.parametrize("invalid", [False, True])
def test_edit_and_resume(monkeypatch: pytest.MonkeyPatch, invalid: bool) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setenv("FREEHAND_SESSION", "/tmp/custom session")
    path = "/tmp/custom session/context.json"
    sandbox = Mock()

    def execute(command: str, timeout: int) -> Mock:
        if command.startswith("test -f"):
            assert f"'{path}'" in command
            assert sandbox.write.call_args.args[0] == path
            output = sandbox.write.call_args.args[1].decode()
        elif "EDIT_MARKER" in command:
            rows = json.loads(sandbox.write.call_args.args[1])
            assert rows[-1]["output"].startswith("original")
            rows[-1]["output"] = "short"
            sandbox.write(path, b"{" if invalid else json.dumps(rows).encode())
            output = "done"
        else:
            output = "original"
        return Mock(stdout=output, stderr="", exit_code=0)

    sandbox.run.side_effect = execute
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"name": "execute", "args": {"command": cmd}, "id": cmd}],
        )
        for cmd in ("read", "EDIT_MARKER")
    ] + [AIMessage(content="ok"), AIMessage(content="again")]
    agent = runner.build_agent(
        "openai:fixture-history",
        runner.LangSmithSandbox(sandbox),
        minimal=True,
        editable=True,
        feedback=runner.TrialUsage(),
    )
    assert all(
        isinstance(agent.channels[k], DeltaChannel)
        for k in ("messages", "working_context")
    )
    config: RunnableConfig = {"configurable": {"thread_id": "trial"}}
    with patch.object(ChatOpenAI, "bind_tools", return_value=model):
        result = agent.invoke({"messages": [("user", "task")]}, config)
        assert "working_context" not in result
        assert result["messages"][2].text.startswith("original")
        sandbox.write(path, b"[]")
        agent.invoke({"messages": [("user", "followup")]}, config)
    for call in model.invoke.call_args_list[2:]:
        history = call.args[0]
        assert history[0].text == "task"
        if invalid:
            assert history[2].text.startswith("original")
        else:
            assert history[2].text == "short"
        notice = "Context edit not applied" if invalid else "Loaded your edited"
        assert sum(m.text.startswith(f"[harness] {notice}") for m in history) == 1
        assert history[3].additional_kwargs["__openai_role__"] == "developer"
        assert history[3].text.startswith("[harness] turn")
    assert agent.get_state(config).values["messages"][2].text.startswith("original")


def test_replay() -> None:
    a = {"cursor": "a", "append": [{"id": "a"}]}
    b = {"cursor": "b", "replace": [], "append": [{"id": "b"}]}
    assert (
        working.reduce_context({}, [a, b])
        == working.reduce_context(working.reduce_context({}, [a]), [b])
        == {"cursor": "b", "refs": [{"id": "b"}]}
    )


def test_revision() -> None:
    messages = [
        AIMessage(
            id="a", content="", tool_calls=[{"id": "c", "name": "execute", "args": {}}]
        ),
        ToolMessage(id="b", tool_call_id="c", content="data"),
    ]
    rows = working.transcript(messages)
    refs = [{"id": "a"}, {"id": "b"}]
    assert working.revision(b"[]", messages, refs) == []
    for invalid in [
        b"{",
        json.dumps(rows[:1]).encode(),
        json.dumps([{**rows[0], "role": "system"}, rows[1]]).encode(),
    ]:
        assert working.revision(invalid, messages, refs) is None


def test_reorder_within_user_turn_only() -> None:
    first = AIMessage(id="a", content="first")
    second = AIMessage(id="b", content="second")
    user = HumanMessage(id="u", content="protected")
    raw = json.dumps(working.transcript([second, first])).encode()
    refs = [{"id": "u"}, {"id": "a"}, {"id": "b"}]
    assert working.revision(raw, [user, first, second], refs) == [
        refs[0],
        refs[2],
        refs[1],
    ]
    assert (
        working.revision(raw, [first, user, second], [refs[1], refs[0], refs[2]])
        is None
    )
    assert working.revision(b"[]", [user, first, second], refs) == [refs[0]]


def test_recovery_replacement_is_not_a_file_edit() -> None:
    backend = Mock()
    backend.execute.return_value.exit_code = 0
    backend.upload_files.return_value = [Mock(error=None)]
    context = working.EditableContext(backend, "/agent")
    original = AIMessage(id="a", content="original")
    state: working.ContextState = {
        "messages": [original],
        "working_context": {"cursor": "a", "refs": [{"id": "a"}]},
    }
    context.wrap_model_call(Mock(state=state, messages=[original]), Mock())
    raw = backend.upload_files.call_args.args[0][0][1]
    backend.execute.return_value = Mock(
        output=raw.decode(), exit_code=0, truncated=False
    )
    state["messages"] = [
        AIMessage(id="a", content="recovered"),
        ToolMessage(id="b", content="next", tool_call_id="next"),
    ]
    update = context.before_model(state, Mock())
    assert update == {"working_context": {"append": [{"id": "b"}], "cursor": "b"}}


def test_native_reasoning_survives_output_edit():
    messages = [
        AIMessage(
            id="a",
            content=[
                {"type": "reasoning", "encrypted_content": "opaque", "summary": []}
            ],
            tool_calls=[{"id": "c", "name": "execute", "args": {}}],
        ),
        ToolMessage(id="b", tool_call_id="c", content="long"),
    ]
    rows = working.transcript(messages)
    assert [x["type"] for x in rows] == [
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    rows[-1]["output"] = "short"
    refs = [{"id": "a"}, {"id": "b"}]
    edited = working.revision(json.dumps(rows).encode(), messages, refs)
    assert edited and working.transcript(working.project(messages, edited)) == rows
    rows[0]["encrypted_content"] = "changed"
    assert working.revision(json.dumps(rows).encode(), messages, refs) is None


def test_anthropic_edit_preserves_signed_history() -> None:
    assistant = AIMessage(
        id="a",
        content=[{"type": "thinking", "thinking": "private", "signature": "opaque"}],
        tool_calls=[{"id": "c", "name": "execute", "args": {}}],
    )
    messages = [assistant, ToolMessage(id="b", tool_call_id="c", content="long result")]
    refs = [{"id": "a"}, {"id": "b"}]
    rows = working.anthropic_items(messages)
    assert "opaque" not in json.dumps(rows)
    rows[1]["content"] = "short"
    edited = working.revision(json.dumps(rows).encode(), messages, refs, anthropic=True)
    assert edited
    replay = working.project(messages, edited)
    assert replay[0] is assistant and replay[1].text == "short"
    rows[0]["input"] = {"command": "changed"}
    assert (
        working.revision(json.dumps(rows).encode(), messages, refs, anthropic=True)
        is None
    )


def test_edit_after_recovery() -> None:
    backend = Mock()
    backend.execute.return_value = Mock(exit_code=0)
    backend.upload_files.return_value = [Mock(error=None)]
    context = working.EditableContext(backend, "/agent")

    def exchange(key: str) -> list:
        return [
            AIMessage(
                id=key,
                content="",
                tool_calls=[{"id": key, "name": "execute", "args": {}}],
            ),
            ToolMessage(id=key + "-out", tool_call_id=key, content=key),
        ]

    old = exchange("old")
    kept = exchange("kept")
    summary = HumanMessage(content="protected summary")
    history = old + kept
    state: working.ContextState = {
        "messages": history,
        "working_context": {
            "cursor": "kept-out",
            "refs": [{"id": m.id} for m in history],
        },
    }
    request = Mock(state=state, messages=[summary, *kept])
    context.wrap_model_call(request, Mock())
    rows = json.loads(backend.upload_files.call_args.args[0][0][1])
    assert len(rows) == 2 and rows[-1]["output"] == "kept"
    rows[-1]["output"] = "short"
    backend.execute.return_value = Mock(
        exit_code=0, truncated=False, output=json.dumps(rows)
    )
    state["materialized"] = context.after_model(state, Mock())["materialized"]
    context = working.EditableContext(backend, "/agent")
    new = exchange("edit")
    state["messages"] = history + new
    request.state = {
        **state,
        "_summarization_event": {"summary_message": summary, "cutoff_index": 2},
    }
    write = context.before_model(state, Mock())
    assert write is not None
    state["working_context"] = working.reduce_context(
        state["working_context"], [write["working_context"]]
    )
    request.state["working_context"] = state["working_context"]
    request.messages = [summary, *kept, *new]
    context.wrap_model_call(request, Mock())
    sent = request.override.call_args.kwargs["messages"]
    assert sent[-1].text == "[harness] Loaded your edited context.json."
    assert sent[-1].additional_kwargs["__openai_role__"] == "developer"
    assert [m.text for m in sent[:-1]] == ["protected summary", "", "short", "", "edit"]
    assert history[-1].text == "kept"


def test_shorten_assistant_text() -> None:
    original = AIMessage(id="a", content="long text")
    raw = json.dumps(working.transcript([AIMessage(content="short")])).encode()
    assert working.revision(raw, [original], [{"id": "a"}]) == [
        {"id": "a", "content": "short"}
    ]
    assert original.text == "long text"


@pytest.mark.parametrize("threshold", [True, False])
def test_emergency_compaction(threshold: bool) -> None:
    backend = Mock()
    backend.execute.return_value.exit_code = 0
    backend.upload_files.return_value = [Mock(error=None)]
    context = working.EditableContext(backend, "/agent")
    messages = [
        HumanMessage(id="u", content="original task"),
        AIMessage(id="a", content="older"),
        AIMessage(id="b", content="recent"),
    ]
    state: working.ContextState = {
        "messages": messages,
        "working_context": {"refs": [{"id": m.id} for m in messages], "cursor": "b"},
    }
    request = Mock(state=state, messages=messages, system_message=None)
    request.override.side_effect = lambda messages: Mock(
        messages=messages, system_message=None
    )
    request.model.profile = {"max_input_tokens": 1 if threshold else 10000}
    request.model.invoke.return_value = AIMessage(content="memory")
    handler = Mock(
        side_effect=[Mock()]
        if threshold
        else [working.ContextOverflowError("full"), Mock()]
    )
    context.wrap_model_call(request, handler)
    sent = handler.call_args.args[0].messages
    assert sent[0].text == "original task" and sent[-1].text == "recent"
    assert sent[1].additional_kwargs["__openai_role__"] == "developer"
    assert sent[2].text.endswith("memory")
    update = context.after_model(state, Mock())
    assert update["working_context"]["replace"] == [{"id": "u"}, {"id": "b"}]
    assert state["messages"][1].text == "older"
    assert handler.call_count == (1 if threshold else 2)


def test_compaction_after_edit_in_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    sandbox = Mock()
    sandbox.run.return_value = Mock(stdout="data", stderr="", exit_code=0)
    agent = runner.create_freehand_agent(
        "openai:fixture-compact", runner.LangSmithSandbox(sandbox)
    )
    config: RunnableConfig = {"configurable": {"thread_id": "compact"}}
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(
            content="",
            tool_calls=[{"name": "execute", "args": {"command": cmd}, "id": cmd}],
        )
        for cmd in ("first", "second")
    ] + [
        working.ContextOverflowError("full"),
        AIMessage(content="done"),
        AIMessage(content="again"),
    ]
    with (
        patch.object(ChatOpenAI, "bind_tools", return_value=model),
        patch.object(
            ChatOpenAI, "invoke", return_value=AIMessage(content="saved work")
        ),
    ):
        agent.invoke({"messages": [("user", "task")]}, config)
        agent.invoke({"messages": [("user", "more")]}, config)
    sent = model.invoke.call_args.args[0]
    assert any(m.text.endswith("saved work") for m in sent)
    assert [m.tool_call_id for m in sent if isinstance(m, ToolMessage)] == ["second"]
    assert [
        m.tool_call_id
        for m in agent.get_state(config).values["messages"]
        if isinstance(m, ToolMessage)
    ] == ["first", "second"]
