"""Check actual SDK model requests without sandbox or model API calls."""

from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI

import runner


def test_freehand_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    model = Mock()
    model.invoke.return_value = AIMessage(content='{"west":83,"east":56}')
    with (
        patch.object(ChatOpenAI, "bind_tools", return_value=model) as bind,
        patch.object(runner, "SandboxClient") as client,
        patch.object(
            runner, "create_deep_agent", wraps=runner.create_deep_agent
        ) as create,
    ):
        client.return_value.__enter__.return_value.create_sandbox.return_value.run.return_value.exit_code = 0
        result = runner.run("openai:fixture", "snapshot", "task")
    assert isinstance(create.call_args.kwargs["checkpointer"], runner.InMemorySaver)
    assert "middleware" not in create.call_args.kwargs
    with pytest.raises(RuntimeError, match="bind a Freehand sandbox"):
        runner.freehand_profile().materialize_extra_middleware()
    responses = create.call_args.kwargs["model"]
    assert responses.use_responses_api and responses.store is False
    assert responses.reasoning == {"effort": "high"}
    assert responses.include == ["reasoning.encrypted_content"]
    assert responses.model_kwargs["prompt_cache_key"]
    (tool,) = bind.call_args.args[0]
    assert tool.name == "execute"
    assert "description" in tool.get_input_schema().model_json_schema()["required"]
    assert "/agent/context.json" in bind.call_args.kwargs["instructions"]
    assert model.invoke.call_args.args[0][0].text == "task"
    assert result == model.invoke.return_value.text


def test_cleanup_on_failure() -> None:
    with (
        patch.object(runner, "SandboxClient") as client,
        patch.object(
            runner, "create_freehand_agent", side_effect=RuntimeError("write failed")
        ),
        pytest.raises(RuntimeError, match="write failed"),
    ):
        sandbox = client.return_value.__enter__.return_value.create_sandbox.return_value
        sandbox.name = "fixture"
        runner.run("provider:model", "snapshot", "task")
    client.return_value.__enter__.return_value.delete_sandbox.assert_called_once_with(
        sandbox.name
    )


def test_replay_and_usage() -> None:
    usage = runner.SessionUsage()
    observation = ToolMessage(content="sample", tool_call_id="a")
    reply = AIMessage(
        content="ok",
        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        response_metadata={"model_name": "fixture"},
    )
    for _ in range(2):
        key = uuid4()
        usage.on_chat_model_start({}, [[observation]], run_id=key)
        usage.on_llm_end(
            LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=key
        )
    first, second = usage.calls.values()
    assert first["new_tool"] == second["replayed_tool"] != 0
    assert second["new_tool"] == first["replayed_tool"] == 0
    assert usage.usage_metadata["fixture"]["total_tokens"] == 24
    usage.on_chat_model_start({}, [[observation]], run_id=uuid4())
    report = usage.status(0)
    assert "context ~0 tokens | last reported input 10" in report
    assert "total in 20 (cached unknown) out 4 (reported calls only)" in report


def test_freehand_footer():
    usage = runner.SessionUsage(capacity=1000)
    with patch("meter.monotonic", side_effect=[10, 100]):
        for inputs in (100000, 300000):
            key = uuid4()
            usage.on_chat_model_start({}, [[]], run_id=key)
            reply = AIMessage(
                content="ok",
                response_metadata={"model_name": "openai/gpt-6.3-astra"},
                usage_metadata={
                    "input_tokens": inputs,
                    "input_token_details": {"cache_read": 50000},
                    "output_tokens": 100,
                    "total_tokens": inputs + 100,
                },
            )
            usage.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=reply)]]), run_id=key
            )
        assert (
            usage.status(400)
            == "[harness] turn 2 | context ~400 / 1,000 tokens (40.0%) | remaining ~600 tokens | last reported input 300,000 | total in 400,000 (cached 100,000) out 200 | ~$5.57 | 1.5 min elapsed"
        )


def test_other_provider_uses_native_defaults() -> None:
    with patch.object(runner, "init_chat_model") as init:
        runner.freehand_model("anthropic:fixture")
    init.assert_called_once_with("anthropic:fixture")


def test_projected_meter_retry() -> None:
    usage = runner.SessionUsage(counter=lambda ms: sum(len(m.text) for m in ms))
    meter = runner.meter(usage)
    request = Mock(
        system_message=None,
        model_settings={"instructions": "abc"},
        messages=[ToolMessage(content="x" * 100, tool_call_id="a")],
    )
    request.model.profile = {"max_input_tokens": 100}
    meter.wrap_model_call(request, Mock())
    first = request.override.call_args.kwargs["messages"][-1].text
    assert "~103 / 100 tokens (103.0%) | remaining ~0 tokens" in first
    request.messages.append(ToolMessage(content="y", tool_call_id="b"))
    meter.wrap_model_call(request, Mock())
    outgoing = request.override.call_args.kwargs["messages"]
    assert outgoing[0].text == first
    assert f"context ~{4 + len(first)} /" in outgoing[-1].text
    request.messages = request.messages[-1:]
    meter.wrap_model_call(request, Mock())
    (report,) = request.override.call_args.kwargs["messages"]
    assert request.messages[0].text == "y"
    assert "context ~4 / 100 tokens (4.0%) | remaining ~96 tokens" in report.text


@pytest.mark.parametrize(
    "model", ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5"]
)
def test_anthropic_feedback(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fixture")
    chat = ChatAnthropic(model_name=model)
    backend = Mock()
    backend.execute.return_value.exit_code = 0
    backend.upload_files.return_value = [Mock(error=None)]
    context = runner.EditableContext(backend, "/agent")
    context.summary = "older work"
    context.visible_refs = [{"id": "a"}, {"id": "b", "notice": "Loaded edit"}]
    tool = ToolMessage(content="original", tool_call_id="call")
    call = AIMessage(
        content="",
        tool_calls=[{"id": "call", "name": "execute", "args": {"command": "ls"}}],
    )
    request = runner.ModelRequest(
        model=chat, messages=[], system_message=SystemMessage("prompt")
    )
    projected = context.prepare(request, [HumanMessage("task")], [call, tool])
    handler = Mock()
    runner.meter(runner.SessionUsage()).wrap_model_call(projected, handler)
    outgoing = handler.call_args.args[0]
    payload = chat._get_request_payload([outgoing.system_message, *outgoing.messages])
    result = payload["messages"][-1]["content"][-1]
    assert result["type"] == "tool_result"
    assert "Loaded edit" in result["content"] and "[harness] turn" in result["content"]
    assert tool.text == "original"
