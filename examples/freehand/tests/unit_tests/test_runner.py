"""Check actual SDK model requests without sandbox or model API calls."""

from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_openai import ChatOpenAI

import runner


@pytest.mark.parametrize("arm", runner.ARMS)
def test_model_request_and_grading(arm: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.delenv("FREEHAND_SESSION", raising=False)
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
        result = runner.run(f"openai:fixture-{arm}", arm, "snapshot")
    assert isinstance(create.call_args.kwargs["checkpointer"], runner.InMemorySaver)
    responses = create.call_args.kwargs["model"]
    assert responses.use_responses_api and responses.store is False
    assert responses.reasoning == {"effort": "high"}
    assert responses.include == ["reasoning.encrypted_content"]
    assert responses.model_kwargs["prompt_cache_key"]
    middleware = create.call_args.kwargs.get("middleware", [])
    assert any(m.name == "token_meter" for m in middleware) == (
        arm in {"metered", "editable"}
    )
    assert any(isinstance(m, runner.EditableContext) for m in middleware) == (
        arm == "editable"
    )
    tools = {tool.name for tool in bind.call_args.args[0]}
    if arm != "stock":
        assert tools == {"execute"}
        description = bind.call_args.args[0][0].description
        required = (
            bind.call_args.args[0][0].get_input_schema().model_json_schema()["required"]
        )
        assert ("description" in required) == (arm == "editable")
        if arm == "editable":
            assert "read_file" not in description
            assert "do not use newlines" not in description
        else:
            assert "do not use newlines" in description
        prompt = model.invoke.call_args.args[0][0].text.strip()
        if arm == "editable":
            assert model.invoke.call_args.args[0][0].type == "human"
            assert "instructions" not in responses.model_kwargs
            prompt = bind.call_args.kwargs["instructions"]
            assert "Nothing else is decided for you" in prompt
            assert "Good context management" in prompt
            assert "Cached input tokens still count" not in prompt
            assert "/agent/context.json" in prompt
        else:
            assert prompt == runner.PROMPT
    else:
        assert {"execute", "read_file", "task"} <= tools
    assert runner.passed(str(result["answer"]), {"east": 56, "west": 83})
    messages = model.invoke.call_args.args[0]
    assert messages[-1].text == runner.TASK


def test_cleanup_on_failure() -> None:
    with (
        patch.object(runner, "SandboxClient") as client,
        pytest.raises(RuntimeError, match="write failed"),
    ):
        sandbox = client.return_value.__enter__.return_value.create_sandbox.return_value
        sandbox.write.side_effect = RuntimeError("write failed")
        runner.run("provider:model", "stock", "snapshot")
    client.return_value.__enter__.return_value.delete_sandbox.assert_called_once_with(
        sandbox.name
    )


def test_incorrect_answers_fail() -> None:
    assert not runner.passed("no result", {"east": 56, "west": 83})
    assert not runner.passed('{"west":95,"east":56}', {"east": 56, "west": 83})


@pytest.mark.parametrize("expanded", [False, True])
def test_shared_dataset_and_offline_evaluation(expanded: bool) -> None:
    from uuid import UUID, uuid4
    from langsmith import Client
    from langsmith.schemas import Example
    import experiment

    store = Mock()
    store.has_dataset.return_value = False
    dataset_id = uuid4()

    def save(*, dataset_id: UUID, examples: list[dict]) -> None:
        store.list_examples.return_value = [
            Example(id=uuid4(), dataset_id=dataset_id, **row) for row in examples
        ]

    store.create_dataset.return_value.id = dataset_id
    store.create_examples.side_effect = save
    data = experiment.examples(store, "fixture", expanded=expanded)
    store.has_dataset.return_value = True
    assert experiment.examples(store, "fixture", expanded=expanded) == data
    store.create_examples.assert_called_once()
    with patch.object(runner, "run", return_value={"answer": "{}"}) as run:
        experiment.experiment(
            Client(api_key="fixture", auto_batch_tracing=False),
            data,
            "minimal",
            "fixture",
            "snapshot",
            upload=False,
        )
    assert run.call_count == (12 if expanded else 4)
    for call, row in zip(run.call_args_list, data, strict=True):
        assert row.inputs and call.args[4] == row.inputs["files"]
    store.list_examples.return_value.pop()
    with pytest.raises(ValueError, match="Dataset differs"):
        experiment.examples(store, "fixture", expanded=expanded)


def test_replay_and_usage() -> None:
    usage = runner.TrialUsage()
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
    assert "20/4; last call input/output: 10/2" in usage.status(10)
    assert usage.usage_metadata["fixture"]["total_tokens"] == 24
    usage.on_chat_model_start({}, [[observation]], run_id=uuid4())
    report = usage.status(0, freehand=True)
    assert "context ~0 tokens | last reported input 10" in report
    assert "total in 20 (cached unknown) out 4 (reported calls only)" in report


def test_reports_preserve_prefix() -> None:
    middleware = runner.meter(runner.TrialUsage())
    request = Mock(
        system_message=None, messages=[ToolMessage(content="first", tool_call_id="a")]
    )
    handler = Mock()
    middleware.wrap_model_call(request, handler)
    first = request.override.call_args.kwargs["messages"][0].text
    assert "[Runtime usage]" in first
    request.messages.append(ToolMessage(content="next", tool_call_id="b"))
    middleware.wrap_model_call(request, handler)
    previous, current = request.override.call_args.kwargs["messages"]
    assert previous.text == first
    assert current.text.count("[Runtime usage]") == 1
    assert request.messages[0].text == "first"


def test_configured_meter_reports_capacity() -> None:
    usage = runner.TrialUsage(
        counter=lambda messages: sum(len(m.text) for m in messages), capacity=100
    )
    request = Mock(
        system_message=None,
        messages=[ToolMessage(content="123456789", tool_call_id="a")],
    )
    runner.meter(usage).wrap_model_call(request, Mock())
    assert "9/100 (9.0%)" in request.override.call_args.kwargs["messages"][0].text


def test_freehand_footer():
    usage = runner.TrialUsage(capacity=1000)
    with patch("tokens.monotonic", side_effect=[10, 100]):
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
            usage.status(400, freehand=True)
            == "[harness] turn 2 | context ~400 / 1,000 tokens (40.0%) | remaining ~600 tokens | last reported input 300,000 | total in 400,000 (cached 100,000) out 200 | ~$5.57 | 1.5 min elapsed"
        )


def test_other_provider_uses_native_defaults() -> None:
    with patch.object(runner, "init_chat_model") as init:
        runner.trial_model("anthropic:fixture")
    init.assert_called_once_with("anthropic:fixture")


def test_projected_meter_retry() -> None:
    usage = runner.TrialUsage(counter=lambda ms: sum(len(m.text) for m in ms))
    meter = runner.meter(usage, freehand=True)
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
    assert outgoing[1].text == first
    assert f"context ~{104 + len(first)} /" in outgoing[-1].text
    request.messages = request.messages[-1:]
    meter.wrap_model_call(request, Mock())
    tool, report = request.override.call_args.kwargs["messages"]
    assert tool.text == "y"
    assert "context ~4 / 100 tokens (4.0%) | remaining ~96 tokens" in report.text
