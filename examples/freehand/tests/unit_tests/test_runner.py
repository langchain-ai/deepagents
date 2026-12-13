"""Check actual SDK model requests without sandbox or model API calls."""

from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

import runner


@pytest.mark.parametrize("arm", ["stock", "minimal"])
def test_model_request_and_grading(arm: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    model = Mock()
    model.invoke.return_value = AIMessage(content='{"west":83,"east":56}')
    with (
        patch.object(ChatOpenAI, "bind_tools", return_value=model) as bind,
        patch.object(runner, "SandboxClient"),
    ):
        result = runner.run(f"openai:fixture-{arm}", arm, "snapshot")
    tools = {tool.name for tool in bind.call_args.args[0]}
    if arm == "minimal":
        assert tools == {"execute"}
        assert model.invoke.call_args.args[0][0].text.strip() == runner.PROMPT
    else:
        assert {"execute", "read_file", "task"} <= tools
    assert result["passed"] is True
    assert model.invoke.call_args.args[0][-1].text == runner.TASK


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
    assert not runner.passed("no result")
    assert not runner.passed('{"west":95,"east":56}')
