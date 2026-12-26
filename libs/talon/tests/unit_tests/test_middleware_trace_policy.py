"""Trace payload coverage for Talon's middleware hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.langchain import wait_for_all_tracers
from langsmith import get_tracing_context, tracing_context, utils as langsmith_utils

from deepagents_talon.background import BackgroundSubagents
from deepagents_talon.mcp_middleware import TalonMCPMiddleware
from deepagents_talon.memory import TalonMemoryMiddleware
from deepagents_talon.messaging import ProgressMessages
from deepagents_talon.model_selection import ModelSelectionMiddleware, SelectedModelSummarization
from deepagents_talon.result_paging import ToolResultPaging
from deepagents_talon.runtime import _TalonSkillsMiddleware
from deepagents_talon.subagent_control import SubagentControlMiddleware
from deepagents_talon.subagents import TaskTools
from tests.conftest import isolate_langsmith

if TYPE_CHECKING:
    from langchain.agents.middleware.types import AgentMiddleware


@pytest.mark.parametrize("namespace", ["LANGSMITH", "LANGCHAIN"])
def test_ambient_tracing_requires_explicit_mock_opt_in(
    monkeypatch: pytest.MonkeyPatch, namespace: str
) -> None:
    monkeypatch.delenv("LANGSMITH_TRACING_V2")
    monkeypatch.setenv(f"{namespace}_TRACING_V2", "true")
    monkeypatch.setenv(f"{namespace}_API_KEY", "synthetic-placeholder")
    langsmith_utils.get_env_var.cache_clear()
    ambient = {**get_tracing_context(), "enabled": None}
    assert langsmith_utils.tracing_is_enabled(ambient) is True
    assert langsmith_utils.get_api_key(None) == "synthetic-placeholder"

    isolate_langsmith(monkeypatch)

    assert langsmith_utils.tracing_is_enabled(ambient) is False
    assert langsmith_utils.get_api_key(None) is None
    client = Mock()
    runnable = RunnableLambda(str.upper)
    with tracing_context(client=client):
        assert runnable.invoke("synthetic") == "SYNTHETIC"
    wait_for_all_tracers()
    client.create_run.assert_not_called()

    with tracing_context(enabled=True, client=client, project_name="isolated-mock"):
        assert runnable.invoke("synthetic") == "SYNTHETIC"
    wait_for_all_tracers()
    client.create_run.assert_called_once()
    assert client.create_run.call_args.kwargs["session_name"] == "isolated-mock"


@pytest.mark.parametrize(
    "middleware",
    [
        BackgroundSubagents,
        TalonMCPMiddleware,
        TalonMemoryMiddleware,
        ProgressMessages,
        ModelSelectionMiddleware,
        SelectedModelSummarization,
        ToolResultPaging,
        _TalonSkillsMiddleware,
        SubagentControlMiddleware,
        TaskTools,
    ],
    ids=lambda middleware: middleware.__name__,
)
def test_middleware_omits_hook_inputs_from_trace(middleware: type[AgentMiddleware]) -> None:
    policy = middleware.trace_policy
    assert policy is not None
    assert policy.process_inputs is not None
    assert policy.process_inputs({"messages": [HumanMessage(content="conversation history")]}) == {}
