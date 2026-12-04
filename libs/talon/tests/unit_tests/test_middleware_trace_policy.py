"""Trace payload coverage for Talon's middleware hooks."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import HumanMessage
from langsmith import utils as langsmith_utils

from deepagents_talon.background import BackgroundSubagents
from deepagents_talon.mcp_middleware import TalonMCPMiddleware
from deepagents_talon.memory import TalonMemoryMiddleware
from deepagents_talon.messaging import ProgressMessages
from deepagents_talon.model_selection import ModelSelectionMiddleware, SelectedModelSummarization
from deepagents_talon.result_paging import ToolResultPaging
from deepagents_talon.runtime import _TalonSkillsMiddleware
from deepagents_talon.subagent_control import SubagentControlMiddleware
from deepagents_talon.subagents import TaskTools

if TYPE_CHECKING:
    from langchain.agents.middleware.types import AgentMiddleware


def test_ambient_tracing_is_disabled() -> None:
    assert os.environ.get("LANGSMITH_TRACING") == "false"
    assert os.environ.get("LANGSMITH_TRACING_V2") == "false"
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"
    assert langsmith_utils.tracing_is_enabled() is False
    assert {
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
        "LANGSMITH_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGSMITH_ENDPOINT",
    }.isdisjoint(os.environ)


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
