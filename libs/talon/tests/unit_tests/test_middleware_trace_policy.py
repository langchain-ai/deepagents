"""Trace payload coverage for Talon's middleware hooks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langchain_core.messages import HumanMessage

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
