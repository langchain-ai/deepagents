"""Harness variants that eval tests can run against without being edited.

A *harness* is the set of extra middleware layered on top of the stock
`create_deep_agent` stack. Evals hold the model fixed (`--model`) and vary the
harness (`--agent-factory`) so the same dataset compares middleware designs.

Register a new variant by adding an entry to `HARNESSES`. Each entry is a
zero-argument callable that builds *fresh* middleware instances, so no
middleware object is ever shared between two agents (or two tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any

import deepagents

from tests.evals.middlewares.early_return_middleware import EarlyReturnMiddleware

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from langchain.agents.middleware import AgentMiddleware

DEFAULT_HARNESS = "default"

HARNESSES: dict[str, Callable[[], Sequence[AgentMiddleware]]] = {
    # Stock deep agent: no extra middleware, `create_deep_agent` is left unpatched.
    DEFAULT_HARNESS: tuple,
    "early-return": lambda: [EarlyReturnMiddleware(never_disable=True)],
}


@dataclass(frozen=True)
class TestSubset:
    """Tests worth running when comparing a harness against `default`.

    Patterns are `fnmatch` globs over `<module file>::<test function>`, without
    parametrization, e.g. `test_memory.py::test_memory_basic_recall` or
    `test_file_operations.py::*`. A test is kept when it matches an `include`
    pattern and no `exclude` pattern. Prefer `exclude` when most of the suite
    is relevant, and a whitelist when only a few modules are.
    """

    __test__ = False  # not a pytest test class, despite the name

    include: tuple[str, ...] = ("*",)
    exclude: tuple[str, ...] = ()

    def matches(self, key: str) -> bool:
        """Return whether the test identified by `key` belongs to the subset."""
        included = any(fnmatchcase(key, pattern) for pattern in self.include)
        return included and not any(fnmatchcase(key, pattern) for pattern in self.exclude)


HARNESS_SUBSETS: dict[str, TestSubset] = {
    # Early return skips the final LLM generation when a tool's raw output already
    # answers the user. Keep the tests where that is likely (file operations, tool
    # selection, short lookup chains), plus damage control: cases where early
    # return must NOT kick in because the answer needs an LLM-written message
    # (follow-up questions, multi-answer synthesis, memory-driven replies).
    # Left out: harness-agnostic suites (auto mode, goal tools, langchain todo),
    # and unrelated or expensive ones (skills, summarization, rubric loops,
    # external benchmarks, multi-turn memory). About 75 tests.
    "early-return": TestSubset(
        include=(
            # Positive: tool output is often the final answer.
            "test_file_operations.py::*",
            "test_tool_selection.py::*",
            "test_tool_usage_relational.py::*",
            "test_tool_usage_incident_graph.py::test_single_tool_*",
            "test_tool_usage_incident_graph.py::test_two_tools_*",
            "test_tool_usage_incident_graph.py::test_three_tools_*",
            "test_tool_usage_incident_graph.py::test_four_tools_incident_to_oncall_name",
            # Damage control: the final message must come from the model.
            "test_tool_usage_incident_graph.py::test_multi_question_three_independent_simple_lookups",
            "test_tool_usage_incident_graph.py::test_aggregation_active_incident_count_by_team",
            "test_followup_quality.py::*",
            "test_memory.py::test_memory_basic_recall",
            "test_memory.py::test_memory_influences_file_content",
            "test_memory.py::test_memory_prevents_unnecessary_file_reads",
            "test_todos.py::*",
            "test_subagents.py::*",
            "test_system_prompt.py::*",
        ),
    ),
}


def make_agent_factory(
    build_middleware: Callable[[], Sequence[AgentMiddleware]],
) -> Callable[..., Any]:
    """Wrap `create_deep_agent` so every agent it builds gets the harness middleware.

    The wrapper keeps `create_deep_agent`'s signature, so it can stand in for it
    inside test modules. Middleware a test passes explicitly is kept and runs
    after the harness middleware.

    Args:
        build_middleware: Returns new middleware instances for each agent.

    Returns:
        A drop-in replacement for `create_deep_agent`.
    """

    def factory(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401  # mirrors create_deep_agent
        test_middleware = list(kwargs.pop("middleware", None) or ())
        merged = [*build_middleware(), *test_middleware]
        # Resolve through the package: this module's own globals must not hold a
        # `create_deep_agent` name, or the conftest patch would make it recurse.
        return deepagents.create_deep_agent(*args, middleware=merged, **kwargs)

    return factory
