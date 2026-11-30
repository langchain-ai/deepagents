"""Harness variants that eval tests can run against without being edited.

A *harness* is the set of extra middleware layered on top of the stock
`create_deep_agent` stack. Evals hold the model fixed (`--model`) and vary the
harness (`--agent-factory`) so the same dataset compares middleware designs.

Register a new variant by adding an entry to `HARNESSES`. Each entry is a
zero-argument callable that builds *fresh* middleware instances, so no
middleware object is ever shared between two agents (or two tests).
"""

from __future__ import annotations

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
