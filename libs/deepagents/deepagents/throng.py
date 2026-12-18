"""Delegate read-only repository planning to Throng inside a caller-selected sandbox."""

from __future__ import annotations

import base64
import json
from typing import TYPE_CHECKING

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from deepagents.middleware.subagents import CompiledSubAgent

if TYPE_CHECKING:
    from langgraph.graph import MessagesState

    from deepagents.backends.protocol import ExecuteResponse, SandboxBackendProtocol


def _command(state: MessagesState, *, install: bool) -> str:
    messages = state["messages"]
    if not messages or not isinstance(messages[-1], HumanMessage) or not messages[-1].text.strip():
        msg = "Throng needs a non-empty text task."
        raise ValueError(msg)
    # The shell-only backend may be remote. Keep arbitrary task text out of its shell grammar.
    payload = base64.b64encode(messages[-1].text.encode()).decode("ascii")
    launcher = "mise --no-config x aqua:Mattbusel/throng@0.5.20 -- throng" if install else "throng"
    return f"printf %s {payload} | base64 -d | {launcher} --repo . --mode plan --json -p -"


def _plan(response: ExecuteResponse) -> MessagesState:
    if response.exit_code != 0 or response.truncated:
        msg = "Throng planning failed or output was truncated. Check the sandbox installation, model configuration, and output limit."
        raise RuntimeError(msg)
    for line in reversed(response.output.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            outcome = event.get("outcome")
            text = outcome.get("text") if isinstance(outcome, dict) and not outcome.get("stopped") else None
            if event.get("exit_code") == 0 and isinstance(text, str) and text.strip():
                return {"messages": [AIMessage(content=text)]}
            break
    msg = "Throng returned no successful final plan."
    raise RuntimeError(msg)


def create_throng_subagent(*, backend: SandboxBackendProtocol, install: bool = False) -> CompiledSubAgent:
    """Delegate repository planning through the parent agent's `task` tool.

    !!! warning "Experimental"

        Registering this subagent allows the parent model to run Throng in the
        supplied backend. Use a trusted checkout in an isolated sandbox. Throng
        sends tasks and repository context to its configured model, which may
        incur charges. Encoded task text may appear in backend command logs.

    Args:
        backend: POSIX sandbox rooted at the repository with `base64 -d` and
            Throng model credentials configured. The backend controls timeouts.
        install: Allow mise in the sandbox to fetch and run Throng 0.5.20
            from GitHub on delegation. Otherwise use `throng` on the sandbox PATH.

    Returns:
        A planning subagent for `create_deep_agent(subagents=[...])`.
        Only the final answer is returned to the parent.
    """

    def plan(state: MessagesState) -> MessagesState:
        return _plan(backend.execute(_command(state, install=install)))

    async def aplan(state: MessagesState) -> MessagesState:
        return _plan(await backend.aexecute(_command(state, install=install)))

    return CompiledSubAgent(
        name="throng",
        description="Inspect the current repository and propose an implementation plan without applying edits.",
        runnable=RunnableLambda(plan, afunc=aplan),
    )
