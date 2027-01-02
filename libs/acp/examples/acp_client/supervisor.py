"""Run a Deep Agents supervisor that delegates one task to a local ACP agent."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from deepagents import CompiledSubAgent, create_deep_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from examples.acp_client.stdio_client import TrustedAgent, delegate

FAKE_AGENT = Path(__file__).with_name("fake_agent.py")


class ScriptedSupervisor(BaseChatModel):
    """Call the ACP subagent once, then report its reply; no provider is involved."""

    @property
    def _llm_type(self) -> str:
        return "local-acp-demo"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedSupervisor:  # noqa: ARG002  # tools are scripted
        """Ignore tool schemas; the replies are scripted."""
        return self

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:  # noqa: ARG002  # scripted reply
        last = messages[-1]
        reply = (
            AIMessage(f"Supervisor received: {last.text}")
            if isinstance(last, ToolMessage)
            else AIMessage(
                "",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "subagent_type": "local-reviewer",
                            "description": "Check the local fixture.",
                        },
                        "id": "acp-demo-task",
                    }
                ],
            )
        )
        return ChatResult(generations=[ChatGeneration(message=reply)])


def acp_subagent(agent: TrustedAgent) -> CompiledSubAgent:
    """Wrap one trusted ACP agent as an isolated Deep Agents subagent."""

    async def run(state: dict[str, list[BaseMessage]]) -> dict[str, list[BaseMessage]]:
        task = state["messages"][-1]
        if not isinstance(task, HumanMessage):
            msg = "Expected the delegated task as the last message."
            raise TypeError(msg)
        return {"messages": [AIMessage(await delegate(agent, task.text))]}

    return {
        "name": "local-reviewer",
        "description": "Checks the local fixture using a trusted ACP agent.",
        "mode": "isolated",
        "runnable": RunnableLambda(run),
    }


async def main() -> None:
    """Run the delegation smoke check, or the timeout smoke check with `--timeout`."""
    os.environ["LANGSMITH_TRACING"] = "false"
    timeout_smoke = "--timeout" in sys.argv
    expected = (
        "Supervisor received: ACP delegation timed out; agent acknowledged cancellation."
        if timeout_smoke
        else "Supervisor received: Fixture checked. Permission denied."
    )
    with tempfile.TemporaryDirectory(prefix="deep-agents-acp-") as cwd:
        agent = TrustedAgent(
            command=Path(sys.executable),
            args=(str(FAKE_AGENT), *(["--wait-for-cancel"] if timeout_smoke else [])),
            cwd=await asyncio.to_thread(Path(cwd).resolve),
            timeout_seconds=2 if timeout_smoke else 5,
        )
        supervisor = create_deep_agent(model=ScriptedSupervisor(), subagents=[acp_subagent(agent)])
        result = await supervisor.ainvoke(
            {"messages": [HumanMessage("Delegate a fixture check, then report the result.")]}
        )
    answer = result["messages"][-1].text
    if answer != expected:
        msg = f"Unexpected supervisor answer: {answer!r}"
        raise SystemExit(msg)
    sys.stdout.write(f"{answer}\n")


if __name__ == "__main__":
    asyncio.run(main())
