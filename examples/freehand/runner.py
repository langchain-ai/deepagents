"""Run one arm per process because harness profiles are process-wide."""

import argparse
import json
import os
from time import perf_counter
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langchain.agents.middleware import AgentMiddleware
from langchain_openai import ChatOpenAI
from langsmith.sandbox import SandboxClient
from tokens import TrialUsage, meter
from working import EditableContext

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends.langsmith import LangSmithSandbox
from deepagents.middleware.summarization import SummarizationMiddleware

ARMS = ("stock", "minimal", "metered", "editable")
TASK = "Sum paid cents by store in /tmp/orders.csv. Reply only with a JSON object mapping store names to integer totals."
ORDERS = "store,status,cents\neast,paid,37\nwest,void,12\neast,paid,19\nwest,paid,83\n"
PROMPT = "You have a shell in a disposable Linux sandbox. The execute tool runs commands there."


def build_agent(
    model: str,
    backend: LangSmithSandbox,
    *,
    minimal: bool,
    editable: bool = False,
    feedback: TrialUsage | None = None,
) -> CompiledStateGraph:
    """Use overflow recovery without routine summarization for editable trials."""
    if not model.startswith("openai:"):
        raise ValueError("All arms require an openai: Responses model")
    responses = ChatOpenAI(
        model=model.removeprefix("openai:"),
        use_responses_api=True,
        reasoning={"effort": "high"},
        store=False,
        include=["reasoning.encrypted_content"],
        output_version="responses/v1",
        model_kwargs={"prompt_cache_key": str(uuid4())},
    )
    if not minimal:
        return create_deep_agent(
            model=responses, backend=backend, checkpointer=InMemorySaver()
        )
    prompt = PROMPT
    middleware: list[AgentMiddleware] = []
    if editable:
        if feedback is None:
            raise ValueError("Editable trials require usage feedback")
        context = EditableContext(backend, os.environ.get("FREEHAND_SESSION", "/agent"))
        prompt = (
            "You are a coding agent in a disposable Linux sandbox. The framework sends you this"
            " conversation, runs your tool calls, and appends their results. Nothing else is decided for you."
            " How you approach the task and manage your context is up to you. Complete the task"
            " as efficiently and accurately as possible.\n\nTool: execute (shell commands).\n\n"
            f"Your editable context is in {context.path}. The framework writes it each turn."
            " You can shorten tool outputs, remove exchanges or reorganize them. Your valid edits"
            " determine what you see next. Good context management can reduce overhead and remove"
            " irrelevant information so you can stay focused and do better work.\n\n"
            "After each turn the framework reports the turn number, context size, tokens and cost"
            " so far, and elapsed time. When done, reply without calling a tool to end the task."
        )
        middleware = [
            SummarizationMiddleware(model=responses, backend=backend, trigger=None),
            context,
        ]
    if feedback is not None:
        middleware.append(meter(feedback, freehand=True))
    register_harness_profile(
        model,
        HarnessProfile(
            base_system_prompt=prompt,
            tool_description_overrides={
                "execute": (
                    "Run a shell command in the sandbox working directory. Returns combined "
                    "stdout and stderr and the exit code. Use timeout to set a time limit in seconds. "
                    "For a job that should keep running, start it detached and redirect its output to a file."
                )
            }
            if editable
            else {},
            excluded_tools=frozenset(
                {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete"}
            ),
            system_prompt_suffix="",
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    return create_deep_agent(
        model=responses,
        backend=backend,
        middleware=middleware,
        checkpointer=InMemorySaver(),
    )


def passed(answer: str, expected: dict[str, int]) -> bool:
    """Grade the final response independently of the sandbox."""
    try:
        totals = json.loads(answer)
    except json.JSONDecodeError:
        return False
    return totals == expected and all(
        isinstance(value, int) for value in totals.values()
    )


def run(
    model: str,
    arm: str,
    snapshot: str,
    task: str = TASK,
    files: dict[str, str] | None = None,
) -> dict[str, object]:
    """Run the same fixture in a fresh sandbox and collect usage across model calls."""
    with SandboxClient() as client:
        sandbox = client.create_sandbox(snapshot_id=snapshot, idle_ttl_seconds=600)
        try:
            for path, content in (
                files if files is not None else {"/tmp/orders.csv": ORDERS}
            ).items():
                sandbox.write(path, content)
            usage = TrialUsage()
            agent = build_agent(
                model,
                LangSmithSandbox(sandbox),
                minimal=arm != "stock",
                editable=arm == "editable",
                feedback=usage if arm in {"metered", "editable"} else None,
            )
            start = perf_counter()
            result = agent.invoke(
                {"messages": [{"role": "user", "content": task}]},
                config={
                    "callbacks": [usage],
                    "configurable": {"thread_id": str(uuid4())},
                    "recursion_limit": 40,
                    "run_name": f"freehand-{arm}",
                },
            )
            elapsed = perf_counter() - start
            return {
                "arm": arm,
                "model": model,
                "snapshot": snapshot,
                "answer": result["messages"][-1].text,
                "seconds": elapsed,
                "usage": usage.usage_metadata or None,
                "model_calls": usage.calls,
            }
        finally:
            client.delete_sandbox(sandbox.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument(
        "--snapshot", required=True, help="LangSmith sandbox snapshot ID"
    )
    args = parser.parse_args()
    if ":" not in args.model:
        parser.error("Specify provider:model")
    result = run(args.model, args.arm, args.snapshot)
    result["passed"] = passed(str(result["answer"]), {"east": 56, "west": 83})
    print(json.dumps(result))
