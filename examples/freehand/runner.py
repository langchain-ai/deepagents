"""Run one arm per process because harness profiles are process-wide."""

from dataclasses import replace
import argparse
import json
import os
from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends.langsmith import LangSmithSandbox
from deepagents.middleware.filesystem import ExecuteSchema
from deepagents.middleware.summarization import SummarizationMiddleware
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
)
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langsmith.sandbox import SandboxClient
from pydantic import Field

from tokens import TrialUsage, meter
from working import EditableContext

ARMS = ("stock", "minimal", "metered", "editable")
TASK = "Sum paid cents by store in /tmp/orders.csv. Reply only with a JSON object mapping store names to integer totals."
ORDERS = "store,status,cents\neast,paid,37\nwest,void,12\neast,paid,19\nwest,paid,83\n"
PROMPT = "You have a shell in a disposable Linux sandbox. The execute tool runs commands there."


class DescribedCommand(ExecuteSchema):
    description: str = Field(
        description=(
            "Required: describe what the command does in plain, active language in the user’s language. "
            "Describe the action, not internal reasoning. Do not repeat the command, flags or paths. "
            "The reader may see only this description. For simple commands use about 5–10 words, "
            "such as ‘Show working tree status’ for git status. Explain the purpose of pipelines "
            "and unfamiliar options in enough detail to understand their effect."
        )
    )


@wrap_model_call
def describe_commands(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Require descriptions on the wire without changing the sandbox command."""
    tools = [
        tool.model_copy(update={"args_schema": DescribedCommand})
        if isinstance(tool, BaseTool) and tool.name == "execute"
        else tool
        for tool in request.tools
    ]
    return handler(request.override(tools=tools))


@wrap_model_call
def responses_instructions(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Send the assembled text once, outside the Responses input history."""
    if request.system_message is None:
        return handler(request)
    return handler(
        request.override(
            system_message=None,
            model_settings={
                **request.model_settings,
                "instructions": request.system_message.text,
            },
        )
    )


def shell_profile(
    context: EditableContext | None = None, *, responses: bool = False
) -> HarnessProfile:
    """Editable extends the shell profile with its own prompt and command schema."""
    profile = HarnessProfile(
        base_system_prompt=PROMPT,
        excluded_tools=frozenset(
            {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete"}
        ),
        system_prompt_suffix="",
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    )
    if context is None:
        return profile
    return replace(
        profile,
        base_system_prompt=(
            "You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, "
            "executes the tools you call, and appends their results. Nothing else is decided for you. "
            "How you approach the task, how you use your context, and so on are all yours to manage. "
            "We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.\n\nTool: execute.\n\n"
            f"Your editable context is stored in {context.path}. The framework writes it after every turn. "
            "You can remove, shorten or reorganize your working history. Keep tool exchanges intact and preserve reasoning and call metadata. The framework loads your edits before the next turn and reports the result. "
            "Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work.\n\n"
            "After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. "
            "When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where."
        ),
        extra_middleware=(describe_commands, responses_instructions)
        if responses
        else (describe_commands,),
        tool_description_overrides={
            "execute": (
                "Run a shell command in the sandbox working directory. Returns combined stdout+stderr "
                "and the exit code. Use timeout to set the limit in seconds. "
                "For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
            )
        },
    )


def trial_model(model: str) -> BaseChatModel:
    """Keep Responses-specific options off other providers' requests."""
    if not model.startswith("openai:"):
        return init_chat_model(model)
    return init_chat_model(
        model,
        use_responses_api=True,
        reasoning={"effort": "high"},
        store=False,
        include=["reasoning.encrypted_content"],
        output_version="responses/v1",
        model_kwargs={"prompt_cache_key": str(uuid4())},
    )


def create_freehand_agent(
    model: str,
    backend: LangSmithSandbox,
    *,
    session_dir: str = "/agent",
    checkpointer: BaseCheckpointSaver | None = None,
    usage: TrialUsage | None = None,
) -> CompiledStateGraph:
    """Build one synchronous session per sandbox directory and usage collector.

    Args:
        model: Provider-qualified chat model.
        backend: Shell sandbox retained across resumes.
        session_dir: Isolated writable directory for this thread.
        checkpointer: Reuse with the same thread ID to resume.
        usage: Reuse to retain cumulative resource counters across invocations.

    Returns:
        A shell-only agent with editable context and overflow recovery.
    """
    llm = trial_model(model)
    collector = usage if usage is not None else TrialUsage()
    context = EditableContext(
        backend, session_dir, anthropic=model.startswith("anthropic:")
    )
    register_harness_profile(
        model, shell_profile(context, responses=model.startswith("openai:"))
    )
    agent = create_deep_agent(
        model=llm,
        backend=backend,
        middleware=[
            SummarizationMiddleware(model=llm, backend=backend, trigger=None),
            context,
            meter(collector, freehand=True),
        ],
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
    )
    return agent.with_config(callbacks=[collector])


def build_agent(
    model: str,
    backend: LangSmithSandbox,
    *,
    minimal: bool,
    editable: bool = False,
    feedback: TrialUsage | None = None,
) -> CompiledStateGraph:
    """Use overflow recovery without routine summarization for editable trials."""
    if editable:
        if not minimal:
            raise ValueError("Editable context requires the shell profile")
        return create_freehand_agent(
            model,
            backend,
            session_dir=os.environ.get("FREEHAND_SESSION", "/agent"),
            usage=feedback,
        )
    llm = trial_model(model)
    middleware: list[AgentMiddleware] = []
    if feedback is not None:
        middleware.append(meter(feedback, freehand=True))
    if minimal:
        register_harness_profile(model, shell_profile())
    return create_deep_agent(
        model=llm, backend=backend, middleware=middleware, checkpointer=InMemorySaver()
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
                    "callbacks": [] if arm == "editable" else [usage],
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
