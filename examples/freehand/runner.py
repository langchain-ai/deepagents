"""Run a Freehand agent in an isolated LangSmith sandbox."""

import argparse
from collections.abc import Callable
from contextvars import ContextVar
from functools import cache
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

from meter import SessionUsage, meter
from working import EditableContext


class DescribedCommand(ExecuteSchema):
    description: str = Field(
        description=(
            "Required: describe what the command does in plain, active language in the user's language. "
            "Describe the action, not internal reasoning. Do not repeat the command, flags or paths. "
            "The reader may see only this description. For simple commands use about 5–10 words, "
            "such as 'Show working tree status' for git status. Explain the purpose of pipelines "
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


_assembly: ContextVar[tuple[LangSmithSandbox, SessionUsage, str]] = ContextVar(
    "freehand_assembly"
)


def freehand_profile(*, responses: bool = False) -> HarnessProfile:
    """Compose Freehand behavior without registering live sandbox resources."""

    def build_middleware() -> list[AgentMiddleware]:
        resources = _assembly.get(None)
        if resources is None:
            raise RuntimeError("Use create_freehand_agent to bind a Freehand sandbox")
        backend, usage, session_dir = resources
        stack: list[AgentMiddleware] = [
            EditableContext(backend, session_dir),
            meter(usage),
            describe_commands,
        ]
        if responses:
            stack.append(responses_instructions)
        return stack

    return HarnessProfile(
        excluded_tools=frozenset(
            {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete"}
        ),
        system_prompt_suffix="",
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        excluded_middleware=frozenset({SummarizationMiddleware}),
        base_system_prompt=(
            "You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, "
            "executes the tools you call, and appends their results. Nothing else is decided for you. "
            "How you approach the task, how you use your context, and so on are all yours to manage. "
            "We do not restrict how you complete the task; your goal is to complete it as efficiently and accurately as possible, giving it your best effort.\n\nTool: execute.\n\n"
            "Your editable context is stored in {freehand_path}. The framework writes it after every turn. "
            "You can remove, shorten or reorganize your working history. Keep tool exchanges intact and preserve call metadata. The framework loads your edits before the next turn and reports the result. "
            "Good context management should reduce overhead and remove irrelevant information from the context so you can stay more focused and do better work.\n\n"
            "After each turn the framework appends one line with the turn number, the current context size, tokens and cost so far, and elapsed time. "
            "When the task is done, reply without calling a tool: that reply ends the task, so say what was produced and where."
        ),
        extra_middleware=build_middleware,
        tool_description_overrides={
            "execute": (
                "Run a shell command in the sandbox working directory. Returns combined stdout+stderr "
                "and the exit code. Use timeout to set the limit in seconds. "
                "For a job that should keep running, start it detached and log to a file: nohup CMD > LOG 2>&1 &  then read LOG later."
            )
        },
    )


def freehand_model(model: str) -> BaseChatModel:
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


@cache
def _register_freehand(model: str) -> None:
    """Register once because the SDK merges successive middleware factories."""
    register_harness_profile(
        model, freehand_profile(responses=model.startswith("openai:"))
    )


def create_freehand_agent(
    model: str,
    backend: LangSmithSandbox,
    *,
    session_dir: str = "/agent",
    checkpointer: BaseCheckpointSaver | None = None,
    usage: SessionUsage | None = None,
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
    llm = freehand_model(model)
    collector = usage if usage is not None else SessionUsage()
    _register_freehand(model)
    token = _assembly.set((backend, collector, session_dir))
    try:
        agent = create_deep_agent(
            model=llm,
            backend=backend,
            checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        )
    finally:
        _assembly.reset(token)
    return agent.with_config(callbacks=[collector])


def run(model: str, snapshot: str, task: str) -> str:
    """Run one task and release the sandbox even if inference fails."""
    with SandboxClient() as client:
        sandbox = client.create_sandbox(snapshot_id=snapshot, idle_ttl_seconds=600)
        try:
            agent = create_freehand_agent(model, LangSmithSandbox(sandbox))
            result = agent.invoke(
                {"messages": [{"role": "user", "content": task}]},
                config={
                    "configurable": {"thread_id": str(uuid4())},
                    "recursion_limit": 400,
                },
            )
            return result["messages"][-1].text
        finally:
            client.delete_sandbox(sandbox.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--model", required=True, help="provider:model")
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    print(run(args.model, args.snapshot, args.task))
