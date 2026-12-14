"""Run one arm per process because harness profiles are process-wide."""

import argparse
import json
from time import perf_counter

from langgraph.graph.state import CompiledStateGraph
from langsmith.sandbox import SandboxClient
from tokens import TrialUsage, meter

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends.langsmith import LangSmithSandbox
from deepagents.middleware.summarization import SummarizationMiddleware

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
    if not minimal:
        return create_deep_agent(model=model, backend=backend)
    prompt = PROMPT
    middleware = []
    if editable:
        if feedback is None:
            raise ValueError("Editable trials require usage feedback")
        path = "/tmp/context-edits.json"
        prompt += f' You can replace earlier shell observations in your working context by writing a JSON object to {path}, mapping observation numbers to replacement text (e.g. {{"1":"summary","2":""}}). Omit a key to restore the original. Edits apply on the next turn.'
        if backend.upload_files([(path, b"{}")])[0].error:
            raise RuntimeError("Cannot initialize context edits")

        def read_edits() -> bytes:
            result = backend.execute(
                f"test -f {path} && head -c 65537 {path}", timeout=5
            )
            return (
                result.output.encode()
                if result.exit_code == 0 and not result.truncated
                else b"{}"
            )

        middleware = [
            SummarizationMiddleware(model=model, backend=backend, trigger=None),
            meter(feedback, read_edits),
        ]
    elif feedback:
        middleware = [meter(feedback)]
    register_harness_profile(
        model,
        HarnessProfile(
            base_system_prompt=prompt,
            excluded_tools=frozenset(
                {"ls", "read_file", "write_file", "edit_file", "glob", "grep", "delete"}
            ),
            system_prompt_suffix="",
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )
    return create_deep_agent(model=model, backend=backend, middleware=middleware)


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
    parser.add_argument("arm", choices=["stock", "minimal", "metered", "editable"])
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
