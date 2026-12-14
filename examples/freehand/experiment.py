"""Run one harness against the shared LangSmith dataset."""

import argparse

from langsmith import Client
from langsmith.schemas import Example

import challenge
import runner

CASES = {
    "orders": (
        runner.TASK,
        {"/tmp/orders.csv": runner.ORDERS},
        {"east": 56, "west": 83},
    ),
    "join": (
        "Join /tmp/accounts.csv to /tmp/events.csv by id. Ignore unknown ids. Reply only with a JSON object mapping teams to total integer minutes.",
        {
            "/tmp/accounts.csv": "id,team\n1,red\n2,blue\n3,red\n",
            "/tmp/events.csv": "id,minutes\n3,11\n4,90\n2,17\n1,9\n2,2\n",
        },
        {"red": 20, "blue": 19},
    ),
    "logs": (
        "In /tmp/events.log count distinct request IDs with ERROR by service. Reply only with a JSON object mapping services to integer counts.",
        {
            "/tmp/events.log": "".join(f"INFO api r{i}\n" for i in range(3000))
            + "ERROR api r1\nERROR worker r5\nERROR api r1\nERROR api r2\n"
        },
        {"api": 2, "worker": 1},
    ),
    "debug": (
        "Inspect /tmp/pricing.py. Determine the first nonnegative integer input where price differs from its docstring and reply only with JSON integer fields input, expected, actual.",
        {
            "/tmp/pricing.py": 'def price(n):\n    """Charge 8 cents per item for 12 or more items, otherwise 10 cents each."""\n    return n * (8 if n > 12 else 10)\n'
        },
        {"input": 12, "expected": 96, "actual": 120},
    ),
}


def examples(client: Client, name: str, *, expanded: bool = False) -> list[Example]:
    """Reuse identical example IDs and fail closed on edited or incomplete datasets."""
    cases = challenge.CASES if expanded else CASES
    rows = [
        {
            "inputs": {
                "case": key,
                "task": task
                + (
                    " Use /tmp/archive-*.log in ascending line ID order."
                    if key.startswith("evidence-")
                    else ""
                )
                + (
                    " Reply only with a JSON object with integer values."
                    if expanded
                    else ""
                ),
                "files": files,
            },
            "outputs": {"expected": expected},
        }
        for key, (task, files, expected) in cases.items()
    ]
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name)
        client.create_examples(dataset_id=dataset.id, examples=rows)
    saved = list(client.list_examples(dataset_name=name))
    if len(saved) != len(rows) or any(
        not any(
            e.inputs == row["inputs"] and e.outputs == row["outputs"] for e in saved
        )
        for row in rows
    ):
        raise ValueError(
            "Dataset differs from the fixtures. Choose a new dataset name."
        )
    return sorted(saved, key=lambda e: (e.inputs or {})["case"])


def correct(outputs: dict, reference_outputs: dict) -> dict:
    """Compare parsed JSON to the hidden reference, ignoring key order."""
    return {
        "key": "correct",
        "score": int(
            runner.passed(outputs.get("answer", ""), reference_outputs["expected"])
        ),
    }


def experiment(
    client: Client,
    data: list[Example],
    arm: str,
    model: str,
    snapshot: str,
    *,
    upload: bool = True,
) -> None:
    """Keep reference answers outside the agent's inputs."""

    fixtures = CASES | challenge.CASES

    def target(inputs: dict) -> dict[str, object]:
        return runner.run(
            model, arm, snapshot, inputs["task"], fixtures[inputs["case"]][1]
        )

    results = client.evaluate(
        target,
        data=data,
        evaluators=[correct],
        experiment_prefix=f"freehand-{arm}",
        metadata={"arm": arm, "model": model, "snapshot": snapshot},
        max_concurrency=0,
        upload_runs=upload,
    )
    if upload:
        print(results.url)
    if any(
        row["run"].error or not row["evaluation_results"]["results"] for row in results
    ):
        raise RuntimeError("Incomplete experiment: inspect failed runs or evaluators.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["stock", "minimal", "metered", "editable"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--challenge", action="store_true")
    args = parser.parse_args()
    if ":" not in args.model:
        parser.error("Specify provider:model")
    client = Client()
    name = args.dataset or (
        "freehand-challenge-v1" if args.challenge else "freehand-smoke-v1"
    )
    experiment(
        client,
        examples(client, name, expanded=args.challenge),
        args.arm,
        args.model,
        args.snapshot,
    )
