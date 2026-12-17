#!/usr/bin/env python3
"""Build the rows of one harness benchmark run.

Runs in the aggregate job of `_harbor_run.yml` after the shard results are
merged, once per benchmark, model and harness. Reads every trial's Harbor
`result.json` under the merged directory, prices its tokens with the model's
list prices from `libs/evals/benchmarks/suite.toml`, and writes to `--out-dir`:

- `trials.jsonl`: one row per trial. Harbor deletes an attempt it retries, so
  only the attempt it kept has a `result.json`.
- `run.jsonl`: one row describing the run (GitHub run, commit, branch,
  settings) with a summary of its trials. With `LANGSMITH_API_KEY` set, the
  LangSmith experiment's ids and URL are looked up so the PR comment can link
  LangSmith's comparison view.

The workflow uploads them as a `benchmark-rows-*` artifact. The PR comment
compares the run row with the published results, and `benchmark_publish.py`
appends both to `src_deepagents_benchmarks` when a PR approving the run with
`/publish-evals` merges. Branch runs write nothing to BigQuery.

Scores follow the method on the Deep Agents benchmarks docs page: each
trial's `score` (see `trial_score`) is averaged within a task, then across
tasks, and errored trials are left out. The docs also keep only tasks every
harness for a model scored; that needs every harness's run, so it is left to
the queries over the published tables.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tomllib
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = REPO_ROOT / "libs" / "evals" / "benchmarks" / "suite.toml"
REWARD_DETAILS = Path("verifier") / "reward-details.json"
MAX_ERROR_CHARS = 500
TBS_KEPT_ERROR = "AgentTimeoutError"
# Terminal-Bench Science's agent timeout in the suite is 270 minutes. A pass
# that took longer (a run made with a longer timeout) counts as a fail; the 2
# extra minutes absorb timing slack.
TBS_AGENT_LIMIT_S = 272 * 60
LANGSMITH_API = "https://api.smith.langchain.com"
LANGSMITH_WEB = "https://smith.langchain.com"

Schema = tuple[tuple[str, str, str], ...]

# (name, BigQuery type, mode). Order is the column order of a new table.
# A run is one GitHub run attempt; trials reference it by these columns. This
# holds because `harbor.yml`, the only caller that sets `benchmark`, runs one
# benchmark, model and harness per dispatch.
RUN_KEY: Schema = (
    ("run_id", "STRING", "REQUIRED"),
    ("run_attempt", "INTEGER", "REQUIRED"),
)

RUN_SCHEMA: Schema = (
    *RUN_KEY,
    ("benchmark", "STRING", "REQUIRED"),
    ("model", "STRING", "REQUIRED"),
    ("harness", "STRING", "REQUIRED"),
    ("commit_sha", "STRING", "NULLABLE"),
    ("branch", "STRING", "NULLABLE"),
    # Set only on published rows (`benchmark_publish.py`): the PR whose merge
    # approved the run, and when it was appended.
    ("pr_number", "INTEGER", "NULLABLE"),
    ("langsmith_experiment_id", "STRING", "NULLABLE"),
    ("langsmith_dataset_id", "STRING", "NULLABLE"),
    ("langsmith_url", "STRING", "NULLABLE"),
    ("dataset", "STRING", "NULLABLE"),
    ("reasoning_effort", "STRING", "NULLABLE"),
    ("n_trials", "INTEGER", "REQUIRED"),
    ("n_scored", "INTEGER", "REQUIRED"),
    ("n_errors", "INTEGER", "REQUIRED"),
    ("score", "FLOAT", "NULLABLE"),
    ("cost_usd", "FLOAT", "NULLABLE"),
    ("input_tokens", "INTEGER", "NULLABLE"),
    ("cached_tokens", "INTEGER", "NULLABLE"),
    ("output_tokens", "INTEGER", "NULLABLE"),
    ("published_at", "TIMESTAMP", "NULLABLE"),
)

TRIAL_SCHEMA: Schema = (
    *RUN_KEY,
    ("task", "STRING", "REQUIRED"),
    ("trial_name", "STRING", "REQUIRED"),
    ("reward", "FLOAT", "NULLABLE"),
    ("rewards", "JSON", "NULLABLE"),
    ("criteria_met", "INTEGER", "NULLABLE"),
    ("criteria_total", "INTEGER", "NULLABLE"),
    ("score", "FLOAT", "NULLABLE"),
    ("error_type", "STRING", "NULLABLE"),
    ("error_message", "STRING", "NULLABLE"),
    ("input_tokens", "INTEGER", "NULLABLE"),
    ("cached_tokens", "INTEGER", "NULLABLE"),
    ("output_tokens", "INTEGER", "NULLABLE"),
    ("cost_usd", "FLOAT", "NULLABLE"),
    ("started_at", "TIMESTAMP", "NULLABLE"),
    ("finished_at", "TIMESTAMP", "NULLABLE"),
    ("agent_duration_s", "FLOAT", "NULLABLE"),
)


SCHEMAS = {"runs": RUN_SCHEMA, "trials": TRIAL_SCHEMA}


def bigquery_schema(schema: Schema) -> list[dict[str, str]]:
    """Return a schema in the JSON form `bq mk` accepts."""
    return [{"name": n, "type": t, "mode": m} for n, t, m in schema]


def model_prices(suite: dict[str, Any], model: str) -> dict[str, float] | None:
    """Return the suite's list prices for a model ref, or `None` if unlisted."""
    for entry in suite.get("models", {}).values():
        if entry.get("ref") == model:
            return entry["prices"]
    return None


def trial_cost(
    prices: dict[str, float] | None,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    """Price one trial's tokens; `None` when the model or the counts are missing.

    Harbor's input count includes cached tokens, so uncached input is the
    difference. It is priced at the cache-write rate (see `suite.toml`).
    """
    if prices is None or input_tokens is None or output_tokens is None:
        return None
    cached = cached_tokens or 0
    total = (
        (input_tokens - cached) * prices["uncached_input"]
        + cached * prices["cached_input"]
        + output_tokens * prices["output"]
    )
    return total / 1e6


def criteria_counts(trial_dir: Path, rewards: dict[str, Any]) -> tuple[int, int] | None:
    """Count rubric criteria met, as (met, total), or `None` without a rubric.

    Rubric graders (Harvey LAB) list criteria per reward in
    `verifier/reward-details.json`; APEX-Agents reports each criterion as a
    `ver_*` reward. A criterion counts as met when its value reaches 1.
    """
    values = _detail_criteria(trial_dir) or [
        v for k, v in rewards.items() if k.startswith("ver_") and _is_number(v)
    ]
    if not values:
        return None
    return sum(v >= 1 for v in values), len(values)


def _detail_criteria(trial_dir: Path) -> list[float]:
    """Return the criterion values of the `reward` entry in reward-details.json."""
    try:
        details = json.loads((trial_dir / REWARD_DETAILS).read_text())
    except (OSError, ValueError):
        return []
    reward = details.get("reward") if isinstance(details, dict) else None
    criteria = reward.get("criteria") if isinstance(reward, dict) else None
    if not isinstance(criteria, list):
        return []
    return [
        c["value"]
        for c in criteria
        if isinstance(c, dict) and _is_number(c.get("value"))
    ]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _seconds(start: str | None, end: str | None) -> float | None:
    """Return the seconds between two Harbor ISO timestamps, if both are set."""
    if not start or not end:
        return None
    parse = datetime.fromisoformat
    return (
        parse(end.replace("Z", "+00:00")) - parse(start.replace("Z", "+00:00"))
    ).total_seconds()


def trial_row(
    result: dict[str, Any], trial_dir: Path, prices: dict[str, float] | None
) -> dict[str, Any]:
    """Return the per-trial columns of a row from one Harbor `result.json`."""
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    agent = result.get("agent_result") or {}
    error = result.get("exception_info") or {}
    criteria = criteria_counts(trial_dir, rewards)
    tokens = (
        agent.get("n_input_tokens"),
        agent.get("n_cache_tokens"),
        agent.get("n_output_tokens"),
    )
    execution = result.get("agent_execution") or {}
    reward = rewards.get("reward")
    return {
        "task": result["task_name"].split("/")[-1],
        "trial_name": result["trial_name"],
        "reward": reward if _is_number(reward) else None,
        "rewards": rewards or None,
        "criteria_met": criteria[0] if criteria else None,
        "criteria_total": criteria[1] if criteria else None,
        "error_type": error.get("exception_type"),
        "error_message": (error.get("exception_message") or "")[:MAX_ERROR_CHARS]
        or None,
        "input_tokens": tokens[0],
        "cached_tokens": tokens[1],
        "output_tokens": tokens[2],
        "cost_usd": trial_cost(prices, *tokens),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "agent_duration_s": _seconds(
            execution.get("started_at"), execution.get("finished_at")
        ),
    }


def trial_score(trial: dict[str, Any], benchmark: str | None) -> float | None:
    """Return a trial's score as the docs page counts it, or `None` if left out.

    A trial with no reward, or one that errored even after grading, is left
    out. Terminal-Bench Science keeps graded agent timeouts, since its long
    tasks often run out the clock. Harvey LAB scores the fraction of rubric
    criteria met, since almost no trial meets all of them. APEX-Agents passes a
    trial only if it meets every criterion. Other benchmarks pass a trial when
    its reward reaches 1.
    """
    if trial["reward"] is None or not _kept_error(trial, benchmark):
        return None
    met, total = trial["criteria_met"], trial["criteria_total"]
    if benchmark == "harvey" and total:
        return met / total
    if benchmark == "apex" and total:
        return float(met == total)
    if benchmark == "tbs" and (trial["agent_duration_s"] or 0) > TBS_AGENT_LIMIT_S:
        return 0.0
    return float(trial["reward"] >= 1)


def _kept_error(trial: dict[str, Any], benchmark: str | None) -> bool:
    """Whether a graded trial's error, if any, still lets it count."""
    error = trial["error_type"]
    return not error or (benchmark == "tbs" and error == TBS_KEPT_ERROR)


def task_mean(trials: list[dict[str, Any]]) -> float | None:
    """Average the trial scores within each task, then across tasks."""
    by_task: dict[str, list[float]] = {}
    for trial in trials:
        if trial["score"] is not None:
            by_task.setdefault(trial["task"], []).append(trial["score"])
    if not by_task:
        return None
    return sum(sum(v) / len(v) for v in by_task.values()) / len(by_task)


def trial_results(root: Path) -> list[tuple[dict[str, Any], Path]]:
    """Return every trial `result.json` under `root` with its trial directory.

    Harbor also writes a job-level `result.json`; only trial results carry a
    `task_name`.
    """
    found = []
    for path in sorted(root.rglob("result.json")):
        try:
            result = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if (
            isinstance(result, dict)
            and result.get("task_name")
            and result.get("trial_name")
        ):
            found.append((result, path.parent))
    return found


def _columns(schema: Schema, values: dict[str, Any]) -> dict[str, Any]:
    """Return exactly the schema's columns, in its order."""
    return {name: values.get(name) for name, _, _ in schema}


def build_rows(
    root: Path, run: dict[str, Any], prices: dict[str, float] | None
) -> list[dict[str, Any]]:
    """Return one trial row per trial under `root`, keyed to the run."""
    rows = []
    for result, trial_dir in trial_results(root):
        trial = trial_row(result, trial_dir, prices)
        trial["score"] = trial_score(trial, run.get("benchmark"))
        rows.append(_columns(TRIAL_SCHEMA, {**run, **trial}))
    return rows


def _total(trials: list[dict[str, Any]], column: str) -> int | float | None:
    """Sum a column over trials; `None` when no trial has it."""
    values = [t[column] for t in trials if t[column] is not None]
    return sum(values) if values else None


def run_row(run: dict[str, Any], trials: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the run's row: its columns plus a summary of its trials."""
    summary = {
        "n_trials": len(trials),
        "n_scored": sum(t["score"] is not None for t in trials),
        "n_errors": sum(t["error_type"] is not None for t in trials),
        "score": task_mean(trials),
    }
    for column in ("cost_usd", "input_tokens", "cached_tokens", "output_tokens"):
        summary[column] = _total(trials, column)
    return _columns(RUN_SCHEMA, {**run, **summary})


def experiment_link(
    session: dict[str, Any], web: str = LANGSMITH_WEB
) -> dict[str, Any]:
    """Return the run columns that link a LangSmith experiment, from its session.

    The URL opens the experiment in LangSmith's comparison view; the PR comment
    appends the published run's experiment id to compare the two.
    """
    tenant, dataset, session_id = (
        session.get(k) for k in ("tenant_id", "reference_dataset_id", "id")
    )
    if not (tenant and dataset and session_id):
        return {}
    return {
        "langsmith_experiment_id": session_id,
        "langsmith_dataset_id": dataset,
        "langsmith_url": f"{web}/o/{tenant}/datasets/{dataset}/compare"
        f"?selectedSessions={session_id}",
    }


def find_experiment(
    name: str, api_key: str, api: str = LANGSMITH_API
) -> dict[str, Any]:
    """Return the LangSmith experiment (session) with this name, or `{}`.

    A failed lookup only costs the PR comment its link, so it never fails the run.
    """
    query = urllib.parse.urlencode({"name": name, "include_stats": "false"})
    request = urllib.request.Request(  # noqa: S310  # fixed https LangSmith API URL
        f"{api}/api/v1/sessions?{query}", headers={"x-api-key": api_key}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310  # same URL
            sessions = json.loads(response.read())
    except (OSError, ValueError) as error:
        print(f"::warning::LangSmith experiment lookup failed: {error}")
        return {}
    return sessions[0] if isinstance(sessions, list) and sessions else {}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print-schema", choices=sorted(SCHEMAS))
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    for name in ("run-id", "benchmark", "model", "harness"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--run-attempt", type=int, default=1)
    for name in (
        "commit-sha",
        "branch",
        "langsmith-experiment",
        "dataset",
        "reasoning-effort",
    ):
        parser.add_argument(f"--{name}", default="")
    return parser.parse_args(argv)


def _run_columns(args: argparse.Namespace) -> dict[str, Any]:
    """Return the columns shared by every row of this run (empty strings → null)."""
    names = (
        "run_id",
        "commit_sha",
        "branch",
        "benchmark",
        "dataset",
        "model",
        "harness",
        "reasoning_effort",
    )
    columns: dict[str, Any] = {name: getattr(args, name) or None for name in names}
    columns["run_attempt"] = args.run_attempt
    return columns


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main(argv: list[str] | None = None) -> int:
    """Write a table's schema, or the rows of one run, as JSON."""
    args = _parse_args(argv)
    if args.print_schema:
        schema = bigquery_schema(SCHEMAS[args.print_schema])
        sys.stdout.write(json.dumps(schema, indent=2) + "\n")
        return 0
    missing = [
        n
        for n in ("results_dir", "out_dir", "run_id", "benchmark", "model", "harness")
        if not getattr(args, n)
    ]
    if missing:
        msg = f"missing required arguments: {', '.join(missing)}"
        raise SystemExit(msg)
    suite = tomllib.loads(args.suite.read_text())
    prices = model_prices(suite, args.model)
    run = _run_columns(args)
    api_key = os.environ.get("LANGSMITH_API_KEY", "")
    if api_key and args.langsmith_experiment:
        run |= experiment_link(find_experiment(args.langsmith_experiment, api_key))
    trials = build_rows(args.results_dir, run, prices)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "trials.jsonl", trials)
    _write_jsonl(out / "run.jsonl", [run_row(run, trials)])
    priced = "priced" if prices else "unpriced (model not in suite.toml)"
    print(f"Wrote {len(trials)} trial rows and the run row to {out}, {priced}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
