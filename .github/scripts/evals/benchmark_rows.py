#!/usr/bin/env python3
"""Build one BigQuery row per trial of a harness benchmark run.

Runs in the aggregate job of `_harbor_run.yml` after the shard results are
merged. Reads every trial's Harbor `result.json` under the merged directory,
prices its tokens with the model's list prices from
`libs/evals/benchmarks/suite.toml`, and writes newline-delimited JSON rows
that the workflow loads into `src_deepagents_benchmarks.trials`.

Rows are raw per-trial facts. Scoring rules (which trials count, how a
benchmark is scored) live in the dbt model on top, so they can change without
reloading data.

`--print-schema` writes the BigQuery schema the rows follow instead, so the
workflow creates the table from the same definition.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = REPO_ROOT / "libs" / "evals" / "benchmarks" / "suite.toml"
REWARD_DETAILS = Path("verifier") / "reward-details.json"
MAX_ERROR_CHARS = 500

# (name, BigQuery type, mode). Order is the column order of a new table.
SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("run_id", "STRING", "REQUIRED"),
    ("run_attempt", "INTEGER", "REQUIRED"),
    ("run_url", "STRING", "NULLABLE"),
    ("commit_sha", "STRING", "NULLABLE"),
    ("branch", "STRING", "NULLABLE"),
    ("langsmith_experiment", "STRING", "NULLABLE"),
    ("benchmark", "STRING", "REQUIRED"),
    ("dataset", "STRING", "NULLABLE"),
    ("model", "STRING", "REQUIRED"),
    ("harness", "STRING", "REQUIRED"),
    ("reasoning_effort", "STRING", "NULLABLE"),
    ("task", "STRING", "REQUIRED"),
    ("trial_name", "STRING", "REQUIRED"),
    ("trial_id", "STRING", "NULLABLE"),
    ("reward", "FLOAT", "NULLABLE"),
    ("rewards", "JSON", "NULLABLE"),
    ("criteria_met", "INTEGER", "NULLABLE"),
    ("criteria_total", "INTEGER", "NULLABLE"),
    ("error_type", "STRING", "NULLABLE"),
    ("error_message", "STRING", "NULLABLE"),
    ("input_tokens", "INTEGER", "NULLABLE"),
    ("cached_tokens", "INTEGER", "NULLABLE"),
    ("output_tokens", "INTEGER", "NULLABLE"),
    ("cost_usd", "FLOAT", "NULLABLE"),
    ("harbor_cost_usd", "FLOAT", "NULLABLE"),
    ("started_at", "TIMESTAMP", "NULLABLE"),
    ("finished_at", "TIMESTAMP", "NULLABLE"),
    ("duration_s", "FLOAT", "NULLABLE"),
    ("agent_duration_s", "FLOAT", "NULLABLE"),
    ("scored_at", "TIMESTAMP", "REQUIRED"),
)


def bigquery_schema() -> list[dict[str, str]]:
    """Return `SCHEMA` in the JSON form `bq mk` and `bq load` accept."""
    return [{"name": n, "type": t, "mode": m} for n, t, m in SCHEMA]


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
        "trial_id": result.get("id"),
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
        "harbor_cost_usd": agent.get("cost_usd"),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "duration_s": _seconds(result.get("started_at"), result.get("finished_at")),
        "agent_duration_s": _seconds(
            execution.get("started_at"), execution.get("finished_at")
        ),
    }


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


def build_rows(
    root: Path, run: dict[str, Any], prices: dict[str, float] | None
) -> list[dict[str, Any]]:
    """Return one row per trial under `root`, each carrying the run columns.

    Columns follow `SCHEMA` order, so every row has exactly the table's columns.
    """
    scored_at = datetime.now(UTC).isoformat()
    rows = []
    for result, trial_dir in trial_results(root):
        values = {**run, **trial_row(result, trial_dir, prices), "scored_at": scored_at}
        rows.append({name: values.get(name) for name, _, _ in SCHEMA})
    return rows


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--print-schema", action="store_true")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--suite", type=Path, default=SUITE_PATH)
    for name in ("run-id", "benchmark", "model", "harness"):
        parser.add_argument(f"--{name}", default="")
    parser.add_argument("--run-attempt", type=int, default=1)
    for name in (
        "run-url",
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
        "run_url",
        "commit_sha",
        "branch",
        "langsmith_experiment",
        "benchmark",
        "dataset",
        "model",
        "harness",
        "reasoning_effort",
    )
    columns: dict[str, Any] = {name: getattr(args, name) or None for name in names}
    columns["run_attempt"] = args.run_attempt
    return columns


def main(argv: list[str] | None = None) -> int:
    """Write the schema, or the rows of one run, as JSON."""
    args = _parse_args(argv)
    if args.print_schema:
        sys.stdout.write(json.dumps(bigquery_schema(), indent=2) + "\n")
        return 0
    missing = [
        n
        for n in ("results_dir", "out", "run_id", "benchmark", "model", "harness")
        if not getattr(args, n)
    ]
    if missing:
        msg = f"missing required arguments: {', '.join(missing)}"
        raise SystemExit(msg)
    suite = tomllib.loads(args.suite.read_text())
    prices = model_prices(suite, args.model)
    rows = build_rows(args.results_dir, _run_columns(args), prices)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    priced = "priced" if prices else "unpriced (model not in suite.toml)"
    print(f"Wrote {len(rows)} trial rows to {args.out}, {priced}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
