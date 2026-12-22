#!/usr/bin/env python3
"""Build the rows of one harness benchmark run.

Runs in the aggregate job of `_harbor_run.yml` after the shard results are
merged, once per benchmark, model and harness. Reads every trial's Harbor
`result.json` under the merged directory, prices its tokens with the model's
list prices (see `resolve_prices`), and writes to `--out-dir`:

- `trials.jsonl`: one row per trial. Harbor deletes an attempt it retries, so
  only the attempt it kept has a `result.json`. `langsmith_trace_id` is the id
  the Harbor LangSmith plugin gave the trial's trace.
- `run.jsonl`: one row describing the run (GitHub run, commit, branch,
  settings, harness version, start time) with a summary of its trials. With
  `LANGSMITH_API_KEY` set, the LangSmith experiment's ids and URL are looked
  up so the PR comment can link LangSmith's comparison view.

The workflow uploads them as a `benchmark-rows-*` artifact. The PR comment
compares the run row with the published results, and `benchmark_publish.py`
appends both to `src_deepagents_benchmarks` when a PR approving the run with
`/publish-evals` merges. Branch runs write nothing to BigQuery.

Scores follow the method on the Deep Agents benchmarks docs page (see
`summarize`). The docs score each model's harnesses on the tasks all of them
scored; `docs_baseline.json` holds those task sets and the published numbers,
and a run is scored on the tasks of its set that it scored.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import statistics
import subprocess
import sys
import tomllib
import urllib.parse
import urllib.request
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = REPO_ROOT / "libs" / "evals" / "benchmarks" / "suite.toml"
BASELINE_PATH = REPO_ROOT / "libs" / "evals" / "benchmarks" / "docs_baseline.json"
REWARD_DETAILS = Path("verifier") / "reward-details.json"
MAX_ERROR_CHARS = 500
TBS_KEPT_ERROR = "AgentTimeoutError"
# Terminal-Bench Science's agent timeout in the suite is 270 minutes. A pass
# that took longer (a run made with a longer timeout) counts as a fail; the 2
# extra minutes absorb timing slack.
TBS_AGENT_LIMIT_S = 272 * 60
LANGSMITH_API = "https://api.smith.langchain.com"
LANGSMITH_WEB = "https://smith.langchain.com"
# Model list prices come from models.dev (MIT), keyed by its provider ids.
MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_DEV_PROVIDERS = {
    "fireworks": "fireworks-ai",
    "google_genai": "google",
    "ollama": "ollama-cloud",
}
# Providers whose uncached input is billed at the cache-write rate. In an agent
# loop almost every new input token is written to the cache, and Anthropic
# charges for those writes; other providers cache automatically at the input
# price.
CACHE_WRITE_PROVIDERS = frozenset({"anthropic"})
# Resamples of the tasks for the cost's standard error; the seed keeps it
# the same on every run.
COST_RESAMPLES = 2000
# Deep Agents graphs run through Harbor's LangGraph agent, which reports
# LangGraph's version, so their version is their package's at the run's commit.
DEEPAGENTS_PACKAGES = {
    "bare": "libs/deepagents",
    "tau3": "libs/deepagents",
    "dcode": "libs/code",
}
# What Harbor records when it could not read a trial's agent version.
UNKNOWN_VERSION = "unknown"
COMMIT = re.compile(r"^[0-9a-f]{7,40}$")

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
    # Trial counts are null on the docs baseline rows, which have no trials.
    ("n_trials", "INTEGER", "NULLABLE"),
    ("n_scored", "INTEGER", "NULLABLE"),
    ("n_errors", "INTEGER", "NULLABLE"),
    ("n_tasks", "INTEGER", "NULLABLE"),
    ("score", "FLOAT", "NULLABLE"),
    ("score_se", "FLOAT", "NULLABLE"),
    # The median task's mean trial cost, as the docs page plots it.
    ("cost_usd", "FLOAT", "NULLABLE"),
    ("cost_se", "FLOAT", "NULLABLE"),
    ("input_tokens", "INTEGER", "NULLABLE"),
    ("cached_tokens", "INTEGER", "NULLABLE"),
    ("output_tokens", "INTEGER", "NULLABLE"),
    ("published_at", "TIMESTAMP", "NULLABLE"),
    # Added after the tables were created, so they come last, the order
    # `ALTER TABLE ... ADD COLUMN` gives them (see `benchmark_publish.yml`).
    # When the run's first trial started, and the version of the harness it
    # ran (see `harness_version`). Hex flags setups whose latest run is old.
    ("started_at", "TIMESTAMP", "NULLABLE"),
    ("harness_version", "STRING", "NULLABLE"),
)

TRIAL_SCHEMA: Schema = (
    *RUN_KEY,
    ("task", "STRING", "REQUIRED"),
    ("trial_name", "STRING", "REQUIRED"),
    ("langsmith_trace_id", "STRING", "NULLABLE"),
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
    """Return a `suite.toml` price override for a model ref, or `None`."""
    for entry in suite.get("models", {}).values():
        if entry.get("ref") == model:
            return entry["prices"]
    return None


def fetch_catalog(url: str = MODELS_DEV_URL) -> dict[str, Any]:
    """Return the models.dev catalog, or `{}` when it can't be read.

    Unpriced trials only lose their cost, so a failed fetch never fails the run.
    """
    # models.dev in CI; tests pass a file:// fixture.
    headers = {"User-Agent": "deepagents-ci"}
    request = urllib.request.Request(url, headers=headers)  # noqa: S310  # see above
    try:
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310  # same URL
            catalog = json.loads(response.read())
    except (OSError, ValueError) as error:
        print(f"::warning::models.dev price lookup failed: {error}")
        return {}
    return catalog if isinstance(catalog, dict) else {}


def catalog_prices(catalog: dict[str, Any], model: str) -> dict[str, float] | None:
    """Return a model ref's list prices from the models.dev catalog, or `None`.

    Prices are USD per 1M tokens. Cached input without a cache-read price is
    priced as plain input.
    """
    provider, _, name = model.partition(":")
    provider_id = MODELS_DEV_PROVIDERS.get(provider, provider)
    entry = catalog.get(provider_id, {}).get("models", {}).get(name, {})
    cost = entry.get("cost") or {}
    if "input" not in cost or "output" not in cost:
        return None
    uncached = cost["input"]
    if provider in CACHE_WRITE_PROVIDERS:
        uncached = cost.get("cache_write", uncached)
    return {
        "uncached_input": uncached,
        "cached_input": cost.get("cache_read", cost["input"]),
        "output": cost["output"],
    }


def resolve_prices(
    suite: dict[str, Any], model: str, url: str = MODELS_DEV_URL
) -> tuple[dict[str, float] | None, str]:
    """Return a model's list prices and where they came from.

    A `[models.*]` entry in `suite.toml` overrides models.dev, for a model it
    lacks or prices wrongly.
    """
    if (prices := model_prices(suite, model)) is not None:
        return prices, "suite.toml"
    if (prices := catalog_prices(fetch_catalog(url), model)) is not None:
        return prices, "models.dev"
    return None, "unpriced (not on models.dev or in suite.toml)"


def trial_cost(
    prices: dict[str, float] | None,
    input_tokens: int | None,
    cached_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    """Price one trial's tokens; `None` when the model or the counts are missing.

    Harbor's input count includes cached tokens, so uncached input is the
    difference. It is priced at `uncached_input` (see `catalog_prices`).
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


def _instant(stamp: str) -> datetime:
    """Parse a Harbor ISO timestamp; one without an offset is UTC."""
    parsed = datetime.fromisoformat(stamp)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _seconds(start: str | None, end: str | None) -> float | None:
    """Return the seconds between two Harbor ISO timestamps, if both are set."""
    if not start or not end:
        return None
    return (_instant(end) - _instant(start)).total_seconds()


def earliest(stamps: list[str | None]) -> str | None:
    """Return the earliest of some Harbor ISO timestamps, or `None`."""
    known = [s for s in stamps if s]
    return min(known, key=_instant) if known else None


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
        "langsmith_trace_id": trace_id(result),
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


def trace_id(result: dict[str, Any]) -> str | None:
    """Return the id the Harbor LangSmith plugin gives a trial's root trace.

    The plugin (0.4.2+) derives it from the job id, trial name and trial id,
    so each attempt of a trial has its own trace and the id is known without
    asking LangSmith. A trial run without tracing has no such trace.
    """
    job = (result.get("config") or {}).get("job_id")
    if not job:
        return None
    key = f"harbor-langsmith:{job}:trial:{result['trial_name']}:{result['id']}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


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


def by_task(
    trials: list[dict[str, Any]], column: str, tasks: set[str] | None
) -> dict[str, list[float]]:
    """Return a column's values per task, over the scored trials of `tasks`."""
    values: dict[str, list[float]] = {}
    for trial in trials:
        if trial["score"] is None or trial[column] is None:
            continue
        if tasks is None or trial["task"] in tasks:
            values.setdefault(trial["task"], []).append(trial[column])
    return values


def summarize(
    trials: list[dict[str, Any]],
    tasks: set[str] | None = None,
    benchmark: str | None = None,
) -> dict[str, Any]:
    """Score a run as the docs page does, on the tasks of `tasks` it scored.

    The score averages trial scores within each task, then across tasks. Its
    standard error holds the task set fixed, except on Harvey LAB, where the
    docs page uses the spread of task means. Cost is the median task's mean
    trial cost, with a bootstrap standard error over tasks.
    """
    scores = by_task(trials, "score", tasks)
    costs = by_task(trials, "cost_usd", set(scores))
    se = between_task_se if benchmark == "harvey" else score_se
    return {
        "n_tasks": len(scores),
        "score": statistics.fmean(map(statistics.fmean, scores.values()))
        if scores
        else None,
        "score_se": se(list(scores.values())),
        **dict(
            zip(("cost_usd", "cost_se"), median_cost(list(costs.values())), strict=True)
        ),
    }


def score_se(tasks: list[list[float]]) -> float | None:
    """Return the mean task score's standard error, task set held fixed.

    A task's within-task variance stands in for its sampling error; a task with
    one trial takes the mean variance of the others.
    """
    known = [statistics.variance(t) for t in tasks if len(t) > 1]
    if not tasks:
        return None
    fill = statistics.fmean(known) if known else 0.0
    total = sum(
        (statistics.variance(t) if len(t) > 1 else fill) / len(t) for t in tasks
    )
    return total**0.5 / len(tasks)


def between_task_se(tasks: list[list[float]]) -> float | None:
    """Return the mean task score's standard error from the task means' spread."""
    if len(tasks) < 2:
        return None
    means = [statistics.fmean(t) for t in tasks]
    return statistics.stdev(means) / len(means) ** 0.5


def median_cost(tasks: list[list[float]]) -> tuple[float | None, float | None]:
    """Return the median task's mean cost and its bootstrap standard error."""
    if not tasks:
        return None, None
    rng = random.Random(0)

    def resampled() -> float:
        return statistics.median(
            statistics.fmean(rng.choices(t, k=len(t))) for t in tasks
        )

    boots = [resampled() for _ in range(COST_RESAMPLES)]
    return statistics.median(map(statistics.fmean, tasks)), statistics.stdev(boots)


def task_set(
    baseline: dict[str, Any], benchmark: str | None, model: str | None
) -> set[str] | None:
    """Return the docs page's task set for a benchmark and model, if it has one."""
    tasks = (baseline.get("tasks") or {}).get(benchmark or "", {}).get(model or "")
    return set(tasks) if tasks else None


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


def agent_version(results: list[dict[str, Any]]) -> str | None:
    """Return the agent version most trials report, or `None`.

    Harbor reads the installed CLI's version in each trial; a few trials can
    report another version or none.
    """
    versions = Counter(
        version
        for result in results
        if (version := (result.get("agent_info") or {}).get("version"))
        and version != UNKNOWN_VERSION
    )
    return versions.most_common(1)[0][0] if versions else None


def package_version(commit: str | None, package: str) -> str | None:
    """Return a package's version at a commit of this repo, or `None`."""
    if not commit or not COMMIT.match(commit):
        return None
    try:
        pyproject = subprocess.run(  # noqa: S603  # `commit` is a checked hash
            ["git", "show", f"{commit}:{package}/pyproject.toml"],  # noqa: S607  # git on PATH
            check=True,
            capture_output=True,
            text=True,
            cwd=REPO_ROOT,
        ).stdout
        return tomllib.loads(pyproject)["project"]["version"]
    except (OSError, subprocess.CalledProcessError, KeyError, tomllib.TOMLDecodeError):
        return None


def harness_version(
    harness: str | None, commit: str | None, results: list[dict[str, Any]]
) -> str | None:
    """Return the version of the harness a run used.

    External CLIs report their own; a Deep Agents graph is its package at the
    run's commit (see `DEEPAGENTS_PACKAGES`).
    """
    package = DEEPAGENTS_PACKAGES.get(harness or "")
    return package_version(commit, package) if package else agent_version(results)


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


def run_row(
    run: dict[str, Any],
    trials: list[dict[str, Any]],
    tasks: set[str] | None = None,
) -> dict[str, Any]:
    """Return the run's row: its columns plus a summary of its trials."""
    summary = {
        "n_trials": len(trials),
        "n_scored": sum(t["score"] is not None for t in trials),
        "n_errors": sum(t["error_type"] is not None for t in trials),
        "started_at": earliest([t["started_at"] for t in trials]),
        **summarize(trials, tasks, run.get("benchmark")),
    }
    for column in ("input_tokens", "cached_tokens", "output_tokens"):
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
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--prices-url", default=MODELS_DEV_URL)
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
    prices, source = resolve_prices(suite, args.model, args.prices_url)
    run = _run_columns(args)
    api_key = os.environ.get("LANGSMITH_API_KEY", "")
    if api_key and args.langsmith_experiment:
        run |= experiment_link(find_experiment(args.langsmith_experiment, api_key))
    results = [result for result, _ in trial_results(args.results_dir)]
    run["harness_version"] = harness_version(args.harness, args.commit_sha, results)
    trials = build_rows(args.results_dir, run, prices)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "trials.jsonl", trials)
    tasks = task_set(json.loads(args.baseline.read_text()), args.benchmark, args.model)
    _write_jsonl(out / "run.jsonl", [run_row(run, trials, tasks)])
    print(f"Wrote {len(trials)} trial rows and the run row to {out}.")
    print(f"Prices for {args.model} (USD per 1M tokens) from {source}: {prices}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
