#!/usr/bin/env python3
"""Compare a branch's harness benchmark runs with the published results.

Two subcommands, both run by the Harbor workflows:

- `baseline` (aggregate job of `_harbor_run.yml`): from the published rows
  (`bq head --format=json` of `src_deepagents_benchmarks.results`),
  write the latest one for the run's benchmark, model and harness, or `null`,
  with that run's trials from the published `trials` table.
- `comment` (report job of `harbor.yml`): render the PR comment that sets each
  run of the workflow run next to its baseline, and says how to publish it.

Published rows are what the Hex dashboard shows. They only change when a PR
with a `/publish-evals` comment merges (see `benchmark_publish.yml`), so the
baseline is the numbers from main.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

KEY = ("benchmark", "model", "harness")
MARKER = "<!-- harness-benchmark-run -->"
# A change smaller than this many points is shown as within noise, not up/down.
NOISE_PTS = 3.0


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Return the rows of a JSON-lines file."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _number(value: Any) -> float | None:
    """Return a number from a row value; `bq head` prints numbers as strings."""
    try:
        return None if value in (None, "") else float(value)
    except (TypeError, ValueError):
        return None


def latest_published(
    published: list[dict[str, Any]], run: dict[str, Any]
) -> dict[str, Any] | None:
    """Return the most recently published row for the run's benchmark, model, harness."""
    matches = [p for p in published if all(p.get(k) == run.get(k) for k in KEY)]
    return max(matches, key=lambda p: str(p.get("published_at")), default=None)


def baseline_trials(
    published_trials: list[dict[str, Any]], baseline: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return the task, reward and error of each published trial of the baseline run."""
    key = (str(baseline.get("run_id")), str(baseline.get("run_attempt")))
    return [
        {k: t.get(k) for k in ("task", "reward", "error_type")}
        for t in published_trials
        if (str(t.get("run_id")), str(t.get("run_attempt"))) == key
    ]


def task_means(trials: list[dict[str, Any]]) -> dict[str, float]:
    """Return each task's mean reward over its trials that finished without an error."""
    rewards: dict[str, list[float]] = {}
    for trial in trials:
        reward = _number(trial.get("reward"))
        if reward is not None and not trial.get("error_type"):
            rewards.setdefault(trial["task"], []).append(reward)
    return {task: sum(r) / len(r) for task, r in rewards.items()}


def same_task_scores(
    trials: list[dict[str, Any]], base_trials: list[dict[str, Any]]
) -> tuple[float, float, int] | None:
    """Score both runs on the tasks each finished at least once without an error.

    Returns (score, baseline score, number of tasks): the mean of the per-task
    mean rewards. Errors on either side drop a task rather than count as 0, so
    an infrastructure failure doesn't read as a harness change.
    """
    current, base = task_means(trials), task_means(base_trials)
    common = current.keys() & base.keys()
    if not common:
        return None
    return (
        sum(current[t] for t in common) / len(common),
        sum(base[t] for t in common) / len(common),
        len(common),
    )


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def _dollars(value: float | None) -> str:
    return "—" if value is None else f"${value:,.2f}"


def score_cell(current: float | None, baseline: float | None) -> str:
    """Return the score with its change from the published one.

    A change of `NOISE_PTS` or more is marked up (🟢) or down (🔴); a smaller
    one is shown plain and labeled within noise. 🆕 means nothing is published
    for this setup yet.
    """
    if current is None:
        return "—"
    if baseline is None:
        return f"**{_percent(current)}** 🆕"
    points = round((current - baseline) * 100, 1)  # compare what is shown
    if abs(points) < NOISE_PTS:
        return f"**{_percent(current)}** {points:+.1f} <sub>within noise</sub>"
    mark = "🟢" if points > 0 else "🔴"
    return f"**{_percent(current)}** {mark} {points:+.1f}"


def langsmith_cell(run: dict[str, Any], baseline: dict[str, Any] | None) -> str:
    """Link the run's experiment, compared with the published one when possible.

    LangSmith compares experiments of one dataset, so a baseline on another
    dataset (or one published before links were recorded) gets the run alone.
    """
    url = run.get("langsmith_url")
    if not url:
        return "—"
    base = baseline or {}
    base_id = base.get("langsmith_experiment_id")
    if base_id and base.get("langsmith_dataset_id") == run.get("langsmith_dataset_id"):
        return f"[compare]({url},{base_id})"
    return f"[run]({url})"


def configuration(run: dict[str, Any]) -> str:
    """Return `benchmark;model;harness`, without the model's provider prefix."""
    model = str(run.get("model")).split(":", 1)[-1]
    return f"{run.get('benchmark')};{model};{run.get('harness')}"


def same_task_cell(
    trials: list[dict[str, Any]], baseline: dict[str, Any] | None
) -> str:
    """Return the same-task score with its change, the baseline's, and the task count."""
    scores = same_task_scores(trials, (baseline or {}).get("trials") or [])
    if scores is None:
        return "—"
    current, base, n = scores
    return f"{score_cell(current, base)} vs {_percent(base)} <sub>{n} tasks</sub>"


def table_row(
    run: dict[str, Any],
    baseline: dict[str, Any] | None,
    trials: list[dict[str, Any]] | None = None,
) -> str:
    """Return one markdown table row comparing a run with its baseline."""
    base = baseline or {}
    score, base_score = _number(run.get("score")), _number(base.get("score"))
    cells = [
        configuration(run),
        score_cell(score, base_score),
        _percent(base_score),
        same_task_cell(trials or [], baseline),
        _dollars(_number(run.get("cost_usd"))),
        _dollars(_number(base.get("cost_usd"))),
        f"{run.get('n_trials')} ({run.get('n_errors')})",
        langsmith_cell(run, baseline),
    ]
    return "| " + " | ".join(cells) + " |"


HEADER = (
    "| Configuration | Score | Published score | Same tasks | Cost "
    "| Published cost | Tasks (errors) | LangSmith |\n"
    "|---|---|---|---|---|---|---|---|"
)


def run_url(run_id: str) -> str:
    """Return the GitHub Actions page of a run, from the Actions environment."""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    repo = os.environ.get("GITHUB_REPOSITORY", "langchain-ai/deepagents")
    return f"{server}/{repo}/actions/runs/{run_id}"


Run = tuple[dict[str, Any], dict[str, Any] | None, list[dict[str, Any]]]


def render_comment(runs: list[Run]) -> str:
    """Return the PR comment for one workflow run's benchmark runs."""
    first = runs[0][0]
    run_id = first["run_id"]
    url = run_url(run_id)
    sha = (first.get("commit_sha") or "")[:7]
    lines = [
        MARKER,
        f"### 📊 Harness benchmark run [{run_id}]({url})",
        "",
        HEADER,
        *(table_row(run, base, trials) for run, base, trials in runs),
        "",
        (
            f"Commit `{sha}` on `{first.get('branch')}`. **Published** is what the "
            "Hex dashboard shows now, from main. Score is the mean reward, with "
            "errored trials counted as 0. **Same tasks** scores this run and "
            "the published one only on the tasks both finished at least once "
            "without an error (mean reward per task, then across tasks), so "
            "errors don't count against either. 🟢 / 🔴: up or down "
            f"{NOISE_PTS:g} points or more from the published score; smaller "
            "changes are within run-to-run noise. "
            "**compare** opens "
            "this run and the published one side by side in LangSmith, task by task."
        ),
        "",
        "🚀 **To publish this run to the Hex dashboard when this PR merges**, comment:",
        "",
        f"```\n/publish-evals {run_id}\n```",
        "",
        (
            "Only comments from people with write access count. A later "
            "`/publish-evals` for the same benchmark, model and harness replaces "
            "this one."
        ),
    ]
    return "\n".join(lines) + "\n"


def _baseline(args: argparse.Namespace) -> None:
    [run] = read_jsonl(args.run)
    try:
        published = json.loads(args.published.read_text() or "[]")
    except (OSError, ValueError):
        published = []
    baseline = latest_published(published, run) if isinstance(published, list) else None
    if baseline is not None:
        trials = _read_json_list(args.published_trials)
        baseline = {**baseline, "trials": baseline_trials(trials, baseline)}
    args.out.write_text(json.dumps(baseline) + "\n")


def _read_json_list(path: Path | None) -> list[dict[str, Any]]:
    """Return the rows of a `bq head --format=json` file, or none if unreadable."""
    try:
        rows = json.loads(path.read_text() or "[]") if path else []
    except (OSError, ValueError):
        return []
    return rows if isinstance(rows, list) else []


def _load_runs(rows_dir: Path) -> list[Run]:
    """Return every (run, baseline, trials) under the downloaded row artifacts."""
    runs: list[Run] = []
    for path in sorted(rows_dir.rglob("run.jsonl")):
        baseline_path = path.with_name("baseline.json")
        baseline = (
            json.loads(baseline_path.read_text()) if baseline_path.exists() else None
        )
        trials_path = path.with_name("trials.jsonl")
        trials = read_jsonl(trials_path) if trials_path.exists() else []
        runs += [(run, baseline, trials) for run in read_jsonl(path)]
    return runs


def _comment(args: argparse.Namespace) -> None:
    runs = _load_runs(args.rows_dir)
    if not runs:
        raise SystemExit("no benchmark runs to report")
    args.out.write_text(render_comment(runs))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--run", type=Path, required=True)
    baseline.add_argument("--published", type=Path, required=True)
    baseline.add_argument("--published-trials", type=Path)
    baseline.add_argument("--out", type=Path, required=True)
    comment = commands.add_parser("comment")
    comment.add_argument("--rows-dir", type=Path, required=True)
    comment.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run a subcommand."""
    args = _parse_args(argv)
    {"baseline": _baseline, "comment": _comment}[args.command](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
