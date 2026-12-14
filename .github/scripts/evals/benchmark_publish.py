#!/usr/bin/env python3
"""Collect the harness benchmark runs a merged PR approved for the Hex dashboard.

Runs in `benchmark_publish.yml` on every push to main. Finds the PR merged as
that commit and reads its `/publish-evals <run id>` comments. A comment counts
when its author has write access, and its run is an "Evals - Harbor" run
dispatched from the PR's branch. For each approved run it downloads the rows
the run built (`benchmark-rows-*` artifacts, see `benchmark_rows.py`) and
writes to `--out-dir`, for the `src_deepagents_benchmarks` tables Hex reads:

- `results.jsonl`: one row per benchmark, model and harness: the run summary,
  who approved it, the PR and the merge commit. When several approved runs
  cover the same benchmark, model and harness, the last approval wins.
- `trials.jsonl`: the trials of the runs in `results.jsonl`, for per-task
  detail.
- `results.schema.json`, `trials.schema.json`: the tables' BigQuery schemas.
- `comment.md`: what was published, and which approvals were skipped and why.

This is the only way rows reach BigQuery: branch runs write nothing, and their
results stay in LangSmith. Rows are appended, never replaced: Hex shows the
latest published row for each benchmark, model and harness.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_rows import (  # noqa: E402
    RUN_SCHEMA,
    TRIAL_SCHEMA,
    Schema,
    bigquery_schema,
)

Gh = Callable[..., str]

COMMAND = re.compile(r"^/publish-evals\s+(\d+)\s*$", re.MULTILINE)
HARBOR_WORKFLOW = ".github/workflows/harbor.yml"
KEY = ("benchmark", "model", "harness")
# Run columns copied onto a published row; the rest of a run row (workflow,
# actor, timings) only matters for the PR.
RUN_COLUMNS = (
    "run_id",
    "run_attempt",
    "benchmark",
    "model",
    "harness",
    "run_url",
    "commit_sha",
    "branch",
    "langsmith_experiment",
    "langsmith_experiment_id",
    "langsmith_dataset_id",
    "langsmith_url",
    "dataset",
    "reasoning_effort",
    "n_trials",
    "n_scored",
    "n_errors",
    "score",
    "cost_usd",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
)
PUBLISHED_SCHEMA = (
    ("published_at", "TIMESTAMP", "REQUIRED"),
    ("published_by", "STRING", "REQUIRED"),
    ("approval_url", "STRING", "NULLABLE"),
    ("pr_number", "INTEGER", "REQUIRED"),
    ("pr_url", "STRING", "NULLABLE"),
    ("merge_sha", "STRING", "REQUIRED"),
    *(column for column in RUN_SCHEMA if column[0] in RUN_COLUMNS),
)


def gh(*args: str) -> str:
    """Run the GitHub CLI and return its output."""
    return subprocess.run(
        ["gh", *args], check=True, capture_output=True, text=True
    ).stdout


def merged_pr(repo: str, sha: str, run: Gh) -> dict[str, Any] | None:
    """Return the PR merged as `sha`, or `None` for a direct push."""
    pulls = json.loads(run("api", f"repos/{repo}/commits/{sha}/pulls"))
    merged = [
        p for p in pulls if p.get("merged_at") and p.get("merge_commit_sha") == sha
    ]
    return merged[0] if merged else None


def approvals(comments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return every `/publish-evals <run id>` command, oldest first."""
    found = []
    ordered = sorted(comments, key=lambda c: c["created_at"])
    for comment in ordered:
        for run_id in COMMAND.findall(comment.get("body") or ""):
            found.append(
                {
                    "run_id": run_id,
                    "author": comment["user"]["login"],
                    "url": comment.get("html_url"),
                }
            )
    return found


def can_write(repo: str, user: str, run: Gh) -> bool:
    """Return whether `user` has write or admin access to `repo`."""
    try:
        out = run("api", f"repos/{repo}/collaborators/{user}/permission")
    except subprocess.CalledProcessError:
        return False
    return json.loads(out).get("permission") in {"admin", "write"}


def run_problem(repo: str, run_id: str, branch: str, run: Gh) -> str | None:
    """Return why a run can't be published from this PR, or `None` if it can."""
    try:
        info = json.loads(run("api", f"repos/{repo}/actions/runs/{run_id}"))
    except subprocess.CalledProcessError:
        return "run not found"
    if info.get("path") != HARBOR_WORKFLOW or info.get("event") != "workflow_dispatch":
        return "not an Evals - Harbor run"
    if info.get("head_branch") != branch:
        return f"ran on `{info.get('head_branch')}`, not this PR's branch"
    return None


Rows = list[dict[str, Any]]


def _key(row: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(row.get(k) for k in KEY)


def run_rows(repo: str, run_id: str, run: Gh) -> tuple[Rows, Rows]:
    """Download a run's row artifacts and return its (run rows, trial rows)."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            run(
                "run", "download", run_id, "--repo", repo,
                "--pattern", "benchmark-rows-*", "--dir", tmp,
            )  # fmt: skip
        except subprocess.CalledProcessError:
            return [], []
        return _read_all(Path(tmp), "run.jsonl"), _read_all(Path(tmp), "trials.jsonl")


def _read_all(root: Path, name: str) -> Rows:
    return [
        json.loads(line)
        for path in sorted(root.rglob(name))
        for line in path.read_text().splitlines()
        if line
    ]


def published_row(
    row: dict[str, Any], approval: dict[str, Any], pr: dict[str, Any], sha: str
) -> dict[str, Any]:
    """Return the published row for one run row."""
    values = {
        **{column: row.get(column) for column in RUN_COLUMNS},
        "published_at": datetime.now(UTC).isoformat(),
        "published_by": approval["author"],
        "approval_url": approval["url"],
        "pr_number": pr["number"],
        "pr_url": pr.get("html_url"),
        "merge_sha": sha,
    }
    return {name: values.get(name) for name, _, _ in PUBLISHED_SCHEMA}


class Collector:
    """Check a merged PR's approvals and gather the rows to publish."""

    def __init__(self, repo: str, sha: str, pr: dict[str, Any], run: Gh) -> None:
        """Hold the merge being published."""
        self.repo, self.sha, self.pr, self.run = repo, sha, pr, run
        self.rows: dict[tuple[Any, ...], dict[str, Any]] = {}
        self.trials: dict[tuple[Any, ...], Rows] = {}
        self.skipped: list[str] = []
        self._writers: dict[str, bool] = {}

    def add(self, approval: dict[str, Any]) -> None:
        """Publish an approval's run, or record why it was skipped."""
        run_id, author = approval["run_id"], approval["author"]
        problem = self._problem(run_id, author)
        rows, trials = ([], []) if problem else run_rows(self.repo, run_id, self.run)
        if not problem and not rows:
            problem = "no benchmark rows in its artifacts"
        if problem:
            self.skipped.append(f"`/publish-evals {run_id}` by @{author}: {problem}")
            return
        for row in self._latest_attempts(rows):
            key = _key(row)
            self.rows[key] = published_row(row, approval, self.pr, self.sha)
            # Trials point at their run by run id and attempt only.
            self.trials[key] = [
                t
                for t in trials
                if (t.get("run_id"), t.get("run_attempt"))
                == (row.get("run_id"), row.get("run_attempt"))
            ]

    def _problem(self, run_id: str, author: str) -> str | None:
        if author not in self._writers:
            self._writers[author] = can_write(self.repo, author, self.run)
        if not self._writers[author]:
            return "author lacks write access"
        branch = self.pr["head"]["ref"]
        return run_problem(self.repo, run_id, branch, self.run)

    @staticmethod
    def _latest_attempts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep each benchmark, model and harness's latest run attempt."""
        latest: dict[tuple[Any, ...], dict[str, Any]] = {}
        for row in sorted(rows, key=lambda r: r.get("run_attempt") or 0):
            latest[_key(row)] = row
        return list(latest.values())


def render_comment(collector: Collector) -> str:
    """Return the PR comment listing what was published and what was skipped."""
    lines = ["### Published to the Hex dashboard", ""]
    for row in collector.rows.values():
        score = row["score"]
        shown = "—" if score is None else f"{score:.1%}"
        lines.append(
            f"- `{row['benchmark']}` / `{row['model']}` / `{row['harness']}`: "
            f"{shown} from run [{row['run_id']}]({row['run_url']})"
        )
    if not collector.rows:
        lines.append("Nothing was published.")
    if collector.skipped:
        lines += ["", "Skipped:", *(f"- {reason}" for reason in collector.skipped)]
    return "\n".join(lines) + "\n"


def streamable(row: dict[str, Any], schema: Schema) -> dict[str, Any]:
    """Return the row with its `JSON` columns encoded as strings.

    `bq insert` streams rows through `tabledata.insertAll`, which takes a `JSON`
    column as a JSON-encoded string, not as a nested object.
    """
    json_columns = {name for name, kind, _ in schema if kind == "JSON"}
    return {
        k: json.dumps(v)
        if k in json_columns and not isinstance(v, (str, type(None)))
        else v
        for k, v in row.items()
    }


def collect(repo: str, sha: str, out: Path, run: Gh = gh) -> int:
    """Write the merged PR's approved rows and comment; return the row count."""
    out.mkdir(parents=True, exist_ok=True)
    for table, schema in (("results", PUBLISHED_SCHEMA), ("trials", TRIAL_SCHEMA)):
        (out / f"{table}.schema.json").write_text(
            json.dumps(bigquery_schema(schema), indent=2) + "\n"
        )
    pr = merged_pr(repo, sha, run)
    found = approvals(_comments(repo, pr, run)) if pr else []
    if not pr or not found:
        return 0
    collector = Collector(repo, sha, pr, run)
    for approval in found:
        collector.add(approval)
    rows = list(collector.rows.values())
    trials = [
        streamable(t, TRIAL_SCHEMA) for ts in collector.trials.values() for t in ts
    ]
    _write_jsonl(out / "results.jsonl", rows)
    _write_jsonl(out / "trials.jsonl", trials)
    (out / "comment.md").write_text(render_comment(collector))
    (out / "pr").write_text(f"{pr['number']}\n")
    return len(rows)


def _write_jsonl(path: Path, rows: Rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _comments(repo: str, pr: dict[str, Any], run: Gh) -> list[dict[str, Any]]:
    """Return every comment on the PR (one JSON object per output line)."""
    out = run(
        "api", "--paginate", f"repos/{repo}/issues/{pr['number']}/comments",
        "--jq", ".[]",
    )  # fmt: skip
    return [json.loads(line) for line in out.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    """Collect the approved rows of the PR merged as `--sha`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    count = collect(args.repo, args.sha, args.out_dir)
    print(f"{count} benchmark rows to publish.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
