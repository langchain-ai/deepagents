"""Benchmark preset step for the "📊 Evals - Harbor" workflow.

When a dispatch picks one of the harness benchmark datasets, this reads the
suite (`libs/evals/benchmarks/suite.toml`) and writes that benchmark's run
settings to GITHUB_OUTPUT, one `key=value` line each. The workflow uses them in
place of the matching dispatch inputs, so a run reproduces the settings behind
the published harness benchmarks page while the model and harness stay the
dispatch's own. Any other dataset writes nothing and the dispatch inputs apply.

Inputs arrive via env (never shell-interpolated):
  DATASET        the dispatch's dataset ref (empty when a dataset override or
                 local path is in use)
"""

from __future__ import annotations

import os
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_DIR = REPO_ROOT / "libs" / "evals" / "benchmarks"

# Suite settings passed through to the run unchanged.
_PASSTHROUGH = (
    "dataset",
    "sandbox_env",
    "rollouts",
    "concurrency",
    "n_retries",
    "reasoning_effort",
    "agent_timeout_multiplier",
    "env_build_timeout_multiplier",
    "harbor_package_override",
    "judge_models",
)


class SuiteError(Exception):
    """Raised for a bad selection or suite file (rendered as a GitHub ::error::)."""


def load_suite(suite_dir: Path = SUITE_DIR) -> dict[str, Any]:
    """Parse `suite.toml` from `suite_dir`."""
    with (suite_dir / "suite.toml").open("rb") as f:
        return tomllib.load(f)


def read_tasks(suite_dir: Path, filename: str) -> list[str]:
    """Read a task list file: one task name per line, blanks and `#` comments skipped."""
    lines = (suite_dir / "tasks" / filename).read_text().splitlines()
    tasks = [line.strip() for line in lines]
    return [t for t in tasks if t and not t.startswith("#")]


def benchmark_scope(bench: dict[str, Any], suite_dir: Path) -> tuple[str, int]:
    """Return the `include_tasks` string and task count for a benchmark."""
    if "tasks" in bench:
        tasks = read_tasks(suite_dir, bench["tasks"])
        if not tasks:
            msg = f"Task list {bench['tasks']} is empty"
            raise SuiteError(msg)
        return " ".join(tasks), len(tasks)
    return "", int(bench["n_tasks"])


def find_benchmark(suite: dict[str, Any], dataset: str) -> str | None:
    """Return the suite benchmark that runs `dataset`, or None for other datasets."""
    for key, bench in suite["benchmarks"].items():
        if bench["dataset"] == dataset:
            return key
    return None


def benchmark_preset(
    suite: dict[str, Any],
    benchmark: str,
    suite_dir: Path = SUITE_DIR,
) -> dict[str, str]:
    """Return one benchmark's run settings.

    One shard per task, so `n_shards` is the task count.
    """
    if benchmark not in suite["benchmarks"]:
        msg = (
            f"Unknown benchmark {benchmark!r} (known: {', '.join(suite['benchmarks'])})"
        )
        raise SuiteError(msg)
    bench = suite["benchmarks"][benchmark]
    settings = {"judge_models": "", "harbor_package_override": "", **suite["defaults"], **bench}
    include_tasks, n_tasks = benchmark_scope(bench, suite_dir)
    return {
        **{key: str(settings[key]) for key in _PASSTHROUGH},
        "include_tasks": include_tasks,
        "n_shards": str(n_tasks),
    }


def main() -> None:
    """Write the preset for the dispatch's dataset, if it is a suite benchmark."""
    suite = load_suite()
    benchmark = find_benchmark(suite, os.environ.get("DATASET", "").strip())
    if benchmark is None:
        return
    try:
        preset = benchmark_preset(suite, benchmark)
    except SuiteError as exc:
        sys.exit(f"::error::{exc}")
    preset = {"benchmark": benchmark, **preset}
    lines = "".join(f"{key}={value}\n" for key, value in preset.items())
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as f:
            f.write(lines)
    else:
        sys.stdout.write(lines)


if __name__ == "__main__":
    main()
