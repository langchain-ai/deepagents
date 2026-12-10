"""Prep step for the "📊 Evals - Benchmarks" workflow.

Reads the harness benchmark suite (`libs/evals/benchmarks/suite.toml`) and
emits one matrix entry per selected model x harness to GITHUB_OUTPUT. Each
entry carries every `_harbor_run.yml` input that run needs, so the workflow
passes values through without deciding any of them.

Inputs arrive via env (never shell-interpolated):
  BENCHMARK  one benchmark key from the suite (e.g. `tbs`)
  MODELS     comma-separated model keys, or `all`
  HARNESSES  comma-separated harnesses, or `all` (each model keeps only the
             harnesses it lists)
  MODEL_RETRIES  optional model-call retry count for the Deep Agents graph
             runs; empty keeps the suite's value (no retries)
"""

from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shard_matrix import MAX_SHARDS
from validate_harbor_limits import (
    MAX_CONCURRENCY,
    derive_shard_parallel,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_DIR = REPO_ROOT / "libs" / "evals" / "benchmarks"
# Harnesses that run a Deep Agents LangGraph graph, the only ones that read
# `model_retries`; native CLIs (codex, claude-code, pi) always get 0.
GRAPH_HARNESSES = frozenset({"bare", "dcode"})


class SuiteError(Exception):
    """Raised for a bad selection or suite file (rendered as a GitHub ::error::)."""


def load_suite(suite_dir: Path = SUITE_DIR) -> dict[str, Any]:
    """Parse `suite.toml` from `suite_dir`."""
    with (suite_dir / "suite.toml").open("rb") as f:
        return tomllib.load(f)


def parse_selection(raw: str, known: list[str], name: str) -> list[str]:
    """Resolve a comma-separated selection (or `all`) against `known` keys."""
    text = raw.strip()
    if text in {"", "all"}:
        return list(known)
    picked = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [p for p in picked if p not in known]
    if unknown:
        msg = f"Unknown {name}: {', '.join(unknown)} (known: {', '.join(known)})"
        raise SuiteError(msg)
    return list(dict.fromkeys(picked))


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


def build_entry(
    settings: dict[str, Any], model_key: str, model: dict[str, Any], harness: str
) -> dict[str, Any]:
    """Build one matrix entry from merged benchmark settings."""
    n_shards = settings["n_shards"]
    concurrency = int(settings["concurrency"])
    return {
        "label": f"{model_key}-{harness}",
        "model": model["ref"],
        "agent_impl": harness,
        "dataset": settings["dataset"],
        "include_tasks": settings["include_tasks"],
        "n_shards": str(n_shards),
        "shard_parallel": str(
            derive_shard_parallel(concurrency, int(settings["rollouts"]), n_shards)
        ),
        "model_retries": str(
            settings["model_retries"] if harness in GRAPH_HARNESSES else 0
        ),
        **{key: str(settings[key]) for key in _PASSTHROUGH},
    }


_PASSTHROUGH = (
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


def benchmark_settings(
    suite: dict[str, Any], benchmark: str, suite_dir: Path
) -> dict[str, Any]:
    """Merge suite defaults with one benchmark's settings and check limits."""
    bench = suite["benchmarks"][benchmark]
    include_tasks, n_tasks = benchmark_scope(bench, suite_dir)
    settings = {"judge_models": "", "model_retries": 0, **suite["defaults"], **bench}
    settings.update(include_tasks=include_tasks, n_shards=n_tasks)
    if int(settings["concurrency"]) > MAX_CONCURRENCY:
        msg = f"concurrency {settings['concurrency']} exceeds {MAX_CONCURRENCY}"
        raise SuiteError(msg)
    if n_tasks > MAX_SHARDS:
        msg = (
            f"{benchmark} has {n_tasks} tasks; one shard per task caps at {MAX_SHARDS}"
        )
        raise SuiteError(msg)
    return settings


def override_model_retries(settings: dict[str, Any], raw: str) -> None:
    """Replace the suite's `model_retries` with a dispatch value, if one is given."""
    text = raw.strip()
    if not text:
        return
    if not text.isdigit():
        msg = f"model_retries must be a non-negative integer: {raw!r}"
        raise SuiteError(msg)
    settings["model_retries"] = int(text)


def build_matrix(
    suite: dict[str, Any],
    benchmark: str,
    models: str,
    harnesses: str,
    suite_dir: Path = SUITE_DIR,
    *,
    model_retries: str = "",
) -> dict[str, list[dict[str, Any]]]:
    """Build the `{"include": [...]}` matrix for one benchmark dispatch.

    A non-empty `model_retries` overrides the suite's value for this dispatch.
    """
    if benchmark not in suite["benchmarks"]:
        msg = (
            f"Unknown benchmark {benchmark!r} (known: {', '.join(suite['benchmarks'])})"
        )
        raise SuiteError(msg)
    settings = benchmark_settings(suite, benchmark, suite_dir)
    override_model_retries(settings, model_retries)
    model_keys = parse_selection(models, list(suite["models"]), "models")
    all_harnesses = sorted(
        {h for m in suite["models"].values() for h in m["harnesses"]}
    )
    wanted = parse_selection(harnesses, all_harnesses, "harnesses")
    include = [
        build_entry(settings, key, suite["models"][key], harness)
        for key in model_keys
        for harness in suite["models"][key]["harnesses"]
        if harness in wanted
    ]
    if not include:
        msg = "The selected models and harnesses leave no runs"
        raise SuiteError(msg)
    return {"include": include}


def write_summary(benchmark: str, matrix: dict[str, list[dict[str, Any]]]) -> None:
    """Append a table of the planned runs to the job summary, if there is one."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    rows = [
        f"### 📊 Benchmark `{benchmark}`",
        "",
        "| Run | Model | Tasks | Model retries |",
        "|---|---|---|---|",
    ]
    rows += [
        f"| `{e['label']}` | `{e['model']}` | {e['n_shards']} | {e['model_retries']} |"
        for e in matrix["include"]
    ]
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n\n")


def main() -> None:
    """Emit the matrix for the dispatch inputs to GITHUB_OUTPUT."""
    benchmark = os.environ.get("BENCHMARK", "").strip()
    try:
        matrix = build_matrix(
            load_suite(),
            benchmark,
            os.environ.get("MODELS", ""),
            os.environ.get("HARNESSES", ""),
            model_retries=os.environ.get("MODEL_RETRIES", ""),
        )
    except SuiteError as exc:
        sys.exit(f"::error::{exc}")
    output = os.environ.get("GITHUB_OUTPUT")
    line = f"matrix={json.dumps(matrix)}\n"
    if output:
        with open(output, "a", encoding="utf-8") as f:
            f.write(line)
    else:
        sys.stdout.write(line)
    write_summary(benchmark, matrix)


if __name__ == "__main__":
    main()
