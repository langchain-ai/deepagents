"""Tests for the BigQuery run and trial rows of a harness benchmark run.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import uuid
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "benchmark_rows.py"
MODEL = "anthropic:claude-opus-5-5"
# A slice of models.dev's catalog in its real shape (USD per 1M tokens).
CATALOG = {
    "anthropic": {
        "models": {
            "claude-opus-5-5": {
                "cost": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5}
            }
        }
    },
    "openai": {
        "models": {
            "gpt-6.2-sol": {
                "cost": {
                    "input": 2,
                    "output": 10,
                    "cache_read": 0.1,
                    "cache_write": 2.5,
                }
            }
        }
    },
    "fireworks-ai": {
        "models": {
            "accounts/fireworks/models/kimi-k3p1-pro": {
                "cost": {"input": 2, "output": 10, "cache_read": 0.2}
            }
        }
    },
}


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gha_benchmark_rows", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"Could not load module spec for {SCRIPT}"
        raise AssertionError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _trial(root: Path, name: str, **result: Any) -> Path:
    trial_dir = root / "shard-0" / "job" / name
    trial_dir.mkdir(parents=True)
    base = {
        "id": f"id-{name}",
        "task_name": f"org/{name.split('__')[0]}",
        "trial_name": name,
        "started_at": "2026-12-01T00:00:00Z",
        "finished_at": "2026-12-01T00:10:00Z",
        "agent_execution": {
            "started_at": "2026-12-01T00:01:00Z",
            "finished_at": "2026-12-01T00:09:00Z",
        },
    }
    (trial_dir / "result.json").write_text(json.dumps({**base, **result}))
    return trial_dir


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def _rows(
    mod: ModuleType,
    root: Path,
    out: Path,
    model: str = MODEL,
    benchmark: str = "harvey",
    tasks: list[str] | None = None,
    harness: str = "bare",
    commit: str = "",
) -> list[dict[str, Any]]:
    """Run the script and return its trial rows.

    The docs baseline is replaced by one whose only task set, if any, is
    `tasks` for this benchmark and model.
    """
    baseline = out.parent / "baseline.json"
    task_sets = {benchmark: {model: tasks}} if tasks else {}
    baseline.write_text(json.dumps({"results": [], "tasks": task_sets}))
    catalog = out.parent / "models_dev.json"
    catalog.write_text(json.dumps(CATALOG))
    args = [
        "--prices-url",
        catalog.as_uri(),
        "--baseline",
        str(baseline),
        "--results-dir",
        str(root),
        "--out-dir",
        str(out),
        "--run-id",
        "42",
        "--run-attempt",
        "2",
    ]
    args += [
        "--benchmark",
        benchmark,
        "--model",
        model,
        "--harness",
        harness,
        "--commit-sha",
        commit,
        "--langsmith-experiment",
        "exp",
    ]
    assert mod.main(args) == 0
    return _read(out / "trials.jsonl")


def test_graded_trial_row_carries_run_reward_rubric_and_cost(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    trial_dir = _trial(
        root,
        "memo__abc",
        verifier_result={"rewards": {"reward": 0.0}},
        agent_result={
            "n_input_tokens": 1_000_000,
            "n_cache_tokens": 800_000,
            "n_output_tokens": 10_000,
            "cost_usd": 3.0,
        },
    )
    criteria = [{"value": 1.0}, {"value": 1.0}, {"value": 0.0}]
    (trial_dir / "verifier").mkdir()
    (trial_dir / "verifier" / "reward-details.json").write_text(
        json.dumps({"reward": {"criteria": criteria}})
    )
    # Harbor's job-level result.json has no task_name and is not a trial.
    (root / "shard-0" / "job" / "result.json").write_text(json.dumps({"n_trials": 1}))

    [row] = _rows(mod, root, tmp_path / "rows")

    assert (row["run_id"], row["run_attempt"]) == ("42", 2)
    assert (row["task"], row["trial_name"]) == ("memo", "memo__abc")
    # The run row carries the benchmark, model and harness; trials only point at it.
    assert not {"trial_id", "benchmark", "model", "harness"} & row.keys()
    assert row["reward"] == 0.0
    assert row["rewards"] == {"reward": 0.0}
    assert (row["criteria_met"], row["criteria_total"]) == (2, 3)
    # Harvey LAB scores the share of criteria met.
    assert row["score"] == pytest.approx(2 / 3)
    # 200k uncached at $5, 800k cached at $0.20, 10k output at $20 per 1M tokens.
    assert row["cost_usd"] == pytest.approx(1.0 + 0.16 + 0.2)
    assert row["agent_duration_s"] == 480.0
    assert row["error_type"] is None


def test_apex_criteria_come_from_ver_rewards(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    rewards = {"reward": 0.0, "ver_a": 1.0, "ver_b": 0.4, "ver_c": 1.0}
    _trial(root, "world__x", verifier_result={"rewards": rewards})

    [row] = _rows(mod, root, tmp_path / "rows", benchmark="apex")

    assert (row["criteria_met"], row["criteria_total"]) == (2, 3)
    # APEX-Agents passes a trial only if it meets every criterion.
    assert row["score"] == 0.0


def test_errored_trial_keeps_its_error_without_a_score(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    error = {"exception_type": "RuntimeError", "exception_message": "x" * 2000}
    _trial(
        root, "task__err", verifier_result=None, agent_result=None, exception_info=error
    )

    [row] = _rows(mod, root, tmp_path / "rows")

    assert row["error_type"] == "RuntimeError"
    assert len(row["error_message"]) == mod.MAX_ERROR_CHARS
    assert row["reward"] is None
    assert row["rewards"] is None
    assert row["score"] is None
    assert row["criteria_total"] is None
    assert row["cost_usd"] is None


@pytest.mark.parametrize(
    ("benchmark", "score"),
    [("tbs", 1.0), ("tb4", None)],
)
def test_graded_agent_timeout_counts_only_on_terminal_bench_science(
    mod: ModuleType, tmp_path: Path, benchmark: str, score: float | None
) -> None:
    root = tmp_path / "shards"
    timeout = {"exception_type": "AgentTimeoutError", "exception_message": "x"}
    _trial(
        root,
        "task__t",
        verifier_result={"rewards": {"reward": 1.0}},
        exception_info=timeout,
    )

    [row] = _rows(mod, root, tmp_path / "rows", benchmark=benchmark)

    assert row["score"] == score


def test_terminal_bench_science_pass_past_the_suite_timeout_fails(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    _trial(
        root,
        "task__slow",
        verifier_result={"rewards": {"reward": 1.0}},
        agent_execution={
            "started_at": "2026-12-01T00:00:00Z",
            "finished_at": "2026-12-01T04:40:00Z",
        },
    )

    [row] = _rows(mod, root, tmp_path / "rows", benchmark="tbs")

    assert row["score"] == 0.0


def test_model_missing_from_models_dev_is_left_unpriced(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    tokens = {
        "n_input_tokens": 10,
        "n_cache_tokens": 0,
        "n_output_tokens": 5,
        "cost_usd": 0.1,
    }
    _trial(root, "task__a", agent_result=tokens)

    [row] = _rows(mod, root, tmp_path / "rows", model="openai:some-other-model")

    assert row["input_tokens"] == 10
    assert row["cost_usd"] is None


def test_rows_match_their_schemas(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    _trial(root, "task__a", verifier_result={"rewards": {"reward": 1.0}})
    out = tmp_path / "rows"

    _rows(mod, root, out)

    for schema, rows_file in (
        (mod.TRIAL_SCHEMA, "trials.jsonl"),
        (mod.RUN_SCHEMA, "run.jsonl"),
    ):
        [row] = _read(out / rows_file)
        assert list(row) == [column["name"] for column in mod.bigquery_schema(schema)]


def test_run_row_summarizes_its_trials(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    tokens = {"n_input_tokens": 100, "n_cache_tokens": 0, "n_output_tokens": 10}
    for trial, reward in (("a__1", 1.0), ("a__2", 0.0), ("b__1", 1.0), ("c__1", 0.5)):
        _trial(
            root,
            trial,
            verifier_result={"rewards": {"reward": reward}},
            agent_result=tokens,
        )
    graded_then_errored = {"rewards": {"reward": 1.0}}
    error = {"exception_type": "RuntimeError"}
    _trial(root, "c__2", verifier_result=graded_then_errored, exception_info=error)
    out = tmp_path / "rows"

    _rows(mod, root, out, benchmark="tb4")

    [run] = _read(out / "run.jsonl")
    assert (run["run_id"], run["harness"]) == ("42", "bare")
    assert (run["n_trials"], run["n_scored"], run["n_errors"]) == (5, 4, 1)
    # Pass is reward >= 1, averaged per task (a 0.5, b 1, c 0), then across
    # tasks; the errored trial is left out even though it was graded.
    assert run["score"] == pytest.approx(0.5)
    assert (run["input_tokens"], run["output_tokens"]) == (400, 40)


def test_run_starts_with_its_earliest_trial(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    _trial(root, "a__1", started_at="2026-12-01T09:00:00Z")
    # Harbor sometimes writes UTC times without an offset.
    _trial(root, "b__1", started_at="2026-12-01T08:00:00")
    _trial(root, "c__1", started_at=None)
    out = tmp_path / "rows"

    _rows(mod, root, out)

    [run] = _read(out / "run.jsonl")
    assert run["started_at"] == "2026-12-01T08:00:00"


def test_cli_harness_version_is_what_most_trials_report(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    for trial, version in (("a__1", "2.1.330"), ("b__1", "2.1.330"),
                           ("c__1", "2.1.331"), ("d__1", "unknown"),
                           ("e__1", "unknown"), ("f__1", "unknown")):  # fmt: skip
        _trial(root, trial, agent_info={"name": "claude-code", "version": version})
    out = tmp_path / "rows"

    _rows(mod, root, out, harness="claude-code")

    [run] = _read(out / "run.jsonl")
    assert run["harness_version"] == "2.1.330"


def test_deepagents_harness_version_is_the_package_at_the_commit(
    mod: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "shards"
    # Harbor's LangGraph agent reports LangGraph's version, not Deep Agents'.
    _trial(root, "a__1", agent_info={"name": "langgraph", "version": "1.2.25"})
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],  # noqa: S607  # git on PATH
        check=True, capture_output=True, text=True, cwd=REPO_ROOT,
    ).stdout.strip()  # fmt: skip
    pyproject = (REPO_ROOT / "libs" / "deepagents" / "pyproject.toml").read_text()
    version = mod.tomllib.loads(pyproject)["project"]["version"]
    out = tmp_path / "rows"

    _rows(mod, root, out, harness="bare", commit=head)

    [run] = _read(out / "run.jsonl")
    assert run["harness_version"] == version


def test_run_without_trials_has_an_empty_summary(
    mod: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "rows"

    assert _rows(mod, tmp_path / "missing", out) == []

    [run] = _read(out / "run.jsonl")
    assert (run["n_trials"], run["score"], run["cost_usd"]) == (0, None, None)


@pytest.mark.parametrize("table", ["runs", "trials"])
def test_print_schema_writes_bigquery_json(
    mod: ModuleType, capsys: pytest.CaptureFixture[str], table: str
) -> None:
    assert mod.main(["--print-schema", table]) == 0

    schema = json.loads(capsys.readouterr().out)

    assert {"name": "run_id", "type": "STRING", "mode": "REQUIRED"} in schema


def test_missing_run_identity_is_rejected(mod: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="run_id"):
        mod.main(
            [
                "--results-dir",
                str(tmp_path),
                "--out-dir",
                str(tmp_path / "o"),
                "--benchmark",
                "b",
                "--model",
                "m",
                "--harness",
                "h",
            ]
        )


def test_experiment_link_opens_the_comparison_view(mod: ModuleType) -> None:
    session = {"id": "e1", "reference_dataset_id": "d1", "tenant_id": "t"}

    assert mod.experiment_link(session) == {
        "langsmith_experiment_id": "e1",
        "langsmith_dataset_id": "d1",
        "langsmith_url": "https://smith.langchain.com/o/t/datasets/d1/compare"
        "?selectedSessions=e1",
    }
    assert mod.experiment_link({"id": "e1"}) == {}


def test_failed_experiment_lookup_leaves_the_run_unlinked(mod: ModuleType) -> None:
    # Port 9 (discard) on localhost refuses the connection without the network.
    assert mod.find_experiment("exp", "key", api="http://127.0.0.1:9") == {}


def test_run_is_scored_on_its_docs_task_set(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    tokens = {"n_input_tokens": 1_000_000, "n_cache_tokens": 0, "n_output_tokens": 0}
    for trial, reward in (("a__1", 1.0), ("a__2", 1.0), ("b__1", 0.0), ("c__1", 0.0)):
        _trial(
            root,
            trial,
            verifier_result={"rewards": {"reward": reward}},
            agent_result=tokens,
        )
    out = tmp_path / "rows"

    _rows(mod, root, out, benchmark="tb4", tasks=["a", "b", "missing"])

    [run] = _read(out / "run.jsonl")
    # Task c is outside the set; the set's unrun task is not counted.
    assert (run["n_tasks"], run["score"]) == (2, pytest.approx(0.5))
    # Every trial costs $5 (1M uncached input at Opus's list price).
    assert (run["cost_usd"], run["cost_se"]) == (pytest.approx(5.0), 0.0)


def test_score_standard_error_holds_the_task_set_fixed(mod: ModuleType) -> None:
    tasks = [[1.0, 0.0], [1.0]]

    # Task 2's single trial takes task 1's variance (0.5): sqrt(.25 + .5) / 2.
    assert mod.score_se(tasks) == pytest.approx(0.75**0.5 / 2)


def test_harvey_standard_error_uses_the_spread_of_task_means(mod: ModuleType) -> None:
    trials = [
        {"task": task, "score": score, "cost_usd": None}
        for task, score in (("a", 1.0), ("a", 1.0), ("b", 0.5), ("b", 0.5))
    ]

    harvey = mod.summarize(trials, benchmark="harvey")
    other = mod.summarize(trials, benchmark="tb4")

    # Task means 1.0 and 0.5: stdev 0.354, over sqrt(2) tasks.
    assert harvey["score_se"] == pytest.approx(0.25)
    assert other["score_se"] == 0.0


def test_trial_row_links_the_langsmith_trace(mod: ModuleType, tmp_path: Path) -> None:
    root = tmp_path / "shards"
    _trial(root, "memo__abc", config={"job_id": "job-1"})
    _trial(root, "memo__def")

    traced, untraced = _rows(mod, root, tmp_path / "rows")

    # The id Harbor's LangSmith plugin gives the trial's root run.
    key = "harbor-langsmith:job-1:trial:memo__abc:id-memo__abc"
    assert traced["langsmith_trace_id"] == str(uuid.uuid5(uuid.NAMESPACE_URL, key))
    assert untraced["langsmith_trace_id"] is None


def test_docs_baseline_scores_every_task_set(mod: ModuleType) -> None:
    baseline = json.loads(mod.BASELINE_PATH.read_text())

    for row in baseline["results"]:
        tasks = mod.task_set(baseline, row["benchmark"], row["model"])
        assert tasks is not None
        assert row["n_tasks"] == len(tasks)


def test_docs_baseline_rows_say_when_and_with_what_they_ran(mod: ModuleType) -> None:
    baseline = json.loads(mod.BASELINE_PATH.read_text())

    for row in baseline["results"]:
        assert datetime.fromisoformat(row["started_at"]).tzinfo is not None
        assert row["harness_version"]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        # Anthropic bills uncached input at the cache-write rate.
        (MODEL, {"uncached_input": 5, "cached_input": 0.2, "output": 20}),
        # OpenAI lists a cache-write price, but caches automatically at input.
        (
            "openai:gpt-6.2-sol",
            {"uncached_input": 2, "cached_input": 0.1, "output": 10},
        ),
        # Our `fireworks` prefix is models.dev's `fireworks-ai`.
        (
            "fireworks:accounts/fireworks/models/kimi-k3p1-pro",
            {"uncached_input": 2, "cached_input": 0.2, "output": 10},
        ),
        ("openai:not-listed", None),
    ],
)
def test_catalog_prices_follow_the_docs_method(
    mod: ModuleType, model: str, expected: dict[str, float] | None
) -> None:
    assert mod.catalog_prices(CATALOG, model) == expected


def test_suite_override_beats_models_dev(mod: ModuleType) -> None:
    prices = {"uncached_input": 1.0, "cached_input": 0.1, "output": 2.0}
    suite = {"models": {"x": {"ref": MODEL, "prices": prices}}}

    assert mod.resolve_prices(suite, MODEL, "file:///nonexistent.json") == (
        prices,
        "suite.toml",
    )


def test_unreadable_models_dev_leaves_the_run_unpriced(
    mod: ModuleType, tmp_path: Path
) -> None:
    missing = (tmp_path / "missing.json").as_uri()

    prices, _ = mod.resolve_prices({}, MODEL, missing)

    assert prices is None
