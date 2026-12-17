"""Tests for the BigQuery run and trial rows of a harness benchmark run.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "benchmark_rows.py"
MODEL = "anthropic:claude-opus-5-5"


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
) -> list[dict[str, Any]]:
    """Run the script and return its trial rows."""
    args = [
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
        "bare",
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


def test_model_outside_the_suite_is_left_unpriced(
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
