"""Tests for the harness benchmark suite prep step.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "benchmark_prep.py"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gha_benchmark_prep", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"Could not load module spec for {SCRIPT}"
        raise AssertionError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _suite_dir(tmp_path: Path, tasks: str = "a/one\n# skipped\n\na/two\n") -> Path:
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "small.txt").write_text(tasks)
    (tmp_path / "suite.toml").write_text(
        """
[defaults]
sandbox_env = "langsmith"
rollouts = 3
concurrency = 3
n_retries = 2
reasoning_effort = "medium"
env_build_timeout_multiplier = 2.0
harbor_package_override = "harbor"

[models.fast]
ref = "anthropic:fast"
harnesses = ["bare", "pi"]

[models.slow]
ref = "openai:slow"
harnesses = ["bare", "codex"]

[benchmarks.listed]
dataset = "org/listed"
tasks = "small.txt"
agent_timeout_multiplier = 0.5
judge_models = "judge"

[benchmarks.whole]
dataset = "org/whole"
n_tasks = 63
agent_timeout_multiplier = 1.0
"""
    )
    return tmp_path


def test_listed_benchmark_runs_each_model_harness_on_its_tasks(
    mod: ModuleType, tmp_path: Path
) -> None:
    suite_dir = _suite_dir(tmp_path)
    matrix = mod.build_matrix(
        mod.load_suite(suite_dir), "listed", "all", "all", suite_dir
    )
    entries = matrix["include"]
    assert [e["label"] for e in entries] == [
        "fast-bare",
        "fast-pi",
        "slow-bare",
        "slow-codex",
    ]
    first = entries[0]
    assert first["include_tasks"] == "a/one a/two"
    assert first["n_shards"] == "2"
    assert first["shard_parallel"] == "2"
    assert first["agent_timeout_multiplier"] == "0.5"
    assert first["judge_models"] == "judge"
    assert first["n_retries"] == "2"


def test_whole_dataset_benchmark_shards_per_task_without_task_filter(
    mod: ModuleType, tmp_path: Path
) -> None:
    suite_dir = _suite_dir(tmp_path)
    entry = mod.build_matrix(
        mod.load_suite(suite_dir), "whole", "slow", "codex", suite_dir
    )["include"][0]
    assert entry["include_tasks"] == ""
    assert entry["n_shards"] == "63"
    # 40 sandboxes per model at 3 trials per shard.
    assert entry["shard_parallel"] == "13"
    # Empty falls back to the leaf workflow's default judge.
    assert entry["judge_models"] == ""


def test_harness_filter_skips_models_that_lack_it(
    mod: ModuleType, tmp_path: Path
) -> None:
    suite_dir = _suite_dir(tmp_path)
    matrix = mod.build_matrix(
        mod.load_suite(suite_dir), "listed", "all", "pi", suite_dir
    )
    assert [e["label"] for e in matrix["include"]] == ["fast-pi"]


@pytest.mark.parametrize(
    ("benchmark", "models", "harnesses"),
    [
        ("missing", "all", "all"),
        ("all", "all", "all"),
        ("listed", "fast,nope", "all"),
        ("listed", "all", "claude-code"),
        ("listed", "fast", "codex"),
    ],
)
def test_bad_selection_is_rejected(
    mod: ModuleType, tmp_path: Path, benchmark: str, models: str, harnesses: str
) -> None:
    suite_dir = _suite_dir(tmp_path)
    with pytest.raises(mod.SuiteError):
        mod.build_matrix(
            mod.load_suite(suite_dir), benchmark, models, harnesses, suite_dir
        )


def test_empty_task_list_is_rejected(mod: ModuleType, tmp_path: Path) -> None:
    suite_dir = _suite_dir(tmp_path, tasks="# nothing yet\n")
    with pytest.raises(mod.SuiteError, match="empty"):
        mod.build_matrix(mod.load_suite(suite_dir), "listed", "all", "all", suite_dir)


def test_main_writes_matrix_for_checked_in_suite(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("BENCHMARK", "tbs")
    monkeypatch.setenv("MODELS", "kimi")
    monkeypatch.setenv("HARNESSES", "all")
    mod.main()
    key, _, value = output.read_text().strip().partition("=")
    entries = json.loads(value)["include"]
    assert key == "matrix"
    assert [e["agent_impl"] for e in entries] == ["bare", "claude-code", "codex", "pi"]
    assert {e["n_shards"] for e in entries} == {"41"}
    assert len(entries[0]["include_tasks"].split()) == 41


def test_model_retries_are_off_unless_the_dispatch_asks(
    mod: ModuleType, tmp_path: Path
) -> None:
    suite_dir = _suite_dir(tmp_path)
    suite = mod.load_suite(suite_dir)
    default = mod.build_matrix(suite, "listed", "all", "all", suite_dir)["include"]
    assert {e["model_retries"] for e in default} == {"0"}
    asked = mod.build_matrix(
        suite, "listed", "all", "all", suite_dir, model_retries="3"
    )["include"]
    # Only the Deep Agents graph runs get retries; native CLIs stay at 0.
    assert {e["label"]: e["model_retries"] for e in asked} == {
        "fast-bare": "3",
        "fast-pi": "0",
        "slow-bare": "3",
        "slow-codex": "0",
    }


def test_invalid_model_retries_is_rejected(mod: ModuleType, tmp_path: Path) -> None:
    suite_dir = _suite_dir(tmp_path)
    with pytest.raises(mod.SuiteError, match="model_retries"):
        mod.build_matrix(
            mod.load_suite(suite_dir),
            "listed",
            "all",
            "all",
            suite_dir,
            model_retries="-1",
        )
