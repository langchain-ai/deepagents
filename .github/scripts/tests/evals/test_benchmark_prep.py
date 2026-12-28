"""Tests for the harness benchmark preset step of the Harbor workflow.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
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


def _preset(mod: ModuleType, suite_dir: Path, benchmark: str) -> dict[str, str]:
    return mod.benchmark_preset(mod.load_suite(suite_dir), benchmark, suite_dir)


def test_listed_benchmark_runs_its_task_subset_one_shard_per_task(
    mod: ModuleType, tmp_path: Path
) -> None:
    preset = _preset(mod, _suite_dir(tmp_path), "listed")
    assert preset["dataset"] == "org/listed"
    assert preset["include_tasks"] == "a/one a/two"
    assert preset["n_shards"] == "2"
    assert preset["agent_timeout_multiplier"] == "0.5"
    assert preset["judge_models"] == "judge"
    assert preset["n_retries"] == "2"
    assert preset["concurrency"] == "3"


def test_whole_dataset_benchmark_has_no_task_filter(
    mod: ModuleType, tmp_path: Path
) -> None:
    preset = _preset(mod, _suite_dir(tmp_path), "whole")
    assert preset["include_tasks"] == ""
    assert preset["n_shards"] == "63"
    # Empty falls back to the dispatch's judge.
    assert preset["judge_models"] == ""


def test_dataset_picks_its_benchmark_and_other_datasets_get_none(
    mod: ModuleType, tmp_path: Path
) -> None:
    suite = mod.load_suite(_suite_dir(tmp_path))
    assert mod.find_benchmark(suite, "org/whole") == "whole"
    assert mod.find_benchmark(suite, "terminal-bench/terminal-bench-2") is None
    assert mod.find_benchmark(suite, "") is None


@pytest.mark.parametrize("benchmark", ["missing", ""])
def test_unknown_benchmark_is_rejected(
    mod: ModuleType, tmp_path: Path, benchmark: str
) -> None:
    with pytest.raises(mod.SuiteError, match="Unknown benchmark"):
        _preset(mod, _suite_dir(tmp_path), benchmark)


def test_empty_task_list_is_rejected(mod: ModuleType, tmp_path: Path) -> None:
    suite_dir = _suite_dir(tmp_path, tasks="# nothing yet\n")
    with pytest.raises(mod.SuiteError, match="empty"):
        _preset(mod, suite_dir, "listed")


@pytest.mark.parametrize(
    ("dataset", "tasks"),
    [
        ("terminal-bench/terminal-bench-cpu-only", 63),
        ("terminal-bench-science/terminal-bench-science", 41),
        ("mercor/apex-agents-1-1", 48),
        ("harveyai/lab", 40),
    ],
)
def test_main_writes_preset_for_checked_in_suite(
    mod: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dataset: str,
    tasks: int,
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("DATASET", dataset)
    mod.main()
    preset = dict(line.split("=", 1) for line in output.read_text().splitlines())
    assert preset["dataset"] == dataset
    assert preset["n_shards"] == str(tasks)
    listed = preset["include_tasks"].split()
    assert len(listed) in {0, tasks}


def test_main_writes_nothing_for_other_datasets(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("DATASET", "terminal-bench/terminal-bench-2")
    mod.main()
    assert not output.exists()
