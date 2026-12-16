"""Tests for the PR comparison of harness benchmark runs with published results.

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
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "benchmark_report.py"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gha_benchmark_report", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"Could not load module spec for {SCRIPT}"
        raise AssertionError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(**overrides: Any) -> dict[str, Any]:
    return {
        "run_id": "42",
        "commit_sha": "abcdef1234",
        "branch": "me/evals/x",
        "benchmark": "harvey",
        "model": "anthropic:claude-opus-5-5",
        "harness": "bare",
        "score": 0.612,
        "cost_usd": 12.345,
        "n_trials": 40,
        "n_errors": 1,
        **overrides,
    }


def _published(**overrides: Any) -> dict[str, str]:
    # `bq head --format=json` prints every value as a string.
    row = {
        "benchmark": "harvey",
        "model": "anthropic:claude-opus-5-5",
        "harness": "bare",
        "score": "0.58",
        "cost_usd": "11",
        "published_at": "2026-12-01T00:00:00",
    }
    return {**row, **overrides}


def test_baseline_is_the_latest_published_row_for_the_same_setup(
    mod: ModuleType, tmp_path: Path
) -> None:
    published = [
        _published(score="0.5", published_at="2026-12-02T00:00:00"),
        _published(
            score="0.9", harness="claude-code", published_at="2026-12-03T00:00:00"
        ),
        _published(score="0.4", published_at="2026-11-01T00:00:00"),
    ]
    (tmp_path / "run.jsonl").write_text(json.dumps(_run()) + "\n")
    (tmp_path / "published.json").write_text(json.dumps(published))
    out = tmp_path / "baseline.json"

    mod.main(
        [
            "baseline",
            "--run",
            str(tmp_path / "run.jsonl"),
            "--published",
            str(tmp_path / "published.json"),
            "--out",
            str(out),
        ]
    )

    assert json.loads(out.read_text())["score"] == "0.5"


@pytest.mark.parametrize("published", ["", "not json", "[]"])
def test_baseline_is_null_without_published_rows(
    mod: ModuleType, tmp_path: Path, published: str
) -> None:
    (tmp_path / "run.jsonl").write_text(json.dumps(_run()) + "\n")
    (tmp_path / "published.json").write_text(published)
    out = tmp_path / "baseline.json"

    mod.main(
        [
            "baseline",
            "--run",
            str(tmp_path / "run.jsonl"),
            "--published",
            str(tmp_path / "published.json"),
            "--out",
            str(out),
        ]
    )

    assert json.loads(out.read_text()) is None


def test_comment_compares_each_run_and_says_how_to_publish(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    rows = tmp_path / "rows"
    for name, run, baseline in (
        ("a", _run(), _published()),
        ("b", _run(harness="claude-code", cost_usd=None), None),
    ):
        (rows / name).mkdir(parents=True)
        (rows / name / "run.jsonl").write_text(json.dumps(run) + "\n")
        (rows / name / "baseline.json").write_text(json.dumps(baseline) + "\n")
    out = tmp_path / "comment.md"

    mod.main(["comment", "--rows-dir", str(rows), "--out", str(out)])

    comment = out.read_text()
    assert (
        "| harvey;claude-opus-5-5;bare | **61.2%** 🟢 +3.2 | 58.0% | — "
        "| $12.35 | $11.00 | 40 (1) |" in comment
    )
    assert (
        "| harvey;claude-opus-5-5;claude-code | **61.2%** 🆕 | — | — | — | — "
        "| 40 (1) |" in comment
    )
    assert "run [42](https://github.com/o/r/actions/runs/42)" in comment
    assert "/publish-evals 42" in comment
    assert "`abcdef1` on `me/evals/x`" in comment


def _trial(task: str, reward: float | str | None, error: str | None = None) -> dict:
    return {"task": task, "reward": reward, "error_type": error}


def test_baseline_carries_the_published_trials_of_its_run(
    mod: ModuleType, tmp_path: Path
) -> None:
    published = [_published(run_id="7", run_attempt="2")]
    trials = [
        {"run_id": run_id, "run_attempt": attempt, **_trial(task, reward)}
        for run_id, attempt, task, reward in (
            ("7", "2", "a", "1"),
            ("7", "1", "a", "0"),  # an earlier attempt of the same run
            ("8", "2", "b", "0"),
        )
    ]
    (tmp_path / "run.jsonl").write_text(json.dumps(_run()) + "\n")
    (tmp_path / "published.json").write_text(json.dumps(published))
    (tmp_path / "trials.json").write_text(json.dumps(trials))
    out = tmp_path / "baseline.json"

    mod.main(
        [
            "baseline",
            "--run",
            str(tmp_path / "run.jsonl"),
            "--published",
            str(tmp_path / "published.json"),
            "--published-trials",
            str(tmp_path / "trials.json"),
            "--out",
            str(out),
        ]
    )

    assert json.loads(out.read_text())["trials"] == [
        {"task": "a", "reward": "1", "error_type": None}
    ]


def test_same_tasks_scores_only_tasks_both_runs_finished(mod: ModuleType) -> None:
    trials = [
        _trial("a", 1.0),
        _trial("a", 0.0),  # a: 0.5
        _trial("b", 1.0),
        _trial("c", None, "AgentTimeoutError"),  # c: only errored here
        _trial("d", 1.0),  # d: not in the baseline
    ]
    base_trials = [
        _trial("a", "1"),  # `bq head` prints numbers as strings
        _trial("b", "0"),
        _trial("b", "1", "NonZeroAgentExitCodeError"),  # errored, dropped
        _trial("c", "1"),
    ]

    assert mod.same_task_scores(trials, base_trials) == (0.75, 0.5, 2)
    row = mod.table_row(_run(), {**_published(), "trials": base_trials}, trials)
    assert "| **75.0%** 🟢 +25.0 vs 50.0% <sub>2 tasks</sub> |" in row


def test_same_tasks_is_blank_without_baseline_trials(mod: ModuleType) -> None:
    assert mod.same_task_scores([_trial("a", 1.0)], []) is None
    row = mod.table_row(_run(), _published(), [_trial("a", 1.0)])
    assert "| 58.0% | — |" in row


def test_comment_without_runs_fails(mod: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no benchmark runs"):
        mod.main(["comment", "--rows-dir", str(tmp_path), "--out", str(tmp_path / "c")])


RUN_URL = "https://smith.langchain.com/o/t/datasets/d1/compare?selectedSessions=e1"


@pytest.mark.parametrize(
    ("run", "baseline", "cell"),
    [
        (
            {"langsmith_url": RUN_URL, "langsmith_dataset_id": "d1"},
            {"langsmith_experiment_id": "e0", "langsmith_dataset_id": "d1"},
            f"[compare]({RUN_URL},e0)",
        ),
        (
            {"langsmith_url": RUN_URL, "langsmith_dataset_id": "d1"},
            {"langsmith_experiment_id": "e0", "langsmith_dataset_id": "d2"},
            f"[run]({RUN_URL})",
        ),
        ({"langsmith_url": RUN_URL}, None, f"[run]({RUN_URL})"),
        ({}, {"langsmith_experiment_id": "e0"}, "—"),
    ],
    ids=["same-dataset", "other-dataset", "no-baseline", "no-experiment"],
)
def test_langsmith_link_compares_only_experiments_of_one_dataset(
    mod: ModuleType,
    run: dict[str, Any],
    baseline: dict[str, Any] | None,
    cell: str,
) -> None:
    assert mod.table_row(_run(**run), baseline).endswith(f"| {cell} |")


@pytest.mark.parametrize(
    ("score", "mark"),
    [
        (0.62, "🟢 +4.0"),
        (0.60, "+2.0 <sub>within noise</sub>"),
        (0.575, "-0.5 <sub>within noise</sub>"),
        (0.55, "🔴 -3.0"),
    ],
)
def test_change_is_marked_up_down_or_noise(
    mod: ModuleType, score: float, mark: str
) -> None:
    row = mod.table_row(_run(score=score), _published(score="0.58"))
    assert f" {mark} | 58.0% |" in row
