"""Tests for collecting the benchmark runs a merged PR approved for Hex.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "benchmark_publish.py"
REPO = "langchain-ai/deepagents"
SHA = "merge123"
BRANCH = "me/evals/x"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gha_benchmark_publish", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"Could not load module spec for {SCRIPT}"
        raise AssertionError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_row(run_id: str, harness: str = "bare", **overrides: Any) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "run_attempt": 1,
        "benchmark": "harvey",
        "model": "anthropic:claude-opus-5-5",
        "harness": harness,
        "score": 0.6,
        "n_trials": 40,
        "branch": "me/evals/x",
        **overrides,
    }


class FakeGh:
    """Answer the `gh` calls the script makes from canned data."""

    def __init__(
        self,
        comments: list[dict[str, Any]],
        runs: dict[str, dict[str, Any]],
        rows: dict[str, list[dict[str, Any]]],
        writers: set[str],
        pulls: list[dict[str, Any]] | None = None,
        files: list[str] | None = None,
        parent_baseline: list[dict[str, Any]] | None = None,
    ) -> None:
        self.files, self.parent_baseline = files or [], parent_baseline
        self.comments, self.runs, self.rows, self.writers = (
            comments,
            runs,
            rows,
            writers,
        )
        self.pulls = (
            pulls
            if pulls is not None
            else [
                {
                    "number": 7,
                    "html_url": f"https://github.com/{REPO}/pull/7",
                    "merged_at": "2026-12-11T00:00:00Z",
                    "merge_commit_sha": SHA,
                    "head": {"ref": BRANCH},
                }
            ]
        )

    def __call__(self, *args: str) -> str:
        if args[0] == "run":
            return self._download(args[2], args[args.index("--dir") + 1])
        path = next(a for a in args if a.startswith("repos/"))
        if path.endswith(f"/commits/{SHA}/pulls"):
            return json.dumps(self.pulls)
        if path.endswith(f"/commits/{SHA}"):
            files = [{"filename": f} for f in self.files]
            return json.dumps({"files": files, "parents": [{"sha": "parent"}]})
        if "/contents/" in path:
            if self.parent_baseline is None:
                raise subprocess.CalledProcessError(1, "gh")
            return json.dumps({"results": self.parent_baseline, "tasks": {}})
        if path.endswith("/comments"):
            return "".join(json.dumps(c) + "\n" for c in self.comments)
        if "/collaborators/" in path:
            user = path.split("/")[-2]
            return json.dumps(
                {"permission": "write" if user in self.writers else "read"}
            )
        run_id = path.split("/")[-1]
        if run_id not in self.runs:
            raise subprocess.CalledProcessError(1, "gh")
        return json.dumps(self.runs[run_id])

    def _download(self, run_id: str, target: str) -> str:
        for i, row in enumerate(self.rows.get(run_id, [])):
            leaf = Path(target) / f"benchmark-rows-{i}"
            leaf.mkdir(parents=True)
            (leaf / "run.jsonl").write_text(json.dumps(row) + "\n")
            trials = [_trial(row, task) for task in ("a", "b")]
            (leaf / "trials.jsonl").write_text(
                "".join(json.dumps(t) + "\n" for t in trials)
            )
        return ""


def _trial(row: dict[str, Any], task: str) -> dict[str, Any]:
    keys = ("run_id", "run_attempt")
    return {**{k: row[k] for k in keys}, "task": task, "reward": 1.0}


def _comment(body: str, author: str, at: str) -> dict[str, Any]:
    return {"body": body, "user": {"login": author}, "created_at": at, "html_url": "u"}


def _harbor_run(
    branch: str = BRANCH, path: str = ".github/workflows/harbor.yml"
) -> dict[str, Any]:
    return {"path": path, "event": "workflow_dispatch", "head_branch": branch}


def _collect(
    mod: ModuleType, tmp_path: Path, fake: FakeGh
) -> tuple[int, list[dict[str, Any]], str]:
    count = mod.collect(REPO, SHA, tmp_path, fake)
    published = tmp_path / "results.jsonl"
    rows = (
        [json.loads(line) for line in published.read_text().splitlines()]
        if published.exists()
        else []
    )
    comment = (
        (tmp_path / "comment.md").read_text()
        if (tmp_path / "comment.md").exists()
        else ""
    )
    return count, rows, comment


def test_approved_run_is_published_with_who_approved_it(
    mod: ModuleType, tmp_path: Path
) -> None:
    fake = FakeGh(
        comments=[
            _comment(
                "looks good\n/publish-evals 101\n/publish-evals 102",
                "alice",
                "2026-12-10T00:00:00Z",
            )
        ],
        runs={"101": _harbor_run(), "102": _harbor_run()},
        rows={
            "101": [_run_row("101")],
            "102": [_run_row("102", harness="claude-code")],
        },
        writers={"alice"},
    )

    count, rows, comment = _collect(mod, tmp_path, fake)

    assert count == 2
    assert {r["harness"] for r in rows} == {"bare", "claude-code"}
    row = rows[0]
    assert row["pr_number"] == 7
    assert row["published_at"]
    assert row["score"] == 0.6
    assert row["branch"] == "me/evals/x"
    trials = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert sorted((t["run_id"], t["task"]) for t in trials) == [
        ("101", "a"),
        ("101", "b"),
        ("102", "a"),
        ("102", "b"),
    ]
    assert list(row) == [
        c["name"] for c in json.loads((tmp_path / "results.schema.json").read_text())
    ]
    assert (
        f"60.0% from run [101](https://github.com/{REPO}/actions/runs/101)" in comment
    )


def test_later_approval_replaces_earlier_for_the_same_setup(
    mod: ModuleType, tmp_path: Path
) -> None:
    fake = FakeGh(
        comments=[
            _comment("/publish-evals 102", "alice", "2026-12-10T02:00:00Z"),
            _comment("/publish-evals 101", "alice", "2026-12-10T01:00:00Z"),
        ],
        runs={"101": _harbor_run(), "102": _harbor_run()},
        rows={"101": [_run_row("101")], "102": [_run_row("102", score=0.7)]},
        writers={"alice"},
    )

    _, rows, _ = _collect(mod, tmp_path, fake)

    assert [(r["run_id"], r["score"]) for r in rows] == [("102", 0.7)]


def test_latest_run_attempt_wins(mod: ModuleType, tmp_path: Path) -> None:
    fake = FakeGh(
        comments=[_comment("/publish-evals 101", "alice", "2026-12-10T00:00:00Z")],
        runs={"101": _harbor_run()},
        rows={"101": [_run_row("101", run_attempt=2, score=0.8), _run_row("101")]},
        writers={"alice"},
    )

    _, rows, _ = _collect(mod, tmp_path, fake)

    assert [(r["run_attempt"], r["score"]) for r in rows] == [(2, 0.8)]


@pytest.mark.parametrize(
    ("author", "run", "reason"),
    [
        ("mallory", _harbor_run(), "lacks write access"),
        ("alice", _harbor_run(branch="other"), "not this PR's branch"),
        (
            "alice",
            _harbor_run(path=".github/workflows/evals.yml"),
            "not an Evals - Harbor run",
        ),
    ],
)
def test_ineligible_approvals_are_skipped_with_a_reason(
    mod: ModuleType, tmp_path: Path, author: str, run: dict[str, Any], reason: str
) -> None:
    fake = FakeGh(
        comments=[_comment("/publish-evals 101", author, "2026-12-10T00:00:00Z")],
        runs={"101": run},
        rows={"101": [_run_row("101")]},
        writers={"alice"},
    )

    count, rows, comment = _collect(mod, tmp_path, fake)

    assert (count, rows) == (0, [])
    assert "Nothing was published." in comment
    assert reason in comment


def test_unknown_run_and_run_without_rows_are_skipped(
    mod: ModuleType, tmp_path: Path
) -> None:
    fake = FakeGh(
        comments=[
            _comment("/publish-evals 999", "alice", "2026-12-10T00:00:00Z"),
            _comment("/publish-evals 101", "alice", "2026-12-10T01:00:00Z"),
        ],
        runs={"101": _harbor_run()},
        rows={},
        writers={"alice"},
    )

    _, _, comment = _collect(mod, tmp_path, fake)

    assert "run not found" in comment
    assert "no benchmark rows" in comment


@pytest.mark.parametrize(
    "body", ["/publish-evals", "please /publish-evals 101", "/publish-evals 101 now"]
)
def test_only_a_bare_command_line_counts(mod: ModuleType, body: str) -> None:
    assert mod.approvals([_comment(body, "alice", "t")]) == []


def test_direct_push_or_pr_without_approvals_publishes_nothing(
    mod: ModuleType, tmp_path: Path
) -> None:
    direct = FakeGh(comments=[], runs={}, rows={}, writers=set(), pulls=[])
    unapproved = FakeGh(
        comments=[_comment("lgtm", "alice", "t")], runs={}, rows={}, writers=set()
    )

    assert mod.collect(REPO, SHA, tmp_path / "a", direct) == 0
    assert mod.collect(REPO, SHA, tmp_path / "b", unapproved) == 0
    assert not (tmp_path / "b" / "comment.md").exists()


def test_only_the_published_attempts_trials_are_published(
    mod: ModuleType, tmp_path: Path
) -> None:
    fake = FakeGh(
        comments=[
            _comment("/publish-evals 101", "alice", "2026-12-10T01:00:00Z"),
            _comment("/publish-evals 102", "alice", "2026-12-10T02:00:00Z"),
        ],
        runs={"101": _harbor_run(), "102": _harbor_run()},
        rows={
            "101": [_run_row("101")],
            "102": [_run_row("102", run_attempt=2), _run_row("102")],
        },
        writers={"alice"},
    )

    mod.collect(REPO, SHA, tmp_path, fake)

    trials = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert {(t["run_id"], t["run_attempt"]) for t in trials} == {("102", 2)}
    schema = json.loads((tmp_path / "trials.schema.json").read_text())
    assert {"name": "task", "type": "STRING", "mode": "REQUIRED"} in schema


def test_json_columns_are_streamed_as_strings(mod: ModuleType) -> None:
    row = {"task": "t", "rewards": {"reward": 1.0}, "reward": 1.0}

    assert mod.streamable(row, mod.TRIAL_SCHEMA) == {
        "task": "t",
        "rewards": '{"reward": 1.0}',
        "reward": 1.0,
    }
    assert mod.streamable({"rewards": None}, mod.TRIAL_SCHEMA) == {"rewards": None}


def _baseline_merge(
    mod: ModuleType, tmp_path: Path, parent: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """Collect a merge that changed the baseline from `parent`; return its rows."""
    fake = FakeGh(
        comments=[],
        runs={},
        rows={},
        writers=set(),
        files=[mod.BASELINE_FILE],
        parent_baseline=parent,
    )
    mod.collect(REPO, SHA, tmp_path, run=fake)
    lines = (tmp_path / "results.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_merge_adding_the_docs_baseline_publishes_every_row(
    mod: ModuleType, tmp_path: Path
) -> None:
    baseline = json.loads(mod.BASELINE_PATH.read_text())["results"]

    rows = _baseline_merge(mod, tmp_path, parent=None)

    assert len(rows) == len(baseline)
    assert {(r["run_id"], r["pr_number"]) for r in rows} == {("docs", 7)}
    assert rows[0]["score"] == baseline[0]["score"]
    assert "docs_baseline.json" in (tmp_path / "comment.md").read_text()


def test_baseline_edit_publishes_only_the_changed_rows(
    mod: ModuleType, tmp_path: Path
) -> None:
    baseline = json.loads(mod.BASELINE_PATH.read_text())["results"]
    parent = [*baseline[:-1], {**baseline[-1], "score": 0.0}]

    rows = _baseline_merge(mod, tmp_path, parent=parent)

    # Re-appending unchanged rows would hide runs published since.
    assert [(r["benchmark"], r["model"], r["harness"]) for r in rows] == [
        (baseline[-1]["benchmark"], baseline[-1]["model"], baseline[-1]["harness"])
    ]


def test_baseline_task_set_edit_publishes_no_rows(
    mod: ModuleType, tmp_path: Path
) -> None:
    baseline = json.loads(mod.BASELINE_PATH.read_text())["results"]

    assert _baseline_merge(mod, tmp_path, parent=baseline) == []
