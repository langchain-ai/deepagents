"""Tests for reusing release PR CI results in pre-release checks."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
import yaml
from release_pr_test_evidence import (
    CI_TEST_JOB,
    CheckRun,
    choose_tested_commit,
    ci_test_result,
    compare_wheel,
)

ROOT = Path(__file__).resolve().parents[4]
JOB = "🧪 Test deepagents-code"
CHANGELOG = "libs/code/CHANGELOG.md"


def _leg(python: str = "3.14", shard: str = "", conclusion: str | None = "success",
         status: str = "completed", os: str = "ubuntu-latest", job: str = JOB) -> CheckRun:
    suffix = f" [{shard}]" if shard else ""
    return CheckRun(f"{job} / Python {python} ({os}){suffix}", status, conclusion)


def _shards(conclusion: str = "success") -> list[CheckRun]:
    return [_leg(shard=f"{k}/3", conclusion=conclusion) for k in (1, 2, 3)]


# ------------------------------------------------------------ ci_test_result

def test_all_shards_passing_is_passed() -> None:
    assert ci_test_result(_shards(), JOB, "3.14") == "passed"


def test_unsharded_leg_passing_is_passed() -> None:
    runs = [_leg("3.11", job="🧪 Test deepagents"), _leg("3.12", job="🧪 Test deepagents")]
    assert ci_test_result(runs, "🧪 Test deepagents", "3.12") == "passed"


def test_missing_shard_is_unusable() -> None:
    assert ci_test_result(_shards()[:2], JOB, "3.14") == "unusable"


@pytest.mark.parametrize("conclusion", ["failure", "cancelled", "timed_out", None])
def test_any_unsuccessful_shard_is_unusable(conclusion: str | None) -> None:
    runs = _shards()
    runs[1] = _leg(shard="2/3", conclusion=conclusion,
                   status="completed" if conclusion else "in_progress")
    assert ci_test_result(runs, JOB, "3.14") == "unusable"


def test_skipped_tests_are_absent() -> None:
    # CI skips the test jobs on a changelog-only curated-notes commit.
    runs = [CheckRun(JOB, "completed", "skipped")]
    assert ci_test_result(runs, JOB, "3.14") == "absent"


def test_other_python_versions_and_windows_do_not_count() -> None:
    runs = [_leg("3.13"), _leg("3.14", os="windows-latest")]
    assert ci_test_result(runs, JOB, "3.14") == "absent"


def test_similarly_named_job_does_not_count() -> None:
    # "🧪 Test deepagents" must not pick up "🧪 Test deepagents-code" legs.
    assert ci_test_result(_shards(), "🧪 Test deepagents", "3.14") == "absent"


# ------------------------------------------------------ choose_tested_commit

def _choose(commits, changed, runs):
    return choose_tested_commit(commits, changed, runs, changelog=CHANGELOG, job=JOB, python="3.14")


def test_walks_past_curated_notes_commit_to_tested_lockfile_commit() -> None:
    # Shape of release PR #8013: version bump, lockfile refresh, curated notes.
    commits = ["notes", "lockfile", "bump"]
    changed = {"notes": [], "lockfile": [CHANGELOG], "bump": [CHANGELOG, "libs/code/uv.lock"]}
    runs = {"notes": [CheckRun(JOB, "completed", "skipped")], "lockfile": _shards(), "bump": []}
    decision = _choose(commits, changed, runs)
    assert decision.reuse
    assert decision.commit == "lockfile"


def test_stops_at_first_code_difference() -> None:
    commits = ["notes", "bump"]
    changed = {"notes": [], "bump": ["libs/code/uv.lock"]}
    runs = {"notes": [CheckRun(JOB, "completed", "skipped")], "bump": _shards()}
    decision = _choose(commits, changed, runs)
    assert not decision.reuse
    assert "uv.lock" in decision.reason


def test_failed_tests_on_identical_code_do_not_reuse() -> None:
    decision = _choose(["head"], {"head": []}, {"head": _shards("failure")})
    assert not decision.reuse


def test_no_ci_at_all_does_not_reuse() -> None:
    decision = _choose(["head"], {"head": []}, {"head": []})
    assert not decision.reuse


def test_only_the_package_changelog_may_differ() -> None:
    other_changelog = "libs/deepagents/CHANGELOG.md"
    decision = _choose(["head"], {"head": [other_changelog]}, {"head": _shards()})
    assert not decision.reuse


# ------------------------------------------------------------ compare_wheel

def _wheel(tmp_path: Path, files: dict[str, bytes]) -> Path:
    path = tmp_path / "pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
        archive.writestr("pkg-1.0.dist-info/METADATA", b"Name: pkg\n")
    return path


def test_identical_wheel_has_no_problems(tmp_path: Path) -> None:
    files = {"pkg/__init__.py": b"", "pkg/a.py": b"x = 1\n"}
    assert compare_wheel(_wheel(tmp_path, files), files, "pkg") == []


def test_file_left_out_of_wheel_is_a_problem(tmp_path: Path) -> None:
    tracked = {"pkg/__init__.py": b"", "pkg/data.json": b"{}"}
    wheel = _wheel(tmp_path, {"pkg/__init__.py": b""})
    assert compare_wheel(wheel, tracked, "pkg") == ["pkg/data.json is tracked but not in the wheel"]


def test_changed_file_is_a_problem(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, {"pkg/a.py": b"x = 2\n"})
    assert compare_wheel(wheel, {"pkg/a.py": b"x = 1\n"}, "pkg") == [
        "pkg/a.py differs between the wheel and the source"
    ]


def test_untracked_wheel_file_is_a_problem_unless_generated(tmp_path: Path) -> None:
    tracked = {"pkg/a.py": b""}
    wheel = _wheel(tmp_path, {**tracked, "pkg/_build_info.py": b"COMMIT='x'\n", "pkg/stray.py": b""})
    assert compare_wheel(wheel, tracked, "pkg") == ["pkg/stray.py is in the wheel but not tracked in git"]


# ------------------------------------------------------------------ wiring

def test_every_released_package_maps_to_a_ci_test_job() -> None:
    """A package missing here silently always runs the full suite."""
    config = json.loads((ROOT / "release-please-config.json").read_text())
    components = {entry["component"] for entry in config["packages"].values()}
    assert components == set(CI_TEST_JOB)

    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    names = {job.get("name") for job in ci["jobs"].values()}
    assert set(CI_TEST_JOB.values()) <= names


def test_ci_test_jobs_render_legs_the_script_expects() -> None:
    """The leg-name format comes from `_test.yml`'s job name template."""
    test_yml = yaml.safe_load((ROOT / ".github/workflows/_test.yml").read_text())
    template = next(iter(test_yml["jobs"].values()))["name"]
    assert template.startswith("Python ${{ matrix.python-version }} (${{ matrix.os }})")
    assert "format(' [{0}]', matrix.shard)" in template


def test_pre_release_checks_gate_only_test_steps_on_reuse() -> None:
    release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    job = release["jobs"]["pre-release-checks"]
    assert job["permissions"] == {"contents": "read", "checks": "read", "pull-requests": "read"}

    steps = {step.get("name"): step for step in job["steps"]}
    reuse = steps["Reuse release PR test results"]
    assert reuse["id"] == "reuse"
    # The ripgrep bypass means CI may have skipped the rg-gated tests.
    assert reuse["if"] == "${{ !inputs.full-unit-tests && !inputs.dangerous-skip-ripgrep-check }}"
    assert "_workflow/.github/scripts/release/release_pr_test_evidence.py" in reuse["run"]

    scripts = steps["Check out release scripts"]["with"]
    assert scripts["ref"] == "${{ github.sha }}"
    assert ".github/scripts/release/release_pr_test_evidence.py" in scripts["sparse-checkout"]

    gate = "steps.reuse.outputs.reuse != 'true'"
    for name in ("Install sandbox provider extras", "Install ripgrep", "Run unit tests"):
        assert gate in steps[name]["if"], name
    # The wheel import checks still run on every release.
    for name in ("Import dist package", "Import published package (again)"):
        assert "reuse" not in str(steps[name].get("if", "")), name

    names = [step.get("name") for step in job["steps"]]
    assert names.index("Check out release scripts") < names.index("Reuse release PR test results")
    assert names.index("Reuse release PR test results") < names.index("Install sandbox provider extras")


def test_full_unit_tests_input_defaults_off() -> None:
    release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    inputs = release[True]["workflow_dispatch"]["inputs"]
    assert inputs["full-unit-tests"]["type"] == "boolean"
    assert inputs["full-unit-tests"]["default"] is False
