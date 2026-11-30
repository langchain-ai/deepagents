"""Tests for the release-please workflow."""

import json
import re
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[4]
WORKFLOW = ROOT / ".github/workflows/release-please.yml"
CONFIG = ROOT / "release-please-config.json"
RELEASE_WORKFLOW = ROOT / ".github/workflows/release.yml"
COMMENT_UPDATE_WORKFLOW = ROOT / ".github/workflows/release_comment_update.yml"
PENDING_SCRIPT = ROOT / ".github/scripts/release/list_pending_releases.sh"


def _load_workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def _needs(job: dict) -> set[str]:
    needs = job.get("needs", [])
    if isinstance(needs, str):
        return {needs}
    return set(needs)


def _condition(job: dict) -> str:
    return " ".join(str(job.get("if", "")).split())


def _step(job: dict, step_id: str) -> dict:
    return next(step for step in job["steps"] if step.get("id") == step_id)


def _evaluate(
    condition: str, values: dict[str, str], *, cancelled: bool = False
) -> bool:
    """Evaluate an Actions `if:` expression against concrete `needs` values.

    Substring assertions cannot tell correct nesting from no nesting: flattening
    the parentheses, or swapping `||` for `&&`, leaves every clause present while
    inverting the meaning. Only the boolean structure catches that, so evaluate it.

    Supports just the subset the workflow uses — `!cancelled()`, `always()`,
    `&&`, `||`, parentheses, and `needs.<job>.result` /
    `needs.<job>.outputs.<name>` compared against single-quoted literals.
    """
    expr = condition
    for ref, value in values.items():
        expr = expr.replace(ref, repr(value))
    expr = expr.replace("!cancelled()", repr(not cancelled))
    # always() unconditionally disables the implicit success() gate; the
    # hand-checked needs.*.result clauses beside it carry the fail-closed load.
    expr = expr.replace("always()", repr(True))
    expr = expr.replace("&&", " and ").replace("||", " or ")
    leftover = re.findall(r"needs\.[\w.-]+", expr)
    assert not leftover, f"unsubstituted references (update the test): {leftover}"
    return bool(eval(expr))  # noqa: S307 - workflow-derived, no external input


def test_condition_references_only_declared_needs() -> None:
    """Every job referenced in a job-level `if:` must appear in its `needs:`.

    The Actions `needs` context only contains declared dependencies: a
    reference to an undeclared job evaluates to an empty string instead of
    erroring, so a `result == 'success'` clause silently fails and the job
    skips even when its real dependency succeeded. This is what let the
    `update-lockfiles` fix reference the guard jobs without depending on
    them. Checking for undeclared references in `env:`/`run:` steps is out of
    scope — there it is a runtime bug, not an always-skip gate.
    """
    for job_name, job in _load_workflow()["jobs"].items():
        condition = str(job.get("if", ""))
        declared = _needs(job)
        undeclared = {
            ref.split(".")[1]
            for ref in re.findall(r"needs\.[\w-]+(?=\.(?:result|outputs)\b)", condition)
            if ref.split(".")[1] not in declared
        }
        assert not undeclared, f"{job_name} if: references undeclared needs: {undeclared}"


def test_trigger_releases_can_comment_on_release_pr() -> None:
    """Grant only the permissions needed to dispatch and report releases."""
    workflow = _load_workflow()

    assert workflow["jobs"]["trigger-releases"]["permissions"] == {
        "actions": "write",
        "issues": "read",
        "pull-requests": "write",
    }


def test_release_dispatch_and_maintenance_are_independent() -> None:
    """Publish dispatch and maintenance start in parallel off the push."""
    workflow = _load_workflow()
    jobs = workflow["jobs"]

    assert "concurrency" not in workflow

    trigger = jobs["trigger-releases"]
    assert _needs(trigger) == {"detect-release-commit"}
    # The empty-commit guard runs inside the detector, before detection, so a
    # failed guard also blocks the dispatch.
    detect_steps = [step.get("name") for step in jobs["detect-release-commit"]["steps"]]
    assert detect_steps.index("Reject empty commits") < detect_steps.index(
        "Check if release PRs were merged"
    )

    # The separate guard job is gone: its check runs inside release-please.
    assert "guard-pending-release" not in jobs

    # Maintenance does not wait for the detector's runner start-up.
    release_please = jobs["release-please"]
    assert _needs(release_please) == set()

    for name in ("label-release-prs", "update-lockfiles"):
        assert _needs(jobs[name]) == {"release-please"}, name


def test_release_notes_check_dispatches_after_each_lockfile_push() -> None:
    """Each lockfile leg re-validates its own PR once its push has landed."""
    jobs = _load_workflow()["jobs"]
    # The separate job is gone: it waited on the whole matrix and a runner start-up.
    assert "dispatch-release-notes-check" not in jobs

    job = jobs["update-lockfiles"]
    names = [step.get("name") for step in job["steps"]]
    # Last, so the check validates the head the lockfile push produced.
    assert names[-1] == "Dispatch release-notes check"
    assert names.index("Commit and push") < names.index("Dispatch release-notes check")
    step = job["steps"][-1]
    # A failed lockfile refresh must not block the check; a cancelled run may.
    assert step["if"] == "${{ !cancelled() }}"
    assert step["env"]["RELEASE_PR"] == "${{ toJson(matrix.pr) }}"
    assert "gh workflow run release_notes_check.yml" in step["run"]
    assert job["permissions"]["actions"] == "write"


def test_release_please_skips_release_commits_before_queueing() -> None:
    """A release commit must not take the concurrency group's pending slot.

    The job-level `if:` is evaluated before the job joins its concurrency
    group, so a release commit skipped here never displaces a pending push.
    """
    release_please_if = _condition(_load_workflow()["jobs"]["release-please"])

    def runs(event: str, message: str | None) -> bool:
        expr = release_please_if.replace("github.event_name", repr(event))
        expr = expr.replace(
            "!startsWith(github.event.head_commit.message, 'release(')",
            repr(not (message or "").startswith("release(")),
        )
        expr = expr.replace("||", " or ")
        assert "github." not in expr, expr
        return bool(eval(expr))  # noqa: S307 - workflow-derived, no external input

    assert runs("push", "fix(sdk): something")
    assert runs("push", "hotfix(repo): repair history")
    assert not runs("push", "release(deepagents): 1.2.3 (#1)")
    # Dispatched refreshes have no head commit and always run.
    assert runs("workflow_dispatch", None)


def _downstream_runs(condition: str, prs: str, *, release_please: str = "success",
                     cancelled: bool = False) -> bool:
    return _evaluate(
        condition,
        {
            "needs.release-please.result": release_please,
            "needs.release-please.outputs.prs": prs,
        },
        cancelled=cancelled,
    )


@pytest.mark.parametrize("job", ["update-lockfiles", "label-release-prs"])
def test_downstream_conditions_fail_closed(job: str) -> None:
    """Follow-up jobs run only after a successful release-please with PRs.

    A deferred release-please (guard skip=true) succeeds without writing
    `prs`, so these must skip on an empty or unset value.
    """
    condition = _condition(_load_workflow()["jobs"][job])
    assert "!cancelled()" in condition

    assert _downstream_runs(
        condition, '[{"number": 1, "headBranchName": "release-please--branches--main--components--deepagents"}]'
    )
    assert not _downstream_runs(condition, "[]")
    assert not _downstream_runs(condition, "")
    assert not _downstream_runs(condition, "[1]", release_please="failure")
    assert not _downstream_runs(condition, "[1]", release_please="skipped")
    assert not _downstream_runs(condition, "[1]", cancelled=True)


def test_label_release_prs_is_off_the_lockfile_path() -> None:
    """Labeling must not sit between release-please and the lockfile refresh."""
    jobs = _load_workflow()["jobs"]
    assert "label-release-prs" not in _needs(jobs["update-lockfiles"])
    assert not any(
        step.get("name") == "Label release PRs" for step in jobs["release-please"]["steps"]
    )


def _guard_step() -> dict:
    return _step(_load_workflow()["jobs"]["release-please"], "guard")


def test_guard_runs_inside_the_concurrency_group_before_any_write() -> None:
    """The pending check cannot go stale while the job waits in the queue."""
    job = _load_workflow()["jobs"]["release-please"]
    assert job["concurrency"]["group"] == "release-please"
    steps = job["steps"]
    names = [step.get("name") for step in steps]
    guard_index = next(i for i, step in enumerate(steps) if step.get("id") == "guard")
    # Checkout and the empty-commit check come first and write nothing.
    assert names.index("Reject empty commits") < guard_index
    assert all("uses" in step or step.get("name") == "Reject empty commits"
               for step in steps[:guard_index])
    # Everything that can touch release branches is gated on the guard.
    for step in steps[guard_index + 1 :]:
        assert step.get("if") == "steps.guard.outputs.skip == 'false'", step.get("name")
    assert job["permissions"]["actions"] == "read"


def test_both_jobs_block_empty_commits_with_one_script() -> None:
    jobs = _load_workflow()["jobs"]
    for name in ("detect-release-commit", "release-please"):
        step = next(s for s in jobs[name]["steps"] if s.get("name") == "Reject empty commits")
        assert step["run"].strip() == "bash .github/scripts/release/reject_empty_commit.sh", name


def test_guard_defers_instead_of_polling() -> None:
    """The guard defers to release.yml's post-publish refresh; it never polls."""
    job = _load_workflow()["jobs"]["release-please"]
    script = _guard_step()["run"]
    # The old 45-minute label poll is gone; only GitHub read errors retry.
    assert "MAX_WAIT" not in script
    assert "POLL_INTERVAL" not in script
    retry = int(re.search(r"^\s*RETRY_INTERVAL=(\d+)", script, re.MULTILINE).group(1))
    fails = int(re.search(r"^\s*MAX_QUERY_FAILS=(\d+)", script, re.MULTILINE).group(1))
    # A hard timeout leaves `skip` unset, which blocks maintenance; the retry
    # budget has to finish well inside the job timeout.
    assert job["timeout-minutes"] * 60 - retry * fails >= 300

    # A pending release PR defers this run (skip=true) to the refresh dispatch.
    defer = script[script.index('if [ -z "$PENDING" ]; then') :]
    assert 'echo "skip=true" >> "$GITHUB_OUTPUT"' in defer
    # Release commits never reach the guard, so it has no release-commit path.
    assert "RELEASE_COMMIT" not in script


def test_pending_check_reads_labels_directly() -> None:
    """Search-index lag must not hide a cleared label."""
    script = PENDING_SCRIPT.read_text()
    # Candidates come from `gh pr list --label` (search index); each is then
    # re-read with `gh pr view`, which reflects a just-flipped label.
    assert "gh pr list" in script
    assert "gh pr view" in script
    body = _guard_step()["run"]
    assert "bash .github/scripts/release/list_pending_releases.sh" in body


def test_dispatched_runs_are_maintenance_only() -> None:
    """A dispatched refresh must never re-detect a release commit."""
    workflow = _load_workflow()
    # PyYAML parses the bare `on` key as boolean True.
    triggers = workflow[True]
    assert "workflow_dispatch" in triggers
    assert triggers["push"] == {"branches": ["main"]}

    detect = workflow["jobs"]["detect-release-commit"]
    step = _step(detect, "check-releases")
    assert step["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    script = step["run"]
    # Up to the branch's `exit 0`; its body has a nested `if ... fi`.
    dispatch_branch = re.search(
        r'if \[ "\$EVENT_NAME" = "workflow_dispatch" \]; then(.*?\n\s*exit 0\n)',
        script,
        re.DOTALL,
    )
    assert dispatch_branch, "missing the workflow_dispatch short-circuit"
    assert 'echo "release-commit=false" >> "$GITHUB_OUTPUT"' in dispatch_branch.group(1)
    assert "exit 0" in dispatch_branch.group(1)
    # Only main's scripts may run maintenance with write access.
    assert step["env"]["GIT_REF"] == "${{ github.ref }}"
    assert '"$GIT_REF" != "refs/heads/main"' in dispatch_branch.group(1)
    assert "exit 1" in dispatch_branch.group(1)
    # It must come before any release detection writes an output.
    assert script.index("workflow_dispatch") < script.index("release-commit=true")

    # The empty-commit guard still runs first on dispatch, so a dispatch cannot
    # route release-please around a blocked empty commit.
    reject = next(s for s in detect["steps"] if s.get("name") == "Reject empty commits")
    assert "if" not in reject


def test_dispatched_refresh_defers_on_sibling_failure() -> None:
    """A refresh after a good publish must not go red over a sibling's failure."""
    step = _guard_step()
    assert step["env"]["EVENT_NAME"] == "${{ github.event_name }}"
    script = step["run"]
    body = script[script.index("fail_failed_releases() {") :]
    # The refresh branch comes before the HEAD-subject hotfix branch.
    assert body.index('"$IS_REFRESH" = true') < body.index('"$IS_HOTFIX" = true')
    assert 'defer_reason="post-publish refresh"' in body


def test_release_workflow_dispatches_refresh_after_tagging() -> None:
    """release.yml closes the loop the guard's deferral relies on."""
    release = yaml.safe_load(RELEASE_WORKFLOW.read_text())
    job = release["jobs"]["refresh-release-prs"]

    # After the label flip, never before: see the release-please guard step.
    assert _needs(job) == {"mark-release"}
    condition = _condition(job)
    assert "needs.mark-release.result == 'success'" in condition
    assert "github.ref == 'refs/heads/main'" in condition
    assert job["permissions"] == {"actions": "write"}

    script = "\n".join(step.get("run", "") for step in job["steps"])
    assert "gh workflow run release-please.yml" in script
    assert "--ref main" in script


def test_release_comment_update_ignores_dispatched_refreshes() -> None:
    """Only the push-triggered release-commit run reports the outcome."""
    workflow = yaml.safe_load(COMMENT_UPDATE_WORKFLOW.read_text())
    job = workflow["jobs"]["comment"]
    condition = _condition(job)
    assert "github.event.workflow_run.event == 'push'" in condition
    assert "github.event_name == 'workflow_dispatch'" in condition

    # The release-commit run now finishes before its publish does, so the poll
    # has to cover a full publish and still end before the job timeout.
    script = "\n".join(step.get("run", "") for step in job["steps"])
    deadline = int(re.search(r"deadline=\$\(\(SECONDS \+ (\d+)\)\)", script).group(1))
    assert deadline >= 900
    assert job["timeout-minutes"] * 60 - deadline >= 120


def test_release_please_maintenance_stays_serialized() -> None:
    """Only the release-please action is serialized, and it is never cancelled."""
    release_please = _load_workflow()["jobs"]["release-please"]

    # Job-scoped, not workflow-scoped: workflow-level concurrency would let
    # GitHub coalesce away a pending release-commit run before it can dispatch.
    assert release_please["concurrency"] == {
        "group": "release-please",
        "cancel-in-progress": False,
    }


def test_every_component_is_wired_for_detection_and_dispatch() -> None:
    """A component missing from either list publishes nothing, silently.

    `trigger-releases` is gated on the per-package outputs, so an unwired
    component skips the dispatch — and since the guard requires a successful
    dispatch on release commits, maintenance skips too. Every job would be green
    while the release did not happen. The detector now fails loudly in that case;
    this keeps the two hand-maintained lists from drifting in the first place.
    """
    jobs = _load_workflow()["jobs"]
    detect_job = jobs["detect-release-commit"]
    detect = _step(detect_job, "check-releases")["run"]
    trigger_if = _condition(jobs["trigger-releases"])
    packages = json.loads(CONFIG.read_text())["packages"]

    for path, meta in packages.items():
        component = meta["component"]
        assert f"release\\({component}\\)" in detect, (
            f"detect-release-commit does not match release({component})"
        )
        changelog = f"^{path}/{meta['changelog-path']}$"
        assert changelog in detect, (
            f"detect-release-commit does not watch {changelog}"
        )

    flags = [name for name in detect_job["outputs"] if name.endswith("-release")]
    assert len(flags) == len(packages), (
        f"{len(flags)} per-package outputs for {len(packages)} configured packages"
    )
    for flag in flags:
        assert f"needs.detect-release-commit.outputs.{flag} == 'true'" in trigger_if, (
            f"{flag} does not gate trigger-releases; that package would never publish"
        )


def test_unmatched_release_commit_fails_loudly() -> None:
    """A release commit matching no package must not conclude green."""
    detect = _step(
        _load_workflow()["jobs"]["detect-release-commit"], "check-releases"
    )["run"]

    assert 'ANY_PACKAGE=false' in detect
    assert detect.count("ANY_PACKAGE=true") == len(
        json.loads(CONFIG.read_text())["packages"]
    )
    # YAML block scalars strip the common indentation, so the closing `fi` of a
    # top-level `if` sits at column 0 in the parsed script.
    guard = re.search(
        r'^if \[ -n "\$RELEASE_VERSION" \] && \[ "\$ANY_PACKAGE" = false \]; then\n'
        r"(.*?)^fi$",
        detect,
        re.DOTALL | re.MULTILINE,
    )
    assert guard, "missing the unmatched-release-commit guard"
    assert "::error::" in guard.group(1)
    assert "exit 1" in guard.group(1)


def _run_pending_script(tmp_path: Path, *, listed: list[int], labels: dict[int, list[str]],
                        pulls: dict[str, list[dict]], include: str) -> list[int]:
    """Run list_pending_releases.sh against a fake `gh`."""
    import subprocess

    state = tmp_path / "state.json"
    state.write_text(json.dumps({"listed": listed, "labels": {str(k): v for k, v in labels.items()},
                                 "pulls": pulls}))
    fake = tmp_path / "gh"
    fake.write_text(f"""#!/usr/bin/env python3
import json, sys
state = json.load(open({str(state)!r}))
args = sys.argv[1:]
if args[:2] == ["pr", "list"]:
    label = args[args.index("--label") + 1]
    numbers = state["listed"] if label == "auto:release-pending" else []
    print(json.dumps([{{"number": n, "title": f"release(pkg): {{n}}"}} for n in numbers]))
elif args[:2] == ["pr", "view"]:
    print("\\n".join(state["labels"].get(args[2], [])))
elif args[0] == "api":
    sha = args[-1].split("/commits/")[1].split("/")[0]
    print(json.dumps(state["pulls"].get(sha, [])))
else:
    sys.exit(f"unexpected gh {{args}}")
""")
    fake.chmod(0o755)
    result = subprocess.run(
        ["bash", str(PENDING_SCRIPT)], capture_output=True, text=True, check=True,
        env={"PATH": f"{tmp_path}:/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
             "REPO": "o/r", "INCLUDE_SHAS": include},
    )
    return [pr["number"] for pr in json.loads(result.stdout)]


def test_pending_check_finds_a_merge_the_label_search_has_not_indexed(tmp_path: Path) -> None:
    """A release PR merged seconds ago is pending even if the search misses it."""
    pulls = {
        "aaa": [{"number": 7, "title": "release(pkg): 7", "merged_at": "now"}],
        "bbb": [{"number": 8, "title": "release(pkg): 8", "merged_at": None}],
    }
    labels = {7: ["auto:release-pending"], 8: ["auto:release-pending"], 9: ["auto:release-tagged"]}
    # PR 7 is missing from the search; PR 9 is a stale hit already tagged; the
    # commit for PR 8 has no merged PR (an open PR sharing the SHA).
    assert _run_pending_script(tmp_path, listed=[9], labels=labels, pulls=pulls,
                               include="aaa bbb") == [7]


def test_guard_checks_recent_release_commits_from_history() -> None:
    body = _guard_step()["run"]
    fn = body[body.index("list_pending_json() {") :]
    assert "git log --since='1 hour ago'" in fn
    assert "INCLUDE_SHAS=" in fn
    assert "/^release\\(/" in fn
