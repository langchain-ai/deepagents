"""Decide whether a release can reuse its release PR's CI unit-test results.

`release.yml`'s `pre-release-checks` re-runs a package's whole unit-test suite
against the built wheel. For a normal release that repeats work CI already did
on the release PR, on the same code. This script looks for evidence that the
repeat adds nothing. It prints `reuse=true` only when every condition holds:

1. The release commit is the squash merge of this package's release PR
   (`release(<package>): <version>`).
2. The PR has a commit C whose CI test jobs for this package and Python version
   all succeeded, and the release commit's tree differs from C's only in the
   package's `CHANGELOG.md`. Curated release notes are the only expected
   difference, and CI deliberately skips tests for that changelog-only commit.
3. Main had not moved when C was created: the release commit's parent is an
   ancestor of C. So CI tested C merged with that same main, which is C's own
   tree. With (2), CI tested exactly the code being released.
4. The built wheel contains every git-tracked file of the import package,
   byte for byte, plus at most known generated files. CI tests the source
   tree; the release tests the wheel. Identical package files make the two the
   same code, so a file left out of the wheel still forces the full suite.

Anything missing, ambiguous, or unreadable prints `reuse=false` with a reason,
and the caller runs the full suite exactly as before. The script never fails
the release: exit status is 0 unless it is invoked wrongly.

Environment:
    REPO            owner/name
    RELEASE_SHA     the commit being released
    PKG_NAME        distribution name, e.g. deepagents-code
    VERSION         version being released
    PYTHON_VERSION  this pre-release matrix leg's Python version
    WORKING_DIR     package directory, e.g. libs/code (relative to the checkout)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final

# Release package -> the `name:` of its test job in ci.yml. CI renders each
# matrix leg as "<name> / Python <version> (<os>)", plus " [k/n]" when sharded.
CI_TEST_JOB: Final[dict[str, str]] = {
    "deepagents": "🧪 Test deepagents",
    "deepagents-code": "🧪 Test deepagents-code",
    "deepagents-talon": "🧪 Test deepagents-talon",
    "deepagents-acp": "🧪 Test acp",
    "langchain-daytona": "🧪 Test daytona",
    "langchain-modal": "🧪 Test modal",
    "langchain-runloop": "🧪 Test runloop",
    "langchain-vercel-sandbox": "🧪 Test vercel",
    "langchain-quickjs": "🧪 Test quickjs",
}

# Files a release build adds to the wheel that are not tracked in git.
# deepagents-code's hatch hook stamps the build commit for `dcode doctor`.
GENERATED_WHEEL_FILES: Final[frozenset[str]] = frozenset({"_build_info.py"})

# How far back to fetch the release commit and the PR head. Release PRs have a
# handful of commits; anything deeper falls back to running the tests.
FETCH_DEPTH: Final[int] = 50

_SHARD = re.compile(r" \[(\d+)/(\d+)\]$")


@dataclass(frozen=True)
class Decision:
    """Whether to reuse CI results, and why."""

    reuse: bool
    reason: str
    commit: str = ""


@dataclass(frozen=True)
class CheckRun:
    """The fields of a GitHub check run this script reads."""

    name: str
    status: str
    conclusion: str | None


def ci_test_result(runs: list[CheckRun], job: str, python: str) -> str:
    """Classify CI's tests for one package and Python version on one commit.

    Returns:
        "passed" when every ubuntu leg for `python` completed successfully
        and, for sharded jobs, every shard is present. "absent" when there
        are no such legs or all were skipped (CI skips tests on a
        changelog-only curated-notes commit). "unusable" otherwise: failed,
        cancelled, still running, or missing shards.
    """
    prefix = f"{job} / Python {python} (ubuntu-latest)"
    legs = [run for run in runs if run.name == prefix or run.name.startswith(f"{prefix} [")]
    legs = [run for run in legs if run.conclusion != "skipped"]
    if not legs:
        return "absent"
    if any(run.status != "completed" or run.conclusion != "success" for run in legs):
        return "unusable"
    shards = [_SHARD.search(run.name) for run in legs]
    if any(shards):
        if not all(shards):
            return "unusable"
        totals = {int(match.group(2)) for match in shards if match}
        seen = {int(match.group(1)) for match in shards if match}
        if len(totals) != 1 or seen != set(range(1, totals.pop() + 1)):
            return "unusable"
    elif len(legs) != 1:
        return "unusable"
    return "passed"


def choose_tested_commit(
    commits: list[str],
    changed_files: dict[str, list[str]],
    check_runs: dict[str, list[CheckRun]],
    *,
    changelog: str,
    job: str,
    python: str,
) -> Decision:
    """Pick the newest PR commit that CI tested on the release's exact code.

    Args:
        commits: PR commits newest first, each descended from the release
            commit's parent.
        changed_files: per commit, the paths whose content differs between
            that commit and the release commit.
        check_runs: per commit, its check runs.
        changelog: the one path allowed to differ (curated release notes).
        job: the package's CI test job name.
        python: the Python version this release leg tests.
    """
    for commit in commits:
        extra = sorted(set(changed_files[commit]) - {changelog})
        if extra:
            # Older commits only add differences (a lockfile refresh, the
            # version bump itself), so stop rather than reach past them.
            return Decision(False, f"release code differs from PR commit {commit[:10]} in {extra[:5]}")
        result = ci_test_result(check_runs[commit], job, python)
        if result == "passed":
            return Decision(True, f"CI passed on PR commit {commit[:10]} with identical code", commit)
        if result == "unusable":
            return Decision(False, f"CI tests on PR commit {commit[:10]} did not all succeed")
        # "absent": a changelog-only commit; its parent carries the result.
    return Decision(False, "no PR commit with passing CI tests on identical code")


def compare_wheel(wheel: Path, tracked: dict[str, bytes], import_name: str) -> list[str]:
    """List the ways the wheel's import package differs from tracked source.

    Args:
        wheel: the built wheel.
        tracked: git-tracked files under the import package, keyed by their
            path relative to the package directory ("pkg/mod.py"), with content.
        import_name: the top-level import package.

    Returns:
        Problems found; empty when the wheel ships exactly the tracked files.
    """
    problems = []
    with zipfile.ZipFile(wheel) as archive:
        shipped = {
            name: archive.read(name)
            for name in archive.namelist()
            if name.startswith(f"{import_name}/") and not name.endswith("/")
        }
    for path, content in sorted(tracked.items()):
        if path not in shipped:
            problems.append(f"{path} is tracked but not in the wheel")
        elif hashlib.sha256(shipped[path]).digest() != hashlib.sha256(content).digest():
            problems.append(f"{path} differs between the wheel and the source")
    generated = {f"{import_name}/{name}" for name in GENERATED_WHEEL_FILES}
    for path in sorted(set(shipped) - set(tracked) - generated):
        problems.append(f"{path} is in the wheel but not tracked in git")
    return problems


# ----------------------------------------------------------------- GitHub ---


def _run(args: list[str], *, cwd: Path | None = None) -> str:
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True).stdout


def _gh_json(path: str) -> object:
    return json.loads(_run(["gh", "api", "-H", "Accept: application/vnd.github+json", path]))


def _check_runs(repo: str, commit: str) -> list[CheckRun]:
    # The default `filter=latest` keeps only the newest attempt of each run.
    out = _run([
        "gh", "api", "--paginate",
        f"/repos/{repo}/commits/{commit}/check-runs?per_page=100",
        "--jq", '.check_runs[] | select(.app.slug == "github-actions") | {name, status, conclusion}',
    ])
    return [CheckRun(**json.loads(line)) for line in out.splitlines() if line.strip()]


def decide(env: dict[str, str], checkout: Path) -> Decision:
    """Gather the evidence from GitHub and the checkout, then decide."""
    repo, sha = env["REPO"], env["RELEASE_SHA"]
    package, version, python = env["PKG_NAME"], env["VERSION"], env["PYTHON_VERSION"]
    working_dir = env["WORKING_DIR"].strip("/")

    job = CI_TEST_JOB.get(package)
    if job is None:
        return Decision(False, f"no CI test job is mapped for {package}")

    pulls = _gh_json(f"/repos/{repo}/commits/{sha}/pulls")
    title = f"release({package}): {version}"
    matches = [pr for pr in pulls if pr.get("merged_at") and pr.get("title") == title]
    if len(matches) != 1:
        return Decision(False, f"{sha[:10]} is not the merge of a single PR titled {title!r}")
    pr = matches[0]
    head = pr["head"]["sha"]

    _run(
        ["git", "fetch", "--quiet", "--no-tags", "--filter=blob:none", f"--depth={FETCH_DEPTH}",
         "origin", sha, f"+refs/pull/{pr['number']}/head:refs/remotes/origin/release-pr"],
        cwd=checkout,
    )
    parents = _run(["git", "rev-list", "--parents", "-n", "1", sha], cwd=checkout).split()[1:]
    if len(parents) != 1:
        return Decision(False, f"{sha[:10]} is not a squash merge")
    base = parents[0]

    # Newest first; stops at the release commit's parent, so every listed
    # commit descends from it. A head that does not contain the parent means
    # main moved after the PR's last update: nothing qualifies.
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, head], cwd=checkout, check=False,
    )
    if ancestor.returncode != 0:
        return Decision(False, "main moved after the release PR's last commit")
    commits = _run(["git", "rev-list", "--first-parent", head, f"^{base}"], cwd=checkout).split()
    if not commits:
        return Decision(False, "release PR has no commits beyond main")

    changelog = f"{working_dir}/CHANGELOG.md"
    changed, runs = {}, {}
    for commit in commits:
        changed[commit] = _run(["git", "diff", "--name-only", commit, sha], cwd=checkout).split()
        runs[commit] = _check_runs(repo, commit)
    decision = choose_tested_commit(
        commits, changed, runs, changelog=changelog, job=job, python=python,
    )
    if not decision.reuse:
        return decision
    # rev-list stops at the parent along first parents only; confirm the
    # chosen commit really descends from it.
    descends = subprocess.run(
        ["git", "merge-base", "--is-ancestor", base, decision.commit], cwd=checkout, check=False,
    )
    if descends.returncode != 0:
        return Decision(False, f"PR commit {decision.commit[:10]} does not descend from main at merge")

    import_name = package.replace("-", "_")
    package_dir = checkout / working_dir / import_name
    wheels = sorted((checkout / working_dir / "dist").glob("*.whl"))
    if not package_dir.is_dir() or len(wheels) != 1:
        return Decision(False, f"cannot compare the wheel with {working_dir}/{import_name}")
    paths = _run(["git", "ls-files", "-z", import_name], cwd=checkout / working_dir).split("\0")
    tracked = {path: (checkout / working_dir / path).read_bytes() for path in paths if path}
    problems = compare_wheel(wheels[0], tracked, import_name)
    if problems:
        return Decision(False, f"wheel differs from tested source: {problems[:3]}")
    return decision


def main() -> int:
    """Print GitHub Actions outputs for the decision."""
    required = ("REPO", "RELEASE_SHA", "PKG_NAME", "VERSION", "PYTHON_VERSION", "WORKING_DIR")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        print(f"missing environment: {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        decision = decide(dict(os.environ), Path.cwd())
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError, TypeError) as error:
        detail = getattr(error, "stderr", "") or error
        decision = Decision(False, f"could not gather evidence: {str(detail).strip()[:300]}")
    print(f"reuse={'true' if decision.reuse else 'false'}")
    # One line per output: a newline would end the value early.
    print(f"reason={' '.join(decision.reason.split())}")
    print(f"commit={decision.commit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
