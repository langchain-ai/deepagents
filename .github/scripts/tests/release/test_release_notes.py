"""Pytest shim for the curated release-notes Node.js tests."""

import json
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
AUTOMATION_WORKFLOW = ROOT / ".github/workflows/release_notes.yml"
CHECK_WORKFLOW = ROOT / ".github/workflows/release_notes_check.yml"
RELEASE_PLEASE_WORKFLOW = ROOT / ".github/workflows/release-please.yml"


def test_release_notes_node_tests() -> None:
    """Run native Node.js tests for the GitHub workflow helper."""
    result = subprocess.run(
        [
            "node",
            "--test",
            ".github/scripts/tests/release/release-notes.test.js",
            ".github/scripts/tests/release/draft-release-notes.test.js",
        ],
        cwd=ROOT,
        check=False,
        text=True,
        capture_output=True,
    )
    # Surface the node output (including failing test names) in the pytest report
    # instead of a bare CalledProcessError with no context.
    if result.returncode != 0:
        raise AssertionError(
            f"Node tests failed (exit {result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )


def _load_workflow(path: Path) -> dict:
    workflow = yaml.safe_load(path.read_text())
    workflow["on"] = workflow.pop(True, workflow.get("on"))
    return workflow


def test_required_check_is_attached_to_the_validated_pr_head() -> None:
    """Attach native PR checks and explicit refreshes to the release head."""
    workflow = _load_workflow(CHECK_WORKFLOW)

    assert set(workflow["on"]) == {
        "issue_comment",
        "pull_request",
        "workflow_dispatch",
    }
    assert set(workflow["on"]["issue_comment"]["types"]) == {
        "created",
        "edited",
        "deleted",
    }
    assert workflow["permissions"] == {
        "checks": "write",
        "contents": "read",
        "issues": "write",
        # The new-entries courtesy comment targets the release PR, whose branch
        # is owned by the release-bot app installation; issues: write alone
        # intermittently 403s there.
        "pull-requests": "write",
    }
    job = workflow["jobs"]["curated-release-notes"]
    assert "github.event_name == 'pull_request'" in job["name"]
    assert "curated release notes" in job["name"]
    assert job["timeout-minutes"] == 15
    checkout = job["steps"][0]
    assert checkout["with"]["ref"] == "main"
    assert checkout["with"]["persist-credentials"] is False
    assert "environment" not in job
    check_workflow = CHECK_WORKFLOW.read_text()
    assert "expectedHead: pr.head.sha" in check_workflow
    assert "initialDraftPollAttempts: context.eventName === 'issue_comment' ? 0 : 72" in check_workflow
    # Refresh runs share one package-agnostic job name across every release PR, so the
    # refreshed check's title/summary must name the validated package and version.
    assert "Curated release notes are valid for ${target}" in check_workflow
    assert "Validation result for ${target}: ${result.status}." in check_workflow
    assert "head_sha: pr.head.sha" in check_workflow
    assert "github.rest.checks.create" in check_workflow
    assert "github.rest.checks.update" in check_workflow
    # Pull-request runs publish the native required status. Refresh triggers only
    # create a head check for the same-repository release PR, after the strict
    # release-branch identity check has passed.
    assert check_workflow.index("if (!isReleaseBranchPr(pr))") < check_workflow.index(
        "github.rest.checks.create"
    )
    assert "isReleaseBranchPr(pr)" in check_workflow
    # Only the sync path may re-dispatch the apply, from its own job: the check job
    # (which pull_request runs execute from the PR's YAML) never gets actions: write.
    assert "permissions" not in job
    reapply = workflow["jobs"]["reapply"]
    assert reapply["permissions"] == {"actions": "write"}
    assert "github.event_name == 'workflow_dispatch'" in reapply["if"]
    assert "!cancelled()" in reapply["if"]
    assert "workflow_id: 'release_notes.yml'" in check_workflow
    assert "context.eventName === 'workflow_dispatch' && result.reapply === true" in check_workflow
    release_please = RELEASE_PLEASE_WORKFLOW.read_text()
    assert "--ref main" in release_please
    assert "needs.update-lockfiles.result == 'success'" not in release_please


@pytest.mark.parametrize(
    ("outcome", "check_id", "status", "finalized"),
    [
        ("success", "123", "in_progress", False),
        ("failure", "123", "in_progress", True),
        ("cancelled", "123", "in_progress", True),
        ("failure", "123", "completed", False),
        ("cancelled", "123", "completed", False),
        ("cancelled", "", "in_progress", False),
    ],
)
def test_refresh_cleanup_preserves_finished_validation(
    outcome: str, check_id: str, status: str, finalized: bool
) -> None:
    """Preserve validation results despite stale reads and close interrupted checks."""
    steps = _load_workflow(CHECK_WORKFLOW)["jobs"]["curated-release-notes"]["steps"]
    cleanup = next(
        step for step in steps if step["name"] == "Close an interrupted refresh check"
    )
    condition = cleanup["if"]
    script = """
const input = JSON.parse(process.argv[1]);
const steps = {validate: {outcome: input.outcome, outputs: {refresh_check_id: input.check_id}}};
const always = () => true;
const context = {repo: {owner: 'langchain-ai', repo: 'deepagents'}};
const result = {updates: []};
const github = {rest: {checks: {
  async get() { return {data: {status: input.status}}; },
  async update(update) { result.updates.push(update); },
}}};
const core = {warning(message) { throw new Error(message); }};
process.env.REFRESH_CHECK_ID = input.check_id;
(async () => {
  if (CONDITION) {
    SCRIPT
  }
})().then(() => process.stdout.write(JSON.stringify(result)));
""".replace("CONDITION", condition).replace("SCRIPT", cleanup["with"]["script"])
    result = subprocess.run(
        [
            "node",
            "-e",
            script,
            json.dumps(
                {
                    "outcome": outcome,
                    "check_id": check_id,
                    "status": status,
                }
            ),
        ],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    updates = json.loads(result.stdout)["updates"]
    if finalized:
        assert len(updates) == 1
        assert updates[0]["check_run_id"] == int(check_id)
        assert updates[0]["status"] == "completed"
        assert updates[0]["conclusion"] == "failure"
    else:
        assert updates == []


def test_workflows_reference_helper_scripts_that_exist() -> None:
    """Catch a helper rename that misses a workflow reference.

    Both workflows load their helpers from a `trusted-source` checkout of `main`,
    so a path that does not exist fails at runtime rather than at lint time. The
    check workflow is the worst case: a bad path there breaks a required check.
    """
    referenced = set()
    for workflow in (AUTOMATION_WORKFLOW, CHECK_WORKFLOW):
        for match in re.finditer(
            r"\./trusted-source/(\.github/scripts/\S+?\.js)\b", workflow.read_text()
        ):
            referenced.add(match.group(1))
    assert referenced, "expected the workflows to reference helper scripts"
    missing = sorted(path for path in referenced if not (ROOT / path).is_file())
    assert not missing, f"workflows reference helper scripts that do not exist: {missing}"


def test_release_notes_cover_every_release_please_component() -> None:
    """Keep the curated-notes gate component-agnostic across the whole repo."""
    lockfiles = yaml.safe_load(RELEASE_PLEASE_WORKFLOW.read_text())["jobs"][
        "update-lockfiles"
    ]
    step = next(
        step
        for step in lockfiles["steps"]
        if "release_notes_check.yml" in step.get("run", "")
    )
    # A hardcoded component here would silently skip every other package's release
    # PR, which is exactly the scoping this workflow moved away from. Only the
    # executable lines matter; comments may name a component as an example.
    code = "\n".join(
        line
        for line in step["run"].splitlines()
        if not line.lstrip().startswith("#")
    )
    config = json.loads((ROOT / "release-please-config.json").read_text())
    for component in (
        meta["component"] for meta in config["packages"].values()
    ):
        assert component not in code, (
            f"dispatch filter is scoped to {component}; it must match any component"
        )

    # The helper derives targets from release-please-config.json, so every managed
    # component must resolve to its own changelog and release branch.
    resolved = json.loads(
        subprocess.run(
            [
                "node",
                "-e",
                "const m = require('./.github/scripts/release/release-notes.js');"
                "const out = {};"
                "for (const [k, v] of m.componentRegistry()) out[k] = v;"
                "process.stdout.write(JSON.stringify(out));",
            ],
            cwd=ROOT,
            check=True,
            text=True,
            capture_output=True,
        ).stdout
    )
    expected = {
        meta["component"]: f"{path}/{meta.get('changelog-path', 'CHANGELOG.md')}"
        for path, meta in config["packages"].items()
    }
    assert {k: v["changelogPath"] for k, v in resolved.items()} == expected
    for component, target in resolved.items():
        assert target["releaseBranch"] == (
            f"release-please--branches--main--components--{component}"
        )


def test_mutation_workflow_commands_are_target_only() -> None:
    """Prevent untrusted fork comments from reaching repository mutations."""
    workflow = _load_workflow(AUTOMATION_WORKFLOW)

    triggers = workflow["on"]
    assert set(triggers) == {"pull_request_target", "issue_comment", "workflow_dispatch"}
    assert set(triggers["pull_request_target"]["types"]) == {"ready_for_review"}
    # The re-apply dispatch carries only a PR number and the head the check
    # validated; validateTrigger maps it to `apply` and skips a moved head.
    assert set(triggers["workflow_dispatch"]["inputs"]) == {"pr_number", "head"}
    assert workflow["jobs"]["validate"]["permissions"] == {
        "contents": "read",
        "issues": "write",
        "pull-requests": "read",
    }

    automation = AUTOMATION_WORKFLOW.read_text()
    # Both draft and apply failures must surface on the PR, not only as a red run,
    # so a maintainer who issued the command learns why it did not take effect.
    assert "postDraftFailure" in automation
    assert "postApplyFailure" in automation
    # Untrusted release content is fetched at the validated SHA; it is never
    # checked out into a privileged job or passed to shell Git commands.
    assert "path: release-pr" not in automation
    assert "working-directory: release-pr" not in automation
    assert "git push" not in automation
    assert "createApplyCommit" in automation
    assert "github.rest.actions.createWorkflowDispatch" in automation
    assert "workflow_id: 'release_notes_check.yml'" in automation
    assert "steps.refresh-check.outcome == 'success'" in automation

    # The privileged draft/apply jobs must stay gated on the validate job's
    # should-run output, pinned to the release-bot environment, and read-only for
    # contents. Dropping the gate would let the App-token jobs run without the
    # permission/identity check; widening permissions would be privilege escalation.
    for job_name in ("draft", "apply"):
        job = workflow["jobs"][job_name]
        assert "needs.validate.outputs.should-run == 'true'" in job["if"]
        assert job["environment"] == "release-bot"
        expected_permissions = {"contents": "read"}
        if job_name == "apply":
            expected_permissions["actions"] = "write"
        assert job["permissions"] == expected_permissions
        app_token = next(
            step for step in job["steps"] if step.get("id") == "app-token"
        )
        assert re.fullmatch(
            r"actions/create-github-app-token@[0-9a-f]{40}", app_token["uses"]
        )
        assert app_token["with"] == {
            "client-id": "${{ vars.ORG_MEMBERSHIP_APP_CLIENT_ID }}",
            "private-key": "${{ secrets.ORG_MEMBERSHIP_APP_PRIVATE_KEY }}",
            "permission-contents": "write",
            "permission-issues": "write",
            "permission-pull-requests": "write",
        }
        privileged_steps = [
            step
            for step in job["steps"]
            if step.get("uses", "").startswith("actions/github-script@")
            and "github-token" in step.get("with", {})
        ]
        assert privileged_steps
        assert all(
            step["with"]["github-token"] == "${{ steps.app-token.outputs.token }}"
            for step in privileged_steps
        )
        assert all(
            step["env"]["APP_SLUG"] == "${{ steps.app-token.outputs.app-slug }}"
            for step in privileged_steps
        )
        assert all(
            "appSlug: process.env.APP_SLUG" in step["with"]["script"]
            for step in privileged_steps
        )

        acknowledge = next(
            step for step in job["steps"] if step.get("id") == "acknowledge"
        )
        expected_acknowledge_if = "github.event_name == 'issue_comment'"
        if job_name == "apply":
            # A chained apply after `@release-bot draft` must leave the draft
            # command's reactions alone.
            expected_acknowledge_if += " && needs.validate.outputs.command == 'apply'"
        assert acknowledge["if"] == expected_acknowledge_if
        assert acknowledge["continue-on-error"] is True
        assert acknowledge["with"]["retries"] == 3
        assert "acknowledgeCommand" in acknowledge["with"]["script"]
        assert "core.setOutput('reaction-id', reactionId)" in acknowledge["with"][
            "script"
        ]

        complete = next(
            step
            for step in job["steps"]
            if step.get("name") == "Mark manual command complete"
        )
        terminal_step = "post" if job_name == "draft" else "refresh-check"
        assert "github.event_name == 'issue_comment'" in complete["if"]
        assert "steps.acknowledge.outcome == 'success'" in complete["if"]
        assert f"steps.{terminal_step}.outcome == 'success'" in complete["if"]
        assert complete["continue-on-error"] is True
        assert complete["with"]["retries"] == 3
        assert complete["env"]["REACTION_ID"] == (
            "${{ steps.acknowledge.outputs.reaction-id }}"
        )
        assert "completeCommand" in complete["with"]["script"]

        step_names = [step.get("name") for step in job["steps"]]
        assert step_names.index("Acknowledge manual command") < step_names.index(
            "Draft and post curated notes with bounded head-change retries"
            if job_name == "draft"
            else "Validate override and prepare changelog/body edits"
        )

    # Apply runs automatically after every successful draft, bound to the head
    # the draft was generated against, and still runs for a manual apply (when
    # draft is skipped, which is why the condition needs `!cancelled()`).
    draft_job = workflow["jobs"]["draft"]
    apply_job = workflow["jobs"]["apply"]
    assert draft_job["outputs"]["head"] == "${{ steps.post.outputs.head }}"
    assert apply_job["needs"] == ["validate", "draft"]
    apply_if = apply_job["if"]
    assert apply_if.startswith("!cancelled() &&")
    assert "needs.validate.outputs.command == 'apply'" in apply_if
    assert "needs.validate.outputs.command == 'draft'" in apply_if
    assert "needs.draft.result == 'success'" in apply_if
    assert "needs.draft.outputs.head != ''" in apply_if
    apply_heads = {
        step["env"]["PR_HEAD"]
        for step in apply_job["steps"]
        if "PR_HEAD" in step.get("env", {})
    }
    assert apply_heads == {
        "${{ needs.draft.outputs.head || needs.validate.outputs.head }}"
    }

    # No long-lived bot PAT: repository mutations go through short-lived App tokens.
    # This also covers the old DCODE_RELEASE_BOT_TOKEN name as a substring.
    assert "RELEASE_BOT_TOKEN" not in automation

    draft_step = next(
        step for step in workflow["jobs"]["draft"]["steps"] if step.get("id") == "post"
    )
    # A transient GitHub API failure after the model call must not discard
    # the finished draft, and the failure notice must still reach the PR.
    assert draft_step["with"]["retries"] == 3
    draft_failure_step = next(
        step
        for step in workflow["jobs"]["draft"]["steps"]
        if step.get("name") == "Comment on drafting failure"
    )
    assert draft_failure_step["with"]["retries"] == 3
    script = draft_step["with"]["script"]
    assert "draftWithRetries" in script
    assert "execFileSync(process.execPath," in script
    child_env = script.split("env: {", 1)[1].split("}", 1)[0]
    assert set(re.findall(r"^\s+(\w+):", child_env, re.MULTILINE)) == {
        "MODEL_SPEC",
        "MODEL_API_KEY",
        "INPUT_FILE",
        "OUTPUT_FILE",
    }
    assert "process.env," not in child_env
    selected_key = draft_step["env"]["MODEL_API_KEY"]
    for provider in ("OPENAI", "ANTHROPIC", "GOOGLE"):
        assert f"secrets.{provider}_API_KEY" in selected_key
    assert "component: process.env.RELEASE_COMPONENT" in script
    assert "version: process.env.RELEASE_VERSION" in script
    helper = (ROOT / ".github/scripts/release/draft-release-notes.js").read_text()
    assert "child_process" not in helper
    assert "https://api.openai.com/v1/chat/completions" in helper
    assert "https://api.anthropic.com/v1/messages" in helper
    assert "https://generativelanguage.googleapis.com/" in helper
