---
type: operations guide
title: CI Gates and Labels
description: Operational map of merge CI, trusted GitHub label automation, issue hygiene, Dependabot lock repair, OpenWiki updates, PR title linting, and curated release-note workflows. Explains which checks can block a merge and how privileged automation keeps untrusted pull-request content outside its execution boundary.
tags: [ci, github-actions, labels, release-automation, security]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-02T08:05:04.744Z
sources:
  - id: openwiki-source-c5a41754b1ef69f219c355e7
    resource: repo://.github/scripts/checks/check_project_readmes.py
  - id: openwiki-source-f59dcf85e4ad8ca3f9f6d5de
    resource: repo://.github/scripts/checks/curated_apply_only.py
  - id: openwiki-source-b973af1e6113297d92b743dc
    resource: repo://.github/scripts/checks/readme-gate.js
  - id: openwiki-source-8dfd37cb54fafdc323a98ea2
    resource: repo://.github/scripts/labeling/pr-labeler.js
  - id: openwiki-source-6ac03f1bfd66c4bc4a761a5c
    resource: repo://.github/scripts/labeling/sync-topic-labels.js
  - id: openwiki-source-ea29da8749b893917f11666d
    resource: repo://.github/scripts/release/release-notes.js
  - id: openwiki-source-164e2da859b5277df81c7d94
    resource: repo://.github/workflows/ci.yml
  - id: openwiki-source-f3b5c907f623eb11b8b049da
    resource: repo://.github/workflows/close_unchecked_issues.yml
  - id: openwiki-source-2566800319fce75c93e6bce5
    resource: repo://.github/workflows/dependabot_lockfile_fix.yml
  - id: openwiki-source-6d4b4e707b8d60b6ccfa3425
    resource: repo://.github/workflows/openwiki-update.yml
  - id: openwiki-source-fa7f93c575430256a6892cd7
    resource: repo://.github/workflows/pr_labeler_backfill.yml
  - id: openwiki-source-f8781d847f6481a966a44a68
    resource: repo://.github/workflows/pr_labeler.yml
  - id: openwiki-source-12805fbf767dc2a3e238645e
    resource: repo://.github/workflows/pr_lint.yml
  - id: openwiki-source-984d7e4d8a06d5ecb1ea32ec
    resource: repo://.github/workflows/project_readme_check.yml
  - id: openwiki-source-4541a26c837a99dc39a0ee0c
    resource: repo://.github/workflows/release_notes.yml
  - id: openwiki-source-88c8fb547983f8768347b62e
    resource: repo://.github/workflows/sync_topic_labels.yml
  - id: openwiki-source-3a843dc585a92a6da16415af
    resource: repo://.github/workflows/tag-external-issues.yml
generated: { by: "openwiki/0.4.2", at: "2026-12-02T08:05:04.744Z" }
---

# CI Gates and Labels

This page separates three different control-plane roles:

- **Merge gates** report checks that branch protection may require, including `✅ CI Success` and any separately required workflow check.
- **Governance and advisory automation** classifies work, keeps taxonomy data current, posts warnings, or closes malformed issues. It does not itself authorize a merge.
- **Labels** are routing, classification, or explicit acknowledgement data. A label is not an identity, permission grant, or substitute for branch protection, environment protection, reviewer approval, or a GitHub App's credentials.

See [Development](development.md), [Security](security.md), [GitHub Actions](../integrations/github-action.md), and the [testing guide](../testing/testing-guide.md).

## Merge-facing CI

`ci.yml` runs for pull requests, merge groups, and pushes to `main`. It aggregates lockfile validation, text hygiene where applicable, path-selected package lint/test jobs, and helper-script validation in `✅ CI Success`. The aggregate job uses an explicit expected-job contract rather than treating every visible green or skipped status as success.

```mermaid
flowchart TD
    Event["PR merge group or main push"] --> Changes["Determine selected work"]
    Event --> Locks["Validate lockfiles"]
    Event --> Hygiene["Run text hygiene when applicable"]
    Changes --> PackageJobs["Run selected package jobs"]
    Changes --> Options["Validate release helpers when selected"]
    Locks --> Gate["Validate expected results"]
    Hygiene --> Gate
    PackageJobs --> Gate
    Options --> Gate
    Gate --> Status["CI Success check"]
    Status --> Protection["Branch protection policy"]
```

*`ci_success` emits the aggregate status; repository branch-protection configuration, not the workflow alone, decides whether that status is required to merge.*

`ci_success` runs with `always()` and fails closed when its change-selection contract is invalid, a required result is missing, a result is unknown, or a required job was skipped. Lockfile failure always blocks. Text hygiene may be skipped only on a push, and release-helper validation may be skipped for an unchanged PR input set. The only failure waiver is deliberately narrow: a PR that does not modify `libs/talon/**` may pass despite failed `lint-talon` or `test-talon`; a sticky advisory preserves the failure and calls for a separate Talon fix. Merge-group evaluation remains strict. A cancelled push job is tolerated only after a GitHub API lookup establishes that the branch has advanced beyond the run SHA.

A release-bot changelog-only curated-notes apply is another narrow CI path. It does not claim skipped package jobs passed: after trusted detection finds one conclusive parent `✅ CI Success` result, the apply head inherits success only from a successful parent and remains failed for a failed parent. Its diagnostic is read-only and cannot change that verdict. To refresh the decision after repairing a parent, rerun the parent as needed, wait for its aggregate check, then rerun **all** jobs on the apply head.

### README acknowledgement is a separate check

`📄 Project README check` is intentionally outside `✅ CI Success`. It reacts to PR title and label changes as well as code updates, allowing a `docs:` title or `ci:ack-readme` acknowledgement to be evaluated without restarting aggregate CI. It blocks merging only if branch protection independently requires this status.

The check protects the root and distributed-package landing-page READMEs. Its detector recognizes only a valid lowercase Conventional Commit `docs` type, includes a rename's previous path, and derives its package coverage from manifests in tests. Enforcement paginates changed files and live labels, fails closed on malformed or incomplete ordinary responses and label-lookup failures, and treats GitHub's 3,000-file limit as an acknowledgement-required unknown. A same-repository PR gets a sticky comment; a fork falls back to the job summary because its token can be read-only. The detector is loaded from the base branch with credentials disabled, but this remains a `pull_request` workflow: review and branch protection still protect changes to its policy.

## Trusted labeling and issue triage

### PR labeler

`🏷️ PR Labeler` uses `pull_request_target` for open, synchronize, reopen, and edit events. That event has repository-context privileges, so the job checks out the **base branch only** before requiring `.github/scripts/labeling/pr-labeler.js`; it must never check out or execute PR-head code in this job. It has an environment named `labeling`, read-only contents access, and narrowly scoped PR/issue write permissions. The GitHub App token used for private organization membership is created only for an `opened` event; a missing token fails classification rather than silently guessing.

```mermaid
flowchart TD
    Event["PR target event"] --> Base["Check out trusted base branch"]
    Base --> Rename["Canonicalize non-release title scopes"]
    Rename --> Facts["Read PR title files labels and branch"]
    Facts --> Classify["Apply config-driven labels"]
    Event --> Opened{"Opened event"}
    Opened -->|"yes"| Membership["GitHub App checks org membership"]
    Membership --> Contributor["Apply internal external and tier labels"]
    Opened -->|"no"| Classify
    Contributor --> Classify
```

*Privileged behavior runs from the trusted base checkout; PR metadata and changed-file API results are data inputs, not executable checkout content.*

The shared configuration owns label colors/descriptions, size thresholds, file/branch/topic rules, Conventional-Commit type and scope mappings, aliases, and the external-contributor threshold. The labeler calculates size excluding configured docs paths and lockfiles, adds file, branch, title, package/integration, and topic labels, and removes stale size or title-derived labels. It creates missing managed labels before batch application to avoid a missing label rejecting all additions. Alias normalization occurs before title labeling, but release titles are deliberately not rewritten.

On opening a PR, membership is checked through the App so private organization membership can be resolved. Active members are internal; a 404 is external; bots are treated as internal; other API failures fail the step. External PR authors can receive contributor-tier labels based on merged-PR history. The App token is used when applying `org:external` because events created with the default `GITHUB_TOKEN` do not trigger downstream workflows. The per-PR concurrency scheme retains an `opened` run while cancelling superseded updates, avoiding a race that loses initial contributor classification.

`🏷️ PR Labeler Backfill` is a manual migration tool for open PRs. Its positive `max_items` bound limits attempts; it caches contributor results, records per-item failures, and fails the run if any item could not be processed. When contributor tier data is unknown, it leaves tier labels untouched rather than removing a possibly correct label.

`Tag External Issues` applies the same membership and tier logic to newly opened issues, with a bounded manual backfill for open non-PR issues. It does not label PRs, preventing concurrent PR label mutation with the unified labeler.

### Unchecked issues and topic manifest

`Close Unchecked Issues` runs on newly opened issues. It closes external programmatic-looking submissions that lack both an issue type and supported form label, unless the timeline identifies a transferred issue; it also closes external issues with no template checkboxes. Internal users are exempt from the remaining checklist and Area-section rules. For external users, no checked box, an incomplete Submission checklist, or a missing/unselected Area closes the issue as `not_planned` after a comment explaining how to resubmit. Membership-lookup failure is handled carefully: the first programmatic-submission rule is skipped, while remaining rules continue if their membership lookup cannot establish an internal exemption. This is governance hygiene, not an authorization decision.

`Sync topic label manifest` runs daily at 08:17 UTC or manually. It reads repository `topic:*` labels, merges them with `.github/topic-labels.json`, sorts the result, and opens or refreshes one `automation/sync-topic-labels` PR. Existing manifest choices are retained even if a repository label is absent; retirement requires an explicit manifest edit. If no topic labels are returned, the helper refuses to overwrite the manifest. A manual `classifier_issue` invocation instead performs a read-only classifier dry run and uploads validated score data as an artifact.

## Other privileged maintenance paths

### Dependabot lockfile repair

`🤖 Dependabot Lockfile Fix` is a `pull_request_target` workflow with a write-capable path, guarded specifically for same-repository `dependabot[bot]` PRs on `dependabot/uv/` branches. It first checks out the event base SHA as `trusted-source`, then checks out the exact PR head without persisted credentials for preflight and lock regeneration. It accepts only `pyproject.toml` and `uv.lock` changes directly inside uv directories parsed from trusted `.github/dependabot.yml`; empty parses or empty changed-file sets fail closed.

The workflow disables the uv cache in this trusted-context job and runs `uv lock` before it mints a contents-write App token. Thus dependency resolution and any attacker-influenced build behavior cannot access push credentials. It copies only regenerated lockfiles into a separately checked-out, SHA-verified PR head, commits only staged lockfiles, then mints the App token only when a change exists and pushes to the known head ref. The actor guard prevents the App's resulting synchronize event from looping. Do not broaden this guard to arbitrary Dependabot branches or permit PR-head checkout with credentials.

### OpenWiki updates

`OpenWiki Update` runs on demand and daily at 08:00 UTC in the `openwiki` environment. It checks out without persisted credentials, installs the pinned OpenWiki CLI, and runs `openwiki code --update --print`. Before committing, it restores its own workflow file and stages only `openwiki` and `AGENTS.md`; it runs hygiene over those staged files. The write-capable App token is created only after generation.

The workflow force-updates the repository-owned `openwiki/update` branch, creates or refreshes one PR, and closes a now-obsolete update PR when there is no diff. It then polls the PR and verifies its number, `main` base, repository-owned expected head, exact generated SHA, open state, and lack of conflicts before requesting a SHA-pinned squash merge. A 405 merge response is treated as unmet merge requirements and retried for up to 20 minutes; other failures stop the run. The automated merge is still subject to repository merge policy.

### PR title lint and release-note curation

`🏷️ PR Title Lint` runs in the ordinary `pull_request` context. It rejects surrounding whitespace and empty scope parentheses, then applies the configured Conventional Commit type/scope policy. `ci:skip-title-lint` is an explicit lint bypass label, not an authorization mechanism. A serialized companion job reads live labels and maintains a sticky warning describing the release-please consequence; inability to comment, including on forks, falls back to the job summary rather than changing the lint decision.

`📝 Curate release notes` has a deliberately split trust model. It receives release-PR readiness events through `pull_request_target` and maintainer comments through `issue_comment`, but checks out trusted `main` automation into `trusted-source`; release PR contents are fetched as untrusted API data and are never checked out or executed. Only recognized same-repository, open `main` release-please branches whose component exists in the release configuration and agrees with `release(<component>): <version>` are eligible. Manual `@release-bot` commands require an insider event filter and a verified collaborator permission of `admin`, `maintain`, or `write` before privileged drafting or applying.

Drafting uses a fixed model process with only the selected model-provider key and no filesystem, shell, or network tools exposed through the model interface. The App token is limited to the steps that write comments, PR body, or release branch. Apply validates bot-authored, strict metadata and freshness, prepares the changelog/body state, and advances the release branch through a non-force Git Data API update. Since that App update does not emit the usual PR event, the workflow explicitly dispatches `release_notes_check.yml` from `main` so the applied head receives its required validation. Failures are surfaced on the PR, while reaction updates are best effort.

## Operating and testing changes

When changing label taxonomy, update `pr-labeler-config.json` and the shared helper rather than adding divergent workflow-local rules. Changes to a privileged `pull_request_target` workflow require a threat-model review: identify the event-controlled data, ensure executable automation comes from a trusted base checkout, keep credentials out of untrusted-code execution, and narrow any mutation token to the mutation it performs.

Useful focused tests include:

```bash
node --test .github/scripts/tests/labeling/pr-labeler.test.js
node --test .github/scripts/tests/labeling/sync-topic-labels.test.js
node --test .github/scripts/tests/release/release-notes.test.js
python -m pytest .github/scripts/tests/workflows/test_ci_workflow.py
python -m pytest .github/scripts/tests/checks/test_check_project_readmes.py
node --test .github/scripts/tests/checks/readme-gate.test.js
```

The CI validator tests cover missing, skipped, failed, cancelled, and invalid aggregate results; labeler tests protect aliases and config/workflow integration; topic tests protect non-destructive manifest sync; release-note tests cover release identity, strict metadata, stale drafts, and apply behavior. Run the relevant workflow tests whenever YAML guards, permissions, event triggers, or trusted checkout boundaries change.
