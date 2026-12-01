---
type: operations guide
title: Development and Release Operations
description: Package-local development, lockfile maintenance, release-please orchestration, and safe PyPI publication for independently versioned libraries. Explains release deferral, CI-evidence reuse, curation, and outcome observability.
tags: [development, uv, python, dependencies, lockfiles, releases]
sources:
  - id: openwiki-source-c902cb95854c98734bef1bde
    resource: repo://.github/release-please/history.mjs
  - id: openwiki-source-af240e595c2f1524872d109d
    resource: repo://.github/release-please/README.md
  - id: openwiki-source-a8eeaaca51cd690abd309b97
    resource: repo://.github/release-please/run.mjs
  - id: openwiki-source-9a1c436646ef8c4f6dde787a
    resource: repo://.github/RELEASING.md
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-3943bedb80b27cdf64ea8bff
    resource: repo://.github/scripts/release/build_release_notes.py
  - id: openwiki-source-7060a29bc39190bc11ecabf1
    resource: repo://.github/scripts/release/list_pending_releases.sh
  - id: openwiki-source-5fdb57d5e23f031070bd660c
    resource: repo://.github/scripts/release/reject_empty_commit.sh
  - id: openwiki-source-a5116e7a92fd114b50b38c00
    resource: repo://.github/scripts/release/release_pr_test_evidence.py
  - id: openwiki-source-ea29da8749b893917f11666d
    resource: repo://.github/scripts/release/release-notes.js
  - id: openwiki-source-86d8c13f5b625f095cd4c496
    resource: repo://.github/scripts/release/update_changelog_dependencies.py
  - id: openwiki-source-e0d5bd90fac633227fff1f23
    resource: repo://.github/scripts/tests/release/release-notes.test.js
  - id: openwiki-source-5f1576ab75e9b69811ec2f36
    resource: repo://.github/scripts/tests/release/release-please-history.test.mjs
  - id: openwiki-source-1496fd17117e4ab18f9b8ca7
    resource: repo://.github/scripts/tests/release/test_release_notes.py
  - id: openwiki-source-6e115e2c0860618907327d75
    resource: repo://.github/scripts/tests/release/test_release_please_workflow.py
  - id: openwiki-source-79c2270e5e8602cce058b8ee
    resource: repo://.github/scripts/tests/release/test_release_pr_test_evidence.py
  - id: openwiki-source-3270229f7fa076f807056204
    resource: repo://.github/workflows/release_comment_update.yml
  - id: openwiki-source-4541a26c837a99dc39a0ee0c
    resource: repo://.github/workflows/release_notes.yml
  - id: openwiki-source-46fa34397e41ebf7491c7359
    resource: repo://.github/workflows/release-please.yml
  - id: openwiki-source-4d1d392666be6dfdd7a91a2e
    resource: repo://.github/workflows/release.yml
  - id: openwiki-source-5e59f90a38f5bdf9ed76984b
    resource: repo://.release-please-manifest.json
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-482fa4ca84f42b04ba025fc1
    resource: repo://release-please-config.json
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
---

# Development and Release Operations

This repository is a monorepo of independently versioned packages under `libs/`, not a root Python project. Work in the package that owns the change: its `pyproject.toml` is the published compatibility contract and its `Makefile` is the supported task interface. See [Quickstart](../quickstart.md) for setup and the [Testing Guide](../testing/testing-guide.md) for package tests.

## Package-local development

Use `uv` for interpreters, environments, and dependencies, and `make` for the normal task interface. `uv` provisions the interpreter required by each package; do not impose a repository-wide Python version.

```bash
uv tool install pre-commit
pre-commit install --install-hooks

cd libs/code
uv sync --all-groups
make test
make lint
```

Run `make help` in the owning package before assuming a target exists. `libs/code/Makefile`, for example, supplies unit and integration test targets, formatting, lint/type checks, coverage, and `make check`, which also checks extras, version agreement, lock freshness, and the SDK pin. From `libs/`, `make lint`, `make lock`, `make lock-check`, and `make lock-bump DEP=<pkg>` fan out across packages.

| Layer | Meaning | Operational rule |
| --- | --- | --- |
| `[project]` dependencies and `requires-python` | Metadata received by wheel users | Treat as the public compatibility contract. |
| `[tool.uv.sources]` | Editable sibling-checkout wiring | A local success does not prove the published dependency graph. |
| `uv.lock` | Generated development and CI resolution | Regenerate with `uv`; never hand-edit. |
| `release-please-config.json` | Package ownership, changelogs, path exclusions, PR behavior, and tags | Change alongside release integration wiring. |
| `.release-please-manifest.json` | Last-released version baseline at each managed path | Let release-please update normal releases. |

`deepagents-code` currently publishes `deepagents==0.7.43`, but maps `deepagents` to editable `../deepagents` in its workspace. Therefore local Code testing can use sibling source rather than the distribution users install. Update the exact SDK pin when a Code change first needs newer SDK behavior; release prechecks reject a Code pin behind the workspace SDK unless the exceptional bypass is selected.

## Lockfile maintenance

A package-manifest change can invalidate its own lockfile and every transitive consumer that has it as a local `uv` source. Refresh that reverse-consumer closure, then verify the directly touched package paths:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
python .github/scripts/checks/check_lockfiles_pre_commit.py libs/code/pyproject.toml
```

```mermaid
flowchart TD
    Change["Changed package manifest"] --> Owner["Select owning package"]
    Owner --> Sources["Read local uv source paths"]
    Sources --> Consumers["Add local-source consumers"]
    Consumers --> Closure["Repeat to fixed point"]
    Closure --> Resolve["Run uv lock with package policy"]
    Resolve --> Commit["Commit generated uv.lock files"]
```

*Refreshing includes the changed owner and every transitive local-source consumer.*

The refresher fails if resolution fails. The checker deliberately checks only packages directly touched by supplied paths; with no paths, it checks every discovered package. ACP, Code, Evals, and Talon resolve with Python 3.14; other discovered packages use Python 3.12.

When release-please creates or updates a release PR, the release-branch job regenerates every tracked `uv.lock`, updates the dependency changelog subsection, and commits any changes. A rejected branch push is recovered by fetching the new tip, regenerating again, and retrying up to three times. The dependency-note helper warns rather than blocking lockfile maintenance if it cannot generate notes.

## Release-please ownership and release flow

The registry manages nine components. Current manifest baselines are Deep Agents `0.7.43`, ACP `0.1.0`, Code `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. It makes separate draft PRs, labels them pending, and does not create GitHub releases itself; `release.yml` publishes after a release PR merges. Tests and `uv.lock` are excluded from a component's release-relevant paths.

A bump-worthy PR touching relevant files in multiple components is blocked unless explicitly acknowledged with `ci:allow-lockfile-release`. The acknowledgement permits the intentional fan-out; it does not suppress releases.

```mermaid
flowchart TD
    Push["Push to main"] --> Empty["Reject empty commit"]
    Empty --> Detect["Detect merged release PR"]
    Detect --> Release{"Release commit"}
    Release -->|yes| Dispatch["Dispatch package release.yml"]
    Release -->|no| Guard["Read pending publish state"]
    Guard --> Pending{"Pending or failed publish"}
    Pending -->|pending| Defer["Skip maintenance"]
    Pending -->|failed ordinary push| Block["Fail for operator action"]
    Pending -->|safe| Runner["Run serialized release-please"]
    Dispatch --> Publish["Build test publish tag"]
    Publish --> Refresh["Dispatch maintenance refresh"]
    Refresh --> Guard
    Runner --> PRs["Update release PRs"]
    PRs --> Locks["Refresh locks and dispatch notes check"]
```

*Release commits dispatch publishing independently; release-PR maintenance is serialized and resumes through a post-publish refresh.*

### Dispatch, empty commits, and pending-publish guard

The push-triggered workflow has two independent paths. `detect-release-commit` rejects empty commits before identifying a merged release PR and enables package-specific `release.yml` dispatches. A push whose subject starts `release(` skips the maintenance job, so it does not occupy the maintenance concurrency queue. A `workflow_dispatch` run is maintenance-only, must run on `main`, and never re-detects or re-dispatches its current HEAD as a release.

Both paths run `reject_empty_commit.sh`. The normal guard rejects commits without changed paths because release-please would otherwise scope them to every package. It also rejects octopus merges. The narrow exception is an empty two-parent `hotfix(repo):` merge only when every commit from its second-parent history changes files; this supports history repair without admitting an unscopable commit.

Maintenance is serialized inside the `release-please` job, after the empty-commit check and before any write. It reads merged PRs with pending labels repo-wide, directly re-reads labels to avoid search-index lag, and supplements the search with recently merged release commits. If publishing is in flight, it succeeds with `skip=true` instead of waiting: recomputing before the version's tag exists can create invalid bootstrap proposals. When tagging completes, `release.yml` flips the label and dispatches a `main` maintenance refresh.

GitHub state that remains unreadable after bounded retries fails closed. A matching failed release workflow fails an ordinary push loudly; hotfix pushes and post-publish refreshes defer with notices because the failed release already supplies the actionable signal. Downstream labeling, lockfile refresh, and notes-check dispatch require a successful, nonempty `prs` output, so a deferred run cannot mutate release branches.

### Local patched runner

The workflow uses a pinned local pnpm installation rather than the prebuilt release-please action. A frozen, script-free install applies the versioned patch and fails if it no longer applies. Before GitHub calls, the runner verifies its patch behavior, including individual-file exclusions and `==` tag parsing. It also replaces the GraphQL history walk with full-history blobless-clone `git log`, avoiding the 500-commit cap while reconstructing squash/merge PR data and rename paths for path attribution.

Run its dry-run mode from a full-history clone when upgrading the patched dependency; candidate release PRs should match the open release PRs:

```bash
pnpm install --dir .github/release-please --frozen-lockfile --ignore-scripts
GITHUB_TOKEN="$(gh auth token)" GITHUB_REPOSITORY=langchain-ai/deepagents DRY_RUN=true \
  node .github/release-please/run.mjs
```

## Curation and publication checks

Release PR updates fan out lockfile work by returned PR branch. After lockfile work has finished—or failed visibly—the workflow dispatches the curated-notes check for each validated release PR so the required check is evaluated at the actual current PR head.

Curated notes derive the package target from a trusted internal release branch and matching release title, execute automation from `main`, and require write-level maintainer permission for `@release-bot` commands. Release-branch text is untrusted drafting input: the model does not receive the generated `### Dependencies` section, and application restores it verbatim. Applying fails rather than writing if validated draft state, generated entries, headings, dependencies, bot metadata, branch/head, or concurrent PR state changed.

`release.yml` is dispatch-only. For normal releases it requires an explicit 40-character commit reachable from `main` and verifies that the package manifest at that exact SHA declares the requested version. It builds a detached checkout of that tree, records artifact checksums, verifies downloaded artifacts before TestPyPI and PyPI uploads, then creates `<package>==<version>` and the GitHub release. Build and publishing credentials are deliberately separated into different jobs.

### Reusing release-PR CI evidence

Pre-release checks always install and import the built wheel, but may skip repeating the unit suite. Unless `full-unit-tests` or the ripgrep bypass is selected, `release_pr_test_evidence.py` permits reuse only when all evidence is positive:

1. the release SHA is the squash merge of exactly the matching `release(<package>): <version>` PR;
2. a PR commit has successful Ubuntu CI legs for this package and Python version, including every shard;
3. main had not advanced after that PR commit, and the release differs only in that package's `CHANGELOG.md` (a curated-notes commit may be skipped); and
4. tracked files under the import package match the built wheel byte-for-byte, apart from known generated wheel files.

Missing, failed, ambiguous, or unreadable evidence produces `reuse=false` and runs the full unit suite; the evidence script itself does not fail the release. A wheel omission or content mismatch also forces full tests. The reuse result does not bypass wheel import checks. The ripgrep bypass similarly forces the full path: if ripgrep installation fails under that explicit exception, the release summary records that real-binary grep coverage did not run.

## Publication observability and recovery

After release dispatch, `trigger-releases` attempts every detected package independently, aggregates dispatch failures, correlates created runs by their package/version title, and posts links to available runs on the merged release PR. A separate outcome workflow handles only push-triggered release-please runs (or an explicit backfill): it waits for the corresponding `release.yml` runs to conclude, then posts an idempotent PR comment showing each publish success, cancellation, or failure. This keeps maintenance-refresh runs from producing duplicate outcome comments.

Release-body generation is intentionally fail-open: publishing and tagging continue with an empty GitHub release body if note construction fails. Rebuild the body against the exact release SHA and apply it with `gh release edit --notes-file`.

Once a version reaches PyPI, never move or recreate its tag. If publishing failed before PyPI, fix the issue while retaining the version, then manually dispatch with the exact hotfix SHA. If the version was published, ship a new version for code defects.

## Focused validation

For package metadata work, run the package tests, refresh the reverse-consumer lock closure, and run the all-package lock check. For release-control changes, the focused workflow and evidence tests protect the failure boundaries:

```bash
# Local history adapter
node --test .github/scripts/tests/release/release-please-history.test.mjs

# Workflow wiring, curated-note checks, and release-PR CI evidence
uv run --no-project --with "pyyaml" pytest \
  .github/scripts/tests/release/test_release_please_workflow.py \
  .github/scripts/tests/release/test_release_notes.py \
  .github/scripts/tests/release/test_release_pr_test_evidence.py
```

The history test exercises squash and merge PR reconstruction, rename attribution, override bodies, bounded iteration, and tag de-duplication. The workflow tests assert independent dispatch and maintenance, empty-commit blocking, maintenance-only dispatches, bounded fail-closed pending-state reads, post-tag refresh wiring, and nonempty-PR gates. The curated-notes shim runs its native Node tests and checks that every configured component resolves to a release branch and changelog, while its workflow checks keep untrusted PR content out of privileged checkouts. The evidence tests cover sharded CI completeness, changelog-only reuse, code-difference fallback, and byte-level wheel/source comparison.
