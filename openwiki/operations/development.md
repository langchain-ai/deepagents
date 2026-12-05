---
type: operations guide
title: Development and Release Operations
description: Package-local development, lockfile maintenance, release-please orchestration, and safe PyPI publication for independently versioned libraries. Explains release deferral, CI-evidence reuse, curation, and outcome observability.
tags: [development, uv, python, dependencies, lockfiles, releases]
sources:
  - id: openwiki-source-9a1c436646ef8c4f6dde787a
    resource: repo://.github/RELEASING.md
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-a5116e7a92fd114b50b38c00
    resource: repo://.github/scripts/release/release_pr_test_evidence.py
  - id: openwiki-source-6e115e2c0860618907327d75
    resource: repo://.github/scripts/tests/release/test_release_please_workflow.py
  - id: openwiki-source-79c2270e5e8602cce058b8ee
    resource: repo://.github/scripts/tests/release/test_release_pr_test_evidence.py
  - id: openwiki-source-0e2f8f3ef1c6d8452a906e09
    resource: repo://.github/workflows/bump_code_sdk_pin.yml
  - id: openwiki-source-5af7609ca93599ec16a4b398
    resource: repo://.github/workflows/bump_genai_prices.yml
  - id: openwiki-source-bc54cf7ca3addab1b243d7a6
    resource: repo://.github/workflows/raise_langchain_minimums.yml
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
generated: { by: "openwiki/0.4.2", at: "2026-12-02T08:05:04.744Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-12-02T08:05:04.744Z
---

# Development and Release Operations

This repository is a monorepo of independently versioned packages under `libs/`, not a root Python project. Work in the package that owns the change: its `pyproject.toml` is the published compatibility contract and its `Makefile` is the supported task interface. See [Quickstart](../quickstart.md) for setup and the [Testing Guide](../testing/testing-guide.md) for package tests.

## Package-local development and dependency contracts

Use `uv` for interpreters, environments, and dependencies, and `make` for the normal task interface. `uv` provisions the interpreter required by each package; do not impose a repository-wide Python version.

```bash
uv tool install pre-commit
pre-commit install --install-hooks

cd libs/code
uv sync --all-groups
make test
make lint
```

Run `make help` in the owning package before assuming a target exists. From `libs/`, `make lint`, `make lock`, `make lock-check`, and `make lock-bump DEP=<pkg>` fan out across packages.

| Layer | Meaning | Operational rule |
| --- | --- | --- |
| `[project]` dependencies and `requires-python` | Metadata received by wheel users | Treat as the public compatibility contract. |
| `[tool.uv.sources]` | Editable sibling-checkout wiring | A local success does not prove the published dependency graph. |
| `uv.lock` | Generated development and CI resolution | Regenerate with `uv`; never hand-edit. |
| `release-please-config.json` | Package ownership, changelogs, exclusions, PR behavior, and tags | Change alongside release integration wiring. |
| `.release-please-manifest.json` | Last-released version baseline at each managed path | Let release-please update normal releases. |

`deepagents-code` publishes an exact `deepagents==0.7.44` dependency, while its workspace maps `deepagents` to editable `../deepagents`. Thus local Code tests can use sibling source rather than the SDK distribution that PyPI users receive. The exact pin must be updated when Code needs newer SDK behavior; release prechecks reject a Code pin behind the workspace SDK unless the dangerous bypass is deliberately selected.

## Lockfile closure

A manifest edit invalidates its own resolution and can invalidate every package which consumes it through a local `uv` source. Refresh the reverse-consumer closure, then check the package paths you changed:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
python .github/scripts/checks/check_lockfiles_pre_commit.py libs/code/pyproject.toml
```

```mermaid
flowchart TD
    Change["Manifest or dependency floor change"] --> Owner["Select changed package"]
    Owner --> Sources["Read local uv source paths"]
    Sources --> Consumers["Add reverse local consumers"]
    Consumers --> Closure["Repeat to fixed point"]
    Closure --> Resolve["Run uv lock with package policy"]
    Resolve --> Locks["Commit every affected uv.lock"]
    Locks --> Check["Check touched package locks"]
```

*The closure contains the changed manifest owner and all transitive local-source consumers; a lockfile is part of the same change, not an optional follow-up.*

The refresh helper calculates that closure and runs `uv lock` with each package's resolver Python version, failing if resolution fails. The checker only checks packages directly touched by supplied paths; without paths, it checks every discovered package. ACP, Code, Evals, and Talon use Python 3.14; other discovered packages use Python 3.12.

When release-please creates or updates a release PR, the release-branch job regenerates every tracked `uv.lock`, updates the dependency changelog subsection, and commits changes. On a rejected push it fetches the new tip, regenerates, and retries up to three times. Dependency-note generation warns and leaves the changelog alone on error, so it cannot block lockfile maintenance.

### Automated dependency maintenance

The scheduled `bump_genai_prices.yml` updates the `genai-prices` lock pin in Code to the newest version permitted by its existing range, raises the manifest floor to that resolved version, and then refreshes the lock closure. This keeps the installed catalog reader current as upstream pricing data evolves. It also detects a newer stable non-yanked PyPI release outside the manifest ceiling so an incompatible cap becomes visible instead of producing endless no-op runs.

`raise_langchain_minimums.yml` runs daily for release packages (or can target a package and dependency CSV). It raises compatible stable PyPI lower bounds for `langchain*`, `langgraph*`, `langsmith*`, and `deepagents*` requirements while preserving upper bounds, extras, and markers; exact `==` pins are intentionally excluded. It regenerates the edited packages' locks and their reverse local-source consumers, unless the explicit `skip_dependent_locks` option is used, which intentionally leaves those consumers stale.

These workflows use `chore(deps):` PRs deliberately. A dependency floor or pin is compatibility and resolution maintenance, not a user-facing feature or fix; making it release-bump-worthy would create a release on its own—and an all-package floor run could fan out release PRs across components. Release-please ignores `uv.lock`, so the manifests and locks must travel together to preserve manifest-and-lock closure, while the updated floor is documented later in the next package release's generated `### Dependencies` changelog section. The workflows create or refresh idempotent bot-owned PRs with an App token so normal `pull_request` checks run, and surface unattended failures through tracking issues.

## Release ownership and lifecycle

The release-please registry is the source for the nine managed components and their changelog targets. Current manifest baselines are Deep Agents `0.7.44`, ACP `0.1.0`, Code `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. It prepares draft release PRs; `release.yml` publishes only after a release PR merges. Tests and `uv.lock` are excluded from component release-relevant paths.

A bump-worthy PR touching relevant files in multiple components is blocked unless explicitly acknowledged with `ci:allow-lockfile-release`. The acknowledgement permits an intentional fan-out; it does not suppress releases.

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
    Pending -->|safe| Runner["Run serialized release please"]
    Dispatch --> Publish["Build test publish and tag"]
    Publish --> Refresh["Dispatch maintenance refresh"]
    Publish --> Pin["Published SDK triggers Code pin chore PR"]
    Refresh --> Guard
    Runner --> PRs["Update release PRs"]
    PRs --> Locks["Refresh locks and dispatch notes check"]
```

*Release commits publish independently; maintenance resumes after tagging, while a successful Deep Agents publication separately triggers the Code SDK-pin workflow.*

### Dispatch, maintenance, and the patched runner

Release processing rejects empty commits before release detection and maintenance, dispatches publishing for detected release commits independently of serialized release-PR maintenance, and defers maintenance to a post-publish refresh while any repo-wide pending publish remains. A `workflow_dispatch` release-please run is maintenance-only on `main`, so it never re-dispatches its current HEAD as a release. The pending-publish guard fails closed after bounded GitHub read failures; a completed failed package release blocks ordinary pushes but defers hotfix and post-publish refresh maintenance with operator notices.

The workflow uses a pinned local pnpm release-please runner rather than the prebuilt action. Installation fails if its patch no longer applies, and the runner verifies the file-exclusion and `==` tag-parsing patches before GitHub calls. Its full-history blobless-clone `git log` adapter replaces the GraphQL history walk and 500-commit cap, reconstructing squash and merge PR metadata, override bodies, and both rename paths for path attribution.

```bash
pnpm install --dir .github/release-please --frozen-lockfile --ignore-scripts
GITHUB_TOKEN="$(gh auth token)" GITHUB_REPOSITORY=langchain-ai/deepagents DRY_RUN=true \
  node .github/release-please/run.mjs
```

## Curation and publication

Release PR updates fan out lockfile work by returned branch. Curated notes derive the target from a trusted internal release branch and matching title, run automation from `main`, and require write-level maintainer permission for `@release-bot` commands. Release-branch text is untrusted drafting input: the generated `### Dependencies` section is withheld from the model and restored verbatim. Applying notes fails rather than writing if trusted draft state, generated entries, headings, dependencies, bot metadata, branch/head, or concurrent PR state changed.

`release.yml` is dispatch-only. A normal release validates an explicit 40-character SHA reachable from `main` and that its manifest declares the requested version, builds that detached tree, verifies downloaded artifact checksums, publishes through TestPyPI and PyPI, then creates `<package>==<version>` and the GitHub release. Build and publication credentials are separate. A release-notes failure is fail-open: publishing and tagging continue with an empty body, recoverable by rebuilding notes for the exact SHA and using `gh release edit --notes-file`.

Pre-release checks always install and import the built wheel, but may reuse release-PR unit-test evidence only for a matching squash-merged release PR with complete package/Python CI legs, an unchanged main base, changelog-only release differences, and byte-identical import-package wheel contents. Missing or ambiguous evidence falls back to the full unit suite without failing evidence collection.

### Post-publish Code SDK pin

Only a successful `deepagents` publication triggers `bump_code_sdk_pin.yml`. It runs **after PyPI publication**, not when the version commit first reaches `main`, because the resulting Code PR changes its published exact requirement to `deepagents==X.Y.Z`; CI must be able to resolve that version from PyPI. The workflow compares the workspace SDK version and Code pin, preserves an intentional pin ahead of the workspace version, edits the one exact pin when it is behind, and regenerates `libs/code/uv.lock`.

The post-publish dispatch is convenience rather than a release prerequisite: the SDK is already published and tagged, it is allowed to fail without failing that release, and maintainers can dispatch the pin workflow manually. It maintains one marked open PR rather than duplicating it, preserves review history when updating it, and opens `chore(deps):` rather than a bump-worthy PR so the next feature or fix release carries the new Code requirement. This ordering is the boundary between the local editable SDK checkout and the installable artifact contract.

## Observability, recovery, and validation

Release dispatch correlates available publish-run links on the merged release PR. The outcome workflow waits for matching dispatch runs, then posts an idempotent success, cancellation, or failure comment; post-publish maintenance refreshes are excluded. Once a version reaches PyPI, never move or recreate its tag: recover a pre-publication failure with a same-version hotfix SHA, but ship a new version for a post-publication defect.

For metadata work, run package tests, refresh the reverse-consumer closure, and run the all-package lock check. For release-control changes, focused checks include:

```bash
node --test .github/scripts/tests/release/release-please-history.test.mjs

uv run --no-project --with "pyyaml" pytest \
  .github/scripts/tests/release/test_release_please_workflow.py \
  .github/scripts/tests/release/test_release_notes.py \
  .github/scripts/tests/release/test_release_pr_test_evidence.py
```

These protect history reconstruction and rename attribution, release workflow deferral and post-tag refreshes, trusted curated-note application, and CI-evidence reuse versus full-test fallback.
