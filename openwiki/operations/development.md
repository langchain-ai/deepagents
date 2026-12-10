---
type: operations guide
title: Development and Release Operations
description: Package-local development, lockfile resolution closure, and release procedures for independently publishable Deep Agents packages. Explains the published metadata boundary, checkout-only uv sources, and the release-please baseline.
tags: [development, uv, python, dependencies, lockfiles, releases]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-06T08:03:37.745Z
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
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-f2bb883b9cbec377de535c00
    resource: repo://libs/evals/pyproject.toml
  - id: openwiki-source-da577cbe81ec29338f1388b2
    resource: repo://libs/partners/daytona/pyproject.toml
  - id: openwiki-source-936554ac5f0a201f8696be25
    resource: repo://libs/partners/modal/pyproject.toml
  - id: openwiki-source-b38d20ec21c25c8c726dc1b6
    resource: repo://libs/partners/quickjs/pyproject.toml
  - id: openwiki-source-8d2c8381956c1c023bcdb565
    resource: repo://libs/partners/runloop/pyproject.toml
  - id: openwiki-source-03a39f44d8ccfde2fd47e57a
    resource: repo://libs/partners/vercel/pyproject.toml
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-482fa4ca84f42b04ba025fc1
    resource: repo://release-please-config.json
generated: { by: "openwiki/0.4.2", at: "2026-12-06T08:03:37.745Z" }
---

# Development and Release Operations

This repository is a monorepo of independently versioned packages under `libs/`, not a root Python project. Work in the package that owns the change: its `pyproject.toml` is the published compatibility contract and its `Makefile` is the supported task interface. See [Quickstart](../quickstart.md) for setup and the [Testing Guide](../testing/testing-guide.md) for package tests.

## Package-local development and published contracts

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
| `[tool.uv.sources]` | Editable sibling-checkout wiring | Use only for checkout development; it does not alter published wheel metadata. |
| `uv.lock` | Generated development and CI resolution | Regenerate with `uv`; never hand-edit. |
| `release-please-config.json` | Release component ownership, version files, changelogs, exclusions, PR behavior, and tag format | Change together with release integration wiring. |
| `.release-please-manifest.json` | Latest released baseline at each managed path | Use this file—not a lockfile—to establish release baselines. |

For example, `deepagents-code` publishes the exact requirement `deepagents==0.7.44`, while its workspace maps `deepagents` to the editable `../deepagents` checkout. Its local tests can therefore exercise sibling SDK source instead of the SDK distribution that PyPI users receive. Bump the published exact pin in the same change that needs a newer SDK capability; the release precheck rejects a Code pin below the workspace SDK version unless its dangerous bypass is selected.

The same separation applies elsewhere. ACP, QuickJS, and Talon have editable local-source mappings for sibling development, but their published dependencies remain normal distribution requirements and ranges. A passing local resolution is not evidence that the published dependency graph is installable.

## Lockfile resolution closure

A manifest edit invalidates its package lock and can invalidate locks that resolve that package through a local `uv` source. Refresh the complete reverse-local-source closure before checking the changed package paths:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
python .github/scripts/checks/check_lockfiles_pre_commit.py libs/code/pyproject.toml
```

```mermaid
flowchart TD
    Change["Manifest change"] --> Owner["Select changed package"]
    Owner --> Sources["Read local uv source paths"]
    Sources --> Consumers["Add reverse local consumers"]
    Consumers --> Closure["Repeat to fixed point"]
    Closure --> Resolve["Run uv lock with package policy"]
    Resolve --> Locks["Commit affected uv.lock files"]
    Locks --> Check["Check package locks"]
```

*The refresh helper computes the changed owner plus every transitive consumer of a local source; each resulting `uv.lock` belongs in the same change.*

### Current local-source participants

The helper reads path entries in `[tool.uv.sources]`; all entries count for the reverse graph, whether or not they are marked editable. The participating package locks and edges are:

- `libs/acp/uv.lock` consumes `libs/deepagents`.
- `libs/code/uv.lock` consumes `libs/deepagents`, `libs/acp`, and the Daytona, Modal, QuickJS, Runloop, and Vercel partner packages.
- `libs/evals/uv.lock` consumes `libs/deepagents`, `libs/code`, and QuickJS.
- `libs/talon/uv.lock` consumes `libs/deepagents` and `libs/code`.
- Each partner lock—`libs/partners/daytona/uv.lock`, `modal/uv.lock`, `quickjs/uv.lock`, `runloop/uv.lock`, and `vercel/uv.lock`—consumes `libs/deepagents`.

Consequently, a Deep Agents manifest change refreshes all ten of those package locks, including its own. A Code manifest change refreshes Code, Evals, and Talon. A change to ACP or to any listed partner refreshes that package, Code, Evals, and Talon; Evals and Talon have no local-source consumers and refresh only themselves when they are the owner. This is a current graph description, not a substitute for running the helper after changing sources.

The refresher builds that reverse relation, iterates until no consumers are newly found, and invokes `uv lock` per resulting directory. Its resolver policy uses Python 3.14 for top-level `acp`, `code`, `evals`, and `talon`; all other discovered packages use Python 3.12. A failed resolution stops the run.

The checker intentionally has a narrower selection rule: with path arguments it checks only package directories directly touched by those paths, and with no paths it checks every discovered package. Use the refresher—not a path-limited checker—to create the reverse-consumer closure. Use `make lock-check` from `libs/` for an all-package check.

When release-please creates or updates a release PR, its release-branch job regenerates every tracked `uv.lock`, then commits generated locks and dependency-note changes. A rejected push is recovered by fetching the branch tip, regenerating again, and retrying up to three times.

### Automated dependency maintenance

The daily `bump_genai_prices.yml` workflow resolves the newest `genai-prices` version permitted by Code's manifest, raises the manifest floor to the resolved lock pin, and refreshes affected lockfiles. It treats a newer stable non-yanked PyPI version excluded by the manifest ceiling as an operator-follow-up condition, not as a stale lock.

`raise_langchain_minimums.yml` raises compatible stable lower bounds for scoped `langchain*`, `langgraph*`, `langsmith*`, and `deepagents*` requirements while preserving constraints, extras, and markers. Exact `==` pins are excluded. It regenerates locks for edited manifests and reverse local-source consumers unless `skip_dependent_locks` is explicitly selected; that option deliberately leaves dependent locks stale.

These automated maintenance PRs use `chore(deps):`. They must include both the manifest edits and their generated locks to keep the resolver state closed, but they do not independently trigger package releases or a multi-component release fan-out.

## Release-please ownership and baselines

Release-please tracks **independently publishable components**, not one monorepo release. Its current registry has nine components: Deep Agents, ACP, Code, Talon, Daytona, Modal, Runloop, Vercel, and QuickJS. The manifest's latest-release baselines are Deep Agents `0.7.45`, ACP `0.1.0`, Code `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`.

The configuration creates separate draft release PRs. It defines each component's package name, version-bearing files, changelog target, exclusions, and `<package>==<version>` tag format; tests and `uv.lock` are excluded from release attribution. The manifest represents the latest released baseline, not a version inferred from generated resolution. Let release-please update it during normal releases. When adding a newly managed package whose first source release is `0.0.1`, use a `0.0.0` manifest baseline unless `0.0.1` was already released, so release-please does not propose `0.0.2` first.

Release-please analyzes conventional commits on `main` per package, creates or refreshes that package's draft release PR, and publishing begins when that PR is merged. `feat`, `fix`, `perf`, and `revert` are changelog-visible; maintenance types such as `chore`, `ci`, and `test` are hidden. All managed components are pre-1.0, so `feat` is a patch bump and breaking `feat!` is a minor bump.

```mermaid
flowchart TD
    Push["Push to main"] --> Detect["Detect merged release PR"]
    Detect --> Release{"Release commit"}
    Release -->|yes| Dispatch["Dispatch package release"]
    Release -->|no| Guard["Read pending publish state"]
    Guard --> Pending{"Publish pending or failed"}
    Pending -->|pending| Defer["Defer maintenance"]
    Pending -->|failed ordinary push| Block["Block for operator action"]
    Pending -->|safe| Maintain["Refresh release PRs"]
    Dispatch --> Publish["Build, verify, and publish"]
    Publish --> Refresh["Dispatch maintenance refresh"]
    Publish --> Pin["SDK publish triggers Code pin workflow"]
```

*Each component publishes independently; release-PR maintenance resumes through a post-publish refresh once a pending release is tagged.*

A merged release is recognized only when the merge commit both has the expected `release(<component>):` subject and changes that component's `CHANGELOG.md`. The dispatch-only publisher validates a normal release SHA is reachable from `main` and declares the requested version, checks out that exact detached tree, builds it, verifies downloaded artifact checksums, publishes through TestPyPI and PyPI, then creates the package-version tag and GitHub release.

Release processing does not recompute release PRs while any merged release PR is pending publication. The guard fails closed after bounded GitHub read failures. A completed failed package release blocks ordinary pushes, while hotfix recovery pushes and post-publish refreshes defer with an operator notice. After a successful tag, the release workflow changes the release PR from `auto:release-pending` to `auto:release-tagged` and dispatches maintenance-only release-please refresh on `main`.

Pre-release checks install and import the built wheel. They can reuse release-PR unit-test evidence only when a matching squash-merged release PR has complete package/Python CI legs, an unchanged `main` base, changelog-only differences, and byte-identical import-package contents in the wheel. Missing or ambiguous evidence falls back to the full unit suite rather than failing evidence collection.

### Exact Code SDK pin after SDK publication

A successful `deepagents` PyPI publication dispatches `bump_code_sdk_pin.yml`. It runs after publication so the automated Code PR can resolve the newly pinned exact SDK artifact. If Code's pin is behind the workspace SDK version, the workflow updates the one exact requirement and regenerates `libs/code/uv.lock`; an equal or newer pin is left in place.

The workflow uses a `chore(deps):` PR rather than cutting a Code release. It maintains an identified open automation PR when possible, and uses an App token so ordinary pull-request checks run. The post-publish dispatch is a convenience rather than an SDK release prerequisite: maintainers can dispatch the workflow manually if needed.

## Recovery and focused validation

Once a package version reaches PyPI, never move or recreate its tag. If publication failed before PyPI, dispatch the release workflow for a hotfix SHA that retains the target version. If a defect appears after publication, release a new version instead: the PyPI artifact and Git tag must continue to identify the same code.

For package metadata work, run package tests, refresh the reverse-consumer closure, and check locks. For release-control changes, focused checks include:

```bash
node --test .github/scripts/tests/release/release-please-history.test.mjs

uv run --no-project --with "pyyaml" pytest \
  .github/scripts/tests/release/test_release_please_workflow.py \
  .github/scripts/tests/release/test_release_notes.py \
  .github/scripts/tests/release/test_release_pr_test_evidence.py
```

These tests exercise release maintenance deferral and recovery behavior, curated-release control flow, and the evidence-reuse fallback. Consult `.github/RELEASING.md` before manually dispatching a release or repairing a release branch.
