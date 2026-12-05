---
type: operations guide
title: Development and Release Operations
description: Package-local development, dependency-resolution closure, and release metadata rules for independently versioned Deep Agents libraries. Covers the published manifest contract, generated locks, exact dcode SDK pin, and safe release lifecycle.
tags: [development, uv, python, dependencies, lockfiles, releases]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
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
  - id: openwiki-source-b38d20ec21c25c8c726dc1b6
    resource: repo://libs/partners/quickjs/pyproject.toml
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-482fa4ca84f42b04ba025fc1
    resource: repo://release-please-config.json
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Development and Release Operations

This repository is a monorepo of independently versioned packages under `libs/`, not a root Python project. Work in the package that owns a change: its `pyproject.toml` is the published compatibility contract and its `Makefile` is the supported task interface. See [Quickstart](../quickstart.md) for setup and the [Testing Guide](../testing/testing-guide.md) for package tests.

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

The published `deepagents-code` requirement is the exact pin `deepagents==0.7.44`, but its workspace maps `deepagents` to the editable `../deepagents` checkout. Therefore, Code tests in this checkout may exercise sibling SDK source rather than the SDK artifact that PyPI users install. Update the exact pin in the same PR when Code needs a newer SDK capability; the release precheck rejects a pin below the workspace SDK version unless the dangerous bypass is explicitly selected.

The same distinction applies to other local links. For example, ACP and QuickJS develop against editable Deep Agents, while Talon develops against editable Deep Agents and Code. These mappings are deliberate workspace wiring, not published dependency substitutions: published ACP declares `deepagents` without a local path, QuickJS declares an SDK range, and Talon declares ranges for both packages.

## Lockfile closure

A manifest edit invalidates its own resolution and can invalidate every package that consumes it through a local `uv` source. Refresh the **fixed-point reverse-local-source closure**, then check the package paths changed:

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
    Resolve --> Locks["Commit every affected uv.lock"]
    Locks --> Check["Check package locks"]
```

*The closure contains the changed manifest owner and all transitive local-source consumers; each affected `uv.lock` belongs in the same change.*

The refresh helper constructs the reverse dependency relation from package `[tool.uv.sources]` path mappings, adds consumers until no new package is found, and runs `uv lock` for every resulting directory. It uses Python 3.14 for top-level `acp`, `code`, `evals`, and `talon`; all other discovered packages use Python 3.12. Resolution failure stops the helper.

The pre-commit checker has a deliberately narrower selection rule: with paths, it checks only package directories directly touched by those paths; with no paths, it checks all discovered packages. Thus, use the refresher—not a path-limited checker—to establish reverse-consumer closure, and use `make lock-check` from `libs/` when a full repository validation is appropriate.

When release-please creates or updates a release PR, the release-branch work regenerates tracked locks and commits them with the release metadata. If its branch push is rejected, it fetches the new tip, regenerates, and retries up to three times. This protects the generated resolver state after release-please changes package versions.

### Automated dependency maintenance

The scheduled `bump_genai_prices.yml` resolves the newest `genai-prices` version permitted by Code's manifest, raises the manifest floor to the resulting lock pin, and refreshes affected locks. It does not equate a newer PyPI release with a stale lock: it separately identifies a newer stable, non-yanked release excluded by the manifest ceiling for operator follow-up.

`raise_langchain_minimums.yml` raises compatible stable lower bounds for scoped `langchain*`, `langgraph*`, `langsmith*`, and `deepagents*` requirements while preserving constraints, extras, and markers. Exact `==` pins are excluded. It regenerates locks for edited manifests and their reverse local-source consumers unless `skip_dependent_locks` is explicitly selected; that option intentionally leaves those dependents stale.

These workflows use `chore(deps):`. Dependency floor and pin maintenance must not independently cut package releases or fan out releases across several components, but their manifest edits and generated locks must remain in the same PR to preserve resolution closure.

## Release ownership and metadata

The release-please registry manages nine components: Deep Agents, ACP, Code, Talon, Daytona, Modal, Runloop, Vercel, and QuickJS. The current manifest baselines are Deep Agents `0.7.44`, ACP `0.1.0`, Code `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`.

The configuration creates separate draft release PRs and owns their component name, package name, version-bearing files, changelog target, excluded paths, and tag syntax. Tests and `uv.lock` are excluded from release attribution. The manifest records the *latest released* baseline, not merely a source version; release-please normally updates it. When adding a new managed package whose first source release is `0.0.1`, use a `0.0.0` manifest baseline unless `0.0.1` was already published, so the initial release is not incorrectly proposed as `0.0.2`.

Release PRs are generated from conventional commits on `main`; `feat`, `fix`, `perf`, and `revert` appear in changelogs, while maintenance types such as `chore`, `ci`, and `test` are hidden. All managed packages are pre-1.0, so `feat` produces a patch bump and a breaking `feat!` produces a minor bump. A dependency-range change is later represented in the generated `### Dependencies` section even when the maintenance commit itself is hidden.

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
    Dispatch --> Publish["Build test publish tag"]
    Publish --> Refresh["Dispatch maintenance refresh"]
    Publish --> Pin["SDK publish triggers Code pin workflow"]
```

*Publishing is independent per package; release-PR maintenance resumes only after a successful tag changes pending release state.*

A merged release is detected only when its commit message has the `release(<component>): <version>` form and the matching package `CHANGELOG.md` changed. The dispatch-only publisher validates the normal release SHA is reachable from `main` and that its manifest declares the requested version, checks out that exact detached tree, builds it, verifies downloaded artifact checksums, publishes to TestPyPI and PyPI, then creates the `<package>==<version>` tag and GitHub release.

Release processing does not recompute release PRs while any merged release PR is pending publication. The guard fails closed after bounded GitHub-read failures. A completed failed release blocks ordinary pushes, but hotfix recovery pushes and post-publish refreshes defer with an operator notice instead. After a successful tag, the release workflow flips the release PR from `auto:release-pending` to `auto:release-tagged` and dispatches a maintenance-only refresh on `main`.

Pre-release checks install and import the built wheel. They may reuse release-PR unit-test evidence only when a matching squash-merged release PR has complete package/Python CI legs, an unchanged `main` base, changelog-only release differences, and byte-identical import-package content in the wheel. Missing or ambiguous evidence falls back to the full unit suite rather than failing evidence collection.

### Exact Code SDK pin after SDK publication

A successful `deepagents` PyPI publication dispatches `bump_code_sdk_pin.yml`; it is intentionally post-publication so the automated Code PR can resolve the newly required exact SDK artifact. The workflow compares the workspace SDK version with Code's pin, does nothing when the pin is equal or ahead, and otherwise changes the one exact requirement and regenerates `libs/code/uv.lock`.

The workflow maintains one marked open PR when possible and uses an App token so normal PR checks run. Its `chore(deps):` title prevents the pin alone from releasing Code; the next feature or fix release carries the updated public requirement. The post-publish dispatch is a convenience rather than a release prerequisite: a failed dispatch does not invalidate the SDK release, and maintainers can run the workflow manually.

## Release recovery and focused validation

Once a package version reaches PyPI, never move or recreate its tag. If publication failed before PyPI, a `hotfix` commit that retains the target version can be selected as the exact release SHA. If a defect is found after publication, release a new version instead; PyPI artifacts and the Git tag must continue to identify the same code.

For package metadata work, run package tests, refresh the reverse-consumer closure, and check locks. For release-control changes, focused checks include:

```bash
node --test .github/scripts/tests/release/release-please-history.test.mjs

uv run --no-project --with "pyyaml" pytest \
  .github/scripts/tests/release/test_release_please_workflow.py \
  .github/scripts/tests/release/test_release_notes.py \
  .github/scripts/tests/release/test_release_pr_test_evidence.py
```

These checks cover release workflow deferral and recovery behavior, curated release-note control flow, and the evidence-reuse fallback. Consult `.github/RELEASING.md` before manually dispatching a release or repairing a release branch.
