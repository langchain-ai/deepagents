---
type: operational lifecycle
title: dcode Installation and Update
description: Install, update, diagnose, and safely rebuild the published dcode tool environment. Covers package compatibility, optional extras, update discovery, startup behavior, and editable-checkout dependency floors.
tags: [dcode, installation, updates, dependencies, uv]
sources:
  - id: openwiki-source-8e644b40cf02f1549e58caa2
    resource: repo://libs/code/deepagents_code/_dep_floor_check.py
  - id: openwiki-source-858a770d7d203979f196c65b
    resource: repo://libs/code/deepagents_code/_session_lock.py
  - id: openwiki-source-ac769408e1d61a20b9874382
    resource: repo://libs/code/deepagents_code/_version.py
  - id: openwiki-source-fdf5afeb1dd1d11652374e88
    resource: repo://libs/code/deepagents_code/app.py
  - id: openwiki-source-7435c34d6cade0602c1c8c57
    resource: repo://libs/code/deepagents_code/client/commands/extras.py
  - id: openwiki-source-2fb89d2b59c886d0cb3ee3ea
    resource: repo://libs/code/deepagents_code/config_manifest.py
  - id: openwiki-source-41e4f56312bc6b9cf8252246
    resource: repo://libs/code/deepagents_code/doctor.py
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-116a1f598e2b0900a09761fc
    resource: repo://libs/code/deepagents_code/update_check.py
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-4321e3084ed6619c7c63c8dc
    resource: repo://libs/code/scripts/install.sh
  - id: openwiki-source-754b557086d66d3d7cb0a983
    resource: repo://libs/code/tests/unit_tests/test_config_manifest.py
  - id: openwiki-source-1bd8974a129eb6fb98f7622c
    resource: repo://libs/code/tests/unit_tests/test_python_migration_bridge.py
  - id: openwiki-source-a67b4a4685cf61dfa2347cc6
    resource: repo://libs/code/tests/unit_tests/test_uninstall_command.py
  - id: openwiki-source-1315dc43c5577f5948632387
    resource: repo://libs/code/uv.lock
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# dcode Installation and Update

`deepagents_code.update_check` owns the installed-package lifecycle: PyPI discovery and cache state, install-method detection, receipt-aware rebuild commands, and update preferences. Shell commands, TUI actions, and startup auto-update share that boundary. It deliberately separates a displayed recovery command from permission to mutate an environment: dcode does not switch package managers or rebuild an installation whose context it cannot preserve.

This page concerns the published `deepagents-code` distribution and its Python extras or `--with` packages—not plugin updates. For a checkout, use [Development](/openwiki/operations/development.md) rather than package lifecycle commands.

## Published package contract

`deepagents-code` version `0.2.16` exposes both `dcode` and `deepagents-code` console scripts and requires Python `>=3.14,<3.15`. `pyproject.toml` is the published-wheel contract for scripts, Python compatibility, dependencies, and extras. Do not treat the repository lockfile, an editable environment, or workspace sources as the constraints that a released wheel publishes.

### Installed-wheel requirements

The current wheel has an exact `deepagents==0.7.44` requirement and these notable floors and compatibility bounds:

| Area | Published requirement |
| --- | --- |
| Framework | `langchain>=1.5.2,<2.0.0`, `langchain-core>=1.9.0,<2.0.0`, `langgraph-checkpoint-sqlite>=3.1.3,<4.0.0` |
| Client and local server | `langgraph-sdk>=0.4.14,<1.0.0`, `langgraph-cli[inmem]>=0.4.45,<1.0.0`, `langgraph-runtime-inmem>=0.39.0,<1.0.0` |
| Built-in model integrations | `langchain-anthropic>=1.8.0,<2.0.0`, `langchain-google-genai>=4.4.3,<5.0.0`, `langchain-openai>=1.8.6,<2.0.0` |
| Protocols and pricing | `fastmcp>=4.0.0b4`, `mcp>=2.0.0`, `deepagents-acp>=0.1.0,<1.0.0`, `genai-prices>=0.2.5,<0.3.0` |
| Directly imported support libraries | `pydantic>=2.13.0,<3.0.0`, `anyio>=4.14.2`, `filelock>=3.29.7,<4.3` |

MCP is a base capability through `fastmcp` and `mcp`; ACP is provided through `deepagents-acp`. These are wheel requirements, including the `filelock` range. The repository's separate `[tool.uv].override-dependencies` raises the **development resolver** selection to `filelock>=4.2.1,<4.3`; it is not a published-wheel requirement.

### Workspace resolution is not release compatibility

`uv.lock` records the repository's resolved development graph and marks `deepagents-code` itself as editable. `[tool.uv.sources]` maps `deepagents`, `deepagents-acp`, and several partner packages to adjacent editable paths for that workspace. Those mappings intentionally make checkout development use local sources; they neither ship in the wheel nor demonstrate that a released install resolves against PyPI under the published requirements. Use the installed-wheel table and package metadata when assessing release compatibility, and use the editable dependency-floor diagnostic only to maintain a checkout environment.

### Optional capabilities

Extras are installation selections, not runtime flags. The authoritative names and ranges are `[project.optional-dependencies]`:

- **Providers:** `anthropic`, `baseten`, `bedrock`, `cohere`, `deepseek`, `fireworks`, `google-genai`, `groq`, `huggingface`, `ibm`, `litellm`, `meta`, `mistralai`, `nvidia`, `ollama`, `openai`, `openrouter`, `perplexity`, `together`, `vertex`, and `xai`; `all-providers` aggregates them.
- **Sandboxes:** `agentcore`, `daytona`, `modal`, `openshell`, `runloop`, and `vercel`; `all-sandboxes` aggregates them.
- **Standalone:** `media` adds AV support; `quickjs` is an empty backward-compatible extra.

## Install, remove, and inspect

The supported installer is:

```bash
curl -LsSf https://langch.in/dcode | bash
```

It creates an isolated uv tool installation and is safe to rerun. An interactive rerun asks before upgrading; unattended runs upgrade. `DEEPAGENTS_CODE_YES=1` explicitly approves an automated upgrade. `DEEPAGENTS_CODE_EXTRAS`, `DEEPAGENTS_CODE_VERSION`, `DEEPAGENTS_CODE_PRERELEASE`, and `DEEPAGENTS_CODE_PYTHON` select the environment. An exact version and an explicit prerelease strategy are mutually exclusive. By default the installer uses uv's `allow` prerelease strategy, allowing a stable dcode release that pins a prerelease dependency to resolve.

The installer structurally checks a downloaded uv bootstrap script for a shell shebang and valid shell syntax, but those checks do **not** establish its integrity. In managed environments, `DEEPAGENTS_CODE_NO_MODIFY_PATH=1` prevents profile edits and symlink setup; arrange the tool bin directory on `PATH` separately. The default managed-ripgrep path installs a pinned SHA-256-verified binary in the tool environment; `DEEPAGENTS_CODE_OFFLINE=1` skips that download.

To remove the tool environment:

```bash
uv tool uninstall deepagents-code
```

This removes the isolated venv and both console binaries, but not the effective `DEEPAGENTS_HOME` profile. Run `dcode doctor`, record its exact data directory, and remove only that confirmed dedicated directory if erasing profile data is intended.

| Need | Entry point | Operational result |
| --- | --- | --- |
| Upgrade from a shell | `dcode update` or `dcode --update` | Uses only the detected installation method. |
| Upgrade in a session | `/update` | Uses the protected updater; dependency refresh retains the current dcode version. |
| Upgrade before an interactive launch | Normal startup | Uses cached availability and applicable policy before the TUI/server loads. |
| Discover during a session | Initial and periodic background checks | Notifies or prompts for a restart; discovery does not install in-session. |
| Add or remove dependencies | `dcode install`, `dcode uninstall`, `/install`, `/uninstall` | Rebuilds a supported uv tool environment from recorded selections. |
| Diagnose without a network request | `dcode doctor` | Shows install method, dependency versions, resolved update policy, and cached update state. |

## Update configuration and diagnosis

The manifest defines independent settings:

- `update.auto_update` defaults to `true`, uses `DEEPAGENTS_CODE_AUTO_UPDATE`, persists as `[update].auto_update`, and is exposed by `--auto-update`.
- `update.no_update_check` defaults to `false`, uses `DEEPAGENTS_CODE_NO_UPDATE_CHECK`, and maps to `[update].check` with inverted TOML semantics: `check = false` disables checks.
- `update.prices_auto_update` independently controls hourly upstream pricing-catalog refresh; it does not update dcode itself.

Managed policy takes precedence over lower-ranked configuration. An invalid or unreadable managed update setting disables the affected behavior. Invalid environment values warn and fall through. Auto-update additionally fails closed if an existing user configuration cannot be read and no higher-priority source resolves the setting; an absent user config receives the default.

- Set `[update].auto_update = false` or `DEEPAGENTS_CODE_AUTO_UPDATE=0` to retain checks but opt out of installation.
- Set `[update].check = false` or `DEEPAGENTS_CODE_NO_UPDATE_CHECK` to disable automatic checks and stop startup auto-update from acting on cached availability.
- The interactive toggle atomically writes `[update].auto_update`; failure to update user config is surfaced.
- `dcode doctor` does not initiate a network check. Its Updates section reports resolved check and auto-update settings plus cache-backed latest-version and last-checked values; editable installs are reported as auto-update-disabled.

## Update decision and execution

```mermaid
flowchart TD
    Start["Update or dependency request"] --> Inspect["Validate request and inspect installation"]
    Inspect --> Editable{"Editable install"}
    Editable -->|yes| Guidance["Refuse and give editable guidance"]
    Editable -->|no| Method{"Recognized method"}
    Method -->|unsupported| Refuse["Refuse without installer fallback"]
    Method -->|brew| Brew["Run Homebrew update path"]
    Method -->|uv| Lock["Try shared update install lock"]
    Lock -->|contended| Busy["Refuse and wait for active rebuild"]
    Lock -->|held| Receipt["Inspect uv receipt"]
    Receipt -->|unsafe| Preserve["Leave environment unchanged"]
    Receipt -->|valid| Platform{"Migration or Windows deferral"}
    Platform -->|defer| Shell["Give shell guidance"]
    Platform -->|safe| Rebuild["Pinned receipt preserving rebuild"]
    Brew --> Result{"Succeeded"}
    Rebuild --> Result
    Result -->|yes| Verify["Verify target and restart when required"]
    Result -->|no| Failure["Keep logs and show bounded recovery"]
```

*The updater validates the requested action and installation context before mutation, then verifies success or safely refuses or defers.*

### Discovery is not installation

`get_latest_version()` caches stable and prerelease candidates, release times, and targeted prerelease-pin metadata in a state-file cache for 24 hours. Cache parsing, I/O, missing dependencies, and PyPI failures return cached data where possible or a sentinel rather than throwing through callers.

TUI discovery skips editable installs and retains an existing warning when lookup fails. If it finds an update with auto-update enabled, it asks the user to quit and relaunch so startup can apply it. With auto-update disabled, it registers an actionable update notice. Neither path silently installs into a running session.

### Installer boundary, receipts, and locking

Install detection recognizes uv, Homebrew, editable/unknown, and other installations. `upgrade_command()` can show documented uv guidance when detection fails, but `perform_upgrade()` executes only the detected method. Unknown/editable and other installations are refused rather than speculatively updating a different environment.

App upgrades, dependency refreshes, extra additions/removals, and arbitrary package additions serialize through a nonblocking shared update-install lock. A contending operation returns immediately; recovery commands that could race the active rebuild are withheld. The lock combines process-local and installation-scoped file locking, with a profile-scoped fallback. If locking cannot be established at all, dcode warns and proceeds unsynchronized; that fail-open fallback is not a reason to run a competing manual rebuild.

For a uv upgrade, dcode derives an exact target requirement from the uv receipt so existing extras, `--with` packages, and interpreter choice survive. If receipt or installed-context inspection is unsafe, it leaves the environment unchanged rather than use a bare install that can discard selections. A successful uv subprocess also requires readback verification of the requested target, subject only to the documented ambiguous stale-`dist-info` exact-pin case.

For a stable target with an exact prerelease first-party dependency, dcode validates pins from release metadata and uses a temporary constraints file with uv's `if-necessary-or-explicit` strategy. This admits the named prerequisite without globally admitting prereleases for unrelated dependencies. Following dcode's own prerelease channel is a separate uv-only choice.

### Python migration and startup lifecycle

Update migration selects the target release's Python requirement and preserves receipt context. If a live session cannot safely replace a shared environment, dcode defers the migration without mutating it. On Windows, every uv update is deferred to an external shell after dcode closes because the running environment can be locked.

Before an interactive TUI launch, startup auto-update runs only when the install is non-editable, update checking and auto-update are enabled, a cached newer target exists, and version/cooldown gates pass. A first use of the default-enabled policy is announced before it installs, allowing opt-out. Resume launches may defer the startup path for a bounded period rather than indefinitely interrupting resumed work. Failure and deferral state prevent repeated attempts for the same problematic target.

After a successful install, dcode re-execs so a process never imports a mixture of old and replaced modules. If it cannot re-exec after files changed, it exits with relaunch guidance. A failed install is fail-soft: the existing version starts with error/log guidance. A restart sentinel also breaks a no-op update/restart loop.

## Extras and arbitrary packages

`dcode install NAME` treats `NAME` as an extra. `dcode install NAME --package` installs an arbitrary package through uv's `--with` mechanism. Both names are validated before prompt or command construction. A syntactically valid extra absent from the curated known-extra list is warned about—not rejected—because package metadata is authoritative.

Arbitrary packages execute third-party code and require confirmation unless `--yes` is supplied; noninteractive installation without that approval is refused. Editable installs are refused and directed to manage dependencies in their own environment.

Extra removal rebuilds from validated receipt selections, preserving remaining extras, packages, and interpreter choice. It refuses unsafe or ambiguous receipt/source states and protected or composite-provided extras. Removing an already-absent extra is an idempotent no-op.

## Editable checkout dependency floors

Published installs skip dependency-floor checking. Editable checkouts are different: dependencies are resolved at install time while the checkout's `pyproject.toml` can subsequently raise a floor. At startup dcode reads the checkout's direct dependency requirements, compares applicable `>=`, `~=`, and exact non-wildcard `==` floors with installed distribution metadata, and warns only for below-floor packages. Metadata, requirement parsing, and check failures are best-effort and never block startup by themselves.

For an answerable interactive TUI launch, a mismatch opens a pre-TUI choice to refresh, continue once, mute, or abort. Refresh runs a fixed-argument `uv pip install --directory <checkout> --python <interpreter> -e <checkout> --upgrade` command, retaining workspace dependencies that are actually installed editable, then re-execs only after the mismatch clears. Headless, subcommand, and piped-input launches instead emit one stderr warning and never block.

A mute is per checkout and fingerprints the specific set of offending distribution/version/floor rows. It is atomically persisted and automatically re-arms if the mismatch changes; unreadable or unwritable dismissal state merely causes future warnings.

## Operational guardrails and tests

- Do not substitute a package manager because a displayed hint mentions uv; a hint is not execution authorization.
- Treat receipt failures, invalid names, editable detection, and lock contention as safety boundaries.
- After Windows or live-session migration deferral, close dcode and use the emitted shell command.
- Preserve the update log when diagnosing resolver, timeout, or migration failures. Use recovery commands only when dcode generated them from validated context.
- In a checkout, refresh the editable environment when the floor check identifies stale dependencies; use [Development](/openwiki/operations/development.md) for the broader checkout workflow.

Focused tests cover cache failure behavior, install-method isolation, receipt preservation and target verification, prerelease constraints, migration and Windows deferral, locking and withheld recovery commands, notifications, input validation and package confirmation, idempotent/protected extra removal, update configuration mappings, and the editable floor prompt/refresh/mute lifecycle. See [Configuration layering](/openwiki/concepts/config-layering.md) for precedence, [Security](/openwiki/operations/security.md) for operational safety, [Quickstart](/openwiki/quickstart.md) for initial use, and [Run a dcode session](/openwiki/workflows/run-dcode-session.md) for session workflow.
