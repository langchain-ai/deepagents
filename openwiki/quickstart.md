---
type: maintainer routing guide
title: Repository Quickstart
description: Route a Deep Agents monorepo change to the owning package, its published compatibility contract, checkout-only dependency wiring, lockfile closure, tests, and release handoff. Use the evaluation workflow and focused tests for Harbor tracing work.
tags: [deepagents, dcode, talon, evaluations, maintenance, dependencies, lockfiles, testing]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-04T08:03:42.846Z
sources:
  - id: openwiki-source-9a1c436646ef8c4f6dde787a
    resource: repo://.github/RELEASING.md
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-fa3e3af42f9e8d6ed58a473e
    resource: repo://.github/workflows/check_lockfiles.yml
  - id: openwiki-source-5e59f90a38f5bdf9ed76984b
    resource: repo://.release-please-manifest.json
  - id: openwiki-source-8037e2358a2c4f9b2c722a11
    resource: repo://AGENTS.md
  - id: openwiki-source-18f01ea5159b63661c1c8b1c
    resource: repo://libs/acp/Makefile
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-006b62af9993da1b48c11de8
    resource: repo://libs/code/Makefile
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-478a579b56d29c6928ec2320
    resource: repo://libs/deepagents/pyproject.toml
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-be7f6aa28551fac7310db803
    resource: repo://libs/evals/Makefile
  - id: openwiki-source-f2bb883b9cbec377de535c00
    resource: repo://libs/evals/pyproject.toml
  - id: openwiki-source-a80586b33328a837afe89c85
    resource: repo://libs/evals/tests/unit_tests/test_atif_runs.py
  - id: openwiki-source-58f782fc07da6bc29330c6a4
    resource: repo://libs/evals/tests/unit_tests/test_harbor_langsmith_integration.py
  - id: openwiki-source-49fbcc45434b619b68220bf9
    resource: repo://libs/Makefile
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
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
generated: { by: "openwiki/0.4.2", at: "2026-12-04T08:03:42.846Z" }
---

# Repository Quickstart

This is a monorepo of independently versioned distributions. Start with the package that owns the public behavior—not merely the package where a symptom surfaces. Its `pyproject.toml`, `Makefile`, source, README, and nearest behavioral test are the authoritative change boundary.

Use `uv` for interpreters, environments, and dependency resolution; use the package-local `Makefile` for normal commands. `uv` provisions the required interpreter, so there is no repository-wide Python version to install or pin.

```bash
cd libs/deepagents
uv sync --all-groups
make test
make lint
```

Run `make help` before assuming a target exists. Install dependencies explicitly with `uv sync`; use `uv run ...` for a direct one-off command. Install hooks once with `uv tool install pre-commit` and `pre-commit install --install-hooks`.

## Route the change

| Change concerns… | Start in | Read next | Validate first |
| --- | --- | --- | --- |
| SDK graph construction, middleware, backends, filesystem tools, permissions, or subagents | `libs/deepagents/` | [Architecture overview](./architecture/overview.md) | Nearest unit test, then `make lint` |
| dcode CLI/TUI, server, approvals, workspace policy, models, MCP, sessions, or cost tracking | `libs/code/` | [Sandbox partner integrations](./integrations/sandbox-partners.md) | `make test TEST_FILE=tests/unit_tests/<nearest test>.py`, then `make lint` |
| ACP graph-to-protocol translation or dcode ACP mode | `libs/acp/`; inspect dcode when it launches ACP | [Agent Client Protocol Integration](./integrations/acp.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Talon channels, host lifecycle, approvals, schedules, detached work, history, or media | `libs/talon/` | [Architecture overview](./architecture/overview.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Evaluation definitions, behavioral evals, Harbor graphs/tasks, reports, ATIF replay, or LangSmith tracing | `libs/evals/` | [Run Evals](./workflows/run-evals.md), [Testing Guide](./testing/testing-guide.md) | Harbor replay/plugin changes: run the two focused tests below |
| Daytona, Modal, Runloop, Vercel, or QuickJS behavior | `libs/partners/<provider>/`; inspect dcode when it consumes the integration | [Sandbox partner integrations](./integrations/sandbox-partners.md) | `make help`, then the owning target |
| Dependency floors, Python ranges, extras, local sources, locks, or releases | Changed manifest, then local-source consumers | [Development operations](./operations/development.md) | Refresh the lock closure, check locks, test a direct consumer |

The usual convention is deterministic, network-free tests in `tests/unit_tests/` and networked contracts in `tests/integration_tests/`; unaccepted pytest warnings fail the suite. Follow the owner's actual layout and Make targets—some packages use `tests/` directly.

### Harbor tracing route

Do not use a paid Harbor run as the first regression check for replay or plugin work. From `libs/evals/`, the socket-restricted `test` target is the deterministic route:

```bash
uv sync --group test
make test TEST_FILE=tests/unit_tests/test_atif_runs.py
make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py
```

These tests cover call-level token metadata, nested subagent ancestry, batch ordering, retry-attempt IDs, final-attempt dataset links, and suppression of duplicate aggregate usage. Use [Run Evals](./workflows/run-evals.md) for the Harbor-to-LangSmith lifecycle and `make run-terminal-bench-langsmith` only as a credentialed operational check after the focused tests pass.

## Compatibility snapshot

`deepagents` is the reusable SDK; ACP adapts a Deep Agents graph to Agent Client Protocol; `deepagents-code` is the terminal coding agent launched by `dcode`; Talon hosts long-running channels and schedules; `deepagents-evals` owns evaluation and Harbor integration; partners provide provider or sandbox integrations.

The table is **published metadata**—constraints an installer sees, not checkout resolution.

| Distribution / owner | Version and command | Published compatibility important to routing |
| --- | --- | --- |
| SDK: `libs/deepagents/` | `deepagents` 0.7.44; applications use `create_deep_agent` | Python `>=3.11,<4.0` |
| dcode: `libs/code/` | `deepagents-code` 0.2.16; `dcode` and `deepagents-code` dispatch to `deepagents_code:cli_main` | Python `>=3.14,<3.15`; exact `deepagents==0.7.44` |
| ACP: `libs/acp/` | `deepagents-acp` 0.1.0 | Python `>=3.11,<4.0`; `deepagents` and Agent Client Protocol `>=1.0.0,<2.0.0` |
| Talon: `libs/talon/` | `deepagents-talon` 0.1.2; command dispatches to `deepagents_talon.__main__:main` | Python `>=3.14,<3.15`; `deepagents>=0.7.44`, `deepagents-code>=0.2.16,<1.0.0` |
| Evals: `libs/evals/` | `deepagents-evals` 0.0.1; command dispatches to `deepagents_evals.cli:main` | Python `>=3.14,<3.15`; `deepagents>=0.7.32`, `deepagents-code>=0.2.1` |
| Partners: `libs/partners/{daytona,modal,runloop,vercel}/` | Daytona 0.0.9, Modal 0.0.8, Runloop 0.0.7, Vercel 0.0.2 | Python `>=3.11,<4.0`; each requires `deepagents>=0.7.44,<0.8.0` |
| QuickJS: `libs/partners/quickjs/` | `langchain-quickjs` 0.4.0 | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` |

If dcode needs new SDK functionality, update its exact `deepagents==` pin in that feature PR. Talon maps SDK and dcode siblings as editable sources; dcode maps the SDK, ACP, and partner packages; evals maps dcode, SDK, and QuickJS. These mappings make sibling changes visible in a checkout, but do not alter wheel metadata: checkout resolution is not proof that a released installation resolves.

Talon's history embedding adapters and MongoDB/PostgreSQL support are optional extras rather than base-host dependencies. Its `media` and `media-cpu` extras conflict; on Linux the latter resolves PyTorch from the explicit CPU index.

## Manifest and lockfile changes

Keep three layers separate:

1. **Published metadata:** `[project]` requirements, extras, and `requires-python` define downstream installation.
2. **Checkout wiring:** `[tool.uv.sources]` maps a dependency to a sibling path for repository development; it is not wheel metadata.
3. **Generated resolution:** package-local `uv.lock` records concrete development/CI resolution. Regenerate it with `uv`; do not hand-edit it.

After a manifest change, refresh the changed package and every transitive reverse consumer that uses it as a local `uv` path source:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
```

The refresher finds that closure and locks each package with the checker's interpreter selection. Check all package locks, as CI does, with:

```bash
python .github/scripts/checks/check_lockfiles_pre_commit.py
```

With path arguments, the checker tests only touched owning packages; it does not calculate reverse consumers. With no arguments, it discovers every package lockfile and prints a non-check `uv lock` repair command if one is stale. It selects Python 3.14 for ACP, dcode, evals, and Talon, and 3.12 otherwise. `make -C libs lock-check` maps only dcode, evals, and Talon to 3.14, so it is not CI-equivalent for ACP.

For focused validation, ACP and Talon `make test` disable network sockets (while allowing Unix sockets); Talon first runs WhatsApp bridge Node tests. dcode unit tests have the same socket restriction, whereas `make integration_test` runs the integration-test directory without it.

## Release handoff

Release-please maintains separate baselines for the SDK, ACP, dcode, Talon, and each listed partner package: deepagents 0.7.44, ACP 0.1.0, dcode 0.2.16, Talon 0.1.2, Daytona 0.0.9, Modal 0.0.8, Runloop 0.0.7, Vercel 0.0.2, and QuickJS 0.4.0. `deepagents-evals` has its own manifest version but is not a release-please component.

On `main`, release-please creates or updates a separate draft release PR for each managed package based on conventional commits. Let its lockfile refresh finish, review the generated changelog and curated notes, then merge only after required checks pass; merging triggers publication and the GitHub release. See [Development operations](./operations/development.md) and `.github/RELEASING.md` for the release gates.

## Before submitting

1. Inspect the owner package's instructions, manifest, Makefile, source, and nearest behavioral test.
2. Run `uv sync --all-groups`, make the smallest ownership-boundary change, then run the focused target and `make lint`.
3. For metadata changes, review wheel requirements separately from `uv` sources, refresh the reverse-consumer lock closure, and test an immediate compatibility consumer.
4. Use the linked architecture, integration, evaluation, operations, or testing page rather than broadening a patch by guesswork.
