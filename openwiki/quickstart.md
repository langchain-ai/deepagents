---
type: maintainer routing guide
title: Repository Quickstart
description: Route a Deep Agents monorepo change to its independently versioned package, published compatibility contract, checkout-only uv wiring, lockfile closure, and first focused validation.
tags: [deepagents, dcode, talon, evaluations, maintenance, dependencies, lockfiles, testing]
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
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Repository Quickstart

This monorepo contains independently versioned distributions. Start with the package that owns the public behavior—not merely where a symptom appears. That package's `pyproject.toml`, `Makefile`, README, source, and nearest behavioral test define the normal change boundary. See [Repository Architecture Overview](./architecture/overview.md) for the topology and [Development and Release Operations](./operations/development.md) for the full operating guide.

Use `uv` for interpreters, environments, and resolution, and the package-local `Makefile` as the command authority. `uv` provisions the required interpreter; do not install or pin a repository-wide Python version.

```bash
cd libs/deepagents
uv sync --all-groups
make test
make lint
```

Run `make help` before assuming a target exists. Install dependencies explicitly with `uv sync`; use `uv run ...` for a one-off command. Install hooks once with `uv tool install pre-commit` and `pre-commit install --install-hooks`.

## Route the change

| Change concerns… | Start in | Read next | Validate first |
| --- | --- | --- | --- |
| SDK graph assembly, middleware, backends, filesystem tools, permissions, or subagents | `libs/deepagents/` | [Architecture overview](./architecture/overview.md) | Nearest unit test with `make test TEST_FILE=tests/unit_tests/<nearest test>.py`, then `make lint` |
| dcode CLI/TUI, server, approvals, workspace policy, models, MCP, sessions, or costs | `libs/code/` | [dcode installation and update](./operations/dcode-install-and-update.md) | `make test TEST_FILE=tests/unit_tests/<nearest test>.py`, then `make lint` |
| ACP graph-to-protocol translation or dcode ACP mode | `libs/acp/`; also inspect dcode when it launches ACP | [Agent Client Protocol Integration](./integrations/acp.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Talon channels, host lifecycle, approvals, schedules, detached work, history, or media | `libs/talon/` | [Talon Runtime Integration](./integrations/talon.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Harbor definitions/tasks, behavioral evals, reports, ATIF replay, or LangSmith tracing | `libs/evals/` | [Run Evals](./workflows/run-evals.md) and [Testing Guide](./testing/testing-guide.md) | Socket-restricted focused unit test; use a credentialed Harbor run only afterwards |
| Daytona, Modal, Runloop, Vercel, or QuickJS behavior | `libs/partners/<provider>/`; also inspect dcode if it consumes the integration | [Sandbox Partner Integrations](./integrations/sandbox-partners.md) | `make help`, then the owner's focused target |
| Dependency floors, Python ranges, extras, local sources, locks, or release metadata | Changed manifest, then its local-source consumers | [Development and Release Operations](./operations/development.md) | Refresh the lock closure, check locks, then test a direct consumer |

The usual convention is deterministic, network-free tests in `tests/unit_tests/` and networked contracts in `tests/integration_tests/`; unaccepted pytest warnings fail the suite. Follow the owning package's actual layout and Make targets, because ACP and Talon use `tests/` directly.

### Evaluation first check

For Harbor replay or LangSmith-plugin changes, do not begin with a paid Harbor run. From `libs/evals/`, `test` disables sockets and is the deterministic route:

```bash
uv sync --group test
make test TEST_FILE=tests/unit_tests/test_atif_runs.py
make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py
```

Those tests cover replay/tracing behavior, including token metadata, nested-subagent ancestry, ordering, retry attempts, dataset links, and aggregate-usage de-duplication. `make run-terminal-bench-langsmith` is a later credentialed operational run: it stages local SDK, dcode, ACP, and QuickJS copies and loads the custom plugin. See [Run Evals](./workflows/run-evals.md) for its lifecycle.

## Compatibility boundaries

`deepagents` is the reusable SDK; ACP adapts a Deep Agents graph to Agent Client Protocol; `deepagents-code` is the terminal coding agent launched by `dcode`; Talon is the experimental long-running host; `deepagents-evals` owns evaluation and Harbor integration; partners provide sandbox/provider integrations.

The following are **published** package constraints—what an installer receives—not checkout resolution.

| Owner | Distribution / entry point | Published compatibility relevant to routing |
| --- | --- | --- |
| SDK: `libs/deepagents/` | `deepagents` 0.7.44; applications use `create_deep_agent` | Python `>=3.11,<4.0` |
| dcode: `libs/code/` | `deepagents-code` 0.2.16; `dcode` and `deepagents-code` dispatch to `deepagents_code:cli_main` | Python `>=3.14,<3.15`; exact `deepagents==0.7.44` |
| ACP: `libs/acp/` | `deepagents-acp` 0.1.0 | Python `>=3.11,<4.0`; `deepagents` plus Agent Client Protocol `>=1.0.0,<2.0.0` |
| Talon: `libs/talon/` | `deepagents-talon` 0.1.2; dispatches to `deepagents_talon.__main__:main` | Python `>=3.14,<3.15`; `deepagents>=0.7.44`, `deepagents-code>=0.2.16,<1.0.0` |
| Evals: `libs/evals/` | `deepagents-evals` 0.0.1; dispatches to `deepagents_evals.cli:main` | Python `>=3.14,<3.15`; `deepagents>=0.7.32`, `deepagents-code>=0.2.1` |
| Daytona, Modal, Runloop, Vercel | respective `libs/partners/` package | Python `>=3.11,<4.0`; each publishes `deepagents>=0.7.44,<0.8.0` |
| QuickJS: `libs/partners/quickjs/` | `langchain-quickjs` 0.4.0 | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` |

If dcode needs new SDK behavior, update its exact `deepagents==` pin in the same feature PR. Talon maps SDK and dcode siblings as editable sources; dcode maps the SDK, ACP, and partner packages; evals maps dcode, SDK, and QuickJS. These mappings make sibling edits visible during checkout development, but do not change wheel metadata or prove that a released installation resolves.

Talon history embedding adapters and MongoDB/PostgreSQL persistence are optional extras, not base-host dependencies. Its `media` and `media-cpu` extras conflict; on Linux the latter uses the explicit CPU PyTorch index.

## Manifest and lockfile route

Keep three layers separate:

1. **Published metadata:** `[project]` requirements, extras, and `requires-python` are the downstream contract.
2. **Checkout wiring:** `[tool.uv.sources]` maps dependencies to sibling paths for repository development; it is not wheel metadata.
3. **Generated resolution:** each package's `uv.lock` records concrete development/CI resolution. Regenerate it with `uv`; never hand-edit it.

After changing a manifest, refresh the changed package and every transitive reverse consumer that uses it as a local `uv` path source:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
```

The refresher calculates that closure and locks each package using the checker-selected interpreter. Check all discovered package locks, as CI does, with:

```bash
python .github/scripts/checks/check_lockfiles_pre_commit.py
```

With paths, the checker examines only named owning packages; it does not discover reverse consumers. With no paths, it checks every discovered package and prints an executable non-check `uv lock` repair command for a stale lock. It selects Python 3.14 for ACP, dcode, evals, and Talon, and 3.12 otherwise. `make -C libs lock-check` maps only dcode, evals, and Talon to 3.14, so it is not CI-equivalent for ACP.

For focused validation, dcode, ACP, and Talon `make test` disable network sockets (while allowing Unix sockets). dcode's `make integration_test` runs its integration-test directory without that socket restriction; Talon also runs WhatsApp bridge Node tests first.

## Release handoff

Release-please maintains separate baselines for SDK, ACP, dcode, Talon, and each listed partner package: deepagents 0.7.44, ACP 0.1.0, dcode 0.2.16, Talon 0.1.2, Daytona 0.0.9, Modal 0.0.8, Runloop 0.0.7, Vercel 0.0.2, and QuickJS 0.4.0. `deepagents-evals` has its own package version but is not a release-please component.

On `main`, release-please creates or updates a distinct draft release PR for each managed package from conventional commits. Let the automated lockfile refresh finish, review the generated changelog and curated notes, and merge only after required checks pass; merging publishes the package and creates its GitHub release. See [Development and Release Operations](./operations/development.md) and `.github/RELEASING.md` for release gates.

## Before submitting

1. Inspect the owner package's instructions, manifest, Makefile, source, and nearest behavioral test.
2. Run `uv sync --all-groups`, make the smallest owner-boundary change, then run the focused target and `make lint`.
3. For metadata changes, evaluate wheel requirements separately from `uv` sources, refresh the reverse-consumer lock closure, and test an immediate compatibility consumer.
4. Use the linked architecture, integration, evaluation, operations, or testing page rather than expanding a patch by guesswork.
