---
type: maintainer routing guide
title: Repository Quickstart
description: Route a Deep Agents monorepo change to the package that owns its public contract, compatibility metadata, lockfile closure, validation, and release handoff. Distinguish published requirements from checkout-only uv source wiring and generated locks.
tags: [deepagents, dcode, talon, maintenance, dependencies, lockfiles, testing]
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
  - id: openwiki-source-f2bb883b9cbec377de535c00
    resource: repo://libs/evals/pyproject.toml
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
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Repository Quickstart

This repository is a monorepo of independently versioned distributions. Route a change to the package that owns the public behavior or lifecycle—not just the package where a symptom appears. The owning package's `pyproject.toml`, `Makefile`, source, README, and nearest regression test are the authoritative change and validation boundary.

Use `uv` for interpreters, environments, and dependency resolution, and use the package-local `Makefile` for normal commands. `uv` provisions the required Python interpreter, so maintainers do not pin a repository-wide Python installation.

```bash
cd libs/deepagents
uv sync --all-groups
make test
make lint
```

Run `make help` before assuming a target exists. Install dependencies explicitly with `uv sync`; use `uv run ...` for direct, one-off commands. Install hooks once with `uv tool install pre-commit` and `pre-commit install --install-hooks`.

## Route the change

| Change concerns… | Start in | Read next | First focused validation |
| --- | --- | --- | --- |
| SDK graph construction, middleware, backends, filesystem tools, permissions, or subagents | `libs/deepagents/` | [Architecture overview](./architecture/overview.md), [source map](./architecture/source-map.md), [Tools and Filesystem](./concepts/tools-filesystem.md) | Nearest unit test, then `make lint` |
| dcode CLI/TUI, server, approvals, workspace policy, model configuration, MCP, sessions, or cost tracking | `libs/code/` | [Run a dcode Session](./workflows/run-dcode-session.md), [dcode Installation and Update](./operations/dcode-install-and-update.md) | `make test TEST_FILE=tests/unit_tests/<nearest test>.py`, then `make lint` |
| ACP graph-to-protocol translation or dcode ACP mode | `libs/acp/`; inspect dcode when it launches or configures ACP | [Agent Client Protocol Integration](./integrations/acp.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Talon channels, host lifecycle, approvals, schedules, detached work, history, or media | `libs/talon/` | [Talon Runtime Integration](./integrations/talon.md), [Talon History Storage](./concepts/talon-history-storage.md) | `make test TEST_FILE=tests/<nearest test>.py`, then `make lint` |
| Evaluation definitions, behavioral evals, Harbor graphs/tasks, or reports | `libs/evals/` | [Run evals](./workflows/run-evals.md), [Testing Guide](./testing/testing-guide.md) | Package-focused test or `make evals MODEL=<id>` as appropriate |
| Daytona, Modal, Runloop, Vercel, or QuickJS behavior | `libs/partners/<provider>/`; inspect dcode when it consumes the integration | [Sandbox Partner Integrations](./integrations/sandbox-partners.md) | `make help`, then the owning target |
| Dependency floors, Python ranges, extras, local sources, locks, or releases | Changed manifest, then its local-source consumers | [Development operations](./operations/development.md) | Refresh lock closure, check locks, test a direct consumer |

The repository convention is deterministic, network-free unit tests under `tests/unit_tests/` and networked contracts under `tests/integration_tests/`; unaccepted pytest warnings fail the suite. Follow the owning package's actual layout and Make targets—several partner packages use `tests/` directly. See the [Testing Guide](./testing/testing-guide.md) for focused routes.

## Package boundaries and compatibility

`deepagents` is the reusable SDK; ACP adapts a Deep Agents graph to the Agent Client Protocol; `deepagents-code` is the terminal coding-agent product launched by `dcode`; Talon is the experimental local host for long-running channels and schedules; `deepagents-evals` owns evaluation and Harbor integration; partner packages provide provider or sandbox integrations.

The following is **published package metadata**: constraints that an installer sees, rather than checkout resolution.

| Distribution / owner | Manifest version and command | Published compatibility important to routing |
| --- | --- | --- |
| SDK: `libs/deepagents/` | `deepagents` 0.7.44; applications construct agents with `create_deep_agent` | Python `>=3.11,<4.0` |
| dcode: `libs/code/` | `deepagents-code` 0.2.16; `dcode` and `deepagents-code` invoke `deepagents_code:cli_main` | Python `>=3.14,<3.15`; exact `deepagents==0.7.44` |
| ACP: `libs/acp/` | `deepagents-acp` 0.1.0 | Python `>=3.11,<4.0`; `deepagents` plus Agent Client Protocol `>=1.0.0,<2.0.0` |
| Talon: `libs/talon/` | `deepagents-talon` 0.1.2; `deepagents-talon` invokes `deepagents_talon.__main__:main` | Python `>=3.14,<3.15`; `deepagents>=0.7.44` and `deepagents-code>=0.2.16,<1.0.0` |
| Evals: `libs/evals/` | `deepagents-evals` 0.0.1; `deepagents-evals` invokes `deepagents_evals.cli:main` | Python `>=3.14,<3.15`; includes `deepagents>=0.7.32` and `deepagents-code>=0.2.1` |
| Partners: `libs/partners/{daytona,modal,runloop,vercel}/` | Daytona 0.0.9, Modal 0.0.8, Runloop 0.0.7, Vercel 0.0.2 | Python `>=3.11,<4.0`; each requires `deepagents>=0.7.44,<0.8.0` |
| QuickJS: `libs/partners/quickjs/` | `langchain-quickjs` 0.4.0 | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` |

If dcode needs new SDK functionality, raise its exact `deepagents==` pin in the feature PR rather than at release time. Talon maps SDK and dcode siblings as editable sources; partners map the SDK; evals maps dcode, SDK, and QuickJS. This makes sibling edits visible during checkout development, but it does not alter wheel metadata: successful checkout resolution is not proof that a released installation resolves.

Talon history embedding adapters and MongoDB/PostgreSQL support are optional extras, not base-host dependencies. Its mutually exclusive `media` and `media-cpu` extras select normal versus CPU-index PyTorch resolution; on Linux, `media-cpu` uses the explicit CPU PyTorch index. See [Talon Runtime Integration](./integrations/talon.md) for runtime behavior.

## Manifest and lockfile changes

Keep these layers separate:

1. **Published metadata**: `[project]` requirements, extras, and `requires-python` define downstream resolution.
2. **Checkout wiring**: `[tool.uv.sources]` maps a dependency to a sibling path for repository development; it is not wheel metadata.
3. **Generated resolution**: package-local `uv.lock` records concrete development and CI resolution. Regenerate it with `uv`; do not hand-edit it.

After a manifest change, refresh the changed package and every transitive reverse consumer that uses it as a local `uv` path source:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
```

The refresher computes that closure and locks each affected package with the checker-selected interpreter, printing each `uv.lock` to commit. Then use the checker with no paths for CI-equivalent coverage, or give touched paths for a narrow check:

```bash
python .github/scripts/checks/check_lockfiles_pre_commit.py
```

With paths, the checker checks only packages those paths touch; it does not calculate reverse consumers. With no arguments, it discovers every package lockfile, as the reusable CI workflow does. For stale locks it prints an executable non-check `uv lock` repair command. Its targeted interpreter selection is Python 3.14 for ACP, dcode, evals, and Talon and 3.12 for other packages. The `libs/Makefile` fan-out maps only dcode, evals, and Talon to 3.14, so `make -C libs lock-check` is not CI-equivalent for ACP.

For focused validation, ACP and Talon `make test` disable network sockets while allowing Unix sockets; Talon first runs WhatsApp bridge Node tests. dcode's unit-test target has the same socket restriction, while `make integration_test` runs the integration-test directory without it.

## Release handoff

The release manifest has separate baselines for `deepagents` 0.7.44, `deepagents-acp` 0.1.0, `deepagents-code` 0.2.16, `deepagents-talon` 0.1.2, Daytona 0.0.9, Modal 0.0.8, Runloop 0.0.7, Vercel 0.0.2, and QuickJS 0.4.0. `deepagents-evals` is independently versioned in its own manifest but is not a release-please component. These baselines are release state, not installer requirements.

Release Please analyzes conventional commits on `main` and creates or updates a separate draft release PR per managed package. Let it refresh the PR and lockfiles, review the generated changelog and curated notes, and merge only after required checks pass. Merging the release PR triggers pre-release checks, PyPI publication, and the GitHub release. See [Development operations](./operations/development.md) and `.github/RELEASING.md` for release gates, fan-out, recovery, and note curation.

Before submitting a focused change:

1. Inspect the owner package's instructions, manifest, Makefile, source, and nearest behavioral test.
2. Run `uv sync --all-groups`, make the smallest ownership-boundary change, and run the focused target plus `make lint`.
3. For manifest changes, review wheel requirements separately from `uv` source wiring, refresh the reverse-consumer lock closure, and test an immediate compatibility consumer.
4. Follow the linked architecture, integration, operations, or testing page rather than broadening the patch by guesswork.
