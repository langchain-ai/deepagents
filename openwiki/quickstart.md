---
type: maintainer routing guide
title: Repository Quickstart
description: Route a Deep Agents monorepo change to the package that owns it, its focused validation, and the correct compatibility, lockfile, and release handoff for SDK 0.7.45.
tags: [deepagents, maintenance, skills, dependencies, lockfiles, releases, testing]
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
  - id: openwiki-source-fa3e3af42f9e8d6ed58a473e
    resource: repo://.github/workflows/check_lockfiles.yml
  - id: openwiki-source-5e59f90a38f5bdf9ed76984b
    resource: repo://.release-please-manifest.json
  - id: openwiki-source-8037e2358a2c4f9b2c722a11
    resource: repo://AGENTS.md
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-66cf9d0832d3cb55bec2b5ed
    resource: repo://libs/deepagents/deepagents/middleware/skills.py
  - id: openwiki-source-0f308f1610986e2f3ed6d53c
    resource: repo://libs/deepagents/Makefile
  - id: openwiki-source-478a579b56d29c6928ec2320
    resource: repo://libs/deepagents/pyproject.toml
  - id: openwiki-source-af7d596fe143aa3ae75423b0
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_skills_middleware.py
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-f2bb883b9cbec377de535c00
    resource: repo://libs/evals/pyproject.toml
  - id: openwiki-source-23775c3de52f3ab95a13cb8b
    resource: repo://README.md
generated: { by: "openwiki/0.4.2", at: "2026-12-06T08:03:37.745Z" }
---

# Repository Quickstart

This is a monorepo of independently versioned packages, not a root Python project. Start in the package that owns the behavior: its `pyproject.toml` is its published contract, its `Makefile` is its command authority, and its nearest behavioral test is the first validation target. For topology, see [Repository Architecture Overview](./architecture/overview.md); for the complete operational procedure, see [Development and Release Operations](./operations/development.md).

```bash
cd libs/deepagents
uv sync --all-groups
make test
make lint
```

Use `uv` for interpreters, environments, and dependency resolution. It provisions the package's required interpreter, so do not install or pin one repository-wide. Run `make help` in the owning package before selecting a target.

## Route the change

| Change concerns… | Start here | Read next | First validation |
| --- | --- | --- | --- |
| SDK graph assembly, middleware, backends, filesystem tools, permissions, subagents, or skills | `libs/deepagents/` | [Architecture overview](./architecture/overview.md) | Focused `tests/unit_tests/` file, then `make lint` |
| **Skills source, metadata, labels, precedence, reload, or prompt injection** | `libs/deepagents/deepagents/middleware/skills.py` | [Subagents and Skills](./concepts/subagents-skills.md) for runtime and authority semantics | `make test TEST_FILE=tests/unit_tests/middleware/test_skills_middleware.py` |
| dcode CLI/TUI, workspace policy, approvals, MCP, sessions, models, or costs | `libs/code/` | [Build a Deep Agent](./workflows/build-a-deep-agent.md) | Package-focused test, then `make lint` |
| ACP graph-to-protocol translation or dcode ACP mode | `libs/acp/`; inspect dcode if it launches ACP | [Architecture overview](./architecture/overview.md) | Owning package's focused test and lint target |
| Talon channels, host lifecycle, schedules, detached work, history, or media | `libs/talon/` | [Architecture overview](./architecture/overview.md) | Owning package's focused test and lint target |
| Harbor definitions, behavioral evaluation, reports, replay, or LangSmith tracing | `libs/evals/` | [Testing Guide](./testing/testing-guide.md) | Socket-restricted focused unit test before a credentialed run |
| Provider or sandbox integration | `libs/partners/<provider>/` | [Architecture overview](./architecture/overview.md) | `make help`, then the owner's focused target |
| Dependency ranges, Python support, extras, local sources, locks, or release metadata | Changed `pyproject.toml`, then reverse local-source consumers | [Development and Release Operations](./operations/development.md) | Refresh the lock closure, check locks, and test a direct consumer |

The normal convention is deterministic, network-free tests in `tests/unit_tests/` and networked contracts in `tests/integration_tests/`; unaccepted pytest warnings fail the suite. Follow the owner's actual layout and Makefile. In particular, the SDK `make test` disables network sockets, and tests mirror source layout, so the skills middleware belongs with `tests/unit_tests/middleware/test_skills_middleware.py`.

## Skills change handoff

`SkillsMiddleware` is the owner for backend-loaded skills and progressive prompt disclosure. A source can be a skills registry or one skill directory. Sources load in order and a later skill with the same name replaces an earlier one; loaded metadata is cached per thread until `skills_metadata` is reset to `None`.

Use a bare source path when its display name is unambiguous; use a `(path, label)` pair when two sources need distinct names. Bare paths derive a label from their leaf, except `built_in_skills` becomes "Built-in" and a `skills` leaf derives its label from its parent. The focused test file covers single-skill and registry discovery, source labels, precedence, parsing failures, prompt rendering, and reload behavior. Keep changes to tool disclosure and authority semantics aligned with [Subagents and Skills](./concepts/subagents-skills.md): exposing instructions or a tool schema does not itself grant filesystem access, approval, credentials, or authority.

## Compatibility and manifest handoff

`deepagents` is the reusable SDK. The current published SDK version is `0.7.45`, supports Python `>=3.11,<4.0`, and exposes `create_deep_agent` as the application construction entry point. `deepagents-code` remains version `0.2.16`, requires Python `>=3.14,<3.15`, and publishes the exact dependency `deepagents==0.7.44`. A local editable sibling source can make newer SDK source visible in a checkout; it does not change the wheel dependency received by users. If dcode needs new SDK behavior, bump its exact SDK pin in the same feature PR.

Keep three layers separate:

1. **Published metadata:** `[project]` requirements, extras, and `requires-python` are the downstream compatibility contract.
2. **Checkout wiring:** `[tool.uv.sources]` maps sibling paths for local development only.
3. **Generated resolution:** each `uv.lock` records concrete development and CI resolution; regenerate with `uv`, never by hand.

After a manifest edit, refresh the changed package **and every transitive reverse consumer** that references it through a local `uv` path source:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/deepagents/pyproject.toml
python .github/scripts/checks/check_lockfiles_pre_commit.py
```

The refresh helper computes that closure and runs `uv lock` with Python 3.14 for ACP, dcode, evals, and Talon, and Python 3.12 for other packages. By contrast, the checker with path arguments examines only directly named package owners; without arguments—the CI route—it checks every discovered package and prints a repair command if a lock is stale. See [Development and Release Operations](./operations/development.md) for the current consumer graph and generated-lock procedure.

## Release handoff

Release-please tracks separate release baselines for Deep Agents `0.7.45`, ACP `0.1.0`, dcode `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. The manifest is automation-owned; do not edit an existing baseline manually.

On `main`, release-please creates or refreshes a distinct draft release PR for each managed component from conventional commits. Wait for its lockfile refresh, review the generated changelog and release notes, and merge only after required checks pass; merging triggers publishing and the GitHub release. Use [Development and Release Operations](./operations/development.md) for the runbook and `.github/RELEASING.md` for release gates.

## Before submitting

1. Inspect the owner package's manifest, Makefile, source, and nearest behavioral test.
2. Run `uv sync --all-groups`, make the smallest owner-boundary change, then run the focused test and `make lint`.
3. For metadata changes, assess published requirements separately from `uv` sources, refresh the reverse-consumer lock closure, and test an immediate consumer.
4. Use the linked concept, architecture, operations, and testing pages for system semantics and full validation detail rather than widening a patch by guesswork.
