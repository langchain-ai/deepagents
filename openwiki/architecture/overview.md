---
type: architecture overview
title: Repository Architecture Overview
description: Package ownership, published compatibility contracts, checkout-only dependency substitutions, lockfile propagation, and managed-release control flow for the Deep Agents monorepo.
tags: [architecture, monorepo, python, dependencies, releases]
verified:
  - by: openwiki/0.4.2
    at: 2026-11-29T08:04:04.517Z
sources:
  - id: openwiki-source-9a1c436646ef8c4f6dde787a
    resource: repo://.github/RELEASING.md
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-46fa34397e41ebf7491c7359
    resource: repo://.github/workflows/release-please.yml
  - id: openwiki-source-4d1d392666be6dfdd7a91a2e
    resource: repo://.github/workflows/release.yml
  - id: openwiki-source-5e59f90a38f5bdf9ed76984b
    resource: repo://.release-please-manifest.json
  - id: openwiki-source-ffc41789c892ca61e2829a4c
    resource: repo://libs/acp/deepagents_acp/server.py
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-68ae2141dbec1e0915410ac3
    resource: repo://libs/ARCHITECTURE.md
  - id: openwiki-source-4d4186e9d62fb4abe495cdd0
    resource: repo://libs/code/deepagents_code/acp.py
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-478a579b56d29c6928ec2320
    resource: repo://libs/deepagents/pyproject.toml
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
  - id: openwiki-source-fdd0c2c3830b8e9a88502a57
    resource: repo://libs/talon/README.md
  - id: openwiki-source-482fa4ca84f42b04ba025fc1
    resource: repo://release-please-config.json
generated: { by: "openwiki/0.4.2", at: "2026-11-29T08:04:04.517Z" }
---

# Repository Architecture Overview

This is an independently versioned Python monorepo, not a single deployable service. The reusable `deepagents` SDK is the center; ACP is the protocol bridge, dcode is the terminal product, Talon is an experimental local host, evals is the evaluation suite, and the partner distributions are optional integrations. A package's `[project]` dependencies and extras are the downstream installer contract. `[tool.uv.sources]` is a checkout-resolution mechanism only: in particular, `editable = true` is not a promise made by a published wheel.

Related: [source map](./source-map.md), [middleware stack](./middleware-stack.md), [ACP](../integrations/acp.md), [Talon](../integrations/talon.md), [development](../operations/development.md), [quickstart](../quickstart.md), and [testing guide](../testing/testing-guide.md).

## Package roles and compatibility contracts

| Distribution | Source version | Python contract | Role and entry point |
| --- | --- | --- | --- |
| `deepagents` | `0.7.43` | `>=3.11,<4.0` | Reusable agent harness; `create_deep_agent()` is the public assembly boundary. |
| `deepagents-acp` | `0.1.0` | `>=3.11,<4.0` | Agent Client Protocol bridge. |
| `deepagents-code` / `dcode` | `0.2.16` | `>=3.14,<3.15` | Terminal coding-agent product; both script names invoke `deepagents_code:cli_main`. |
| `deepagents-talon` | `0.1.2` | `>=3.14,<3.15` | Experimental local host for channels, schedules, and agent lifecycle; `deepagents-talon` starts it. |
| `deepagents-evals` | `0.0.1` | `>=3.14,<3.15` | Evaluation suite and Harbor integration; `deepagents-evals` starts its CLI. |
| `langchain-daytona`, `langchain-modal`, `langchain-runloop` | `0.0.9`, `0.0.8`, `0.0.7` | `>=3.11,<4.0` | Optional sandbox integrations. |
| `langchain-vercel-sandbox`, `langchain-quickjs` | `0.0.2`, `0.4.0` | `>=3.11,<4.0` | Optional Vercel Sandbox integration and JavaScript REPL middleware. |

Deep Agents is an opinionated harness over LangChain `create_agent()` and the LangGraph runtime, rather than a separate runtime. `create_deep_agent()` assembles middleware, backends, skills, memory, profiles, and delegation. Ordinary task-tool subagents are distinct from `AsyncSubAgent` specifications, which are handled by separate middleware for asynchronous or remote work.

```mermaid
flowchart TD
  SDK["deepagents SDK"]
  ACP["deepagents-acp"]
  Dcode["deepagents-code"]
  Talon["deepagents-talon"]
  Evals["deepagents-evals"]
  QuickJS["langchain-quickjs"]
  Partners["Daytona Modal Runloop Vercel"]
  LangChain["LangChain create_agent"]
  LangGraph["LangGraph runtime"]

  ACP -->|"published"| SDK
  Dcode -->|"exact pin"| SDK
  Dcode -->|"published"| ACP
  Dcode -->|"published"| QuickJS
  Dcode -->|"optional extras"| Partners
  Talon -->|"published floors"| SDK
  Talon -->|"published floor"| Dcode
  Evals -->|"published floors"| SDK
  Evals -->|"published floors"| Dcode
  Evals -->|"published floor"| QuickJS
  QuickJS -->|"published range"| SDK
  Partners -->|"published range"| SDK
  SDK --> LangChain
  LangChain --> LangGraph

  ACP -. "uv editable" .-> SDK
  Dcode -. "uv editable" .-> SDK
  Dcode -. "uv editable" .-> ACP
  Dcode -. "uv editable" .-> Partners
  Talon -. "uv editable" .-> SDK
  Talon -. "uv editable" .-> Dcode
  Evals -. "uv source" .-> SDK
  Evals -. "uv source" .-> Dcode
  Evals -. "uv editable" .-> QuickJS
```

*Solid edges are wheel metadata visible to an installer. Dotted edges are local `uv` source substitutions used only while resolving this checkout.*

### Compatibility floors, pins, and extras

Dcode declares `deepagents==0.7.43`, `deepagents-acp>=0.1.0,<1.0.0`, and `langchain-quickjs>=0.4.0,<0.5.0`. Its exact SDK pin is a compatibility assertion: increase it in the change that first needs newer SDK behavior, because an editable checkout can otherwise conceal an inadequate PyPI requirement. ACP deliberately declares `deepagents` without a version constraint.

Talon declares `deepagents>=0.7.42` and `deepagents-code>=0.2.15,<1.0.0`. Evals has lower bounds of `deepagents>=0.7.32`, `deepagents-code>=0.2.1`, and `langchain-quickjs>=0.3.3`. Every partner distribution declares `deepagents>=0.7.42,<0.8.0` and Python `>=3.11,<4.0`, while mapping the SDK sibling editable in checkout development.

Dcode's sandbox extras select Daytona, Modal, Runloop, and Vercel packages; its `quickjs` extra remains empty for compatible install commands because QuickJS is a normal dependency. Talon extras select semantic history, remote persistence, OpenShell, and media implementations. `media` and `media-cpu` conflict; on Linux the latter resolves `torch` and `torchaudio` from the explicit `pytorch-cpu` index.

The checkout graph intentionally differs from the published graph:

- ACP substitutes only the SDK sibling, editable.
- Dcode substitutes the SDK, ACP, and all five partner siblings, editable, including optional sandbox providers.
- Evals substitutes SDK and QuickJS editable, but its dcode source is deliberately non-editable.
- Talon substitutes its direct SDK and dcode siblings editable.

## Runtime ownership boundaries

The SDK owns harness composition, not ACP transport or product policy. `AgentServerACP` accepts either a compiled graph or a factory receiving `AgentSessionContext`; ACP retains session-specific working directory, mode, model, MCP configuration, cancellation, and command allowances. Dcode's ACP adapter is deliberately above this generic translation: Auto mode writes trusted approval state, attaches prompt metadata to the final user message, and supplies CLI context to the graph.

Talon is a single-operator, single-event-loop local host for channel adapters, cron scheduling, and agent lifecycle, not a multi-tenant containment boundary. Selecting a sandbox moves shell and filesystem work to that provider; startup failure exits rather than silently reverting to host execution. MCP and web tools, channel-media handling, skills, and memory remain host-side. Therefore, neither sandboxing nor channel approval prompts supplies complete isolation or authorization.

Talon selects SQLite, PostgreSQL, MongoDB, or a trusted entry-point checkpoint backend by URI. Checkpoint persistence and conversation-history persistence are separate; remote checkpoint thread IDs are not automatically namespaced by assistant. Its assistant-local `tools.json` maps exact tool names to approval booleans. Updates use compare-and-swap, active work keeps a policy snapshot, and an invalid file fails closed when the next invocation loads it.

## Managed releases and artifact integrity

Release Please manages separate draft release PRs for the SDK, ACP, dcode, Talon, and five partner distributions. Evals is not Release Please-managed, although it is an available manual release target. Release Please is configured not to create GitHub releases itself; merging a managed release PR triggers the repository release workflow, which publishes PyPI artifacts and creates the GitHub release.

The release manifest is a released-version baseline, not dependency metadata. It currently records SDK `0.7.43`, ACP `0.1.0`, dcode `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. Adding a managed distribution requires both a Release Please package configuration and a manifest baseline; evals intentionally has neither.

Release detection requires a `release(<component>): <version>` commit message and that component's changed `CHANGELOG.md`. The release workflow resolves a package directory and a specific release SHA, verifies that its `pyproject.toml` declares the requested version, then builds from that SHA. This preserves the operational invariant that PyPI artifact bytes and the resulting GitHub tag describe the same source tree; the workflow rejects an already-published package version rather than overwriting it.

## Lockfile propagation

Each package-local `uv.lock` is a generated concrete development and CI resolution, not another package manifest. The refresh helper starts with changed manifests, reads every package's `[tool.uv.sources]` path, and computes reverse consumers to a fixed point. It does not inspect `editable`, so evals remains a consumer of a dcode manifest change despite its non-editable dcode source.

```mermaid
flowchart TD
  Changed["Changed pyproject.toml"] --> Owner["Owning package"]
  Owner --> Scan["Read uv source paths"]
  Scan --> Direct["Add reverse consumers"]
  Direct --> Repeat["Repeat until no new consumers"]
  Repeat --> Lock["Run uv lock per package"]
  Lock --> Commit["Commit changed uv.lock files"]
```

*The refresh closure is based on all local path sources, including non-editable substitutions.*

An SDK manifest change propagates to ACP, dcode, evals, Talon, and all five partners, then to their consumers. A dcode manifest change propagates to dcode, Talon, and evals. Run the helper from the repository root rather than choosing locks manually:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/deepagents/pyproject.toml
```

For a dcode-only manifest change, pass `libs/code/pyproject.toml`. The helper locks ACP, dcode, evals, and Talon with Python 3.14, and other discovered lock-owning directories with Python 3.12. Review wheel requirements separately from source substitutions and commit every resulting lockfile.

## Safe change checklist

- Treat a requirement range or exact pin as a public compatibility contract, never as an inference from local editable resolution.
- When dcode begins to rely on newer SDK behavior, update its exact `deepagents==` pin in the same change.
- When changing any manifest, refresh the complete reverse-local-source closure with the selected lock interpreter and commit every changed `uv.lock`.
- Keep dcode's Auto-mode approval and CLI policy in its adapter; do not move product behavior into generic ACP translation.
- Treat Talon sandboxing and approval prompts as operational controls rather than a tenant-security boundary; run the affected persistence, lifecycle, or policy tests when changing them.
- For a managed release, review the package-specific draft release PR and changelog, and ensure source metadata and the Release Please baseline agree. For manual recovery, release the explicitly validated SHA rather than rebuilding an unpinned branch tip.
