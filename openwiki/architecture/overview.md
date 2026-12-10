---
type: architecture overview
title: Repository Architecture Overview
description: Package ownership, published dependency contracts, checkout-only uv source substitutions, and reverse local-source lockfile closure for the Deep Agents monorepo. Covers the released Deep Agents 0.7.45 SDK, dcode's retained 0.7.44 pin, and product runtime ownership.
tags: [architecture, monorepo, python, dependencies, lockfiles, evaluations]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-06T08:03:37.745Z
sources:
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-4c41a6c51a9e496667b5b5ae
    resource: repo://.github/scripts/tests/checks/test_refresh_lockfiles.py
  - id: openwiki-source-5e59f90a38f5bdf9ed76984b
    resource: repo://.release-please-manifest.json
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-68ae2141dbec1e0915410ac3
    resource: repo://libs/ARCHITECTURE.md
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-c9abc2e44d0ff92f3de72601
    resource: repo://libs/deepagents/CHANGELOG.md
  - id: openwiki-source-12de7d0f2ea1a44c1da4a0d9
    resource: repo://libs/deepagents/deepagents/_version.py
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
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-53519f36c67aac364a6d2521
    resource: repo://libs/talon/deepagents_talon/history/backends.py
  - id: openwiki-source-e9ddf7c97f6606da7c08b9bd
    resource: repo://libs/talon/deepagents_talon/history/checkpoints.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-267468fe937003d4716fe6c2
    resource: repo://libs/talon/deepagents_talon/tool_approvals.py
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-fdd0c2c3830b8e9a88502a57
    resource: repo://libs/talon/README.md
generated: { by: "openwiki/0.4.2", at: "2026-12-06T08:03:37.745Z" }
---

# Repository Architecture Overview

This is an independently versioned Python monorepo rather than one deployable application. The `deepagents` SDK is the reusable graph-construction layer; ACP, dcode, Talon, evals, and the partner packages are independently installable consumers or integrations. Read a package's `[project]` metadata as its **published wheel contract**. Read `[tool.uv.sources]` as **checkout-only resolution wiring**: a local path, including an editable path, does not alter wheel metadata delivered to an installer.

Related: [Source Map](./source-map.md), [ACP integration](../integrations/acp.md), [sandbox partners](../integrations/sandbox-partners.md), [Development and Release Operations](../operations/development.md), [Quickstart](../quickstart.md), and [Run Evals](../workflows/run-evals.md).

## Package ownership and public surfaces

| Distribution | Python contract | Responsibility and entry point |
| --- | --- | --- |
| `deepagents` `0.7.45` | `>=3.11,<4.0` | Reusable, opinionated harness over LangChain `create_agent()` and LangGraph. `create_deep_agent()` is the construction boundary for middleware, backends, skills, memory, profiles, and delegation. |
| `deepagents-acp` `0.1.0` | `>=3.11,<4.0` | Agent Client Protocol integration. It publishes a dependency on `deepagents` and substitutes the sibling SDK while developing in this repository. |
| `deepagents-code` / `dcode` `0.2.16` | `>=3.14,<3.15` | Terminal coding-agent product. Both `deepagents-code` and `dcode` scripts invoke `deepagents_code:cli_main`. |
| `deepagents-talon` `0.1.2` | `>=3.14,<3.15` | Experimental local host for long-running channels, schedules, and an agent runtime. `deepagents-talon` invokes `deepagents_talon.__main__:main`. |
| `deepagents-evals` `0.0.1` | `>=3.14,<3.15` | Evaluation suite and Harbor integration. `deepagents-evals` invokes `deepagents_evals.cli:main`. |
| `langchain-daytona`, `langchain-modal`, `langchain-runloop`, `langchain-vercel-sandbox` | `>=3.11,<4.0` | Optional sandbox integrations. |
| `langchain-quickjs` | `>=3.11,<4.0` | JavaScript REPL middleware integration. |

Deep Agents is not another agent runtime: LangGraph supplies graph execution, checkpoints, streaming, and interrupts; LangChain supplies the agent loop; the SDK configures that loop through `create_deep_agent()`. Consequently, product packages should consume SDK construction seams rather than recreate a partial graph.

```mermaid
flowchart TD
  SDK["deepagents SDK"]
  ACP["deepagents-acp"]
  Dcode["deepagents-code or dcode"]
  Talon["deepagents-talon"]
  Evals["deepagents-evals"]
  QuickJS["langchain-quickjs"]
  Partners["Daytona Modal Runloop Vercel"]
  LangChain["LangChain create_agent"]
  LangGraph["LangGraph runtime"]

  ACP -->|"wheel dependency"| SDK
  Dcode -->|"exact SDK pin"| SDK
  Dcode -->|"wheel dependency"| ACP
  Dcode -->|"wheel dependency"| QuickJS
  Dcode -->|"optional extras"| Partners
  Talon -->|"published requirements"| SDK
  Talon -->|"published requirements"| Dcode
  Evals -->|"published requirements"| SDK
  Evals -->|"published requirements"| Dcode
  Evals -->|"published requirement"| QuickJS
  QuickJS -->|"published range"| SDK
  Partners -->|"published range"| SDK
  SDK --> LangChain
  LangChain --> LangGraph

  ACP -. "uv editable source" .-> SDK
  Dcode -. "uv editable sources" .-> SDK
  Dcode -. "uv editable sources" .-> ACP
  Dcode -. "uv editable sources" .-> Partners
  Talon -. "uv editable sources" .-> SDK
  Talon -. "uv editable sources" .-> Dcode
  Evals -. "uv source" .-> Dcode
  Evals -. "uv editable sources" .-> SDK
  Evals -. "uv editable source" .-> QuickJS
```

*Solid edges are installer-visible wheel metadata; dotted edges are local substitutions used by `uv` in this checkout.*

## Published contracts versus local substitutions

ACP publishes an unbounded `deepagents` requirement together with `agent-client-protocol>=1.0.0,<2.0.0`; it has exactly one checkout substitution, the editable sibling SDK. Therefore ACP's local SDK checkout is not a version constraint on an external ACP installation.

The SDK's published project metadata, importable version module, release manifest, and changelog baseline all identify the current release as `0.7.45`. Dcode nevertheless publishes `deepagents==0.7.44`, alongside `deepagents-acp>=0.1.0,<1.0.0` and `langchain-quickjs>=0.4.0,<0.5.0`. Thus an external dcode installation is contractually pinned to the released `0.7.44` SDK rather than `0.7.45`; a sibling checkout resolving `../deepagents` is not release-compatibility evidence. Raise dcode's exact pin only in the change that intentionally adopts and validates the newer SDK release. Dcode publishes sandbox providers as optional extras (`daytona`, `modal`, `runloop`, and `vercel`, among others), while its `quickjs` extra is deliberately empty because QuickJS is already a normal dependency. Its `uv` configuration substitutes the SDK, ACP, and all five in-repository partner distributions editable for checkout work.

Talon publishes lower-bound requirements `deepagents>=0.7.44` and `deepagents-code>=0.2.16,<1.0.0`, but its checkout maps those two siblings editable. Its optional extras add local, Voyage, or OpenAI-compatible semantic history; MongoDB or PostgreSQL persistence; OpenShell; and media support. `media` and `media-cpu` conflict. On Linux, `media-cpu` resolves `torch` and `torchaudio` from the explicit `pytorch-cpu` index.

All five partner distributions publish `deepagents>=0.7.44,<0.8.0` and use an editable sibling SDK source while checked out. That common published range—not the sibling mapping—is the compatibility contract for an external user.

### Evals is a consumer of both SDK and product source

Evals publishes relatively broad requirements: `deepagents>=0.7.32`, `deepagents-code>=0.2.1`, and `langchain-quickjs>=0.3.3`. In this checkout it resolves the SDK and QuickJS from editable siblings, but resolves dcode from `../code` **without** `editable = true`. The latter is still a local path substitution, so it is part of lockfile propagation even though the installed local dcode package is not editable.

This separation is intentional: evals exercises a product-level dcode dependency alongside direct SDK behavior and QuickJS tooling, while its published package must remain installable against compatible released distributions. See [Run Evals](../workflows/run-evals.md) for behavioral, Harbor, and unified evaluation operations rather than treating its local sources as a runtime deployment topology.

## Reverse lockfile-consumer topology

Each package-local `uv.lock` is a generated development/CI resolution, not another dependency manifest. The refresh helper discovers directories with package `Makefile`s (plus example projects), parses every `[tool.uv.sources]` path, starts with the changed manifest owners, and repeatedly adds packages whose source paths target an already-stale directory. It deliberately considers every local path source, not the `editable` flag. It then runs `uv lock --directory <package> --python <policy version>` for the sorted closure and stops on the first failed resolution.

```mermaid
flowchart TD
  Changed["Changed pyproject.toml"] --> Owner["Owning package directory"]
  Owner --> Sources["Read all local uv source paths"]
  Sources --> Consumers["Add reverse consumers"]
  Consumers --> FixedPoint{"Any new consumer"}
  FixedPoint -->|"yes"| Sources
  FixedPoint -->|"no"| Resolve["Run uv lock for each directory"]
  Resolve --> Commit["Commit every changed uv.lock"]
```

*The closure is computed from local source paths to a fixed point; editable and non-editable substitutions are equally relevant.*

For the current library topology, direct local-source consumers are:

| Changed source package | Direct local consumers | Important transitive result |
| --- | --- | --- |
| `libs/deepagents` | ACP, dcode, Talon, evals, all five partners, and the async-subagent-server and llm-wiki examples | Dcode's consumers are then also included. |
| `libs/acp` | dcode | No additional library consumer currently follows dcode through ACP alone. |
| `libs/code` | Talon and evals | A dcode manifest edit refreshes dcode itself plus Talon and evals; evals remains included despite its non-editable dcode source. |
| `libs/partners/quickjs` | dcode and evals | Both direct consumers are refreshed. |
| A Daytona, Modal, Runloop, or Vercel partner | dcode | The provider package is also a dcode checkout source even though the dcode wheel exposes it only through an extra. |

### SDK 0.7.45 manifest closure

For a change to `libs/deepagents/pyproject.toml`, the refresh helper's fixed point contains the SDK owner plus every package or example that maps a local source path to it. The sorted closure is `examples/async-subagent-server`, `examples/llm-wiki`, `libs/acp`, `libs/code`, `libs/deepagents`, `libs/evals`, `libs/partners/daytona`, `libs/partners/modal`, `libs/partners/quickjs`, `libs/partners/runloop`, `libs/partners/vercel`, and `libs/talon`. No additional package enters through dcode: its two local consumers, Talon and evals, already directly source the SDK. The helper prints one `<directory>/uv.lock` path for each successfully refreshed member; a failed `uv lock` raises immediately, so later members are not refreshed.

Run the refresh from the repository root and pass manifest paths, not guessed lockfiles:

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/deepagents/pyproject.toml
```

The resolver policy is Python 3.14 for ACP, dcode, evals, and Talon, and Python 3.12 for other discovered directories. The companion check script is narrower: when paths are supplied it validates only directly touched package directories, so use it after refreshing the closure and ensure the generated locks are committed.

```bash
python .github/scripts/checks/refresh_lockfiles.py libs/code/pyproject.toml
python .github/scripts/checks/check_lockfiles_pre_commit.py libs/code/pyproject.toml
```

## Talon as a product-level SDK and dcode consumer

Talon is an alpha local host, not a multi-tenant security boundary. It owns a single event loop for channel adapters, cron scheduling, and an agent runtime. The command builds environment-derived configuration and assistant state, selects requested or enabled WhatsApp, Telegram, Discord, and Slack adapters, then starts a host. `--once` starts and stops that same host; `mcp` and `pairing` are separate management commands.

Without `DEEPAGENTS_TALON_MODEL` or `AGENT_MODEL`, Talon selects `EchoAgentRuntime` for bootstrap and channel-wiring smoke tests. With a model, it opens the configured sandbox, separate checkpoint and history contexts, wraps the checkpointer in `ConversationSaver`, loads MCP tools, and constructs `DeepAgentRuntime`. A sandbox startup failure exits instead of silently reverting shell and filesystem tools to the host.

At startup, `DeepAgentRuntime` resolves subagents and an assistant-local approval snapshot, then composes one Deep Agents graph around Talon's backend, model/progress middleware, approval interrupts, dcode hooks, delegation, optional summarization, memory, skills, MCP middleware, and its checkpointer. The active approval snapshot remains fixed for an invocation. Checkpoints and history are separately selected stores: `ConversationSaver` persists the checkpoint before archive revisions, so archive failure is retryable but not transactional across the stores. History archives are namespaced by assistant and can use a trusted entry-point backend for an otherwise unsupported scheme.

Sandboxing moves shell and filesystem work only. MCP tools, web work, channel transport, and media handling remain host-side; approvals and pairing are operator controls rather than isolation. Keep Talon's state and MCP configuration outside an agent-editable workspace, and run it only with credentials and host access appropriate to the most privileged enabled integration.

## Safe change checklist

- Change `[project]` requirements or an exact pin as public API metadata; never infer release compatibility from an editable checkout.
- For evals changes, preserve the distinction between its direct published SDK/dcode/QuickJS requirements and its editable versus non-editable local sources.
- After every manifest edit, run the refresh helper on that manifest, review its full reverse-consumer closure, and commit all changed `uv.lock` files.
- Use Python 3.14 for ACP, dcode, evals, and Talon lock resolution; let the helper choose the policy for other directories.
- When dcode requires newer SDK behavior, raise its exact `deepagents==` pin in the same change.
- For Talon lifecycle, storage, MCP, or sandbox changes, test both the no-model bootstrap path and a model-backed construction path; do not describe sandboxing as host or tenant isolation.
