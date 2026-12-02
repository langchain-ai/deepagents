---
type: architecture overview
title: Repository Architecture Overview
description: Package ownership, published compatibility contracts, checkout-only dependency substitutions, and release and lockfile control flow for the Deep Agents monorepo. It distinguishes wheel metadata, generated locks, and released-version baselines, including the automated dcode SDK-pin update.
tags: [architecture, monorepo, python, dependencies, releases, talon]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-02T08:05:04.744Z
sources:
  - id: openwiki-source-9a1c436646ef8c4f6dde787a
    resource: repo://.github/RELEASING.md
  - id: openwiki-source-9d81aa681a56a98960013750
    resource: repo://.github/scripts/checks/check_lockfiles_pre_commit.py
  - id: openwiki-source-3cf9b023d0ac578794148a01
    resource: repo://.github/scripts/checks/refresh_lockfiles.py
  - id: openwiki-source-0e2f8f3ef1c6d8452a906e09
    resource: repo://.github/workflows/bump_code_sdk_pin.yml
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
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-fdd0c2c3830b8e9a88502a57
    resource: repo://libs/talon/README.md
  - id: openwiki-source-482fa4ca84f42b04ba025fc1
    resource: repo://release-please-config.json
generated: { by: "openwiki/0.4.2", at: "2026-12-02T08:05:04.744Z" }
---

# Repository Architecture Overview

This is an independently versioned Python monorepo, not a single deployable service. The reusable `deepagents` SDK is the center; ACP is the protocol bridge, dcode is the terminal product, Talon is an experimental local host, evals is the evaluation suite, and partner distributions are optional integrations. A package's `[project]` dependencies and extras are the downstream installer contract. `[tool.uv.sources]` is checkout-resolution wiring only: in particular, `editable = true` is not a promise made by a published wheel.

Related: [source map](./source-map.md), [ACP](../integrations/acp.md), [GitHub Action](../integrations/github-action.md), [development](../operations/development.md), and [quickstart](../quickstart.md).

## Package roles and compatibility contracts

| Distribution | Source version | Python contract | Role and entry point |
| --- | --- | --- | --- |
| `deepagents` | `0.7.44` | `>=3.11,<4.0` | Reusable agent harness; `create_deep_agent()` is the public assembly boundary. |
| `deepagents-acp` | `0.1.0` | `>=3.11,<4.0` | Agent Client Protocol bridge. |
| `deepagents-code` / `dcode` | `0.2.16` | `>=3.14,<3.15` | Terminal coding-agent product; both script names invoke `deepagents_code:cli_main`. |
| `deepagents-talon` | `0.1.2` | `>=3.14,<3.15` | Experimental local host for channels, schedules, and agent lifecycle; `deepagents-talon` starts it. |
| `deepagents-evals` | `0.0.1` | `>=3.14,<3.15` | Evaluation suite and Harbor integration; `deepagents-evals` starts its CLI. |
| `langchain-daytona`, `langchain-modal`, `langchain-runloop` | `0.0.9`, `0.0.8`, `0.0.7` | `>=3.11,<4.0` | Optional sandbox integrations. |
| `langchain-vercel-sandbox`, `langchain-quickjs` | `0.0.2`, `0.4.0` | `>=3.11,<4.0` | Optional Vercel Sandbox integration and JavaScript REPL middleware. |

Deep Agents is an opinionated harness over LangChain `create_agent()` and the LangGraph runtime, rather than a separate runtime. `create_deep_agent()` assembles middleware, backends, skills, memory, profiles, and delegation. Ordinary task-tool subagents are distinct from `AsyncSubAgent` specifications, which are handled by separate middleware for asynchronous or remote work.

ACP can serve either a compiled graph or a session-context graph factory and keeps protocol session state local. Dcode adds product policy above generic ACP translation: its Auto mode supplies trusted approval state and prompt metadata separately from the protocol bridge.

The five partner distributions support Python `>=3.11,<4.0`, publish `deepagents>=0.7.43,<0.8.0`, and map the SDK sibling editable only for checkout development.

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

### Published metadata versus checkout wiring

Dcode publishes `deepagents==0.7.44`, `deepagents-acp>=0.1.0,<1.0.0`, and `langchain-quickjs>=0.4.0,<0.5.0`. Its exact SDK pin is a compatibility assertion: raise it in the change that first needs newer SDK behavior, because an editable checkout can conceal an inadequate PyPI requirement. Talon publishes lower bounds of `deepagents>=0.7.43` and `deepagents-code>=0.2.16,<1.0.0`; those are not exact compatibility pins and must be maintained as release-facing metadata.

Talon's checkout maps only its direct SDK and dcode siblings, both editable. This lets a Talon developer exercise local source, but it does not alter the dependencies installed by `pip` or `uv` from a Talon wheel. Evals intentionally uses a non-editable local dcode source; it is still a reverse local-source consumer for lock refresh. Partners map the SDK sibling editable during checkout development.

Dcode sandbox extras select Daytona, Modal, Runloop, and Vercel packages; its `quickjs` extra is empty for compatible install commands because QuickJS is a normal dependency. Talon's extras select semantic history, remote persistence, OpenShell, and media implementations. `media` and `media-cpu` conflict; on Linux the latter routes `torch` and `torchaudio` to the explicit `pytorch-cpu` index.

### Dcode's SDK-pin lifecycle

A `deepagents-code` release normally cannot carry a pin older than the SDK version in its release checkout: the release workflow compares the exact dcode pin with `libs/deepagents/pyproject.toml` and fails if it is behind. The dangerous skip input is an explicit exception for intentionally releasing against an older SDK.

After a successful `deepagents` PyPI publication, `release.yml` dispatches `bump_code_sdk_pin.yml` as a post-publish convenience. The bump workflow only acts when the dcode pin is behind the workspace SDK; it leaves an ahead pin intact, changes only the quoted exact dependency, regenerates `libs/code/uv.lock` with Python 3.14, and creates or updates one marker-identified `chore(deps):` pull request. It authenticates the PR as the Org Membership App so ordinary `pull_request` checks run. Because `chore` changes do not independently cause a Release Please release, the pin ships in a later dcode feature or fix release.

## Talon: local host above the SDK and dcode

Talon is Alpha, experimental software for a single operator. It owns the process lifecycle for channel adapters, persistent cron scheduling, and an agent runtime in one event loop. It is not intended for production or enterprise use, and must not be described or deployed as a multi-tenant containment, authorization, or complete HITL boundary. A channel admitted to Talon can reach the operator's agent, model credentials, MCP tools, and local resources.

The `deepagents-talon` console script enters `deepagents_talon.__main__:main`. Normal startup parses channel flags, builds `TalonConfig` from environment, ensures the assistant home, cleans lifecycle-managed state, selects requested or environment-enabled WhatsApp, Telegram, Discord, and Slack adapters, then runs one async host. `--once` deliberately executes the same bootstrap path but starts and stops the host immediately. The CLI also has separate `mcp` and `pairing` management subcommands; pairing setup ensures the assistant home before reading or changing its state.

```mermaid
flowchart TD
  CLI["deepagents-talon"] --> Config["TalonConfig from environment"]
  Config --> Home["Assistant home and defaults"]
  Home --> Cleanup["Sensitive-state cleanup"]
  Cleanup --> Channels["Selected channel adapters"]
  Channels --> Model{"Model configured"}
  Model -->|"no"| Echo["EchoAgentRuntime"]
  Model -->|"yes"| Sandbox["Open optional sandbox"]
  Sandbox --> Stores["Open checkpoint and history stores"]
  Stores --> Runtime["DeepAgentRuntime with MCP tools"]
  Echo --> Host["TalonHost and optional scheduler"]
  Runtime --> Host
  Host --> Once{"--once"}
  Once -->|"yes"| Stop["Start then stop"]
  Once -->|"no"| Serve["Run until stopped"]
```

*The command uses the echo runtime when no model is configured; a configured model opens persistence and constructs the Deep Agents runtime before the host serves channels or schedules.*

`TalonConfig` namespaces state by a validated assistant ID, choosing `DEEPAGENTS_TALON_ASSISTANT_ID`, then `AGENT_ASSISTANT_ID`, then `default`. Its default home is `~/.deepagents/<assistant_id>/` (override with `DEEPAGENTS_TALON_HOME`). Bootstrap creates the home and operational subdirectories with mode `0700`, materializes missing packaged Markdown defaults without replacing existing files, and creates the default `tools.json` if absent. The assistant home—not the workspace—is the state owner for manifests, channel sessions, cron state, approval policy, checkpoints, and artifacts. Keep it and MCP configuration outside an agent-editable workspace.

When `AGENT_MODEL` and `DEEPAGENTS_TALON_MODEL` are both absent, Talon intentionally runs `EchoAgentRuntime`; this is a lifecycle and channel-wiring smoke path, not a provider-backed agent. With a model configured, the entrypoint opens the configured sandbox context, opens independent checkpoint and history contexts, wraps the checkpointer in `ConversationSaver`, loads MCP tools, and constructs `DeepAgentRuntime`. Individual MCP server load errors are logged while successful servers remain available. A sandbox startup error is printed and exits with status 1 rather than switching to host execution.

### Execution and security boundary

By default, shell and file tools run on the host. `DEEPAGENTS_TALON_SANDBOX` delegates those operations to one of dcode's sandbox providers, so Talon is deliberately a dcode consumer at the execution-backend boundary. An existing sandbox can be attached by ID; Talon otherwise creates it on startup and deletes it on shutdown. Startup failure exits rather than silently reverting to host execution.

Sandboxing is partial: MCP tools, web tools, channel transport and media handling stay in the host process; assistant skills and memory stay host-side. Tool approvals, sender admission, and pairing are useful operator controls but not isolation. Treat channel messages, thread context, media, MCP results, and imported instructions as untrusted input, and run Talon with only credentials and OS access appropriate for the most privileged integration enabled.

Talon selects SQLite, PostgreSQL, MongoDB, or trusted entry-point checkpoint backends by URI. Checkpoint and conversation-history persistence are separate; remote checkpoint thread IDs are not automatically namespaced by assistant. Its assistant-local `tools.json` maps exact tool names to approval booleans. Updates use compare-and-swap, active work keeps a policy snapshot, and an invalid file fails closed when the next invocation loads it.

## Managed releases and artifact integrity

Release Please manages separate draft release PRs for the SDK, ACP, dcode, Talon, and five partner distributions. Evals is not Release Please-managed, although it is an available manual release target. Release Please is configured not to create GitHub releases itself; merging a managed release PR triggers the repository release workflow, which publishes PyPI artifacts and creates the GitHub release.

The release manifest is a released-version baseline, not dependency metadata. It records SDK `0.7.44`, ACP `0.1.0`, dcode `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. Adding a managed distribution requires both a Release Please package configuration and a manifest baseline; evals has neither.

Release detection requires a `release(<component>): <version>` commit message and that component's changed `CHANGELOG.md`. The release workflow resolves a package directory and a specific release SHA, verifies that its `pyproject.toml` declares the requested version, then builds from that SHA. It rejects an already-published package version, preserving the invariant that PyPI artifact bytes and the resulting GitHub tag describe the same source tree.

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
- When dcode begins to rely on newer SDK behavior, update its exact `deepagents==` pin in the same change; after SDK publication, review the automated pin-bump PR if it is still behind.
- When changing any manifest, refresh the complete reverse-local-source closure with the selected lock interpreter and commit every changed `uv.lock`.
- Treat Talon's no-model echo path as a bootstrap smoke path; test a model-backed path when changing runtime construction, stores, MCP, or sandbox wiring.
- Keep Talon's assistant home and MCP configuration out of the execution workspace; do not present sandboxing, pairing, or approvals as tenant isolation.
- For Talon host changes, start with `tests/test_main.py`, `tests/test_config.py`, and the relevant host/channel test; `make test` runs bridge tests and Python tests with network sockets disabled, while `make lint` runs Ruff and `ty`.
- For a managed release, review the package-specific draft release PR and changelog, and ensure source metadata and the Release Please baseline agree. For manual recovery, release the explicitly validated SHA rather than rebuilding an unpinned branch tip.
