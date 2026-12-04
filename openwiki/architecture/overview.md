---
type: architecture overview
title: Repository Architecture Overview
description: Package ownership and published-versus-checkout dependency contracts for the Deep Agents monorepo, including Talon's local-host startup, runtime assembly, sandboxing, and persistence boundaries.
tags: [architecture, monorepo, python, dependencies, talon, runtime]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-68ae2141dbec1e0915410ac3
    resource: repo://libs/ARCHITECTURE.md
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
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
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Repository Architecture Overview

This repository is an independently versioned Python monorepo, not one deployable service. The reusable `deepagents` SDK is the center; ACP is the protocol bridge, dcode is the terminal product, Talon is an experimental local host, evals is the evaluation suite, and partner distributions are optional integrations. A package's `[project]` dependencies and extras are the downstream installer contract. `[tool.uv.sources]` is checkout-resolution wiring only: an `editable = true` mapping does not become a dependency promise in a published wheel.

Related: [runtime behavior](./runtime-behavior.md), [source map](./source-map.md), [Talon history storage](../concepts/talon-history-storage.md), [Talon integration](../integrations/talon.md), [development](../operations/development.md), and [quickstart](../quickstart.md).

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

Deep Agents is an opinionated harness over LangChain `create_agent()` and the LangGraph runtime, rather than a separate runtime. `create_deep_agent()` assembles middleware, backends, skills, memory, profiles, and delegation. Ordinary task-tool subagents are distinct from `AsyncSubAgent` specifications, which separate middleware handles for asynchronous or remote work.

ACP can serve either a compiled graph or a session-context graph factory and keeps protocol session state local. Dcode adds product policy above generic ACP translation: its Auto mode supplies trusted approval state and prompt metadata separately from the protocol bridge.

The five partner distributions support Python `>=3.11,<4.0`, publish `deepagents>=0.7.44,<0.8.0`, and map the SDK sibling editable only for checkout development.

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

Dcode publishes `deepagents==0.7.44`, `deepagents-acp>=0.1.0,<1.0.0`, and `langchain-quickjs>=0.4.0,<0.5.0`. Its exact SDK pin is a compatibility assertion: raise it in the change that first needs newer SDK behavior, because an editable checkout can conceal an inadequate PyPI requirement. Talon publishes lower bounds of `deepagents>=0.7.44` and `deepagents-code>=0.2.16,<1.0.0`; these are not exact compatibility pins and must be maintained as release-facing metadata.

Talon's checkout maps only its direct SDK and dcode siblings, both editable. This lets a Talon developer exercise local source, but does not alter the dependencies installed from a Talon wheel. Evals intentionally uses a non-editable local dcode source; it is still a reverse local-source consumer for lock refresh. Partners map the SDK sibling editable during checkout development.

Dcode sandbox extras select Daytona, Modal, Runloop, and Vercel packages; its `quickjs` extra is empty for compatible install commands because QuickJS is a normal dependency. Talon's extras select semantic-history adapters, remote persistence, OpenShell, and media implementations. `media` and `media-cpu` conflict; on Linux the latter routes `torch` and `torchaudio` to the explicit `pytorch-cpu` index.

## Talon: local host above the SDK and dcode

Talon is Alpha, experimental software for a single operator. It owns the process lifecycle for channel adapters, persistent cron scheduling, and an agent runtime in one event loop. It is not intended for production or enterprise use and is not a multi-tenant containment, authorization, or complete HITL boundary. A channel admitted to Talon can reach the operator's agent, model credentials, MCP tools, and local resources.

The `deepagents-talon` console script enters `deepagents_talon.__main__:main`. Normal startup configures logging, parses channel flags, builds `TalonConfig` from environment, creates the cron store, ensures the assistant home, cleans lifecycle-managed state, selects requested or environment-enabled WhatsApp, Telegram, Discord, and Slack adapters, then runs one async host. `--once` deliberately follows the same bootstrap path but starts and stops the host immediately. The CLI also has separate `mcp` and `pairing` management subcommands; pairing setup ensures the assistant home before reading or changing state.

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

*No model selects the echo bootstrap runtime. A configured model opens the sandbox and independent persistence contexts before the host serves channels or schedules.*

`TalonConfig` namespaces state by a validated assistant ID, choosing `DEEPAGENTS_TALON_ASSISTANT_ID`, then `AGENT_ASSISTANT_ID`, then `default`. Its default home is `~/.deepagents/<assistant_id>/` (override with `DEEPAGENTS_TALON_HOME`). Bootstrap creates the home and operational subdirectories with mode `0700`, materializes missing packaged Markdown defaults without replacing existing files, and creates `tools.json` if absent. The assistant home—not the workspace—is the state owner for manifests, channel sessions, cron state, approval policy, checkpoints, and media. Keep it and MCP configuration outside an agent-editable workspace.

When both `AGENT_MODEL` and `DEEPAGENTS_TALON_MODEL` are absent, Talon deliberately runs `EchoAgentRuntime`; this is a lifecycle and channel-wiring smoke path, not a provider-backed agent. With a model configured, the entrypoint opens the configured sandbox context, opens independent checkpoint and history contexts, wraps the checkpointer in `ConversationSaver`, loads MCP tools, and constructs `DeepAgentRuntime`. Individual MCP server load errors are logged while tools from successful servers remain available. A sandbox startup error is printed and exits with status 1 rather than switching to host execution.

### Runtime assembly and execution boundary

At runtime start, `DeepAgentRuntime` resolves local and asynchronous subagents, creates or validates the assistant-local approval-policy snapshot, and constructs its Deep Agents graph. The graph combines Talon's filesystem backend, selected-model and progress middleware, human-in-the-loop interrupts derived from that snapshot, dcode server hooks, task and background delegation, optional summarization, assistant memory and skills, MCP middleware, and a LangGraph checkpointer. The graph is built once at start; policy changes saved while a turn is active do not mutate that turn's snapshot.

By default, shell and file tools run on the host. `DEEPAGENTS_TALON_SANDBOX` delegates those operations to one of dcode's sandbox providers, so Talon is deliberately a dcode consumer at the execution-backend boundary. An existing sandbox can be attached by ID; Talon otherwise creates it on startup and deletes it on shutdown. Sandbox startup failure exits rather than silently reverting to host execution.

Sandboxing is partial: MCP tools, web tools, channel transport, and media handling stay in the host process; assistant skills and memory also stay host-side. Tool approvals, sender admission, and pairing are operator controls, not isolation. Treat channel messages, thread context, media, MCP results, and imported instructions as untrusted input, and run Talon with only credentials and OS access appropriate for the most privileged integration enabled.

### Persistence and approval lifecycle

Talon selects SQLite, PostgreSQL, MongoDB, or trusted entry-point checkpoint backends by URI. Checkpoints and conversation history are separate: `open_checkpointer` owns graph state, while `open_history` selects an archive independently and namespaces it by assistant ID. `ConversationSaver` writes a checkpoint before its archive record; an archive failure propagates after checkpoint persistence, so retry can repair the archive but no cross-store transaction exists. Remote checkpoint thread IDs are not automatically namespaced by assistant.

Its assistant-local `tools.json` maps exact tool names to approval booleans. Updates use a byte-revision compare-and-swap merge, preserve unrelated entries, and return a conflict on stale revisions. Active work keeps an immutable snapshot; saved changes apply to the next invocation. A missing policy is initialized with defaults, whereas an invalid existing file fails closed when the next invocation loads it.

## Managed releases and lockfile propagation

Release Please manages separate draft release PRs for the SDK, ACP, dcode, Talon, and five partner distributions. Evals is not Release Please-managed, although it is an available manual release target. Release Please is configured not to create GitHub releases itself; merging a managed release PR triggers the repository release workflow, which publishes PyPI artifacts and creates the GitHub release.

The release manifest is a released-version baseline, not dependency metadata. It records SDK `0.7.44`, ACP `0.1.0`, dcode `0.2.16`, Talon `0.1.2`, Daytona `0.0.9`, Modal `0.0.8`, Runloop `0.0.7`, Vercel `0.0.2`, and QuickJS `0.4.0`. Adding a managed distribution requires both a Release Please package configuration and a manifest baseline; evals has neither.

Release detection requires a `release(<component>): <version>` commit message and that component's changed `CHANGELOG.md`. The release workflow resolves a package directory and a specific release SHA, verifies that its `pyproject.toml` declares the requested version, then builds from that SHA. It rejects an already-published package version, preserving the invariant that PyPI artifact bytes and the resulting GitHub tag describe the same source tree.

After a successful `deepagents` PyPI publication, `release.yml` dispatches `bump_code_sdk_pin.yml`. The bump workflow only acts when the dcode pin is behind the workspace SDK; it leaves an ahead pin intact, changes only the quoted exact dependency, regenerates `libs/code/uv.lock` with Python 3.14, and creates or updates one marker-identified `chore(deps):` pull request. It authenticates the PR as the Org Membership App so ordinary `pull_request` checks run. Because `chore` changes do not independently cause a Release Please release, the pin ships in a later dcode feature or fix release.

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
- For Talon host changes, start with `tests/test_main.py`, `tests/test_config.py`, and the relevant host, runtime, history, or channel test. `make test` runs bridge tests and Python tests with network sockets disabled; `make lint` runs Ruff and `ty`.
- For a managed release, review the package-specific draft release PR and changelog, and ensure source metadata and the Release Please baseline agree. For manual recovery, release the explicitly validated SHA rather than rebuilding an unpinned branch tip.
