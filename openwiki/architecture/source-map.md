---
type: architecture source map
title: Source Map
description: Practical ownership map from dcode and SDK entrypoints through server graph construction, Talon host/runtime boundaries, partner sandbox backends, and focused tests.
tags: [deepagents, dcode, sdk, langgraph, talon, runtime, source-map]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-a9eb680bb6bdae179f52a3ac
    resource: repo://libs/code/deepagents_code/server_graph.py
  - id: openwiki-source-fd64c1b88759a3b897a5452c
    resource: repo://libs/deepagents/deepagents/__init__.py
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-7c1cff57fb2b25a4a7848547
    resource: repo://libs/partners/daytona/langchain_daytona/sandbox.py
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-fd3cc27f279ed4fb8aaca360
    resource: repo://libs/talon/deepagents_talon/file_sending.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-cebe4ea270e21dce4de9b074
    resource: repo://libs/talon/deepagents_talon/interfaces.py
  - id: openwiki-source-f04ce33d1db21a61b1e6e8b3
    resource: repo://libs/talon/deepagents_talon/model_selection.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-8ff0443530eb892bd6b121d5
    resource: repo://libs/talon/tests/test_config.py
  - id: openwiki-source-4d6726e17c8a0c78539a7d33
    resource: repo://libs/talon/tests/test_runtime.py
  - id: openwiki-source-1e472b2d67bd29dc25c17e85
    resource: repo://libs/talon/tests/unit_tests/test_context_doctor.py
  - id: openwiki-source-412987bb51db9ba8f655d511
    resource: repo://libs/talon/tests/unit_tests/test_file_sending.py
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Source Map

Use this page to find the **owner of a behavioral boundary** before changing it. The public `deepagents` SDK builds reusable LangGraph agents; dcode owns its CLI, workspace-aware LangGraph-server construction, and interactive client/server boundary; Talon hosts a long-running channel assistant on top of the same SDK. For user-facing orientation, see [Overview](./overview.md), [Code Agent](./code-agent.md), [SDK Construction and Execution](./sdk-construction-execution.md), [Talon](../integrations/talon.md), [Quickstart](../quickstart.md), and the [Testing Guide](../testing/testing-guide.md).

## Route a change by boundary

| Change affects… | Start here | Boundary owner | Nearest focused tests |
| --- | --- | --- | --- |
| Public SDK imports or the graph an embedding application receives | `libs/deepagents/deepagents/__init__.py`, then `graph.py:create_deep_agent` | `deepagents` exports the supported construction surface and compiles the middleware-backed agent. | `libs/deepagents/tests/unit_tests/test_graph.py` |
| Middleware composition, permissions, subagent behavior, persistence, or LangGraph options | `libs/deepagents/deepagents/graph.py` | `create_deep_agent` owns the final middleware stack, protected scaffolding, and `create_agent` delegation. | `libs/deepagents/tests/unit_tests/test_graph.py` |
| dcode CLI startup, command gating, terminal lifecycle, or app/server launch | `libs/code/deepagents_code/main.py:cli_main` | The CLI parses and dispatches commands; it gates policy-sensitive commands before stateful launch. | `libs/code/tests/unit_tests/` (the feature-specific suite) |
| A dcode-served graph, workspace isolation, model/MCP/sandbox setup, or server cache | `libs/code/deepagents_code/server_graph.py` | The server factory owns environment/tracing compatibility and cached, workspace-bound `ServerRuntime` construction. | `libs/code/tests/unit_tests/test_server_graph.py` |
| A partner sandbox implementation | `libs/partners/*/…/sandbox.py` | Each optional partner package adapts its provider to the sandbox protocol; it is not dcode or Talon policy code. | That partner's `tests/unit_tests/test_sandbox.py` or import tests; integration tests require the provider. |
| Talon process bootstrap, configured channels, sandbox/checkpoint/history lifetime, or MCP loading | `libs/talon/deepagents_talon/__main__.py` | The executable assembles the runtime and host, while context managers own sandbox, checkpointer, and archive lifetime. | `libs/talon/tests/test_main.py` and startup-specific tests |
| Talon graph replacement, approvals, runtime tools, subagents, or per-turn bindings | `libs/talon/deepagents_talon/runtime.py` | `DeepAgentRuntime` alone compiles and publishes the Talon graph and scopes runtime authority. | `libs/talon/tests/test_runtime.py` |
| Channel command policy, turn generations, final delivery, and optional runtime capabilities | `libs/talon/deepagents_talon/host.py` | `TalonHost` is the channel-facing policy and delivery owner; runtimes implement agent behavior behind protocols. | `libs/talon/tests/test_host.py`; `unit_tests/test_model_selection.py`; `unit_tests/test_context_doctor.py` |
| Agent-created file delivery | `libs/talon/deepagents_talon/file_sending.py`, then `host.py` | The runtime offers the scoped tool; the host retains live-turn eligibility and channel authority. | `libs/talon/tests/unit_tests/test_file_sending.py` |
| Assistant identity, state home, approvals, or local checkpoint safety | `libs/talon/deepagents_talon/config.py` | `TalonConfig` validates and namespaces local assistant state. | `libs/talon/tests/test_config.py` |

## Entrypoints and construction chain

`deepagents.__init__` is the SDK import boundary: it re-exports `create_deep_agent`, agent state, middleware-facing types, subagent forms, and profile registration. `create_deep_agent` is the construction seam for applications. It resolves the model and harness profile, supplies a default `StateBackend` when no backend is given, composes core and caller middleware, protects filesystem and subagent scaffolding from profile exclusion, and delegates the resulting model, tools, state schema, persistence, and middleware to LangChain's `create_agent`.

```mermaid
sequenceDiagram
  participant App as SDK application
  participant SDK as create_deep_agent
  participant LC as LangChain create_agent
  participant CLI as dcode cli_main
  participant Server as dcode server graph
  participant Talon as Talon executable
  participant Host as TalonHost
  participant Runtime as DeepAgentRuntime
  App->>SDK: model tools backend and middleware
  SDK->>LC: compiled agent configuration
  CLI->>Server: launch server process
  Server->>SDK: construct workspace agent
  Talon->>Runtime: load MCP tools and construct runtime
  Talon->>Host: attach runtime and channel adapters
  Host->>Runtime: invoke scoped AgentRequest
  Runtime->>SDK: construct Talon graph
```

*The SDK is the shared graph-construction layer; dcode and Talon add different process, workspace, and delivery ownership around it.*

The dcode console entrypoint first makes standard streams tolerant of unencodable output and provides a lightweight version path. It then parses arguments, dispatches self-contained diagnostics before managed-policy enforcement, and requires healthy managed configuration before commands that can read or act on policy. It establishes its signal handling before the stateful application path so cleanup can run when a terminating signal unwinds the process.

`server_graph.py` is the server-side counterpart, not a second CLI. It reads the shared `ServerConfig` environment schema, snapshots a workspace environment and credentials, pins process-wide tracing settings, resolves the model, discovers built-in and MCP tools, optionally opens a sandbox, and calls the dcode agent factory. Its runtime factory caches the resulting agent, composite backend, offload operation, model metadata, and MCP metadata because repeated construction would duplicate MCP discovery, sandbox sessions, and `atexit` cleanup. The exported `make_graph` additionally requires a thread ID and workspace context for server executions, then resolves the graph for that bound workspace.

## SDK graph invariants and extension points

The SDK's default graph is intentionally opinionated: filesystem middleware is always present; synchronous delegation is supplied through `SubAgentMiddleware` when inline subagents exist; summarization and tool-call repair are in the core stack; skills, memory, approvals, unsupported-content handling, and refusal handling are layered afterward as applicable. Caller middleware can replace a named built-in in place or be inserted ahead of the profile/cache/memory tail. A harness profile cannot exclude filesystem or subagent scaffolding, and exclusion entries that do not match assembled middleware fail rather than silently degrading the agent.

This makes the safe extension points explicit: pass a backend, tools, declarative/compiled/async subagents, middleware, skills, memory, permissions, interrupt rules, checkpointer/store, schema, or response format to `create_deep_agent`. Do not bypass the constructor merely to modify a built-in tool: profile tool exclusions or a replacement `FilesystemMiddleware` preserve the surrounding invariants. Filesystem permission rules are evaluated in declaration order; a matching deny returns a tool error and an interrupt rule adds human approval behavior. They are tool-level middleware controls, not universal backend access control.

Partner packages under `libs/partners` are optional provider adapters—Daytona, Modal, Runloop, Vercel, and QuickJS—not implementations wired into the shared SDK constructor. Keep provider credentials, SDK imports, provisioning semantics, and live-provider tests in the owning partner package. Keep generic agent behavior and backend protocol expectations in `libs/deepagents`.

## Talon bootstrap and runtime/host split

The Talon executable parses channel and management commands, builds `TalonConfig`, materializes the assistant home, and cleans sensitive state. Normal model-backed operation opens the configured sandbox, checkpointer, and archive as async contexts; it loads MCP tools and supplies their refresh/reload callbacks to `DeepAgentRuntime`; then it gives that runtime and selected channel adapters to `TalonHost`. If no model is configured, it deliberately uses `EchoAgentRuntime` for bootstrap/test behavior. The host optionally owns a persistent cron scheduler and is responsible for starting/stopping the runtime and adapters.

`AgentRequest` is the narrow host-to-runtime handoff. Its callback fields are hidden from representations and equality comparisons, and its `model` documentation reserves model population for the host rather than inbound metadata. Capability interfaces keep alternate runtimes viable: `AgentRuntime` supplies lifecycle/invocation/recovery, while context diagnostics, model selection, MCP reload, inbound media, and background work are optional runtime-checkable protocols. `ChannelAdapter` owns transport methods, including staged-media upload, and returns `SendResult`.

### Runtime construction and safe replacement

`DeepAgentRuntime.start()` resolves subagents, ensures the approval store has a snapshot, and builds the initial graph. Graph construction assembles backend tools, approval tools and interrupt policy, subagents, middleware, diagnostics, and the checkpointer. It is runtime-owned work: neither the host nor a channel adapter constructs a graph.

At the beginning of `invoke()`, the runtime first tries its optional automatic tool refresh. Under `_tools_lock`, it reads the approval snapshot, rebuilds only if that policy changed, then captures both the graph and approvals in context variables. A tool replacement or subagent reload compiles a candidate before assigning its associated state. Thus a failed reload keeps the previous graph usable, and an invocation already waiting at an interrupt continues against its captured graph.

```mermaid
sequenceDiagram
  participant Host as TalonHost
  participant Runtime as DeepAgentRuntime
  participant Refresh as Tool refresh
  participant Candidate as Candidate graph
  participant Graph as Invocation graph
  Host->>Runtime: invoke AgentRequest
  Runtime->>Refresh: refresh runtime tools
  Refresh->>Candidate: compile replacement before publish
  Candidate-->>Refresh: replacement graph
  Runtime->>Runtime: lock and read approval snapshot
  Runtime->>Candidate: compile when approval policy changed
  Candidate-->>Runtime: replacement graph
  Runtime->>Runtime: capture graph and approvals
  Runtime->>Graph: execute with scoped bindings
  Graph-->>Runtime: text or interrupt state
  Runtime-->>Host: AgentResult and consumed result IDs
```

*An invocation captures its graph after refresh and approval processing, before request-scoped execution begins.*

Automatic refresh catches failures, marks saved MCP changes inactive, logs the problem, and retains the old graph. Explicit `reload_mcp_configuration()` follows the same replacement path but re-raises so the host can return a generic failure. Subagent definitions are deliberately not automatically reloaded; `reload_subagent_configuration()` validates and compiles their replacement for later turns. `get_agent_tools` reports both inactive saved changes and whether the current turn retained a previous graph.

### Invocation authority and model lifecycle

In `invoke()`, `DeepAgentRuntime` establishes the graph and approval snapshot before binding the operator approval flag, pending background results, cron origin, authorization and breakout handlers, hooks, progress and question handlers, file sender, history context, session protection, selected model, and effort. Its `finally` block resets the context-local bindings even when graph execution fails or is cancelled. The host creates callbacks from a live channel turn; background-delivery turns withhold interactive approval and authorization callbacks. Add a capability as an explicit `AgentRequest` field and bind/reset it in the runtime—do not smuggle authority through channel metadata.

`AgentResult.background_results` is split across owners: the runtime acknowledges results consumed by the model, while the host decides whether its final reply was actually delivered and can requeue results for a superseded or discarded response.

The host is the channel-facing policy layer for optional capabilities. `/context-doctor` uses the host-resolved agent thread and current global model selection, waits no longer than ten seconds, and turns runtime errors into a non-diagnostic response. `/mcp-reload` detects an absent reload capability, logs underlying errors, and exposes only unavailable, success, or generic-failure status. `/model` may list a catalog, but only an operator may persist an assistant-wide selection; selecting `default` clears the saved override. A turn captures global model and effort before runtime invocation, so concurrent command changes affect later turns.

`ModelSelection` discovers models only for credentialed providers in Talon's environment, includes the startup default, requires an exact `provider:model` match, and caches successfully built non-default models. The runtime binds the selected model as a turn scope; an unavailable stale choice falls back to the graph default. `ModelSelectionMiddleware` applies that scoped override to main-agent calls without graph recompilation; effort is likewise turn-scoped and excluded from subagents.

### File, configuration, and shutdown boundaries

`build_send_file_tool()` reads through the agent backend, so it can address local-workspace or remote-sandbox files. It rejects subagent execution and turns without a bound file handler, enforces a byte limit, sanitizes the visible basename, and reduces channel failures to generic model-visible text. For a live eligible turn, the host's handler stages bytes in a fresh private directory and calls `ChannelAdapter.send_media`; cleanup occurs after success or failure. The adapter receives a `ChannelMedia` path, never an agent backend path.

`TalonConfig.from_env()` accepts a restricted runtime environment, validates the assistant ID and selected configuration values, and derives the assistant home from `DEEPAGENTS_TALON_HOME` or `~/.deepagents`. `ensure_home()` creates private state directories, installs defaults, and ensures usable tool approvals without overwriting a valid custom approval file. Unsafe IDs and a symlinked assistant home when resolving the SQLite checkpoint path are rejected rather than silently redirecting state.

Runtime shutdown is conservative: `DeepAgentRuntime.stop()` closes session integrations, cancels background work, and releases graph/checkpointer resources only after workers stop. If cancellation cannot finish, it leaves resources open and raises so shutdown can report failure without allowing a live worker to write against a closed checkpointer.

## Focused verification

Choose the smallest suite that crosses the changed boundary:

- **SDK construction:** `libs/deepagents/tests/unit_tests/test_graph.py` for graph assembly, middleware ordering/exclusions, subagent forms, permissions, and constructor forwarding.
- **dcode server:** `libs/code/tests/unit_tests/test_server_graph.py` for server factory caching, workspace/tracing isolation, and graph selection. Keep tests at factory seams; do not require a live model or MCP service for assembly failures.
- **Talon runtime:** `libs/talon/tests/test_runtime.py` for graph setup, tool refresh/reload transactions, approval changes, graph stability during interrupts, backend/subagent wiring, and shutdown.
- **Talon commands/models:** `libs/talon/tests/unit_tests/test_context_doctor.py` and `libs/talon/tests/unit_tests/test_model_selection.py` for safe command behavior, operator gating, persistence, catalog admission, cache/fallback behavior, and model-scoped execution.
- **Talon file delivery/configuration:** `libs/talon/tests/unit_tests/test_file_sending.py` and `libs/talon/tests/test_config.py` for backend reads, staging/cleanup/error redaction, environment filtering, approval defaults, and safe state paths. Pair host wiring changes with `libs/talon/tests/test_host.py`.
- **Partner backends:** run the owning package's unit tests for adapter semantics; run its integration tests only with the corresponding external provider configured.
