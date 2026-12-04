---
type: architecture source map
title: Source Map
description: Task-oriented map of Deep Agents public surfaces, dcode client and server seams, and Talon runtime, history, and channel boundaries with focused tests.
tags: [deepagents, dcode, sdk, langgraph, talon, runtime, source-map]
sources:
  - id: openwiki-source-b7d66cbdbe9dae9f133a7c5e
    resource: repo://libs/code/deepagents_code/client/remote_client.py
  - id: openwiki-source-ef66a16bd57d322614dc349d
    resource: repo://libs/talon/deepagents_talon/async_subagents.py
  - id: openwiki-source-391fdc49bf40dbfb5144a04d
    resource: repo://libs/talon/deepagents_talon/history/archive.py
  - id: openwiki-source-53519f36c67aac364a6d2521
    resource: repo://libs/talon/deepagents_talon/history/backends.py
  - id: openwiki-source-e9ddf7c97f6606da7c08b9bd
    resource: repo://libs/talon/deepagents_talon/history/checkpoints.py
  - id: openwiki-source-8ca4576d19f02a613c296c83
    resource: repo://libs/talon/tests/test_async_subagents.py
  - id: openwiki-source-1b21a0f324fcb4ecf060f5eb
    resource: repo://libs/talon/tests/unit_tests/test_history_backends.py
  - id: openwiki-source-dc9116ca16bc5a6600e9b7a0
    resource: repo://libs/talon/tests/unit_tests/test_history_visibility.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Source Map

Use this page to find the **owner of a behavior** before changing it. The reusable `deepagents` package constructs graphs; dcode owns an interactive CLI plus its local or remote server boundary; Talon owns long-running channel delivery, runtime-scoped authority, and durable conversation services. For architecture orientation see [Overview](./overview.md), [Runtime Behavior](./runtime-behavior.md), [Quickstart](../quickstart.md), and the [Testing Guide](../testing/testing-guide.md).

## Route a change by boundary

| Change affects… | Start here | Owner and safe change boundary | Focused tests |
| --- | --- | --- | --- |
| SDK imports, graph construction, middleware, synchronous or remote async subagents | `libs/deepagents/deepagents/__init__.py`, `graph.py`, `middleware/async_subagents.py` | `deepagents` is the supported construction surface. Keep graph assembly in `create_deep_agent`; use its declared middleware, backend, persistence, and subagent extension points rather than hand-building a partial graph. | `libs/deepagents/tests/unit_tests/test_graph.py`; async-subagent tests in the same package |
| dcode package import or console startup | `libs/code/deepagents_code/__init__.py`, then `main.py:cli_main` | Package import installs the log buffer/configuration but lazily resolves `cli_main`, avoiding `main.py` startup machinery for library subimports. The CLI owns command dispatch, policy gating, signals, and stateful launch. | `libs/code/tests/unit_tests/` feature suite |
| dcode remote server execution, workspace binding, streamed messages, state recovery, or offload | `libs/code/deepagents_code/client/remote_client.py` | `RemoteAgent` is the adapter over `RemoteGraph`: it binds a thread to a server-validated workspace, supplies that workspace as run context, translates streamed messages and interrupts for the Textual client, and owns client-side recovery behavior. | `libs/code/tests/unit_tests/test_remote_client.py` |
| dcode server graph, workspace isolation, model/MCP/sandbox setup, or factory cache | `libs/code/deepagents_code/server_graph.py` | The server factory owns workspace-bound `ServerRuntime` construction and caching; `make_graph` requires both a thread ID and workspace context. | `libs/code/tests/unit_tests/test_server_graph.py` |
| Talon process bootstrap, enabled channels, sandbox/checkpointer/archive lifetime, MCP tools, or configured async subagents | `libs/talon/deepagents_talon/__main__.py`, `async_subagents.py` | The executable assembles contexts and gives a runtime plus adapters to `TalonHost`. Talon's TOML loader turns `[async_subagents]` into SDK remote-agent specifications and fails closed on an invalid definition. | `libs/talon/tests/test_main.py`, `tests/test_async_subagents.py` |
| Talon graph replacement, approvals, tools, local/remote subagents, or request-scoped bindings | `libs/talon/deepagents_talon/runtime.py` | `DeepAgentRuntime` alone compiles and publishes the graph. Preserve candidate-before-publish and per-turn context scoping. | `libs/talon/tests/test_runtime.py`, `unit_tests/test_subagent_reload.py` |
| Channel commands, turn generations, delivery, optional runtime capabilities, or model selection | `libs/talon/deepagents_talon/host.py`, `interfaces.py`, `model_selection.py` | `TalonHost` owns channel-facing policy and final delivery; runtimes provide capabilities through narrow protocols. | `libs/talon/tests/test_host.py`, `unit_tests/test_context_doctor.py`, `unit_tests/test_model_selection.py` |
| Agent-created file delivery | `libs/talon/deepagents_talon/file_sending.py`, then `host.py` | The runtime scopes the tool; the host decides whether a live turn may deliver and owns channel upload. | `unit_tests/test_file_sending.py` |
| Assistant identity, home, approvals, local state, or checkpoint safety | `libs/talon/deepagents_talon/config.py` | `TalonConfig` validates and namespaces local assistant state. | `libs/talon/tests/test_config.py` |
| Conversation history, checkpoints, semantic retrieval, embeddings, or history storage integrations | `libs/talon/deepagents_talon/history/` | The relocated `history` package owns checkpoint/archive coordination, URI-selected stores, embedding profiles, vector workers, and archive retrieval. Do not reintroduce this logic under former top-level history modules. | `unit_tests/test_history_backends.py`, `test_history_content.py`, `test_history_vectors.py`, `test_history_visibility.py`, `test_history_profiles.py` |

## Public construction and remote execution

`deepagents.__init__` re-exports `create_deep_agent`, state, filesystem/memory/rubric middleware, synchronous and asynchronous subagent types, and harness/provider profile registration. `create_deep_agent` is therefore the application construction seam: it assembles the middleware-backed graph and delegates the configured persistence and state options to LangChain `create_agent`.

The SDK's `AsyncSubAgent` supports Agent Protocol servers: starting one returns a task identifier rather than blocking the main agent. The task state is persisted in agent state, while the specification controls remote URL/headers, notification, update strategy, and isolated versus forked conversation context. That mechanism is distinct from Talon's small loader: `load_async_subagents()` reads `[async_subagents]` from `config.toml`, accepts only nonempty names, descriptions, graph IDs, and valid connection fields, and rejects the entire configuration on a malformed definition rather than silently dropping one agent.

```mermaid
sequenceDiagram
  participant App as SDK application
  participant SDK as create_deep_agent
  participant Server as Agent Protocol server
  participant Dcode as dcode RemoteAgent
  participant Talon as Talon executable
  participant Runtime as DeepAgentRuntime
  App->>SDK: construct graph configuration
  SDK-->>App: compiled agent
  SDK->>Server: start async subagent run
  Server-->>SDK: task identifier
  Dcode->>Server: stream bound thread run
  Server-->>Dcode: messages and interrupts
  Talon->>Runtime: construct with MCP and subagents
  Runtime->>SDK: compile Talon graph
```

*Shared SDK graph construction serves both remote async delegation and Talon's locally hosted graph; dcode's `RemoteAgent` instead adapts a server-owned graph.*

`RemoteAgent` lazily creates its `RemoteGraph`. For a stream it requires `configurable.thread_id`, prepares ownership mutation data, obtains the server-validated workspace for that thread, and sends the workspace in run context. It converts message dictionaries and interrupt payloads to client-facing forms, but leaves snapshots serialized. State updates handle a busy-thread conflict by cancelling active runs and retrying; abandoning pending work cancels runs, completes trailing unanswered tool calls with cancellation results where needed, ends the graph state, and verifies no pending work remains. Workspace operations are deliberately server-authoritative: a binding is cached per thread only after the `/workspace` response validates it, and switching workspaces clears obsolete cached bindings.

## Talon assembly, graph replacement, and delivery

The Talon executable parses management commands before normal host boot. For model-backed operation it opens the sandbox, checkpoint store, and history archive as async contexts, wraps the checkpointer in `ConversationSaver`, loads MCP tools, and injects refresh/reload callbacks plus the async-subagent loader into `DeepAgentRuntime`. It then creates `TalonHost` with the selected channel adapters; without a configured model it deliberately uses `EchoAgentRuntime`. A persistent cron scheduler is attached only when channels are present.

```mermaid
sequenceDiagram
  participant Entry as Talon executable
  participant Store as checkpoint and history contexts
  participant Host as TalonHost
  participant Runtime as DeepAgentRuntime
  participant Graph as Talon graph
  Entry->>Store: open sandbox checkpoint archive
  Entry->>Runtime: load MCP tools and construct
  Entry->>Host: attach runtime and channels
  Host->>Runtime: invoke AgentRequest
  Runtime->>Runtime: refresh tools and snapshot approvals
  Runtime->>Graph: execute scoped turn
  Graph-->>Runtime: text or interrupt state
  Runtime-->>Host: AgentResult
  Host->>Host: deliver result and confirm history
  Host->>Runtime: stop after channels stop
  Runtime->>Store: release only after workers stop
```

*This shows the ownership handoff from process assembly to host delivery and runtime graph execution.*

`DeepAgentRuntime.start()` resolves subagents, ensures the approval snapshot, and creates the initial graph. At `invoke()` it refreshes tools, takes `_tools_lock` to compare approval policy and capture the graph plus approval snapshot, then binds per-turn authority through context-local scopes. Tool and subagent reloads compile a candidate before assignment, so a failed compile preserves the previous graph and already-active turns retain their captured graph. Automatic MCP refresh logs failure and retains the old graph; explicit MCP reload re-raises for the host to reduce to a safe status.

The scoped authority includes authorization, breakout, hooks, progress/questions, file sending, history context, session protection, selected model, effort, pending results, and cron origin. It is reset in `finally`, preventing a callback from crossing turns. Host-created turns snapshot the global model and effort before invoking the runtime; unattended background delivery omits interactive approval and authorization handlers. The result's consumed background IDs are acknowledged by the runtime, but the host requeues them if the final reply is not actually delivered.

Talon's capability interfaces keep alternate runtimes possible: `AgentRuntime` is the lifecycle/invocation contract while context diagnostics, model choice, MCP reload, media preparation, and background work are optional runtime-checkable capabilities. `/context-doctor` uses the host-resolved thread and current selection under a ten-second limit without exposing runtime errors. `/mcp-reload` emits only capability/status-safe output. Only an operator may persist a global `/model` selection; `ModelSelection` admits the startup default or exact catalog names discovered for credentialed providers, caches successfully built non-default models, and the runtime applies the choice as a main-agent turn scope without recompilation.

`send_file` illustrates the host/runtime split. The tool reads via the agent backend only for a main-agent turn with a bound file handler, rejects subagents, enforces its byte limit, and returns generic channel-upload failures. For a live eligible turn, the host stages bytes in a private temporary directory, invokes `ChannelAdapter.send_media` with `ChannelMedia`, and removes the staging directory whether sending succeeds or fails.

`TalonConfig` accepts a restricted runtime environment and derives state under `DEEPAGENTS_TALON_HOME` or `~/.deepagents`. `ensure_home()` creates private directories and defaults without replacing a valid custom approvals file. Unsafe assistant identifiers and a symlinked assistant home during SQLite checkpoint resolution are rejected. Runtime shutdown is similarly fail-safe: it does not release graph/checkpointer resources until background workers stop; failed cancellation raises while intentionally retaining those resources.

## History, checkpoint, and retrieval boundary

The history implementation now lives entirely below `libs/talon/deepagents_talon/history/`:

- `backends.py` opens the archive store selected by `DEEPAGENTS_TALON_HISTORY_URI` (or local checkpoint SQLite by default), opens the embedding and vector resources when enabled, and namespaces records by assistant. Built-in SQLite, PostgreSQL, and MongoDB schemes coexist with exact-one entry-point plugins. Backend startup redacts driver/URI details in user-facing configuration errors.
- `checkpoints.py` owns `ConversationSaver`. It writes the LangGraph checkpoint first and then archives changed messages; an archive failure can be retried without duplicating revisions, because there is deliberately no cross-store transaction. Its session protection and deletion ordering prevent a running or still-owned conversation from being erased unsafely.
- `archive.py`, `vectors.py`, `embeddings.py`, and `profiles.py` own durable transcript records, asynchronous indexing, retrieval, provider adapters, and embedding configuration. Metadata and vector stores must be separate instances. Keyword history remains usable while vector indexing catches up or retries; semantic vectors are restricted to real user input and host-confirmed final replies, not arbitrary internal/tool text.

```mermaid
sequenceDiagram
  participant Graph as LangGraph checkpoint
  participant Saver as ConversationSaver
  participant Archive as StoreConversationArchive
  participant Index as HistoryVectorIndex
  participant Host as TalonHost
  Graph->>Saver: commit checkpoint
  Saver->>Graph: persist checkpoint
  Saver->>Archive: append changed messages
  Archive->>Index: queue eligible text
  Host->>Archive: confirm final delivery
  Archive->>Index: promote delivered reply
  Index-->>Archive: searchable vectors
```

*Checkpoint persistence precedes archive recording, while only host-confirmed final replies become semantically eligible.*

An embedding profile fingerprint records vector-space-affecting settings but excludes credentials and query-time/throughput settings. If stored vectors use a changed profile, startup fails unless `DEEPAGENTS_TALON_HISTORY_REINDEX=1` explicitly permits rebuilding without deleting transcripts. Configured remote embedding endpoints must be credential-free HTTPS URLs with a routable host, protecting provider credentials from obvious local/private endpoint targets.

## Focused verification

Choose the smallest suite crossing the boundary you changed:

- **SDK surface and async delegation:** the relevant `libs/deepagents/tests/unit_tests/` graph and async-subagent tests.
- **dcode remote behavior:** `libs/code/tests/unit_tests/test_remote_client.py` for workspace binding, stream conversion, state recovery, and cancellation; pair server API changes with `test_server_graph.py`.
- **Talon assembly and reload:** `libs/talon/tests/test_runtime.py`, `test_host.py`, `tests/test_async_subagents.py`, and `unit_tests/test_subagent_reload.py`.
- **Talon command/model/file safety:** `unit_tests/test_context_doctor.py`, `unit_tests/test_model_selection.py`, and `unit_tests/test_file_sending.py`; configuration changes also require `tests/test_config.py`.
- **History:** start with `unit_tests/test_history_backends.py` for URI/plugin/lifecycle behavior, `test_history_content.py` and `test_history_visibility.py` for indexing eligibility and delivery confirmation, `test_history_vectors.py` for async vector lifecycle and retrieval, and `test_history_profiles.py` for provider configuration and endpoint hardening.
