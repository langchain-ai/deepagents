---
type: architecture
title: Deep Agents Code Architecture
description: dcode runs its Deep Agents graph in a managed LangGraph server while interactive, headless, and ACP clients own their presentation and session-specific interaction. This page describes launch readiness, workspace-scoped runtimes and model transport, private operations, offload safety, and Hooks v2 boundaries.
tags: [dcode, deepagents, agent-server, workspace, model-catalog, offload, hooks, terminal-ui, headless, acp]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-4d4186e9d62fb4abe495cdd0
    resource: repo://libs/code/deepagents_code/acp.py
  - id: openwiki-source-05106e66a949150d557266a2
    resource: repo://libs/code/deepagents_code/agent.py
  - id: openwiki-source-fdf5afeb1dd1d11652374e88
    resource: repo://libs/code/deepagents_code/app.py
  - id: openwiki-source-b9ef532d79a0667acf40e58b
    resource: repo://libs/code/deepagents_code/client/launch/server_manager.py
  - id: openwiki-source-074ce96a8baea27a6c43328b
    resource: repo://libs/code/deepagents_code/client/launch/server.py
  - id: openwiki-source-ecf20e7a2684ba0d2ae7d701
    resource: repo://libs/code/deepagents_code/client/non_interactive.py
  - id: openwiki-source-b7d66cbdbe9dae9f133a7c5e
    resource: repo://libs/code/deepagents_code/client/remote_client.py
  - id: openwiki-source-a56bc888b2c3520dd1147a79
    resource: repo://libs/code/deepagents_code/hooks/client.py
  - id: openwiki-source-15ae143d10ab05659f6fac9c
    resource: repo://libs/code/deepagents_code/hooks/interrupt.py
  - id: openwiki-source-aa3e9529d99dae1ecc1669fa
    resource: repo://libs/code/deepagents_code/hooks/loading.py
  - id: openwiki-source-86b89dcd6cd128907bd5792c
    resource: repo://libs/code/deepagents_code/hooks/runtime.py
  - id: openwiki-source-95960a358c0efd2540b626cf
    resource: repo://libs/code/deepagents_code/hooks/server_middleware.py
  - id: openwiki-source-8b4f8f6f9fb3f7e2799571e1
    resource: repo://libs/code/deepagents_code/launch_status.py
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-7e241f30f5c7753642ea34d5
    resource: repo://libs/code/deepagents_code/model_api.py
  - id: openwiki-source-5afb93f98c34330c27609db2
    resource: repo://libs/code/deepagents_code/model_catalog.py
  - id: openwiki-source-ece74ecc87a2bc395b3ce368
    resource: repo://libs/code/deepagents_code/model_metadata.py
  - id: openwiki-source-ea1089f0d7536fbc96c64866
    resource: repo://libs/code/deepagents_code/offload_api.py
  - id: openwiki-source-e910f60434eab1ae29c9c630
    resource: repo://libs/code/deepagents_code/program_status.py
  - id: openwiki-source-a9eb680bb6bdae179f52a3ac
    resource: repo://libs/code/deepagents_code/server_graph.py
  - id: openwiki-source-e9a7ab29b270179f4eea7107
    resource: repo://libs/code/deepagents_code/tui/widgets/model_selector.py
  - id: openwiki-source-49979ea2511a33d679dbbf04
    resource: repo://libs/code/tests/unit_tests/hooks/test_server_lifecycle.py
  - id: openwiki-source-9e2836fc0f978f6fd8407320
    resource: repo://libs/code/tests/unit_tests/test_app_program_status.py
  - id: openwiki-source-e012c5898b6bc6cb1317467d
    resource: repo://libs/code/tests/unit_tests/test_model_catalog.py
  - id: openwiki-source-669a6d1361755f2deb4515d2
    resource: repo://libs/code/tests/unit_tests/test_model_metadata.py
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Deep Agents Code Architecture

`deepagents-code` (`dcode`) is a client/server terminal coding agent. The client owns terminal presentation, session ownership, local configuration and trusted local hook execution. The server owns the compiled Deep Agents/LangGraph runtime, tools, MCP sessions, checkpoint-visible agent state, and operations that must atomically inspect or change a thread. The normal client is a thin `RemoteAgent` adapter over LangGraph HTTP and SSE: it forwards stream context and converts streamed wire messages for the UI rather than reimplementing graph execution.

## Execution surfaces

| Surface | Client role | Graph/runtime role |
|---|---|---|
| Interactive CLI | Textual `DeepAgentsApp` renders streaming output, approvals, questions, selectors, hooks, and terminal status. | A local `langgraph dev` child process builds and serves `agent`; the app talks to it through `RemoteAgent`. |
| Headless CLI (`-n`) | `run_non_interactive()` selects/reserves a thread, writes response text to stdout, and handles hooks and restricted approvals without a TUI. | A scoped local server session executes one task with `interactive=False`; project hooks require explicit `--trust-project-hooks`. |
| ACP | An in-process stdio ACP server adapts a graph for each ACP session. | `_AutoGraph` establishes trusted Auto-mode context and persists it in the graph store; it is not the Textual remote-server path. |

All surfaces use the graph middleware assembled by `create_cli_agent()`. The main graph receives `ServerHooksMiddleware` after approval middleware, so `PreToolUse` is evaluated before approval routing. The same middleware is added to subagents, but with `emit_stop=False`: subagent tools still get pre/post hooks while only the parent `task` boundary emits the main-agent `Stop` event. MCP timeout middleware is inside the hook wrapper, allowing `PostToolUseFailure` to observe timeouts as failed results.

## Launch, readiness, and server ownership

The local launcher constructs a `ServerConfig` from CLI arguments, exports that shared schema to the child environment, scaffolds a temporary `langgraph.json` workspace, and starts `langgraph_cli dev` on loopback. An unspecified port is replaced with an available ephemeral port; a requested busy port also falls back. The parent waits for `/ok`, detects child exit early, and extracts marked startup failures from the server log so provider-package and credential recovery errors survive process boundaries.

The process is deliberately short-lived and owned by the client. Its environment pins profile and inherited-path carrier variables against caller overrides; on POSIX it starts in a separate session/process group and receives group-wide graceful termination followed by hard kill if necessary. Startup and cancellation cleanup stop an unhanded child, preventing a failed or cancelled launch from orphaning the server.

The server lifespan starts a single background runtime prebuild while the client polls health. `GET /dcode/model` waits only until the launch model resolves, not until MCP discovery and graph assembly finish. The interactive app can therefore paint with model metadata and then poll `GET /dcode/mcp/status` for a versioned snapshot of runtime state and MCP discovery progress. That status endpoint is loopback-only; it reports sanitized public errors while full diagnostics remain in the owned server log. If construction fails after early model readiness, the server records `RuntimeBuildError` in launch status instead of silently serving a partially usable graph.

```mermaid
sequenceDiagram
    participant TUI as Textual client
    participant Launcher as ServerProcess
    participant Server as langgraph dev
    participant Runtime as cached server runtime
    TUI->>Launcher: start with ServerConfig
    Launcher->>Server: spawn on loopback port
    Launcher->>Server: poll GET /ok
    Server->>Runtime: prebuild once
    TUI->>Server: GET /dcode/model
    Runtime-->>TUI: model metadata when resolved
    TUI->>Server: GET /dcode/mcp/status
    Server-->>TUI: MCP and runtime progress
    TUI->>Server: SSE graph stream with workspace context
    Server->>Runtime: choose bound workspace graph
```

*The interactive client becomes usable after model readiness while the server remains authoritative for later runtime and MCP readiness.*

## Workspace binding and runtime selection

A graph invocation with server execution context requires both a thread ID and a workspace payload. `make_graph()` validates that binding and selects the workspace runtime; it does not let a client select an arbitrary graph or model environment. `POST /dcode/threads/{thread_id}/workspace` resolves the server-side workspace policy, binds it durably to the thread, initializes the LangGraph thread row, and returns the validated binding plus MCP presentation data. Client-provided policy is only a session claim: unknown request fields are rejected, project-policy fields cannot be claimed by the client, and a mismatching claim is a conflict.

The server caches a runtime by workspace identity and full runtime fingerprint, with a bounded LRU of 32 entries. It reuses expensive server-owned resources—agent, sandbox backend, MCP discovery, and compaction policy—rather than rebuilding them per request. Access-policy or project-policy drift after binding fails closed with a workspace conflict and allowlisted diagnostics. By contrast, a changed model, model parameters, prompt, or other runtime-only setting changes the runtime cache key and rebuilds a runtime while preserving the durable thread binding and checkpoints. A process-wide sandbox and LangSmith tracing configuration impose additional sharing constraints: incompatible workspaces are refused rather than retargeting an existing process-wide resource.

## Private dcode HTTP boundary

`offload_api.app` mounts dcode-specific routes with `include_in_schema=False`, separate from public LangGraph graph APIs. These include launch metadata and MCP status, workspace bind, model resolution/catalog, side-question and accounting endpoints, and server-owned `offload`, `handoff`, and cancellation operations. The route set is an implementation boundary for the bundled dcode client, not a general externally stable API; a custom or older graph server may not register it, which `RemoteAgent` reports explicitly for offload.

A `RemoteAgent` caches validated workspace descriptors by thread. Before streaming it puts the descriptor into graph context; before a stateful operation it ensures the HTTP thread row exists because checkpoint persistence and LangGraph's live-thread registration are separate after a server restart. Local sessions additionally attach their lease token as a request header, keeping thread ownership outside the client-supplied graph configuration.

## Server-authoritative models and catalogs

Model creation stays on the inference host. The launch route returns validated, provider-independent `ModelMetadata`; the thread routes validate request shape and workspace binding before resolving a proposed main or auxiliary model in the bound runtime's saved environment. The client applies returned metadata to its local runtime display state and does not construct a provider model. Failed validation or configuration yields 422, binding conflict yields 409, and unavailable environments or unexpected resolution failures yield 503; a failed switch leaves the active client selection intact.

The private workspace-bound `POST /dcode/threads/{thread_id}/models` endpoint validates catalog requests, verifies the thread workspace, and discovers the catalog in the server's saved model environment; it applies workspace profile overrides only for the main purpose. `ModelCatalog` carries only strict presentation and readiness data: scalar whitelisted profile fields with override provenance, provider readiness and labels without credential values, allowed-model policy, and the retained current spec; arbitrary profile extensions and constructor data do not cross the process boundary.

When connected to a server, the app delegates main and auxiliary picker catalog loading to `RemoteAgent.aget_model_catalog()` with the current thread, while the auxiliary path explicitly uses `purpose="auxiliary"`; local discovery is retained only as a disconnected bootstrap fallback. A server-backed `ModelSelectorScreen` renders catalog-supplied policy, profiles, readiness, and installation metadata while keeping local preferences, and it avoids local provider discovery and inference: unknown explicit providers remain unknown and ambiguous IDs are deferred to inference-host resolution. See [configuration layering](/openwiki/concepts/config-layering.md).

## Server-owned offload and handoff

Offload compacts a persisted thread without turning compaction into a client-side graph mutation. The client generates one opaque operation ID, ensures/binds the workspace and live thread, and repeatedly posts context plus the map of accumulated hook responses. A server round either completes or returns one typed hook interrupt. It does not retain a suspended coroutine: it re-executes from the checkpoint on the next round and replays prior deterministic answers. The client bounds distinct hook fulfillments at 32 and, if cancelled, calls the cancellation route and waits for the server's terminal `cancelled` or `finished` acknowledgement before propagating cancellation.

The server serializes an offload per thread and refuses active, interrupted, unregistered, or pending-work threads. It reads a checkpoint, runs the shared server runtime's offload operation in a dedicated execution namespace, then verifies that the checkpoint did not advance before committing. The commit allowlists only `OffloadStateUpdate` channels—never `messages`—and couples drained cost records to state settlement. A handoff instead preserves the source conversation, saves cost and a recovery transcript, and returns its summary for a new thread.

An archive write happens after the summary reservation and is linked back into checkpoint state. If a write failure may already have advanced the checkpoint, cost remains claimed to avoid double charging and the operation reports an indeterminate result; if the checkpoint is unchanged, costs are rolled back. Thus 409 means no offload state was committed, 503 means no runtime was available, and a 500 indeterminate-write response must be surfaced as actionable rather than blindly retried.

```mermaid
sequenceDiagram
    participant Client as RemoteAgent
    participant API as offload route
    participant Graph as thread checkpoint
    participant Hooks as client hooks
    Client->>API: operation ID context and replies
    API->>Graph: verify idle and read checkpoint
    API->>API: execute offload in operation namespace
    alt hook needed
        API-->>Client: hook interrupt
        Client->>Hooks: fulfill invocation
        Client->>API: same operation ID plus reply map
    else complete
        API->>Graph: verify checkpoint and commit allowed update
        API-->>Client: typed result
    end
```

*Offload retries replay a deterministic operation against the same checkpoint; only a validated, quiescent thread can receive the final update.*

## Hooks v2: client policy, server lifecycle position

A `HooksRuntime` freezes one client session's validated snapshot, transcript materialization, hook engine, trust decision, presenter, and fulfillment ledger; it exposes the configured server event names and prevents execution of loaded project hooks when its frozen workspace is not trusted. Hooks v2 merges trusted project, user, and plugin configuration in precedence/reduction order, computes a canonical snapshot ID, and excludes project configuration unless workspace trust permits it.

The client supplies the snapshot ID and enabled server event names as run context. `ServerHooksMiddleware` decides whether a graph-safe lifecycle boundary should interrupt; the client validates, deduplicates, and executes the corresponding local handler, then resumes with a typed decision. Server hook middleware checkpoints a session gate and refuses a resume whose hook snapshot or enabled-event set changed during the active turn; events are inactive unless context supplies both a snapshot ID and an enabled event list.

Server-owned hook invocations cross LangGraph as a typed `hook_invocation` interrupt, and the client validates the runtime snapshot, deduplicates execution by snapshot and invocation ID, then returns a typed resume response whose invocation and snapshot are revalidated by the server. `PreToolUse` can deny, explicitly allow, ask through HITL, add context, or rewrite a local execute command before tools run; explicit per-call outcomes prevent duplicate approval prompts, while post-tool events are deferred until committed results reach the next model boundary and pending records are then removed.

The Textual and headless clients both construct a HooksManager, apply its snapshot context, and fulfill server hook interrupts; headless uses explicit-only project-hook trust so persisted interactive trust cannot authorize repository commands in CI. Focused server lifecycle tests verify that private hook state cannot leak from one or parallel subagents into the parent and that a pre-tool deny remains effective through a real graph checkpoint/resume round trip.

## Terminal status and ACP

The Program Status implementation validates OSC 7501 record combinations and encodes sanitized, base64 text; its reporter suppresses duplicate reports, never lets cosmetic output failures raise, and normally clears reported records at interpreter exit. Interactive `DeepAgentsApp` reports status through `AgentStatusTracker`, whose blocker state takes precedence over working and previous outcomes and whose close clears terminal records; headless starts as working and retains a final done or error report rather than clearing it at exit.

ACP is an in-process graph adapter that persists Auto approval-mode state per session, injects trusted prompt metadata into the final human message, and supplies an Auto `CLIContextSchema` for every streamed graph request. It uses the graph store/checkpointer for its own ACP session lifecycle rather than a `RemoteAgent` or Textual presentation stack. See [ACP integration](/openwiki/integrations/acp.md), [MCP integration](/openwiki/integrations/mcp.md), and [run a dcode session](/openwiki/workflows/run-dcode-session.md).

## Change and test guidance

- Keep the server as the sole owner of provider construction, workspace policy resolution, runtime resources, checkpoints, and offload commits. A client may render metadata and execute trusted local hooks, but must not recreate server policy locally.
- Preserve early model readiness separately from full graph/MCP readiness. Do not make the TUI rediscover MCP, and do not expose raw startup or third-party error text through the status endpoint.
- Treat workspace claims as untrusted input. Preserve per-thread binding, drift refusal, cache keys that distinguish policy from runtime settings, and process-wide sandbox/tracing compatibility checks.
- Preserve offload's quiescence checks, checkpoint comparison, state-channel allowlist, cost settlement, deterministic hook replay, and cancellation acknowledgement. Retrying an indeterminate write can double-apply semantic work.
- Test boundary failures, not only happy paths: server port/health/startup-marker handling, model request validation and preserved selection on failure, workspace conflict/policy drift, catalog environment isolation and profile filtering, offload conflicts and cancellation, and headless explicit hook trust.
