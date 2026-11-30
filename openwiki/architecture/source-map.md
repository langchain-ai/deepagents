---
type: architecture source map
title: Source Map
description: Behavior-oriented routing for Talon runtime graph construction, request-scoped capabilities, host-owned delivery, configuration, and focused regression coverage.
tags: [talon, runtime, host, configuration, model-selection, mcp, file-delivery, source-map]
sources:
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
generated: { by: "openwiki/0.4.2", at: "2026-11-30T08:04:23.793Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-11-30T08:04:23.793Z
---

# Source Map

Use this page to locate the owner of a Talon state transition or channel boundary before changing it. It is organized around observable behavior rather than a file inventory. For operating context, see [Talon Runtime Integration](../integrations/talon.md), [Talon Scheduling](../concepts/talon-scheduling.md), [Runtime Behavior](./runtime-behavior.md), and the [Testing Guide](../testing/testing-guide.md).

## Change routing

| Change affects… | Start here | Ownership boundary | Focused coverage |
| --- | --- | --- | --- |
| Initial graph construction, approval changes, runtime-tool replacement, or subagent reload | `libs/talon/deepagents_talon/runtime.py` — `start`, `invoke`, `_replace_runtime_tools`, `reload_subagent_configuration` | The runtime alone compiles and publishes graphs. Candidate construction must finish before `tools`, subagents, or `_graph` are replaced. | `libs/talon/tests/test_runtime.py` |
| A turn's callbacks, authority, model, hooks, history scope, or cleanup | `runtime.py` — `DeepAgentRuntime.invoke`; declare request fields in `interfaces.py` | The host supplies request-scoped capabilities in `AgentRequest`; the runtime binds them around graph execution and resets context-local state. | `tests/test_runtime.py`; the feature-specific unit suite |
| `/model`, `/context-doctor`, or `/mcp-reload` command presentation | `libs/talon/deepagents_talon/host.py` | The host owns operator checks, persisted global selection, timeouts, and safe channel-facing messages. Optional runtime capabilities own the underlying operation. | `unit_tests/test_model_selection.py`, `unit_tests/test_context_doctor.py`, `tests/test_host.py` |
| Agent-created file delivery | `file_sending.py`, then `host.py` — `_file_handler` | The runtime exposes a turn-local tool and callback binding; the host retains chat eligibility and channel delivery authority. | `unit_tests/test_file_sending.py`, `tests/test_host.py` |
| A channel adapter or media transport | `interfaces.py` — `ChannelAdapter`, `ChannelMedia`, `SendResult`; then the channel implementation | Adapters receive a locally staged `ChannelMedia` and report `SendResult`; runtime code must not acquire provider upload APIs. | `unit_tests/test_file_sending.py` plus the adapter attachment suite |
| Assistant identity, home layout, or environment validation | `libs/talon/deepagents_talon/config.py` | `TalonConfig` namespaces local state by validated assistant ID and materializes private state directories and default approvals. | `libs/talon/tests/test_config.py` |

## Runtime construction and safe replacement

`DeepAgentRuntime.start()` resolves subagents, ensures the approval store has a snapshot, and builds the initial graph. Graph construction assembles the backend tools, approval tools and interrupt policy, subagents, middleware, diagnostics, and checkpointer. It is runtime-owned work: neither the host nor a channel adapter constructs a graph.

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

Automatic refresh catches failures, marks saved MCP changes inactive, logs the problem, and retains the old graph. Explicit `reload_mcp_configuration()` follows the same replacement path but re-raises so that the host can return a generic failure. Subagent definitions are deliberately not automatically reloaded; `reload_subagent_configuration()` validates and compiles their replacement for later turns. `get_agent_tools` reports both inactive saved changes and whether the current turn retained a previous graph.

## Invocation scope: authority is per turn

`AgentRequest` is the narrow host-to-runtime handoff. Its callback fields are hidden from representations and equality comparisons, and its `model` documentation reserves model population for the host rather than inbound metadata. In `invoke()`, `DeepAgentRuntime` establishes the graph and approval snapshot before binding the operator approval flag, pending background results, cron origin, authorization and breakout handlers, hooks, progress and question handlers, file sender, history context, session protection, selected model, and effort. Its `finally` block resets the context-local bindings even when graph execution fails or is cancelled.

The host creates these callbacks from a live channel turn. In particular, background-delivery turns withhold interactive approval and authorization callbacks, and each handler can decide whether the turn is still active. Add a callback capability as an explicit `AgentRequest` field and bind/reset it in the runtime; do not smuggle authority through untrusted channel metadata.

`AgentResult.background_results` is also intentionally split across owners: the runtime acknowledges results the model consumed, while the host decides whether its final reply was actually delivered and can requeue results for a superseded or discarded response.

## Host commands and model selection

The host is the channel-facing policy layer for optional capabilities. `/context-doctor` uses the host-resolved agent thread and the current global model selection, waits no longer than ten seconds, and turns runtime errors into a non-diagnostic response. `/mcp-reload` detects absence of `MCPReloadableRuntime`, logs underlying errors, and exposes only unavailable, success, or generic-failure status.

`/model` may list the catalog, but only an operator can change the assistant-wide selection. Before persisting a non-default selection, the host asks the runtime to validate and build it; selecting `default` clears persisted override state. A new `_Turn` captures the global selection and effort before invocation, so a concurrent command affects subsequent turns rather than mutating an active request.

`ModelSelection` discovers models only for credentialed providers in Talon's environment, includes the startup default, requires an exact `provider:model` match, and caches successfully built non-default models. The runtime resolves the request model under a turn scope; a stale unavailable choice logs once and falls back to the graph default rather than failing the conversation. `ModelSelectionMiddleware` uses that scoped override for main-agent model calls, avoiding graph recompilation; effort settings are likewise turn-scoped and not applied to subagents.

## Agent-to-channel file delivery

`build_send_file_tool()` reads through the agent backend, so the same tool can access local-workspace or remote-sandbox files. It rejects subagent execution and turns without a bound file handler, reads one file under the configured byte limit, sanitizes the recipient-visible basename, and invokes the scoped handler. Backend-read problems become tool text; channel transport failures are reduced to generic text before they reach model context.

The host supplies the handler for a live turn. It refuses delivery after a newer generation, reset, or terminal authorization makes that turn ineligible, then delegates staging and upload to `send_file_to_channel()`. That function creates a fresh `0700` directory under `outbound_media_dir`, writes a sanitized filename with exclusive no-follow creation and `0600` permissions, derives `ChannelMedia.media_type`, uses the shared retry helper, and removes the staging directory on either outcome. The adapter owns `send_media`; it is never given an agent backend path.

## Configuration and lifecycle boundary

`TalonConfig.from_env()` accepts a restricted runtime environment, validates the assistant ID and selected configuration values, and derives the assistant home from `DEEPAGENTS_TALON_HOME` or `~/.deepagents`. The ID becomes the state namespace. `ensure_home()` creates the home and its manifest, agents, cron, channel, and inbound-media directories with private permissions, installs defaults, and ensures `tools.json` contains usable tool approvals without overwriting an existing valid custom file. Unsafe IDs, malformed approvals, and symlinked home use for the checkpoint path are rejected rather than silently redirected.

Runtime shutdown is deliberately conservative: `DeepAgentRuntime.stop()` closes session integrations, cancels background work, and only releases the graph/checkpointer after workers stop. If cancellation cannot finish, it leaves resources open and raises, allowing host shutdown to report a component failure without risking writes against a closed checkpointer.

## Protocol boundaries and focused tests

`AgentRuntime` supplies lifecycle, invocation, and interrupted-turn recovery. Capability interfaces such as `ContextDoctorRuntime`, `ModelSelectableRuntime`, `MCPReloadableRuntime`, and `InboundMediaRuntime` are runtime-checkable and optional, so host commands degrade cleanly with alternate runtimes. `ChannelAdapter` is the required delivery contract: it accepts staged `ChannelMedia` and returns `SendResult`, keeping transport errors and retryability at the channel boundary.

Use the smallest suite that crosses the changed boundary:

- **Runtime construction and invocation:** `libs/talon/tests/test_runtime.py` covers initial graph setup, tool refresh, transactional MCP reload, approval replacement, graph stability at an approval interrupt, backend wiring, subagent resolution, configuration-derived runtime behavior, and shutdown/retry cases. It is the focused runtime regression boundary; keep test doubles at the graph seam rather than requiring live models or channels.
- **Configuration:** `libs/talon/tests/test_config.py` covers environment filtering and state-home creation, default and custom approval files, invalid approval preservation, safe checkpoint paths, default home selection, and unsafe assistant IDs.
- **Commands and models:** use `unit_tests/test_context_doctor.py` for diagnostics thread routing and safe failure behavior, `unit_tests/test_model_selection.py` for operator gating, persistence, catalog admission, caching, fallback, and selected-model behavior, and `tests/test_host.py` for command routing and channel-facing MCP reload messages.
- **File delivery:** `unit_tests/test_file_sending.py` covers backend reads, size limits, subagent/no-handler denial, transport-error redaction, filename sanitization, private staging, cleanup, media type, and runtime handler binding. Pair host wiring changes with `tests/test_host.py`.
- **Adapters:** run the affected channel's attachment/media tests in addition to shared file-delivery tests. Preserve the `ChannelMedia`/`SendResult` boundary rather than adding provider-specific upload logic to the runtime.
