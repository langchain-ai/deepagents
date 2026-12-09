---
type: integration architecture
title: Sandbox Partner Integrations
description: Compatibility and lifecycle boundaries for dcode's optional remote sandbox adapters and the separate QuickJS JavaScript REPL middleware. Covers provider ownership, QuickJS persistence and recovery, bridge bypasses, and operational limits.
tags: [sandbox, backends, integrations, dcode, talon, quickjs]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
sources:
  - id: openwiki-source-05106e66a949150d557266a2
    resource: repo://libs/code/deepagents_code/agent.py
  - id: openwiki-source-bcf1f68e7989964d2fcec7aa
    resource: repo://libs/code/deepagents_code/integrations/sandbox_factory.py
  - id: openwiki-source-668d65d09330d04370b47300
    resource: repo://libs/code/deepagents_code/integrations/sandbox_registry.py
  - id: openwiki-source-a9eb680bb6bdae179f52a3ac
    resource: repo://libs/code/deepagents_code/server_graph.py
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-d4463137befa776cd47750d4
    resource: repo://libs/deepagents/deepagents/backends/sandbox.py
  - id: openwiki-source-7c1cff57fb2b25a4a7848547
    resource: repo://libs/partners/daytona/langchain_daytona/sandbox.py
  - id: openwiki-source-da577cbe81ec29338f1388b2
    resource: repo://libs/partners/daytona/pyproject.toml
  - id: openwiki-source-5e387cb8bab7ca8537e7d97c
    resource: repo://libs/partners/modal/langchain_modal/sandbox.py
  - id: openwiki-source-936554ac5f0a201f8696be25
    resource: repo://libs/partners/modal/pyproject.toml
  - id: openwiki-source-d9c18bfeefee4cf1b97c630a
    resource: repo://libs/partners/quickjs/langchain_quickjs/_fs.py
  - id: openwiki-source-9015d76fe513ec6a3f55fe3d
    resource: repo://libs/partners/quickjs/langchain_quickjs/_prompt.py
  - id: openwiki-source-7aacd0cb896e1f405740f0f4
    resource: repo://libs/partners/quickjs/langchain_quickjs/_ptc.py
  - id: openwiki-source-f774b021a408b0156ed93a4b
    resource: repo://libs/partners/quickjs/langchain_quickjs/_repl.py
  - id: openwiki-source-817f587aa5157a14a76483d6
    resource: repo://libs/partners/quickjs/langchain_quickjs/_snapshot.py
  - id: openwiki-source-e93ea9e1f8eb3113683abb76
    resource: repo://libs/partners/quickjs/langchain_quickjs/middleware.py
  - id: openwiki-source-b38d20ec21c25c8c726dc1b6
    resource: repo://libs/partners/quickjs/pyproject.toml
  - id: openwiki-source-06bd07c824730c626bd7efd5
    resource: repo://libs/partners/quickjs/tests/unit_tests/test_prompt_modes.py
  - id: openwiki-source-cf029b27d1ea908d55e21938
    resource: repo://libs/partners/quickjs/tests/unit_tests/test_slot_cleanup.py
  - id: openwiki-source-cbe167006ecbe803d01c6520
    resource: repo://libs/partners/runloop/langchain_runloop/provider.py
  - id: openwiki-source-8d2c8381956c1c023bcdb565
    resource: repo://libs/partners/runloop/pyproject.toml
  - id: openwiki-source-40e8a550220e87f9adcd8bec
    resource: repo://libs/partners/runloop/tests/unit_tests/test_provider.py
  - id: openwiki-source-edb310aff3786a7a99593231
    resource: repo://libs/partners/vercel/langchain_vercel_sandbox/sandbox.py
  - id: openwiki-source-03a39f44d8ccfde2fd47e57a
    resource: repo://libs/partners/vercel/pyproject.toml
  - id: openwiki-source-c64591d362571e75b3dc3c64
    resource: repo://libs/partners/vercel/tests/unit_tests/test_sandbox.py
  - id: openwiki-source-580d91c607e0a09e0659e565
    resource: repo://libs/talon/deepagents_talon/sandbox.py
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Sandbox Partner Integrations

The partner distributions adapt provider resources to the Deep Agents sandbox-backend contract. They do not impose one shared provisioning or security policy: credentials, images or blueprints, egress, mounts, lifetime, and cleanup remain provider configuration. `langchain-quickjs` is deliberately different: it is in-process JavaScript REPL middleware, **not** a remote sandbox backend.

## Published packages, extras, and checkout wiring

The table is wheel metadata—the constraints an installer receives—not a report of local checkout resolution.

| Distribution | Version | Python and Deep Agents contract | Provider or runtime dependency |
| --- | --- | --- | --- |
| `langchain-daytona` | `0.0.9` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `daytona>=0.197.0,<1` |
| `langchain-modal` | `0.0.8` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `modal>=1.5.3` |
| `langchain-runloop` | `0.0.7` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `runloop-api-client` |
| `langchain-vercel-sandbox` | `0.0.2` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `vercel>=0.5.9` |
| `langchain-quickjs` | `0.4.0` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `quickjs-rs>=0.3.0,<0.4.0`, bounded LangChain/LangGraph dependencies, and `bsdiff4>=1.3.0` |

`deepagents-code` / `dcode` requires Python `>=3.14,<3.15`, pins `deepagents==0.7.44`, and installs `langsmith[sandbox]>=0.16.7` and `langchain-quickjs>=0.4.0,<0.5.0` as normal dependencies. Its `agentcore`, `daytona`, `modal`, `openshell`, `runloop`, and `vercel` extras select provider distributions; `all-sandboxes` combines those six. The retained `quickjs` extra is empty for backwards-compatible install commands because QuickJS is already installed.

The dcode checkout maps `deepagents`, `deepagents-acp`, and the Daytona, Modal, QuickJS, Runloop, and Vercel packages to editable sibling paths under `[tool.uv.sources]`. These are local development substitutions, not published-wheel requirements or compatibility promises.

## Shared remote-sandbox contract

A `BaseSandbox` implementation supplies a stable `id`, command `execute()`, and byte `upload_files()` / `download_files()` primitives. The base class derives listing, literal grep, glob, paginated read, write, edit, and delete from those primitives. These conveniences do not reduce the authority of provider command execution.

```mermaid
flowchart TD
    Agent["Agent file and execute tools"] --> Backend["BaseSandbox"]
    Backend --> Execute["Provider execute"]
    Backend --> Transfer["Provider upload and download"]
    Execute --> Derived["Derived list read grep glob edit delete"]
    Transfer --> Write["Write and large edit payloads"]
```

*The common backend derives agent-facing operations from provider execution and byte transfer.*

`execute_with_offload()` is opt-in. A backend enabling capture offload retains oversized combined output at a sandbox path and returns a preview without changing the exit code; disabled backends execute unwrapped. `read()` uses a server-side pagination script, returns text or base64 binary data, caps rendered text at 500 KiB, and turns malformed server replies into structured errors. `write()` has a parent-directory preflight before upload. An edit rejects an empty `old_string`, replaces inline through 50,000 bytes, and otherwise transfers temporary old/new payloads for server-side replacement.

The derived operations assume a POSIX-like shell, `python3`, and command-line utilities. Permission rules and shell quoting are not containment: scope the provider's credentials, egress, mounts, resource limits, and lifecycle to the workload. In particular, delete can reach—and partially remove—whatever the underlying execute authority can reach.

## dcode lifecycle and provider adapters

`create_sandbox()` resolves built-in, configured, and entry-point providers; rejects unsupported or conflicting snapshot inputs; optionally runs setup after acquisition; and deletes only sandboxes it created. The server graph retains that factory context for process lifetime. Missing packages, invalid configuration, and startup failures are surfaced rather than silently falling back to host execution.

When `create_cli_agent()` receives a remote sandbox backend, agent file operations and `execute` use it rather than local shell middleware. QuickJS interpreter enablement is rejected with a remote sandbox. Custom providers remain available through configuration or the `deepagents_code.sandbox_providers` entry-point group.

| Adapter | Command behavior | Transfers and lifecycle |
| --- | --- | --- |
| Daytona | Creates a provider session for every command, polls completion, then combines logs. | Relative transfer paths are rejected. |
| Modal | Runs `bash -c`, waits for stdout/stderr, and defaults to 30 minutes. | Filesystem byte operations are processed path by path; recognized exceptions become per-path failures. |
| Runloop | Calls `devbox.cmd.exec`, combines stdout/stderr, and defaults to 30 minutes. | Can attach to or create a devbox; shutdown is separate. |
| Vercel | Starts detached `bash -lc` and waits locally. | Relative paths are rejected; reads are per path and valid writes are a provider batch. |

Daytona applies one deadline across session creation, command start, polling, and normal log retrieval. A timeout returns `124`; partial-log recovery and session deletion share a two-second best-effort grace period.

Vercel's local wait timeout compensates for SDK `wait()` lacking native timeout/cancellation. It attempts to kill the detached command and returns `124`; a completed command whose log fetch fails retains its exit code with unavailable output. Combined output is truncated at 100,000 characters. A batched-write failure applies its mapped provider error to every valid path in the batch.

Runloop attaches to an explicit devbox ID or creates one. Blueprint selection is `RUNLOOP_SANDBOX_BLUEPRINT_ID`, then explicit `snapshot`, then `RUNLOOP_SANDBOX_BLUEPRINT_NAME`; a named blueprint is built only if absent, while a non-ready name match fails rather than being rebuilt.

## Talon consumes dcode provisioning, but owns routing

Talon lazily imports dcode's factory only when its sandbox option is enabled. It retains explicitly attached sandboxes and closes owned ones. Startup errors become `SandboxStartupError`, rather than falling back to host execution.

Its `CompositeBackend` sends defaults—including every `execute`—to the remote sandbox, while routing only `skills/`, `memory/`, and `/blobs/` to protected, virtual host `FilesystemBackend` instances. This keeps assistant state such as `tools.json` outside the sandbox's default reach and allows blobs to outlive a recreated sandbox. It is not a claim that all host-side processing or external tools are sandboxed; see [Talon Runtime Integration](talon.md).

## QuickJS REPL: local runtime, not remote containment

`CodeInterpreterMiddleware` adds an `eval` tool backed by a QuickJS worker, runtime, and context slot. Slots are keyed by a private LangGraph-thread slot ID and configuration, so conversations do not share globals. The process registry keeps at most 32 warm slots; on pressure it closes least-recently-used, unleased, non-evaluating slots. An evaluation is never queued behind another evaluation on its slot: a concurrent request gets a `ConcurrentEval` outcome.

The QuickJS VM begins with no built-in filesystem, network, standard library, or real-clock API. It is therefore useful for local JavaScript computation, but it is not a substitute for a remote provider sandbox: enabling a host bridge grants the selected backend's authority, not an additional isolation boundary.

### Persistence modes, snapshots, and recovery

`mode` defaults to `thread`. In `thread` mode, variables and functions persist across calls and turns: after an agent run, the middleware snapshots changed state into checkpoint state and keeps a matching context warm. Snapshot records are a full `snap` anchor or a `patch` delta against the prior materialized snapshot; the `DeltaChannel` reducer reconstructs the full bytes. A patch is used only when smaller than a new anchor. Snapshots exceeding `max_snapshot_bytes`—defaulting to the memory limit—are dropped.

`turn` preserves state only among calls in the current turn and closes the context after the agent; `call` closes it after every evaluation. No VM is allocated for a model-only turn. Before a new agent run, a live context is retained only when it matches the checkpoint snapshot. A context left by a failed or cancelled run is closed so the next evaluation restores the last checkpointed state instead of uncheckpointed mutations. Resuming an interrupt is different: because `before_agent` does not run, the paused live context remains available.

With `snapshot_signing_key`, each materialized `thread` snapshot receives an HMAC-SHA256 tag over a domain-separated message containing the slot ID and snapshot bytes. Missing or invalid tags are rejected and cleared before restore; without a key, persisted snapshots have no integrity check. A restore failure returns an evaluation error, clears saved state, and does not execute the requested code.

```mermaid
sequenceDiagram
    participant Agent
    participant Middleware
    participant Slot
    participant Checkpoint
    Agent->>Middleware: eval code
    Middleware->>Slot: restore verified snapshot if needed
    Slot-->>Middleware: evaluate JavaScript
    Middleware-->>Agent: result or recoverable error
    Agent->>Middleware: after agent in thread mode
    Middleware->>Slot: create snapshot if changed
    Middleware->>Checkpoint: snap or patch record and optional HMAC
```

*Thread mode restores authenticated checkpoint state before evaluation and writes a compact snapshot record after a successful agent lifecycle.*

### Prompt contract and execution limits

The middleware renders mode-specific system-prompt text, eval-tool argument documentation, and tool descriptions. It tells the model whether state is thread-, turn-, or call-scoped; advertises top-level `await`; requires one `eval` at a time; and reflects configured timeout, heap, console capture, result limits, filesystem, PTC, and subagent capabilities. With defaults, the heap limit is 64 MiB, VM execution timeout is 5 seconds per evaluation, and returned result and captured console output are independently limited to 4,000 characters. VM timeout does **not** include wall-clock time awaiting Python host calls; `timeout=None` can leave a runaway evaluation that asyncio cancellation cannot stop.

The top-level `task()` bridge is enabled by default only when the agent has a Deep Agents task tool. It dispatches on the parent event loop and accepts a description, subagent type, optional label, and optional response schema. A semaphore limits simultaneous calls **per REPL** to 32 by default; excess calls wait. This is neither a process-wide admission control nor a total-dispatch budget. Disable `subagents` or apply external admission controls when that boundary is unsuitable.

### Direct bridges bypass ordinary controls

QuickJS bridge authority must be reviewed separately from ordinary agent tools:

- `fs` is disabled by default. When enabled, its asynchronous Node-style `readFile`, `writeFile`, `readdir`, `access`, and `rm` operations call the backend directly. They are UTF-8 text operations and normalize paths, but **do not inherit ordinary filesystem permissions or per-tool HITL/`interrupt_on` approval**. It can read, write, or delete anything the backend reaches. On a non-virtual local filesystem backend, that means host files.
- PTC is disabled unless the `ptc` allowlist selects tools. Selected names are exposed as `tools.<camelCaseName>()`; invalid JavaScript identifiers are rejected, duplicates are removed, the evaluator excludes itself, and `task` is reserved for the top-level bridge. PTC calls also run through the REPL bridge rather than `ToolNode`, so **they do not inherit per-tool HITL/`interrupt_on` approval**.
- One evaluation has a shared host-call budget: both PTC `tools.*` calls and `fs` operations consume `max_ptc_calls`, default 256. `None` removes that budget and permits unbounded host-call loops. A subagent `task()` dispatch is not counted by that PTC budget.
- `task()` itself is inside the already approved `eval`, so it also bypasses parent-level per-dispatch HITL. Approval middleware configured inside a declarative subagent still applies. Gate `eval`, use ordinary `task`, or disable subagents when parent-side approval is required.

These bypasses are intentional control-flow properties, not vulnerabilities fixed by choosing a remote backend: QuickJS cannot be enabled together with dcode's remote sandbox mode, and it must never be described as that backend's permission layer. See [Permissions and Human-in-the-Loop](../concepts/permissions-hitl.md), [State Persistence](../concepts/state-persistence.md), and [Filesystem Tools](../concepts/tools-filesystem.md).

## Focused verification

For shared backend changes, test paginated/binary reads, malformed output, preflight failures, large-edit temporary transfers, and capture-result preservation. Provider changes should cover Daytona deadline cleanup, Modal per-file mapping, Runloop attachment/blueprint selection, and Vercel timeout/kill, unavailable logs, truncation, and batch-write failures.

QuickJS's focused tests cover mode-specific prompt rendering, cross-turn snapshots including top-level `await`, HMAC behavior and snapshot replay, stale-slot cleanup after failed or cancelled runs, interrupt-resume behavior, filesystem bridge semantics, PTC budgets, and subagent event/replay behavior. The key regression boundary is that recovery must restore checkpointed state, not retain mutations from a run that never reached `after_agent`.
