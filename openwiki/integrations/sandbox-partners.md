---
type: integration architecture
title: Sandbox Partner Integrations
description: Optional dcode sandbox packages adapt provider resources to the Deep Agents sandbox backend contract. This page documents the shared execution and file-transfer behavior, provider-specific lifecycle semantics, and the distinct in-process QuickJS integration.
tags: [sandbox, backends, integrations, file-transfer, execution, quickjs]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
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
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Sandbox Partner Integrations

`deepagents-code` can place its shell and file tools over a sandbox backend rather than local shell middleware. The optional partner packages adapt an already-created Daytona sandbox, Modal sandbox, Runloop devbox, or Vercel Sandbox to that interface. They are adapters, not a common provisioning or security policy: configure provider credentials, image or blueprint, egress, mounts, lifetime, and cleanup with the selected provider.

`langchain-quickjs` is deliberately different. It is agent-process JavaScript middleware, not a remote sandbox. It contributes an `eval` tool and only gains host authority through explicit programmatic-tool, task, or filesystem bridges.

## Packages and selection

| Distribution | Version | Python and Deep Agents | Provider/runtime dependency |
| --- | --- | --- | --- |
| `langchain-daytona` | `0.0.9` | Python `>=3.11,<4.0`; `deepagents>=0.7.43,<0.8.0` | `daytona>=0.197.0,<1` |
| `langchain-modal` | `0.0.8` | Python `>=3.11,<4.0`; `deepagents>=0.7.43,<0.8.0` | `modal>=1.5.3` |
| `langchain-runloop` | `0.0.7` | Python `>=3.11,<4.0`; `deepagents>=0.7.43,<0.8.0` | `runloop-api-client` |
| `langchain-vercel-sandbox` | `0.0.2` | Python `>=3.11,<4.0`; `deepagents>=0.7.43,<0.8.0` | `vercel>=0.5.9` |
| `langchain-quickjs` | `0.4.0` | Python `>=3.11,<4.0`; `deepagents>=0.7.43,<0.8.0` | `quickjs-rs>=0.3.0,<0.4.0`, bounded LangChain/LangGraph, and `bsdiff4` |

Install the desired integration directly, or use the `deepagents-code` extra. The code distribution has `langsmith[sandbox]` and QuickJS in its base dependencies; its sandbox extras include `agentcore`, `daytona`, `modal`, `openshell`, `runloop`, and `vercel`, and `all-sandboxes` combines all six. The legacy `quickjs` extra is intentionally empty because QuickJS is already installed.

When the code-agent factory receives a remote sandbox, that object supplies execution and file tools instead of local shell middleware. It rejects `enable_interpreter=True` in that mode, so `js_eval` is never mistaken for a second execution boundary.

## The backend contract and derived operations

A `BaseSandbox` implementation must provide a stable `id`, `execute()`, `upload_files()`, and `download_files()`. `execute()` returns combined output, an exit code (which may be unknown), and a truncation flag; transfer methods return an ordered response for every requested path and should report individual failures in those responses. The default async methods delegate to the synchronous implementation unless an adapter overrides them.

Everything else is derived from those primitives. This makes provider adapters small, but also imposes image requirements: the derived file operations run shell commands and server-side Python in the sandbox. `BaseSandbox` is not an authorization boundary; quoting protects command construction but does not reduce whatever filesystem and shell reach the underlying `execute()` exposes.

```mermaid
flowchart TD
    Agent["Agent filesystem and execute tools"] --> Backend["BaseSandbox"]
    Backend --> Exec["Provider execute"]
    Backend --> Transfer["Provider upload and download"]
    Exec --> Derived["ls read grep glob edit delete"]
    Transfer --> Write["write and large edit payloads"]
```

*The common backend derives agent-facing operations from provider command execution and byte transfer.*

### Execution and output capture

`execute_with_offload()` is an opt-in optimization for `FilesystemMiddleware`. A backend with `enable_capture_offload=True` runs a wrapper that captures combined command output in the sandbox: output within the inline limit returns normally; larger output stays at the requested capture path and only a preview returns. The capture size is capped without killing the command, preserving its exit code. The default is `False`, which returns the provider result unwrapped so the caller can apply generic output handling. None of the four partner adapters enables this flag today.

The base class implements `ls`, literal `grep`, and `glob` by executing generated commands. A grep glob without `/` filters basenames; a glob with `/` is evaluated relative to the search root. `grep` can stop after a total `max_count` and marks only dropped results as truncated. Glob traversal bounds pattern expansion, matches, and time and exposes errors or partial-result warnings rather than silently claiming an exhaustive search. Async grep and glob add an outer wait timeout because the remote command can otherwise wedge.

`read()` executes a server-side pagination script: text is UTF-8 and line-paged, while binary content returns base64. Text rendering is capped at 500 KiB and includes a continuation instruction when clipped. A negative offset is normalized to the beginning; a non-positive limit produces an empty successful window; an empty file instead receives the empty-file reminder. Malformed provider output becomes a `ReadResult.error`, not an exception escaping the backend.

### Writes, edits, and deletion

`write()` first creates parent directories using a small server-side preflight, then transfers UTF-8 bytes through `upload_files()`. A failed preflight skips the upload. The two calls have an inherent time-of-check/time-of-use window; adapters overriding `write()` should retain the preflight behavior.

For edits, an empty `old_string` fails before any remote call. Combined replacement payloads up to 50,000 bytes use one server-side Python replacement. Larger payloads upload randomized `/tmp/.deepagents_edit_...` old/new files and run a server-side replacement, keeping the source file in the sandbox; if the server script cannot produce valid JSON, cleanup is attempted best-effort. Both paths reject absent or ambiguous matches unless `replace_all=True`, preserve the matching LF/CRLF style, and report structured errors. `delete()` probes for an existing file or symlink and then runs recursive `rm -rf`; it can delete any path the sandbox shell can reach, and partial deletion remains possible when `rm` fails.

## Provider adapters and lifecycle

| Adapter | Command behavior | File-transfer behavior and lifecycle |
| --- | --- | --- |
| Daytona | Creates a fresh provider session per command, starts asynchronously, polls status, then combines stdout and stderr. | Rejects relative transfer paths. The caller owns the wrapped sandbox; the command session is deleted in `finally`. |
| Modal | Runs `bash -c` and waits for stdout/stderr, with a 30-minute default. | Uses Modal filesystem byte APIs; known filesystem exceptions become per-path structured errors, so a batch continues. |
| Runloop | Calls `devbox.cmd.exec`, combines stdout/stderr, and uses a 30-minute default. | Delegates each file operation to the devbox file API. `RunloopProvider` creates or attaches the devbox and separately exposes shutdown. |
| Vercel | Starts detached `bash -lc`, then waits locally. | Rejects relative paths; reads are per path and writes are one provider batch. |

Daytona applies one deadline across session creation, command start, polling, and normal log retrieval. On timeout it returns exit code `124`, uses a shared two-second grace period for partial-log recovery and session deletion, and logs cleanup failures. A Daytona SDK request timeout does not prove that a session was not created, so cleanup is still attempted.

Vercel implements its own timeout because the SDK wait lacks timeout/cancellation. On expiry it tries to kill the detached command and returns `124`; a failed kill is logged because the command may continue and incur cost. A completed command whose log fetch fails keeps its exit code and reports unavailable output. Combined output is capped at 100,000 characters with `truncated=True`. A failed Vercel batch write assigns the mapped provider error to every valid path in that batch; unknown provider errors are surfaced rather than guessed as missing files.

Runloop attachment translates a missing devbox ID to `KeyError`. For a new devbox, blueprint selection is `RUNLOOP_SANDBOX_BLUEPRINT_ID`, then explicit `snapshot`, then `RUNLOOP_SANDBOX_BLUEPRINT_NAME`; no selection creates an empty devbox. A named blueprint is built only when absent; a matching blueprint that is not ready fails rather than being rebuilt. `delete(sandbox_id=...)` shuts down the devbox.

## Security and operations

A remote sandbox is an execution and file authority boundary only to the degree configured at the provider. Its commands can access all paths and credentials available to the provider resource, and the generic `delete()` is recursive. Scope credentials, egress, mounts, and resource cleanup for the expected workload; do not treat file-tool permission rules as proof that raw `execute()` is restricted.

The derived file implementation expects a POSIX-like shell, `python3`, and utilities used by its commands. In particular, capture offload has shell/coreutils assumptions and stays disabled unless a backend explicitly proves compatibility. Provider adapters also differ in timeout meaning, cleanup, exception mapping, and batching; use their focused tests before changing execution or transfer semantics.

## QuickJS is not a remote backend

`CodeInterpreterMiddleware` owns private slot/snapshot state; a lazy process-local slot owns the QuickJS worker, runtime, and REPL context. A concurrent eval fails rather than queues. Thread mode snapshots interpreter state after a run, turn mode closes it after the run without persistence, and call mode closes it after each eval. The process-wide warm-slot registry is LRU-capped at 32 and only evicts unleased, non-evaluating slots.

QuickJS begins without filesystem capability. When enabled, its asynchronous Node-style `fs` bridge calls the selected backend directly, bypassing `FilesystemMiddleware`, `create_deep_agent` file permissions, and `interrupt_on`; it therefore grants all filesystem reach of that backend. Programmatic tool calling similarly runs through the REPL bridge rather than the normal `ToolNode`: it exposes only the configured filtered tools, excludes eval itself, shares the per-eval bridge-call budget with `fs`, and does not restore parent per-action HITL policy. A bounded `max_ptc_calls` is important because `None` permits unbounded host-call loops.

Top-level `task()` is a separate bridge to an eligible Deep Agents task tool. It validates task input and uses a per-REPL semaphore (default 32), not a process-wide quota. Eval patches callback configuration so PTC and tasks trace beneath the eval invocation. Task dispatch emits replay-stable custom-stream start and completion/error events when an eval ID exists; telemetry failures do not stop dispatch, while graph interruptions propagate.

Thread persistence stores full snapshot bytes as deterministic anchor-or-`bsdiff` patches. An optional HMAC binds reconstructed bytes to the private slot ID; invalid authentication or restore failure clears saved state and does not execute the requested code. The code-agent integration wraps async `js_eval` task dispatch with durable cost receipts: isolated child checkpoint namespaces write individual receipts, then only the outer owner aggregates them into a parent-scope session-cost transfer. The synchronous path remains ordinary QuickJS execution.

## Focused verification

The base sandbox unit suite exercises server-side pagination, malformed output, binary data, glob/grep bounds, preflight failure, large-edit temporary transfers, CRLF preservation, and capture-offload result preservation. Provider tests should add their distinct failure modes: Daytona deadline and cleanup behavior, Modal per-file filesystem mappings, Runloop attachment and blueprint resolution, and Vercel timeout/kill, unavailable logs, output truncation, and batch-write errors.

QuickJS tests cover slot cleanup, persistence and signature failure, subagent replay, bridge budgets, and callback nesting. The code-agent tests separately verify that cost-aware middleware preserves synchronous execution and that durable receipts avoid duplicate transfers during nested or replayed dispatches.
