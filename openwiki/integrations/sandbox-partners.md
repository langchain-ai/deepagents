---
type: integration architecture
title: Sandbox Partner Integrations
description: Published compatibility contracts and runtime boundaries for dcode's optional Daytona, Modal, Runloop, and Vercel sandbox adapters, plus the distinct QuickJS middleware. Explains the shared Deep Agents backend contract, provider lifecycle semantics, and Talon's reuse of dcode provisioning.
tags: [sandbox, backends, integrations, dcode, talon, quickjs]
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
  - id: openwiki-source-7aacd0cb896e1f405740f0f4
    resource: repo://libs/partners/quickjs/langchain_quickjs/_ptc.py
  - id: openwiki-source-817f587aa5157a14a76483d6
    resource: repo://libs/partners/quickjs/langchain_quickjs/_snapshot.py
  - id: openwiki-source-e93ea9e1f8eb3113683abb76
    resource: repo://libs/partners/quickjs/langchain_quickjs/middleware.py
  - id: openwiki-source-b38d20ec21c25c8c726dc1b6
    resource: repo://libs/partners/quickjs/pyproject.toml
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
verified:
  - by: openwiki/0.4.2
    at: 2026-12-04T08:03:42.846Z
generated: { by: "openwiki/0.4.2", at: "2026-12-04T08:03:42.846Z" }
---

# Sandbox Partner Integrations

The partner distributions are optional adapters from provider resources to the Deep Agents sandbox backend contract. They do not establish a common provisioning or security policy: provider credentials, image or blueprint, egress, mounts, lifetime, and cleanup remain provider configuration. `langchain-quickjs` is deliberately different: it is in-process JavaScript REPL middleware, not a remote sandbox.

## Published packages, extras, and checkout wiring

The following is wheel metadata—the constraints an installer receives—not a report of the monorepo's local resolution.

| Distribution | Version | Python and Deep Agents contract | Provider or runtime dependency |
| --- | --- | --- | --- |
| `langchain-daytona` | `0.0.9` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `daytona>=0.197.0,<1` |
| `langchain-modal` | `0.0.8` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `modal>=1.5.3` |
| `langchain-runloop` | `0.0.7` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `runloop-api-client` |
| `langchain-vercel-sandbox` | `0.0.2` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `vercel>=0.5.9` |
| `langchain-quickjs` | `0.4.0` | Python `>=3.11,<4.0`; `deepagents>=0.7.44,<0.8.0` | `quickjs-rs>=0.3.0,<0.4.0`, bounded LangChain/LangGraph, and `bsdiff4` |

`deepagents-code` / `dcode` requires Python `>=3.14,<3.15`, pins `deepagents==0.7.44`, and installs both `langsmith[sandbox]>=0.16.6` and `langchain-quickjs>=0.4.0,<0.5.0` as normal dependencies. Thus LangSmith sandbox support and the QuickJS interpreter are not selected by an extra. Its `agentcore`, `daytona`, `modal`, `openshell`, `runloop`, and `vercel` extras select the optional provider distributions; `all-sandboxes` combines those six. The retained `quickjs` extra is empty because QuickJS is already installed.

Each listed partner maps its `deepagents` dependency to an editable sibling under its own `[tool.uv.sources]`. In the dcode checkout, mappings exist for `deepagents`, `deepagents-acp`, and the Daytona, Modal, QuickJS, Runloop, and Vercel partner packages; there is no corresponding local-source mapping for LangSmith, AgentCore, or OpenShell. These mappings affect checkout development only: they are **not** published-wheel dependencies or compatibility promises. Maintain project dependency ranges and extras independently, then refresh the reverse local-source lockfile closure as described in [Development and Release Operations](../operations/development.md).

## Shared sandbox contract

A `BaseSandbox` implementation must supply a stable `id`, command `execute()`, and byte `upload_files()` / `download_files()` primitives. It returns combined command output, an exit code that can be unknown, and a truncation flag. The base class derives listing, literal grep, glob, paginated read, write, edit, and delete from those primitives; its convenience methods do not reduce the authority of the provider's command primitive.

```mermaid
flowchart TD
    Agent["Agent filesystem and execute tools"] --> Backend["BaseSandbox"]
    Backend --> Exec["Provider execute"]
    Backend --> Transfer["Provider upload and download"]
    Exec --> Derived["list read grep glob edit delete"]
    Transfer --> Write["write and large edit payloads"]
```

*The common backend derives agent-facing operations from provider command execution and byte transfer.*

### Derived behavior and operational assumptions

`execute_with_offload()` is opt-in. A backend that sets `enable_capture_offload=True` runs a capture wrapper: oversized combined output remains at a requested sandbox path while a preview and the original command exit code return. The default is disabled because the wrapper assumes a compatible shell and coreutils; disabled backends run the original command unwrapped so middleware can apply generic handling.

`read()` runs a server-side pagination script. It returns UTF-8 text by line window or base64 data for non-UTF-8 files, caps rendered text at 500 KiB, and reports malformed server output as a structured read error. `write()` first performs a parent-directory preflight and then uploads UTF-8 bytes; this intentionally has a two-call time-of-check/time-of-use window. An edit rejects an empty `old_string`; it uses an inline server-side replacement through 50,000 combined bytes, otherwise transfers randomized temporary old/new payload files and replaces in the sandbox. Delete probes then invokes recursive `rm -rf`, so it can reach—and partially remove—whatever the underlying execute authority can reach.

The derived implementation expects a POSIX-like shell, `python3`, and its command-line utilities. File-tool permission rules and shell quoting are not containment: scope provider credentials, egress, mounts, and resource lifecycle to the workload, and regard recursive delete as privileged.

## dcode lifecycle and provider adapters

dcode resolves built-in and configured/entry-point providers through its sandbox registry. `create_sandbox()` validates snapshot support and rejects snapshot-plus-existing-ID combinations, creates or attaches the backend, optionally runs a setup script, and deletes only sandboxes it created when the context exits. A server graph holds that context for its process lifetime; missing packages, unsupported configurations, and startup failures are reported as startup errors rather than silently falling back to local execution.

When `create_cli_agent()` receives a sandbox backend, it uses that backend for file operations and `execute` instead of local shell middleware. QuickJS's interpreter is local-mode only: `enable_interpreter=True` with a remote sandbox raises `ValueError`. The built-in registry declares the expected working directories and which providers accept snapshots or existing IDs, but custom providers remain an extension point through configuration or the `deepagents_code.sandbox_providers` entry-point group.

| Adapter | Command behavior | Transfers and provider lifecycle |
| --- | --- | --- |
| Daytona | Starts every command in a newly created provider session, polls completion, then combines logs. | Rejects relative transfer paths. dcode creates a sandbox only (not an attach by ID), supports a snapshot ID or a ready named snapshot, and deletes owned sandboxes at context exit. |
| Modal | Runs `bash -c`, waits for stdout/stderr, and defaults to 30 minutes. | Modal filesystem byte APIs run one path at a time; known filesystem exceptions become per-path errors. dcode can attach by ID or create and readiness-poll a `/workspace` sandbox. |
| Runloop | Calls `devbox.cmd.exec`, combines stdout/stderr, and defaults to 30 minutes. | File calls delegate individually to the devbox. It can attach or create a devbox and exposes shutdown separately. |
| Vercel | Starts detached `bash -lc` and waits locally. | Rejects relative paths; reads are per path while valid writes are one provider batch. dcode can attach by ID or create, wait for running status, and stop owned sandboxes. |

Daytona applies one command deadline across session creation, command start, polling, and normal log retrieval. A timeout returns exit code `124`; partial-log recovery and session deletion share a two-second best-effort grace period. Cleanup is still attempted after a request timeout because it does not prove the provider failed to create the session.

Vercel implements a local wait timeout because SDK `wait()` lacks native timeout/cancellation. On expiry it tries to kill the detached command and returns `124`; a failed kill is logged because work may continue and incur cost. If a completed command's log fetch fails, the exit code is retained with unavailable output. Combined output is truncated at 100,000 characters. A failed batched write assigns the mapped provider error to each valid request in that batch; unrecognized provider errors are surfaced rather than guessed as missing files.

Runloop turns an absent requested devbox into `KeyError`. For a new devbox, selection is `RUNLOOP_SANDBOX_BLUEPRINT_ID`, then explicit `snapshot`, then `RUNLOOP_SANDBOX_BLUEPRINT_NAME`; otherwise it creates an empty devbox. A named blueprint is built only when absent; a same-name blueprint that is not ready fails rather than being rebuilt.

## Talon consumes dcode provisioning, but owns routing

Talon's opt-in `DEEPAGENTS_TALON_SANDBOX` path imports dcode's `create_sandbox()` and working-directory registry only when sandboxing is enabled. An attached ID is preserved, while an owned sandbox is closed at host shutdown. A startup error becomes `SandboxStartupError`; Talon does not switch to host execution.

Talon then constructs a `CompositeBackend` whose default, including every `execute` call, is the remote sandbox. It deliberately routes only assistant `skills/`, `memory/`, and `/blobs/` to host `FilesystemBackend` instances: this keeps operator state such as `tools.json` out of the sandboxed agent's default reach and allows blobs to outlive a recreated sandbox. This is a consumption boundary, not a claim that MCP tools, channel transport, or all host-side processing are sandboxed; see [Talon Runtime Integration](talon.md).

## QuickJS is not a remote backend

`CodeInterpreterMiddleware` exposes a JavaScript `eval` tool and assigns a QuickJS worker/runtime/context slot per LangGraph thread, preventing globals from one thread leaking to another. Its persistence modes are `thread` (across turns), `turn` (within a turn), and `call` (fresh per evaluation). Thread snapshots are stored as full anchors or `bsdiff` patches; an optional HMAC binds reconstructed snapshot bytes to the thread ID and rejects a missing or invalid signature before restore.

QuickJS starts with no filesystem authority. When `fs` is enabled, its asynchronous Node-style bridge calls backend operations directly for text reads, writes, directory listing, access, and deletion. It bypasses `FilesystemMiddleware` permission rules, `create_deep_agent` permissions, and `interrupt_on`, so it receives all reach of the selected backend.

Programmatic tool calling exposes only an explicit allowlist as `tools.<camelCaseName>()`, excludes the evaluator itself, and reserves `task` for the dedicated top-level subagent bridge. Tool calls run through the REPL rather than normal `ToolNode`, so per-tool HITL does not apply. The per-evaluation `max_ptc_calls` budget defaults to 256; setting it to `None` permits unbounded host-call loops. Likewise, `task()` dispatch happens inside the approved eval and uses a per-REPL concurrency semaphore, not a process-wide quota.

## Focused verification

For a base-contract change, begin with sandbox backend tests that cover paginated/binary reads, malformed output, glob/grep bounds, preflight failure, large-edit temporary transfers, line endings, and capture result preservation. Provider regressions should cover Daytona deadline cleanup, Modal per-file mappings, Runloop attach/blueprint resolution, and Vercel timeout/kill, unavailable logs, output truncation, and batch-write failures.

For consumption changes, test dcode registry/factory lifecycle and the remote-agent versus interpreter exclusion; test Talon's sandbox session handoff, owned-versus-attached cleanup, and host-route isolation. QuickJS tests should cover slot lifecycle, persistence/signature rejection, filesystem bridge behavior, PTC budgets, and subagent dispatch/replay. See [Repository Quickstart](../quickstart.md) for package-local test routing.
