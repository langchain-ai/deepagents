---
type: architecture concept
title: Tools and Filesystem
description: FilesystemMiddleware presents a capability-aware file-tool surface over pluggable backends and manages media across tool, state, and model-request boundaries. It also documents optional content-addressed binary-media offload, routing, rehydration, integrity checks, and failure behavior.
tags: [tools, filesystem, middleware, backends, sandbox, permissions, multimodal, blob-offload]
sources:
  - resource: repo://libs/deepagents/deepagents/middleware/_blob_offload.py
  - resource: repo://libs/deepagents/tests/unit_tests/middleware/test_blob_offload.py
  - resource: repo://libs/deepagents/tests/unit_tests/test_end_to_end.py
  - id: openwiki-source-a1549ea98d425efea270be93
    resource: repo://libs/deepagents/deepagents/backends/composite.py
  - id: openwiki-source-e483ff4cfd25918c8107d575
    resource: repo://libs/deepagents/deepagents/backends/filesystem.py
  - id: openwiki-source-e3efb5f3e4a9e8517eb6d8f5
    resource: repo://libs/deepagents/deepagents/backends/protocol.py
  - id: openwiki-source-d4463137befa776cd47750d4
    resource: repo://libs/deepagents/deepagents/backends/sandbox.py
  - id: openwiki-source-21e2b0401425a427d8cea9c1
    resource: repo://libs/deepagents/deepagents/backends/store.py
  - id: openwiki-source-454ab6b822ad87c53f679f58
    resource: repo://libs/deepagents/deepagents/middleware/_video.py
  - id: openwiki-source-fed4b84a38685f37e58018c5
    resource: repo://libs/deepagents/deepagents/middleware/filesystem.py
  - id: openwiki-source-7b8607fdda73d9d47ee17387
    resource: repo://libs/deepagents/tests/unit_tests/backends/test_filesystem_backend.py
  - id: openwiki-source-5132c2eb08d294721cb871ff
    resource: repo://libs/deepagents/tests/unit_tests/backends/test_sandbox_backend.py
  - id: openwiki-source-e11958a6a68a079be57552fc
    resource: repo://libs/deepagents/tests/unit_tests/backends/test_store_backend.py
  - id: openwiki-source-f913f8fa643e6c2796621ca5
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_filesystem_middleware_init.py
  - id: openwiki-source-270e58b08372692cc14c869c
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_filesystem_video.py
  - id: openwiki-source-2afcce27b890b6ddc0d4f55a
    resource: repo://libs/deepagents/tests/unit_tests/test_middleware_async.py
  - id: openwiki-source-3dd6a4926b92ae499082a552
    resource: repo://libs/deepagents/tests/unit_tests/test_middleware.py
  - id: openwiki-source-851e3a9c96663d8db5ca3dec
    resource: repo://libs/deepagents/tests/unit_tests/test_permissions.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Tools and Filesystem

`FilesystemMiddleware` is the model-facing layer over one initialized `BackendProtocol`. It registers and formats filesystem tools, applies middleware-owned permission and lifecycle policy, and uses the same backend file-transfer interface for media handling. It does not introduce a second storage abstraction: optional blob offload is a path within the configured filesystem backend, subject to the backend's routing, durability, and access semantics. See [Backends](backends.md), [Permissions & HITL](permissions-hitl.md), [State and Persistence](state-persistence.md), and [SDK construction and execution](../architecture/sdk-construction-execution.md).

Pass an initialized backend instance, not a backend class or factory; omitting `backend` creates a `StateBackend`. Middleware includes the `files` state channel only when its backend tree contains a `StateBackend`; a store-only backend does not add that state. This makes the backend choice both a capability/storage decision and a graph-state-schema decision.

## Tool surface and ordinary request boundary

The built-in vocabulary is `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`, and `execute`. `tools=None` and `tools="all"` request all tools; an explicit list must include `read_file`. Before each model request, middleware removes `delete` when unsupported and `execute` unless the backend is a `SandboxBackendProtocol`. This adapts advertised capability, not authorization; call-time path and permission policy remains separate.

The default `grep_max_count` is 1,000, or `None` to remove that default cap. `max_execute_timeout` defaults to 3,600 seconds. Backend results stay structured through middleware: a successful but truncated `grep` or `glob` is incomplete, rather than evidence that remaining files do not exist. `ReadResult` validates coherent pagination metadata before middleware renders text with line numbers.

```mermaid
flowchart TD
    Config["Middleware configuration"] --> Tools["Requested filesystem tools"]
    Tools --> Capability["Remove unsupported delete and execute"]
    Capability --> Model["Model-visible tools"]
    Model --> Call["Tool invocation"]
    Call --> Policy["Path validation and policy"]
    Policy --> Backend["Backend filesystem operation"]
    Backend --> Result["Structured result and tool message"]
```
*Tool registration, request-time capability filtering, filesystem policy, and backend execution are distinct stages.*

## Paths, routing, and storage semantics

`CompositeBackend` exposes several backends as one path tree. It selects the longest matching route prefix, strips the prefix for delegation, remaps path-bearing results back into the composite namespace, and lists virtual route directories alongside default-root entries at `/`. At a composite root, searches can merge backend results; command execution always uses the default backend, so a routed filename does not select a shell.

`FilesystemBackend` in its default `virtual_mode=True` maps virtual absolute and relative paths below `root_dir`, rejects traversal and resolved paths outside that root, and hides the host root from agent-visible paths. That is path normalization, **not** process or sandbox isolation. `StoreBackend` uses a validated namespace factory for persistent records; it can obtain its store and runtime from LangGraph execution context and reports an actionable error if a runtime-dependent namespace is used outside it. Store records encode text as UTF-8 where possible and binary bytes as base64; binary uploads do not participate in literal grep.

### Search, glob, and deadline behavior

Local `grep` is literal substring search. It prefers streaming fixed-string ripgrep, falls back to Python if `rg` is unavailable or hard-fails, applies total match caps, and preserves partial-result semantics. Its ripgrep path filters symlink targets that resolve outside the requested root. One grep phase has a 15-second deadline: streamed matches from a timed-out ripgrep operation are returned as truncated, while a no-output timeout falls back to Python; the 35-second async wrapper allows both phases.

Local `glob` checks a five-second walk budget on every visited entry. It returns sorted partial matches with `truncation_reason="budget"` on expiry; a mid-walk exception is an error. The middleware adds a ten-second outer deadline. Sync calls occupy one of four bounded worker slots until the backend returns, even after the caller timed out; async calls cancel their task on expiry. Ordinary backend exceptions, including backend `TimeoutError`, become tool errors, while `GraphBubbleUp` is re-raised as graph control flow.

## Permissions and execution are separate trust boundaries

Filesystem permission patterns must be absolute and non-traversing. Ordinary operations use first matching rule order. For routed `FilesystemBackend` instances, middleware checks the normalized request path and resolved symlink target; with a configured rule set, inability to resolve a target fails closed. Bulk operations authorize the requested search root before dispatch and filter returned `ls`, `glob`, and `grep` entries that are denied, resolve to denied aliases, or lie beyond an approval scope.

`interrupt` rules are compiled by `create_deep_agent` into `HumanInTheLoopMiddleware`, rather than prompting inside a tool. Delete is deliberately stricter than an ordinary write: a confirmed leaf uses its first matching write rule, but a recursive or ambiguous delete is refused if any deny-write rule can overlap its subtree.

`execute` is a separate trust boundary. It is available only to a `SandboxBackendProtocol` and, for a composite, only through its default backend. Permission patterns do not parse or confine shell syntax. To avoid presenting filesystem rules as shell authorization, middleware rejects a permissions configuration on an execution-capable backend unless every rule is scoped to a composite route. A command that actually runs has a successful tool status even with a nonzero exit code; consumers must inspect the exit-code artifact.

`BaseSandbox` is a reusable filesystem-helper implementation, not an isolation facility. A concrete implementation supplies command execution and upload/download transport. The base helper derives listing, reads, grep, glob, writes, and edits from that environment: writes transfer bytes, small edits use a server-side operation, and large edits use temporary uploaded old/new payloads. Its security and path guarantees therefore come from the concrete sandbox.

## Media lifecycle and optional binary offload

A base64 `ReadResult` ordinarily becomes a typed media content block selected from the extension (`image`, `audio`, `video`, or generic `file`). Large text and ordinary tool results have their existing filesystem-eviction path. `offload_binary_content=False` is the default; setting it to `True` changes how inline binary blocks in `HumanMessage` and `ToolMessage` history are persisted, not how a backend stores or serves files generally.

Eligible media is a content block with `base64`, a standard base64 `data:` URL, or an OpenAI-style `image_url` containing such a URL. Middleware strictly base64-decodes the payload, computes SHA-256 over the raw bytes, uploads it to `<artifacts_root>/blobs/<digest>`, and replaces the inline payload with `deepagents_blob: <digest>`. Existing block metadata is retained; data URLs become normal media-shaped blocks with their MIME type. Non-data URLs and malformed base64 remain unchanged. Equal inline payload strings are uploaded once per offload batch.

The prefix is derived from `CompositeBackend.artifacts_root` when present, otherwise `/`, so the usual default is `/blobs/<digest>`. To put blobs somewhere durable or remote while the rest of an agent filesystem uses state, route `/blobs/` to that backend with `CompositeBackend`; its normal longest-prefix routing sends the upload and later download there. This is a filesystem routing decision, not a new blob service.

```mermaid
sequenceDiagram
    participant Tool as Tool or history
    participant MW as Filesystem middleware
    participant Router as Backend or composite route
    participant State as Checkpoint state
    participant Model
    Tool->>MW: inline base64 media
    MW->>MW: decode and compute SHA-256
    MW->>Router: upload blobs digest
    alt upload succeeds per payload
        Router-->>MW: upload response
        MW->>State: persist media stub with deepagents_blob
    else upload throws
        MW->>State: keep inline payload
    else upload response has error
        MW->>State: keep that payload inline
    else blobs route to StateBackend
        MW->>MW: warn and disable offload
        MW->>State: keep inline payload
    end
    MW->>Router: download missing digest blobs
    alt bytes download and digest matches
        Router-->>MW: bytes
        MW->>Model: rehydrated base64 media
    else download fails or blob missing
        MW->>Model: unavailable-content text notice
    else SHA-256 mismatch
        MW->>Model: unavailable-content text notice
    end
```
*The same backend carries content-addressed uploads and request-time downloads; upload/download availability and digest-integrity failures have different causes but both preserve a safe model input.*

### Persistence, request rehydration, and cache scope

Tool-call wrapping establishes request-scoped blob access for tools that need portable media, then offloads returned `ToolMessage`s or every message in a returned `Command` update. On each synchronous or asynchronous model call, middleware also considers human and tool messages already in state, including imported history, and replaces successfully uploaded candidates with stubs in the state update. Thus a prior conversation that still has inline media can be converted on a later model call. The original incoming write can still be checkpointed inline before this replacement is committed.

Before handing messages to the model, middleware collects syntactically valid 64-hex references, uses cached payloads where available, batch-downloads remaining blob paths, and re-encodes accepted bytes as base64. It verifies `sha256(downloaded_bytes) == referenced_digest` before accepting a backend response because the blob location is agent-writable. A missing response, response error, absent content, malformed reference, download exception, or mismatch does **not** restore untrusted or nonexistent media: the affected block becomes a text notice telling the model to re-read or regenerate it.

`_blob_payloads` is a private, untracked `UntrackedValue` cache mapping digest to base64 for the current run. It is intentionally never checkpointed and cache contents are not shared across threads. It avoids repeat downloads within a run; a resumed thread or fresh worker rehydrates from the routed backend again. This cache is an optimization, not durable state or an integrity bypass.

### Best-effort semantics and StateBackend no-op

Offload is deliberately best effort. If the upload batch raises, all candidates in that batch remain inline. If individual upload responses report errors, only successfully uploaded payloads become references; failed payloads remain inline. This preserves model-visible content when storage is temporarily unavailable rather than replacing it with a reference that cannot be served.

The middleware detects whether the **actual blob path**, recursively through composite routing, resolves to `StateBackend`. In that case it emits a `UserWarning` and disables `offload_binary_content`: storing blobs in checkpoint state would retain the payload and defeat the feature's checkpoint-size purpose. A state-backed route elsewhere does not disable it when `/blobs/` itself resolves to a non-state backend.

Do not confuse this behavior with retention or cleanup: content-addressed files are written by upload, but this path does not establish garbage collection, atomic transactions between backend and checkpoint, or external access control. Operationally, select a backend and artifact route with durability, permissions, and cleanup appropriate to conversation history; losing a blob degrades the next model request to a notice rather than recovering the old bytes.

## Optional video frame extraction

With `deepagents[video]` installed, supported video `read_file` calls take a specialized path. `offset` and `limit` mean a seconds window; middleware decodes bounded base64, samples JPEG frames at a fixed rate, and returns a synthetic media message. It then moves that marked message after the complete preceding tool-result batch to preserve provider message ordering. Without optional dependencies, known video extensions keep generic media behavior. This is a representation transform, not a storage or sandbox boundary.

## Safe changes and focused tests

Keep the boundary clear: backends own transfer and filesystem behavior; middleware owns model-message replacement, state stubs, request rehydration, and digest validation. Changes to a backend's batch transfer contract must preserve one response per input and per-response error handling. Changes to routing must test that `/blobs/` selects the intended route, including `artifacts_root`; do not assume the default backend stores the blobs.

The middleware-initialization tests cover the default state backend, conditional `files` state schema, initialized-backend requirement, and custom tool descriptions. The blob-offload tests cover direct tool results, `Command` message updates, base64 and data-URL shapes, malformed/non-inline URLs, thrown upload failure, tampering, and malformed references. End-to-end tests cover sync and async checkpoint stubs, a model receiving rehydrated bytes, resumed threads, batched downloads, cache isolation, StateBackend no-op behavior, historical human-media conversion, and a composite where only `/blobs/` is routed away from state. When modifying failure behavior, retain the distinction between upload fallback to inline payload and download/integrity fallback to the unavailable-content notice.

Also retain ordinary filesystem coverage: literal grep fallback, partial results and symlink containment; local glob budget versus middleware timeout; permission ordering, aliases, bulk filtering and recursive deletes; and sandbox command parsing, transfer writes, and large-edit temporary files. The filesystem suite treats real ripgrep coverage as required when `DEEPAGENTS_RIPGREP_EXPECTED=1`; otherwise it skips only when `rg` is absent.

## Related pages

- [Backends](backends.md) — backend contracts, virtual paths, and composite routing.
- [Permissions & HITL](permissions-hitl.md) — filesystem policy and approval configuration.
- [State and Persistence](state-persistence.md) — checkpoint scope and durable-state boundaries.
- [SDK construction and execution](../architecture/sdk-construction-execution.md) — agent assembly and runtime behavior.
- [Testing guide](../testing/testing-guide.md) — test conventions and execution guidance.
