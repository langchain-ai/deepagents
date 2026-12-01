---
type: architecture concept
title: Tools and Filesystem
description: FilesystemMiddleware exposes a capability-aware file-tool surface over pluggable backends, with permissions, bounded search, media reads, and optional command execution. This page explains the request path, backend boundaries, sandbox helper behavior, video extraction, and safe change boundaries.
tags: [tools, filesystem, middleware, backends, sandbox, permissions, multimodal]
sources:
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
    at: 2026-12-01T08:05:31.416Z
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Tools and Filesystem

`FilesystemMiddleware` is the model-facing adapter over an initialized `BackendProtocol`. It constructs file tools, validates and presents their structured results, applies middleware-owned policy, and manages oversized or binary content. Backends implement storage and operations; a visible tool does not prove that the chosen backend supports every optional capability. See [Backends](backends.md) for storage choices, [Permissions & HITL](permissions-hitl.md) for approval policy, and [Sandbox partners](../integrations/sandbox-partners.md) for isolation providers.

## Tool surface and request boundary

The built-in vocabulary is `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`, and `execute`. `tools=None` and `tools="all"` expose the full requested vocabulary; an explicit list must include `read_file`. At model-request time the middleware removes `delete` if the backend lacks that optional operation and removes `execute` unless it implements `SandboxBackendProtocol`. This is capability adaptation, not authorization.

The middleware's defaults bound presentation as well as backend work: `grep_max_count` defaults to 1,000 total matches (or can be disabled with `None`), and `max_execute_timeout` defaults to 3,600 seconds. `ReadResult` is deliberately structured: its pagination fields must form a coherent window before middleware formats line-numbered output. A successful `glob` or `grep` can be incomplete; `truncated=True` means that omitted matches are not evidence of absence.

```mermaid
flowchart TD
    Config["Middleware configuration"] --> Factories["Create requested tool factories"]
    Factories --> Capabilities["Remove unsupported delete and execute"]
    Capabilities --> Model["Model-visible tool set"]
    Model --> Call["Tool invocation"]
    Call --> Guard["Validate path and enforce policy"]
    Guard --> Backend["Backend operation or execution"]
    Backend --> Result["Structured result and ToolMessage"]
```

This flow separates model-visible registration, capability filtering, request policy, and backend behavior.

## Paths, routing, and storage semantics

`CompositeBackend` makes multiple backends look like one path tree. It chooses the longest matching route prefix, strips that prefix before delegating, and restores it in path-bearing results. At `/`, its listing combines default-backend entries with virtual route directories. Searches merge route results under their global semantics, whereas `execute` always goes to the default backend: a routed file path is not automatically a shell path.

`FilesystemBackend` is direct local filesystem access. With the default `virtual_mode=True`, its `root_dir` is an agent-visible virtual root: absolute and relative input are mapped below it, traversal and resolved paths outside it are rejected, and returned paths hide the host root. This is useful path normalization for agents and composite routes, but **not** process or sandbox isolation. Disabling virtual mode lets relative paths escape `root_dir`; even virtual mode does not constrain an independently available host shell or the process's ambient permissions.

`StoreBackend` stores persistent records through a validated namespace factory. When no store is supplied, it obtains the store and runtime from LangGraph execution context; factories that require runtime give an actionable error outside that context. Its directories are logical prefixes: delete removes the exact key and descendants in one batch, not a physical directory object. Uploads that are valid UTF-8 without NUL are stored as text; other bytes are base64 so download can restore the original content. Binary uploads are excluded from literal grep.

### Search and glob failure semantics

Local `grep` is literal substring search. It prefers streaming fixed-string ripgrep and falls back to Python when `rg` is missing or hard-fails. Both paths cap total matches and preserve partial-result semantics; ripgrep also rejects symlink targets that resolve outside the requested root. A grep phase has a 15-second deadline. If ripgrep timed out after producing matches, those matches are returned as truncated; with no output it falls back to Python. The async wrapper permits both phases.

The glob dialect supports braces, `**`, basename-at-any-depth matching for patterns without `/`, and root-relative matching for patterns with `/`. Traversal patterns are refused. Local glob checks a five-second walk budget for every visited entry and returns sorted partial results with `truncation_reason="budget"`; a mid-walk error is an error, not a successful partial search.

The middleware adds an independent ten-second glob deadline. In synchronous execution it uses four bounded worker slots; a timed-out backend thread may keep its slot until it returns, after which additional calls fail rather than queue indefinitely. The async version cancels its task on expiry. In either wrapper, a backend exception—including its own `TimeoutError`—is reported as a backend failure, while `GraphBubbleUp` is re-raised as LangGraph control flow.

## Permission enforcement and bulk scope

`FilesystemPermission` classifies operations as `read` or `write` and effects as `allow`, `deny`, or `interrupt`. Patterns must be absolute and cannot contain traversal or home segments. Ordinary operations use first matching rule order. For a direct `FilesystemBackend`, including one reached through a composite route, middleware checks both the normalized request path and its resolved symlink target; with configured rules, failure to resolve a target fails closed.

Bulk operations need two checks. The base search path is authorized before dispatch (`glob` without `path` is authorized at `/`), then successful `ls`, `glob`, and `grep` results are filtered. Filtering excludes entries denied directly or through a resolved alias, and also removes entries requiring an `interrupt` approval beyond the roots covered by the bulk request. A glob pattern that is absolute or climbs with `..` expands that approval scope conservatively.

`interrupt` itself is compiled by `create_deep_agent` into `HumanInTheLoopMiddleware`; it is not an in-tool prompt. Exact calls can be matched directly. Bulk calls are conservatively interruptible when their target subtree could overlap a protected rule. Delete is stricter than an ordinary write: a confirmed leaf follows the first matching write rule, but a recursive or ambiguous target is refused if any deny-write pattern can overlap its subtree.

```mermaid
flowchart TD
    Call["Filesystem tool call"] --> Hitl{"Interrupt predicate applies"}
    Hitl -->|Yes| Pause["Pause for approval"]
    Hitl -->|No| Validate["Normalize and validate path"]
    Pause --> Validate
    Validate -->|Invalid| Invalid["Error ToolMessage"]
    Validate -->|Valid| Policy["Check requested and resolved paths"]
    Policy -->|Denied or unresolved| Refuse["Permission error"]
    Policy -->|Allowed| Backend["Backend operation"]
    Backend -->|Bulk result| Filter["Filter denied and out-of-scope results"]
    Backend -->|Exact result| Result["Tool result"]
    Filter --> Result
```

This flow distinguishes graph-level approval from tool-level enforcement. It also explains why a successful bulk response can omit entries even after its backend searched them.

## Execution and the sandbox helper contract

`execute` is a separate trust boundary. It is exposed only for `SandboxBackendProtocol`; a composite delegates it solely to its default backend. The middleware validates requested command timeouts against its configured maximum. A command that finishes produces a successful tool result even when its exit code is nonzero, so callers must inspect the exit-code artifact. Filesystem permission patterns do not parse shell syntax; do not treat them as shell confinement. Combining permissions with an execution-capable backend is rejected unless every rule is scoped below a composite route, which governs file tools but does not authorize shell access.

`BaseSandbox` is a reusable implementation layer, not an isolation mechanism. A concrete subclass supplies `execute()` and upload/download transport. The base class derives `ls`, paginated `read`, `grep`, and `glob` from commands executed in that environment; `write` preflights parent creation and transfers content with `upload_files()`. Small edits use a server-side replacement command; large edit payloads upload old and new temporary files, run the replacement beside the target, and clean those temporary files. Consequently, the security and path semantics of these helpers are those of the subclass's command executor and transport.

Sandbox command templates base64-encode model-supplied paths and the path-glob fallback inputs before inserting them in shell scripts. Their parsers convert malformed or nonzero command responses into structured errors rather than treating them as an empty search or read. The sandbox glob script separately limits expansion, result count, and walk time; `ASYNC_GLOB_TIMEOUT` bounds the remote round trip above that internal walk budget.

## Read media and content lifecycle

Text reads are paginated and line-numbered by middleware. A backend-declared base64 result normally becomes a typed multimodal content block selected from the extension (`image`, `audio`, `video`, or generic `file`). Large ordinary text can be evicted to backend artifact paths with a model preview. With `offload_binary_content=True`, eligible inline binary content is content-addressed under `blobs/`: history keeps a reference, while a model request rehydrates and digest-verifies the bytes. This option is disabled when the blob route is a `StateBackend`, because checkpoint state would still retain the payload.

### Optional video frame extraction

Installing `deepagents[video]` enables a different `read_file` path for supported video extensions; it neither provides a sandbox nor changes backend access. Middleware probes optional PyAV and Pillow availability while creating the read tool. When available, its schema explains that `offset` and `limit` are seconds for video reads. The middleware base64-decodes the backend result, enforces an input cap, and requests sampled frames at its fixed 0.5 fps rate.

The extractor decodes only the requested window and emits interleaved timestamp text and JPEG image blocks. It bounds decode time, emitted frame count, frame dimensions, and total emitted bytes; a reached frame/output cap appends a continuation hint. Invalid base64, an oversized source, corrupt payloads, missing video streams, an empty requested window, and recognized optional-dependency failures become error `ToolMessage`s. Unexpected implementation errors are not silently swallowed.

A successful video read returns a regular `ToolMessage` plus a marked synthetic `HumanMessage` containing the header and frame blocks. Before both synchronous and asynchronous model calls, middleware moves marked media behind every `ToolMessage` from the preceding assistant tool-call batch. This preserves provider-required ordering when a video read and another tool ran in parallel. Without the optional dependencies, no extraction is attempted: established video extensions retain generic inline video behavior, while `.mkv` remains a generic file block.

```mermaid
sequenceDiagram
    participant Agent
    participant Middleware
    participant Backend
    participant Extractor
    participant Model
    Agent->>Middleware: read_file video window
    Middleware->>Backend: read base64 video
    alt video dependencies available
        Middleware->>Extractor: bytes and seconds window
        Extractor-->>Middleware: timestamped JPEG blocks
        Middleware-->>Agent: ToolMessage and media message
        Middleware->>Model: tool result batch then media
    else dependencies unavailable
        Middleware-->>Agent: generic media ToolMessage
    end
```

This sequence shows an optional representation transformation, not an execution or containment boundary.

## Safe change boundaries and focused tests

Keep backend results structured and preserve the distinction between a result error, a successful truncated result, an outer middleware deadline, and graph control flow. Any new backend must obey path and pagination invariants expected by middleware; any new sandbox subclass must be assessed as an execution/transport trust boundary rather than relying on `BaseSandbox` for containment.

When changing local search, test literal input, total-match caps, ripgrep fallback and timeout paths, partial results, and symlink-target containment. The filesystem suite conditionally skips real-ripgrep coverage only when it is absent locally; when `DEEPAGENTS_RIPGREP_EXPECTED=1`, absence fails the suite so CI cannot silently lose real-binary and symlink coverage. For glob, retain the separate local walk budget and middleware deadline, including sync worker saturation, async cancellation, backend `TimeoutError`, and `GraphBubbleUp` propagation.

For permissions, exercise first-match ordering, symlink resolution, pathless bulk calls, result filtering, interrupt scope, and confirmed-leaf versus recursive-delete behavior. For sandbox helpers, test command parsing, server-side pagination, transfer-based writes, small and large edit routes, and error conversion—not merely template construction. The video middleware tests cover sync and async extraction, seconds-window forwarding, fallback behavior without the extra, malformed/oversized input, tool-error conversion, and reordering after a parallel tool-result batch.

## Related pages

- [Backends](backends.md) — storage, routing, and execution-capable implementations.
- [Permissions & HITL](permissions-hitl.md) — policy and approval configuration.
- [SDK construction and execution](../architecture/sdk-construction-execution.md) — agent assembly and runtime behavior.
- [Sandbox partners](../integrations/sandbox-partners.md) — isolation integrations.
- [Build a Deep Agent](../workflows/build-a-deep-agent.md) — configuration guidance.
