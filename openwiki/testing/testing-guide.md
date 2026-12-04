---
type: testing guide
title: Testing Guide
description: Focused validation routes and behavioral test boundaries for Deep Agents async delegation and filesystem recovery, dcode remote transport, and Talon host, history, channel, background, and storage contracts.
tags: [testing, deepagents, dcode, talon, async, filesystem]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-006b62af9993da1b48c11de8
    resource: repo://libs/code/Makefile
  - id: openwiki-source-439d3e6c6f1b62e6d282df3f
    resource: repo://libs/code/tests/unit_tests/test_remote_client.py
  - id: openwiki-source-0f308f1610986e2f3ed6d53c
    resource: repo://libs/deepagents/Makefile
  - id: openwiki-source-6ce85b02eabe462f99e0c912
    resource: repo://libs/deepagents/tests/unit_tests/test_async_subagents.py
  - id: openwiki-source-10e4084b6aa57e5cc82620b3
    resource: repo://libs/deepagents/tests/unit_tests/test_end_to_end.py
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-2071dfaad129fc4e63631466
    resource: repo://libs/talon/tests/integration_tests/test_history_providers.py
  - id: openwiki-source-82dab853903c3a574614fd1e
    resource: repo://libs/talon/tests/unit_tests/test_background.py
  - id: openwiki-source-1b21a0f324fcb4ecf060f5eb
    resource: repo://libs/talon/tests/unit_tests/test_history_backends.py
  - id: openwiki-source-dc9116ca16bc5a6600e9b7a0
    resource: repo://libs/talon/tests/unit_tests/test_history_visibility.py
  - id: openwiki-source-06d3e41642ffa8b7153931b6
    resource: repo://libs/talon/tests/unit_tests/test_store_archive.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Testing Guide

Run the narrowest package-owned test route that crosses the behavior changed, then add the contract suite when a change crosses a persistence, network, host, or delivery boundary. Work from the package directory: each package owns its `Makefile`, and `uv sync --group test` (or `uv sync --all-groups`) installs the explicit development dependencies. Unexpected warnings are errors under the package pytest configuration, so a warning is a test failure unless it is deliberately allowlisted.

## Focused routes

| Change area | Directory | Focused route |
| --- | --- | --- |
| Deep Agents async task lifecycle, fork context, notification, or update strategy | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/test_async_subagents.py` |
| Deep Agents filesystem tool/model rejection recovery | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/test_end_to_end.py` |
| dcode RemoteAgent request, stream conversion, accounting, or conflict recovery | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_remote_client.py` |
| Talon background delegation and scheduled-task behavior | `libs/talon` | `make test TEST_FILE=tests/unit_tests/test_background.py` |
| Talon history backend configuration and provider lifecycle | `libs/talon` | `make test TEST_FILE=tests/unit_tests/test_history_backends.py` |
| Talon live embedding-provider smoke checks | `libs/talon` | `make test TEST_FILE=tests/integration_tests/test_history_providers.py` |
| Talon archive/store contract, search, or delivery-indexing behavior | `libs/talon` | `make test TEST_FILE=tests/unit_tests/test_store_archive.py` plus the relevant `test_history_*.py` suite |

Deep Agents exposes a package-owned focused test route through `make test TEST_FILE=...`; its unit route uses xdist, disables non-Unix sockets while allowing Unix sockets, disables benchmarks, and collects coverage. dcode's package Makefile provides separate unit and integration routes: `make test` runs pytest with xdist, disabled non-Unix sockets, Unix sockets allowed, benchmarks disabled, and coverage, while `make integration_test` targets integration tests with a thirty-second timeout. Talon's package-owned focused test route is `make test TEST_FILE=...`; it runs WhatsApp bridge tests first, then pytest with xdist, disabled non-Unix sockets, Unix sockets allowed, a ten-second timeout, and coverage.

Do not substitute a bare `pytest` invocation when validating a package change: the Makefiles carry socket, timeout, parallelism, benchmark, and coverage policy. Use the integration route only for a test that intentionally needs its looser network-oriented boundary. The Talon provider smoke tests are additionally opt-in: `TALON_TEST_HISTORY_PROVIDER=1` enables the configured-provider embedding request, and `TALON_TEST_ATLAS_EMBEDDINGS=1` enables the Atlas asynchronous-indexing smoke test, which can incur embedding charges.

## Deep Agents: async delegation and filesystem recovery

### Async subagents

`AsyncSubAgentMiddleware` is a remote-task control boundary, not merely a tool wrapper. It exposes five tools—start, check, update, cancel, and list—and persists a task keyed by the child thread ID with its agent name, run ID, status, and timestamps. A launch creates the remote thread and starts a run; the returned `Command` updates both `async_tasks` and the parent conversation with the tool result.

A forked child receives a snapshot of the parent message history plus the new task instruction; the normal isolated mode receives only that instruction. The snapshot deliberately excludes tool artifacts. If binary message content was offloaded, fork dispatch rehydrates it for the remote child, while the parent checkpoint continues to hold blob references rather than inline bytes. Exercise both `invoke` and `ainvoke` for changes at this shared boundary, including approval/edit resumption: the suite verifies that non-fork tools do not cause unnecessary media downloads and that forked children get usable media after a resume.

```mermaid
sequenceDiagram
    participant Parent as parent agent
    participant Middleware as async subagent middleware
    participant Remote as remote graph
    Parent->>Middleware: start_async_task
    Middleware->>Remote: create child thread
    Middleware->>Remote: create child run
    Middleware-->>Parent: Command with tracked task
    Parent->>Middleware: check, update, or cancel
    Middleware->>Remote: inspect, create follow-up, or cancel run
    Middleware-->>Parent: Command with revised task state
```

*The middleware makes remote task lifecycle transitions visible in parent graph state.*

Test trace propagation when changing headers or deployment selection. A child on the current deployment nests its run under the active LangSmith trace and keeps caller-provided baggage, but does not forward parent metadata such as its thread ID; without tracing, it sends no trace headers. A subagent on another server receives no trace headers. Test the async implementations directly—the suite checks async launch, check, update, cancel, and empty-list behavior rather than assuming parity from sync coverage.

Follow-up semantics are a separate regression boundary. The default `update_async_task` strategy interrupts the current run. `update_strategy="enqueue"` creates a pending successor and records the earlier run as superseded; status checks and stale notifications must not let an earlier result complete the queued task. Parallel follow-ups to the same task permit only the first dispatch, and cancellation must target the latest pending run as well as earlier active runs.

### Filesystem and model-rejection recovery

Use `test_end_to_end.py` for behavior that requires a compiled agent, checkpoint, filesystem tool result, and model retry. For a `ModelInvalidRequestError` caused by file media, the agent replaces the rejected media result with the durable unsupported-content notice and retries. The replacement preserves the original tool-call and message IDs, is checkpointed, and remains present on a later turn. It applies to read-file images, files, and extracted video frames, as well as media returned by an arbitrary tool; when a tool also returned text, that text remains visible. Ordinary runtime errors and a failed retry still propagate rather than being silently converted.

This is intentionally broader than a file parser test: add or modify it when changing the interaction among model-provider rejection, media blocks, tool-result persistence, and sync/async invocation. Pair it with a narrower filesystem or media suite only when the parsing or extraction mechanism itself changed.

## dcode: remote transport boundaries

`RemoteAgent` mediates dcode's client/server boundary. Validate local transport changes against the test that sets proxy variables: `127.0.0.1`, `localhost`, and `[::1]` requests must bypass proxy transports for both the sync and async SDK clients. For streamed requests, preserve workspace context, optional local thread ownership, custom request headers, and optional replica tracing; strip configurable state from the remote request when context is present, because the server rejects their combination. Resume must travel as a command, while an ordinary turn travels as input.

```mermaid
sequenceDiagram
    participant Client as dcode client
    participant Agent as RemoteAgent
    participant Server as remote graph server
    Client->>Agent: input or resume command
    Agent->>Server: stream with workspace context
    Server-->>Agent: events and optional interrupts
    Agent-->>Client: converted stream events
```

*The focused transport tests protect the request shape and the event conversion seam, not only the HTTP call.*

Test message/event conversion when changing the TUI-visible protocol: AI chunk completion and reasoning must agree with restored history, tool call chunks and serialized string arguments must survive, tool `additional_kwargs` must reach the client, and interrupt dictionaries in update events become `Interrupt` objects. Keep side-accounting failures isolated from the main stream and answer path: unavailable or malformed cost data must not hide a response, and concurrent graph and side updates merge monotonically in the cached accounting view.

For remote state writes, a 409 conflict is a recovery path. The client lists both running and pending runs, attempts interruption with `wait=True`, then retries the update exactly once. Listing or cancellation failures, including cancellation timeout, are best-effort and do not suppress that retry; a second conflict remains visible to the caller. Run this test file for changes to cancellation, ownership, cost, event conversion, state update, or remote-client headers.

## Talon: host, channel, background, and history contracts

### Background work and host delivery

Talon's background-subagent suite spans a host boundary: a chat can return while its child runs, and the host later schedules a turn to consume the finished result. Work, results, cancellation, and requeueing are scoped to the owning conversation; one conversation cannot inspect or cancel another's job. A result is acknowledged only after the turn successfully consumes it, and the host can requeue exactly those acknowledged IDs if delivery did not complete.

Scheduled turns intentionally use a different lifecycle. Delegation runs inline rather than adding a background job, concurrent fan-out is permitted, and an inline slot limit queues excess work so every scheduled delegation can eventually produce a result. Validate timeout and failure paths separately: user-facing output is sanitized, while diagnostic logs retain the cause without leaking tool arguments or credentials. A background worker inherits history and cron scope but clears the invocation-scoped authorization handler.

When changing channel delivery or history visibility, run the relevant history visibility test in addition to the host/background test. The archive retains internal and tool text for keyword history, but semantic indexing includes real user input and final replies only after acknowledged delivery. Failed, suppressed, or superseded sends must not promote a reply into vector search.

### History providers and storage

`test_history_backends.py` is the startup/configuration boundary. It verifies URI validation without echoing secrets, SQLite persistence and connection options, orderly cleanup if SQLite startup fails, and custom backend discovery through the `deepagents_talon.history_backends` entry-point group. Missing or ambiguous plugins fail closed rather than falling back to another store; missing MongoDB/PostgreSQL extras give the matching `uv sync --extra ...` guidance, while an installed-but-broken driver reports its actual import error. Backend startup and cancellation must finish resource cleanup before clients are closed, and backend failures must redact connection credentials.

`test_store_archive.py` is the durable archive contract. It runs the shared archive assertions against memory and SQLite, bounds reads for long histories, rejects cursors from another scope, journals interrupted metadata writes so reopening can complete idempotently, and waits for a cancelled write to finish its durable metadata operation. Test it when changing archive schemas, cursors, deletion, transaction/journal behavior, storage providers, or vector cleanup.

The provider integration tests are smoke tests, not mocks: the configured provider must produce document and query embeddings with the configured dimensions; Atlas must eventually report completed semantic indexing with results, then delete the created session in cleanup. Keep these opt-in tests separate from ordinary unit coverage so routine local and CI runs do not unexpectedly call an embedding API.

## Completion checklist

1. From the affected package, run `uv sync --group test` if the test environment is not installed, then its focused `make test TEST_FILE=...` route.
2. For async-subagent edits, cover task state and remote request behavior; add both sync and async coverage when the implementation shares the boundary.
3. For filesystem media recovery, cover checkpointed replacement and the subsequent turn, not just the initial provider failure.
4. For dcode remote-client edits, cover the affected transport/request shape and the corresponding conversion, accounting, or conflict-recovery case.
5. For Talon background or channel changes, cover ownership, delivery acknowledgement/requeue, and history-indexing visibility where applicable.
6. For Talon history storage changes, run backend lifecycle/configuration coverage and the archive contract; enable provider smoke tests only with their explicit environment opt-in.
7. Run the package lint target when applicable before broadening to its full suite.
