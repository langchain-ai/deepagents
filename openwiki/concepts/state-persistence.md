---
type: persistence architecture
title: State and Persistence
description: Explains checkpoint authority, dcode's fenced SQLite sessions, recoverable offload archives, and the supplied-persistence boundary in Talon.
tags: [dcode, persistence, checkpoints, sqlite, threads, offload, talon]
sources:
  - id: openwiki-source-15628256fe9cd22197db74ed
    resource: repo://libs/code/AGENTS.md
  - id: openwiki-source-e6ad64b6a7d1df658edc7234
    resource: repo://libs/code/deepagents_code/_checkpointer_adapter.py
  - id: openwiki-source-fdf5afeb1dd1d11652374e88
    resource: repo://libs/code/deepagents_code/app.py
  - id: openwiki-source-b9ef532d79a0667acf40e58b
    resource: repo://libs/code/deepagents_code/client/launch/server_manager.py
  - id: openwiki-source-dd104912040624b0d673c588
    resource: repo://libs/code/deepagents_code/goal_state_notice.py
  - id: openwiki-source-8896ee5af2462c92e51bfb6e
    resource: repo://libs/code/deepagents_code/local_context.py
  - id: openwiki-source-ea1089f0d7536fbc96c64866
    resource: repo://libs/code/deepagents_code/offload_api.py
  - id: openwiki-source-c100a7d2ff8c43af8ad1b816
    resource: repo://libs/code/deepagents_code/offload_middleware.py
  - id: openwiki-source-9b6cab59e92c8914079f0f53
    resource: repo://libs/code/deepagents_code/offload.py
  - id: openwiki-source-620b4c9d0fcbd4c7e6aa0120
    resource: repo://libs/code/deepagents_code/resume_state.py
  - id: openwiki-source-0f8622164498a685abc913d5
    resource: repo://libs/code/deepagents_code/sessions.py
  - id: openwiki-source-91c9283d1547adfffd627c43
    resource: repo://libs/code/deepagents_code/thread_ownership.py
  - id: openwiki-source-ca29473cdf65d6660e2b952b
    resource: repo://libs/code/tests/unit_tests/test_goal_state_persistence.py
  - id: openwiki-source-6a586415ef68cbe7c7967a41
    resource: repo://libs/code/tests/unit_tests/test_offload_api.py
  - id: openwiki-source-b3af62e14b5dc835d32e7ee0
    resource: repo://libs/code/tests/unit_tests/test_offload.py
  - id: openwiki-source-741a8367ab94ac2f6fd8146f
    resource: repo://libs/code/tests/unit_tests/test_resume_state.py
  - id: openwiki-source-a5e918d96b1dae3f7adec3f5
    resource: repo://libs/code/tests/unit_tests/test_thread_ownership.py
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-dc64f28a66d10932b86fcd61
    resource: repo://libs/deepagents/tests/unit_tests/test_messages_reducer.py
  - id: openwiki-source-e93ea9e1f8eb3113683abb76
    resource: repo://libs/partners/quickjs/langchain_quickjs/middleware.py
  - id: openwiki-source-284870d46988a0957cf01b5c
    resource: repo://libs/partners/quickjs/tests/unit_tests/test_snapshot_persistence.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# State and Persistence

A conversation thread spans several persistence domains, not one transaction. The LangGraph checkpointer is authoritative for resumable graph state and pending writes. dcode adds local SQLite metadata and optional history archives; middleware can have checkpointed private state plus bounded in-process caches. Each domain has a distinct writer, recovery contract, and failure behavior.

## Ownership and durability

| Layer | Authority and owner | Survives restart? | Purpose |
| --- | --- | --- | --- |
| Graph checkpoint | Configured LangGraph checkpointer | Only when the supplied saver is durable | `messages`, private channels, and pending graph work for a checkpoint. |
| dcode session database | Local `sessions.db`, including the fenced SQLite saver and side tables | Yes, on the local state volume | Local checkpoints plus names, discovery/count data, prompts, and costs. |
| Offload archive | Local Markdown storage or the configured server/sandbox backend | Only if that archive backend is durable | An offloaded-history or handoff recovery artifact; it is linked to state by a separate protocol. |
| Process-local memory | Middleware/runtime process | No | Warm interpreter contexts and fork-only local-context snapshots. |

```mermaid
flowchart TD
    Graph["checkpoint state and pending writes"] --> Resume["resume a selected checkpoint"]
    SQLite["dcode sessions database"] --> Discovery["local thread listing and labels"]
    Archive["offload archive"] --> Recovery["recover compacted history"]
    Graph --> Link["state can link an archive path"]
    Cache["process-local cache"] --> Warm["warm-process behavior only"]
```
*State, SQLite metadata, archives, and caches can reference one another but are not one backup or atomic commit domain.*

## Checkpoint state and replay invariants

`DeepAgentState.messages` is a `DeltaChannel` using `_messages_delta_reducer` with a snapshot frequency of 50. This changes message checkpoint growth from quadratic to linear, but a delta checkpoint can omit the inline `messages` value. Readers must replay its writes rather than interpret an omitted inline value as an empty conversation. dcode's message-count projection does this: it reconstructs root-namespace messages in checkpoint/task/index order and includes pending writes when reading head state.

Stable, non-`None` message IDs are therefore a persistence invariant, not presentation data. IDs must survive checkpoint serialization, delta replay, and later synchronous or asynchronous turns; regenerating one during a projection, reducer change, or migration breaks identity-based history handling. The message-reducer regression suite covers object and dictionary inputs, replay from a `None` snapshot, resumed turns, and `REMOVE_ALL_MESSAGES` reset semantics.

The SQLite saver writes every graph-state channel inline at each step, except for delta-encoded `messages`; it does not deduplicate blobs. Keep rendered prompts, file contents, caches, and other large or derivable values out of both public and private state channels. Use a per-thread side table when the value does not belong to checkpoint authority.

Some private channels deliberately persist model-visible or resume-only facts. Goal and rubric state is represented to the model by a versioned, fingerprinted framework-owned `HumanMessage` that transcript and title projections hide. Before a model call, dcode reconciles that notice with the active summary cutoff, postpones reconciliation while dangling tool calls need repair, and replaces malformed or stale notices. `ResumeStateMiddleware` records latest-model context-token usage in the checkpoint, while the resume schema separates successful-turn facts from goal/rubric values that may be client- or graph-written. Reading a selected checkpoint rehydrates those values as of that checkpoint, rather than deriving a thread-wide aggregate.

## dcode sessions: local SQLite and writer fencing

Local dcode state resides in hardened `DEFAULT_STATE_DIR/sessions.db`. `get_checkpointer()` creates an ownership-fenced `AsyncSqliteSaver`. Thread discovery is intentionally metadata-oriented: a covering index lets the listing query obtain checkpoint metadata without scanning blob-bearing state rows. Thread names live in `dcode_thread_names`, take precedence over legacy checkpoint metadata, and use an atomic conditional rename so automatic naming cannot overwrite an existing name.

A client reserves a writable thread with operating-system locks and a random fencing token. Each owned saver checkpoint or pending-write mutation enters the writer gate and validates that the token still belongs to a live reservation. This prevents a stale process from writing after ownership has moved. Deletion takes the same boundary and refuses a thread reserved by another client. Mutation completion is shielded from task cancellation: if cancellation arrives while an operation is running, the code first lets the mutation settle and then re-raises cancellation.

Connection teardown has a separate cancellation concern. dcode records the SQLite handle from the aiosqlite worker while opening, explicitly closes it on interrupted setup, and drains the worker thread after close. This avoids leaked handles and callbacks attempting to use an already-closed event loop.

Deletion removes checkpoint and write rows with names, cached counts, prompts, and side-question costs. It then attempts local compaction-archive and source-owned handoff-snapshot cleanup. Filesystem cleanup is best effort: its failure is logged and does not alter the result of checkpoint deletion.

The development server uses the same database path through `DEEPAGENTS_CODE_SERVER_DB_PATH`. Its generated checkpointer factory installs the delta-history compatibility shim and creates the ownership-fenced saver. The shim is deliberately idempotent and best effort: it forwards the private LangGraph API adapter to an inner saver only when that saver overrides the base delta-history method; otherwise it retains the base ancestor walk.

## Offload archives, compaction, and handoff

Local offloaded history uses a hardened `conversation_history` directory under the user profile when possible. When that location cannot be used, dcode creates private temporary storage and marks it ephemeral. Retention is a non-raising sweep controlled by `history.retention_days`. These Markdown files are recovery artifacts, not the graph checkpoint.

Server-owned offload is guarded as a cross-store protocol. It serializes by thread, accepts an idle or error-status registered thread only when the checkpoint has no pending `next`, tasks, or interrupts, and rereads the checkpoint after compaction. An advanced checkpoint discards the completed summary rather than applying it to newer state. The commit guard allows only `OffloadStateUpdate` channels. In particular, it excludes `messages`, because this route commits against the latest state and must never add or clobber conversation turns outside their graph run.

Client-supplied offload context is untrusted at the HTTP boundary. dcode strips endpoint, proxy, client, transport, and header parameters, then replaces request model selection and model parameters with trusted values checkpointed by a successful turn. This prevents a client from routing credentialed summarization to an arbitrary endpoint.

```mermaid
sequenceDiagram
    participant Caller as Offload caller
    participant Service as Offload service
    participant Store as Checkpoint store
    participant Archive as Archive backend
    Caller->>Service: request compaction
    Service->>Store: check idle state and checkpoint
    Service->>Service: compact and recheck checkpoint
    Service->>Store: reserve summary state
    Service->>Archive: append reversible archive
    Service->>Store: link archive path
    Store-->>Service: linked, absent, or unreadable
    Service-->>Caller: complete, rollback, or indeterminate
```
*The archive link is a recoverable protocol across stores, rather than a distributed transaction.*

For an archive-bearing compaction, the service reserves the summary state before appending the archive under a per-session lock, then stores the resulting path in `_summarization_event`. If linking throws, it reads state back: a confirmed link succeeds, a confirmed missing link rolls the archive append back, and an unreadable result is reported as indeterminate. The final commit is allowed to settle before a request cancellation is re-raised, so cancellation cannot leave the caller assuming that an in-flight write was simply abandoned.

A cache handoff has different semantics: it leaves source context uncompacted, saves a source-owned recovery transcript, and seeds a child thread from the returned summary. The client writes a local discovery seed only when server checkpoints are not shared. Hash-prefixed recovery snapshots belong to their source and can be removed when that source is deleted, including snapshots left by incomplete child creation.

## Process-local context and supplied persistence

`LocalContextMiddleware` persists its private local-context snapshot, summary cutoff, and fingerprint in graph state. It additionally maintains a bounded process-local parent-snapshot cache solely to let forked subagents reuse a byte-identical prompt prefix. A cache miss after restart falls back to detection; it is not lost durable state. When context changes after summary, the update is appended as an internal message rather than rewriting that cached prompt prefix.

QuickJS thread mode persists an isolated interpreter snapshot in private checkpoint state and restores it lazily. Snapshots are a delta chain, are cleared when oversize or on snapshot failure, and can be authenticated with an HMAC tied to the slot ID. If the checkpointer is shared or not fully trusted, configure `snapshot_signing_key`; without it, restored snapshots have no integrity check.

Talon makes persistence a host-supplied boundary. `DeepAgentRuntime` passes a supplied checkpointer to the Deep Agents graph; absent one, `_transcript_saver()` returns `InMemorySaver`, so restart recovery is not durable by default. On shutdown Talon cancels background workers before closing resources. If workers do not stop, it deliberately leaves resources open rather than close a checkpointer under a writer and risk incomplete persistence.

`recover_interrupted()` only works from the latest committed snapshot. It repairs a dangling tool-call batch through `PatchToolCallsMiddleware`, then appends the repair and an interruption marker using the committed checkpoint configuration. It does not recreate uncheckpointed work.

## Change and test guidance

- Preserve stable message IDs and delta replay behavior. Run `libs/deepagents/tests/unit_tests/test_messages_reducer.py` when changing reducers or checkpoint resume behavior.
- Route local dcode writes through the fenced saver and preserve the cancellation-safe completion path. Exercise `libs/code/tests/unit_tests/test_thread_ownership.py` for lease and stale-writer behavior.
- Keep database deletion authoritative before best-effort local archive cleanup; do not represent these domains as transactional.
- Preserve offload's idle/recheck/allowlist boundary and reserve → append → link-or-verify ordering. `libs/code/tests/unit_tests/test_offload_api.py` covers the server protocol.
- Treat checkpointed private state as versioned persisted input: validate old or malformed values and preserve selected-checkpoint semantics. Use `libs/code/tests/unit_tests/test_resume_state.py` and `libs/code/tests/unit_tests/test_goal_state_persistence.py`.
- For durable Talon conversations, supply and operate a durable checkpointer; test interruption recovery against that concrete saver.

See also [Code agent architecture](/openwiki/architecture/code-agent.md), [Context management](/openwiki/concepts/context-management.md), [ACP](/openwiki/integrations/acp.md), [Talon](/openwiki/integrations/talon.md), and [Run a dcode session](/openwiki/workflows/run-dcode-session.md).
