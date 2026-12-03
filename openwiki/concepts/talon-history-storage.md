---
type: storage architecture
title: Talon History Storage
description: Talon keeps LangGraph checkpoints and a trusted-scope conversation archive as separate durable stores, with optional generation-scoped vector retrieval. This page covers startup selection, projection and recovery, scoped access, indexing, deletion, and operating constraints.
tags: [talon, conversation-history, checkpoints, storage, vector-search]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-391fdc49bf40dbfb5144a04d
    resource: repo://libs/talon/deepagents_talon/history/archive.py
  - id: openwiki-source-53519f36c67aac364a6d2521
    resource: repo://libs/talon/deepagents_talon/history/backends.py
  - id: openwiki-source-e9ddf7c97f6606da7c08b9bd
    resource: repo://libs/talon/deepagents_talon/history/checkpoints.py
  - id: openwiki-source-c647bf189212a33453b2f091
    resource: repo://libs/talon/deepagents_talon/history/embeddings.py
  - id: openwiki-source-b4bbdfcf6ad82fe3c0ff595f
    resource: repo://libs/talon/deepagents_talon/history/profiles.py
  - id: openwiki-source-e800e14b1787d0020dd08471
    resource: repo://libs/talon/deepagents_talon/history/records.py
  - id: openwiki-source-ae3de0eab294080f84acfd25
    resource: repo://libs/talon/deepagents_talon/history/vectors.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-4da8a26afda1126992004584
    resource: repo://libs/talon/tests/store_archive_contract.py
  - id: openwiki-source-c996df77875d3c6b30ca07cf
    resource: repo://libs/talon/tests/unit_tests/test_archive_saver.py
  - id: openwiki-source-06d3e41642ffa8b7153931b6
    resource: repo://libs/talon/tests/unit_tests/test_store_archive.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

Talon separates three persistence responsibilities:

- **Checkpoint storage** is the LangGraph saver for graph state, pending writes, and thread deletion.
- **Archive metadata** is a separate unindexed `BaseStore` holding transcript chunks, session ownership, ordering, deletion state, and indexing work.
- **Vector storage** is optional and separate from metadata. Passing the same Store instance for both is rejected.[^archive]

A model-enabled host opens the URI-selected checkpointer and archive independently and gives both to `ConversationSaver`. The no-model path uses `EchoAgentRuntime` instead, so it does not install this composition.[^host]

## Startup and backend selection

`DEEPAGENTS_TALON_CHECKPOINT_URI` and `DEEPAGENTS_TALON_HISTORY_URI` are independent. When absent, each uses the assistant's local checkpoint SQLite path; `DEEPAGENTS_TALON_HISTORY_URI` otherwise selects archive metadata. SQLite/file, PostgreSQL, and MongoDB URI schemes are built in. Other schemes require exactly one entry point in the relevant checkpoint or history plugin group; vector plugins are separately selected when vectors are needed.[^config][^checkpoints][^backends]

History metadata is namespaced by `("talon", assistant_id)`. A metadata backend must provide read-after-write consistency and no automatic TTL; Talon expects one active writer per archive namespace. The journal serializes local access and recovers interrupted writes, but is not a distributed lock or a transaction with checkpoints.[^archive][^journal]

Startup validates the embedding/profile generation before it opens the vector store and starts indexing. Backend/plugin and initialization errors are converted to configuration errors that do not reveal driver details or URI credentials. Atlas server-side embeddings are only permitted with a MongoDB history backend.[^backends]

```mermaid
flowchart TD
    Start["Model-enabled host"] --> CP["Open checkpointer from checkpoint URI"]
    Start --> Meta["Open archive metadata from history URI"]
    Meta --> Gen["Prepare vector generation"]
    Gen --> Off["No vectors recorded or enabled"]
    Gen --> Match["Compatible profile"]
    Gen --> Rebuild["Explicit reindex enabled"]
    Gen --> Reject["Reject incompatible startup"]
    Match --> Vector["Open separate vector Store"]
    Rebuild --> Erase["Erase old vectors with durable cursor"]
    Erase --> Vector
    Off --> Archive["Open archive"]
    Vector --> Archive
    CP --> Saver["ConversationSaver"]
    Archive --> Saver
    Saver --> Host["Serve runtime"]
```

This is the source-backed startup split: checkpoint persistence, archive metadata, and a vector generation have distinct lifecycles.

## Checkpoint-to-archive projection

`ConversationSaver` delegates checkpoint reads, listings, versions, and pending writes to its wrapped saver. On `aput`, only a top-level checkpoint with trusted string `talon_history_channel` and `talon_history_chat` metadata is archiveable. Nested graph namespaces and unscoped work remain checkpoints but produce no transcript. Registering a session binds it to a scope; a later incompatible scope fails before the checkpoint write.[^checkpoints][^archive]

For an archiveable checkpoint, Talon registers the session, reads the parent acknowledgement, derives changed messages, persists the checkpoint, appends archive revisions, and acknowledges the checkpoint only afterwards. There is deliberately no cross-store transaction: an archive failure after the checkpoint commit propagates, and retrying safely repairs the idempotent projection. Cancellation is held until the background task has completed both writes, so reset cannot interleave with an unfinished projection.[^checkpoints]

```mermaid
sequenceDiagram
    participant Graph
    participant Saver as ConversationSaver
    participant CP as Checkpoint Store
    participant Archive as Conversation Archive
    participant Worker as Vector Worker

    Graph->>Saver: aput checkpoint
    Saver->>Archive: register scope and read acknowledgement
    Saver->>CP: persist checkpoint
    CP-->>Saver: committed
    Saver->>Archive: append changed revisions
    Saver->>Archive: acknowledge checkpoint
    Archive-->>Worker: wake indexing
    Saver-->>Graph: result or archive error
```

This is the durability ordering; vector work is outside the checkpoint write path.

Messages are stored as bounded chunks of human, AI, and tool content. AI tool-call arguments are included; system messages and history-tool results are excluded. Deduplication includes session, message identity, revision, and chunk part, preserving edits while avoiding repeated snapshots. Only user human messages and AI messages marked as delivered are indexable.[^archive]

After a channel successfully delivers a final reply, `DeepAgentRuntime.record_delivered_reply` supplies its trusted destination scope and text to `record_delivery`. The archive promotes a matching archived AI revision, or creates a delivered fallback, which is then eligible for indexing. Generated but undelivered AI text is not promoted.[^delivery]

## Scope, tools, and retrieval

The archive's `ArchiveScope` is host-supplied channel/chat state, rather than model-provided tool input. Reads check live session ownership and exact scope before returning a chunk. A narrow legacy Slack exception permits a registered `C...:thread` or `G...:thread` session to accept later appends or delivery recording from its parent channel scope; it never rewrites the stored scope and rejects incompatible providers, directions, malformed parents, and deleting sessions.[^archive]

Agent tools use their trusted scope callback. Pages are limited to 1–20 entries. Transcript and conversation traversal scan at most 500 ordering records; a limit that would make a page falsely complete is returned as an error, with a resume cursor when one is known.[^archive]

Keyword pages report coverage through `has_more`, `next_after`, `pagination_status`, and `scan_status`. Their continuation token is an opaque in-memory entry bound to channel, chat, and query. It can expire on restart, reset, or cache eviction and is not a durable cursor. When enabled, vector search fuses semantic and lexical candidates and reports semantic/index visibility state, so an empty result does not necessarily prove history is absent.[^archive][^vectors]

## Vectors, profiles, and reindexing

The vector worker consumes durable archive work in batches: it writes vector operations before acknowledging metadata rows. Indexing failures are logged and retried without stopping archive or checkpoint writes. Semantic search has a two-second deadline and falls back to keyword candidates on timeout or error. On shutdown, a batch that remains wedged after bounded cancellation can be abandoned; because it was not acknowledged, startup retries it.[^vectors]

```mermaid
flowchart TD
    Append["Append indexable transcript chunk"] --> Queue["Durable index request"]
    Queue --> Worker["Background vector worker"]
    Worker --> Write["Write or delete vector rows"]
    Write --> Ack["Acknowledge archive rows"]
    Write --> Retry["Failure backs off and retries"]
    Query["Search query"] --> Semantic["Semantic search within two seconds"]
    Semantic --> Fuse["Fuse semantic and lexical candidates"]
    Semantic --> Fallback["Timeout or error uses lexical candidates"]
```

This lifecycle keeps transcript durability independent of optional embedding availability.

An embedding fingerprint is the vector generation identity. An existing incompatible fingerprint, or a persisted interrupted reindex, blocks vector-enabled startup unless `DEEPAGENTS_TALON_HISTORY_REINDEX=1` is set. Explicit reindexing marks the operation, deletes the old generation in batches while recording `reindex_cursor`, resets indexing progress, stores the new fingerprint/generation, and rebuilds from retained transcript chunks. The cursor makes interruption restartable.[^backends][^config]

Profiles support `local`, `voyage`, `openai-compatible`, and `atlas` adapters. Client-side adapters bound concurrency and request input, split and pool oversized documents, and reject malformed or wrong-width vectors. Atlas is server-side; the profile validation and backend opening enforce its MongoDB restriction. Configure remote credentials separately and treat embedding profile changes that affect its fingerprint as planned migrations.[^profiles][^embeddings][^backends]

## Erasure, recovery, and testing

Deleting a session through `ConversationSaver` removes hook transcripts when configured, deletes checkpoint state, and then asks the archive to delete its registration. Archive deletion records deletion intent first, removes and acknowledges vectors before text/ownership, and therefore remains retryable. If metadata records prior vector use but Talon cannot open its vector Store, it refuses metadata-only deletion rather than leave embeddings behind.[^checkpoints][^archive][^vectors]

The bounded redo journal first stores intended metadata writes, replays them, and clears the journal only after success. Every serialized archive access recovers a previously interrupted journal first.[^journal]

The shared archive contract exercises idempotent appends, scope isolation, semantic retrieval, revision reuse, vector-before-text deletion, and vector deletion after vector search is disabled. Backend tests cover URI validation, plugin ambiguity, assistant isolation, redacted failures, resource cleanup, and hybrid reset behavior; saver tests cover projection retry and cancellation ordering.[^contract][^backend-tests]

## Operating guidance

1. Keep checkpoint and archive URIs deliberately independent; changing one does not migrate the other.
2. Treat history URIs and remote embedding credentials as secrets. Startup errors intentionally suppress sensitive driver details.
3. Use one active archive writer per namespace and storage with read-after-write consistency/no TTL. The archive journal is recovery machinery, not distributed coordination.
4. Treat a changed embedding fingerprint as a vector migration. Preserve access to the old vector backend until deletion or a planned `DEEPAGENTS_TALON_HISTORY_REINDEX=1` rebuild completes.

## Related pages

- [Runtime behavior](/openwiki/architecture/runtime-behavior.md)
- [State persistence](/openwiki/concepts/state-persistence.md)
- [Talon integration](/openwiki/integrations/talon.md)
- [Security operations](/openwiki/operations/security.md)
- [Testing guide](/openwiki/testing/testing-guide.md)

[^host]: `libs/talon/deepagents_talon/__main__.py` lines 215–252 and 281–315
[^config]: `libs/talon/deepagents_talon/config.py` lines 193–248
[^checkpoints]: `libs/talon/deepagents_talon/history/checkpoints.py` lines 51–71, 164–223, 260–334, and 381–471
[^backends]: `libs/talon/deepagents_talon/history/backends.py` lines 50–119, 246–327, and 371–417
[^archive]: `libs/talon/deepagents_talon/history/archive.py` lines 58–185, 194–282, 284–371, 391–585, and 694–850
[^journal]: `libs/talon/deepagents_talon/history/records.py` lines 231–291
[^delivery]: `libs/talon/deepagents_talon/runtime.py` lines 925–963; `libs/talon/deepagents_talon/history/archive.py` lines 334–371
[^vectors]: `libs/talon/deepagents_talon/history/vectors.py` lines 101–163, 205–283, and 285–404
[^profiles]: `libs/talon/deepagents_talon/history/profiles.py` lines 33–123 and 234–240
[^embeddings]: `libs/talon/deepagents_talon/history/embeddings.py` lines 46–67, 90–156, and 159–317
[^contract]: `libs/talon/tests/store_archive_contract.py` lines 52–158
[^backend-tests]: `libs/talon/tests/unit_tests/test_history_backends.py` lines 33–149, 212–232, 329–392, and 429–463
