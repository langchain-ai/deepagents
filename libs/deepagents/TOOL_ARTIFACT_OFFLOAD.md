# Proposal: Application-only tool artifact offload

**Status:** Design only. No runtime behavior changes.

## Goal

Keep large `ToolMessage.artifact` payloads out of checkpoints without discarding them or making them available to the model. Some MCP tools return large structured artifacts alongside text. Evicting the text alone leaves the structured payload in every checkpoint that carries the message. The parent change caps retained artifacts by dropping them; the implementation proposed here would replace that policy with lossless offload where supported.

## Storage and access

- Reuse the agent's configured filesystem backend: use its existing `upload_files` / `download_files` methods and async equivalents. No new storage interface or service. Configure an opt-in artifact prefix on that backend; for a `CompositeBackend`, it can route to an existing durable delegate. Never use a `StateBackend` route (the bytes would still be checkpointed) or task-local storage that expires before the checkpoint.
- The artifact prefix is **application-only**, unlike the existing text archive. The application uses the backend directly; the agent's tool-facing view must not read, list, search, write, or delete that prefix, including via ancestor paths or aliases. If the agent has shell or sandbox access to the underlying files, tool filtering is not enough: use a route outside its mounts and credentials, or leave the artifact inline. Keep references and payloads out of model-visible content and media rehydration.
- Use an immutable blob key scoped to the application's authorized checkpoint/thread namespace. Store a small versioned reference in the artifact field, with an opaque key, codec identifier, byte length, and digest. The application resolver takes an authorized scope as well as the reference; the reference itself is not a credential. Keep blobs as long as any retained checkpoint can reference them; do not introduce time-based deletion in the first implementation.

## Write and read behavior

1. Start in the shared sync and async tool-message eviction paths. Keep text archiving independent. In the first version, only handle messages that already take this path; do not scan or migrate historical checkpoints.
2. Leave absent artifacts, existing references, and small artifacts unchanged. Use the 4 KiB encoded-payload cutoff from the parent as the initial threshold. Store bytes only for an approved, non-pickle codec that can round-trip the artifact; encoding success alone is not a guarantee that decoding restores the value. An unencodable object stays on the live message, but a checkpointer may still reject it.
3. Replace the artifact only after upload succeeds and download through the same backend path returns the exact bytes and can decode them. An upload response alone is insufficient: a composite backend may return nominal success even if its delegate omits a response. If the route is ineligible, the codec is unsupported, or write or verification fails, retain the original artifact. A successful blob write followed by a failed checkpoint write may leave an orphan, but must not lose the source data.
4. Trusted application code explicitly resolves the reference after loading a checkpoint. Validate scope, version, size, and digest before decoding; report missing, corrupt, and unsupported references explicitly rather than returning an empty artifact. Never reinsert the decoded value into checkpointed history just to serve a read.

## Implementation acceptance criteria

- A large MCP artifact round-trips via its reference after reopening a SQLite checkpoint with a fresh saver and backend instance. Compare checkpoint bytes with inline storage and measure the archived bytes separately. Confirm the result is replaced before the first relevant checkpoint write; a later summarization pass cannot shrink older checkpoints.
- Both sync and async paths preserve small artifacts and retain the original on encode failure, an unsupported or state-backed route, write failure, and missing or mismatched readback. Verify an unencodable value by object identity in memory, not by claiming it can be checkpointed.
- Verify the artifact route is inaccessible through agent tools and any enabled shell, while the application can still read it after restart. Verify cross-scope resolution is rejected. Text previews and existing media handling remain unchanged.

## Decisions before implementation

Choose the first supported durable route and codec. For Talon, preserve `_TaskArchives`' durability checks; its `awrite` override does not govern byte uploads. Do not add private artifact paths to its model-facing archive list. Keep default enablement and historical migration out of scope. This design does not change the parent PR's drop behavior: do not treat that parent as a lossless fix or ship it as one without a follow-up or a separate decision to preserve artifacts inline.
