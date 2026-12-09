# Proposal: Application-only tool artifact offload

**Status:** Design only. No runtime behavior changes.

## Goal

Keep large `ToolMessage.artifact` payloads out of checkpoints without discarding them or making them available to the model. Some MCP tools return large structured artifacts alongside text. Evicting the text alone leaves the structured payload in every checkpoint that carries the message. The parent change caps retained artifacts by dropping them; the implementation proposed here would replace that policy with lossless offload where supported.

## Storage and access

- Add an optional, application-supplied durable byte store, separate from the agent's filesystem backend and graph state. Start with one store contract, not adapters for every backend. Do not supply a default or enable it automatically for Talon.
- The application owns access and lifetime. Keep the store, credentials, and retrieval API outside agent tools, sandbox mounts, and shell access. A private directory alone is not a boundary if the agent shell runs as the same user. Route neither payloads nor references through model-visible text, tool metadata sent to the model, or media rehydration.
- Use an immutable blob key scoped to the application's authorized checkpoint/thread namespace. Store a small versioned reference in the artifact field, with an opaque key, codec identifier, byte length, and digest. The application resolver takes an authorized scope as well as the reference; the reference itself is not a credential. Keep blobs as long as any retained checkpoint can reference them; do not introduce time-based deletion in the first implementation.

## Write and read behavior

1. Start in the shared sync and async tool-message eviction paths. Keep text archiving independent. In the first version, only handle messages that already take this path; do not scan or migrate historical checkpoints.
2. Leave absent artifacts, existing references, and small artifacts unchanged. Use the 4 KiB encoded-payload cutoff from the parent as the initial threshold. Store bytes only for an approved, non-pickle codec that can round-trip the artifact; encoding success alone is not a guarantee that decoding restores the value. An unencodable object stays on the live message, but a checkpointer may still reject it.
3. Replace the artifact only after the store acknowledges a durable write and an application-side readback verifies the payload and can decode it. If the store is absent, the codec is unsupported, or write or verification fails, retain the original artifact. A successful blob write followed by a failed checkpoint write may leave an orphan, but must not lose the source data.
4. Trusted application code explicitly resolves the reference after loading a checkpoint. Validate scope, version, size, and digest before decoding; report missing, corrupt, and unsupported references explicitly rather than returning an empty artifact. Never reinsert the decoded value into checkpointed history just to serve a read.

## Implementation acceptance criteria

- A large MCP artifact round-trips via its reference after reopening a SQLite checkpoint with a fresh saver and store client. Compare checkpoint bytes with inline storage and keep the store's bytes out of that measurement. Confirm the result is replaced before the first relevant checkpoint write; a later summarization pass cannot shrink older checkpoints.
- Both sync and async paths preserve small artifacts and retain the original on encode failure, missing store, write failure, and readback failure. Verify an unencodable value by object identity in memory, not by claiming it can be checkpointed.
- No new agent-visible file, tool, model message field, or diagnostic log exposes the private blob or reference. Verify that a reference copied from another scope cannot be resolved. Text previews and existing media handling remain unchanged.

## Decisions before implementation

Agree on the private store and its retention owner, the initial codec/type support, and where Talon application code would call the resolver. Keep default installation and historical migration out of scope. This design does not change the parent PR's drop behavior: do not treat that parent as a lossless fix or ship it as one without a follow-up or a separate decision to preserve artifacts inline.
