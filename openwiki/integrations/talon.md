---
type: runtime integration
title: Talon Runtime Integration
description: Experimental single-operator host for Deep Agents channels, schedules, durable graph checkpoints, and separately archived conversation history. Documents Talon's bootstrap contract and checkpoint-first, retryable archive lifecycle.
tags: [talon, deepagents, runtime, checkpoints, history, channels, mcp, sandboxing]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-88cbc494aafea029472ecfab
    resource: repo://libs/talon/deepagents_talon/data_lifecycle.py
  - id: openwiki-source-391fdc49bf40dbfb5144a04d
    resource: repo://libs/talon/deepagents_talon/history/archive.py
  - id: openwiki-source-53519f36c67aac364a6d2521
    resource: repo://libs/talon/deepagents_talon/history/backends.py
  - id: openwiki-source-e9ddf7c97f6606da7c08b9bd
    resource: repo://libs/talon/deepagents_talon/history/checkpoints.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-31e40ff79779f51cafd03f01
    resource: repo://libs/talon/deepagents_talon/mcp_auth.py
  - id: openwiki-source-82cac27adeecff8a900a40fa
    resource: repo://libs/talon/deepagents_talon/mcp.py
  - id: openwiki-source-ccdb88feadbc25be2fc7b63b
    resource: repo://libs/talon/deepagents_talon/media.py
  - id: openwiki-source-ca1a2f0041cc7c11f4a22b63
    resource: repo://libs/talon/deepagents_talon/memory.py
  - id: openwiki-source-f04ce33d1db21a61b1e6e8b3
    resource: repo://libs/talon/deepagents_talon/model_selection.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-580d91c607e0a09e0659e565
    resource: repo://libs/talon/deepagents_talon/sandbox.py
  - id: openwiki-source-267468fe937003d4716fe6c2
    resource: repo://libs/talon/deepagents_talon/tool_approvals.py
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-e0db085f967450f48196d999
    resource: repo://libs/talon/tests/test_media.py
  - id: openwiki-source-c996df77875d3c6b30ca07cf
    resource: repo://libs/talon/tests/unit_tests/test_archive_saver.py
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Talon Runtime Integration

Talon (`deepagents-talon`) is an experimental alpha local host for long-running Deep Agents. It owns channel adapters, cron scheduling, and the agent runtime in one event loop. It is a **single-operator host**, not a multi-tenant service or isolation boundary: a sender admitted by a channel can cause work using the operator's configured model credentials, local resources, and MCP tools. See [Architecture overview](../architecture/overview.md), [source map](../architecture/source-map.md), [state persistence](../concepts/state-persistence.md), [channel admission](../concepts/talon-channel-admission.md), [history storage](../concepts/talon-history-storage.md), [sandbox partners](sandbox-partners.md), and [Security](../operations/security.md).

## Package and bootstrap contract

Talon requires Python `>=3.14,<3.15`. Its core dependencies include `deepagents>=0.7.44` and `deepagents-code>=0.2.16,<1.0.0`; the `openshell`, `media`, and `media-cpu` extras retain that `deepagents-code` compatibility range. `history-local`, `history-voyage`, and `history-openai` install the optional embedding implementations. `media` and `media-cpu` conflict; use `media-cpu` on GPU-less Linux hosts when CPU PyTorch wheels are intended.

Run from `libs/talon`, or use `--directory libs/talon` from the repository root:

```bash
cd libs/talon
uv sync --group test
AGENT_ASSISTANT_ID=local AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon --once
```

The CLI accepts `--whatsapp`, `--telegram`, `--discord`, and `--slack`; the corresponding `DEEPAGENTS_TALON_<CHANNEL>_ENABLED` value `1`, `true`, or `yes` also enables an adapter. Administrative commands include `mcp config`, `mcp login <server>`, and `pairing list|approve|revoke|pause-jobs`. Run `pause-jobs` only while Talon is stopped because the live host is the cron store's sole writer.

At normal startup, the CLI validates and namespaces the assistant ID, ensures the assistant home and default approval policy, and cleans retained cron/media state. When no `AGENT_MODEL` or `DEEPAGENTS_TALON_MODEL` is configured, it deliberately uses the echo runtime. Otherwise it opens the configured sandbox, LangGraph checkpointer, and conversation archive; wraps the checkpointer in `ConversationSaver`; loads MCP tools; and builds `DeepAgentRuntime`. A scheduler is attached only if a channel is configured. A configured sandbox that cannot start ends the command rather than falling back to host execution.

```mermaid
flowchart TD
    Cli["deepagents-talon CLI"] --> Config["TalonConfig and assistant home"]
    Config --> Cleanup["retention cleanup"]
    Config --> Channels["enabled channel adapters"]
    Config --> Model{"model configured"}
    Model -->|no| Echo["EchoAgentRuntime"]
    Model -->|yes| Stores["checkpointer and archive"]
    Stores --> Saver["ConversationSaver"]
    Saver --> Runtime["DeepAgentRuntime"]
    Echo --> Host["TalonHost"]
    Runtime --> Host
    Channels --> Host
    Host --> Scheduler["scheduler when channels exist"]
```

*Bootstrap constructs either the echo runtime or a graph runtime whose checkpointer is wrapped with conversation-archive behavior.*

`TalonHost.start()` ensures the home, starts the runtime, binds and starts channels, then starts the scheduler. It records a channel before starting it so a partial start unwinds in reverse order. Shutdown cancels background dispatch and active work, then stops channels in reverse order, scheduler, and runtime; a failure stopping one component is logged and does not prevent later cleanup. `AgentRequest` carries host-supplied metadata plus optional callbacks for approval, progress, questions, file transfer, OAuth authorization, and breakout work. `AgentResult` can acknowledge background-result IDs so undeliverable work can be requeued.

## Assistant state, checkpoints, and conversation archive

The assistant ID is limited to a safe 1–128-character identifier. Its home defaults to `~/.deepagents/<assistant_id>/`; `DEEPAGENTS_TALON_HOME` changes the parent. `ensure_home()` creates managed directories with owner-only permissions, installs missing defaults without overwriting existing files, and keeps state-file paths within the resolved home. Treat this home, especially MCP credentials and policy files, as operator-controlled state rather than agent workspace content.

| Domain | Owner and default location | Purpose |
| --- | --- | --- |
| Graph checkpoints | Selected LangGraph checkpointer; `checkpoints.sqlite` by default | Durable graph thread state, pending writes, interruption recovery, and thread deletion. |
| Conversation archive | `StoreConversationArchive`, reached through `ConversationSaver`; SQLite uses the checkpoint path when `DEEPAGENTS_TALON_HISTORY_URI` is unset | Scoped transcript, session, and optional search-index records. |
| Interaction state | `tools.json`, `pairing.json`, `models.json`, and `effort.json` | Approval policy, paired senders, assistant-wide model selection, and effort overrides. |
| Operational state | `cron/`, `channels/`, inbound/outbound media, manifests, and `agents/` | Schedule records, adapter state, downloaded input, and local agent configuration. |

Checkpoint and archive storage are independent even when their default SQLite URIs name the same file: Talon opens separate backend/store connections and does **not** treat them as one transaction. `DEEPAGENTS_TALON_CHECKPOINT_URI` selects SQLite/file, PostgreSQL, MongoDB, or one trusted `deepagents_talon.checkpoint_backends` entry point; built-ins take precedence and an unknown or duplicate plugin scheme fails startup. A checkpoint plugin receives the unchanged URI and owns setup and cleanup. Changing a checkpoint URI does not migrate old checkpoints; use separate databases for separate assistants because remote checkpoint thread IDs are not automatically assistant-namespaced.

`DEEPAGENTS_TALON_HISTORY_URI` separately selects built-in SQLite, PostgreSQL, or MongoDB metadata storage, or exactly one `deepagents_talon.history_backends` entry point for another scheme. Archives use the namespace `("talon", assistant_id)`, so assistants can share an archive database safely at the archive layer. The archive expects one active writer per namespace and a read-after-write-consistent metadata store. Optional vector data uses a separate store. An incompatible enabled embedding profile blocks startup unless `DEEPAGENTS_TALON_HISTORY_REINDEX=1` explicitly rebuilds vectors while retaining transcript records; Atlas server-side embeddings require MongoDB.

### Checkpoint-first, non-transactional archive lifecycle

`ConversationSaver` is the critical adapter between the graph's durable state and user-visible history. It deliberately makes a graph checkpoint durable before archiving that checkpoint's committed messages. It first registers the trusted session ownership in the archive, derives changed messages, calls the underlying `aput`, then appends archive entries and records the archived checkpoint acknowledgement. The early registration rejects an attempt to reuse a session ID under a different trusted scope before the checkpoint backend is mutated.

```mermaid
sequenceDiagram
    participant Graph as Graph invocation
    participant Saver as ConversationSaver
    participant Checkpoint as Checkpoint backend
    participant Archive as Conversation archive
    Graph->>Saver: aput scoped checkpoint
    Saver->>Archive: register trusted session scope
    Saver->>Checkpoint: persist checkpoint
    Checkpoint-->>Saver: durable checkpoint
    Saver->>Archive: append committed message revisions
    Saver->>Archive: acknowledge checkpoint
    Saver-->>Graph: success
    Note over Checkpoint,Archive: Archive failure leaves checkpoint durable and archive retryable
```

*The normal write sequence is checkpoint-first for messages; it is intentionally not a cross-store transaction.*

This ordering has intentional failure semantics:

- A checkpoint failure does not archive uncommitted messages.
- An archive failure is propagated after checkpoint persistence. Retrying the same write, or writing a later checkpoint, reconstructs the missing messages from the unacknowledged parent checkpoint. Archive message revisions are idempotent, so repair does not duplicate them.
- Cancellation is shielded until both writes finish, then cancellation is re-raised. This prevents reset from racing an unfinished archive write.
- Pending graph writes are stored only by the checkpointer and become archival candidates only after a later checkpoint commits.

Archive scope is never taken from model arguments. It comes from trusted host `history_channel` and `history_chat` metadata; nested checkpoint namespaces and unscoped writes do not enter the archive. A session registration is bound to its scope and cannot be reassigned. Retrieval checks the live session owner and scope, limits a page to 20 entries and a scan to 500 records, and rejects invalid session cursors. The Slack thread compatibility rule is a deliberate exception for channel-scoped history. Final AI text becomes semantically indexable only after the host confirms delivery; internally generated or undelivered replies can remain transcript records but are not promoted as delivered content.

Scheduled turns may receive their origin chat's scope for read-only history tools, but their checkpoint writes do not archive the scheduled run transcript. If a non-silent scheduled result is successfully delivered, the host records that delivered result in the origin scope. This separates an unattended run's internal state from a reply the user actually received.

History erasure is also retryable rather than transactional: Talon deletes the backend thread before deleting its archive session. A backend deletion failure retains the archive registration; archive/vector deletion records durable intent and resumes after interruption. The active and any running conversation cannot be deleted by `delete_conversations`; batch failures can leave a partial result to retry. `/reset-all-history` must stop active work before it clears the current chat scope.

Startup cleanup separately prunes completed cron records after `DEEPAGENTS_TALON_CRON_RETENTION_DAYS` (30 days by default) and inbound media after `DEEPAGENTS_TALON_INBOUND_MEDIA_RETENTION_HOURS` (24 hours by default). It does not delete checkpoints, archives, pairing state, or approval policy.

When memory sources are configured, `TalonMemoryMiddleware` reloads them before every turn rather than retaining memory contents in checkpoint state. The middleware gives the injected system-message cache breakpoint Talon's one-hour TTL, matching the Anthropic prompt-cache middleware.

## Graph composition, models, and host interaction

`DeepAgentRuntime` constructs a Deep Agents graph at start. It combines filesystem and binary-content handling, selected-model summarization, selected-model and effort middleware, progress updates, human-in-the-loop approvals, hooks, task/background subagents, optional context compaction, memory, skills, MCP middleware, and Anthropic prompt caching. It starts with a graph snapshot and captures that snapshot for an invocation; a changed approval policy causes a replacement graph to be constructed before a later turn uses it.

The primary operational limits are a positive graph recursion limit (`DEEPAGENTS_TALON_RECURSION_LIMIT`, default 500), transient-provider retry budget (default 3), continuation budget (default 3), and background concurrency (`DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS`). Interim chat updates are controlled per process by `DEEPAGENTS_TALON_VERBOSITY`: `1` disables them, `2` permits at most two for long tasks, and `3` permits unrestricted updates. Final replies and host-visible tool activity are unaffected.

`/model` can list choices for a sender, but only an operator can change Talon's assistant-wide selection. The runtime validates and constructs a requested model before atomically persisting the selection; `default` clears the override. Each turn captures selection before invocation, so a concurrent switch affects later turns. Model selection is scoped to an invocation: the runtime resolves an optional selected model, falls back to the default when it is unavailable, and its summarization middleware uses a cached summarizer sized for the selected model while subagents retain the startup summarizer. The selectable catalog is discovered from credentialed providers in Talon's environment, with the startup model always included.

For a chat, the host derives a provider-scoped conversation root, serializes its turns, and supplies trusted history scope rather than accepting it from inbound metadata. A new normal message replaces and cancels active work for that conversation after dispatching commands, approvals, authorization, and pending-question replies. It then recovers persisted state before the replacement turn.

On initialization, `tools.json` supplies exact-name defaults for `update_tool_approvals`, `delete_conversations`, `update_mcp_server`, `start_async_task`, and `send_message`. A `true` policy value requests a human approval interrupt; it neither authorizes a sender nor makes a tool available. Policy reads require a bounded regular no-follow file and updates use a byte revision with atomic compare-and-swap. A saved change applies on the next invocation, preserving the graph snapshot already serving a turn.

Inbound media is untrusted. Talon preserves user text while representing documents as JSON-escaped path notices and binary media as path notices; it attaches base64 image blocks only for readable image-classified files no larger than 5 MiB. In remote-sandbox mode it stages inbound documents before graph invocation.

## Channels, MCP, and sandbox boundary

Talon includes WhatsApp, Telegram, Discord, and Slack adapters. Configure credentials and exposure policy before enabling an adapter. Sender pairing is available for Discord, Slack, and Telegram and is distinct from tool approval: pairing determines whether a sender is admitted, while approval governs interrupts for selected tools after admission.

`MCPToolProvider` loads configured MCP tools and adds status, reload/configuration, and OAuth-authentication management tools. It serializes reloads and rejects a tool-name collision with those management tools. The runtime publishes refreshed tools only by successfully constructing a replacement graph, so failed reloads leave the prior graph usable and running turns retain their graph snapshot.

MCP OAuth invoked without a channel authorization handler—such as from scheduled jobs or background subagents—fails with a remedy to authorize in chat or run `deepagents-talon mcp login <server>`. Token storage derives a filename from server identity and OAuth settings, uses locked owner-only atomic writes, preserves an old refresh token when a refresh response omits one, and excludes an environment-configured client secret from stored registration. Keep MCP configuration and credentials outside agent-editable workspace paths.

Sandboxing is opt-in through `DEEPAGENTS_TALON_SANDBOX`. When enabled, shell and ordinary agent filesystem operations use the remote backend, while assistant `skills/`, `memory/`, and blob routes stay host-backed; this prevents a sandboxed agent from rewriting `tools.json` and preserves blobs across sandbox recreation. MCP tools, web tools, and host channel/media processing still execute on the host. Therefore sandboxing is not a multi-tenant security boundary; run Talon under an OS account and with credentials appropriate to the most privileged enabled integration.

## Focused validation

Run the package test suite with:

```bash
cd libs/talon
uv sync --group test
uv run --group test pytest tests/
```

For this lifecycle, `tests/unit_tests/test_archive_saver.py` is the focused contract suite. It verifies that a failed checkpoint never archives uncommitted messages; an archive failure leaves the checkpoint durable and can be repaired by repeat or later checkpoint after reopening; trusted scope reassignment is rejected before checkpoint mutation; nested and unscoped writes stay out of history; cancellation waits for checkpoint/archive completion before reset; and deletion failures remain retryable. Complement it with archive/store tests for retrieval and indexing, `tests/test_main.py` for bootstrap/channel selection, `tests/test_host.py` for lifecycle and delivery, and `tests/test_runtime.py` for graph behavior and limits. `tests/unit_tests/test_model_selection.py`, `tests/test_media.py`, `tests/test_mcp.py`, and `tests/test_mcp_auth.py` cover the named integration boundaries.
