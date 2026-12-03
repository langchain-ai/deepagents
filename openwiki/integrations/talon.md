---
type: integration
title: Talon Runtime Integration
description: Experimental local host that connects Deep Agents to chat channels, schedules, persistent state, sandboxes, history, model selection, and MCP tools.
tags: [talon, deepagents, runtime, channels, mcp, sandboxing]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-88cbc494aafea029472ecfab
    resource: repo://libs/talon/deepagents_talon/data_lifecycle.py
  - id: openwiki-source-53519f36c67aac364a6d2521
    resource: repo://libs/talon/deepagents_talon/history/backends.py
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
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Talon Runtime Integration

Talon is an experimental alpha local host for long-running Deep Agents. It is a single-operator integration boundary, not a multi-tenant service: an admitted sender can consume the operator's configured model credentials, local resources, and MCP tools. See [Architecture overview](../architecture/overview.md), [Runtime behavior](../architecture/runtime-behavior.md), [channel admission](../concepts/talon-channel-admission.md), [history storage](../concepts/talon-history-storage.md), [scheduling](../concepts/talon-scheduling.md), [MCP](mcp.md), and [Security](../operations/security.md).

## Install and bootstrap

Talon is packaged as `deepagents-talon` and currently requires Python `>=3.14,<3.15`. Its core dependencies include `deepagents>=0.7.44` and `deepagents-code>=0.2.16,<1.0.0`; the `openshell`, `media`, and `media-cpu` extras retain the same `deepagents-code` compatibility floor. `media` and `media-cpu` conflict; use the latter on GPU-less Linux hosts when CPU PyTorch wheels are intended.

Run from `libs/talon`, or use `--directory libs/talon` from the repository root:

```bash
cd libs/talon
uv sync --group test
AGENT_ASSISTANT_ID=local AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon --once
```

The CLI takes `--whatsapp`, `--telegram`, `--discord`, and `--slack`. The matching `DEEPAGENTS_TALON_<CHANNEL>_ENABLED` setting also enables an adapter when its value is `1`, `true`, or `yes`. Administrative commands include `mcp config`, `mcp login <server>`, and `pairing list|approve|revoke|pause-jobs`; run `pause-jobs` only while Talon is stopped, because the live host is the cron store's sole writer.

At normal startup, the CLI validates and namespaces the assistant ID, ensures the assistant home and default approval policy, and prunes retained cron/media state before building channels. If no `AGENT_MODEL` or `DEEPAGENTS_TALON_MODEL` is configured, it deliberately starts the echo runtime. With a model, it opens the configured sandbox, checkpointer, and history archive; loads MCP tools; and builds `DeepAgentRuntime` with MCP refresh/reload hooks, manifests, subagents, cron store, and sandbox backend. A persistent scheduler is attached only when at least one channel is configured. A configured sandbox that cannot start terminates the command rather than falling back to host execution.

```mermaid
flowchart TD
    Cli["deepagents-talon CLI"] --> Config["TalonConfig and assistant home"]
    Config --> Cleanup["retention cleanup"]
    Config --> Channels["enabled channel adapters"]
    Config --> Runtime["echo or DeepAgentRuntime"]
    Channels --> Host["TalonHost"]
    Runtime --> Host
    Host --> Scheduler["scheduler when channels exist"]
    Channels --> Request["AgentRequest"]
    Request --> Runtime
    Runtime --> Result["AgentResult"]
    Result --> Host
    Host --> Channels
```

*The bootstrap and host lifecycle: the host binds adapters and delivers replies, while the runtime owns the agent graph.*

`TalonHost.start()` ensures the home, starts the runtime, binds and starts channels, then starts the scheduler. It records a channel before starting it so a partial start unwinds in reverse order. Shutdown cancels background dispatch and active work, then stops channels in reverse order, scheduler, and runtime; a failure stopping one component is logged and does not prevent later cleanup. `AgentRequest` carries host-supplied metadata plus optional callbacks for approval, progress, questions, file transfer, OAuth authorization, and breakout work. `AgentResult` can acknowledge background-result IDs so undeliverable work can be requeued.

## Assistant home, persistence, and history

The assistant ID is limited to a safe 1–128-character identifier and defaults to `~/.deepagents/<assistant_id>/`; `DEEPAGENTS_TALON_HOME` changes the parent. `ensure_home()` creates the home and runtime directories with owner-only permissions, installs missing Markdown defaults without overwriting existing files, and initializes `tools.json`. Treat this home and its MCP credentials as operator-controlled state, not agent workspace content.

| Domain | Owner and location | Meaning |
| --- | --- | --- |
| Checkpoints | LangGraph checkpointer; `checkpoints.sqlite` by default | Graph/thread recovery. `DEEPAGENTS_TALON_CHECKPOINT_URI` is independent of history. |
| Conversation archive | `ConversationSaver` over a `StoreConversationArchive` | Delivered-reply history, scoped by trusted channel and chat. |
| Interaction state | `tools.json`, `pairing.json`, `models.json`, and `effort.json` | Approval policy, paired senders, assistant-wide model selection, and model effort overrides. |
| Operational state | `cron/`, `channels/`, inbound/outbound media, manifests, and `agents/` | Schedule records, adapter state, downloaded input, and local agent configuration. |

History defaults to a SQLite store using the checkpoint path when `DEEPAGENTS_TALON_HISTORY_URI` is unset. SQLite, PostgreSQL, and MongoDB are built in; another URI scheme needs exactly one `deepagents_talon.history_backends` entry point. Startup bounds store initialization and redacts underlying connection errors. Optional vector history tracks an embedding-profile fingerprint: an incompatible profile fails startup unless `DEEPAGENTS_TALON_HISTORY_REINDEX=1` explicitly rebuilds vectors without deleting transcripts. Atlas server-side embeddings require MongoDB.

Startup cleanup separately prunes completed cron records after `DEEPAGENTS_TALON_CRON_RETENTION_DAYS` (30 days by default) and inbound media after `DEEPAGENTS_TALON_INBOUND_MEDIA_RETENTION_HOURS` (24 hours by default). It does not imply deletion of checkpoints, archives, pairing state, or approval policy.

When memory sources are configured, `TalonMemoryMiddleware` reloads them before every turn rather than retaining memory contents in checkpoint state. The middleware gives the injected system-message cache breakpoint Talon's one-hour TTL, matching the Anthropic prompt-cache middleware.

## Graph composition, models, and limits

`DeepAgentRuntime` constructs a Deep Agents graph at start. It combines filesystem and binary-content handling, selected-model summarization, selected-model and effort middleware, progress updates, human-in-the-loop approvals, hooks, task/background subagents, optional context compaction, memory, skills, MCP middleware, and Anthropic prompt caching. It starts with a graph snapshot and captures that snapshot for an invocation; a changed approval policy causes a replacement graph to be constructed before a later turn uses it.

The primary operational limits are a positive graph recursion limit (`DEEPAGENTS_TALON_RECURSION_LIMIT`, default 500), transient-provider retry budget (default 3), continuation budget (default 3), and background concurrency (`DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS`). Interim chat updates are controlled per process by `DEEPAGENTS_TALON_VERBOSITY`: `1` disables them, `2` permits at most two for long tasks, and `3` permits unrestricted updates. Final replies and host-visible tool activity are unaffected.

`/model` can list choices for a sender, but only an operator can change Talon's assistant-wide selection. The runtime validates and constructs a requested model before atomically persisting the selection; `default` clears the override. Each turn captures selection before invocation, so a concurrent switch affects later turns. Model selection is scoped to an invocation: the runtime resolves an optional selected model, falls back to the default when it is unavailable, and its summarization middleware uses a cached summarizer sized for the selected model while subagents retain the startup summarizer. The selectable catalog is discovered from credentialed providers in Talon's environment, with the startup model always included.

## Channels, interactions, and admission

Talon includes WhatsApp, Telegram, Discord, and Slack adapters. Configure credentials and exposure policy before enabling an adapter. Sender pairing is available for Discord, Slack, and Telegram and is distinct from tool approval: pairing determines whether a sender is admitted, while approval governs interrupts for selected tools after admission.

For a chat, the host derives a provider-scoped conversation root, serializes its turns, and supplies trusted history scope rather than accepting it from inbound metadata. A new normal message replaces and cancels active work for that conversation, then recovers persisted state before the replacement turn. Scheduled work may look up that scope but does not archive or delete conversations.

On initialization, `tools.json` supplies exact-name defaults for `update_tool_approvals`, `delete_conversations`, `update_mcp_server`, `start_async_task`, and `send_message`. A `true` policy value requests a human approval interrupt; it neither authorizes a sender nor makes a tool available. Policy reads require a bounded regular no-follow file and updates use a byte revision with atomic compare-and-swap. A saved change applies on the next invocation, preserving the graph snapshot already serving a turn.

Inbound media is untrusted. Talon preserves user text while representing documents as JSON-escaped path notices and binary media as path notices; it attaches base64 image blocks only for readable image-classified files no larger than 5 MiB. In remote-sandbox mode it stages inbound documents before graph invocation.

## MCP, OAuth, and sandboxes

`MCPToolProvider` loads configured MCP tools and adds status, reload/configuration, and OAuth-authentication management tools. It serializes reloads and rejects a tool-name collision with those management tools. The runtime publishes refreshed tools only by successfully constructing a replacement graph, so failed reloads leave the prior graph usable and running turns retain their graph snapshot.

MCP OAuth invoked without a channel authorization handler—such as from scheduled jobs or background subagents—fails with a remedy to authorize in chat or run `deepagents-talon mcp login <server>`. Token storage derives a filename from server identity and OAuth settings, uses locked owner-only atomic writes, preserves an old refresh token when a refresh response omits one, and excludes an environment-configured client secret from stored registration. Keep MCP configuration and credentials outside agent-editable workspace paths.

Sandboxing is opt-in through `DEEPAGENTS_TALON_SANDBOX`. When enabled, shell and ordinary agent filesystem operations use the remote backend, while assistant `skills/`, `memory/`, and blob routes stay host-backed; this prevents a sandboxed agent from rewriting `tools.json` and preserves blobs across sandbox recreation. MCP tools, web tools, and host channel/media processing still execute on the host, so sandboxing is not a multi-tenant security boundary. Run Talon under an OS account and with credentials appropriate to the most privileged enabled integration.

## Focused validation

Run `tests/test_main.py` for bootstrap/channel selection, `tests/test_host.py` for lifecycle unwind, routing, interruption, delivery, approvals, and OAuth callbacks, and `tests/test_runtime.py` for graph behavior and operational limits. `tests/unit_tests/test_model_selection.py` covers selection persistence, unavailable-model fallback, selected-model context budgeting, and gateway validation. For data boundaries, use `tests/test_media.py`, `tests/test_mcp.py`, `tests/test_mcp_auth.py`, history backend tests, and the channel-specific suites.
