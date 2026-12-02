---
type: "Reference"
title: "Talon Runtime Integration"
openwiki_generated: true
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-88cbc494aafea029472ecfab
    resource: repo://libs/talon/deepagents_talon/data_lifecycle.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-31e40ff79779f51cafd03f01
    resource: repo://libs/talon/deepagents_talon/mcp_auth.py
  - id: openwiki-source-ccdb88feadbc25be2fc7b63b
    resource: repo://libs/talon/deepagents_talon/media.py
  - id: openwiki-source-ca1a2f0041cc7c11f4a22b63
    resource: repo://libs/talon/deepagents_talon/memory.py
  - id: openwiki-source-f04ce33d1db21a61b1e6e8b3
    resource: repo://libs/talon/deepagents_talon/model_selection.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-e0db085f967450f48196d999
    resource: repo://libs/talon/tests/test_media.py
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---


# Talon Runtime Integration

Talon is an experimental, alpha-status local host for long-running Deep Agents. It is a single-operator integration boundary, not a multi-tenant service: an admitted sender can cause use of the operator's configured model credentials, local resources, and MCP tools. See [Architecture overview](../architecture/overview.md), [Talon channel admission](../concepts/talon-channel-admission.md), [Talon history storage](../concepts/talon-history-storage.md), [Talon scheduling](../concepts/talon-scheduling.md), [MCP](mcp.md), and [Security](../operations/security.md).

## Bootstrap and lifecycle

Run from `libs/talon`, or use `--directory libs/talon` from the repository root:

```bash
cd libs/talon
uv sync --group test
AGENT_ASSISTANT_ID=local AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon --once
```

The `deepagents-talon` CLI accepts `--whatsapp`, `--telegram`, `--discord`, and `--slack`; the corresponding `DEEPAGENTS_TALON_<CHANNEL>_ENABLED` setting also enables an adapter when its value is `1`, `true`, or `yes`. It provides `mcp config`, `mcp login <server>`, and `pairing list|approve|revoke|pause-jobs` administration commands. `pause-jobs` must be run while Talon is stopped because the host is the cron store's sole writer.

The CLI validates and namespaces the assistant ID, initializes its home and default approval policy, prunes retained cron/media state, constructs enabled channels, then builds the runtime. Without `AGENT_MODEL` or `DEEPAGENTS_TALON_MODEL`, it deliberately uses the echo runtime. With a model, it opens the configured sandbox, checkpointer, and history archive, loads MCP tools, and passes their refresh/reload hooks, assistant manifests, cron store, and sandbox backend into `DeepAgentRuntime`. A persistent scheduler is attached only if one or more channels were configured. A sandbox startup failure exits; it does not silently use host execution.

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

*The host translates provider events to runtime invocations and owns reply delivery; the runtime owns the agent graph.*

`TalonHost.start()` ensures the home and starts the runtime, binds callbacks and starts channels, then starts the scheduler. It tracks a channel before starting it, so a partially started channel is stopped during reverse-order unwind. On shutdown it cancels background dispatch and active work before stopping channels in reverse order, then scheduler and runtime; individual stop errors are logged without preventing remaining cleanup. `AgentRequest` contains host-supplied metadata and optional channel handlers for approval, progress, questions, file sending, OAuth authorization, and breakout work. `AgentResult` returns acknowledged background-result IDs so the host can requeue work if it cannot deliver the reply.

## Assistant home and state ownership

The assistant ID is restricted to a safe, 128-character identifier and namespaces `~/.deepagents/<assistant_id>/` by default; `DEEPAGENTS_TALON_HOME` changes the parent. `ensure_home()` creates the home and key children with owner-only permissions, installs missing defaults without overwriting existing files, and creates `tools.json` if absent. Treat the home, MCP configuration, and credential state as operator-owned rather than agent-editable workspace content.

| Domain | Owner and location | Meaning |
| --- | --- | --- |
| Checkpoints | LangGraph checkpointer; default `checkpoints.sqlite` in the assistant home | Graph/thread recovery; `DEEPAGENTS_TALON_CHECKPOINT_URI` selects it independently. |
| Conversation archive | `ConversationSaver`; default archive or `DEEPAGENTS_TALON_HISTORY_URI` | Searchable delivered-reply history, scoped to trusted channel and chat. |
| Interaction policy | `tools.json`, `pairing.json`, and `models.json` in the home | Approval prompts, paired senders, and the assistant-wide model selection. |
| Operational files | `cron/`, `channels/`, inbound media, manifests, and agents | Scheduler data, adapter state, downloaded input, and local configuration. |

History URI validation is independent of checkpoint selection. At startup, retention cleanup separately prunes completed cron records after `DEEPAGENTS_TALON_CRON_RETENTION_DAYS` (30 days by default) and inbound media after `DEEPAGENTS_TALON_INBOUND_MEDIA_RETENTION_HOURS` (24 hours by default). It does not imply deletion of checkpoints, archives, pairing state, or approval policy.

### Memory, models, and graph snapshots

When configured memory sources exist, `TalonMemoryMiddleware` reloads them before every turn instead of retaining `memory_contents` in checkpoint state. It also aligns the injected system-message cache breakpoint with Talon's one-hour prompt-cache TTL, avoiding invalid shorter-after-longer Anthropic cache ordering.

`/model` lists models for any sender but only an operator can change the assistant-wide selection. A requested model is constructed before its selection is persisted to `models.json`; `default` clears the saved override. A turn captures its selected model before invocation, so a concurrent switch affects later turns only. The runtime resolves the selected model per invocation, falls back to the default if that selected model is no longer usable, and sizes its cached summarizer for that selected model; subagents retain the startup summarizer.

## Approval and interaction boundaries

On first initialization, `tools.json` has five exact-name defaults: `update_tool_approvals`, `delete_conversations`, `update_mcp_server`, `start_async_task`, and `send_message`. A `true` value requests a human approval interrupt; it does not grant authorization or make a tool available. Reads require a bounded no-follow regular file. Updates use an expected byte revision and atomic merge, so they take effect on the next invocation rather than mutate the active graph snapshot. Keep approval policy distinct from pairing: pairing admits a sender; approvals govern selected tool interrupts for an admitted request.

The host supplies interaction callbacks only for the originating eligible turn. Accordingly, `send_file` is assembled into the main graph over the agent filesystem backend but rejects subagent or handlerless invocation. It enforces the configured byte limit, sanitizes recipient-facing names by neutralizing separators and control/format characters, rejects dot-only names, retains a useful extension, and does not expose channel failure details to the model. The host stages a private no-follow file in a per-send directory, uploads through the origin channel with retry while the turn remains eligible, and removes the directory in every outcome.

Inbound media remains untrusted. Talon preserves user text, renders document paths as JSON-escaped untrusted notices and binary media as path notices, and attaches a base64 image block only for a readable image-classified file at most 5 MiB.

## Channels and delivery

Talon has WhatsApp, Telegram, Discord, and Slack adapters. Configure each adapter's credentials and exposure policy before enabling it. Sender pairing is available only for Discord, Slack, and Telegram. Its store atomically persists pending codes and approved channel-bound senders, fails closed if pairing state cannot be read, and gives a paired sender access without authority to pair others or change approvals.

WhatsApp uses an authenticated HTTP loopback bridge. The Python adapter validates loopback URLs and sends a bearer token, may launch and health-check the Node process, and the bridge rejects unauthenticated calls or send operations before its WhatsApp client connects.

Slack is enabled by `--slack` or `DEEPAGENTS_TALON_SLACK_ENABLED`; bot and app tokens are required for Socket Mode. It authenticates with `auth_test`, acknowledges envelopes before dispatch, deduplicates bounded recent event IDs, and reports an SDK reconnect closure as reconnecting. It accepts DMs and `app_mention` events only, discarding bot and unsupported subtype events. DMs use the channel as the conversation ID; channel work uses the thread root.

Slack's inbound download sends the bot token only to exact HTTPS `files.slack.com` URLs, rejects redirects, applies declared and streamed size caps, writes owner-only no-follow files, and removes partial output on failure. Outbound text is conservatively formatted and chunked at 4,000 characters with mention restrictions. Outbound media is validated under the configured outbound root and streamed externally only to a Slack file host before upload completion.

A new message for an active conversation cancels the prior turn and recovers persisted state before replacement work. History scope is supplied from trusted request metadata. Scheduled turns can look up that scope but do not archive or delete conversations; archive operations remain isolated by channel and chat.

## MCP and OAuth

MCP configuration is loaded by `MCPToolProvider` and should remain outside the agent workspace. The provider adds status, reload/configuration, and OAuth-authentication tools around loaded MCP tools; it serializes refreshes and rejects management-tool name collisions. A tool refresh is made visible only after the runtime successfully builds its replacement graph, so a failed reload leaves the previous graph usable. Running turns retain their graph snapshot.

For OAuth MCP servers, authorization is channel-bound when invoked by a chat, and scheduled jobs or background subagents without an authorization handler fail with guidance to authorize from chat or run `deepagents-talon mcp login <server>`. File token storage is identity-derived from server URL and OAuth settings, uses owner-only directories/files and locked atomic updates, preserves a previous refresh token when a refresh response omits it, and does not persist an environment-configured client secret. OAuth endpoint discovery uses safe HTTPS URL validation and rejects unsafe endpoints or redirects.

## Sandbox and package boundary

Sandboxing is opt-in for agent shell and file tools through `DEEPAGENTS_TALON_SANDBOX`. Talon does not fall back to host execution after sandbox startup failure. MCP tools, web tools, and host-side channel/media processing still execute on the host; this is not a multi-tenant boundary. Run Talon under an OS account and with credentials appropriate to the most privileged enabled integration.

Talon requires Python `>=3.14,<3.15`, declares `deepagents>=0.7.43` and `deepagents-code>=0.2.16,<1.0.0`, and keeps that `deepagents-code` floor in the `openshell`, `media`, and `media-cpu` extras.

## Focused validation

`tests/test_host.py` exercises lifecycle unwind, routing, interruption, delivery, approvals, and channel-bound OAuth callbacks. `tests/unit_tests/test_model_selection.py` covers operator-only persistent selection, unavailable-model fallback, selected-model caching/context budgets, and gateway validation. For channel/media boundaries, run `tests/channels/test_slack.py`, `tests/test_media.py`, and `tests/unit_tests/test_file_sending.py`; for scoped archives and policy updates, run the archive and tool-approval unit tests.
