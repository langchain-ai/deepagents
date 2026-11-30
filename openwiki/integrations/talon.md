---
type: runtime integration
title: Talon Runtime Integration
description: Operator guide for the experimental Deep Agents Talon host, its CLI composition, assistant-home state, channel admission, approvals, persistence, and sandbox boundaries.
tags: [talon, runtime, channels, scheduling, persistence, approvals, security]
verified:
  - by: openwiki/0.4.2
    at: 2026-11-30T08:04:23.793Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-553e668943289ec108603518
    resource: repo://libs/talon/deepagents_talon/channels/slack.py
  - id: openwiki-source-2e73fb99e1d9ba2b68646e83
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp_bridge/bridge.js
  - id: openwiki-source-3d157a5857f325aceaade7f1
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-88cbc494aafea029472ecfab
    resource: repo://libs/talon/deepagents_talon/data_lifecycle.py
  - id: openwiki-source-fd3cc27f279ed4fb8aaca360
    resource: repo://libs/talon/deepagents_talon/file_sending.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-cebe4ea270e21dce4de9b074
    resource: repo://libs/talon/deepagents_talon/interfaces.py
  - id: openwiki-source-82cac27adeecff8a900a40fa
    resource: repo://libs/talon/deepagents_talon/mcp.py
  - id: openwiki-source-ccdb88feadbc25be2fc7b63b
    resource: repo://libs/talon/deepagents_talon/media.py
  - id: openwiki-source-f04ce33d1db21a61b1e6e8b3
    resource: repo://libs/talon/deepagents_talon/model_selection.py
  - id: openwiki-source-26b7e102f81f5c7bcfdc2424
    resource: repo://libs/talon/deepagents_talon/pairing.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-267468fe937003d4716fe6c2
    resource: repo://libs/talon/deepagents_talon/tool_approvals.py
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-fdd0c2c3830b8e9a88502a57
    resource: repo://libs/talon/README.md
  - id: openwiki-source-266f810628c26d9ced8dfceb
    resource: repo://libs/talon/tests/channels/test_slack.py
  - id: openwiki-source-e0db085f967450f48196d999
    resource: repo://libs/talon/tests/test_media.py
  - id: openwiki-source-68bbcf211edb7fd6a363bdf7
    resource: repo://libs/talon/tests/unit_tests/test_archive.py
  - id: openwiki-source-412987bb51db9ba8f655d511
    resource: repo://libs/talon/tests/unit_tests/test_file_sending.py
  - id: openwiki-source-966f1489233b6fc6ee5f2e4c
    resource: repo://libs/talon/uv.lock
generated: { by: "openwiki/0.4.2", at: "2026-11-30T08:04:23.793Z" }
---

# Talon Runtime Integration

Talon is an **experimental, alpha-status** local host for long-running Deep Agents. It runs the agent runtime, enabled channel adapters, and (when channels are present) the persistent cron scheduler in one event loop. It is intended for a single operator, not for production multi-tenant or enterprise deployment. A sender admitted to a channel can cause an agent to use the operator's model credentials, local resources, and enabled MCP tools.

See [Architecture overview](../architecture/overview.md), [Talon channel admission](../concepts/talon-channel-admission.md), [Talon history storage](../concepts/talon-history-storage.md), [Talon scheduling](../concepts/talon-scheduling.md), and [Security](../operations/security.md).

## Start and compose the host

Run commands from `libs/talon`, or add `--directory libs/talon` from the repository root:

```bash
cd libs/talon
uv sync --group test
AGENT_ASSISTANT_ID=local AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon --once
```

`deepagents-talon` accepts `--whatsapp`, `--telegram`, `--discord`, and `--slack`; each adapter may instead be enabled with its corresponding `DEEPAGENTS_TALON_<CHANNEL>_ENABLED` truthy setting. Without `AGENT_MODEL` or `DEEPAGENTS_TALON_MODEL`, the CLI deliberately starts the echo runtime, which is useful for testing host lifecycle and channel wiring without provider credentials. The CLI also provides `mcp config`, `mcp login <server>`, and `pairing list|approve|revoke|pause-jobs` administration commands.

The CLI creates `TalonConfig`, ensures the assistant home, cleans retained sensitive state, builds selected channels, then chooses the echo runtime or opens the configured sandbox, checkpoint backend, and history archive before constructing `DeepAgentRuntime`. A scheduler is attached only when at least one channel is configured. Treat startup failure as significant: a sandbox startup error exits rather than silently changing to host execution.

```mermaid
flowchart TD
    CLI["deepagents-talon CLI"] --> Config["TalonConfig and assistant home"]
    CLI --> Runtime["DeepAgentRuntime or echo runtime"]
    CLI --> Channels["WhatsApp Telegram Discord Slack"]
    CLI --> Scheduler["Cron scheduler when channels exist"]
    Channels --> Host["TalonHost"]
    Scheduler --> Host
    Host --> Request["AgentRequest"]
    Request --> Runtime
    Runtime --> Graph["Deep Agents graph"]
    Graph --> Result["AgentResult"]
    Result --> Host
    Host --> Channels
```

*The host is the boundary between provider or scheduled events and runtime invocations, and it owns provider delivery.*

`TalonHost.start()` initializes the home and runtime, binds callbacks and starts each channel, then starts the scheduler. A channel is recorded before its `start()` call, so partial startup is unwound in reverse order. Shutdown cancels the background dispatcher and active work, stops channels in reverse order, then scheduler and runtime; a stop error is logged without preventing remaining cleanup. `AgentRequest` carries host-owned metadata and optional channel interaction handlers; `AgentResult` identifies acknowledged background results so the host can requeue them if reply delivery cannot occur.

## Assistant home and distinct state domains

The assistant ID is validated and namespaces the default home, `~/.deepagents/<assistant_id>/`; set `DEEPAGENTS_TALON_HOME` to move the parent directory. Talon creates the home and key children with restrictive permissions and materializes missing default manifests and skills without overwriting existing files. Keep the home and MCP configuration outside the agent-editable workspace. The default workspace for local shell/file tools is the current working directory; set `DEEPAGENTS_TALON_WORKSPACE` to select another location.

Do not conflate these independent state domains:

| Domain | Owner and location | Operational meaning |
| --- | --- | --- |
| **Persistent checkpoints** | LangGraph checkpointer; default `checkpoints.sqlite` in the assistant home, selected independently by `DEEPAGENTS_TALON_CHECKPOINT_URI` | Active graph/thread recovery. Changing the URI does not migrate checkpoints. |
| **Conversation archives** | `ConversationSaver`; default SQLite archive or `DEEPAGENTS_TALON_HISTORY_URI` | Searchable transcript history scoped to the trusted channel and chat. Archives survive context compaction and are not the same thing as checkpoint storage. |
| **Pairing and approval state** | `pairing.json` and `tools.json` in the assistant home | Sender admission and human-prompt policy. Neither grants tenant isolation nor replaces filesystem controls. |
| **Other operational state** | `cron/jobs.json`, channel sessions, manifests, media directories, model/effort selections | Schedules, channel credentials, downloaded media, and assistant configuration have their own lifecycle. |

Default checkpoints use SQLite. `DEEPAGENTS_TALON_CHECKPOINT_URI` can select SQLite, PostgreSQL, MongoDB, or a trusted operator-installed `deepagents_talon.checkpoint_backends` entry point. `DEEPAGENTS_TALON_HISTORY_URI` independently selects the archive store; history plugins use the `deepagents_talon.history_backends` entry-point group. Use separate remote checkpoint databases for separate assistants: remote thread IDs are not automatically assistant-namespaced. History archives are assistant-namespaced and require one writer per assistant.

At process startup, Talon prunes completed cron records after `DEEPAGENTS_TALON_CRON_RETENTION_DAYS` (default 30) and inbound media after `DEEPAGENTS_TALON_INBOUND_MEDIA_RETENTION_HOURS` (default 24). These retention jobs do not erase checkpoints, archives, pairing records, approval policy, manifests, or channel sessions.

## Tool approvals: default policy and safe operation

On home initialization Talon creates `tools.json` only when it is missing; existing policy is preserved. It is a flat exact-tool-name map—`true` requests a channel approval and `false` suppresses that prompt, rather than granting authorization or making a tool available.

```json
{
  "update_tool_approvals": true,
  "delete_conversations": true,
  "update_mcp_server": true,
  "start_async_task": true,
  "send_message": true
}
```

Unlisted tools default to no prompt. In particular, `send_message` gates progress updates, not final replies or host-generated messages. Local Claude, Codex, and dcode session send tools also prompt by default. `tools.json` is intentionally distinct from `pairing.json`: approval policy controls selected tool interrupts for an invocation; pairing determines whether a sender reaches the agent at all.

Use `get_tool_approvals` before an update. It reports the persisted `tools` and `persisted_revision` separately from the turn's `active_tools` and `active_revision`. Call `update_tool_approvals` with the persisted revision. Updates are atomic compare-and-swap merges: conflicts reject the full update, unrelated entries remain, and a successful save applies only to the next invocation. An unreadable or invalid policy fails closed on the next invocation; repair the file as operator rather than replacing it blindly.

Only a trusted channel operator may edit policy. The pre-edit policy governs an edit, so turning off approval for `update_tool_approvals` cannot bypass that edit's approval. Scheduled runs, detached workers, background follow-ups, and untrusted request metadata cannot provide interactive authorization. This is a convenience HITL mechanism, **not** a security boundary: a shell running under the same UID can edit the file directly.

## Channels, admission, and pairing

Talon includes WhatsApp, Telegram, Discord, and Slack adapters. Configure each adapter's token/bridge settings and an exposure policy before enabling it. `self` is the normal default; `allowlist` limits configured users/chats; `open` requires the explicit `*_OPEN_ACK=allow-arbitrary-senders` acknowledgement. Channel text, thread history, attachment metadata and bytes, voice transcripts, tool results, and cross-session results remain untrusted even after admission.

- **WhatsApp** uses an authenticated loopback Node bridge and QR login. It is not sender-pairing capable because it runs on the operator's own account. Its bridge has a 64 MiB media ceiling even though the global media cap defaults to 1 GiB.
- **Telegram** uses Bot API long polling. Allowlisted users admit private DMs; allowlisted chats admit configured channel posts.
- **Discord** uses the real-time Gateway. Guild messages normally need a bot mention and are routed to a thread; DMs are a conversation. Native slash-command registration is optional.
- **Slack** uses Socket Mode, so it needs no public HTTP endpoint. It requires bot (`xoxb-`) and app (`xapp-`) tokens. It accepts DMs and `app_mention` events, keeps each channel thread as an active conversation, and shares its channel-thread archive at the parent channel scope. Socket envelopes are acknowledged before dispatch and repeated event IDs are suppressed.

Sender pairing is off by default and applies only to Discord, Telegram, and Slack. With pairing enabled under `self` or `allowlist` exposure, an unknown qualifying sender receives a short-lived, channel-bound code in a DM. An operator approves it through `/pair approve <code>` on an accepted operator surface or `deepagents-talon pairing approve <channel> <code>`. Pairing records live in `pairing.json`; failures to read them fail closed for paired senders, while environment-configured senders remain authoritative. A paired sender can trigger the agent wherever that channel permits, but never becomes an operator able to pair others or change approvals. Pair only people who should have effective access to the operator's agent and credentials.

For Slack, configure `DEEPAGENTS_TALON_SLACK_BOT_TOKEN`, `DEEPAGENTS_TALON_SLACK_APP_TOKEN`, and the appropriate operator/exposure settings, then run:

```bash
DEEPAGENTS_TALON_SLACK_ENABLED=true \
DEEPAGENTS_TALON_SLACK_BOT_TOKEN=xoxb-... \
DEEPAGENTS_TALON_SLACK_APP_TOKEN=xapp-... \
DEEPAGENTS_TALON_SLACK_OPERATOR_ID=U0123456789 \
AGENT_ASSISTANT_ID=slack-local \
uv run --directory libs/talon deepagents-talon --slack
```

Slack thread context is bounded and, by default, filters to configured trusted senders; set `DEEPAGENTS_TALON_SLACK_INCLUDE_OTHER_THREAD_PARTICIPANTS=1` only when every included participant is trusted. Inbound Slack downloads send the bearer token only to exact HTTPS `files.slack.com` URLs, reject redirects, enforce size limits, and use private no-follow files. Outbound messages are conservatively formatted and split at 4,000 characters; outbound media must remain beneath the configured outbound root.

## Runtime, delivery, and persistence behavior

A new message in an active conversation cancels its turn, writes an interruption marker after the last committed graph checkpoint, then continues on the same thread. No fabricated partial output is delivered. `/stop` and `/new` also recover interrupted state. If cancellation does not finish within 30 seconds, Talon leaves the prior run isolated and refuses to start the replacement until recovery.

Runtime history scope comes from trusted host metadata. Scheduled turns can look up their scope but do not archive or delete conversations. Archive operations remain isolated to their channel/chat scope. `/new` starts fresh active context but preserves searchable history; `/reset-all-history` removes that chat's archives and checkpoints, not cron jobs, memory files, downloaded media, traces, or backups.

`send_file` is available only to the main runtime on a request with the originating host's file handler. It reads within the byte limit, refuses subagent or handlerless use, sanitizes the recipient-visible name, and lets the host stage a private no-follow copy before channel upload. The staged directory is removed on success or failure. Host media preparation preserves user text and treats attachment paths as untrusted; only readable image-classified files at most 5 MiB receive base64 image blocks.

MCP tools are loaded from `~/.deepagents/.mcp.json` unless `DEEPAGENTS_TALON_MCP_CONFIG` overrides it. Keep that file outside the workspace. The MCP provider supplies status, reload/configuration, and OAuth helpers around loaded tools, serializes refresh, and only publishes a rebuilt tool graph after successful construction. Model selection is per invocation: a selected model falls back to the default if unavailable, while the selected model gets its appropriately sized cached summarizer.

## Sandbox limits and operational compatibility

By default, shell and file tools execute on the host. Set `DEEPAGENTS_TALON_SANDBOX` to use a `deepagents-code` sandbox provider; `langsmith` works without an additional provider extra, while other providers may require their matching extra. Talon creates a sandbox at startup and deletes it at shutdown unless `DEEPAGENTS_TALON_SANDBOX_ID` attaches an existing one; startup failure does not fall back to host execution.

> **Sandbox boundary warning:** sandboxing covers agent shell/file execution only. It does **not** contain MCP tools, web tools, or host-side channel handling and media processing. It is not a multi-tenant boundary. Run Talon under an OS account and with credentials suitable for the most privileged enabled integration.

Talon requires Python `>=3.14,<3.15` and publishes `deepagents>=0.7.42` plus `deepagents-code>=0.2.15,<1.0.0`. The `openshell`, `media`, and `media-cpu` extras retain that `deepagents-code` compatibility floor. Enable `DEEPAGENTS_TALON_AGENT_ACTIVITY_LOGGING=true` only where local logs are appropriately protected: activity events redact and truncate tool values, but can still contain sensitive application data.

## Focused validation

Use the package's focused tests when changing an integration boundary: `tests/channels/test_slack.py` covers configuration, admission, conversion, routing, formatting, reactions, commands, secure download, streaming upload, and thread context. `tests/unit_tests/test_pairing.py` and `test_pairing_slack.py` cover pairing persistence and Slack surfaces. `test_tool_approvals.py`, `test_tool_approval_batch.py`, and `test_tool_approval_authorization.py` cover defaults, CAS, and operator authorization. Archive/history-profile tests cover scoped retention, reset, vector-profile validation, and reindex safety; file-sending tests cover scoped handler binding, filename safety, staging, and cleanup.
