---
type: runtime integration
title: Talon Runtime Integration
description: Experimental Talon hosts Deep Agents runtimes behind local channel and scheduling adapters. This page documents host ownership and the Slack Socket Mode boundary, including admission, media, history, and failure behavior.
tags: [talon, runtime, host, slack, channels, history, scheduling, security]
verified:
  - by: openwiki/0.4.2
    at: 2026-11-29T08:04:04.517Z
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-0ad7ce4799b63dc215741642
    resource: repo://libs/talon/deepagents_talon/channels/base.py
  - id: openwiki-source-553e668943289ec108603518
    resource: repo://libs/talon/deepagents_talon/channels/slack.py
  - id: openwiki-source-2e73fb99e1d9ba2b68646e83
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp_bridge/bridge.js
  - id: openwiki-source-effb906ade4efbc4dcee12c9
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp_bridge/package-lock.json
  - id: openwiki-source-d4d7551c16a10652b8470897
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp_bridge/package.json
  - id: openwiki-source-3d157a5857f325aceaade7f1
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp.py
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
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-686a5e2ba1fe4ce0f98b9bf2
    resource: repo://libs/talon/pyproject.toml
  - id: openwiki-source-266f810628c26d9ced8dfceb
    resource: repo://libs/talon/tests/channels/test_slack.py
  - id: openwiki-source-e0db085f967450f48196d999
    resource: repo://libs/talon/tests/test_media.py
  - id: openwiki-source-68bbcf211edb7fd6a363bdf7
    resource: repo://libs/talon/tests/unit_tests/test_archive.py
  - id: openwiki-source-412987bb51db9ba8f655d511
    resource: repo://libs/talon/tests/unit_tests/test_file_sending.py
  - id: openwiki-source-882b145e301dbdb106dc8adc
    resource: repo://libs/talon/tests/unit_tests/test_history_profiles.py
  - id: openwiki-source-966f1489233b6fc6ee5f2e4c
    resource: repo://libs/talon/uv.lock
generated: { by: "openwiki/0.4.2", at: "2026-11-29T08:04:04.517Z" }
---

# Talon Runtime Integration

Talon is an experimental local host for long-running Deep Agents channels and schedules. Channel adapters normalize provider events; `TalonHost` owns routing, callback lifetime, reply delivery, and shutdown; `DeepAgentRuntime` owns graph construction and checkpointed execution. Adapters do not invoke the runtime directly.

See [Architecture overview](../architecture/overview.md), [Talon channel admission](../concepts/talon-channel-admission.md), [Talon history storage](../concepts/talon-history-storage.md), [Talon scheduling](../concepts/talon-scheduling.md), [MCP integration](mcp.md), [Security](../operations/security.md), and the [Testing guide](../testing/testing-guide.md).

> **Experimental local host, not containment.** `deepagents-talon` is Alpha software intended for a single operator, not a production multi-tenant or enterprise security boundary. Channel access, including paired senders and open exposure, can trigger an agent using the operator's credentials, MCP tools, and local resources. Admission and approval are useful controls, but incoming messages, thread history, attachment metadata and bytes, tool output, and cross-session replies are untrusted data.

## Ownership and lifecycle

The `deepagents-talon` CLI composes the runtime, optional channels, and scheduler. Slack is selected with `--slack` or `DEEPAGENTS_TALON_SLACK_ENABLED`; configuration is constructed before the adapter is attached. The host registers each adapter's inbound message—and, for reaction-capable adapters, reaction—callback before starting it.

```mermaid
flowchart TD
    CLI["deepagents-talon CLI"] --> Runtime["DeepAgentRuntime"]
    CLI --> Host["TalonHost"]
    CLI --> Slack["SlackChannel"]
    CLI --> Scheduler["Cron scheduler"]
    Slack --> Host
    Scheduler --> Host
    Host --> Request["AgentRequest"]
    Request --> Runtime
    Runtime --> Graph["Deep Agents graph"]
    Graph --> Result["AgentResult"]
    Result --> Host
    Host --> Slack
```

*The host is the only bridge between transport/scheduling events and runtime invocations, and the only owner of provider delivery.*

`TalonHost.start()` ensures the assistant home, starts the runtime, binds and starts channels, then starts the scheduler. It tracks a channel before calling its `start`, so a partially started adapter is still stopped; a start failure unwinds scheduler, channels, and runtime in reverse order. On shutdown, the host cancels the background dispatcher and active work, stops channels in reverse order, then scheduler and runtime. A stop failure is logged and does not stop remaining cleanup.

The host serializes turns at a provider-qualified conversation root and separately locks history scope. It handles commands, pending approvals, OAuth callbacks, and pending questions before replacing an active agent turn. `AgentRequest` carries host-supplied metadata and optional interaction handlers, while `AgentResult` carries acknowledged background IDs so the host can requeue results if it cannot deliver the reply.

The runtime starts by resolving subagents, snapshotting tool approvals, and compiling its graph. Before a turn it refreshes supplied tools and, under its tools lock, rebuilds only when the approval snapshot changed; replacement is published only after a successful build. A turn holds its graph and policy in context variables, so a failed reload retains the previous graph and an in-flight turn cannot gain or lose capabilities.

## Slack Socket Mode adapter

### Enablement and configuration

Slack requires both `DEEPAGENTS_TALON_SLACK_BOT_TOKEN` (`xoxb-`, used for Web API calls and inbound file downloads) and `DEEPAGENTS_TALON_SLACK_APP_TOKEN` (`xapp-`, used for Socket Mode). The adapter reads these variables and fails configuration if either is absent; dataclass token fields are omitted from its representation. It creates a private inbound directory by default at the assistant inbound-media directory's `slack` child, uses the host's outbound-media root, applies the global `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` cap, and defaults connection/download timeout to 35 seconds.

Inbound admission uses the shared `DEEPAGENTS_TALON_SLACK_EXPOSURE` policy. `self` is the default and requires `DEEPAGENTS_TALON_SLACK_OPERATOR_ID`; `allowlist` admits configured channel IDs or matching text patterns, while `DEEPAGENTS_TALON_SLACK_ALLOWLIST_USERS` additionally admits those users' DMs. `open` requires `DEEPAGENTS_TALON_SLACK_OPEN_ACK=allow-arbitrary-senders`. Sender pairing, when configured, is an additional DM admission route and can offer a code to rejected senders. These modes determine who may cause a turn; they do not make arbitrary Slack text trusted.

`DEEPAGENTS_TALON_SLACK_INCLUDE_OTHER_THREAD_PARTICIPANTS` is a strict `0`/`1` opt-in. By default, retrieved thread context contains only configured operators and DM-allowlisted users; enabling it permits other participants' prior text to influence the turn. `DEEPAGENTS_TALON_SLACK_MENTION_ALLOWLIST_USERS` separately controls outbound mentions: unset permits valid user mentions, an empty value permits none, and an explicit list permits only those IDs.

### Inbound control flow

The SDK gateway calls `auth_test`, creates `SocketModeClient`, and reports connection state. Every Socket Mode envelope is acknowledged before event processing, avoiding Slack's three-second redelivery deadline; the gateway keeps a bounded event-ID cache to suppress redeliveries. Slack SDK reconnects itself, so a close updates status to `reconnecting` rather than terminating the adapter.

Only direct-message `message` events and channel `app_mention` events are converted. Bot-originated events, edits and other unsupported subtypes, and ordinary channel `message` events are dropped, preventing reply loops and double handling of a mention. A DM uses its channel ID as the conversation; a channel conversation is `channel_id:thread_root_timestamp`, so every thread has independent runtime state and replies remain in that thread. The bot mention is removed and Slack link/entity encoding is decoded before dispatch.

For an admitted channel-thread message, the adapter fetches bounded preceding replies, excludes OAuth callback URLs, and stores the filtered text in `slack_thread_context`. Retrieval failures yield a conservative unavailable-context notice rather than failing the incoming turn. Other-bot context is escaped and marked as external input. Reactions are accepted only from an operator, an allowlisted user, or an admitted paired sender; the adapter remembers a bounded mapping of its posted timestamps to threads so approval reactions route to the right conversation.

Slack slash commands are translated to their typed Talon equivalents and dispatched through the same host callback. Their `response_url` must be HTTPS on `slack.com` or a subdomain. Authorization is checked before command existence or location, rejection is ephemeral, and ordinary commands are DM-only; an operator's `/pair approve` is the explicit exception. A task-local response sink routes the command's reply to that response URL and sends a visible fallback `Done.` or a generic failure message when the host did not reply.

### Media boundary

For inbound files the adapter accepts provider metadata only after admission. It rejects an over-cap declared size before download; otherwise it sends the bot bearer token only to an exact HTTPS `files.slack.com` URL, refuses redirects, checks both declared and streamed size, writes through `O_NOFOLLOW` with mode `0600`, and removes a partial file on any failure. Downloaded paths and MIME types are normalized into channel metadata. A failure becomes media-error metadata while the text turn continues.

The host treats these local paths as untrusted attachments. It retains text, provides JSON-escaped path notices for documents and binary media, and inlines a base64 image block only for readable image-classified files at most 5 MiB. A sandbox-aware runtime may stage documents into the remote workspace but that changes the path, not the trust level.

Outbound Slack text is converted to conservative `mrkdwn`, split at 4,000 characters, and escapes Slack control syntax. Valid user mentions are restored only under the configured mention policy; tool-approval prompts force an empty allowlist. `send_media` first requires a regular, correctly classified file below the configured cap and beneath the configured outbound root. The gateway obtains Slack's external upload URL, refuses a non-`files.slack.com` target, streams the file rather than reading it into the event loop, then completes the upload with the destination channel, optional thread root, and caption.

## Runtime, delivery, and history

Model selection is scoped to an invocation: the runtime resolves an optional selected model, falls back to the default when it is unavailable, and its summarization middleware uses a cached summarizer sized for the selected model while subagents retain the startup summarizer.

`send_file` is assembled into the main runtime over the agent filesystem backend, reads within the configured byte limit, binds only to the current request's host-supplied file handler, and refuses subagent or handlerless invocations. The host delivers a `send_file` upload through the originating channel only while the turn remains eligible to reach that chat; it stages bytes in a per-send private directory, writes a no-follow private file, uploads through `send_media` with retry, and removes the staging directory on success or failure. Talon sanitizes recipient-facing `send_file` names by neutralizing separators and control or format characters, rejecting dot-only names, and limiting UTF-8 length while retaining a usable extension; channel failure details are not exposed to the model.

`MCPToolProvider` adds status, reload/configuration, and OAuth authentication tools around loaded MCP tools, serializes refreshes, and refuses management-tool name collisions; the runtime publishes refreshed tools only after it successfully builds their replacement graph.

When the runtime has a `ConversationSaver`, the host supplies a trusted `(history_channel, history_chat)` scope for each request. Slack channel threads share the parent Slack channel as `history_chat`, while the host's conversation root still separates active thread state. The runtime sets that scope only for the invocation; scheduled turns retain scope for lookup but do not archive or delete conversations. Archive search, reading, listing, and deletion are scoped to that channel/chat, not to arbitrary session IDs. A host-confirmed delivered reply is recorded only after delivery succeeds.

Archive behavior retains historical message revisions without duplicating unchanged checkpoints, paginates long transcripts in bounded chunks, and keeps channel/chat scopes separate across resets. Clearing history removes scoped checkpoints, pending writes, and archive data while retaining other scopes; a failed archive deletion leaves its registration available for retry. Vector-history configuration validates trusted adapters and safe remote endpoints, treats a vector-space fingerprint change as requiring explicit `DEEPAGENTS_TALON_HISTORY_REINDEX=1`, preserves transcripts across reindexing, and does not publish a mixed or partially rebuilt vector space.

## Operational compatibility

The published project metadata declares `deepagents-talon` version `0.1.2`, Python `>=3.14,<3.15`, and the `deepagents-talon` console script. Its declared runtime dependencies include `slack-sdk>=3.48.0`, `aiohttp>=3.14.5`, `deepagents>=0.7.42`, and `deepagents-code>=0.2.15,<1.0.0`; the `openshell`, `media`, and `media-cpu` extras retain the same `deepagents-code` floor. The repository's `uv.lock` resolves this checkout as editable and records a development resolution, not published package metadata.

Sandboxing is opt-in and applies to shell/file execution, not to MCP tools, web tools, or channel transport and media processing in the host process. Run Talon under an OS account and with credentials appropriate to the most privileged enabled integration; keep state and MCP configuration out of agent-editable workspaces. Do not rely on Slack exposure, pairing, or approval prompts to contain prompt injection or tenant access.

## Focused validation

`tests/channels/test_slack.py` is the focused adapter suite. It covers required and redacted configuration; exposure and DM allowlisting; DM/thread conversation identity; event-loop prevention; response URL validation and command routing; outbound text splitting, `mrkdwn`, mention restrictions, thread replies, and media captions; reaction routing; Socket Mode-independent gateway injection; thread-context filtering; secure inbound downloads; capped, no-follow cleanup; and external streamed upload host validation.

`tests/unit_tests/test_archive.py` covers scope isolation, resets, compaction, bounded pagination, retrieval-tool scope enforcement, archive deletion/retry, concurrent channel isolation, revision retention, filtered reading, and scan limits. `tests/unit_tests/test_history_profiles.py` covers embedding-profile validation, endpoint safety, fingerprint/reindex rules, bounded embedding inputs, concurrency and timeout cleanup, native async stores, and provider-client closure.

Focused file-delivery tests cover backend reads, turn-scoped handler binding, subagent refusal, size and error handling, display-name safety, private staging, media classification, and staging cleanup after success and upload failure.

The WhatsApp Python adapter uses an authenticated HTTP loopback bridge: it validates loopback URLs, supplies a bearer token, can launch and health-check the Node process, while the bridge rejects unauthenticated calls and rejects send operations until its WhatsApp client is connected. The packaged WhatsApp bridge requires Node `>=22.12.0`, locks `whatsapp-web.js` and `qrcode-terminal` dependencies, and ships the bridge sources plus its manifest and lockfile as wheel artifacts; bridge media sends accept only paths contained by the bridge media directory.
