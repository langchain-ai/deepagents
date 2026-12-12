---
type: channel admission and host routing
title: Talon Channel Admission and Media
description: Talon adapters apply exposure and optional sender pairing before normalizing inbound events and media, while the host creates trusted, chat-bound agent turns. Inbound attachment staging and outbound file delivery have separate containment, size, and lifecycle controls.
tags: [talon, channels, admission-control, sender-pairing, scheduling, media, turn-routing, file-sending, security]
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-8a4e357da1dab3192e01eb13
    resource: repo://libs/talon/deepagents_talon/attachments.py
  - id: openwiki-source-0ad7ce4799b63dc215741642
    resource: repo://libs/talon/deepagents_talon/channels/base.py
  - id: openwiki-source-a8e2e928218febcb386206bf
    resource: repo://libs/talon/deepagents_talon/channels/discord.py
  - id: openwiki-source-553e668943289ec108603518
    resource: repo://libs/talon/deepagents_talon/channels/slack.py
  - id: openwiki-source-8b5bca648d1b15423f889af2
    resource: repo://libs/talon/deepagents_talon/channels/telegram.py
  - id: openwiki-source-3d157a5857f325aceaade7f1
    resource: repo://libs/talon/deepagents_talon/channels/whatsapp.py
  - id: openwiki-source-fd3cc27f279ed4fb8aaca360
    resource: repo://libs/talon/deepagents_talon/file_sending.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-cebe4ea270e21dce4de9b074
    resource: repo://libs/talon/deepagents_talon/interfaces.py
  - id: openwiki-source-ccdb88feadbc25be2fc7b63b
    resource: repo://libs/talon/deepagents_talon/media.py
  - id: openwiki-source-26b7e102f81f5c7bcfdc2424
    resource: repo://libs/talon/deepagents_talon/pairing.py
  - id: openwiki-source-266f810628c26d9ced8dfceb
    resource: repo://libs/talon/tests/channels/test_slack.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
---

Talon channel admission is the boundary between a provider event and a host-managed agent turn. An adapter turns an eligible provider message or reaction into transport-neutral data and dispatches it to `TalonHost`; the host decides what that event can do. In particular, the adapter does **not** select the agent conversation, model, effort, operator authority, or delivery lifecycle.

> **Scope:** admission controls who may invoke a configured agent. It is not tenant isolation or execution containment. `open` exposure permits arbitrary senders to invoke an agent with the host's configured credentials and local access. Sender pairing is an additional admission route—not operator elevation and not a security boundary.

See [Talon integration](/openwiki/integrations/talon.md), [scheduling](/openwiki/concepts/talon-scheduling.md), [security operations](/openwiki/operations/security.md), and the [testing guide](/openwiki/testing/testing-guide.md).

## Contract and ownership

`ChannelAdapter` supplies lifecycle, inbound-handler registration, text/media delivery and editing, typing, and status. Its common inbound values are immutable `ChannelMessage` and `ChannelReaction`, carrying a provider-local conversation ID, sender identity, optional message ID, and metadata. Reactions are optional: the host only registers a reaction callback with adapters that implement `ReactionChannelAdapter`.

`AgentRequest` is a host-to-runtime contract. Along with text and host-selected `conversation_id`, `model`, and `effort`, it can carry request-scoped callbacks for progress, approval, authorization, questions, breakout work, and sending a file. The `FileSendHandler` accepts file bytes, a display name, and an optional caption; it is not an adapter-supplied capability.

```mermaid
sequenceDiagram
    participant Sender
    participant Adapter
    participant Pairing
    participant Host
    participant Runtime
    participant Chat

    Sender->>Adapter: provider message or reaction
    Adapter->>Adapter: normalize and apply exposure policy
    alt rejected message with pairing route
        Adapter->>Pairing: check paired sender
        alt paired
            Adapter->>Adapter: download and normalize inbound media
            Adapter->>Host: ChannelMessage
        else unpaired eligible request
            Pairing->>Chat: offer a pairing code
        end
    else rejected
        Adapter->>Adapter: drop
    else admitted message
        Adapter->>Adapter: download and normalize inbound media
        Adapter->>Host: ChannelMessage
    else admitted reaction
        Adapter->>Host: ChannelReaction
    end
    Host->>Host: derive trusted route and handle pending state
    Host->>Host: replace or start serialized turn
    Host->>Runtime: host-built AgentRequest
    Runtime-->>Host: result or callback
    Host->>Chat: deliver to origin conversation
```

*Adapters apply exposure and the pairing fallback before media preparation; the host owns authority-bearing request fields and delivery.*

## Exposure and normalized input

Shared `ChannelExposure` defaults to `self`, which admits messages marked `from_self` or sent by configured operator IDs. `allowlist` admits configured conversation IDs or message-text glob patterns. `open` admits every message, but configuration requires the explicit `allow-arbitrary-senders` acknowledgement and logs the arbitrary-sender risk.

Discord, Slack, and Telegram apply exposure or pairing before they download inbound attachments; WhatsApp first parses bridge-provided normalized paths, applies exposure, then enforces its inbound size cap before dispatch. This ordering avoids fetching provider media for rejected Discord, Slack, and Telegram events. Discord also ignores its own gateway echoes before exposure checks, requires guild messages to address the bot unless a configured mention-optional channel allows a human message, and creates a public thread only after the message is admitted. Reactions are independently admitted and are merely candidates for a host-side pending approval, not approvals by themselves.

A successful downloaded attachment is normalized into `media_paths`, `media_path`, aligned MIME metadata, and—for voice—`voice_path`. Discord and Slack keep successfully downloaded attachments even when others fail and record `media_error`; Telegram retains a deliverable message with `has_media` false and `media_error` when its download fails. The host later turns an unavailable attachment into a generic notice, rather than exposing the provider/download failure to the model.

Slack's private-file fetch is a further credential boundary: it sends the bot token only to an HTTPS `files.slack.com` URL with no userinfo, refuses redirects, streams under the configured byte cap, and writes the destination privately without following a planted symlink. A rejected URL, oversized or incomplete response, or download error leaves the attachment unavailable rather than dispatching provider bytes outside those bounds.

## Sender pairing lifecycle

Sender pairing is opt-in for Discord, Slack, and Telegram; WhatsApp is deliberately excluded because it runs on the operator's own account. Set `<PREFIX>_PAIRING` to an enabled boolean, where `<PREFIX>` is the provider prefix such as `DEEPAGENTS_TALON_DISCORD`. `open` exposure and pairing cannot be combined because open already admits everyone. `<PREFIX>_PAIRING_REPLY` defaults to enabled and controls whether a newly requesting sender receives the code; silent mode still records the request for an operator to list.

When normal exposure rejects a sender, the pairing fallback admits only a sender recorded as approved for that provider. An unpaired sender can create a request only through a direct-message route: Discord and Telegram offer it for rejected DMs; Slack can open a DM for a rejected sender outside a DM and then offer it there. The request binds the provider, sender ID, and DM conversation, and gets an eight-character, unambiguous-alphabet code. Codes expire after one hour, are single-use, provider-specific, and are not reissued while the same sender has a live request. Requests are capped at 16 per provider and approved senders at 1,024.

Approval persists in the assistant home as `pairing.json`. The store uses an exclusive sidecar lock and atomic replacement for mutations; reads cache file identity but an atomic replacement changes the inode, so a revocation becomes visible to admission. It reads with no-follow semantics, accepts only a bounded regular file and a strict versioned schema, and fails closed on malformed or unreadable state. Thus a pairing-store problem does not broaden access; environment-configured admission continues to be evaluated normally.

A paired sender is admitted in DMs and in chats the bot can see, including for reactions that might match a pending approval. This resembles the reach of an operator for admission only. It does **not** make the sender an operator, grant `/pair` administration, or change tool-approval policy. Environment-listed sender IDs remain environment-controlled and cannot be revoked through pairing; remove them from environment and restart instead.

### Operator administration

The host handles `/pair list`, `/pair approve <code>`, and `/pair revoke <sender-id>` before ordinary model invocation. It accepts those controls only from a sender ID in that channel's configured `exposure.operator_ids`; `from_self` alone is insufficient. Listing and revocation must arrive in a DM with the assistant. Approval may be sent by that operator from any chat, then the host notifies the approved sender in the DM where their request originated. A paired sender, a stranger, and the model cannot administer pairing.

The local CLI exposes the same persisted store:

```text
deepagents-talon pairing list [discord|slack|telegram]
deepagents-talon pairing approve <channel> <code>
deepagents-talon pairing revoke <channel> <sender-id>
deepagents-talon pairing pause-jobs <channel> <sender-id>
```

Use the CLI as a local operational control. Its `revoke` command removes pairing but, because the running host is the cron-store writer, only reports any still-enabled jobs and directs the operator to stop Talon before using `pause-jobs`.

## Revocation and scheduled work

A live host records a `/pair revoke` immediately, marks the provider/sender revoked, cancels the sender's current DM and every non-idle conversation in which they started a turn, and also stops related background work through those conversation cancellations. If cancellation cannot complete within the normal 30-second bound, the operator is told to restart Talon. When its scheduler has a `CronJobStore`, the host disables every job whose origin records that provider and sender, and cancels matching scheduled runs already in progress.

Revocation also closes the scheduler delivery race. Before starting a job, the host rejects an origin whose paired creator remains revoked. A cancellation caused by revocation becomes `ScheduledRunRevokedError`, so the scheduler records the run as failed rather than delivering it. The host checks the origin again for every scheduled-result send attempt, including retries; a result completed before revocation is therefore withheld until the sender is approved again. Approval clears the host's revoked marker, but it does not automatically re-enable jobs paused by revocation.

## Host-built request and turn replacement

On receipt, the host obtains the provider identity from the adapter and combines it with the adapter's provider-local conversation ID to form a conversation root. It serializes work under that root, derives the current agent conversation ID (including a reset suffix when applicable), and preserves the original channel ID as the reply target. Commands and pending approval, authorization, and question handling take precedence over a normal turn.

Before invoking the runtime, the host builds metadata from normalized message context and host route context, with host route fields applied last. It separately supplies the host-derived conversation ID, selected model, effort, delivery callbacks, and operator flag. Consequently, adapter metadata is contextual input, not a way to restate authority-bearing request fields.

A newer ordinary input replaces a running turn for the same agent conversation. The host increments its generation, cancels the task, and allows cancellation plus runtime interruption recovery a shared 30-second budget. A timeout blocks further work for that conversation; a recovery exception permits the replacement but marks it degraded. Delivery and progress callbacks check generation and current conversation identity so a superseded turn cannot post into the chat.

## Inbound attachments are not outbound uploads

Inbound paths originate with an adapter or WhatsApp bridge and must be treated as untrusted. For document input, Talon adds a JSON-escaped path notice that explicitly tells the model that the attachment and its path are data rather than instructions; it does not inline document bytes in the prompt. When a remote runtime needs documents, its staging step revalidates containment under an inbound media root after resolution, opens without following symlinks, requires a bounded regular file, and enforces the configured size cap before uploading bytes to the sandbox. Eligible images can become base64 model-content blocks only when image MIME handling succeeds and the local file is no larger than 5 MiB.

Outbound provider media is a separate boundary: adapters validate a `ChannelMedia` path against their configured outbound root, require a regular contained file, require its recognized type to match the requested category, and enforce `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` (1 GiB by default). Do not weaken this because inbound media was already downloaded: inbound-root acceptance does not authorize an outbound upload.

## Per-turn `send_file`

The `send_file` tool reads through the active agent backend, so it works for either local workspaces or remote sandboxes. It is unavailable to subagents and to requests with no chat-bound handler; it reads at most the configured tool limit and returns a generic failure message rather than provider transport detail.

For an attended channel turn, the host binds a file handler to the exact origin channel and conversation and refuses delivery after that turn no longer reaches its chat. The handler stages supplied bytes in a fresh private directory below the outbound staging root, sanitizes the recipient-facing file name, writes using exclusive no-follow creation with mode `0600`, selects a channel media category from the staged name, retries the adapter upload, and removes the staging directory whether upload succeeds or fails. This is intentionally different from an adapter's path-based outbound upload validation: the host has already materialized bounded bytes in its own private staging location before calling `send_media`.

## Change and test guidance

- Preserve exposure-or-pairing admission before attachment download. A new pairing-capable adapter must keep pairing an admission decision, not an authorization capability.
- Do not make paired senders operators. Keep `/pair` checks against configured operator IDs and outside model execution; preserve the DM restriction for listing and revocation.
- Preserve store hardening, fail-closed admission, provider-scoped code matching, and atomic mutation/cache invalidation if changing persistence.
- When changing revocation, cover ordinary turns, background work, disabled jobs, in-progress scheduled runs, and completed results delayed until delivery.
- Treat `ChannelMessage.metadata` as untrusted context. Keep provider qualification, conversation IDs, selected model/effort, callback binding, and delivery decisions in `TalonHost`.
- Keep inbound document staging and outbound uploads separate: each needs its own root containment, regular-file, and byte-limit checks.
- Focused coverage includes `libs/talon/tests/unit_tests/test_pairing.py` for store invariants, adapter fallback, operator-only controls, revocation, scheduling, and CLI behavior; `libs/talon/tests/test_host.py` for lifecycle and turn replacement; `libs/talon/tests/unit_tests/test_discord_attachments.py` for partial attachment failures; `libs/talon/tests/channels/test_slack.py` for admission, thread routing, and private Slack-file download safeguards; `libs/talon/tests/channels/test_base.py` for exposure and outbound validation; `libs/talon/tests/unit_tests/test_attachments.py` for sandbox document staging; `libs/talon/tests/unit_tests/test_file_sending.py` for scoped delivery and staging; and `libs/talon/tests/unit_tests/test_files.py` for shared bounded-read and private-write primitives.
