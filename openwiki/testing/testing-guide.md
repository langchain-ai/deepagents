---
type: testing guide
title: Testing Guide
description: Package-owned focused test routes for dcode, Talon, and release automation. Use this guide to distinguish product-boundary regression tests from CI balancing and release-evidence policy tests.
tags: [testing, dcode, talon, release-automation, regression-tests, ci]
verified:
  - by: openwiki/0.4.2
    at: 2026-11-30T08:04:23.793Z
sources:
  - id: openwiki-source-a5116e7a92fd114b50b38c00
    resource: repo://.github/scripts/release/release_pr_test_evidence.py
  - id: openwiki-source-79c2270e5e8602cce058b8ee
    resource: repo://.github/scripts/tests/release/test_release_pr_test_evidence.py
  - id: openwiki-source-39d54136e46ddcf03c3b97f8
    resource: repo://.github/workflows/refresh_shard_weights.yml
  - id: openwiki-source-006b62af9993da1b48c11de8
    resource: repo://libs/code/Makefile
  - id: openwiki-source-e414fe29f1096412fb230036
    resource: repo://libs/code/scripts/update_shard_weights.py
  - id: openwiki-source-ab97e56cec03fa0232d357a1
    resource: repo://libs/code/tests/unit_tests/_sharding.py
  - id: openwiki-source-506bc86bf648cf0f5371e3c4
    resource: repo://libs/code/tests/unit_tests/test_sharding.py
  - id: openwiki-source-0ad7ce4799b63dc215741642
    resource: repo://libs/talon/deepagents_talon/channels/base.py
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-fd3cc27f279ed4fb8aaca360
    resource: repo://libs/talon/deepagents_talon/file_sending.py
  - id: openwiki-source-267468fe937003d4716fe6c2
    resource: repo://libs/talon/deepagents_talon/tool_approvals.py
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-266f810628c26d9ced8dfceb
    resource: repo://libs/talon/tests/channels/test_slack.py
  - id: openwiki-source-c26c53a83cb32401584c1b77
    resource: repo://libs/talon/tests/channels/test_telegram.py
  - id: openwiki-source-5579730ec125bd0d3b15931a
    resource: repo://libs/talon/tests/channels/test_whatsapp.py
  - id: openwiki-source-8ff0443530eb892bd6b121d5
    resource: repo://libs/talon/tests/test_config.py
  - id: openwiki-source-a69daa62c9a3eb9a49f09bf9
    resource: repo://libs/talon/tests/test_host.py
  - id: openwiki-source-9b2c01939550b673ef6b4bed
    resource: repo://libs/talon/tests/test_mcp.py
  - id: openwiki-source-e0db085f967450f48196d999
    resource: repo://libs/talon/tests/test_media.py
  - id: openwiki-source-4d6726e17c8a0c78539a7d33
    resource: repo://libs/talon/tests/test_runtime.py
  - id: openwiki-source-68bbcf211edb7fd6a363bdf7
    resource: repo://libs/talon/tests/unit_tests/test_archive.py
  - id: openwiki-source-54e71837eba2502331d41e03
    resource: repo://libs/talon/tests/unit_tests/test_discord_attachments.py
  - id: openwiki-source-412987bb51db9ba8f655d511
    resource: repo://libs/talon/tests/unit_tests/test_file_sending.py
  - id: openwiki-source-882b145e301dbdb106dc8adc
    resource: repo://libs/talon/tests/unit_tests/test_history_profiles.py
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
  - id: openwiki-source-8614e79d8a8371505c879e50
    resource: repo://libs/talon/tests/unit_tests/test_pairing.py
generated: { by: "openwiki/0.4.2", at: "2026-11-30T08:04:23.793Z" }
---

# Testing Guide

Choose the narrowest package-owned route that reaches the changed observable boundary. Product tests prove behavior delivered to an agent, channel, archive, or user. The dcode sharding and release-script tests instead prove CI scheduling and release safety policy; they do not execute the product behavior that their automation selects or permits.

## Focused routes

| Change boundary | Run from | Focused route | Test kind and outcome |
| --- | --- | --- | --- |
| dcode unit behavior | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_sharding.py` | Planner policy: deterministic ownership, exactly-once execution, large-file hash splitting, and stale-weight fallback. |
| dcode integration behavior | `libs/code` | `make integration_test TEST_FILE=tests/integration_tests/<file>.py` | Product/integration behavior; the integration target has its own 30-second timeout route. |
| dcode shard timing data | `libs/code` | `make shard-weights` | Operations data refresh, not a product test. Records unit-suite durations and rewrites `tests/unit_tests/shard_weights.json`. |
| release evidence or release-please workflow assertions | repository root | `python -m pytest .github/scripts/tests/release/test_release_pr_test_evidence.py .github/scripts/tests/release/test_release_please_workflow.py -v` | Automation-policy tests for workflows, check naming, conservative reuse, and release orchestration. |
| Talon channel, runtime, archive, or history profile | `libs/talon` | `make test TEST_FILE=tests/<path>.py` | Package test route with bridge prerequisite and Talon pytest constraints. |

On pull requests, CI selects package jobs from changed paths; changes under `.github/**` and the release configuration inputs select the helper-script suite. The CI helper-script job runs `python -m pytest .github/scripts/tests -v`. Run the focused release files while iterating, then use that full route when a changed workflow or script can affect another helper-script assertion.

## dcode: test behavior separately from shard policy

`make test` defaults to dcode unit tests and runs pytest with xdist, disabled network sockets except Unix sockets, benchmarks disabled, and coverage. Override `TEST_FILE` with a test file or directory. `make integration_test` instead defaults to integration tests and uses a 30-second timeout; do not infer unit-test socket or coverage flags from that target.

CI runs dcode's unit suite on Python 3.14 in six shards. The test conftest's planner assigns complete matching files before collection so a runner avoids importing other shards' tests. The planner uses the recorded per-file durations in `tests/unit_tests/shard_weights.json`: unknown files receive the median known weight, files larger than half of the ideal shard budget are collected by every shard and node-ID hash split, and the remainder are greedily packed by descending weight with a stable path tie-breaker. Thus the same inputs yield the same plan on every worker, and stale weights can degrade balance but must not skip or duplicate a test.

```mermaid
flowchart TD
    Files["discovered unit test files"] --> Weights["recorded weights or median fallback"]
    Weights --> Plan["deterministic greedy shard plan"]
    Plan --> Owned["one owner collects ordinary file"]
    Plan --> Large["large file collected by all shards"]
    Large --> Hash["node ID hash keeps one share"]
```

*The dcode plan assigns ordinary files once and splits an oversized file by node ID while preserving exactly-once execution.*

Test `test_sharding.py` when changing planner mechanics, shard parsing, discovery, or the weights-file coverage guard. It is policy coverage—not proof that a particular dcode feature works. Conversely, a feature change should run its owning product test as well as the planner test only when it changes collection, timing infrastructure, or test layout.

### Weights refresh policy

`make shard-weights` runs the entire dcode unit suite with durations enabled, no pytest cache, and the same socket and xdist shape as the normal unit target; `scripts/update_shard_weights.py` sums setup, call, and teardown time by file and writes the JSON weights. Durations are environment-sensitive, particularly for subprocess-heavy tests, so a laptop refresh is useful for local diagnosis but is not interchangeable with CI measurements.

The scheduled `refresh_shard_weights.yml` workflow runs weekly on the CI runner type and also permits manual dispatch. It captures durations even when tests fail, derives the shard count from `ci.yml`, and compares current versus fresh plans against the same fresh timings. It opens or updates the automation PR only if fresh weights reduce the predicted slowest shard by at least 10%; otherwise it leaves the weights unchanged. Its PR changes balance only, and must retain the exactly-once invariant. Treat `shard_weights.json` as measured scheduling input, not a hand-tuned feature configuration.

## Release automation: evidence reuse is opt-in and fail-closed

The release evidence script decides whether a pre-release package unit-test step may reuse CI results from the matching release PR. `reuse=true` requires all of the following: a single squash-merged PR titled `release(<package>): <version>`; a tested PR commit descended from the release commit's parent; identical release code apart from that package's `CHANGELOG.md`; successful Ubuntu CI legs for the package and Python version, including every expected shard; and a built wheel whose import-package files byte-match tracked source except known generated files. A curated-notes commit whose tests were skipped may be walked past to the earlier qualifying tested commit.

```mermaid
flowchart TD
    Start["built release wheel"] --> Merge{"matching squash release PR"}
    Merge -->|no or ambiguous| Full["reuse false and run full suite"]
    Merge -->|yes| CI{"complete successful matching CI legs"}
    CI -->|no| Full
    CI -->|yes| Tree{"only package changelog differs"}
    Tree -->|no| Full
    Tree -->|yes| Wheel{"wheel import files match source"}
    Wheel -->|no| Full
    Wheel -->|yes| Reuse["reuse true for unit-test step"]
```

*Reuse is allowed only after release ancestry, CI evidence, source equivalence, and wheel contents all qualify; every uncertainty selects the full suite.*

The script reports `reuse=false` rather than failing the release on missing, ambiguous, or unreadable evidence, so the caller conservatively runs the full suite. CI reuse is **not** an unconditional substitute for wheel validation or full release tests: wheel comparison is a prerequisite to reuse, forced full-unit-test dispatch bypasses reuse, and release import checks still run even when reuse is true. Update `test_release_pr_test_evidence.py` alongside changes to job names, matrix/shard naming, release workflow gates, package mappings, or this decision logic. Update `test_release_please_workflow.py` for release-please dependency, condition, permissions, dispatch, or pending-release guard behavior.

## Talon focused boundaries

Run Talon's package route from `libs/talon`:

```bash
cd libs/talon
make test TEST_FILE=tests/channels/test_slack.py
```

`make test TEST_FILE=...` first runs WhatsApp bridge JavaScript tests, then pytest with xdist, disabled non-Unix sockets, Unix sockets allowed, a ten-second timeout, and coverage. A direct pytest command bypasses that package contract.

| Boundary | Focused route | Observe at the boundary |
| --- | --- | --- |
| Slack configuration, event conversion, admission, threads, outbound formatting, media, reactions | `make test TEST_FILE=tests/channels/test_slack.py` | Only eligible events reach handlers; DMs and mentioned-channel threads use correct conversation IDs; replies/uploads target the correct thread; unauthorized Slack control sequences and mentions are escaped. |
| Telegram or WhatsApp admission | `make test TEST_FILE=tests/channels/test_telegram.py` or `tests/channels/test_whatsapp.py` | Rejected senders and group/outbound-loop cases do not dispatch. |
| Archive persistence, retrieval, reset, scope, and pagination | `make test TEST_FILE=tests/unit_tests/test_archive.py` | Archive content survives resets where intended, remains scoped to its channel/chat, and deletion/reset isolates other scopes. |
| Embedding profile and vector-history configuration | `make test TEST_FILE=tests/unit_tests/test_history_profiles.py` | Unsafe/malformed profiles fail without secrets, vector-space changes require explicit reindex, and timeout/indexing behavior releases capacity and preserves transcripts. |
| Model selection | `make test TEST_FILE=tests/unit_tests/test_model_selection.py` | Operator selection, persistence, context budgets, and unavailable-model fallback. |
| Assistant-home initialization and default approval policy | `make test TEST_FILE=tests/test_config.py` | Per-assistant home permissions and paths; first-run `tools.json` defaults; preservation and rejection behavior for an existing policy. |
| Runtime graph and invocation boundaries | `make test TEST_FILE=tests/test_runtime.py` | Tool refresh/reload, graph replacement and approval-resume behavior, request-scoped authorization, persisted thread use, and runtime configuration. |
| Sender pairing and revoked scheduled work | `make test TEST_FILE=tests/unit_tests/test_pairing.py` | Pairing-store safety and code lifecycle; adapter admission; operator-only controls; cancellation, job pausing, and withholding after revocation. |
| Host lifecycle and scheduler boundary | `make test TEST_FILE=tests/test_host.py` | Startup/unwind and shutdown ordering, channel-to-thread/reply separation, commands, and host-managed channel/scheduler interactions. |
| MCP reload and status | `make test TEST_FILE=tests/test_mcp.py` and `make test TEST_FILE=tests/test_host.py` | User-visible reload/status behavior and transactional runtime replacement. |
| Files and prompt media | `make test TEST_FILE=tests/unit_tests/test_file_sending.py` and `make test TEST_FILE=tests/test_media.py` | Correct recipient delivery, staging cleanup, bounded media input, and outbound path containment. |

### Assistant home, runtime graph, and host lifecycle

Use `tests/test_config.py` when changing first-run state or filesystem layout. `TalonConfig.ensure_home()` creates a private assistant home and its state directories, and initializes `tools.json` only when it is absent. The default policy requests approve/reject decisions for `update_tool_approvals`, `delete_conversations`, `update_mcp_server`, `start_async_task`, and `send_message`. Existing policy bytes must survive repeated initialization unchanged; malformed policy must fail rather than be replaced. The test also guards assistant-ID validation and rejects a symlinked assistant home when resolving the checkpoint database.

Use `tests/test_runtime.py` for changes that affect the graph a turn actually invokes. Tool refresh can rebuild the graph between turns, while MCP reload must construct a replacement before committing the new tools and graph; a construction failure leaves the prior usable graph in place. An invocation retains its graph while awaiting a tool-approval decision even if a later replacement is installed. The runtime also binds an authorization handler only for that invocation and clears it afterward, and uses the request conversation ID as the graph thread ID across turns. These are concurrency and ownership tests, not merely tool-list tests.

```mermaid
sequenceDiagram
    participant Host
    participant Runtime
    participant Active as Active graph
    participant Approval
    participant Next as Replacement graph
    Host->>Runtime: invoke request with approval handler
    Runtime->>Active: invoke graph
    Active-->>Runtime: interrupt
    Runtime->>Approval: request operator decision
    Runtime->>Next: build replacement for a later reload
    Approval-->>Runtime: approve or reject
    Runtime->>Active: resume original interrupt
    Runtime->>Runtime: commit replacement for future turns
```

*An approval-resume continues on the graph that created its interrupt; a replacement becomes the graph for later work only.*

`tests/test_host.py` covers the host rather than provider-specific admission. It starts the runtime and channels before the scheduler; if channel startup fails, it stops channels that started or partially started and the agent, does not start the scheduler, and leaves the host non-running. On shutdown it continues stopping remaining components even if one stop raises. It also protects the separation between the host's namespaced agent thread and the provider conversation ID used for replies and cron origins.

### Sender pairing and revoked scheduling

Run `tests/unit_tests/test_pairing.py` for any change to pairing, host `/pair` handling, or the scheduling effect of revocation. The store issues a provider-bound, eight-character code for an unknown eligible direct-message sender; codes are single-use, expire, and cannot approve another sender or provider. Pending requests are bounded per provider and repeated live requests do not send another code. Pairing state is private, rejects symlinked files, and fails closed when corrupt.

A paired sender may be admitted where the adapter can see them, but does not become a pairing administrator. The tests require `/pair` administration to remain operator-only and restrict listing/revocation to a DM; an operator can approve a code from either a DM or a guild/chat context. Pairing is opt-in and cannot coexist with open exposure.

Revocation is an end-to-end host/scheduler boundary. It blocks subsequent sender input, cancels the sender's current and background work, pauses only cron jobs created by that sender, and turns an in-progress revoked scheduled run into `ScheduledRunRevokedError`. It must also withhold a completed scheduled result after revocation until the sender is re-approved. Environment-configured senders remain authoritative and cannot be revoked through the pairing mechanism.

### Channel admission and Slack

Channel exposure is the first boundary: open accepts messages, self accepts configured operators or explicit self-originated signals, and allowlist accepts configured conversations or mention patterns; open configuration requires explicit acknowledgement. Telegram must reject group input and untrusted private senders. WhatsApp accepts self-originated input only with a boolean self marker and self-chat context, and does not dispatch the bot's outbound messages to other chats.

Slack tests add provider-specific boundaries. Both bot and app tokens are required and must not leak through configuration representation; self exposure requires an operator. Slack drops bot/self, edited, bot-message, senderless, and plain public-channel message events before the agent, while a channel `app_mention` starts or continues the thread conversation. Allowlisted channels admit their threads and allowlisted users may DM. Outbound replies and media preserve the Slack thread destination; mention allowlists apply to posts, edits, command replies, and captions, and formatting escapes non-allowed Slack control sequences.

### Archive and history profiles

Archive tests protect data lifecycle rather than model behavior: resets preserve accessible archive history until an explicit scoped clear, searches and tools cannot cross channel/chat scope, transcripts are bounded and paginated, and `/reset-all-history` cancels active work before deleting the applicable history. When a deletion fails, retained registration supports retry instead of silently treating data as gone.

History-profile tests are configuration and resilience coverage. They reject unsafe adapters and private/local base URLs without exposing credentials; a profile fingerprint represents vector-space compatibility rather than API keys or throughput settings. A model/vector-space change is refused until `DEEPAGENTS_TALON_HISTORY_REINDEX=1` explicitly rebuilds the vectors while retaining transcripts. Test remote embedding timeouts and indexing concurrency when altering that boundary: a timed-out search must free its slot, and search must not queue behind indexing at minimum concurrency.

### Retained Talon regression boundaries

Talon model-selection tests restrict changes to operators, persist an available selection across reset and restart, clear it on default selection, and apply the selected model's own context budget and summarizer while subagents retain the startup summarizer. An unavailable persisted choice is flagged and falls back to the startup model.

Talon media tests represent documents as untrusted path notices without reading contents, allow only bounded image blocks for model input, and reject outbound paths outside a trusted root. Discord attachment tests require local paths, images before documents, retained valid peers when another attachment fails or exceeds the cap, and no attachment dispatch from an unadmitted sender. Send-file tests cover backend bytes, safe recipient filenames, captions, rejection before sending for unreadable/oversized files, subagent exclusion, and staged-file cleanup after success or failure.

`/mcp-reload` reloads without agent invocation and returns generic success, unavailable, or failure responses. Runtime replacement is transactional, preserving working tools and graph after a failed replacement. MCP loading reports unauthenticated OAuth and connection failures through safe status results without tools or transport detail, while a healthy server can still load when another fails.

## Before finishing

1. Run the focused product route for changed behavior; run planner or automation-policy tests in addition only when that control plane changed.
2. For dcode timing changes, use `make shard-weights` deliberately and review the JSON diff as scheduling data; do not claim it validates product behavior.
3. For release changes, run both focused release test files, then the complete `.github/scripts/tests` route when shared workflow assumptions changed.
4. For Talon configuration, runtime, pairing, or host changes, add the applicable focused route: `tests/test_config.py`, `tests/test_runtime.py`, `tests/unit_tests/test_pairing.py`, or `tests/test_host.py`. Pairing changes that can affect cron delivery require the pairing route even when no scheduler file changed.
5. For Talon, use fake gateways, temporary storage, and fake providers; assert dispatch, persisted/archive state, status, scheduled result, or delivered output rather than helper ordering.
6. Run the package lint route after focused tests where the package Makefile provides one.
