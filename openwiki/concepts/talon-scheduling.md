---
type: scheduling and background-work model
title: Talon Scheduling
description: How Talon persists and executes unattended cron jobs, delegates work through conversation-owned subagents, and delivers results. Covers sender revocation, timeouts, unattended authority boundaries, hooks, and operations.
tags: [talon, scheduling, cron, background-work, subagents, delivery]
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-ef66a16bd57d322614dc349d
    resource: repo://libs/talon/deepagents_talon/async_subagents.py
  - id: openwiki-source-cd45145a8c3a51b52eab3c2b
    resource: repo://libs/talon/deepagents_talon/background.py
  - id: openwiki-source-f55101eb12af3c6ae9b9d823
    resource: repo://libs/talon/deepagents_talon/cron/jobs.py
  - id: openwiki-source-363e56d368aecc6ab73d3e2f
    resource: repo://libs/talon/deepagents_talon/cron/scheduler.py
  - id: openwiki-source-ef047a301ffca1d2f8ab2c87
    resource: repo://libs/talon/deepagents_talon/cron/tools.py
  - id: openwiki-source-cbf86ab9c145113d54045954
    resource: repo://libs/talon/deepagents_talon/hooks.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-444dd041f0001b6042aeee4c
    resource: repo://libs/talon/deepagents_talon/subagent_control.py
  - id: openwiki-source-2d1f686d24d8182f60108ae7
    resource: repo://libs/talon/deepagents_talon/subagents.py
  - id: openwiki-source-8614e79d8a8371505c879e50
    resource: repo://libs/talon/tests/unit_tests/test_pairing.py
  - id: openwiki-source-a4cc4beb110c42a169caf195
    resource: repo://libs/talon/tests/unit_tests/test_research_subagents.py
  - id: openwiki-source-f2859f71853cf2cbdb40aaa3
    resource: repo://libs/talon/tests/unit_tests/test_scheduled_history.py
  - id: openwiki-source-cf14bb91e6251d6d6d4a9413
    resource: repo://libs/talon/tests/unit_tests/test_subagent_control.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Talon Scheduling

Talon has three deliberately distinct forms of deferred or delegated work:

- **Durable cron work** is persisted in `jobs.json`, claimed by `PersistentCronScheduler`, run by the host, and delivered to its recorded origin.
- **Attended-chat background work** is an in-memory, conversation-owned worker. Its result is injected into a later main-agent turn; workers and pending results do not survive a process restart.
- **Scheduled delegation** is not detached work. A cron turn waits for `task` or `start_async_task` in the same turn and uses the returned result before completing.

The CLI installs the persistent scheduler only when at least one channel is configured, wiring `CronJobStore` to `TalonHost.run_scheduled_job` and a delivery callback.

> **Unattended authority boundary:** Talon is experimental. Cron fires and background-result delivery turns have no operator who can approve or complete interactive authorization. Cron approvals are automatically rejected, background delivery receives neither approval nor authorization handler, and detached workers clear the authorization handler inherited from their launch turn. Do not add an approval or authorization path that can outlive the party able to answer it.
>
> Cron execution calls the host without a file handler. A `background_delivery` follow-up currently receives the ordinary active-turn file handler and can therefore send a file to the chat while unattended. This is a boundary gap to remove, not supported authority or an extension point to preserve.

## Durable cron lifecycle

A persisted job includes its prompt, schedule and recurrence/end state, next run, last status/error, trusted origin, delivery choice, claim timestamp, and optional pinned skills. Cron tools create, list, edit, and remove only jobs in the current origin scope. They support relative, timezone-aware wall-clock, and five-field or supported `@`-macro cron schedules. Repeat caps and `until` bounds apply only to recurring jobs, and `deliver_to` selects only the result target.

Timezone-aware daily and cron schedules are calculated from local wall-clock candidates: a spring-forward gap moves to the first valid minute, while an ambiguous fall-back time uses the earlier occurrence and fires once.

```mermaid
sequenceDiagram
    participant Scheduler as PersistentCronScheduler
    participant Store as CronJobStore
    participant Host as TalonHost
    participant Runtime as DeepAgentRuntime
    participant Channel as Channel adapter
    Scheduler->>Store: sweep finished records
    Scheduler->>Store: claim due job and persist next run
    Scheduler->>Host: run claimed job
    alt origin revoked
        Host-->>Scheduler: revoked run error
        Scheduler->>Store: record error
    else active origin
        Host->>Runtime: cron metadata and prompt
        Runtime-->>Host: text or error
        Scheduler->>Store: record outcome
        alt non-silent text
            Scheduler->>Channel: deliver to stored origin target
            Channel-->>Scheduler: success or failure
            Scheduler->>Store: replace ok with error on failure
        else blank or SILENT text
            Scheduler-->>Scheduler: suppress delivery
        end
    end
```

*Scheduled lifecycle: durable state advances before execution; revocation and delivery failures become failed runs.*

Each tick sweeps finished records before finding due jobs, then processes them sequentially. `advance_next_run` rechecks eligibility and writes advanced or completed state before host invocation. This claim-before-run transition is effectively at-most-once per occurrence: a process failure after the claim is durable does not make that occurrence due again. A job past `until`, beyond a small tick-latency grace, is finished rather than delivered after its requested window. An unexpected ticker failure is logged and retried at the normal interval.

An invocation exception is recorded as an error. After returned text, the scheduler records `ok`, suppresses empty text and text whose trimmed start or end is `[SILENT]`, and changes the outcome to error if delivery raises. The host resolves the recorded origin channel and uses `send_with_retry` for the selected target; a missing origin adapter is not rerouted elsewhere.

### Host execution, history, skills, and revocation

For each fire, the host locks a stable per-job cron root but creates a unique run conversation ID. Fires of one job serialize, while each starts with a fresh checkpoint thread rather than continuing a prior scheduled prompt. A run is bounded to 30 minutes; timeout recovery interrupts its checkpoint thread before reporting failure.

A paired sender's `/pair revoke` marks that origin revoked, cancels its in-flight scheduled runs, and pauses its persisted jobs. A run checks revocation before it starts; delivery checks it for every retry attempt, so an already-produced result is withheld. Re-approval clears the host's live revoked-sender mark, but does not itself re-enable a job that revocation paused.

The host supplies `trigger: "cron"`, trusted origin metadata, and pinned skills. If persistent history and the origin adapter are available, a cron turn can read the origin chat history scope but does not archive its own execution transcript there. A final reply is archived only after host-confirmed delivery.

A job may pin at most eight validated, order-preserving, de-duplicated skill names. The host forwards them as `pinned_skills`; the runtime accepts such metadata only for a cron request and injects it into the model payload.

## Attended-chat background subagents

In an attended turn, `task` and `start_async_task` create in-memory workers owned by the conversation and immediately return a task ID. The table holds at most 128 entries. Running workers share a configurable cross-conversation limit—four by default via `DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS`—have a one-hour timeout, and clamp results to 64,000 characters. At capacity, an attended launch is refused rather than queued.

Workers retain copied request context where needed but receive neither authorization handler nor approval operator. Failure, timeout, remote stream failure, or approval interrupt becomes safe result text rather than exposing arguments or credentials. Remote definitions load fail-closed from `[async_subagents]`: each requires a name, description, and graph ID; optional URL and string headers are validated. Remote streams use `on_disconnect="cancel"`.

Only the owning conversation can list, inspect, message, or cancel its workers. Inspection returns final result plus bounded lifecycle/model/tool metadata and message receipt IDs/statuses; activity omits reasoning, arguments, tool outputs, and message text. Guidance is bounded, accepted only for Talon-built local workers, and injected at the worker's next model boundary without interrupting active work.

```mermaid
flowchart TD
    Launch["Attended turn launches worker"] --> Pending["Worker stores completed result"]
    Pending --> Scan["Host scans ready owner results"]
    Scan --> Gate{"Conversation eligible"}
    Gate -->|"no"| Scan
    Gate -->|"yes"| Followup["Unattended background delivery turn"]
    Followup --> Inject["Runtime injects keyed result data"]
    Inject --> Completed{"Main turn completes"}
    Completed -->|"no"| Retry["Count failed result delivery"]
    Retry --> Scan
    Completed -->|"yes"| Ack["Acknowledge consumed result IDs"]
    Ack --> Sent{"Host sends reply"}
    Sent -->|"yes"| Final["Result remains acknowledged"]
    Sent -->|"no"| Requeue["Requeue returned IDs"]
    Requeue --> Scan
```

*Background-result delivery acknowledges main-turn consumption, then requeues work if its reply never reaches the conversation.*

While running, the host polls ready background-subagent results, skips conversations that are locked, active, blocked, superseded, or not ready, and starts an unattended `background_delivery` follow-up only after claiming a capped exponential-backoff retry slot. The runtime acknowledges results only after the main turn completes. Failed processing counts toward a three-attempt limit; if host delivery is discarded because a newer turn supersedes it or cancellation intervenes, the returned IDs are requeued instead.

## Scheduled delegation is inline

A cron turn has no later user turn into which detached work could be delivered. For `trigger: "cron"`, delegation is inline: it returns work in the same turn, creates no background job, hides inspection, messaging, listing, and cancellation tools, and refuses nested delegation.

Inline scheduled calls queue behind a separate four-slot limit rather than consuming the attended-worker limit. `DEEPAGENTS_TALON_INLINE_SUBAGENT_TIMEOUT` configures the positive per-delegation timeout. Timeout or failure becomes a safe tool error. A cron turn has no approval operator or authorization handler, so protected action cannot be approved or authorized.

Fresh local subagents retain the parent graph's applicable approval policy for explicitly attached tools. Foreground tasks can surface approvals to the parent, detached tasks safely report an unmet approval, and opaque precompiled subagents are refused when policy enforcement is required. Talon reloads only trusted assistant-home hooks for each runtime turn, validates hook interrupts against the turn snapshot, thread, and prompt, and gives fresh local subagents child hook identities and transcripts while retaining the parent snapshot.

## Operations and safe changes

`CronJobStore` locks coordinate complete reads and mutations only among store instances in the current process; they do not coordinate other processes, execution, or delivery. A `jobs.json` file therefore requires one owner process.

During shutdown, runtime cancels background workers before closing graph or checkpoint resources. If workers outlive the cancellation wait, shutdown raises and leaves those resources open; the host logs component-stop failures and continues its sequence.

When changing this area, preserve the durable claim-before-run transition, trusted-origin propagation, revocation checks, unattended cron and delivery authority boundaries, worker ownership/privacy, and the distinction between detached attended work and inline scheduled delegation. Do not retain or expand the background-delivery file-handler gap.

## Focused tests

`libs/talon/tests/cron/test_scheduler.py` covers claiming, outcomes, silent output, delivery failure, ticker recovery, and sequential execution. `libs/talon/tests/test_host.py` covers scheduled timeout recovery, serialization, unattended result delivery, and scheduled delivery. `libs/talon/tests/unit_tests/test_pairing.py` covers revocation cancelling a scheduled run, withholding finished output, and resuming delivery after re-approval.

`libs/talon/tests/unit_tests/test_background.py` covers worker capacity, ownership, cancellation, acknowledgement/requeue, failure limits, remote cancellation, inline cron delegation, and shutdown. `libs/talon/tests/test_runtime.py` and `libs/talon/tests/unit_tests/test_subagent_control.py` cover runtime boundaries and cooperative worker control.

See also [runtime behavior](../architecture/runtime-behavior.md), [subagents and skills](./subagents-skills.md), [Talon channel admission](./talon-channel-admission.md), and [Talon integration](../integrations/talon.md).
