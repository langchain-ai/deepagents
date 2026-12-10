---
type: runtime architecture
title: Runtime Behavior
description: Cross-package lifecycle for Deep Agents construction and Talon turns, including filesystem and agent attachments, background work, channel settlement, persistence, and failure containment.
tags: [talon, runtime, deepagents, subagents, filesystem, delivery, approvals]
sources:
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-fed4b84a38685f37e58018c5
    resource: repo://libs/deepagents/deepagents/middleware/filesystem.py
  - id: openwiki-source-cd45145a8c3a51b52eab3c2b
    resource: repo://libs/talon/deepagents_talon/background.py
  - id: openwiki-source-fd3cc27f279ed4fb8aaca360
    resource: repo://libs/talon/deepagents_talon/file_sending.py
  - id: openwiki-source-cbf86ab9c145113d54045954
    resource: repo://libs/talon/deepagents_talon/hooks.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-2d1f686d24d8182f60108ae7
    resource: repo://libs/talon/deepagents_talon/subagents.py
  - id: openwiki-source-a69daa62c9a3eb9a49f09bf9
    resource: repo://libs/talon/tests/test_host.py
  - id: openwiki-source-82dab853903c3a574614fd1e
    resource: repo://libs/talon/tests/unit_tests/test_background.py
  - id: openwiki-source-a4cc4beb110c42a169caf195
    resource: repo://libs/talon/tests/unit_tests/test_research_subagents.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Runtime Behavior

> **Experimental:** Talon is an experimental runtime and can change or be removed. In particular, a worker finishing, a main-agent turn completing, and a channel delivery succeeding are separate milestones.

Talon's host owns channel interaction, admission, and the final delivery decision. `DeepAgentRuntime` owns construction and invocation of the graph; its process-local `BackgroundSubagents` middleware owns detached job and result state. This division is the basis for safe retries: runtime acknowledgement means that a graph processed a result, not that a recipient received it. See [Architecture Overview](/openwiki/architecture/overview.md), [SDK Construction and Execution](/openwiki/architecture/sdk-construction-execution.md), [Subagents and Skills](/openwiki/concepts/subagents-skills.md), [Talon Channel Admission](/openwiki/concepts/talon-channel-admission.md), and [Talon History Storage](/openwiki/concepts/talon-history-storage.md).

## Graph construction, filesystem, and attachments

`create_deep_agent()` is the Deep Agents assembly boundary. It binds one backend to middleware that consumes it, builds a graph with a `DeepAgentState` message channel designed to reduce checkpoint growth, and combines the filesystem, subagent, summarization, tool-call repair, and optional async-subagent layers with caller middleware and the profile tail. A checkpointer is passed through to the compiled graph. The selected backend is therefore the common file namespace for filesystem tools, tools that write artifacts, and Talon's `send_file` capability.

`FilesystemMiddleware` supplies `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, and `grep`; it exposes `execute` only when the backend supports sandbox execution. Large tool results are offloaded to the backend instead of filling context. Talon configures its filesystem middleware to offload binary content unless the backend is a `StateBackend`, because storing those blobs in state would defeat the offload. Filesystem permissions, when configured in Deep Agents, are enforced at the middleware tools rather than at direct backend calls.

At `start()`, Talon resolves subagent definitions, ensures an approval snapshot, and creates its graph. Building the graph resolves local tool names against the current catalog, prepares fresh local child agents, configures background handling, and records a safe attachment inventory. `get_agent_tools` exposes that inventory and whether saved configuration is inactive; it intentionally omits credentials and prompt bodies. Talon rejects `fork` subagents: its local roles run with fresh context. Reloading validated subagent or runtime-tool configuration creates a replacement graph for subsequent turns; active turns and workers retain their original graph and capabilities.

## Turn construction and request context

At every `invoke()`, Talon refreshes runtime tools. Under a tool lock it compares approvals with the active snapshot and rebuilds the graph if they changed. The request conversation ID becomes LangGraph's `thread_id`; when the checkpointer is a `ConversationSaver`, the invocation protects that conversation session while it runs.

The invocation binds request-only state: selected model and effort, approval-operator eligibility, authorization and breakout handlers, cron origin, pending-result tracking, progress and question handlers, file delivery, history scope, and hooks. An operator flag is effective only for an attended, non-cron, non-background-delivery turn, so a synthetic result-delivery turn cannot inherit the initiating user's authority.

Hooks are likewise turn-scoped. Talon loads a trusted assistant hook snapshot rather than workspace hooks, records committed messages before hook fulfilment, validates snapshot, thread, and prompt identities on an interrupt, and resolves hook interrupts before remaining tool approvals. Child agents have distinct hook identities and transcripts while using the turn snapshot.

```mermaid
sequenceDiagram
    participant Host as Talon host
    participant Runtime as DeepAgentRuntime
    participant Graph as Deep Agents graph
    participant Background as BackgroundSubagents
    participant Channel as Channel adapter
    Host->>Runtime: AgentRequest with conversation ID
    Runtime->>Runtime: Refresh tools and approval snapshot
    Runtime->>Background: Read pending owner results
    Runtime->>Graph: Invoke with thread ID and scoped context
    Graph-->>Runtime: Final text
    Runtime->>Background: Acknowledge consumed result IDs
    Runtime-->>Host: AgentResult with result IDs
    Host->>Channel: Send final reply
    alt confirmed send
        Host->>Runtime: Record delivered reply
    else superseded or cancelled
        Host->>Background: Requeue returned result IDs
    end
```

*The turn flow separates graph processing and result acknowledgement from host-confirmed channel delivery.*

## Interrupts, retries, and persistence

The graph contains both human-in-the-loop and hook middleware; reverse `after_model` ordering makes hooks resolve first. Talon resumes hook interrupts, batches the remaining approval interrupts, audits the resolution, and enforces an approval-round limit. Cron runs and requests without an approval handler auto-deny gated calls rather than leaving an interrupt without an operator.

Talon retries retryable graph failures by making another asynchronous invocation, with exponential backoff of 1, 2, 4 seconds and a ten-second cap. Cancellation propagates. An empty response causes continuation nudges and then a forced-summary prompt, each as a new graph invocation. Consequently, wrappers around concurrent tool work must contain timeout and ordinary failures when replaying a full graph could relaunch sibling work.

Before a graph request, pending background results are injected as keyed synthetic user messages, followed by the actual request content. If a turn fails, offered results count toward a delivery limit; cancellation does not count. On successful completion, the runtime acknowledges the IDs it offered and returns them in `AgentResult.background_results`. The host alone can reverse that acknowledgement if the reply is discarded. `record_delivered_reply()` adds non-empty final text to semantic history only after the host confirms sending it.

## Attended delegation: detached and owner-scoped

For attended conversations, `task` and `start_async_task` are intercepted, return a task ID immediately, and run in a process-local job table. A non-empty calling `thread_id` is required. Jobs, worker handles, results, and counters are not checkpoint state and do not survive a restart. Configured copies share the active-worker ceiling; a full running limit or job table refuses a launch rather than queueing it.

Each worker has a fresh task thread ID, recursion limit 500, and copied task state. It is marked as a subagent, cannot delegate again, clears approval-operator and authorization handling, and converts approval interrupts to safe result text. Timeout and ordinary failures become bounded, sanitized results; cancellation marks the job cancelled without a result. A remote asynchronous target streams with `on_disconnect="cancel"`.

Management tools enforce the same owner boundary: only the owning conversation can list, inspect, message, or cancel a job. Guidance is available only to Talon-built local workers and is queued for their next model step, never used to interrupt an active model or tool call. An external producer may also queue already-final text through `deliver`; it follows the same pending, acknowledgement, and requeue lifecycle.

## Scheduled delegation runs inline

A `trigger: "cron"` turn has no interactive audience and no later delivery turn. Its `task` and `start_async_task` calls therefore run inline and return their result to the calling graph instead of creating a job. Nested delegation remains blocked. A later chat `background_delivery` turn is not cron and continues to detach work.

A distinct semaphore bounds scheduled inline fan-out. Calls wait for a slot before their timeout starts, so queue time does not consume execution budget. The default inline timeout is ten minutes, and `DEEPAGENTS_TALON_INLINE_SUBAGENT_TIMEOUT` accepts a positive integer number of seconds. The wrapper catches ordinary errors and timeouts as sanitized error `ToolMessage` values, preventing a whole-graph retry from relaunching sibling calls. `DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS` is the positive attended-worker limit and defaults to four.

## Background-result delivery and settlement

The host polls background owners and starts a synthetic `background_delivery` turn only when the conversation has no active turn, is not blocked, has a route, and has pending results. Follow-up turns do not receive interactive approval or authorization handlers. Repeated dispatch attempts are spaced with capped exponential delay; results that a main graph repeatedly fails to process are dropped after the delivery limit.

```mermaid
flowchart TD
    Ready["Completed result for an owner"] --> Eligible["Host checks route, idle state, and block status"]
    Eligible -->|not eligible| Waiting["Leave result pending"]
    Eligible -->|eligible| Followup["Run background delivery turn"]
    Followup -->|main graph fails| Failed["Count processing failure"]
    Failed -->|under limit| Waiting
    Failed -->|limit reached| Dropped["Drop result"]
    Followup -->|main graph succeeds| Ack["Acknowledge consumed IDs"]
    Ack --> Settle["Validate turn generation and send reply"]
    Settle -->|confirmed send| History["Archive non-empty reply"]
    Settle -->|superseded or cancelled| Requeue["Requeue exactly returned IDs"]
```

*Completed work remains pending until a main graph processes it; acknowledgement is reversed if the corresponding reply is lost before delivery.*

A stale generation, cancellation while settling, or a discarded candidate reply requeues precisely the IDs carried by that `AgentResult`. Deliberate suppression, such as terminal authorization or a silent scheduled run, keeps them acknowledged. Requeueing skips cancelled, unknown, or pruned jobs, avoiding resurrection of work deliberately stopped or already settled.

## Scoped `send_file` capability

The runtime installs `send_file` over the agent's filesystem backend and binds the host file handler only for the current invocation. The tool reads one file within a configured byte limit, derives a sanitized display name, and sends only to the chat that originated the turn. It has no destination parameter, declines runs with no receiver, and rejects subagent calls; a child reports a path to its main agent instead. Backend and channel failures become tool text, while transport detail is not exposed to the model.

The host file handler verifies that the turn is still active and reaches its originating chat. It stages every outbound file in a fresh private directory under Talon's outbound-media root, writes it with exclusive no-follow permissions, sends it through the channel adapter with retry, and removes the staged directory. A successful file upload is independent of final-text settlement and does not establish background-result delivery.

## Shutdown and focused tests

Runtime shutdown closes optional external sessions, cancels background workers, then clears the graph and closes the checkpointer. It waits up to ten seconds for workers. If one survives, `stop()` raises and deliberately leaves runtime resources open, avoiding writes by a live worker against closed resources; the host treats this as a component failure but continues shutdown.

Focused regression coverage includes:

- `libs/talon/tests/unit_tests/test_background.py`: capacity and owner isolation, worker state and cancellation, acknowledgement and requeue, safe failure text, shutdown, and the separate cron-inline path.
- `libs/talon/tests/test_host.py`: dispatch eligibility, suppressed and discarded settlement, history delivery, and sending a staged agent file to its originating chat.
- `libs/talon/tests/unit_tests/test_research_subagents.py`: fresh child context and capabilities, including the inability of background children to complete interactive approvals.

When changing this area, test the three settlement milestones independently: worker completion, successful main-graph processing, and confirmed channel delivery.
