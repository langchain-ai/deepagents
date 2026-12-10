---
type: context management concept
title: Context Management
description: How Deep Agents keeps checkpointed history while compacting the model-visible request, recovers from context overflow within a bounded budget, and projects context across subagent boundaries.
tags: [deepagents, context-management, summarization, compaction, subagents, forks]
sources:
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-114a1c7a58992fa867a94ef0
    resource: repo://libs/deepagents/deepagents/middleware/subagents.py
  - id: openwiki-source-f763e99e439a1356866a7aa4
    resource: repo://libs/deepagents/deepagents/middleware/summarization.py
  - id: openwiki-source-6228ff9cf1d681a771797121
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_compaction_recovery.py
  - id: openwiki-source-454da083c2cc29febd156c7e
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_subagent_middleware_init.py
  - id: openwiki-source-6d183faf1a4bc5a5ba451aba
    resource: repo://libs/deepagents/tests/unit_tests/test_graph.py
  - id: openwiki-source-ca8183c87e6002c442ee2d62
    resource: repo://libs/deepagents/tests/unit_tests/test_subagents.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Context Management

Deep Agents distinguishes **checkpointed raw state** from the context sent to a model. `messages` remains the raw conversation state; `SummarizationMiddleware` records a private `_summarization_event` that reconstructs a shorter effective history for a request. A backend archive is a third, optional recovery layer: it is useful when available but is not the source of truth for state or the model-visible view. Delegation has a second boundary: ordinary subagents are isolated, while experimental forks receive a deliberately projected continuation of the parent's effective context.

See [State and Persistence](/openwiki/concepts/state-persistence.md) for checkpoint ownership, [Subagents and Skills](/openwiki/concepts/subagents-skills.md) for the wider delegation model, [Tools and Filesystem](/openwiki/concepts/tools-filesystem.md) for backend access, and [Middleware Stack](/openwiki/architecture/middleware-stack.md) for stack composition.

## Compaction is a request-time view

A `SummarizationEvent` contains a state cutoff, an optional ID for the message at that cutoff, a synthetic summary `HumanMessage`, an optional archive path, and the message count at which it was created. Before a model call, the middleware replaces the evicted prefix with that summary and retains the suffix. It prefers `cutoff_message_id` when that message is still present, so an earlier state edit does not silently shift the boundary. If the event is malformed, the middleware logs it and uses the unmodified messages; if its cutoff is beyond the state list, only the summary remains visible.

When a retained message predates the event's creation boundary, provider-bound reasoning blocks are removed from that message before reuse. This avoids replaying reasoning that is tied to the earlier conversation. Chained compaction translates a cutoff chosen in effective-history coordinates back to raw-state coordinates, accounting for the synthetic summary entry.

```mermaid
flowchart TD
    Raw["Checkpointed raw messages"] --> Event{"Summarization event"}
    Event -->|"none"| Full["Send raw messages"]
    Event -->|"present"| Resolve["Resolve cutoff by message ID or index"]
    Resolve --> View["Summary plus retained suffix"]
    View --> Model["Model request"]
    Raw --> Archive["Optional backend archive"]
```

*The event changes the model-visible view; it does not itself remove the raw message history.*

## Automatic compaction and durable-history best effort

`SummarizationMiddleware` counts the complete effective request: messages, the system message, and tool schemas. It can first shorten oversized `write_file` and `edit_file` arguments in older AI tool calls, leaving the configured recent window unchanged. Compaction then follows configured token, message, or context-fraction triggers and retention settings. `create_summarization_middleware()` derives defaults from a model profile: it uses fraction-based thresholds when `max_input_tokens` is available and conservative fixed defaults otherwise.

For a compaction, the middleware partitions old and retained messages, converts inline `data:` media to deduplicated backend files where possible, offloads the old portion, generates a summary, and returns the model response with state updates for the event and a per-invocation session ID. The session ID is retained on subsequent turns, so archive sections append to one `/conversation_history/{session_id}.md` file. Existing synthetic summary messages are not re-archived.

The archive is **best effort**, not a prerequisite for compaction. Archive failure produces a warning and a summary event with `file_path=None`; compaction still changes the effective history, but the evicted content is not recoverable from the backend. Likewise, failed media is represented by an explicit placeholder instead of being silently omitted. Applications that require durable recovery must monitor backend failures and treat a null path as a failed archive, not as an empty archive.

## Request budget and bounded overflow recovery

When the request model advertises `max_input_tokens`, the middleware reserves configured output capacity and 5% headroom before deciding how much input fits. It considers the largest configured output setting among `max_tokens`, `max_completion_tokens`, and `max_output_tokens`; an implausible output setting equal to or larger than the window is capped at one quarter of the limit so that input still has room. If the complete request is already known to exceed the resulting input budget and cannot be reduced, it raises `ContextOverflowError` **without sending that known-oversized request**.

A provider `ContextOverflowError`, or a recognized context-window error message, can initiate recovery. The middleware compacts when it has a cutoff and clips an oversized trailing tool-result tail as needed, preserving tool-call/result pairing. Recovery is bounded: after rejection it permits only one retry, and that retry must have a strictly smaller complete request than the rejected one. It never resends unchanged input or input still known to be above the local budget. A non-context provider error is propagated without retry.

If the smaller retry also overflows, the middleware raises a terminal `ContextOverflowError` chained from the provider error rather than exposing another retryable HTTP-style response. This makes the operator action explicit: reduce input, tool definitions, or configured output tokens.

```mermaid
flowchart TD
    Start["Assemble effective messages system and tools"] --> Budget{"Within local input budget"}
    Budget -->|"no"| Reduce["Summarize or clip tail"]
    Budget -->|"yes"| Send["Send request"]
    Reduce --> Smaller{"Reduced request fits and is smaller"}
    Smaller -->|"no"| Terminal["Raise ContextOverflowError"]
    Smaller -->|"yes"| Retry["Send one recovery retry"]
    Send --> Reply{"Context overflow"}
    Reply -->|"no"| Done["Return response"]
    Reply -->|"yes"| Reduce
    Retry --> RetryReply{"Context overflow"}
    RetryReply -->|"no"| Done
    RetryReply -->|"yes"| Terminal
```

*The request is budgeted as a whole, and recovery can make progress only once.*

`SummarizationToolMiddleware` exposes the same mechanism as `compact_conversation`; its factory constructs the engine but registers only the tool layer. To have threshold-based automatic compaction as well, register `SummarizationMiddleware` too (as `create_deep_agent()` normally does). The tool refuses to compact too early, at roughly half the automatic trigger threshold.

## Delegation: isolate by default, fork deliberately

The synchronous `task` tool accepts a declarative `SubAgent` or a caller-owned `CompiledSubAgent`. In the default `isolated` mode, the child receives a filtered state projection but its `messages` are replaced with one `HumanMessage`: the delegated description. This is the safe default when the task description can carry the needed context.

`mode="fork"` is beta and changes the input contract, not the fact that `task` blocks for a local child. Fork preparation drops the parent AI message that contains the currently in-flight tool calls, applies the summary event to create the parent's effective history, and appends a human task message. That message has a preamble explaining that delegation already occurred, optional fork-specific instructions, and the task description. A marker on the child's initial state keeps the real `task` tool available for a matching tool surface, but makes recursive `task`/`atask` calls return a refusal.

```mermaid
flowchart TD
    Parent["Parent state"] --> Mode{"Subagent mode"}
    Mode -->|"isolated"| Fresh["Filtered state plus task-only message"]
    Mode -->|"fork"| Prepare["Drop spawning tool call"]
    Prepare --> Effective["Apply summary event"]
    Effective --> Project{"Child type"}
    Project -->|"declarative"| Declarative["Keep eligible private state"]
    Project -->|"compiled"| Compiled["Strip private state"]
    Fresh --> Run["Invoke child"]
    Declarative --> Run
    Compiled --> Run
    Run --> Result["Correlated ToolMessage and filtered updates"]
```

*Forking continues the parent's effective conversation, whereas isolation starts the child from the delegated task.*

A fork is not unrestricted shared state. It always excludes the parent's summary event and session ID (because the event has already been folded into messages), structured response, pinned skills, rubric, and disclosed-skill-tool state. A declarative child can retain other private channels so mirrored middleware rebuilds request-derived state. A compiled runnable is opaque to the SDK, so its fork receives only allowed non-private keys. On return, the boundary filters excluded and private keys as well as values unchanged from child input; the result message carries the task call ID and may include the child checkpoint namespace as a non-model-visible artifact.

## Fork prompt and middleware invariants

A declarative fork mirrors the parent's prompt-producing custom middleware. `create_deep_agent()` sets the child graph's `system_prompt` to the already assembled parent prompt, then puts the spec's own `system_prompt` into the task message. This keeps the system prefix—and, when the effective history and tools also match, its provider prompt cache—reusable. The fork's custom middleware combines inherited parent middleware and spec middleware by `.name`; a spec entry with the same name replaces the parent entry in place.

Forks cannot set the declarative `skills` field, because that would make their skill sources diverge. A caller can nevertheless provide a `SkillsMiddleware` in the spec middleware and replace the inherited skills slot. Similarly, middleware that rewrites the inherited system prompt or changes tools can break request-prefix identity and give up cache reuse. Treat that as an intentional performance and cost tradeoff, not transparent inheritance.

## Operations and focused tests

- Use `isolated` unless the child genuinely needs the parent conversation. Forks are experimental, cannot declare `skills`, and must not be used to form recursive task trees.
- Treat `_summarization_event` and `_summarization_session_id` as middleware-private state. Do not copy them into a child or mutate raw history merely to reproduce a compacted view.
- A successful summary with `file_path=None` is still a compaction; it is not an archived recovery point. Monitor backend warnings if recovery history matters.
- Keep a fork's prompt-producing middleware and tools aligned with its parent if prompt-cache reuse is operationally important.
- If an overflow is terminal, reduce the system prompt, tool schemas, retained history, or output-token configuration. Retrying the same input cannot resolve it.

`test_compaction_recovery.py` covers sync and async paths for complete-request budgeting, output reservation, recognized and unrecognized provider errors, a single strictly smaller retry, no-progress prevention, terminal error chaining, and tool-pair preservation. `test_summarization_middleware.py` covers event cutoff handling, effective-history reconstruction, offloading, and archive behavior. `test_fork_payload.py` serializes real Anthropic and OpenAI fork requests and verifies system/tool-prefix identity, task-delivered instructions, and history shape. `test_subagent_middleware_init.py` covers fork prompt placement, dangling spawning-call removal, cache-sensitive tool ordering, skills rejection, and nested-delegation refusal. `test_compact_tool.py` exercises event application and the `compact_conversation` tool.
