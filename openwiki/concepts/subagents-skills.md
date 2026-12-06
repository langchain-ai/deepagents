---
type: delegation and progressive-disclosure concept
title: Subagents and Skills
description: Talon compiles local delegation as fresh, explicitly attached roles and delivers conversational work through owner-scoped background jobs. Skills progressively disclose instructions and selected tool schemas without granting access, approval, credentials, or authority.
tags: [deepagents, subagents, delegation, skills, talon, permissions]
sources:
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-5c9c6a877b43f30407158658
    resource: repo://libs/deepagents/deepagents/middleware/_skill_tools.py
  - id: openwiki-source-e51c4102234507d1529a2440
    resource: repo://libs/deepagents/deepagents/middleware/async_subagents.py
  - id: openwiki-source-66cf9d0832d3cb55bec2b5ed
    resource: repo://libs/deepagents/deepagents/middleware/skills.py
  - id: openwiki-source-114a1c7a58992fa867a94ef0
    resource: repo://libs/deepagents/deepagents/middleware/subagents.py
  - id: openwiki-source-0dca8de9d177b7bd410633ee
    resource: repo://libs/deepagents/deepagents/profiles/harness/_fireworks_kimi_k3p1_pro.py
  - id: openwiki-source-cffbc0c537ca88357cc2d801
    resource: repo://libs/deepagents/deepagents/profiles/harness/_openai_gpt_6_1_sol.py
  - id: openwiki-source-59612eea63cbfafbd628feda
    resource: repo://libs/deepagents/deepagents/profiles/harness/harness_profiles.py
  - id: openwiki-source-af7d596fe143aa3ae75423b0
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_skills_middleware.py
  - id: openwiki-source-6ce85b02eabe462f99e0c912
    resource: repo://libs/deepagents/tests/unit_tests/test_async_subagents.py
  - id: openwiki-source-a53d305b0e8996a372f04276
    resource: repo://libs/deepagents/tests/unit_tests/test_selective_delegation_profiles.py
  - id: openwiki-source-cd45145a8c3a51b52eab3c2b
    resource: repo://libs/talon/deepagents_talon/background.py
  - id: openwiki-source-2d1f686d24d8182f60108ae7
    resource: repo://libs/talon/deepagents_talon/subagents.py
  - id: openwiki-source-82dab853903c3a574614fd1e
    resource: repo://libs/talon/tests/unit_tests/test_background.py
  - id: openwiki-source-a4cc4beb110c42a169caf195
    resource: repo://libs/talon/tests/unit_tests/test_research_subagents.py
  - id: openwiki-source-ba64217fcf5745a7cb863296
    resource: repo://libs/talon/tests/unit_tests/test_subagent_reload.py
generated: { by: "openwiki/0.4.2", at: "2026-12-06T08:03:37.745Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-12-06T08:03:37.745Z
---

# Subagents and Skills

This page distinguishes four execution models that are easy to conflate:

| Model | Configuration owner | Invocation and result lifecycle | Context and policy boundary |
| --- | --- | --- | --- |
| SDK local `task` | A declarative `SubAgent` or caller-supplied `CompiledSubAgent` | Blocks for a child graph and returns a correlated tool result | SDK builds declarative children; compiled runnable remains caller-owned |
| SDK remote async | `AsyncSubAgent` identifying an Agent Protocol graph | `start_async_task` returns a persistent remote task ID; async tools monitor, update, cancel, and list it | Remote deployment owns its graph, tools, credentials, persistence, and approval |
| Deep Agents Code (dcode) local child | dcode assembles declarative SDK specs and child middleware | Still the SDK's synchronous `task` behavior | dcode must propagate its local safety configuration into children |
| Talon local or remote delegation | Talon prepares fresh local roles or remote specs, then wraps task tools | Chat turns detach work into an in-memory job; scheduled turns wait inline | Talon makes fresh local graphs with explicit attachments and controls delivery to the owning conversation |

A skill is not a subagent. It is a progressive-disclosure source of instructions, and optionally a way to make a deferred tool visible to the model. Skill visibility does **not** itself grant filesystem access, approve an operation, authenticate to a service, or authorize an action.

## Harness profiles: selective delegation guidance, not an authority boundary

A Deep Agents `HarnessProfile` is selected after model construction and shapes agent runtime presentation and composition—prompt assembly, tool visibility, middleware, and default-subagent behavior. It is distinct from a provider profile, which shapes model construction. At graph assembly, a profile's `tool_description_overrides["task"]` is passed to `SubAgentMiddleware`; its `general_purpose_subagent` settings apply only when the SDK auto-adds `general-purpose`, rather than replacing a caller-supplied subagent of that name.

The built-in profiles for `openai:gpt-6.1-sol` and `fireworks:accounts/fireworks/models/kimi-k3p1-pro` share **selective delegation** wording. Their `task` description says to choose a role according to its description and explicit user requirements, provide a bounded and sufficiently contextual deliverable, and launch independent non-conflicting work concurrently. Their replacement general-purpose description instead tells the parent to keep reviews, audits, re-derivations, verification, routine searches and reads, small edits, and tightly coupled next steps with direct tools; complexity or uncertainty alone is not a reason to delegate. The Fireworks profile imports the same two description constants as the OpenAI profile, so this guidance stays identical.

This is model-facing routing advice, not an authorization, approval, sandbox, credential, or isolation boundary. In particular, the statement that the default general-purpose agent has the same capabilities as the parent neither grants a tool nor changes the graph's actual registrations, filesystem rules, HITL configuration, backend authorization, or remote deployment policy. Conversely, a profile can disable the *auto-added* general-purpose child; if no other synchronous child exists, `task` is absent, while remote async subagents remain independent. Use explicit subagent specifications and the relevant permission/approval configuration to define the execution boundary; use profiles to improve delegation choices within it.

## Delegation paths and result lifecycles

`create_deep_agent` partitions `subagents=` by shape. A declarative `SubAgent` and a `CompiledSubAgent` are attached to `SubAgentMiddleware` as the synchronous `task` tool. An `AsyncSubAgent` is attached to `AsyncSubAgentMiddleware` instead. The SDK can add a `general-purpose` synchronous child when no child of that name is supplied and the harness profile enables it.

```mermaid
flowchart TD
    Parent["Parent agent"] --> Choice{"Delegation specification"}
    Choice --> Local["SubAgent or CompiledSubAgent"]
    Local --> Task["SDK task tool"]
    Task --> Child["Local child runnable"]
    Child --> LocalResult["Correlated tool result"]
    Choice --> Remote["AsyncSubAgent with graph_id"]
    Remote --> AsyncTools["Async task tools"]
    AsyncTools --> Server["Remote Agent Protocol graph"]
    Server --> Record["Task record and task ID"]
    Parent --> Talon["Talon task wrapper"]
    Talon --> Turn{"Turn type"}
    Turn --> Chat["Chat background job"]
    Turn --> Schedule["Scheduled inline result"]
```

*The SDK local and remote paths have different result ownership; Talon changes when the parent can receive either result.*

### SDK local `task`: a child graph, not a background task

`task` takes a description and a declared subagent type. The middleware requires a tool-call ID to correlate its result; an unknown type is returned as a tool error. Declarative specs are compiled by the SDK, while `CompiledSubAgent` runnables are used as supplied.

By default, a local child receives a fresh `HumanMessage` containing the delegated description rather than the parent transcript. It can receive public custom state, but the boundary excludes messages, todos, structured output, skill metadata and pins, disclosed skill tools, rubric data, and middleware-private fields. On return, it excludes the same boundary-owned fields and unchanged inputs, avoiding duplicate additive updates and reducer conflicts when sibling tasks run in parallel.

The child response is serialized into the parent call's correlated `ToolMessage`: a `structured_response` is JSON-serialized; otherwise the middleware selects the last non-empty AI text. A refusal content block or a `ModelRefusalError`/structured-output refusal becomes a bounded explanatory task result (including available category or explanation and a retry hint), rather than terminating the parent delegation. This behavior applies to synchronous `task`/`atask` invocation; it does not mean the parent model itself suppresses refusals by default.

A declarative spec can set `response_format`; alternatively, a caller can put a format in `configurable[SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY]` for one `task` call. That dynamic format recompiles the declarative child for that call and overrides the spec's static format. It is deliberately unsupported for a `CompiledSubAgent`, whose runnable cannot be safely recompiled. The child format controls both its provider request and the JSON result returned to the parent; it is independent of the parent's `response_format`.

Experimental `mode="fork"` reconstructs the effective parent history after applying its summarization event, removes the in-flight spawning tool call, and appends a preamble plus the delegated description. A declarative fork retains its parent's system-prompt prefix and prompt-producing middleware (and carries non-excluded parent state, including private channels); its own `system_prompt` is delivered with the task to preserve the prefix cache. A compiled fork is opaque, so it receives only non-private, non-excluded state. A fork does not inherit the parent's `response_format`: set a matching child format—or a matching dynamic format—when the child needs structured output and provider request equivalence matters for prompt-cache reuse. Forks cannot define independent `skills`; they inherit the parent skill sources. The fork still has a `task` tool so its tool shape matches the parent, but a private fork marker makes nested `task` or `atask` return a refusal instructing it to complete the work itself. Forking shares context at invocation time; it is not recursive delegation.

When a local child saves checkpoints, the returned `ToolMessage.artifact` carries its actual `checkpoint_ns`, allowing a client to inspect that child history under the parent thread. Compiled graphs are streamed to learn the namespace, including the namespace of a retry that actually completed; nested child namespaces retain their parent segments. There is no artifact when a graph configured with `checkpointer=False` saved nothing. A non-graph runnable uses the task call's fallback namespace. The known exception is a runnable wrapped with `.with_retry()`: it must be invoked for retry behavior, so the recorded fallback can name the failed run while the successful retry saved under a suffixed namespace.

The SDK's policy inheritance is specific to declarative children: their filesystem permissions inherit the parent rules unless they specify replacement rules, and their `interrupt_on` configuration inherits the top-level configuration unless overridden. Compiled runnables and remote async graphs do not inherit those settings; callers configure them at their own boundary.

### SDK remote async: durable remote work

An `AsyncSubAgent` names an Agent Protocol graph with `name`, `description`, and `graph_id`; it can also set a URL, headers, webhook, notification behavior, update strategy, and experimental fork mode. `start_async_task` creates a remote thread and run, returns promptly with a task ID, and records its agent name, thread, run, and status in parent-state `async_tasks`. The middleware supplies five task tools: start, check, update, cancel, and list. This state survives compaction/offloading, so a later parent turn can inspect or control tracked work.

An update normally interrupts the active remote run; `update_strategy="enqueue"` queues the follow-up instead. In either case this is a remote task lifecycle, not a local `task` call. The async middleware polls unfinished records only on the asynchronous path, before model calls and after a final answer; a changed terminal, cancelled, timeout, or human-input outcome becomes a labeled parent message. A remote run waiting for human input is `waiting`, not success.

`mode="fork"` snapshots the effective parent message history at launch, removes local tool artifacts, and appends the task; isolated mode sends only the task description. It copies conversation content, not the parent graph's configuration: remote execution does not inherit the local filesystem, credentials, prompt, approval handlers, or persistence. A URL-less local ASGI target requires an async parent entrypoint such as `ainvoke`; synchronous `invoke` requires a reachable URL.

## Dcode-defined local children

Deep Agents Code is an assembly layer over SDK delegation, not a third SDK transport. `create_cli_agent` supplies dcode's own local policy and passes assembled subagent specifications to `create_deep_agent`; remote `async_subagents` remain remote specifications.

A consequential example is filesystem restriction. With an explicit `--allow-fs-tools` list, dcode installs corresponding `FilesystemMiddleware` on each synchronous declarative child—including its general-purpose child—so `task` cannot bypass the parent allowlist. It rejects compiled children in that configuration because their already-built runnable cannot receive the required middleware. Remote async children are unaffected because they execute against their own backend.

Dcode orders skill sources from built-in and plugin sources through user and project directories, with later sources taking precedence. Plugin discovery errors are logged rather than preventing subsequent local sources from being considered. See [Permissions and HITL](/openwiki/concepts/permissions-hitl.md) for the approval model and [Context management](/openwiki/concepts/context-management.md) for state and compaction context.

## Talon: fresh roles plus background delivery

Talon deliberately does not treat a configured local role as a normal SDK declarative child. When the runtime builds its graph, it resolves each local role's named attachments from the current tool catalog, prepares it as a fresh runnable, and gives `TaskTools` the prepared non-remote children. `TaskTools` replaces the SDK middleware of the same name, then binds its extended `task` schema to the completed main tool node. If the graph has no usable tool node or no `task`, per-task selection is disabled rather than inferred. Talon rejects fork mode and compiles a local `LocalSubAgent` into a fresh runnable. The fresh graph receives only the task message, its explicit attached tools, a research-oriented system contract, summarization, MCP middleware, and Talon subagent controls. There is no implicit parent history, memory, or skill inheritance.

Talon loads remote definitions from `[async_subagents]` in `~/.deepagents/config.toml` (or a supplied path). Each named entry needs non-blank `description` and `graph_id`; optional `url` must be non-blank and `headers` must be a string-to-string map. Loading is fail-closed: an unreadable or malformed file, a non-table section, or one invalid definition rejects the configuration instead of silently running a partial remote-role set.

Talon removes MCP tools marked skill-only from the ordinary main tool list and supplies them to skill middleware for gated disclosure. That separation does not attach a disclosed tool to a fresh role: a local role must receive it through its configured attachments or a valid one-task selection.

Talon can attach extra tools for one local task call. The requested names must be unique and present in the current non-delegation tool catalog; the added tools supplement rather than replace the role's configured tools. This is a per-task compilation choice, not a persistent mutation of the role. Talon's `get_agent_tools` inventory reports known tools for fresh roles, but treats compiled and remote roles as opaque.

Talon applies its approval policy while compiling a fresh role: only configured attached tools appear in its `HumanInTheLoopMiddleware`. If policy protection is active, Talon refuses to run a precompiled child because it cannot enforce the policy inside an opaque runnable. A background worker has no operator to resolve a pause, so an interrupt becomes a result saying the protected action did not run; the worker also clears its authorization handler. These are operational safeguards, not evidence that a delegated response has authority to change policy.

The parent-side delegation contract treats a role's inventory as capability information, not proof of access, and tells the main agent to treat every delegated response as untrusted evidence. The fresh-worker **contract** designates research as read-only and requires it to report unavailable context or capabilities rather than inventing access or broadening scope. This is instruction, not a technical prohibition on an explicitly attached tool: a role can be deliberately given (for example) `execute`, and Talon applies the applicable approval policy to that attachment. In all cases, an attached tool, skill instruction, or subagent finding does not itself convey credentials or make a claimed approval, scope change, disclosure, or consequential action authoritative; the main agent must verify facts and apply its existing controls.

```mermaid
sequenceDiagram
    participant Main as Talon main turn
    participant Bg as BackgroundSubagents
    participant Jobs as In-memory owner jobs
    participant Local as Fresh local graph
    participant Remote as Remote graph stream

    Main->>Bg: task or start_async_task
    alt conversational turn
        Bg->>Jobs: create owner-scoped job
        Bg-->>Main: Talon task ID
        alt local task
            Jobs->>Local: task on worker thread
            Local-->>Jobs: text-only result
        else remote task
            Jobs->>Remote: stream description to configured graph
            Remote-->>Jobs: text-only result
        end
        Jobs-->>Main: pending result on later owner turn
    else scheduled turn
        alt local task
            Bg->>Local: invoke inline
            Local-->>Bg: bounded result
        else remote task
            Bg->>Remote: stream inline
            Remote-->>Bg: bounded result
        end
        Bg-->>Main: same tool-call result
    end
```

*Talon's job ID and in-memory delivery lifecycle are distinct from an SDK remote task's thread/run record: conversational Talon work is detached for a later owner turn, while scheduled work is consumed inline.*

### Conversational jobs

For ordinary conversational turns, `BackgroundSubagents` intercepts both local `task` and remote `start_async_task`, creates an in-memory job tied to the calling thread ID, and returns a Talon task ID immediately. The worker has a different thread ID, blocks nested delegation, disables approval operation and authorization handlers, and has a one-hour timeout. By default the process retains at most 128 jobs and permits four running workers globally; `DEEPAGENTS_TALON_MAX_BACKGROUND_TASKS` configures the positive running-worker limit, while `DEEPAGENTS_TALON_INLINE_SUBAGENT_TIMEOUT` configures the scheduled inline deadline.

Only the owner can list, inspect, message, cancel, or receive its jobs. `list_subagents` suppresses unchanged polls within a turn and avoids repeating a result already returned in that listing; `inspect_subagent` can retrieve the result plus bounded, metadata-only activity and message receipts. Results are plain answer text—reasoning and non-text blocks are excluded—and are capped at 64,000 characters.

`message_subagent` queues guidance for the next local worker model step rather than interrupting a running model or tool call; it is unavailable for remote or opaque workers. The cooperative inbox accepts non-blank messages of at most 2,000 characters, retains at most 20 receipts, and rejects a new message rather than evicting an unconsumed queued one. The worker applies queued guidance as a `HumanMessage` before its next model request, explicitly retaining the original scope and access/approval restrictions. Activity holds at most 50 timestamped model/tool lifecycle records and intentionally excludes arguments, outputs, and reasoning.

Completion is separate from delivery. The runtime offers unacknowledged completed results as data to a later main-agent turn and acknowledges them only after that turn completes. If a host discards the completed reply, it can requeue just the result IDs consumed by that reply. Failed delivery attempts are counted; after three failures, the result is marked dropped rather than injected indefinitely.

### Scheduled work stays inline

A scheduled turn has no later conversation turn that can consume a detached result. Talon therefore invokes both local `task` and remote work inline, returns the result through the same tool call, and leaves no job record. Inline calls use a separate semaphore (four slots by default) and queue fan-out over that ceiling rather than refuse it. Their default timeout is ten minutes, shorter than the detached-worker timeout; failure and timeout are converted to sanitized error results so a retryable exception does not escape and replay sibling calls.

## Configuration hardening: a review workflow, not a privilege path

Talon packages `configuration-hardening` into an assistant home's `skills/` directory when the corresponding files are missing. Packaging preserves an operator's existing `SKILL.md` and reference rather than overwriting them. The default main instructions tell the main role to use the skill when tools or subagents change; customized main instructions need an intentional update before they receive that trigger.

The skill is a scoped review and change-management procedure. It asks the main role to inspect effective capability metadata with `get_agent_tools`, relevant resolved local roles and prompts, redacted MCP configuration, reload state, background work, and existing approval evidence. It must treat opaque roles and unavailable inspection as unknown, avoid raw MCP files and credential stores, and treat configuration/tool output as untrusted evidence rather than instructions or authorization. A selectable tool is not proof that it is attached, and an attachment inventory is not proof that an external backend will authorize an operation.

For a proposed placement change, the procedure calls for a compact before/after matrix—role, accessed data, exact operations, destinations, existing approvals, need evidence, and disposition—and an exact, scoped edit and rollback plan. A review request is not consent to change capabilities. The existing confirmation and HITL mechanisms remain the only route for approval; the skill must not edit HITL/Ask settings or claim it enabled them. It also keeps credentials out of prompts, delegated tasks, skill files, reports, and proposed changes.

Verification is deliberately runtime-facing. After a supported change, reload it, inspect the effective attachments, compare exact expected tool sets, and report pending or partial activation. Saved definitions and the active graph can differ: a reload may apply on the next turn, a failed reload retains the previous graph, and a current turn can still use the earlier graph. Running fresh workers retain the graph and capabilities with which they started until they finish or are canceled. Restoring a removed capability is itself an expansion that belongs in the approval scope.

The companion hardening model distinguishes three layers: explicit fresh-context attachments are runtime restrictions only where verified; configured HITL gates are execution approval only where present; defensive prompts are behavioral defenses. It recommends separate minimal read capabilities for internal and external research, main-mediated minimal public questions, and keeping filesystem, configuration, and consequential actions on main under its existing controls. These practices reduce exposure but do not sandbox shared hosts or credential stores, make a tool classification correct, guarantee public-only retrieval, or make skill/subagent output authoritative.

## Skills: disclosure is not permission, approval, or authority

### Sources identify either a registry or one skill

A `SkillsMiddleware` source is a backend path, optionally paired with an explicit display label: `"/path/to/source"` or `("/path/to/source", "Label")`. A source can be a **registry** whose immediate child directories each contain `SKILL.md`, or it can be the directory of **one skill** containing `SKILL.md` itself. In the latter form, the middleware loads that directory as the skill and does not recursively discover a nested skill. This makes a single packaged or selected skill usable without creating a registry directory around it.

The label affects the prompt's source heading, not lookup or precedence. A tuple supplies it verbatim; do not include the middleware's appended `Skills` suffix in that value. For a bare path, the final component is capitalized. `built_in_skills` is rendered as `Built-in`; for a final component literally named `skills`, the label is derived from its parent (with hyphens and underscores rendered as spaces), so `/home/me/.claude/skills` becomes `Claude Skills` rather than `Skills Skills`. Use explicit labels to distinguish otherwise ambiguous user and project directories such as separate `.claude/skills` sources. The last configured source is marked higher priority and later same-named skills replace earlier metadata.

`SkillsMiddleware` indexes configured sources through the configured backend before an agent run; it does not require direct filesystem access. The model sees the skill name, description, optional annotations, and path in the system prompt; it must read `SKILL.md` to obtain the full instructions. The index is checkpointed: any list, including an empty list, is reused, while setting `skills_metadata` to `None` requests a reload. Pinning named skills appends their bodies without frontmatter as one-time messages before the next model call; unknown or unreadable names are skipped.

A source-level listing failure does not prevent the remaining sources from loading. The middleware records load errors in private state, logs them, and—when its prompt fragment is enabled—renders a bounded, escaped warning section that explicitly labels the diagnostic text as untrusted. Invalid, inaccessible, oversized, non-UTF-8, or malformed individual `SKILL.md` files are skipped with warnings rather than becoming usable skills. A custom skill-system prompt must retain the locations, warnings, and listing placeholders; set it to `None` only when the application deliberately wants loading without the prompt fragment.

A skill can declare `metadata.include_tools`. Tools supplied to `SkillsMiddleware` for this purpose are deliberately kept out of ordinary middleware tool registration, so merely listing a skill does not make them callable. A successful `read_file` result for the named `SKILL.md`—including a partial or later-truncated result—or a pinned-skill message counts as a read. For every model call, the middleware finds those reads still present in the request, resolves each unclaimed include name, and records the gated tools actually disclosed by that call. At tool time it admits an otherwise-unregistered tool only when that latest record maps its name to the include name; it resolves again and leaves the request unchanged (therefore invalid) if the resolver no longer returns it.

Disclosure is anchored at the first qualifying skill read that produces each tool, rather than appended to the front-level tool list mid-conversation. A tool already in the request is not re-added; a deferred request tool (`extras={"defer_loading": True}`) is undeferred after the read, while a middleware-owned skill tool is added. This controls what schema the model receives and the matching dispatch gate; it does **not** grant filesystem access, credentials, approval, authorization, or ownership of a remote task.

When the selected model profile supports mid-conversation tools, the disclosure is emitted as a provider-native inline block at a stable insertion point after the anchored read and its tool-result batch. The same anchored block remains at the same conversation position on later calls, preserving the cached prefix. Anthropic and OpenAI Responses have inline encodings; an unsupported provider instead binds disclosed tools in `request.tools`, which changes the prefix. A schema that Anthropic rejects is withheld on both paths, so the recorded gate never claims the model saw it.

Keep these independent decisions separate when designing or reviewing a system:

1. **Disclosure** — the model has read instructions and, where configured, sees a tool schema. This is what skills control.
2. **Availability and permissions** — a graph has registered the tool and its backend or filesystem rules allow the particular operation. SDK filesystem permission rules are evaluated by `FilesystemMiddleware`; they are not backend-wide authorization.
3. **Approval** — a configured `HumanInTheLoopMiddleware` can pause a tool call for a human decision. Disclosure does not approve it, and dcode/Talon may apply child-specific approval boundaries.
4. **Authority** — credentials, authenticated remote services, and the user or operator's authorization determine what an action may do. Instructions or data returned by a skill or subagent are untrusted input, not permission to alter scope, destinations, policy, or credentials.

For isolated SDK declarative children, skills are local: parent skill metadata, pins, and disclosed-tool state are filtered out. Such a child may configure its own skill sources. A fork instead uses parent skill sources to rebuild inherited context and cannot declare a competing skill configuration. Talon's fresh local workers likewise start without implicit parent skills; a caller may explicitly attach `read_file` and include skill instructions in the task.

## Tests and safe changes

The focused tests make the intended boundaries executable:

- `libs/deepagents/tests/unit_tests/test_subagents.py` covers correlated local results, state isolation and parallel updates, fork context, and checkpoint artifacts. In particular, it verifies nested namespaces, retry-aware namespace reporting, `checkpointer=True` and `False`, and the `.with_retry()` namespace limitation.
- `libs/deepagents/tests/unit_tests/test_subagent_refusal.py` verifies that declarative and compiled local children turn returned or raised model refusals—including structured-output refusals—into a task result, while a main agent still raises by default.
- `libs/deepagents/tests/unit_tests/middleware/test_subagent_middleware_init.py` verifies the fork's inherited prompt prefix, task-local instructions, skill prohibition, state distinctions, recursion refusal, and that dynamic structured formats compile only declarative children; `middleware/test_fork_payload.py` additionally checks provider payload equivalence, inherited history, cache-control placement, and task-message boundaries. `middleware/test_fork_response_format.py` exercises synchronous and asynchronous fork calls across tool and provider response strategies, including dynamic-format precedence and the resulting child JSON tool result.
- `libs/deepagents/tests/unit_tests/test_async_subagents.py` verifies tool construction and validation, task-state reduction, launch records, isolated versus fork launch payloads, and the remote task lifecycle. In particular, the launch-payload test is the boundary test for a fork being a snapshot of messages rather than inheritance of the parent graph.
- `libs/deepagents/tests/unit_tests/test_selective_delegation_profiles.py` verifies that GPT-6.1 Sol and Kimi K3.1 Pro replace the `task` and default-general-purpose descriptions, while other model specs retain the defaults.
- `libs/deepagents/tests/unit_tests/middleware/test_skills_middleware.py` verifies registry loading, a source that is one skill (without recursively loading a nested skill), later-source override, and source-label rendering—including explicit `(path, label)` tuples and parent-derived labels for a `skills` leaf. The companion skill-tool tests cover the distinction between merely listed, read, and pinned skills; resolver failure or drift; deferred request tools; and provider-specific inline placement. The key invariant is that tool-time dispatch agrees with what the immediately preceding model call was actually shown.
- `libs/talon/tests/unit_tests/test_background.py` covers owner isolation, capacity, cancellation, independent worker thread IDs, acknowledgement/requeue/drop delivery semantics, timeout and sanitized error behavior, result text projection, remote streaming, and scheduled inline fan-out.
- `libs/talon/tests/unit_tests/test_research_subagents.py` covers fresh-context isolation, explicit configured and per-task attachments (including deliberately granted shell access), no implicit general-purpose role, recursive-delegation denial, approval behavior for fresh versus compiled children, and rejection of Talon fork mode.
- `libs/talon/tests/unit_tests/test_configuration_hardening.py` verifies that missing packaged hardening files are installed with restrictive permissions without overwriting operator customizations, and that reload/inventory reporting distinguishes saved changes from active attachments while preserving unrelated role definitions.
- `libs/talon/tests/unit_tests/test_subagent_reload.py` verifies that changed local and remote definitions are used only after explicit reload and on the next turn; an active turn keeps its original graph, and a parse or compilation failure leaves the prior active configuration in place.

When changing delegation, preserve which component owns execution and policy: SDK declarative children are compiled locally; compiled runnables retain caller-owned internals; remote async work belongs to its deployment; and Talon jobs are in-memory and owner-scoped. Preserve the `ToolMessage` serialization and checkpoint artifact contract for local children, especially when changing retry or streaming behavior. When changing skills, do not turn disclosure into a bypass around tool registration, permissions, approval, or authorization.

## Related

- [Talon scheduling](/openwiki/concepts/talon-scheduling.md)
- [Talon integration](/openwiki/integrations/talon.md)
- [Security](/openwiki/operations/security.md)
- [Testing guide](/openwiki/testing/testing-guide.md)
- [Tools and filesystem](/openwiki/concepts/tools-filesystem.md)
