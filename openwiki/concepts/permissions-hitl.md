---
type: access-control concept
title: Permissions and Human-in-the-Loop Controls
description: Distinguishes Deep Agents filesystem policy and HITL review from backend authority, Talon's exact-name approval snapshots and operator decisions, and remote async-subagent approval boundaries.
tags: [permissions, human-in-the-loop, filesystem, backends, subagents, security]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-05106e66a949150d557266a2
    resource: repo://libs/code/deepagents_code/agent.py
  - id: openwiki-source-a9143c1c174362216a1cfa2c
    resource: repo://libs/code/deepagents_code/approval_mode.py
  - id: openwiki-source-ecf20e7a2684ba0d2ae7d701
    resource: repo://libs/code/deepagents_code/client/non_interactive.py
  - id: openwiki-source-b93533cac55718d75277d1cf
    resource: repo://libs/deepagents/deepagents/_excluded_middleware.py
  - id: openwiki-source-e483ff4cfd25918c8107d575
    resource: repo://libs/deepagents/deepagents/backends/filesystem.py
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-0fb4155c19dd248acd3ffe4f
    resource: repo://libs/deepagents/deepagents/middleware/_fs_interrupt.py
  - id: openwiki-source-e51c4102234507d1529a2440
    resource: repo://libs/deepagents/deepagents/middleware/async_subagents.py
  - id: openwiki-source-fed4b84a38685f37e58018c5
    resource: repo://libs/deepagents/deepagents/middleware/filesystem.py
  - id: openwiki-source-114a1c7a58992fa867a94ef0
    resource: repo://libs/deepagents/deepagents/middleware/subagents.py
  - id: openwiki-source-851e3a9c96663d8db5ca3dec
    resource: repo://libs/deepagents/tests/unit_tests/test_permissions.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-267468fe937003d4716fe6c2
    resource: repo://libs/talon/deepagents_talon/tool_approvals.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Permissions and Human-in-the-Loop Controls

Deep Agents deliberately separates **denial**, **review**, and **backend authority**. `FilesystemMiddleware` applies configured filesystem policy to its built-in tools. A `deny` stops that tool call before the backend operation; an `interrupt` is compiled into a `HumanInTheLoopMiddleware` predicate that pauses the graph for a human decision. The backend remains the component that actually reads, writes, searches, or executes. Consequently, filesystem permissions are not a universal ACL for direct backend callers or unrelated tools, and approving a call does not override a later deny check.

Talon adds two different controls above that SDK mechanism. Its persisted approval policy selects **exact tool names** that should cause an approve-or-reject interrupt; it is neither a path policy nor an authorization decision. When an enabled call interrupts, the runtime asks the originating channel's approval handler, and the host accepts a response only from the operator who initiated that run. The separate operator-context flag authorizes changes to the persisted policy; it does not automatically approve a tool call.

For filesystem-backed routes, both the requested virtual path and its symlink-resolved target matter. This prevents a configured rule from being bypassed via an alias, but it is not a replacement for backend containment, operating-system permissions, or deployment isolation. See [Backends](/openwiki/concepts/backends.md), [Tool Surface and Filesystem Policy](/openwiki/concepts/tools-filesystem.md), [Subagents and Skills](/openwiki/concepts/subagents-skills.md), [Talon Channel Admission](/openwiki/concepts/talon-channel-admission.md), [MCP](/openwiki/integrations/mcp.md), and [Security](/openwiki/operations/security.md).

## Four boundaries, not one permission system

| Control | Selects or enforces | Decision semantics | Important limit |
| --- | --- | --- | --- |
| `FilesystemPermission` | Built-in filesystem tool paths and `read`/`write` operations | Ordered `allow`, `deny`, or `interrupt` rule lookup | It is middleware enforcement, not a backend-wide ACL or execute policy. |
| `HumanInTheLoopMiddleware` | A graph's configured or generated tool calls | Human may approve, edit, reject, or respond for generated filesystem entries | Removing the middleware removes review; it does not remove filesystem deny checks. |
| Talon `ApprovalSnapshot` | Exact enabled tool names | Enabled names create approve-or-reject interrupts; absent and `false` names do not | A saved policy is a later-invocation graph configuration, not a grant for the current invocation. |
| Talon channel operator | A pending Talon approval request | The originating operator can approve or reject the interrupted action batch | Cron, background delivery, and a missing approval handler fail closed to rejection. |
| Remote `AsyncSubAgent` | Its own remote thread and graph | The child runtime owns its own interruption and response | The parent can observe waiting state but cannot answer or approve the child request. |

## SDK filesystem rules and enforcement boundary

A `FilesystemPermission` specifies `read` and/or `write`, absolute glob `paths`, and an `allow`, `deny`, or `interrupt` `mode`. Rules are evaluated in declaration order: the first matching rule wins, and an unmatched access is allowed. Patterns must start with `/`; `..` is invalid and `~` is unsupported.

The middleware applies the policy to its filesystem tools: `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, and `grep`. It validates the tool path, performs the denial check, then calls the configured backend only if allowed. It also post-filters backend listings, glob matches, and grep matches so a denied result is not disclosed. `execute` is not an operation covered by this permission model. When an execution-capable backend is used, nonempty permissions are rejected unless every pattern is scoped to a `CompositeBackend` route; that route restriction does not add execute control.

```mermaid
flowchart TD
    Review["Generated HITL predicate"] --> Gate{"Interrupt rule matches"}
    Gate -->|"No"| Call["Filesystem tool call"]
    Gate -->|"Yes, approved or edited"| Call
    Gate -->|"Rejected or response"| Halt["No tool execution"]
    Call --> Validate["Validate requested path"]
    Validate --> Check["Check requested and resolved target"]
    Check --> Denied{"A candidate is denied"}
    Denied -->|"Yes"| Error["Return permission error"]
    Denied -->|"No"| Backend["Configured backend operation"]
    Backend --> Filter["Filter returned denied or out-of-scope results"]
```

*Review happens before the tool. The tool's denial check runs again before the backend call; review never grants backend authority.*

### Resolved targets and recursive deletion

For a `FilesystemBackend`, including one selected through a `CompositeBackend` route, permission code resolves a requested path through symlinks and evaluates the resulting target as well. A deny on either candidate stops the call. A resolution failure is also an error rather than permission to proceed. Composite routing preserves the route prefix when reconstructing the resolved virtual path. `FilesystemBackend` itself enforces its virtual-root containment when `virtual_mode=True`; with `virtual_mode=False`, absolute paths and traversal can escape its configured root, so use it only for trusted local workflows.

`delete` has an additional conservative guard. If a target may have descendants, it refuses deletion whenever a write-deny glob can overlap the target subtree, including a denied ancestor or descendant. This is intentionally stricter than an ordinary exact-path, first-match decision and avoids recursively removing protected children.

## Interrupt rules and bulk operations

At graph assembly, `create_deep_agent` turns interrupt-mode filesystem rules into per-tool `HumanInTheLoopMiddleware` entries. Read rules register `ls`, `read_file`, `glob`, and `grep`; write rules register `write_file`, `edit_file`, and `delete`. Generated entries allow `approve`, `edit`, `reject`, and `respond`. Caller-provided `interrupt_on` entries can replace a generated entry for the same tool, but cannot make a denied backend operation executable.

Exact-path predicates normalize the supplied path and, when a backend is available, also consider its resolved target. They request review only when an interrupt decision is present and no candidate is denied. Thus a deny wins over an interrupt even where the requested alias and target match different rules.

Bulk tools are necessarily conservative. `ls`, `glob`, `grep`, and `delete` pause if their reachable subtree could overlap an interrupt rule's literal glob anchor. A missing bulk path and current-directory aliases such as `.`, `./`, and `/.` are treated as the accessible root. `glob` also examines its pattern: an absolute pattern has its own search root, while a relative pattern containing `..` cannot be localized and is reviewed. An unanchored rule such as `/**/secrets` anchors at `/`, so it can review every relevant bulk call.

Bulk result filtering preserves the boundary established by that review. Denied results are always removed. Interrupt-mode results reached within the roots covered by the current bulk call remain available after the human approved the call. However, if a backend search returns a path or resolved target that needs interrupt approval **outside** those roots—such as an alias discovered below an otherwise unreviewed search root—the middleware drops it rather than leaking content that was not covered by the interrupt. This filtering is a result-disclosure safeguard; it does not retroactively approve or deny the backend's search operation.

## Graph composition and child boundaries

Declarative local `SubAgent` specifications inherit parent `permissions` and top-level `interrupt_on` only when those fields are omitted. An explicit value, including `[]` or an empty mapping, replaces the inherited value. The automatically added general-purpose subagent gets the parent-effective settings as well. Compiled subagents and remote `AsyncSubAgent` graphs are separately assembled policy boundaries and must be configured independently.

Harness-profile exclusions run after stack assembly. `FilesystemMiddleware` and `SubAgentMiddleware` are protected scaffolding, whereas `HumanInTheLoopMiddleware` can be excluded. Removing HITL removes generated and caller-configured review in that graph, but does not remove filesystem deny checks inside the filesystem tools. Invalid, unmatched, ambiguous, or protected exclusions fail graph assembly.

## CLI and headless approval handling

Deep Agents Code has an additional product-level approval layer for its gated tools. Its interactive policy has `manual`, classifier-backed `auto`, and unrestricted `yolo` modes. Invalid values normalize to `manual`; the mode cycle can omit Auto when it is ineligible (for example, a remote sandbox) and omit YOLO when the organization or user disables its switcher. Entering YOLO still requires an explicit acknowledgement of the current warning policy, even if the recurring notification is suppressed.

At graph routing time, the approval mode is resolved from trusted run context and, for typed autonomous modes, a validated per-thread Store key (a SHA-256-derived key, not the raw thread ID). Missing, malformed, mismatched, or unreadable live-mode data fails closed to manual approval. `AsyncApprovalHITLMiddleware` rereads that mode after the model response and passes its decision through a transient, process-local marker rather than checkpointed graph state, so serialized state cannot forge autonomous routing. YOLO bypasses the gated-tool interrupt; Auto bypasses it only where that graph is eligible, while manual continues to interrupt.

In headless non-interactive execution, the client records validated HITL requests by interrupt ID, builds decisions, and resumes the graph with `Command(resume=...)`. Malformed approval payloads are rejected. The resume loop is bounded (50 turns by default, or `--max-turns`) to prevent repeated rejected calls from running indefinitely. By default, non-interactive operation auto-approves when shell use is disabled or unrestricted; with a restrictive shell allow-list it gates shell execution, and permission hooks can force calls through the client approval path.

## Remote async children: visibility is not approval authority

An `AsyncSubAgent` starts an independent remote Agent Protocol thread and run while recording task/thread/run information in the parent task registry. An interrupted child is surfaced as a waiting task, but the pending request belongs to the child thread: the user must answer it there and the parent cannot approve it. Updating creates a new child run under the configured interrupt or enqueue strategy; either can drop a pending child human request rather than answer it. Cancelling a waiting task marks the registry task cancelled without cancelling the paused child run.

Treat this as a deployment boundary as well as a UX boundary: the child may use its own system prompt and tools, and it must be configured with its own permissions and HITL behavior. Do not represent a parent-side task update or cancellation as a response to the child's human request.

## Talon: persisted policy, invocation snapshot, and operator decision

Talon's tool approval policy is distinct from filesystem paths. It stores an exact-name boolean map in a bounded regular JSON file opened without following symlinks. Enabled names become approve-or-reject HITL entries; omitted or `false` names are not prompted. The defaults are materialized only when the file is missing. Updates use a locked byte-revision compare-and-swap, so a stale editor receives a conflict rather than silently overwriting a newer policy.

At startup Talon loads a snapshot to build its graph. Before an invocation, it reads the file again and rebuilds the graph if its immutable byte revision changed. The invocation binds that loaded snapshot in `ACTIVE_APPROVALS`; `get_tool_approvals` can therefore show a persisted revision that differs from the active revision, and a successful update reports availability on the next invocation. This prevents a tool from disabling its own review in the graph already executing.

The `update_tool_approvals` tool may persist changes only when both an active approval snapshot and an operator context are present. The runtime grants that context only when request metadata explicitly marks `tool_approval_operator` true and the turn is neither cron nor background delivery. A `false` policy value disables prompting; it does not confer that operator authorization.

When an enabled name interrupts, Talon validates resumable interrupt IDs and action-request payloads, batches the action requests into a `ToolApprovalRequest`, and calls the request's `approval_handler`. An approval produces an approve decision for every action in that batch; a rejection produces reject decisions. Cron, background-delivery, and missing-handler cases are auto-denied. The host records the pending request by agent conversation and sends the prompt to the original channel; it rejects replies from a different sender, so only the initiating operator can resolve it.

## Operational guidance and focused tests

- Use `deny` for actions that must not pass through the built-in filesystem tools. Use `interrupt` for per-call review, not as a durable access-control boundary.
- Treat `FilesystemBackend` configuration as security-critical. Prefer a sandboxed or state/store backend in service deployments; `virtual_mode` is path containment, not process isolation.
- Test aliases as well as their targets. For bulk tools, cover pathless calls, `.` aliases, absolute glob patterns, traversal-bearing relative patterns, and results which escape the initially reviewed search scope.
- Configure each executable graph. Only declarative local subagents inherit omitted policy fields; remote and compiled children do not.
- Do not try to resolve an async child's pending approval from its parent task tools; direct the user to the child thread.
- For Talon, test the policy snapshot separately from the channel decision: policy changes should affect a new invocation, stale revisions should conflict, and scheduled/background turns should reject rather than wait for a person.
- Focused permission tests cover ordered matching, resolved-target denies and interrupt routing, composite routes, recursive delete overlap, bulk predicate bypass cases, and removal of results that need review outside the covered bulk scope.
