---
type: implementation workflow
title: Build a Deep Agent
description: Assemble a Deep Agents graph from SDK options through backend, profile, skills, middleware, permission, and subagent boundaries, then validate its observable behavior with focused tests.
tags: [deepagents, agent-construction, middleware, backends, skills, permissions, testing]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-b93533cac55718d75277d1cf
    resource: repo://libs/deepagents/deepagents/_excluded_middleware.py
  - id: openwiki-source-d4463137befa776cd47750d4
    resource: repo://libs/deepagents/deepagents/backends/sandbox.py
  - id: openwiki-source-07f9eac13e71bcbdb4e6994b
    resource: repo://libs/deepagents/deepagents/backends/state.py
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-7a16b9a53a07e882b7305459
    resource: repo://libs/deepagents/deepagents/middleware/_prompt_caching.py
  - id: openwiki-source-fed4b84a38685f37e58018c5
    resource: repo://libs/deepagents/deepagents/middleware/filesystem.py
  - id: openwiki-source-66cf9d0832d3cb55bec2b5ed
    resource: repo://libs/deepagents/deepagents/middleware/skills.py
  - id: openwiki-source-114a1c7a58992fa867a94ef0
    resource: repo://libs/deepagents/deepagents/middleware/subagents.py
  - id: openwiki-source-0f308f1610986e2f3ed6d53c
    resource: repo://libs/deepagents/Makefile
  - id: openwiki-source-e05fd90c9d31b1aafef834ba
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_fork_response_format.py
  - id: openwiki-source-454da083c2cc29febd156c7e
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_subagent_middleware_init.py
  - id: openwiki-source-10e4084b6aa57e5cc82620b3
    resource: repo://libs/deepagents/tests/unit_tests/test_end_to_end.py
  - id: openwiki-source-6d183faf1a4bc5a5ba451aba
    resource: repo://libs/deepagents/tests/unit_tests/test_graph.py
  - id: openwiki-source-851e3a9c96663d8db5ca3dec
    resource: repo://libs/deepagents/tests/unit_tests/test_permissions.py
  - id: openwiki-source-917b61d56e652536ba962f3a
    resource: repo://libs/deepagents/tests/unit_tests/test_subagent_refusal.py
  - id: openwiki-source-ca8183c87e6002c442ee2d62
    resource: repo://libs/deepagents/tests/unit_tests/test_subagents.py
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Build a Deep Agent

`create_deep_agent` is the integration entry point: it resolves the model and harness profile, binds a backend, turns subagent declarations into tools, constructs the middleware stack, and returns a configured LangGraph application. Treat its inputs as one construction contract—`backend`, `permissions`, `skills`, `subagents`, `middleware`, and profile settings affect the same compiled graph.

See [SDK construction and execution](/openwiki/architecture/sdk-construction-execution.md), [SDK Middleware Assembly](/openwiki/architecture/middleware-stack.md), [backends](/openwiki/concepts/backends.md), [subagents and skills](/openwiki/concepts/subagents-skills.md), [permissions and HITL](/openwiki/concepts/permissions-hitl.md), and the [testing guide](/openwiki/testing/testing-guide.md).

## 1. Set the model, backend, and input boundary

Pass either a `provider:model` string or an initialized `BaseChatModel`; explicit models are resolved before the harness profile is selected. `model=None` still falls back to a default model but is deprecated. For `openai:` strings, the builder uses the Responses API by default; initialize the model yourself to use Chat Completions or change Responses data-retention settings.

With no `backend`, the builder makes a `StateBackend`. Its files live in graph `files` state, so they can persist with a checkpointed thread but do not cross threads, and callers must seed them through graph execution rather than invoking the backend directly.

```python
from deepagents import create_deep_agent
from deepagents.backends import StateBackend

agent = create_deep_agent(
    model="openai:gpt-5.5",
    backend=StateBackend(),
    tools=[my_application_tool],
    system_prompt="You are a careful research assistant.",
)

result = agent.invoke(
    {
        "messages": [{"role": "user", "content": "Investigate this task."}],
        "files": {},
    }
)
```

`tools=` is additive. Filesystem tools, and—when the corresponding capabilities are present—`execute` and `task`, remain available unless a profile excludes or a replacement middleware changes them. `execute` only works with a `SandboxBackendProtocol` backend; otherwise its tool returns an error.

A sandbox is an execution capability, not a permission boundary. `BaseSandbox` derives listing, search, paginated reads, writes, and edits from subclass-provided command execution and file transfer; it explicitly assumes a caller already has the shell authority exposed by `execute()`. It can optionally capture large command output into a sandbox file and return a preview. Do not combine broad filesystem permission rules with a direct sandbox backend: permission enforcement for `execute` is not implemented, so construction rejects such rules. A composite backend may use a sandbox default only when every permission pattern is confined to non-sandbox routes.

## 2. Assemble in the order the graph executes

```mermaid
flowchart TD
    Input["SDK options"] --> Resolve["Resolve model and profile"]
    Resolve --> Backend["Use supplied backend or StateBackend"]
    Backend --> Workers["Classify subagents"]
    Workers --> Sync["Build synchronous task workers"]
    Workers --> Async["Add remote background workers"]
    Sync --> Core["Filesystem task notifier summary patch"]
    Async --> Core
    Core --> Tail["Profile skills cache memory HITL content refusal"]
    Tail --> Filter["Apply profile exclusions"]
    Filter --> Merge["Merge caller middleware"]
    Merge --> Refilter["Reapply exclusions and tool exclusions"]
    Refilter --> Compile["create_agent then graph configuration"]
```

*The builder first prepares workers and the built-in stack, then applies profile filtering and caller extension rules before compiling the graph.*

The main core contains `FilesystemMiddleware`, optional `SubAgentMiddleware`, `_ParentNotifierMiddleware`, summarization, and `PatchToolCallsMiddleware`; `AsyncSubAgentMiddleware` follows when remote specifications exist. The tail contains profile middleware, optional `SkillsMiddleware`, provider prompt-caching middleware, optional memory, optional human approval, unsupported-content handling, and refusal handling. The builder forwards `checkpointer`, `store`, `context_schema`, `response_format`, `cache`, `name`, `debug`, and state schema to `create_agent`, then sets a recursion limit of 9,999.

Middleware passed through `middleware=` is not simply appended. Matching `.name` replaces an assembled middleware in place; a new name is inserted after the core and before the tail. Profile middleware exclusions run both before and after this merge. Exclusions match exact class or exact name and reject protected scaffolding, private names, ambiguity, and unmatched configuration. Tool exclusions run last, so an extension cannot restore an excluded tool.

Provider cache middleware belongs after skills and before memory/HITL. The cache helper always supplies a lazy Anthropic stand-in, and adds Bedrock and Fireworks variants only when their optional integrations are installed. Its class lookup is cached but each built stack receives a fresh instance. `ModelRefusalMiddleware` is after caller middleware, so a caller-provided fallback can recover first; excluding refusal handling leaves the provider response in the graph result.

## 3. Add skills deliberately

Pass `skills` as backend-relative POSIX source paths. A skill is a directory containing `SKILL.md` with YAML frontmatter, and the middleware accesses it only through backend APIs. Sources load in order; a later source with the same skill name wins. `StateBackend` users must include skill files in invocation `files`; a filesystem backend loads from its configured root.

At the start of a thread, `SkillsMiddleware` loads metadata once into private/output-omitted state and adds the skill index to the system prompt. To refresh a changed source, set `skills_metadata` to `None`. To require full instructions on the next model call, add names to `pinned_skills`; the middleware reads each known skill and appends its body without frontmatter as a `HumanMessage`, then clears the pin list. Unknown or unreadable pinned names are skipped.

A skill can list `metadata.include_tools`. Tools given to `SkillsMiddleware` are deliberately not registered globally: reading or pinning a skill discloses its listed tools for that model request and records the disclosure; an undisclosed call remains an invalid tool call. A dynamic resolver must be stable for a name within a thread and async resolvers require `ainvoke`.

`create_deep_agent(skills=...)` places skills after caller and profile middleware so disclosure sees the compacted conversation and the actual selected model, and before prompt caching. General-purpose and forked declarative workers inherit parent skills; a normal declarative worker has no parent skills unless its own specification supplies them. Skills metadata and private disclosure state do not cross a task result boundary.

## 4. Choose the delegation boundary

`subagents` accepts declarative `SubAgent`, pre-built `CompiledSubAgent`, and remote `AsyncSubAgent` forms. The first two are exposed through `task`; remote entries have `graph_id`, are handled by `AsyncSubAgentMiddleware`, and run as background tasks. Unless disabled in the active profile, the builder adds a default synchronous `general-purpose` worker when none has that name. With no synchronous worker, `task` is absent; async workers are independent.

A declarative worker normally runs in isolation with only the delegated description. Experimental `mode="fork"` continues the effective parent conversation and appends the task; nested task calls are refused. Declarative workers inherit parent permission and `interrupt_on` configuration unless their own spec replaces it. Compiled and remote workers retain their own graph configuration.

A task result is a narrow interface, not a parent-state merge. Structured child output is JSON-serialized into the parent `ToolMessage`; otherwise the boundary takes the final non-empty AI text. It removes private/excluded state and attaches a saved child checkpoint namespace as a non-model-visible artifact. Child model refusals become a task-result notice, while other failures still propagate.

Forked workers do not inherit the parent `response_format`. Give the child a format if it must produce structured output. `SUBAGENT_RESPONSE_FORMAT_CONFIG_KEY` dynamically overrides a declarative child's format for one call, but cannot apply to an already compiled worker.

## 5. Define filesystem policy and approval separately

`FilesystemPermission` rules describe filesystem middleware operations, not raw backend authority. They are first-match rules over `read` and `write`, with `allow`, `deny`, and `interrupt` modes; unmatched calls allow. Patterns must be absolute and cannot contain traversal components. On a real filesystem, a denied resolved symlink target also blocks access. Direct backend calls are outside this middleware enforcement.

An interrupt-mode rule produces path-aware `HumanInTheLoopMiddleware` configuration, and an explicit `interrupt_on` also installs HITL. User entries win for the same tool. Use a checkpointer when an approval must survive pause and resume. Keep the defenses distinct:

- the backend owns storage and optional shell execution;
- `FilesystemMiddleware` gates its filesystem tools; and
- HITL pauses selected tool calls for review.

Deletion is stricter than ordinary path operations. A recursive delete is refused without changes when it overlaps any denied write subtree; a confirmed plain-file delete follows ordinary first-match ordering. Generated bulk approval predicates conservatively interrupt pathless calls, current-directory aliases, overlapping protected subtrees, absolute glob patterns, and relative globs that climb outward.

```python
from deepagents.middleware.filesystem import FilesystemPermission

permissions = [
    FilesystemPermission(operations=["read", "write"], paths=["/workspace/**"], mode="allow"),
    FilesystemPermission(operations=["read", "write"], paths=["/secrets/**"], mode="interrupt"),
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]

agent = create_deep_agent(
    model=model,
    backend=backend,
    permissions=permissions,
    interrupt_on={"execute": True},
    checkpointer=checkpointer,
)
```

## 6. Validate the changed contract

Use fake-model end-to-end tests to verify an actual tool loop: scripted model calls should produce expected `ToolMessage` output and final AI response. `test_end_to_end.py` covers default construction, tool binding, filesystem operations, main-agent metadata, and permission behavior across agent invocation. Keep focused suites close to the changed boundary.

| Change | Focused test |
|---|---|
| Builder options, stack order, profile exclusions, prompt cache, and skills placement | `tests/unit_tests/test_graph.py` |
| Basic tool-loop construction, end-to-end permission behavior, routed sandbox permissions, and graph structure | `tests/unit_tests/test_end_to_end.py` |
| Rule validation, first-match checks, symlink protection, recursive deletion, and generated HITL predicates | `tests/unit_tests/test_permissions.py` |
| Sandbox-derived filesystem behavior and output offload | `tests/unit_tests/backends/test_sandbox_backend.py` and `tests/unit_tests/test_local_sandbox_operations.py` |
| Skill parsing/loading, pinning, and gated tool disclosure | `tests/unit_tests/middleware/test_skills_middleware.py`, `test_pinned_skills.py`, and `test_skill_tools.py` |
| Task routing, state isolation, result extraction, and child refusals | `tests/unit_tests/test_subagents.py` and `tests/unit_tests/test_subagent_refusal.py` |

```bash
cd libs/deepagents
uv sync --all-groups
make test TEST_FILE=tests/unit_tests/test_end_to_end.py
make test TEST_FILE=tests/unit_tests/test_permissions.py
make test TEST_FILE=tests/unit_tests/test_graph.py
make test TEST_FILE=tests/unit_tests/test_subagents.py
make lint
```

`make test` uses `uv`'s test dependency group, parallel pytest, coverage, and socket restrictions. `make lint` runs Ruff checking, formatting verification, and `ty`.

## Safe-change checklist

1. Specify the model and backend, and document expected file lifetime and shell authority.
2. Inspect the final middleware order; preserve filesystem and task scaffolding and keep prompt mutations ahead of caching.
3. For skills, seed sources in the selected backend, decide refresh semantics, and test whether a tool should be globally bound or progressively disclosed.
4. Choose isolated, forked, compiled, or remote delegation explicitly; test context, response format, state ownership, and task-result extraction.
5. Treat permissions, HITL, and sandbox execution as separate controls. Do not use broad permission rules with direct sandbox execution.
6. Run the narrow end-to-end, permission, graph, skill, and subagent suites before linting.
