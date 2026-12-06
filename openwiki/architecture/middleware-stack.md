---
type: architecture pattern
title: SDK Middleware Assembly
description: Describes how create_deep_agent resolves model profiles, assembles protected middleware stacks, and applies profile filtering and selective-delegation policy. It also explains profile bootstrap and the supported extension boundaries.
tags: [middleware, deepagents, agent-construction, profiles, subagents]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
sources:
  - id: openwiki-source-b93533cac55718d75277d1cf
    resource: repo://libs/deepagents/deepagents/_excluded_middleware.py
  - id: openwiki-source-50173942904153d619b9ae0d
    resource: repo://libs/deepagents/deepagents/_models.py
  - id: openwiki-source-0fc0e47059e4d07e23e50be2
    resource: repo://libs/deepagents/deepagents/graph.py
  - id: openwiki-source-7a16b9a53a07e882b7305459
    resource: repo://libs/deepagents/deepagents/middleware/_prompt_caching.py
  - id: openwiki-source-421bc4b065189ae1165ca326
    resource: repo://libs/deepagents/deepagents/middleware/_state.py
  - id: openwiki-source-8b1aaf77fc0430fd00711a73
    resource: repo://libs/deepagents/deepagents/middleware/_tool_exclusion.py
  - id: openwiki-source-b27554b5c0e5b26fae2efb38
    resource: repo://libs/deepagents/deepagents/profiles/__init__.py
  - id: openwiki-source-f94d6bc3bb6ebd1565c1732f
    resource: repo://libs/deepagents/deepagents/profiles/_builtin_profiles.py
  - id: openwiki-source-0dca8de9d177b7bd410633ee
    resource: repo://libs/deepagents/deepagents/profiles/harness/_fireworks_kimi_k3p1_pro.py
  - id: openwiki-source-cffbc0c537ca88357cc2d801
    resource: repo://libs/deepagents/deepagents/profiles/harness/_openai_gpt_6_1_sol.py
  - id: openwiki-source-59612eea63cbfafbd628feda
    resource: repo://libs/deepagents/deepagents/profiles/harness/harness_profiles.py
  - id: openwiki-source-6d183faf1a4bc5a5ba451aba
    resource: repo://libs/deepagents/tests/unit_tests/test_graph.py
  - id: openwiki-source-38c26264bf4a1dadb3401e80
    resource: repo://libs/deepagents/tests/unit_tests/test_models.py
  - id: openwiki-source-a53d305b0e8996a372f04276
    resource: repo://libs/deepagents/tests/unit_tests/test_selective_delegation_profiles.py
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# SDK Middleware Assembly

`create_deep_agent()` is the SDK assembly seam. It resolves a string model before choosing its `HarnessProfile`, separates synchronous inline children from remote `AsyncSubAgent` specifications, builds the main and declarative-child middleware stacks, and gives the final main stack to LangChain `create_agent()`. Construction—not request execution—is the concern of this page. For runtime context, skills, filesystem tools, and task behavior, see the linked concept pages below.

A profile has two distinct phases:

- A `ProviderProfile` affects **model construction** when `resolve_model()` turns a string specification into a chat model. It can contribute initialization kwargs, pre-initialization work, and runtime-derived kwargs.
- A `HarnessProfile` affects **agent assembly after a model exists**: prompt overlay, tool descriptions and visibility, middleware, and the automatic `general-purpose` child. Both registries accept provider and `provider:model` keys and merge later registrations additively.

This distinction matters for extensions: client/provider setup belongs in `ProviderProfile`; graph behavior belongs in `HarnessProfile`. A pre-built `BaseChatModel` bypasses model construction, but `create_deep_agent()` still identifies it to select its harness profile.

## Assembly flow and ordering

The final middleware sequence is not a simple append-only list. Profile filtering occurs once before caller middleware is merged and again afterward, preventing a caller entry from restoring a profile-excluded slot.

```mermaid
flowchart TD
    A["Resolve model"] --> B["Resolve HarnessProfile"]
    B --> C["Validate protected exclusions"]
    C --> D["Build child stacks and core"]
    D --> E["Add profile tail"]
    E --> F["Apply profile exclusions"]
    F --> G["Merge caller middleware by name"]
    G --> H["Apply profile exclusions again"]
    H --> I["Append tool exclusions"]
    I --> J["Collect private state keys"]
    J --> K["Verify exclusion coverage"]
    K --> L["Call create_agent"]
    C --> X["ValueError"]
    K --> X
```

Diagram: `create_deep_agent()` builds and filters the stack before compiling the LangChain agent.

### Main stack

The main core is ordered as follows:

1. `FilesystemMiddleware`;
2. `SubAgentMiddleware` when synchronous inline subagents are available;
3. `_ParentNotifierMiddleware`;
4. model-aware summarization middleware;
5. `PatchToolCallsMiddleware`; and
6. `AsyncSubAgentMiddleware` when remote specifications are present.

The profile tail then materializes profile-provided middleware and, when configured, `SkillsMiddleware`, provider prompt-caching middleware, `MemoryMiddleware`, and `HumanInTheLoopMiddleware`. `UnsupportedContentMiddleware` and `ModelRefusalMiddleware` complete the tail. A profile-specific `_ToolExclusionMiddleware` is appended only after filtering and caller merging.

This order is intentional. In particular, `ModelRefusalMiddleware` is after caller middleware, allowing a caller's fallback middleware to handle a refusal first. Tool exclusion is last so it filters tools introduced earlier in request processing. `create_deep_agent()` forwards its graph options—including schemas, response format, checkpointer, store, cache, debug, and name—to `create_agent()`, then configures a high recursion limit and Deep Agents tracing metadata.

### Caller middleware: replacement vs. insertion

`middleware=` is merged by middleware `.name`:

- A caller entry whose name survives in the assembled stack replaces that entry **in place**. If several caller entries target the same name, the final one wins.
- A novel entry is inserted immediately after the surviving core, ahead of profile extras and the remaining tail; novel entries preserve caller order.
- A replacement `FilesystemMiddleware` inherits the configured agent permissions when it has none. Supplying a different non-empty permission set is rejected, so an apparently cosmetic replacement cannot silently change the configured filesystem policy.

Middleware implementing `BackendConsumer` is bound to the selected backend before graph construction. The same binding occurs for declarative-child middleware assembled locally.

## Profile-controlled filtering and protected scaffolding

`HarnessProfile.excluded_middleware` is a subtractive policy over the effective stack. It accepts exact middleware classes at runtime or exact `.name` strings; configuration-file form (`HarnessProfileConfig`) is string-only. Class matching is exact rather than subclass-based. A lazy stand-in may expose `excluded_as` so an exclusion of its public implementation class still applies.

Two members are protected: `FilesystemMiddleware`, which backs built-in file tools and their permission checks, and `SubAgentMiddleware`, which backs synchronous `task` dispatch. A profile cannot exclude either by name or class. To remove the default synchronous `task` tool, disable the automatic general-purpose child and provide no other synchronous child instead of removing its middleware.

The assembler records exclusions across the main stack and the automatic general-purpose stack, then requires every configured exclusion to have matched at least once. An unmatched entry, an attempt to exclude protected scaffolding, or a name exclusion that matches multiple concrete classes in one stack raises `ValueError`. Declarative children validate and verify their own model profile independently; this prevents a child-specific profile from being accidentally treated as main-stack policy.

After the final main stack is selected, the assembler finds fields annotated with `PrivateStateAttr` in the supplied state schema and middleware state schemas. It adds those names to every surviving `SubAgentMiddleware`, including a caller replacement, so normal synchronous delegation does not pass private parent state into a child. If annotation resolution fails, the helper warns and cannot identify private fields from that schema.

## Child-stack boundary

The automatic `general-purpose` child is added unless the resolved profile disables it or the caller already supplies an inline child with that name. If it is disabled and there are no other synchronous children, no `SubAgentMiddleware` or `task` tool is assembled; remote async subagent operations are independent.

Its baseline stack is filesystem, summarization, patching, profile extras, optional skills, provider caching, and refusal handling, followed by the same filtering and final tool exclusion. It inherits only caller middleware that replaces one of its original slots. Novel main-agent middleware is deliberately not propagated to it.

Each declarative `SubAgent` resolves its own model and profile and receives a locally assembled stack. In contrast, `CompiledSubAgent` is already a runnable with its own schema and middleware, while `AsyncSubAgent` is remote and is handled by `AsyncSubAgentMiddleware`; neither is a target for local profile middleware injection. A forked declarative child combines parent caller middleware with its spec middleware, with the spec winning for duplicate names, so it can rebuild inherited prompt behavior without duplicate slots.

## Prompt caching and tool surface

Every locally assembled stack receives a lazy Anthropic prompt-cache adapter. It preserves the public Anthropic middleware name, does nothing for non-Anthropic requests, and imports/delegates to the real integration only for an Anthropic request. Optional Bedrock and Fireworks adapters are appended when their integration package is available. The optional-provider class lookup—including an unavailable result—is cached, but each assembly receives a new middleware instance; unrelated import errors are not hidden.

A profile's `excluded_tools` becomes `_ToolExclusionMiddleware` after custom middleware. It removes matching names from the model request and rejects execution of those names, keeping the advertised and executable tool surface aligned. It is model-facing calibration rather than an authorization boundary; filesystem permissions remain enforced by `FilesystemMiddleware` for its built-in tool calls.

## Built-in profile bootstrap and third-party plugins

Profile registries are lazily bootstrapped on first registry access, rather than when `deepagents.profiles` is imported. The bootstrap directly invokes built-in provider and harness registration functions first, then discovers entry-point registration callables in these groups:

- `deepagents.provider_profiles`
- `deepagents.harness_profiles`

Built-ins are treated differently from plugins. A built-in registration failure propagates and restores both registries to their pre-bootstrap state, because a broken SDK default must be visible. Entry-point enumeration failure is warned about and yields no plugins. A particular third-party entry point that cannot load, is not callable, or raises during registration is logged, warned about, and skipped while other plugins continue. The bootstrap is coordinated across threads: other first readers wait for completion, while same-thread registration re-entry is allowed; successful bootstrap runs once.

Plugins layer on top of built-ins using the registries' additive merge behavior. Plugin order is the metadata order and is not a contract, so plugins should not depend on ordering when they register the same key.

## Selective delegation profiles

The built-in `openai:gpt-6.1-sol` and `fireworks:accounts/fireworks/models/kimi-k3p1-pro` harness profiles share selective-delegation policy. They replace the `task` description and the automatic general-purpose child description, retaining the `{available_agents}` placeholder. The guidance reserves delegation for substantial, independent work, tells the parent to use direct tools for small or tightly coupled work, and specifically rejects delegating reviews, audits, re-derivations, or verification of the parent's own work.

The policy changes model-facing descriptions, not task dispatch semantics or the availability of the general-purpose child. Other model specifications retain their default descriptions unless another matching profile changes them.

## Focused regression checks

When changing this boundary, test the behavior rather than only the list of middleware classes:

- core/tail ordering, same-name replacement, novel insertion, and filesystem-permission inheritance;
- both profile-filter passes, protected and unmatched exclusions, exact-class and ambiguous-name behavior, and private-state propagation after replacement;
- automatic-child disabling and its narrow override-only inheritance;
- lazy cache adapters with installed, absent, and unrelated-failure imports;
- built-in bootstrap failure versus isolated third-party plugin failure, idempotence, and concurrent first access; and
- the two selective-delegation profiles' overridden task and general-purpose descriptions, including `{available_agents}`.

See also [SDK construction and execution](/openwiki/architecture/sdk-construction-execution.md), [model profiles](/openwiki/concepts/profiles-models.md), [context management](/openwiki/concepts/context-management.md), [subagents and skills](/openwiki/concepts/subagents-skills.md), [tools and filesystem](/openwiki/concepts/tools-filesystem.md), and the [testing guide](/openwiki/testing/testing-guide.md).
