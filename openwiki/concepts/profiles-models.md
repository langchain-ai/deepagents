---
type: Talon model-selection concept
title: Profiles and Model Selection
description: Explains how Talon discovers and admits selectable models, persists a host-wide model and reasoning-effort preference, and applies the captured choice to a main-agent turn.
tags: [talon, models, model-selection, reasoning-effort, runtime]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-81698d033a5726401d48b135
    resource: repo://libs/talon/deepagents_talon/config.py
  - id: openwiki-source-9ee5b3034d091a886c8fdda4
    resource: repo://libs/talon/deepagents_talon/effort.py
  - id: openwiki-source-6801a88de6305bc8cbdd259f
    resource: repo://libs/talon/deepagents_talon/host.py
  - id: openwiki-source-f04ce33d1db21a61b1e6e8b3
    resource: repo://libs/talon/deepagents_talon/model_selection.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
  - id: openwiki-source-022c52172483653e0c3a3eaf
    resource: repo://libs/talon/tests/unit_tests/test_effort.py
  - id: openwiki-source-817808ec0e85107297729a56
    resource: repo://libs/talon/tests/unit_tests/test_model_selection.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Profiles and Model Selection

> **Experimental:** Talon is an experimental runtime and can change or be removed.

Talon model selection is a Talon host and runtime capability, not dcode policy or a Deep Agents SDK profile system. `/model` selects the main-agent model for subsequent Talon turns from Talon's discovered catalog. `/effort` is an independent, model-specific invocation control: it neither admits nor selects a model.

| Concern | Owner | Scope |
| --- | --- | --- |
| Catalog admission and lazy client cache | `ModelSelection` | Runtime process |
| Selected model and effort bindings | `DeepAgentRuntime` | One invocation via `ContextVar`s |
| Command authorization and durable preferences | `TalonHost` | One assistant, across all chats and restart |
| Default model | Graph constructed at runtime startup | Used with no override or when an override is unavailable |

## Catalog admission and construction

`discover_models(env)` begins with the installed provider catalog and includes a provider only when its required credential is nonblank in the environment supplied to Talon. A credential available only to dcode does not make a Talon model selectable. The graph's startup `provider:model` is always included in the returned catalog: selecting it means retaining the already-built graph model rather than constructing an override.

A LangSmith unified gateway can augment the `openai` entries. Talon accepts only an authenticated HTTPS LangSmith host at exactly `/v1`, with no URL credentials, query, fragment, or nonstandard port. It fetches `/models` with a five-second timeout and redirects disabled. The response must be an OpenAI-style object whose `object` is `list` and whose `data` is a list; only safe identifiers are retained, and an item that declares `supported_endpoints` must include `/v1/chat/completions`. Gateway identifiers are deduplicated against native OpenAI entries.

`ModelSelection` is lazy: construction neither discovers provider metadata nor imports or builds a provider client. `resolve()` accepts the default as a special case and returns `None`; otherwise it requires exact `provider:model` catalog membership before calling the builder. A malformed, bare-provider, or unlisted request raises `UnknownModelError`. Valid nondefault clients are constructed once under a lock and cached. The catalog is therefore an input-admission boundary, not merely a presentation list.

```mermaid
flowchart TD
    Command["Operator sends /model provider:model"] --> Host["TalonHost checks operator role"]
    Host --> Prepare["Runtime validates and builds selection"]
    Prepare --> Admit{"Exact catalog membership"}
    Admit -->|No| Reject["Report unavailable model"]
    Admit -->|Yes| Cache["Build or reuse cached client"]
    Cache --> Save["Persist global override"]
    Save --> Capture["A later turn captures model and effort"]
    Capture --> Bind["Runtime binds invocation context"]
    Bind --> Graph["Main agent uses selected model"]
```

*Selection is admitted and built before it is persisted; a later turn captures the durable choice.*

## Host-wide command lifecycle

`/model` with no argument, or with a provider name, lists choices and can be used by any channel user. Changing to a model requires a channel operator. For a nondefault specification, the host calls `select_model()` before changing state, so unavailable models and construction failures are reported without changing the effective selection. Discovery and provider failures are logged rather than exposed in channel replies.

The host loads and writes one global override in `models.json` inside the assistant home. Thus it applies to existing and new conversations and survives restart. `/model default`, and explicitly selecting the startup default, writes an empty selection and restores the graph default. State is assigned in memory only after the JSON write succeeds; a failed write leaves the old selection in force.

When work starts, the host copies the current global override and the saved effort for its effective model into an immutable `_Turn`. A change made during transcription or other pre-invocation work consequently affects the next turn, not one already in progress. Context diagnostics use the same selected-model resolution path as invocation.

A saved choice may become unavailable after credentials or provider packages change. It remains identifiable as unavailable in `/model` output. At invocation, the runtime resolves the captured choice in a worker thread; failure is logged at warning level once per model and debug level thereafter, binds no override, and lets the graph use its startup default. That fallback also lets context diagnostics continue.

```mermaid
sequenceDiagram
    participant Operator
    participant Host as TalonHost
    participant Runtime as DeepAgentRuntime
    participant Selection as ModelSelection
    participant Graph as Deep Agents graph

    Operator->>Host: /model provider:model
    Host->>Runtime: Validate and build selection
    Runtime->>Selection: Check catalog and resolve
    Selection-->>Runtime: Cached model or rejection
    Host->>Host: Persist global selection
    Operator->>Host: /effort level
    Host->>Host: Validate and persist model setting
    Operator->>Host: Send message
    Host->>Host: Capture model and effort in new turn
    Host->>Runtime: AgentRequest
    Runtime->>Selection: Resolve captured model
    Runtime->>Graph: Bind model and effort for invocation
```

*Host preferences become request data at turn creation; runtime bindings do not outlive that invocation.*

## Runtime binding, middleware order, and context capacity

`DeepAgentRuntime` encloses graph execution in `_turn_models()`. It resolves the captured model, derives effort settings only when they are valid for the effective model, sets `ACTIVE_MODEL` and `ACTIVE_EFFORT`, and resets both in `finally`. Context-local bindings isolate concurrent turns. In particular, effort saved for a stale nondefault selection is not applied to the fallback startup model.

The graph installs `SelectedModelSummarization` in the Deep Agents summarizer slot, then `ModelSelectionMiddleware`. Deep Agents runs its summarizer ahead of ordinary custom middleware, so simply swapping the model later would size compaction against the startup model. The replacement exposes the standard summarizer name, selects a cached selected-model-specific summarizer, and substitutes the client before compaction. Its trim threshold is 80% of `profile["max_input_tokens"]`; absent, invalid, or nonpositive capacity falls back to 4,000 tokens. Without a selection—and in delegated subagents—it uses the cached startup summarizer.

`ModelSelectionMiddleware` swaps `ACTIVE_MODEL` into each main-agent model request without recompiling the graph. It is installed so downstream layers such as prompt caching observe the selected client. It also overlays active effort settings without mutating the original request. For `extra_body.thinking`, it deep-merges the thinking object, preserving unrelated `extra_body` and other model settings. Delegated subagents do not receive the effort overlay and retain the startup model and summarization behavior.

## `/effort`: model-specific reasoning controls

`/effort` operates on the selected global model, or on the startup default if there is no model override. Anyone can inspect supported settings; only an operator can submit a nonempty change. The command normalizes labels such as `extra-high` and `x high` to `xhigh`, validates the result against the current model's allowlist, and treats `default` as removal of only that model's saved entry.

Overrides live independently in `effort.json`, keyed by `provider:model`. Switching models restores each model's own setting, including the default model's distinct setting on a switch back. Persistence precedes the in-memory update, and the effective value is captured into the next `_Turn` with the model selection.

`effort_levels()` uses provider metadata where available and documented fallbacks where metadata is absent. It also recognizes normalized OpenAI gateway names and dedicated DeepSeek, Qwen, and GLM families. `effort_settings()` repeats allowlist validation before producing provider settings: Qwen maps presets to `thinking_budget` and, where appropriate, `enable_thinking`; DeepSeek and GLM use thinking payloads; other supported models receive `reasoning_effort`. This prevents untrusted command text from becoming arbitrary invocation parameters.

## Operations and focused tests

- Put provider credentials in Talon's environment before expecting catalog entries. The startup model is still selectable as the default even when ordinary discovery would not list it.
- Treat `models.json` and `effort.json` as assistant-wide state, not conversation preferences. Their configuration paths are constrained to the assistant home.
- Treat a stale saved override as an availability condition: inspect logs and `/model`, while turns deliberately continue on the startup model.
- When changing providers or selection plumbing, retain exact admission before construction, lock-protected caching, per-turn fallback, and selected-model compaction. Middleware ordering changes require tests for both context sizing and the final model call.

The focused suites are `libs/talon/tests/unit_tests/test_model_selection.py` and `libs/talon/tests/unit_tests/test_effort.py`. They cover authorization, global persistence and reset, turn capture timing, credential-gated and gateway discovery, exact admission, build caching, unavailable-model fallback, selected-model summarization, effort persistence and validation, provider payload translation, deep settings merge, and concurrent-turn isolation.

```bash
cd libs/talon
uv sync --all-groups
make test TEST_FILE=tests/unit_tests/test_model_selection.py
make test TEST_FILE=tests/unit_tests/test_effort.py
```

## Related pages

- [Runtime Behavior](/openwiki/architecture/runtime-behavior.md)
- [dcode Configuration Layering](/openwiki/concepts/config-layering.md)
- [Subagents and Skills](/openwiki/concepts/subagents-skills.md)
- [Talon runtime integration](/openwiki/integrations/talon.md)
