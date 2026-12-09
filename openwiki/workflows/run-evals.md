---
type: evaluation operations guide
title: Run Evals
description: Run deterministic Harbor tracing checks before credentialed Harbor evaluations, and understand matrix expansion, shard aggregation, and native-agent ATIF replay into LangSmith.
tags: [evaluations, testing, langsmith, harbor, benchmarking]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-05T08:03:33.385Z
sources:
  - id: openwiki-source-4c1e9d635ef15e1154151dc8
    resource: repo://.github/scripts/evals/shard_matrix.py
  - id: openwiki-source-2c61f6f93eae02403e106ed9
    resource: repo://.github/scripts/tests/evals/test_unified_prep.py
  - id: openwiki-source-60d75d0ff1b1cedd1f38db0c
    resource: repo://.github/workflows/_harbor_run.yml
  - id: openwiki-source-1b99c57a2cec924b6ecc5bc7
    resource: repo://libs/evals/deepagents_harbor/atif_runs.py
  - id: openwiki-source-dd120a1be03e34bad3c59b22
    resource: repo://libs/evals/deepagents_harbor/langgraph_project/langgraph_agent.py
  - id: openwiki-source-4e154a759dc1eb1f7ad0801d
    resource: repo://libs/evals/deepagents_harbor/langgraph_project/langgraph.json
  - id: openwiki-source-8cddfa8139d6de42449bcf4f
    resource: repo://libs/evals/deepagents_harbor/langsmith_plugin.py
  - id: openwiki-source-be7f6aa28551fac7310db803
    resource: repo://libs/evals/Makefile
  - id: openwiki-source-a80586b33328a837afe89c85
    resource: repo://libs/evals/tests/unit_tests/test_atif_runs.py
  - id: openwiki-source-78f970513a111c43fc9971ce
    resource: repo://libs/evals/tests/unit_tests/test_harbor_langgraph_agent.py
  - id: openwiki-source-58f782fc07da6bc29330c6a4
    resource: repo://libs/evals/tests/unit_tests/test_harbor_langsmith_integration.py
generated: { by: "openwiki/0.4.2", at: "2026-12-05T08:03:33.385Z" }
---

# Run Evals

Use two deliberately separate routes when changing Harbor evaluation, tracing, or workflow infrastructure.

| Question | Route | What it establishes |
| --- | --- | --- |
| Did replay, plugin, graph, or workflow wiring regress? | Focused `libs/evals` unit tests | Deterministic behavior with sockets disabled; no credentials, model calls, sandbox, or LangSmith upload. |
| Can an agent complete benchmark work in its task-owned environment? | `make run-terminal-bench-langsmith` or the `harbor.yml` dispatch workflow | A paid, credentialed Harbor execution, verifier result, job artifacts, and LangSmith traces. |

Run the deterministic route **first**. A Harbor trial is external and stochastic: its result depends on the selected model, sandbox, task image, verifier, credentials, and remote services. A tracing upload failure is intentionally logged rather than allowed to fail the trial; therefore a paid result is an operational check, not a replacement for the replay tests.

## Deterministic checks before a paid run

```sh
cd libs/evals
uv sync --group test
make test TEST_FILE=tests/unit_tests/test_atif_runs.py
make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py
```

The `test` target invokes pytest with `--disable-socket --allow-unix-socket`. It tests payload construction and monkeypatched plugin behavior rather than contacting Harbor or LangSmith. Use `make lint` as appropriate after source changes. The evaluation package pins the Harbor runtime and requires `harbor-langsmith>=0.3.0,<0.4.0`; the plugin floor is important because it honors a supplied experiment name instead of appending a job ID, allowing shards of one leaf to converge on one experiment.

For an intentionally paid local smoke run, `make run-terminal-bench-langsmith` stages checkout dependencies, invokes Harbor's stock `langgraph` agent with the selected graph, uses the LangSmith sandbox, and loads `deepagents_harbor.langsmith_plugin:LangSmithPlugin` with dataset and experiment-name plugin arguments. Provide the required LangSmith, model-provider, and sandbox credentials first.

## Workflow entrypoints and matrix lifecycle

`harbor.yml` is the manual-dispatch facade. It resolves **one** model, validates the single-model resource limits, derives a shard pool, derives the category from the dataset inputs, then calls `_harbor_run.yml`. Its public sandbox choices are `docker` and `langsmith`; graph implementations are `dcode`, `bare`, and `tau3`, while `codex`, `claude-code`, and `pi` are native Harbor implementations.

The reusable `_harbor_run.yml` also accepts a prepared `flat_matrix`. This is the integration boundary for unified multi-model/category comparisons: a caller supplies already-expanded leaves, while the reusable workflow owns running and aggregating those leaves. The plain path instead expands the one resolved model over its shard axis.

```mermaid
flowchart TD
    Dispatch["harbor.yml dispatch"] --> Validate["resolve one model and limits"]
    Validate --> Leaf["_harbor_run reusable workflow"]
    Unified["unified caller"] --> Flat["flat_matrix leaves"]
    Flat --> Leaf
    Leaf --> Prep{"flat matrix supplied"}
    Prep -->|no| Expand["expand model by effective shards"]
    Prep -->|yes| Pass["pass through flat leaves"]
    Expand --> Harbor["parallel Harbor shard jobs"]
    Pass --> Harbor
    Harbor --> Artifacts["scoped shard artifacts"]
    Artifacts --> Aggregate["aggregate per category and agent implementation"]
```

*The reusable workflow chooses expansion versus pass-through in `prep`, then treats each resulting matrix entry as one Harbor job and aggregates the corresponding artifact group.*

### Shards, pools, and aggregate boundaries

On the single-dataset path, `shard_matrix.py` cross-products model entries with `shard` values. It accepts 1 through 200 shards, caps a requested shard axis to `n_tasks` when `n_tasks` is positive, and rejects an expansion above GitHub Actions' 256-job matrix limit. The public dispatch derives `shard_parallel` rather than scheduling every shard simultaneously, bounding concurrent sandbox work.

On the flat path, `max_parallel` is authoritative only when it is a positive integer; otherwise the reusable workflow uses `shard_parallel`. A flat leaf carries the selected model, category, dataset or local dataset path, agent implementation, task group, shard coordinates, and category-specific runtime overrides. The unified preparer emits a separate outer item for each `(model, branch)` and supplies its per-model flat matrix as the reusable workflow input. It can fan code categories over selected implementations, keeps the conversation graph pinned, packs task groups to stay within the 200-shard cap, and rejects an oversized total job set rather than silently launching it.

Selection happens before partitioning. Harbor task names remain in native manifest order; include globs are applied first, then the total `n_tasks` cap, and only then are tasks assigned by modulo shard index. Thus the union of all shards equals the equivalent unsharded selection rather than multiplying `n_tasks` by the number of shards. An unmatched include filter is a failure. A residual shard that legitimately receives no task creates an empty-shard marker so aggregation can distinguish a successful no-op from a missing artifact.

Each Harbor job stores output under a category-scoped jobs directory and uploads a branch-, agent-, category-, model-, and shard-scoped artifact. `prep` builds an aggregate matrix keyed by **both** category and agent implementation. The aggregate job downloads only that leaf's artifacts and computes pass@k and avg@k. It still runs after shard failures to preserve paid output and report incompleteness; in a flat multi-category run, category-local expected-shard counts—not the matrix-wide Harbor result—determine whether a category is complete.

## Credentialed execution and boundary checks

Before dependency installation and sandbox execution, the reusable workflow checks the selected sandbox and required secrets. LangSmith tracking is always required; the `langsmith` sandbox additionally requires its sandbox API key. The provider prefix selects the model credential, verifiers require their judge credentials, and an unknown sandbox or provider fails immediately. Runtime secrets are scoped to verification and execution steps rather than dependency installation.

The workflow validates dispatch values before interpolating them into the Harbor command: rollouts, retry count, timeout multipliers, booleans, task/category/dataset strings, local dataset paths, and reasoning effort are constrained or allowlisted. For graph agents it validates the graph registration and invokes `--agent langgraph` with the project and graph configuration; native implementations get their native agent arguments and provider compatibility checks. It forwards LangSmith tracing, API key, and the category-scoped experiment name to the agent. Shards of one category share that experiment name.

Research is intentionally special. The workflow requires and forwards `TAVILY_API_KEY` only for the `research` category; elsewhere the agent does not receive it and the search tool is absent. Research's unified leaves pin their local DRBench dataset, Docker sandbox, arm runner, and concurrency because its task images and application stacks have different runtime requirements.

## Graph factories and safe tools

The LangGraph project registers `dcode`, `bare`, and `tau3` factories.

- `dcode` creates the Deep Agents Code shell-backed graph. While constructing it, the factory temporarily removes provider and LangSmith credential/control variables from its process environment and restores them afterward. It also derives a filesystem-safe assistant ID from `HARBOR_SESSION_ID`: a valid ID of at most 64 characters remains unchanged, normalized or overlong IDs receive a hash suffix, and missing or unusable values fall back to a UUID-based Harbor ID.
- Before dcode graph construction, the factory populates dcode's process-wide model identity from the selected model and resolved profile. Missing or malformed profile fields are cleared and logged, preventing identity left by an earlier graph from persisting. It defaults OpenAI models to the Responses API, gives only exact GLM-5.2 profiles a high reasoning default when no caller control exists, and supplies Fireworks streaming, retry, and timeout defaults without overwriting caller kwargs.
- `bare` uses a restricted local shell rooted at the task work directory, with a minimal inherited environment, plus task-provided skills and MCP tools. Dataset-provided MCP definitions can use only remote HTTP or SSE transports; `stdio` is rejected so a dataset cannot select a local command for execution in CI.
- `tau3` loads task-forwarded MCP tools for the simulated-user conversation runtime and fails rather than pretending to run when no such tools arrive.

Tavily search is optional at graph construction: it exists only when both `TAVILY_API_KEY` and the package are available. Calls are bounded to 1–10 results and 20,000 rendered characters. A failed query returns tool text, allowing the agent to continue instead of ending its trial.

## Harbor trial to LangSmith lifecycle

The custom plugin subclasses Harbor's stock LangSmith plugin. It preserves the stock trial and experiment lifecycle, adding call-level replay only for native agents. A `langgraph` agent traces itself, so it is left alone: it gets neither ATIF replay nor the stock aggregate usage child.

```mermaid
sequenceDiagram
    participant Harbor as Harbor trial
    participant Plugin as LangSmith plugin
    participant Files as ATIF and session logs
    participant Replay as ATIF replay
    participant Smith as LangSmith API
    Harbor->>Plugin: trial start
    Plugin->>Smith: create attempt root run
    Harbor->>Plugin: trial end
    alt self traced langgraph
        Plugin->>Smith: close trial run
    else native agent
        Plugin->>Files: read trajectory and session logs
        Files-->>Replay: steps prompts and tool end times
        Replay->>Smith: post ordered LLM and tool batches
        Plugin->>Plugin: suppress total usage when calls have usage
        Plugin->>Smith: close trial run
    end
    alt final attempt
        Plugin->>Smith: close with dataset example link
    else retrying attempt
        Plugin->>Smith: close without example link
    end
```

*Harbor owns the trial lifecycle; the extension adds native-agent call detail below the existing `agent-start` phase while preserving retry and dataset semantics.*

### Replay source, hierarchy, and accounting

At trial end, the plugin finds the existing `agent-start` phase before it delegates to the base finish hook, which clears phase state. It reads `agent/trajectory.json`; absent trajectory or parent means no replay. CLI session JSONL logs fill in data that ATIF omits: tool completion timestamps and, for Pi, system-prompt sections.

The replay turns each agent step into an `llm` run and each tool call into a `tool` run. Tool runs begin with their LLM step and end at the recovered session timestamp when available. Per-agent cursors prevent a later model call from preceding a tool completion. Claude Code sidechains form separate nested `subagent` chains with independent histories and clocks; launch metadata recovers their prompts.

Replay payloads use deterministic UUID5 IDs, inherited trace and experiment IDs, and dotted ordering. They are posted in trajectory order to `/runs/batch`, split at 10 MB of serialized payloads. Each replayed LLM run receives model metadata and step-level usage: prompt, completion, total, cache-read/cache-creation, and applicable reasoning details, plus original cost when supplied. If any replayed call has usage, the plugin suppresses the stock trial-total usage run; without per-call usage, the stock fallback remains.

Retries remain separate trace trees because stable trial IDs become attempt-scoped after the first START event. The plugin mirrors Harbor's retry decision using recorded errors, retry policy, and the attempt limit. It deliberately creates root runs without example links. A retrying attempt closes unlinked, while a final attempt gets the task's example ID in the same PATCH that closes its root run. On job completion, it warns if the linked final attempts differ from Harbor's kept results. Any native-agent ATIF load or upload exception is caught and logged so tracing cannot change verification, retry, or trial outcome.

## Focused contracts and safe changes

The socket-restricted test route is the first line of validation for changes here:

- `test_atif_runs.py` covers per-call provider/model and usage metadata, main and subagent hierarchy, session-derived tool timing, deterministic ordered batching, self-traced exclusion, usage fallback and suppression, attempt-scoped IDs, final-only example links, and disagreement warnings.
- `test_harbor_langsmith_integration.py` covers published Harbor/plugin dependency constraints, local Make wiring, workflow LangGraph/plugin/dataset/attempt/jobs arguments, dispatch-input validation, runtime-only secret scope, sandbox allowlisting, and Tau3 registration wiring.
- Graph and unified-prep tests cover graph registration, credential scrubbing, model defaults, shell/skills/MCP restrictions, session identity, Tavily bounds and failures, flat-matrix policy, task/profile validation, packing, and capacity guards.

When adding a native CLI log format, extend the synthetic ATIF/session fixture and `result_call_ids()` first. Preserve the hierarchy, deterministic ordering, per-call-usage condition, retry isolation, and same-close final link. Run a narrow paid Harbor trial afterward only to validate live credentials, sandbox behavior, verifier behavior, and LangSmith service integration.
