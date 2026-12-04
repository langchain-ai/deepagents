---
type: evaluation operations guide
title: Run Evals
description: Run deterministic Harbor tracing checks and credentialed Harbor evaluations, and understand how the Harbor LangSmith plugin replays native-agent ATIF trajectories without double-counting usage or retry attempts.
tags: [evaluations, testing, langsmith, harbor, benchmarking]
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
verified:
  - by: openwiki/0.4.2
    at: 2026-12-04T08:03:42.846Z
generated: { by: "openwiki/0.4.2", at: "2026-12-04T08:03:42.846Z" }
---

# Run Evals

Use two deliberately separate routes when changing Harbor observability or evaluation infrastructure:

| Question | Route | What it establishes |
| --- | --- | --- |
| Did replay, plugin, and workflow wiring regress? | Focused `libs/evals` unit tests | Deterministic behavior with sockets disabled; no credentials, model calls, sandbox, or LangSmith upload. |
| Can an agent complete a benchmark task in its task-owned environment? | Local Harbor target or the `harbor.yml` reusable workflow | A paid, credentialed Harbor execution, task verifier result, job artifacts, and LangSmith traces. |

Run the deterministic route first. A Harbor trial is stochastic and external: its result depends on the model, sandbox, task, verifier, credentials, and services. **A tracing upload failure is logged but must not fail the trial.**

## Deterministic checks before a paid run

```sh
cd libs/evals
uv sync --group test
make test TEST_FILE=tests/unit_tests/test_atif_runs.py
make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py
```

The package `test` target runs pytest with `--disable-socket --allow-unix-socket`; these tests validate generated payloads and monkeypatched plugin behavior instead of calling Harbor or LangSmith. Follow either change with `make lint` when appropriate. `pyproject.toml` pins the Harbor runtime and a `harbor-langsmith` 0.3.x dependency floor because that plugin version honors a supplied experiment name rather than suffixing it with the job ID.

For an intentionally paid local smoke run, `make run-terminal-bench-langsmith` stages the checkout dependencies, runs Harbor's stock `langgraph` agent against the configured graph, selects the LangSmith sandbox, and loads `deepagents_harbor.langsmith_plugin:LangSmithPlugin`. It passes the dataset and experiment name as plugin kwargs. Supply the required LangSmith, model-provider, and sandbox credentials first; this command is an external integration check, not an alternative to the unit tests.

## Harbor trial to LangSmith lifecycle

The custom plugin subclasses Harbor's stock LangSmith plugin. It preserves the stock trial and experiment lifecycle, adding a call-level replay only for native agents. A `langgraph` agent is self-traced, so it is excluded: the plugin neither replays its ATIF trajectory nor creates the stock aggregate usage child for it.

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
    alt langgraph self traced
        Plugin->>Smith: close trial run
    else native agent
        Plugin->>Files: read trajectory and session logs
        Files-->>Replay: steps prompts and tool ends
        Replay->>Smith: post ordered LLM and tool batches
        Plugin->>Plugin: suppress total usage if call usage exists
        Plugin->>Smith: close trial run
    end
    alt final attempt
        Plugin->>Smith: close with dataset example link
    else retrying attempt
        Plugin->>Smith: close without example link
    end
```

*The stock Harbor lifecycle owns the trial; the extension adds native-agent call detail below its `agent-start` phase while preserving retry and dataset semantics.*

### Parent run and source material

At trial end the plugin obtains the existing `agent-start` phase run **before** delegating to the base finish hook, since that hook clears transient phase state. It reads `agent/trajectory.json`; if the file or parent is unavailable, it uploads no replay and leaves the base plugin's normal behavior intact. It also scans CLI session JSONL files. Those logs supply tool-result timestamps that ATIF omits and, for Pi, reconstruct the system prompt from session sections.

The replay posts below the `agent-start` run, retaining its trace ID, experiment session ID, and dotted-order ancestry. Run IDs are deterministic UUID5 values and timing is normalized to UTC. Each emitted run has `harbor` and `atif` tags. Calls are posted to `/runs/batch` in replay order; batches are split by serialized payload size at 10 MB, so a large trajectory does not exceed the request boundary.

### ATIF representation and nesting

Each agent step becomes an `llm` run. Its inputs are the accumulated conversation history and available trajectory tool definitions; its output is an OpenAI-style assistant message, including reasoning content and tool calls when present. Each tool call becomes a sibling `tool` run beneath the same agent/subagent parent. The tool starts at its LLM step timestamp and ends at the session-log result timestamp when known; otherwise it ends at its start. Per-agent cursors prevent a following model call from beginning before the prior tool has completed.

Claude Code sidechain steps are not flattened into the main history. The replayer creates a `subagent` chain under the main agent phase, gives it independent history and clock state, and nests that sidechain's LLM and tool calls beneath it. When ATIF tool-result metadata identifies a launched subagent, the replay recovers its prompt from the launching tool call.

### Token attribution and no-double-counting invariant

An LLM run carries LangSmith chat-model metadata derived from the trial model (`provider/model`), overridden by an ATIF step's `model_name` when one exists. This attributes a model-switching trajectory to the model that made each call. It also carries the ATIF step ID and `usage_metadata`: prompt tokens (which already include cached input), completion tokens, total tokens, cache-read/cache-creation input details, and applicable reasoning output details. The original ATIF cost is retained as metadata when supplied.

After batches post, the plugin marks the trial as per-call traced only if at least one emitted call contains usage. Its `_emit_usage_run` override then suppresses the stock trial-total usage run for that trial. This is the accounting boundary: LangSmith sees per-call usage once, rather than per-call usage plus the same trial total. A missing trajectory or trajectory without usage does not set the marker, so the stock total-usage fallback remains available.

### Attempt isolation and dataset links

The plugin counts START events per trial name and scopes stable run IDs by attempt after the first attempt. Thus retry attempts have separate trace trees instead of colliding with the first attempt. It mirrors Harbor's pending queue decision: retry only when the END event has errors, every error type is retryable under the job's `RetryConfig`, and the attempt count is below `max_retries`.

Root runs are intentionally created without `reference_example_id`. A predicted retry closes unlinked, remaining inspectable in the experiment but not counted as a dataset repetition. Only a final attempt records the task's example ID. The plugin injects that ID into the same PATCH that closes the root run; a later patch can be rejected once LangSmith considers the run complete. On job end it warns if the attempts it linked are not the attempts Harbor reports as kept—an operational signal to inspect retry-decision compatibility.

Failures in replay loading or upload are caught around the native-agent upload and logged with the trial name. They do not change whether Harbor closes, retries, verifies, or reports a trial.

## Reusable workflow operation

`harbor.yml` dispatches one resolved model to `_harbor_run.yml`; the public workflow exposes Docker and LangSmith sandbox choices. The leaf passes `--agent langgraph` and the selected registered graph for Deep Agents graphs, while native `codex`, `claude-code`, and `pi` use their Harbor implementations. It passes the number of rollouts as Harbor attempts, a jobs directory for later aggregation, and this LangSmith plugin with the resolved dataset and shared experiment name. Shards of a category converge on that experiment name, while run ID/attempt and category keep reruns distinct.

Before sandbox execution, the reusable workflow validates the selected sandbox plus required LangSmith, provider, verifier/judge, and research-search credentials. It exposes secrets only to runtime steps, not dependency installation. It forwards `LANGSMITH_TRACING=true`, the API key, and `LANGSMITH_PROJECT` to the agent; Tavily is forwarded only for the research category. The dcode graph factory separately scrubs provider and LangSmith credential/control variables while it constructs its shell-backed agent, then restores them.

Selection precedes partitioning: include-task matching and the total `n_tasks` cap form the selected set, then modulo sharding partitions it. An invalid or unmatched selection fails; a legitimate empty residual shard writes a marker for aggregation. The reusable workflow can construct the regular single-model shard matrix or accept an already-expanded flat matrix from unified comparisons, and aggregates the latter independently by category and agent implementation.

### Graph and tool safety at the Harbor boundary

The LangGraph project registers `dcode`, `bare`, and `tau3`. `bare` supplies a restricted local shell plus task-provided skills and MCP tools; `tau3` supports the simulated-user conversation runtime. Task-provided MCP definitions are restricted to remote HTTP or SSE transports, preventing a dataset from selecting a local `stdio` command. Optional Tavily search exists only when both its key and package are available; it limits result count and rendered text and returns error text rather than terminating a task when search fails.

For dcode, `HARBOR_SESSION_ID` becomes a filesystem-safe assistant ID: valid short IDs are retained, normalization/overlength gains a hash suffix, and missing/unusable values become a UUID-based Harbor ID. Before graph creation, dcode also writes the selected model/profile identity into its process-wide runtime state and clears optional profile data when missing or malformed, preventing a previous graph's identity from leaking. The graph builder defaults OpenAI to the Responses API, gives only exact GLM-5.2 profiles a default high reasoning setting when unspecified, and supplies Fireworks streaming/retry/timeout defaults without overriding caller kwargs.

## Focused contracts and safe changes

The two focused test modules are the executable contract for this integration:

- `test_atif_runs.py` verifies per-call provider/model and cache metadata, main/subagent ancestry and dotted order, session-log tool timing, ordered byte batching, self-traced exclusion, stock-usage fallback, no-double-counting, attempt-specific IDs, final-only example links, and the warning for disagreement with Harbor's kept attempt.
- `test_harbor_langsmith_integration.py` verifies published dependency constraints and local Make wiring, the workflow's stock LangGraph agent/plugin/dataset/attempt/job arguments, shell-input validation, runtime-only secret scope, sandbox allowlisting, and Tau3 wiring.
- Existing graph and unified-prep tests cover registration, secret handling, model defaults, shell/skills/MCP restrictions, session identity, Tavily behavior, matrix preparation, task/profile validation, packing, and capacity guards.

When adding a native CLI format, extend the synthetic ATIF/session fixture and `result_call_ids()` first. Preserve the parent hierarchy, call-level usage condition, retry isolation, and same-close final link; these are the invariants that make traces useful without corrupting experiment counts or usage. Then run a narrow paid Harbor trial only to validate live credentials, sandbox behavior, and LangSmith service integration.
