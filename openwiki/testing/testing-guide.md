---
type: testing guide
title: Testing Guide
description: Validate the Harbor LangSmith plugin and ATIF-to-LangSmith replay with focused, socket-restricted evals unit tests. Covers per-call usage, nested subagent traces, retry-safe example links, and the Harbor dispatch boundary.
tags: [testing, evaluations, harbor, langsmith, atif]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-04T08:03:42.846Z
sources:
  - id: openwiki-source-fb60ee46c55b974b8341651c
    resource: repo://libs/DEVELOPMENT.md
  - id: openwiki-source-1b99c57a2cec924b6ecc5bc7
    resource: repo://libs/evals/deepagents_harbor/atif_runs.py
  - id: openwiki-source-8cddfa8139d6de42449bcf4f
    resource: repo://libs/evals/deepagents_harbor/langsmith_plugin.py
  - id: openwiki-source-be7f6aa28551fac7310db803
    resource: repo://libs/evals/Makefile
  - id: openwiki-source-f2bb883b9cbec377de535c00
    resource: repo://libs/evals/pyproject.toml
  - id: openwiki-source-a80586b33328a837afe89c85
    resource: repo://libs/evals/tests/unit_tests/test_atif_runs.py
  - id: openwiki-source-58f782fc07da6bc29330c6a4
    resource: repo://libs/evals/tests/unit_tests/test_harbor_langsmith_integration.py
generated: { by: "openwiki/0.4.2", at: "2026-12-04T08:03:42.846Z" }
---

# Testing Guide

Use the `libs/evals` unit suite to change or validate the Harbor LangSmith plugin and ATIF replay deterministically. This is a package-owned boundary: install dependencies explicitly and run the package Makefile target from that directory.

```sh
cd libs/evals
uv sync --group test
make test TEST_FILE=tests/unit_tests/test_atif_runs.py
make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py
```

`make test` invokes pytest with `--disable-socket --allow-unix-socket`, so these focused tests cannot make ordinary network connections. Keep this route for replay and plugin changes; a Harbor dispatch is a sandboxed, credentialed task evaluation and is **not** a replacement for these deterministic tests. Package development uses explicit `uv sync` dependency installation and package-owned Makefile targets, while unexpected warnings are errors in pytest unless explicitly allowlisted.

| Change | Run first | What it protects |
| --- | --- | --- |
| ATIF parsing, run payloads, timing, token accounting, batching, or subagent nesting | `make test TEST_FILE=tests/unit_tests/test_atif_runs.py` | Replay shape and LangSmith upload invariants without a network call. |
| Plugin hooks, retry/run identity, example linking, usage-run suppression, Make/CI integration | `make test TEST_FILE=tests/unit_tests/test_harbor_langsmith_integration.py` | Harbor integration wiring and the no-double-counting contract. |
| Either area | Both commands, then `make lint` | The end-to-end behavior crosses the replay/plugin seam. |

For a real Harbor LangSmith sandbox run, use `make run-terminal-bench-langsmith` only after the unit tests pass. That target stages checkout dependencies, uses the LangGraph agent project, forwards LangSmith and model-provider environment variables, and loads `deepagents_harbor.langsmith_plugin:LangSmithPlugin`. It is an operational rollout requiring credentials and a dataset, rather than a deterministic regression test.

## Replay contract: ATIF becomes a LangSmith run tree

The replay starts from a Harbor trial's existing `agent-start` run. It reads `agent/trajectory.json` and, when present, CLI session logs. The session logs supply tool-result timestamps that ATIF omits and can restore Pi's system prompt. The replay emits a LangSmith `llm` run for every agent step and a `tool` run for every tool call; Claude Code sidechain steps gain their own `subagent` chain with an independent message history.

```mermaid
sequenceDiagram
    participant Plugin as Harbor plugin
    participant Logs as ATIF and session logs
    participant Replay as ATIF replay
    participant LangSmith as LangSmith API
    Plugin->>Logs: load trial trajectory
    Logs-->>Replay: steps and tool end times
    Replay->>Replay: build main and subagent runs
    Replay->>LangSmith: post ordered run batches
    Plugin->>LangSmith: close final trial run
```

*The replay adds call-level traces below Harbor's agent phase before the plugin closes the trial.*

### Run identity, hierarchy, and timing

Replay IDs are deterministic UUID5 values, and child dotted-order segments are derived from UTC start time plus the run ID. Each payload carries the parent run ID, root trace ID, experiment session ID, timestamps, `harbor`/`atif` tags, and model/tool metadata. A tool starts when its parent LLM step completes; its end time comes from the session-log result when available, otherwise its start. Per-agent cursors ensure subsequent calls begin no earlier than a completed tool, while main and sidechain histories remain separate.

A sidechain is identified by `extra.is_sidechain` and `extra.agent_id`. Its chain is a direct child of the main agent run; its LLM and tool runs are children of that chain and their dotted orders extend the chain's order. The replay derives the subagent prompt from the launching tool call when the corresponding tool-result metadata exposes its agent ID. Preserve this nesting whenever adding an agent format: flattening sidechain calls under the main agent loses the subagent conversation boundary.

### Per-call model and token metadata

Every replayed LLM run includes its ATIF step ID and LangSmith chat-model metadata. The trial model is split into provider and bare model name, but a `model_name` on an individual step overrides it. This is important when a trial switches models: pricing and attribution must stay attached to the actual call.

`usage_metadata` is attached to each LLM call, not just the trial total. `prompt_tokens` is the input total (including cached input), `completion_tokens` is output, and total is their sum. Cached reads and cache-creation variants populate input-token details; reasoning-token variants populate output-token details. Do not move this data to a synthetic aggregate run: the plugin deliberately suppresses Harbor's stock trial-total usage run after a replay containing per-call usage, preventing LangSmith from counting the same tokens twice. If no trajectory or no per-call usage is available, the stock usage behavior remains available.

### Batching and missing data

`batches()` serializes run payloads and splits them below the 10 MB request limit without changing their input order. Upload each resulting batch as `POST /runs/batch` with the runs in its replay order; ordering is meaningful for a readable trace tree. Missing `trajectory.json`, an unavailable parent phase run, or absent metrics produces no replay upload rather than breaking the Harbor trial. Upload errors are caught by the plugin and logged as warnings so observability failure cannot fail task execution.

## Plugin lifecycle: attempts, linking, and duplicate accounting

`LangSmithPlugin` subclasses Harbor's plugin and keeps the base trial/experiment lifecycle. `langgraph` is self-traced and is left alone; native CLI agents can have their ATIF trajectory replayed below the phase's `agent-start` run. The plugin must locate that parent before delegating to the base finish hook, because the base lifecycle clears its transient phase state.

```mermaid
flowchart TD
    Start["trial start"] --> Count["increment attempt counter"]
    Count --> Root["create attempt-scoped root run"]
    Root --> Finish["trial end"]
    Finish --> Upload["replay non-self-traced ATIF"]
    Upload --> Retry{"will Harbor retry"}
    Retry -->|yes| Close["close unlinked attempt"]
    Retry -->|no| Link["attach final example link while closing"]
    Link --> Done["clear trial state"]
```

*Only the attempt Harbor retains is linked to the dataset example.*

On each trial start, the plugin increments a per-trial attempt counter. The first attempt retains the base stable ID shape; later attempts add an `attempt` segment so their root and descendant runs cannot collide. `_will_retry()` mirrors Harbor's queue decision: an END event with recorded exceptions is retryable only when every exception type is allowed by the job retry policy and the current attempt is below `max_retries`.

The root run is intentionally created without `reference_example_id`. An attempt predicted to retry is closed but remains unlinked, so it is visible in the experiment without being counted as a dataset repetition. For a final attempt, the plugin records the task's example ID and injects it into the same PATCH that closes the root run. A second PATCH is unsafe because LangSmith can reject a closing update after the run has already completed. At job end, the plugin warns if its linked final attempt IDs differ from the attempt Harbor reports as kept; treat that warning as a retry-decision mismatch to investigate.

## Focused assertions to retain or extend

Use the existing tests as executable contracts, not merely smoke coverage.

- **Replay shape and metadata:** assert provider/model selection, per-call cache and reasoning usage details, the messages given to each LLM, and main versus subagent parent/dotted-order relationships.
- **Clock propagation:** assert a session-log tool result sets the tool end, and that the next call cannot start before it. Add fixtures for any new CLI log event shape in `result_call_ids()`.
- **Batching:** force a small byte limit, then assert the flattened IDs exactly retain input order and every chunk respects the expected boundary.
- **Usage deduplication:** for a native agent with a trajectory carrying usage, assert `/runs/batch` is posted and no stock usage run is emitted. For a missing trajectory, assert the normal usage run remains. For `langgraph`, assert neither replay nor extra usage runs are introduced.
- **Retries and examples:** simulate retryable failures and repeated START/END hooks. Assert later attempts get distinct stable IDs, intermediate attempts close unlinked, and only the final kept attempt closes with the example link. Cover the job-end warning when the plugin prediction disagrees with Harbor.
- **Integration wiring:** keep checks for the published Harbor/LangSmith dependency floor and for the Make target's LangGraph project, staged local dependencies, environment forwarding, dataset/experiment plugin arguments, and absence of the retired custom Harbor wrapper.

When behavior changes, add a small synthetic trajectory or hook event to these focused tests first. Use a real Harbor run afterward only to validate credentials, sandbox behavior, and external service integration.

## Safe extension points and checklist

1. **New ATIF or CLI event format:** extend the narrow parser (`session_events`, `result_call_ids`, prompt recovery, or step conversion) and add a fixture proving the recovered timestamp or prompt affects the emitted run.
2. **New model metric:** map it within `usage_metadata()` while preserving call-local totals and token-detail semantics; assert it on the LLM run.
3. **New agent type:** decide whether it self-traces. Add it to the self-traced policy only when it already produces its own LangSmith calls; otherwise supply or adapt its trajectory format for replay.
4. **Retry-policy change:** keep plugin prediction aligned with Harbor queue semantics, retain attempt-scoped IDs, and test final-link behavior across retry boundaries.
5. **Before dispatch:** run both socket-restricted unit commands and `make lint` from `libs/evals`. Then, if needed, run the credentialed Harbor target as an operational validation—not as a substitute for the unit suite.
