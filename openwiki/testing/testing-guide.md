---
type: testing guide
title: Testing Guide
description: Focused, CI-equivalent test commands for Deep Agents filesystem and binary-media behavior, dcode shard planning, and package and release regression boundaries.
tags: [testing, deepagents, filesystem, media, sharding, ci]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-02T08:05:04.744Z
sources:
  - id: openwiki-source-a5116e7a92fd114b50b38c00
    resource: repo://.github/scripts/release/release_pr_test_evidence.py
  - id: openwiki-source-6e115e2c0860618907327d75
    resource: repo://.github/scripts/tests/release/test_release_please_workflow.py
  - id: openwiki-source-79c2270e5e8602cce058b8ee
    resource: repo://.github/scripts/tests/release/test_release_pr_test_evidence.py
  - id: openwiki-source-896a86077424a743b6627f69
    resource: repo://.github/workflows/_benchmark.yml
  - id: openwiki-source-164e2da859b5277df81c7d94
    resource: repo://.github/workflows/ci.yml
  - id: openwiki-source-39d54136e46ddcf03c3b97f8
    resource: repo://.github/workflows/refresh_shard_weights.yml
  - id: openwiki-source-006b62af9993da1b48c11de8
    resource: repo://libs/code/Makefile
  - id: openwiki-source-e414fe29f1096412fb230036
    resource: repo://libs/code/scripts/update_shard_weights.py
  - id: openwiki-source-ab97e56cec03fa0232d357a1
    resource: repo://libs/code/tests/unit_tests/_sharding.py
  - id: openwiki-source-669a6d1361755f2deb4515d2
    resource: repo://libs/code/tests/unit_tests/test_model_metadata.py
  - id: openwiki-source-f598809da8d8fbff2d7ae090
    resource: repo://libs/code/tests/unit_tests/test_server_manager.py
  - id: openwiki-source-506bc86bf648cf0f5371e3c4
    resource: repo://libs/code/tests/unit_tests/test_sharding.py
  - id: openwiki-source-303a7196a0e1a36cc078621b
    resource: repo://libs/deepagents/deepagents/middleware/_blob_offload.py
  - id: openwiki-source-fed4b84a38685f37e58018c5
    resource: repo://libs/deepagents/deepagents/middleware/filesystem.py
  - id: openwiki-source-0f308f1610986e2f3ed6d53c
    resource: repo://libs/deepagents/Makefile
  - id: openwiki-source-58bc0b41ad72708cee0fee6e
    resource: repo://libs/deepagents/tests/unit_tests/middleware/test_blob_offload.py
  - id: openwiki-source-10e4084b6aa57e5cc82620b3
    resource: repo://libs/deepagents/tests/unit_tests/test_end_to_end.py
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-a69daa62c9a3eb9a49f09bf9
    resource: repo://libs/talon/tests/test_host.py
  - id: openwiki-source-df8e616d4a20b5878bc1a05e
    resource: repo://libs/talon/tests/test_mcp_auth.py
  - id: openwiki-source-4d6726e17c8a0c78539a7d33
    resource: repo://libs/talon/tests/test_runtime.py
generated: { by: "openwiki/0.4.2", at: "2026-12-02T08:05:04.744Z" }
---

# Testing Guide

Run the narrowest package-owned route that crosses the behavior changed. For Deep Agents binary media, that normally means a middleware representation/integrity test and, when checkpointing, resumption, routing, or the agent/tool loop changed, an end-to-end agent test. Control-plane tests for sharding validate scheduling rather than product behavior.

## Package routes

From the package directory, install the test group with `uv sync --group test`, then use the package `Makefile`. These commands preserve the socket, parallelism, benchmark, and coverage policy used by the package rather than silently changing the test environment with an ad hoc `pytest` command.

| Change area | Directory | Focused route |
| --- | --- | --- |
| Deep Agents blob encoding, hydration, or failure behavior | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/middleware/test_blob_offload.py` |
| Deep Agents agent-level blob/checkpoint behavior | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/test_end_to_end.py` |
| Deep Agents video/media ordering | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/middleware/test_filesystem_video.py` |
| dcode configuration or server handoff | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_config.py` or `make test TEST_FILE=tests/unit_tests/test_server_manager.py` |
| dcode model switching | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_model_metadata.py` |
| dcode shard planner and parser | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_sharding.py` |
| Talon behavior | `libs/talon` | `make test TEST_FILE=tests/<path>.py` |
| Release workflow assertions | repository root | `python -m pytest .github/scripts/tests/release/test_release_please_workflow.py -v` |
| Release evidence-reuse decision | repository root | `python -m pytest .github/scripts/tests/release/test_release_pr_test_evidence.py -v` |

Deep Agents' focused unit route is `make test TEST_FILE=...`: it uses pytest xdist, disables non-Unix sockets while allowing Unix sockets, disables benchmarks, and collects coverage. Its separate `make integration_test` route uses a 30-second timeout. dcode applies the same focused unit-test socket and benchmark policy and has its own 30-second integration route. Talon's focused route first runs WhatsApp bridge tests, then pytest with xdist, the socket policy, a ten-second timeout, and coverage.

For performance changes, use `make bench` (or `make bench-memory` where applicable). The reusable benchmark workflow installs the package test group and invokes those targets under CodSpeed wall-time or memory instrumentation; it is not the ordinary correctness-test route.

## Deep Agents filesystem and binary media

`FilesystemMiddleware(..., offload_binary_content=True)` is an optional persistence boundary for inline binary content. It content-addresses valid inline base64 payloads by SHA-256, uploads bytes beneath `blobs/`, and replaces the checkpointed block with a `deepagents_blob` reference. Before a model call, referenced content is downloaded and verified against that digest, then restored as base64. A missing, malformed, unreadable, or digest-mismatched reference becomes a text notice rather than unverified model input. Offloading is best-effort: an upload failure leaves the original payload inline.

A `CompositeBackend` may route `blobs/` to a backend distinct from the rest of the agent filesystem. Conversely, enabling offload when that prefix routes to a `StateBackend` warns and has no effect, because the bytes would still live in checkpointed state.

```mermaid
flowchart TD
    Tool["tool or human inline media"] --> Offload["upload bytes by SHA-256"]
    Offload --> Stub["checkpoint blob reference"]
    Stub --> Hydrate["download and verify before model call"]
    Hydrate --> Model["model receives base64 media"]
    Hydrate --> Notice["missing or invalid blob notice"]
    Notice --> Model
```

*Offload keeps binary bytes out of persisted messages while hydration preserves the model-facing media boundary and rejects untrusted stored bytes.*

### Select tests by observable boundary

Use `tests/unit_tests/middleware/test_blob_offload.py` when changing how a message is represented at the middleware boundary. It covers arbitrary tool results, standard and OpenAI-style data URLs, `Command` message updates, passthrough of non-inline URLs, upload failure fallback, malformed references, and tamper detection. Add a focused case there for a new block representation or integrity/failure rule.

Use `tests/unit_tests/test_end_to_end.py` when the behavior depends on the compiled agent rather than merely block rewriting: filesystem reads and human images must checkpoint as references while the model gets bytes; resumed threads rehydrate from the blob snapshot even if the source file changes; blobs are downloaded once per run and may batch; and a routed blob backend supports tool screenshots. The same suite tests state-backed disablement and the user-visible missing-blob notice. Cover both sync and async paths where the changed boundary is shared by `invoke` and `ainvoke`.

Keep other media tests at their distinct boundary. Video sampling and the ordering of synthetic media after a tool-result batch belong in `test_filesystem_video.py`; summarization's durable inline-media behavior belongs in summarization middleware tests. Run an end-to-end agent test in addition to a narrow middleware test only when the change affects graph state, checkpoint/resume lifecycle, backend routing, tool execution, or what the model actually receives.

## dcode scheduling and shard-weight refresh

The dcode planner assigns whole discovered test files to one CI shard using deterministic greedy packing of recorded per-file weights. An unknown file receives the median known weight. A file whose weight exceeds half the ideal per-shard budget is collected on every shard and node IDs are hash-partitioned, retaining exactly-once execution even when weights are stale. Stale data therefore harms balance, not correctness.

`make shard-weights` is a local regeneration aid: it runs the full dcode unit suite with the CI-like socket and benchmark flags and emits all setup, call, and teardown durations to `scripts/update_shard_weights.py`. It writes per-file totals. Do not treat laptop measurements as an equivalent replacement for the scheduled refresh.

The `refresh_shard_weights.yml` workflow runs weekly (and on manual dispatch) on `ubuntu-latest`, installs the dcode test group, and records the whole unit suite once with CI's test flags plus `--durations=0 --durations-min=0`. It deliberately retains duration output when tests fail, warning rather than aborting the measurement step. It derives the shard count from the `test-code` matrix in `ci.yml`, currently six, so the comparison cannot drift from CI's configured parallelism.

```mermaid
flowchart TD
    Suite["whole dcode unit suite on CI runner"] --> Durations["setup call teardown durations"]
    Durations --> Fresh["fresh per-file weights"]
    Current["current weights"] --> Compare["plan both at CI shard count"]
    Fresh --> Compare
    Compare --> Gate{"slowest shard improves by 10 percent"}
    Gate -->|"yes"| Write["write weights and open or update PR"]
    Gate -->|"no"| Skip["leave weights unchanged and create no PR"]
```

*The refresh evaluates current and fresh packing against the same fresh durations and creates automation work only when the configured balance threshold is met.*

The comparison predicts each plan's slowest shard using those fresh test durations, then rewrites `shard_weights.json` only if fresh packing improves it by at least `MIN_IMPROVEMENT` (10%). When changed, the workflow uses an app token to force-push its automation branch and create or update the PR; otherwise it reports `changed=false` and creates no PR. Test planner or duration-parser changes with `test_sharding.py`, and use the workflow's exact duration command and CI-derived shard count when validating refresh behavior.

## Other focused regression boundaries

### dcode launch and model ownership

dcode is client/server software: the client prepares a session while the server owns model construction and the graph. Use `test_server_manager.py` for serialized filesystem-tool allowlists, relative MCP path normalization, policy ownership, and server lifecycle. Use `test_model_metadata.py` for validation before model construction, distinguishable workspace/metadata failures, rollback after a failed switch, and auxiliary selection in the server runtime environment.

### Talon lifecycle and MCP authentication

Talon runtime tests require tool and MCP graph replacement to be transactional, preserve the graph that raised an approval interrupt until that approval resumes, scope authorization handlers to an invocation, and retain a request conversation ID as the graph thread ID across turns. Host lifecycle tests require failed channel startup to unwind started and partially started channels and the agent without starting the scheduler, require shutdown to continue after a component stop error, and preserve the provider conversation ID separately from the namespaced agent thread used for a reply.

Use `tests/test_mcp_auth.py` for token persistence, callback registration, OAuth discovery, device flow, and client registration. Its security boundary includes private credential storage, safe callback handling, and refusal of unsafe resource metadata, private DNS targets, and discovered redirects before credentials are sent.

### Release automation

Run `test_release_please_workflow.py` when release-please dependencies, conditions, pending-release deferral, dispatch, or package wiring changes. Release maintenance fails closed on missing release-PR output, defers rather than polls while a release is pending inside serialized maintenance, and a post-publish dispatch resumes deferred work.

Run `test_release_pr_test_evidence.py` for reuse gates. Reuse is fail-closed: it requires the matching squash release PR, successful complete package and Python CI legs, only the package changelog differing in release code, merge-parent ancestry, and byte-equivalent tracked import-package wheel files except known generated files. Failure yields `reuse=false` and a full suite. The tests also ensure gates apply only to selected setup and unit steps, wheel import checks always run, and the release package-to-CI-job mapping stays aligned.

## Completion checklist

1. Run the owner package's focused `make test TEST_FILE=...` command and its lint target when applicable.
2. For Deep Agents binary media, run `test_blob_offload.py` for representation or integrity changes; also run `test_end_to_end.py` for graph, state, routing, resume, or model-observable behavior.
3. For dcode sharding, run `test_sharding.py`; only use the weekly workflow's full-suite CI-run duration capture to decide an automated refresh.
4. Pair Talon host, runtime, or MCP changes with the corresponding focused target.
5. Pair release automation edits with both release-focused Python test files, and run `python -m pytest .github/scripts/tests -v` when shared assumptions change.
