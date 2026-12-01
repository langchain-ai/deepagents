---
type: testing guide
title: Testing Guide
description: Package-local test routes and focused regression targets for Deep Agents SDK filesystem and media behavior, dcode launch and model flows, Talon host and MCP authentication, and release automation.
tags: [testing, deepagents, dcode, talon, release-automation, regression-tests]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-a5116e7a92fd114b50b38c00
    resource: repo://.github/scripts/release/release_pr_test_evidence.py
  - id: openwiki-source-6e115e2c0860618907327d75
    resource: repo://.github/scripts/tests/release/test_release_please_workflow.py
  - id: openwiki-source-79c2270e5e8602cce058b8ee
    resource: repo://.github/scripts/tests/release/test_release_pr_test_evidence.py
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
  - id: openwiki-source-0f308f1610986e2f3ed6d53c
    resource: repo://libs/deepagents/Makefile
  - id: openwiki-source-ba53b2ab73965694b2510a58
    resource: repo://libs/talon/Makefile
  - id: openwiki-source-a69daa62c9a3eb9a49f09bf9
    resource: repo://libs/talon/tests/test_host.py
  - id: openwiki-source-df8e616d4a20b5878bc1a05e
    resource: repo://libs/talon/tests/test_mcp_auth.py
  - id: openwiki-source-4d6726e17c8a0c78539a7d33
    resource: repo://libs/talon/tests/test_runtime.py
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# Testing Guide

Run the narrowest package-owned route that reaches the changed observable boundary. Product tests exercise an SDK graph, dcode client/server boundary, or Talon host boundary; sharding and release workflow tests validate the control plane that schedules or releases those products. They complement, rather than replace, a focused behavior test.

## Package routes

Each library is independently developed under `libs/`. Use `uv sync --all-groups` in the package being changed, and prefer its `Makefile`; warnings are errors under the packages' pytest configuration.

| Change area | Directory | Focused route |
| --- | --- | --- |
| Deep Agents SDK filesystem, media, or graph behavior | `libs/deepagents` | `make test TEST_FILE=tests/unit_tests/test_end_to_end.py` |
| dcode configuration, server launch, or workspace handoff | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_config.py` or `make test TEST_FILE=tests/unit_tests/test_server_manager.py` |
| dcode model endpoint and switching behavior | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_model_metadata.py` |
| dcode scheduler policy | `libs/code` | `make test TEST_FILE=tests/unit_tests/test_sharding.py` |
| Talon host, runtime, model, media, or MCP behavior | `libs/talon` | `make test TEST_FILE=tests/<path>.py` |
| Talon MCP OAuth credentials and discovery | `libs/talon` | `make test TEST_FILE=tests/test_mcp_auth.py` |
| Release-please workflow assertions | repository root | `python -m pytest .github/scripts/tests/release/test_release_please_workflow.py -v` |
| Release test-evidence decision | repository root | `python -m pytest .github/scripts/tests/release/test_release_pr_test_evidence.py -v` |

`make test` in `deepagents` and dcode runs pytest with xdist, disables non-Unix sockets while allowing Unix sockets, disables benchmarks, and collects coverage. dcode's `make integration_test` is a separate network-capable integration route with a 30-second timeout. Talon's `make test` first runs its WhatsApp bridge JavaScript tests, then runs pytest with xdist, the socket policy, a ten-second timeout, and coverage. Do not replace these commands with an ad hoc `pytest` invocation when validating the package contract.

## Deep Agents SDK: filesystem and media regressions

The SDK test should exercise the compiled agent with a fake model and a real test backend, not only a helper. `test_end_to_end.py` covers the baseline agent/tool loop and filesystem integration across filesystem, state, and store backends. When a filesystem permission change affects denial, enumeration, inheritance, or asynchronous execution, run this end-to-end target and add the more surgical permissions or middleware target as appropriate.

For media behavior, keep the test at the point where a `read_file` result becomes model input. The regression suite verifies that media is emitted after the corresponding tool result and that an invalid or unsupported file becomes a bounded fallback message without discarding media that was already accepted. Video-specific changes belong in `tests/unit_tests/middleware/test_filesystem_video.py`; compaction or durable inline-media representation belongs in the summarization middleware tests.

```mermaid
flowchart TD
    Request["agent request"] --> Tool["filesystem tool result"]
    Tool --> Media["bounded media result"]
    Media --> Model["next model call"]
    Tool --> Fallback["invalid media fallback"]
    Fallback --> Model
```

*Filesystem media is supplementary model input after tool results; failures are represented safely rather than silently changing the rest of the turn.*

## dcode: launch, configuration, and model ownership

dcode is client/server software: the client prepares a session and the server owns model construction and the graph. Focused test selection should follow that boundary.

- Use `test_config.py` for dotenv reload, precedence and provenance, redaction, and configuration state that crosses a restart or server handoff. In particular, test project changes that must restore the user's LangSmith environment rather than retain agent-owned overrides.
- Use `test_server_manager.py` for `ServerConfig` serialization and child-server lifecycle. It protects the fail-closed filesystem-tool allowlist, normalization of a project-relative MCP path before the process boundary, ownership of session versus project policy, readiness selection, and cleanup after cancelled or failed startup.
- Use `test_model_metadata.py` for private model metadata/catalog endpoints and client model selection. Requests are validated before model construction; workspace conflict, validation, and unavailable-runtime failures remain distinguishable; a failed switch must leave the app's active selection and metadata unchanged. Auxiliary selectors resolve in the server's saved environment without retargeting the main model.

```mermaid
sequenceDiagram
    participant Client
    participant Launcher
    participant Server
    Client->>Launcher: build ServerConfig
    Launcher->>Server: export config and start
    Client->>Server: request metadata or switch
    Server-->>Client: validated metadata or status failure
```

*The focused dcode targets test the process and ownership boundary rather than reconstructing provider state in the client.*

### dcode scheduling is control-plane coverage

`test_sharding.py` validates the deterministic planner, not dcode feature behavior. Whole test files are assigned using recorded durations; unknown files use the median weight; a file exceeding half the ideal shard budget is collected by every shard and split by node-ID hash. Stale weights may hurt balance but may not skip or execute a test twice. `make shard-weights` reruns the unit suite with durations and rewrites the weights file; the weekly workflow accepts an update only when fresh weights reduce predicted slowest-shard time by at least 10 percent.

## Talon: host, model, filesystem, and MCP boundaries

Talon is a local host that turns admitted channel events into runtime invocations and delivers replies. The following focused routes protect the state and security boundaries most likely to regress.

| Boundary | Focused target | What to preserve |
| --- | --- | --- |
| Host lifecycle and commands | `tests/test_host.py` | startup unwind, shutdown completion, conversation/thread separation, `/mcp-reload`, and safe user-facing failures |
| Runtime graph replacement | `tests/test_runtime.py` | transactional tool/MCP replacement, approval-resume ownership, invocation-scoped authorization, and stable thread IDs |
| Model selection | `tests/unit_tests/test_model_selection.py` | operator-only persistence, unavailable fallback, selected-model context budget, and summarizer ownership |
| Assistant home | `tests/test_config.py` | safe initialization, existing approval-policy preservation, malformed-policy refusal, and symlink resistance |
| Media and file delivery | `tests/test_media.py`, `tests/unit_tests/test_file_sending.py` | untrusted inbound paths, bounded model image input, outbound-root containment, staging cleanup, and main-turn-only delivery |
| Channel admission | `tests/channels/test_slack.py`, `tests/channels/test_telegram.py`, `tests/channels/test_whatsapp.py` | exposure policy, sender authentication, conversation identity, and reply/media destination |
| MCP loading and auth | `tests/test_mcp.py`, `tests/test_mcp_auth.py` | sanitized status, partial availability, credential isolation, callback validation, and SSRF-resistant discovery |

Host startup starts the agent and channels before the scheduler. If a channel fails—including after partial acquisition—the host unwinds started components and does not start scheduling; shutdown continues after individual stop failures. The provider conversation ID used for replies is distinct from the namespaced runtime thread ID.

Talon model-selection tests require operator-only changes, persist an available choice across reset and restart, clear it on default selection, and use the selected model's context budget and summarizer while subagents retain the startup summarizer. A persisted but unavailable choice is flagged and falls back to the startup model.

Runtime replacement is transactional: a failed MCP/tool replacement leaves the working graph in place. An invocation interrupted for approval resumes against the graph that raised the interrupt, even when a later replacement has been built; authorization handlers remain scoped to the invocation, and a request conversation ID remains the graph thread ID across turns. `/mcp-reload` does not invoke the agent and gives generic success, unavailable, or failure results.

Talon media tests treat documents as untrusted path notices without reading their contents, permit only bounded image blocks for model input, and reject outbound paths outside the trusted root. Send-file tests verify backend bytes, safe displayed names and captions, reject unreadable or oversized files before delivery, prohibit subagent delivery, and remove privately staged files after success or failure. Discord attachment coverage likewise requires local paths, images before documents, preservation of good attachments when peers fail, and no attachment delivery for an unadmitted sender.

### Channel, archive, and pairing state

Open exposure accepts all messages only after explicit acknowledgement. Self exposure accepts only self-originated or configured operator input; allowlist exposure accepts configured conversations or mention patterns. Telegram rejects group and untrusted private messages. WhatsApp requires a boolean self marker plus self-chat context, and must not dispatch the bot's outbound message to another chat. Slack requires both tokens without rendering them, filters unsafe event classes before dispatch, uses channel-thread identity for mentions, preserves reply/upload thread destinations, and escapes unauthorized controls and mentions.

Archive tests keep retrieval and clear operations scoped to channel and chat, retain bounded paginated transcript access, cancel active work before a reset deletes applicable history, and keep failed deletion registration for retry. History-profile coverage refuses unsafe/malformed embedding configuration without credentials, requires an explicit reindex when vector-space identity changes while retaining transcripts, and verifies a timed-out search releases capacity.

Pairing tests cover provider-bound, expiring one-use codes and fail-closed storage. Administration stays operator-only. Revocation cancels active work, pauses the sender's jobs, rejects or withholds their scheduled runs until reapproval, and does not revoke environment-configured senders.

### MCP authentication

Use `test_mcp_auth.py` for token persistence, OAuth redirects/discovery, device flow, and client-registration changes. Token files are private, server URL contributes to their identity, expiry persists as an absolute value, malformed credential contents do not leak, and forced authorization preserves existing credentials until replacement succeeds. Callback URLs must be registered and safe; discovery rejects private DNS, unsafe metadata, and redirects before credentials are sent. Device-flow output may show the user code and verification URL but not the device secret.

MCP loading has a separate availability contract: unauthenticated OAuth servers and connection failures become safe status results without loaded tools or transport details, while another healthy configured server may still load.

## Release automation

Run `test_release_please_workflow.py` whenever release-please job dependencies, conditions, permissions, pending-release deferral, dispatch, or package wiring changes. These tests evaluate condition structure rather than merely searching YAML strings: downstream jobs must declare every referenced `needs` job and run only after a successful release-please result with a nonempty PR list. The workflow keeps maintenance serialized inside the release-please concurrency group, skips release commits before they enter it, defers rather than polls when a release is pending, and uses a post-publish dispatch to resume maintenance.

Run `test_release_pr_test_evidence.py` for evidence reuse or release workflow test gates. Reuse is fail-closed: it requires a matching squash release PR, complete successful package/Python CI legs, package code differing only by its changelog, correct ancestry, and byte-equivalent tracked wheel import files except known generated files. Otherwise it reports `reuse=false` and the caller runs the full suite. Reuse gates selected setup and unit-test steps only; wheel import checks always run, and the release package-to-CI-job mapping must remain aligned.

## Completion checklist

1. Run the owning package's focused route, then `make lint` when the package exposes it.
2. Run the SDK end-to-end target for filesystem or media behavior, adding its narrower middleware test when the representation/order is the change.
3. For dcode, pair launch/configuration edits with `test_config.py` or `test_server_manager.py`; pair server-owned model changes with `test_model_metadata.py`.
4. For Talon, pair host/runtime/MCP changes with the matching target above; OAuth changes require `test_mcp_auth.py` as well as MCP loading tests when availability changes.
5. For release changes, run both release-focused Python files, then `python -m pytest .github/scripts/tests -v` when shared automation assumptions changed.
