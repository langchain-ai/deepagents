---
type: operator workflow guide
title: Run a dcode Session
description: Run dcode through ACP, the interactive TUI, or a bounded headless session, including local-server readiness, durable workspace binding, remote transport invariants, interrupts, cancellation, and cleanup.
tags: [dcode, cli, sessions, headless, acp, server-lifecycle, hooks]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
sources:
  - id: openwiki-source-074ce96a8baea27a6c43328b
    resource: repo://libs/code/deepagents_code/client/launch/server.py
  - id: openwiki-source-b7d66cbdbe9dae9f133a7c5e
    resource: repo://libs/code/deepagents_code/client/remote_client.py
  - id: openwiki-source-439d3e6c6f1b62e6d282df3f
    resource: repo://libs/code/tests/unit_tests/test_remote_client.py
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Run a dcode Session

`dcode` has three execution surfaces: the interactive Textual UI, a one-task headless run, and ACP. Interactive and headless sessions use an app-owned loopback LangGraph server through `RemoteAgent`; ACP dispatches to its protocol server before stdin is considered. The server, rather than the client, authorizes a thread's durable workspace and selected runtime. See [code agent architecture](../architecture/code-agent.md), [ACP](../integrations/acp.md), [installation and updates](../operations/dcode-install-and-update.md), [quickstart](../quickstart.md), and [testing guide](../testing/testing-guide.md).

## Choose the execution surface

```bash
# Interactive UI, optionally with an initial prompt
dcode -M anthropic:claude-sonnet-4-5 -m "review this repository"

# One bounded headless task
dcode -n "run the focused tests" --max-turns 8 --timeout 600

# Explicit stdin becomes a headless task
git diff | dcode --stdin --skill code-review -q

# Agent Client Protocol service
dcode --acp
```

Before dispatch, the CLI validates JSON `--model-params` and `--profile-override`, resolves the summarization model once, and computes retry configuration for the provider that will build the selected model. dcode owns the retry budget: provider retry parameters in `--model-params` are overridden; use `--max-retries` or `[retries].max_retries` instead.

ACP is selected **before** stdin handling. It resolves approval mode, requires an earlier interactive acknowledgement for YOLO, accepts `--auto-classifier-model` only in ACP Auto mode, and rejects `--no-mcp` with `--mcp-config`. For other session launches, finalized stdin selects the surface: a nonempty `non_interactive_message` runs headless, otherwise dcode opens the TUI.

```mermaid
flowchart TD
    Parse["Parse arguments and resolve model retry profile"] --> ACPChoice{"ACP requested"}
    ACPChoice -->|yes| ACPCheck["Validate approval and MCP options"]
    ACPCheck --> ACPRun["Run ACP server"]
    ACPChoice -->|no| Normalize["Normalize stdin for session launch"]
    Normalize --> HeadlessChoice{"Headless message present"}
    HeadlessChoice -->|yes| HeadlessRun["Run one headless task"]
    HeadlessChoice -->|no| TUIRun["Launch Textual UI"]
```

*ACP bypasses stdin-based mode selection; stdin only decides between the non-ACP surfaces.*

### Session-only argument rules

- `--max-turns`, `--timeout`, `--quiet`, `--no-stream`, and rubric options require a headless message. `--goal` is interactive-only and cannot be combined with an initial message or skill.
- `--auto-classifier-model` is rejected for headless runs and sandboxed interactive runs. An explicit `--auto-approve` or `--yolo` in headless mode is warned about and ignored.
- `--no-mcp` and `--mcp-config` are mutually exclusive. An explicit MCP configuration is preflight-validated before local-server spawn.
- Help-only and selected diagnostics avoid settings bootstrap and heavy runtime imports.

## Local runtime startup, readiness, and workspace handoff

The TUI and headless runner enter `start_server_and_get_agent`—headless via `server_session`. It captures project context, validates explicit MCP input, derives `ServerConfig`, scaffolds an owned temporary runtime directory, and launches a loopback `langgraph dev` subprocess. The client always waits for HTTP health. It waits for the `agent` graph when graph readiness is required; otherwise it waits only for resolved model metadata. The latter supports interactive startup reporting while graph assembly and MCP discovery continue server-side.

The server exposes a versioned launch snapshot at `GET /dcode/mcp/status`. It has a process epoch and monotonic revision, separate runtime states (`building`, `ready`, `failed`), and MCP states (`pending`, `settled`, `disabled`, `failed`). Status is produced by the server's single runtime build, avoiding a second client-side MCP discovery; public error text is sanitized before it is returned.

Once its readiness gate succeeds, the manager creates `RemoteAgent` and assigns cwd, a session workspace-policy claim, and a fingerprint. On a streamed turn, `RemoteAgent` requires a workspace, binds or verifies the thread through the workspace route, sends the server-returned descriptor as run context, and supplies thread-ownership headers after removing the incompatible configurable owner value. The server canonicalizes the directory, rejects client claims of project workspace policy, durably binds the thread, builds or validates the selected runtime before replying, and returns conflicts as HTTP 409.

```mermaid
sequenceDiagram
    participant Client as TUI or headless client
    participant Manager as Server manager
    participant Process as Server process
    participant Remote as RemoteAgent
    participant Runtime as Local runtime
    participant Graph as Agent graph
    Client->>Manager: Start with resolved configuration
    Manager->>Process: Scaffold and spawn loopback runtime
    Manager->>Process: Wait for health and readiness gate
    Manager->>Remote: Set workspace claim and fingerprint
    Client->>Remote: Stream turn with thread ID
    Remote->>Runtime: Bind or validate workspace
    Runtime->>Graph: Select workspace runtime
    Graph-->>Remote: Messages updates and custom events
    Remote-->>Client: Normalized stream events
```

*The client does not construct a local agent graph; the server validates the workspace and selects its runtime for every thread.*

### Remote transport invariants

`RemoteAgent` is a thin HTTP+SSE adapter around LangGraph `RemoteGraph`. It shallow-copies the complete incoming runnable configuration before replacing its nested `configurable` mapping. Consequently, top-level fields—including LangSmith trace `tags` such as `dcode:resume`—reach the remote run rather than being lost at the client/server seam. Do not narrow this copy to a whitelist when adding client metadata.

The app-owned endpoint is loopback traffic, not proxy traffic. SDK `RemoteGraph` clients are expected to bypass configured proxies for `127.0.0.1`, `localhost`, and `[::1]`; health polling likewise uses an `httpx.AsyncClient` with `trust_env=False` for a local server. This avoids routing session control, SSE streams, or health checks through an enterprise proxy even when `HTTP_PROXY` is set.

Startup cleanup is cancellation-safe. `ServerProcess.start()` serializes lifecycle work and reaps a child when spawning, post-spawn work, or health checks fail or are cancelled. If readiness or workspace setup fails after startup, `start_server_and_get_agent` stops the unhanded server. `PrespawnedServer` may overlap spawning with TUI first paint, but cancellation reaps an unadopted prespawn. `server_session` owns normal teardown and emits preserved debug-log notices after stopping the server.

The server child environment pins the active profile and prevents persistent or scoped overrides from replacing the profile, inherited Python path, or LangSmith carrier values. This keeps the child configuration aligned with its launcher and prevents unsafe interpreter-path injection.

## Headless lifecycle: resume, policy, hooks, and output

A headless run validates or selects its thread, runs `--startup-cmd` if configured, then reserves a resumed thread, resolves shell and hook policy, and enters `server_session` with `interactive=False`. It reads MCP status from the ready server rather than preloading metadata in the client; a non-quiet run reports the number of settled MCP tools when status is available. It streams the initial prompt and sends further `Command(resume=...)` streams only to resolve interrupts.

```mermaid
flowchart TD
    Begin["Select or resume thread"] --> Command["Run startup command when configured"]
    Command --> Reserve["Reserve resumed thread"]
    Reserve --> Policy["Resolve shell policy and client hooks"]
    Policy --> Server["Start server session"]
    Server --> Status["Read server MCP status"]
    Status --> Stream["Stream initial turn"]
    Stream --> Interrupt{"Interrupt pending"}
    Interrupt -->|no| Complete["Finish output and session hooks"]
    Interrupt -->|yes| Hook["Fulfill server hook interrupts"]
    Hook --> Decide["Apply HITL decisions"]
    Decide --> Resume["Resume with merged payload"]
    Resume --> Stream
```

*Headless execution does local setup before server startup; server-owned discovery is reported after readiness, and hook and approval interruptions are folded into the next graph resume.*

### Resume and startup command

A new invocation generates a new thread ID. `-r <id>` never degrades to a new thread: it checks existence, resume-age policy, and persisted directory compatibility before side effects, and reserves the existing thread before server startup. It can adopt the saved agent and, unless `-M` was supplied, the saved model. A model that no longer resolves produces a warning and falls back to the launch model; a workspace conflict remains fatal.

`--startup-cmd` is local pre-agent shell work, not prompt context. After resume validation but before reservation and local-server startup, dcode executes it with the project LangSmith environment restored. Launch failure, a 60-second timeout, and a nonzero exit warn but do not abort the task. Cancellation terminates and reaps the command; because reservation is later, cancellation there leaves a resumed thread unreserved.

### Approval policy and hook interruption

A headless run is deliberately non-interactive. Actual authorization derives from `--shell-allow-list`, not the ignored `--auto-approve` or `--yolo` flags:

- no allow-list disables shell access and auto-approves other tools;
- `recommended` or a concrete list enables shell access but interrupts shell calls for allow-list enforcement;
- `all` enables unrestricted shell access and auto-approves all tools.

Permission-request hooks override those middleware shortcuts so gated calls reach the hook runtime. Project hooks require explicit invocation trust: persisted interactive hook trust does not enable project hooks for a headless run.

The client establishes one hook identity for the headless turn and starts the hook session before prompt submission. Session and prompt hooks can add context, suppress the original prompt, or intentionally stop the run. Server lifecycle middleware conveys hook requests through LangGraph interrupts. The client validates each snapshot, deduplicates fulfillment by snapshot and invocation ID, fulfills hook interrupts before regular HITL decisions, and merges hook, HITL, and skill-trust responses into the next `Command(resume=...)`.

### Streaming, limits, status, and cancellation

`--quiet` routes console output, status, tool notices, HITL decisions, and errors to stderr, while response text writes directly to stdout; it still prints the thread ID for later resume. Normal streaming writes chunks as they arrive. `--no-stream` buffers final response text, while reasoning remains on stderr. Completed non-quiet runs can print invocation usage statistics and a completed background LangSmith thread link.

The initial stream counts as turn 1 and each HITL resume consumes another turn. An omitted `--max-turns` gets an internal safety default. The runner checks before the next resume and returns exit code 124 when its turn budget is exhausted. It maps Ctrl-C to 130, intentional hook stops to 0, and other errors to 1; its finalizer drains background hook work without replacing that selected exit code and releases any resumed thread lease.

Headless dispatch reports OSC 7501 `working` before execution and, in a `finally`, maps the exit to persistent `done`, `error`, or `clear`. The interactive application continuously tracks working, permission/question blockers, and the latest outcome until it closes.

Remote cancellation is best-effort for active runs. If a recovery-state write returns a busy conflict, the client cancels pending and running runs with bounded waits and retries that write once.

## Server runtime and shutdown

At local-server startup, the lifespan patches a compatible in-memory run scheduler to wake on insertion and begins cached runtime construction while the client polls for health. The runtime build resolves the model, performs MCP discovery once, constructs the agent and server-owned offload operation, and records launch progress. On shutdown, lifespan cancellation joins the prebuild, shuts down server extensions, and performs a bounded best-effort LangSmith trace flush.

Workspace runtimes snapshot their workspace environment and pin compatible tracing settings for the server process lifetime; a second workspace with incompatible LangSmith settings is refused rather than rerouting cached or concurrent runtimes. Thread leases and ownership tokens fence stale checkpoint writers.

`ServerProcess` serializes asynchronous start and restart actions, while a state lock protects synchronous teardown. Terminal `stop()` is idempotent and increments a stop generation. A restart captures that generation before stopping the old child; if terminal stop wins the race, replacement spawn is cancelled rather than recreating the server.

On POSIX, bootstrap uses a parent-death pipe and a dedicated process group. EOF before dispatch suppresses launch; EOF after dispatch triggers termination. Normal shutdown signals only that process group with `SIGTERM`, waits, and escalates to `SIGKILL`; it refuses to signal dcode's own group. Windows attempts Ctrl+Break and ultimately terminates the root process, so surviving descendants can be orphaned and are reported. Debug mode preserves and announces server logs after terminal restoration; ordinary teardown removes them.

## Focused validation

Run focused tests from `libs/code` when changing this workflow:

```bash
make test TEST_FILE=tests/unit_tests/test_main_args.py
make test TEST_FILE=tests/unit_tests/test_non_interactive.py
make test TEST_FILE=tests/unit_tests/test_headless_resume.py
make test TEST_FILE=tests/unit_tests/test_remote_client.py
make test TEST_FILE=tests/unit_tests/test_server_manager.py
make test TEST_FILE=tests/unit_tests/test_server_tracing.py
```

Protect ACP-before-stdin routing, headless-only argument errors, retry ownership, resume validation, startup-command ordering and cancellation before lease acquisition. Cover shell allow-list policy, explicit project-hook trust, hook interrupt deduplication and resume ordering, quiet/no-stream output, turn accounting, and exit code 124. For transport changes, test preservation of top-level trace tags and direct loopback connectivity with proxy environment variables set. For server changes, cover health and selected readiness gates, server-produced MCP launch status, workspace-policy refusal and HTTP 409 behavior, tracing compatibility, offload/cancellation recovery, and cancellation-safe server cleanup.
