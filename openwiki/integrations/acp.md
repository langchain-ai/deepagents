---
type: integration
title: Agent Client Protocol Integration
description: How the generic Deep Agents ACP adapter maps editor sessions to LangGraph, and how dcode supplies policy, tools, MCP authority, and fenced durable persistence.
tags: [acp, dcode, langgraph, persistence, mcp]
sources:
  - id: openwiki-source-ffc41789c892ca61e2829a4c
    resource: repo://libs/acp/deepagents_acp/server.py
  - id: openwiki-source-1ffb4d0f447fcc4e9ca248ef
    resource: repo://libs/acp/deepagents_acp/utils.py
  - id: openwiki-source-bb78950c8b36b7b9f6746e96
    resource: repo://libs/acp/pyproject.toml
  - id: openwiki-source-7e35b128eb8d72a38c6e32c3
    resource: repo://libs/acp/tests/test_stdio_handshake.py
  - id: openwiki-source-4d4186e9d62fb4abe495cdd0
    resource: repo://libs/code/deepagents_code/acp.py
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-91c9283d1547adfffd627c43
    resource: repo://libs/code/deepagents_code/thread_ownership.py
  - id: openwiki-source-7ba50bd13eb62341a2061ef9
    resource: repo://libs/code/pyproject.toml
  - id: openwiki-source-5dc287d30945406e0821cb29
    resource: repo://libs/code/tests/integration_tests/test_acp_mode.py
  - id: openwiki-source-e0e6f6b6ce0dbf7a671d682f
    resource: repo://libs/code/tests/unit_tests/test_main_acp_mode.py
generated: { by: "openwiki/0.4.2", at: "2026-12-04T08:03:42.846Z" }
verified:
  - by: openwiki/0.4.2
    at: 2026-12-04T08:03:42.846Z
---

# Agent Client Protocol Integration

[Agent Client Protocol (ACP)](https://agentclientprotocol.com/overview/introduction) lets an editor communicate with an agent process over stdio. `deepagents-acp` provides `AgentServerACP`, a protocol adapter between ACP sessions and a LangGraph graph. It does **not** select a dcode model, construct dcode tools, set dcode approval policy, or select durable storage; the host supplies those concerns.

`dcode --acp` is such a host. It runs an ACP server rather than the Textual UI, while still entering through `cli_main`, enforcing managed configuration, and resolving approval policy. Treat it as a separate stdio-server lifecycle, not an interactive-client lifecycle exposed to an editor.

## Compatibility and responsibility boundary

`deepagents-acp` 0.1.0 requires Python `>=3.11,<4.0`, depends on `agent-client-protocol>=1.0.0,<2.0.0`, and leaves `deepagents` unpinned. `deepagents-code` 0.2.16 requires Python `>=3.14,<3.15`, pins `deepagents==0.7.44`, and requires `deepagents-acp>=0.1.0,<1.0.0`; it exposes both `deepagents-code` and `dcode` as console commands. A dcode ACP installation therefore follows dcode's stricter Python and Deep Agents constraints rather than the generic adapter's standalone Python floor.

The generic server accepts either a compiled graph or a factory taking `AgentSessionContext(cwd, mode, model)`. Mode and model selectors require the factory form and are rejected for a directly supplied compiled graph. The adapter dynamically resolves ACP's `SessionConfigOption` wrapper, allowing selector construction with both the 0.8.x wrapped shape and the 0.9+ bare-option shape despite its ACP 1.x dependency declaration.

```mermaid
flowchart TD
    Editor["ACP editor"] --> Transport["stdio ACP connection"]
    Transport --> Dcode["dcode ACP process"]
    Dcode --> Adapter["ACP graph adapter"]
    Adapter --> Factory["session graph factory"]
    Factory --> Graph["LangGraph graph"]
    Graph --> Saver["dcode owned SQLite saver"]
    Factory --> Tools["dcode tools and configured MCP tools"]
```

*The adapter maps protocol operations to a graph. The dcode host supplies the factory, tool surface, policy, and persistent saver.*

## Session lifecycle and durable recovery

At initialization, the adapter advertises image prompt capability and advertises session loading only when `load_sessions=True`. `new_session` generates an ACP session ID, records the supplied cwd and ACP MCP descriptors, initializes available mode/model selections, and persists ACP metadata when loading is enabled. The ACP session ID is the LangGraph `thread_id`; persisted metadata marks the thread ACP-owned and records cwd plus selected mode/model.

`session/load` is deliberately restrictive: loading must be enabled, the graph must have a checkpointer, the checkpoint must be marked as an ACP session, and the requested cwd must equal the recorded cwd. Valid persisted mode/model choices are restored only when still advertised by the host; restoration that changes a factory default rebuilds the graph. The adapter replays persisted human messages, visible assistant content and reasoning, tool calls/results, and plans, excluding content marked `lc_source="local_context"`.

A prompt against a graph without a checkpointer is given `MemorySaver`, which permits the turn but not process-restart recovery. Durable recovery thus requires a host-provided surviving checkpointer. The generic adapter keeps one active graph instance and replaces it when the active session changes; a factory must derive the graph from its `AgentSessionContext`, rather than assume a graph instance per ACP session. Setting a configuration option accepts strings only, validates advertised mode/model values, resets the graph, and persists the selection for load-enabled sessions.

## dcode durable thread fencing

Dcode turns the generic session thread into a fenced durable resource. Its ACP wrapper acquires a `ThreadLease` on the first session-configuration request, adds the lease token to graph configuration, and releases held leases when a session is forgotten or serving exits. The ownership-aware SQLite saver validates that token while holding a cross-process writer guard for checkpoint and pending-write mutations. A stale token, a released client, or a thread held by another server cannot mutate the checkpoint. Thread deletion first acquires a lease and uses the same guard, refusing deletion while another client owns the thread.

```mermaid
sequenceDiagram
    participant Client as ACP client
    participant Adapter as ACP adapter
    participant Factory as dcode graph factory
    participant Lease as Thread lease
    participant Saver as Owned SQLite saver
    Client->>Adapter: New session or load session
    Adapter->>Factory: Build graph for session context
    Factory-->>Adapter: Checkpointed graph
    Adapter->>Lease: Get session configuration
    Lease-->>Adapter: Ownership token
    Adapter->>Saver: Mutate thread with token
    Saver-->>Adapter: Validate and save
    Adapter-->>Client: Response or replay
```

*For dcode, configuration generation leases the ACP thread and makes its fencing token available to persistence.*

## Prompts, updates, and cancellation

For a prompt, the adapter converts text and image blocks to LangChain content. A resource URI below the session root is made relative; embedded text and blobs become text, with blobs represented as data URIs. Audio input is unsupported and raises `NotImplementedError`. The adapter advertises image input only, although normalized assistant output with base64 audio can be projected as an ACP audio block.

The graph streams in `messages` and `updates` modes with subgraphs enabled. Only top-level assistant content and plaintext reasoning are sent: subagent output and `local_context` content stay internal, while redacted or encrypted reasoning has no visible reasoning field. Tool-call argument chunks are accumulated until their JSON parses, then become a tool-start update. Filesystem and shell tools receive ACP kinds; edit diffs need both old and new text; execute output is formatted; and `write_todos` becomes a plan update. Replay shares the content and tool projection helpers, so live and recovered output follow the same representation.

Cancellation is adapter-local per ACP session. `cancel` marks a session, a new prompt clears an old mark, and the prompt loop checks before and during graph streaming. A seen mark returns `stop_reason="cancelled"`; normal completion returns `end_turn`.

```mermaid
flowchart TD
    Prompt["ACP prompt blocks"] --> Convert["Convert supported blocks"]
    Convert --> Stream["Graph messages and updates"]
    Stream --> Interrupt{"HITL interrupt"}
    Interrupt -->|"No"| Project["Project visible content and tools"]
    Project --> Client["ACP session updates"]
    Interrupt -->|"Yes"| Permission["Request ACP permission"]
    Permission --> Resume["Resume graph with decisions"]
    Resume --> Stream
    Stream --> Cancel{"Session cancelled"}
    Cancel -->|"Yes"| Cancelled["Cancelled response"]
    Cancel -->|"No"| Finished["End turn response"]
```

*The adapter mediates supported input, graph streaming, permission detours, and cancellation; it does not implement the graph's tools.*

## Permissions and remembered approvals

ACP can express fixed permission decisions, so the adapter translates supported human-in-the-loop action requests and resumes the graph with `Command(resume={"decisions": ...})`. A free-form LangGraph `interrupt()` payload is rejected rather than guessed at. It waits for the stream iterator to close before reading state for an interrupt, avoiding a stale persistent-checkpoint snapshot. A cancelled editor permission dialog becomes rejection.

"Always allow" is adapter memory scoped to the ACP session, not checkpointed state. Non-`execute` tools are remembered by name. `execute` reuse is stricter: it requires canonical JSON for complete arguments and the current cwd, mode, and model. A changed command or context needs review. A `write_todos` update is auto-approved only while an existing plan remains incomplete; rejecting or cancelling plan review clears the plan.

Dcode resolves approval mode before ACP startup instead of treating raw flags as authoritative. YOLO requires acknowledgement made previously in the interactive TUI. `--auto-classifier-model` is valid only for resolved Auto mode. In Auto mode, dcode's adapter wrapper stores trusted Auto state, adds literal text-prompt metadata with a turn ID, and streams with `CLIContextSchema`.

## dcode startup and MCP authority

`cli_main` checks raw `--acp` before Textual dependency checks, so ACP does not require Textual. After parsing and the managed-configuration health gate, ACP dispatch resolves approval mode, validates YOLO and Auto-only classifier use, lazily imports ACP dependencies, then calls `_run_acp_cli_async`. Missing or incompatible ACP dependencies exit 1 with upgrade guidance. `--no-mcp` and `--mcp-config` together exit 2.

Before serving, `_run_acp_cli_async` resolves the initial model and advertised models, creates built-in tools (and optional web search), loads configured MCP tools and asynchronous subagents, and opens and sets up the checkpointer. Its per-session factory applies the editor session's cwd and selected model to `create_cli_agent`; resolved mode enables Auto routing or YOLO bypass. An explicitly missing MCP configuration or a fatal MCP loading error stops startup; MCP resources are cleaned up after serving.

ACP-provided `mcp_servers` descriptors are retained as generic-adapter session data but are not passed through `AgentSessionContext` or converted into tools. This is an authority boundary: dcode obtains MCP tools from its own configuration and plugin discovery under dcode's trust policy, not from an editor asking the bridge to launch a server. See [MCP Integration](mcp.md) for MCP configuration, trust, and authentication.

### Editor launch

Install dcode and configure an ACP-capable editor to launch it over stdio:

```sh
uv tool install -U deepagents-code
```

```json
{
  "agent_servers": {
    "Deep Agents Code": {
      "type": "custom",
      "command": "dcode",
      "args": ["--acp", "--model", "anthropic:claude-sonnet-5"]
    }
  }
}
```

The process inherits provider credentials such as `ANTHROPIC_API_KEY`. A manually assembled environment must satisfy dcode's Python `>=3.14,<3.15`, pinned `deepagents==0.7.44`, and ACP-adapter constraints; the generic adapter's Python 3.11 floor alone is insufficient.

## Focused verification

The generic adapter's stdio handshake test launches a real `acp.run_agent(AgentServerACP(...))` process, negotiates the installed protocol version, and creates a session without invoking the graph factory. It catches transport and ACP SDK API drift before prompt execution.

The dcode integration smoke test launches `dcode --acp --no-mcp`, initializes over stdio, and creates a session. Unit tests exercise Auto classifier validation and provider resolution, release a held lease at server shutdown, deny another server loading a held thread, and reject writes bearing an ownership token from before transfer. Adapter tests additionally cover conversion and projection, local-context exclusion, cancellation isolation, session replay/cwd checks, selector restoration, interrupt checkpoint timing, and remembered-approval boundaries.
