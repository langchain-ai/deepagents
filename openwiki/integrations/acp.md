---
type: "Reference"
title: "Agent Client Protocol Integration"
openwiki_generated: true
verified:
  - by: openwiki/0.4.2
    at: 2026-11-29T08:04:04.517Z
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
generated: { by: "openwiki/0.4.2", at: "2026-11-29T08:04:04.517Z" }
---


# Agent Client Protocol Integration

[Agent Client Protocol (ACP)](https://agentclientprotocol.com/overview/introduction) lets an editor communicate with an agent process over stdio. `deepagents-acp` supplies `AgentServerACP`, a protocol adapter between ACP sessions and a LangGraph graph. It does **not** choose a model, construct dcode tools, set dcode approval policy, or select durable storage. A host supplies those concerns.

`dcode --acp` is such a host. It runs the ACP server in the dcode process instead of launching the Textual UI, but it enters through `cli_main` and still applies the managed-configuration gate and resolved approval policy. It is not the lifecycle of the interactive client repurposed for an editor.

## Compatibility and responsibility boundary

`deepagents-acp` 0.1.0 requires Python `>=3.11,<4.0`, depends on `agent-client-protocol>=1.0.0,<2.0.0`, and leaves `deepagents` unpinned. `deepagents-code` 0.2.16 requires Python `>=3.14,<3.15`, pins `deepagents==0.7.43`, and requires `deepagents-acp>=0.1.0,<1.0.0`. Therefore a dcode ACP installation follows dcode's stricter Python and Deep Agents constraints, not the generic adapter's standalone Python floor.

The generic server accepts either a compiled graph or a factory taking `AgentSessionContext(cwd, mode, model)`. Mode/model selectors require the factory form and are rejected for a supplied compiled graph. The adapter dynamically resolves ACP's `SessionConfigOption` compatibility wrapper so its selector construction works with the older 0.8.x API shape and the newer bare-option shape, despite its declared ACP 1.x dependency.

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

## ACP session graph and durable recovery

At initialization, the adapter advertises image prompt support and advertises session loading only when `load_sessions=True`. `new_session` generates an ACP session ID, records the supplied cwd and ACP MCP descriptors, initializes available mode/model selections, and persists ACP metadata when loading is enabled. The same session ID is the LangGraph `thread_id`; metadata marks the checkpoint as ACP-owned and records cwd plus selected mode/model.

`session/load` requires more than a matching identifier: loading must be enabled, the graph must have a checkpointer, the checkpoint must be marked as an ACP session, and the requested cwd must equal the recorded cwd. Valid persisted mode/model selections are restored only if the host still advertises them; changing a restored selection rebuilds a factory graph. The adapter replays human messages, visible assistant content/reasoning, tool calls/results, and plans, while excluding content marked `lc_source="local_context"`.

A prompt against a graph without a checkpointer receives `MemorySaver`, allowing that turn but not process-restart recovery. Durable loading consequently depends on a host-provided checkpointer that survives restart. The base adapter has one active graph instance and replaces it when the active session changes; a factory must construct from its `AgentSessionContext` rather than assume an adapter-managed graph per session.

Changing a config option accepts only strings, validates advertised mode/model values, resets the graph, and persists the changed selection when durable loading is enabled.

## dcode thread ownership

dcode turns the generic session thread into a fenced durable resource. Its ACP wrapper obtains a `ThreadLease` when session configuration is first requested, puts its token in graph configuration, and releases held leases when a session is forgotten or the server exits. The owned SQLite saver checks that token under a cross-process writer guard for checkpoint and pending-write mutations. A stale token, a released client, or a thread held by another server cannot write. Thread deletion temporarily acquires a lease and the same guard, refusing deletion when another client owns the thread.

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

*For dcode, configuration generation is the point where the ACP thread is leased and its token becomes available to persistence.*

## Prompt conversion, projection, and cancellation

For a prompt, the adapter converts text and image blocks to LangChain content. A resource URI under the session root is made relative; embedded text and blobs become text, with blobs represented as data URIs. Audio input is unsupported and raises `NotImplementedError`. The adapter advertises image input only, although normalized assistant output containing base64 audio can be projected as an ACP audio block.

The graph is streamed in `messages` and `updates` modes with subgraphs enabled. Only top-level assistant content and plaintext reasoning are sent: subagent output and `local_context` content stay internal, while redacted/encrypted reasoning has no visible reasoning field. Tool-call argument chunks are accumulated until their JSON parses, then projected as a tool start. Filesystem and shell tools receive ACP kinds; edit diffs need both old and new text; execute output is formatted; and `write_todos` becomes a plan update. Replay uses the same content/tool projection helpers, keeping live and recovered output consistent.

Cancellation is adapter-local per ACP session. `cancel` marks the session, each new prompt clears an old mark, and the prompt loop checks before and during graph streaming. A seen mark returns `stop_reason="cancelled"`; normal completion returns `end_turn`.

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

*The adapter mediates supported input, graph streaming, permission detours, and cancellation; it does not own the graph's tool implementation.*

## Permissions and remembered approvals

ACP can express fixed permission decisions, so the adapter translates supported Human-in-the-loop action requests and resumes the graph with `Command(resume={"decisions": ...})`. A free-form LangGraph `interrupt()` payload is rejected rather than guessed at. It waits for the stream iterator to close before reading state for an interrupt, avoiding a stale persistent-checkpoint snapshot. A cancelled editor permission dialog becomes rejection.

"Always allow" is adapter memory, scoped to the ACP session; it is not checkpointed. Non-`execute` tools are remembered by name. `execute` reuse is stricter: it needs canonical JSON for complete arguments and the current cwd, mode, and model. An altered command or context requires review. A `write_todos` update is auto-approved only while an existing plan remains incomplete; rejecting or cancelling plan review clears the plan.

Dcode resolves the approval mode before ACP startup instead of treating raw flags as authoritative. YOLO requires acknowledgement previously made in the interactive TUI. `--auto-classifier-model` is accepted only for resolved Auto mode. In Auto mode, dcode's adapter wrapper writes trusted Auto state to its store, adds text-prompt metadata with a turn ID, and streams with `CLIContextSchema`.

## dcode ACP startup and MCP authority

`cli_main` checks raw `--acp` before Textual dependency checks, so ACP does not require Textual. After argument parsing and the managed-configuration health gate, ACP dispatch resolves approval mode, validates YOLO and Auto-only classifier usage, lazily imports ACP dependencies, then calls `_run_acp_cli_async`. Missing or incompatible ACP dependencies exit 1 with upgrade guidance. `--no-mcp` and `--mcp-config` together exit 2.

Before serving, `_run_acp_cli_async` resolves the initial model and advertised models, creates built-in tools (and optional web search), loads configured MCP tools and asynchronous subagents, and opens/sets up the checkpointer. Its factory applies the editor's session cwd and selected model to `create_cli_agent`; resolved mode enables Auto routing or YOLO bypass. Explicit missing MCP configuration and fatal MCP load failures stop startup, and MCP resources are cleaned up after serving.

ACP-provided `mcp_servers` descriptors are retained as session data by the generic adapter but are not supplied through `AgentSessionContext` or converted into tools. This is an authority boundary: dcode obtains MCP tools from its own configuration and plugin discovery under dcode's trust policy, not from an editor asking the bridge to launch a server. See [MCP Integration](mcp.md) for MCP configuration, trust, and authentication.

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

The process inherits provider credentials such as `ANTHROPIC_API_KEY`. A manually assembled environment must satisfy dcode's Python `>=3.14,<3.15`, pinned `deepagents==0.7.43`, and ACP-adapter constraints; the generic adapter's Python 3.11 floor alone is insufficient.

## Focused verification

The generic adapter's stdio handshake test launches a real `acp.run_agent(AgentServerACP(...))` process, negotiates the installed protocol version, and creates a session without invoking the graph factory. It catches transport and ACP SDK API drift before prompt execution.

The dcode integration smoke test launches `dcode --acp --no-mcp`, initializes over stdio, and creates a session. Unit tests exercise Auto classifier validation and provider resolution, release a held lease at server shutdown, deny another server loading a held thread, and reject writes bearing an ownership token from before transfer. Adapter tests additionally cover conversion and projection, local-context exclusion, cancellation isolation, session replay/cwd checks, selector restoration, interrupt checkpoint timing, and remembered-approval boundaries.
