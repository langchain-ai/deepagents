# Delegate one task to a local ACP agent

A Deep Agents supervisor can act as an [Agent Client Protocol (ACP)](https://agentclientprotocol.com/get-started/introduction) client through a compiled subagent. In this example the supervisor calls its existing `task` tool, and an isolated `CompiledSubAgent` sends the task text to a local stdio ACP agent. The supervisor sees the agent's bounded text reply as a tool result.

### Run the local smoke checks

From `libs/acp`:

```sh
uv sync
uv run python -m examples.acp_client.supervisor
uv run python -m examples.acp_client.supervisor --timeout
```

The first run prints `Supervisor received: Fixture checked. Permission denied.` The fake agent requests permission, verifies that the client selects **Reject**, then streams two text chunks. The second run waits for the deadline, sends `session/cancel`, and prints `Supervisor received: ACP delegation timed out; agent acknowledged cancellation.` Both use a scripted supervisor model and a fake ACP subprocess. Neither uses a model provider, credentials, or network calls at runtime.

### Adapt the subagent

- Set the executable's absolute path, its argument tuple, a trusted workspace directory, and a timeout in application code. Do not accept these settings from the supervisor model or task. The example starts the subprocess without a shell, with the ACP SDK's trimmed default environment (`acp.default_environment()`), and uses the same absolute `cwd` for the process and ACP session. It sends no MCP servers and grants no client filesystem or terminal capabilities. Permission requests are rejected or cancelled, never approved.
- Each invocation starts one subprocess, creates a fresh ACP session, sends one text prompt, and returns at most 8,000 characters of agent text plus a truncation notice. If the deadline passes or the caller cancels the task during a prompt, it sends `session/cancel`, gives the agent 250 ms to finish, and tears down the subprocess. There are no retries. Treat the agent's reply as untrusted tool output.
- A working directory and ACP permission handler are not an OS sandbox. A child can have its own filesystem, shell, network, or approval settings, and terminating the direct child does not necessarily stop its descendants or undo actions. Only launch an operator-approved agent in a workspace it may access; isolate it separately if that is not sufficient. Keep auto-approval disabled in both the client and agent.

The supervisor passes only the task text, not its history or LangGraph checkpoint. The example does not transfer or resume an existing ACP session, event subscription, or stream. The child owns its session state, and the client consumes its updates only for this turn. ACP also does not transfer provider credentials or a coding-agent subscription between processes. A real agent uses its own supported sign-in; the supervisor needs separate model access.

Use a native subagent when work needs the supervisor's graph state or lifecycle. This example lives beside the `deepagents-acp` package to use its existing `agent-client-protocol` dependency without adding a runtime API or dependency.
