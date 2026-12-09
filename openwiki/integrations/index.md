# Files

- [Agent Client Protocol Integration](acp.md) - How the generic Deep Agents ACP adapter maps editor sessions to LangGraph, and how dcode supplies policy, tools, MCP authority, and fenced durable persistence.
- [GitHub Action Integration](github-action.md) - Run one bounded, headless dcode task from a GitHub Actions job. Covers the composite action contract, published deepagents-code runtime boundary, safety controls, state lifecycle, and verification.
- [Model Context Protocol Integration](mcp.md) - Configure and operate Talon Model Context Protocol servers, including reload behavior, managed configuration updates, OAuth authorization, and safe credential persistence.
- [Sandbox Partner Integrations](sandbox-partners.md) - Compatibility and lifecycle boundaries for dcode's optional remote sandbox adapters and the separate QuickJS JavaScript REPL middleware. Covers provider ownership, QuickJS persistence and recovery, bridge bypasses, and operational limits.
- [Talon Runtime Integration](talon.md) - Experimental single-operator host for Deep Agents channels, schedules, durable graph checkpoints, and separately archived conversation history. Documents Talon's bootstrap contract and checkpoint-first, retryable archive lifecycle.
