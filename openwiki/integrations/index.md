# Files

- [Agent Client Protocol Integration](acp.md) - How the generic Deep Agents ACP adapter maps editor sessions to LangGraph, and how dcode supplies policy, tools, MCP authority, and fenced durable persistence.
- [GitHub Action Integration](github-action.md) - Run one bounded, headless dcode task from a GitHub Actions job. Covers the composite action contract, published deepagents-code runtime boundary, safety controls, state lifecycle, and verification.
- [Model Context Protocol Integration](mcp.md) - Configure and operate Talon Model Context Protocol servers, including reload behavior, managed configuration updates, OAuth authorization, and safe credential persistence.
- [Sandbox Partner Integrations](sandbox-partners.md) - Published compatibility contracts and runtime boundaries for dcode's optional Daytona, Modal, Runloop, and Vercel sandbox adapters, plus the distinct QuickJS middleware. Explains the shared Deep Agents backend contract, provider lifecycle semantics, and Talon's reuse of dcode provisioning.
- [Talon Runtime Integration](talon.md) - Experimental local host that connects Deep Agents to chat channels, schedules, persistent state, sandboxes, history, model selection, and MCP tools.
