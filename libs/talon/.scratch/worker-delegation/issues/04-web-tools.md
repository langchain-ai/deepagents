# 04: Make web tools available to Main and selectable for Workers

**What to build:** The Main Agent can answer a simple web question directly. Either parent can give an existing local Worker the same retrieval tools for one assignment, regardless of its name.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] When web tools are enabled, expose `fetch_url` and expose `web_search` only with a nonblank Tavily key. Startup and reload work without a key. Disabling web tools removes both built-ins.
- [ ] Main can call these tools directly. Both parents can select them by exact name. Planner continues to delegate execution. Local agents can also attach them through ordinary persistent tool configuration.
- [ ] Keep existing research definitions functional until their migration in ticket 05. Avoid duplicate attachments when a tool is configured and selected again.
- [ ] Network-free tests use stubbed retrieval to verify direct and delegated calls, disabled web access, a missing key, and isolation between Worker invocations.
