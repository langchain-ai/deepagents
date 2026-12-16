# 02: Make attached tools callable on the first Worker turn

**What to build:** A local Worker can immediately call any tool its parent selected, even when the parent searches a large deferred MCP catalog. Keep the parent’s discovery behavior intact.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Expose full schemas for every configured and launch-time tool on the first model request, with no Worker discovery or schema lookup required. Cover both parents and custom local agents.
- [ ] Merge additions with configured tools once. Keep the set fixed for the run, exclude unselected tools, and discard additions after that invocation.
- [ ] Preserve existing catalog restrictions and approval checks. A gated MCP call pauses before execution. Approval resumes it once and rejection prevents execution.
- [ ] Network-free tests use a deferred parent catalog and a scripted Worker that calls a selected MCP tool first. Verify the next invocation cannot reuse that tool without a new grant. Cover direct and background dispatch.
