# 03: Unify Worker tool discovery for both parents

**What to build:** Let the Main Agent and Planner search for a capability without naming a Worker, inspect a custom agent, or dispatch directly when they know the exact tool names.

**Blocked by:** 01: Unify Main Agent and Planner Workers

**Status:** ready-for-agent

- [ ] Both parents expose the same `get_agent_tools` inputs. Omitted `worker` targets the default Worker. A named agent returns its configured attachments.
- [ ] Keyword search distinguishes available additions from existing attachments and respects each parent’s catalog restrictions. Distinguish no matches from an unavailable inventory.
- [ ] Dispatch accepts eligible exact names without a prior lookup. Unknown Workers and invalid tool selections return actionable errors before work starts.
- [ ] Network-free tests exercise search followed by dispatch, direct dispatch, inspection of a named custom agent, and invalid selections for both parents.
