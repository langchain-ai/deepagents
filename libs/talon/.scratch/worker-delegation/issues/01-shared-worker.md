# 01: Unify Main Agent and Planner Workers

**What to build:** Let either parent delegate a bounded task without choosing a role. The same general-purpose Worker follows the Owner’s instructions, can combine research and authorized actions, and reports back to its parent. Follow Talon ADR 0003.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Both parents accept `task` with `subagent_type` omitted or explicitly set to `worker`. Supply a tool-free local fallback only when no configured agent has that name. Ship no separate Worker instructions file.
- [ ] Every Talon-built local Worker receives Main’s explicit `system_prompt` or, when omitted, the assistant’s `AGENTS.md`, then custom instructions if present, then one short shared Worker instruction. Pass Planner artifact locations and other task details in the assignment.
- [ ] Unpinned Workers inherit the dispatching parent’s active model and effort. Custom agents retain pinned models and configured tools.
- [ ] Each Worker starts without parent history, skills, memory, or delegation tools. Its results return to the dispatching parent. Preserve Goal tracking, approval routing, and background execution.
- [ ] Network-free tests exercise both parents, omitted and explicit names, a configured `worker`, prompt precedence, and isolation across dispatches. Leave SDK, precompiled, and remote agent behavior unchanged.
