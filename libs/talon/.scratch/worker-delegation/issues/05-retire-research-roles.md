# 05: Retire bundled research roles and migrate existing assistants

**What to build:** Give new and upgrading assistants the same general-purpose delegation behavior. Parents decide when to split work based on complexity, parallelism, and context needs. Preserve Owner customizations.

**Blocked by:** 01: Unify Main Agent and Planner Workers, 04: Make web tools available to Main and selectable for Workers

**Status:** ready-for-agent

- [ ] Stop installing `internal-research` and `external-research`. Remove mandatory research handoffs, tool-count thresholds, and role-based retry instructions from shipped guidance. Update Talon documentation and examples.
- [ ] Before validating tools, remove obsolete research definitions and refresh Main’s instructions only when each file matches a known shipped version. Preserve customized prose without scanning for stale references.
- [ ] For remaining definitions, replace `web: true` with currently available web tool names, deduplicated against persistent tools. Drop `web: false` without adding tools. Preserve unrelated settings. Remove runtime handling of the legacy flag.
- [ ] Network-free upgrade tests cover fresh and customized homes, repeated upgrades, disabled web access, and missing Tavily keys. A key added later makes search selectable without changing persistent attachments.
- [ ] Demonstrate with scripted tools that Planner can delegate checking release notes and performing an authorized upgrade to one Worker. A gated action still pauses for approval in the Home Conversation.
