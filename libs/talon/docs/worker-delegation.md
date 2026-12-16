# Talon Worker delegation

The Main Agent and Planner share one general-purpose `worker`. The parent
defines the task and chooses the tools. See [ADR 0003](adr/0003-general-purpose-worker.md)
and the [Talon glossary](../GLOSSARY.md).

## Problem

The Planner can give a research Worker `execute` for an authorized install.
The Worker's standing instructions still prohibit the install. [PR #8524](https://github.com/langchain-ai/deepagents/pull/8524)
proposes choosing a different Worker and retrying unfinished work.

## Scope

Change Talon's local delegation only. Keep the Deep Agents SDK, remote
subagents, precompiled agents, background execution, scheduling, and
approval handling unchanged.

## Responsibilities

- **Main Agent** can use all tools configured for it directly, including web tools.
  It decides when parallel work, task complexity, or context size warrants delegation.
- **Planner** continues to manage Goals and delegate execution. It can split or
  combine tasks at its discretion. See ADR 0001.
- **Worker** can research and perform authorized actions in one task. Only
  the Main Agent and Planner can delegate. Remove mandatory research handoffs,
  tool-count thresholds, and retries based on Worker roles.

## What a Worker inherits

Every Talon-built local Worker, including a custom agent dispatched by the
Planner, receives these instructions in order.

1. The Main Agent's base prompt. Use an explicit `system_prompt` when supplied,
   otherwise the assistant's `AGENTS.md` when present.
2. Any custom instructions for the selected agent.
3. One short Worker instruction shared by both parents.

> Complete the assigned task using the attached tools. Return concise results,
> supporting evidence, and any blockers to the agent that assigned it.

Keep guidance specific to orchestration and user interaction in the parent
prompts. The Planner supplies task-specific details such as artifact locations
in the task description.

Start with fresh context. Do not inherit conversation history, skills, or memory.
The parent supplies relevant context in the task description. Inherit the
dispatching agent's active model and effort unless the custom agent pins
its own model.

## Dispatch

Make `subagent_type` optional on Talon's `task` tool. Omitting it selects
`worker`. The parent can pass known tool names directly.

```python
task(description="Check the latest release", tools=["web_search"])
```

Give both parents the same `get_agent_tools` interface. Default to `worker`,
accept a custom name for inspection, and support searching selectable tools
without requiring a name. Use the parent's existing catalog restrictions.

```python
get_agent_tools(query="search")
get_agent_tools(worker="editor")
```

Use the Planner's existing fallback rule for both parents. If no configured
agent is named `worker`, provide a local Worker with no tools. Ship no
separate `agents/worker/AGENTS.md`. Custom local agents keep their configured
model, instructions, and persistent tools. The parent can add tools for one
invocation. Selections never carry over.

Bind every attached tool with its full schema on the first model turn of
each local Worker. This includes configured and explicitly selected MCP tools,
even when the parent defers MCP tools. No Worker search or schema lookup is
required.

## Web access

Register `fetch_url` when web tools are enabled and `web_search` when a
Tavily key is also available. Expose both through the ordinary Main Agent
and Worker tool catalogs. Remove the `web` frontmatter option. Custom
agents can name these tools in `tools` like any others.

Keep existing authorization and approval controls (ADR 0002)
for every tool, including tools bound eagerly.

## Existing assistants

Stop installing `internal-research` and `external-research`. Apply a one-time
migration before validating the assistant's tool configuration.

1. Remove each bundled research definition and refresh the Main Agent's
   `AGENTS.md` only if that file matches a known shipped version. Leave
   customized prose untouched, even if it mentions a retired role.
2. In remaining agent definitions, replace `web: true` with the web tools
   available on the first start with web enabled. Merge names into `tools` without duplicates.
   Remove `web: false` without adding tools. Preserve other settings.
3. Skip unavailable built-in web tools without removing their names from
   the configuration. Other missing tools still fail validation. An assistant with
   web enabled and no Tavily key gains only `fetch_url`. If the Owner later
   adds a key, the parent can select `web_search` at dispatch.

## Acceptance scenarios

- The Main Agent can answer a simple question with a single web search.
- With web enabled and no Tavily key, `fetch_url` remains available and
  `web_search` is absent. Disabling web tools removes both.
- The Planner can dispatch one Worker to check release notes and perform
  an authorized upgrade. A gated action still pauses for approval in the Home Conversation.
- A Worker given one MCP tool from a large catalog can call it immediately.
  A second Worker launched without tools cannot call it.
- A custom agent receives its configured tools plus the requested additions.
  A pinned model takes precedence. Unpinned Workers inherit the active model
  and effort from either parent.
- Both parents can search by keyword without naming a Worker. Known tool
  names work directly. An unknown tool fails before the Worker starts.
- Both parents can dispatch a Worker that follows the Owner's base instructions
  without receiving the parent conversation or the ability to delegate.
- Upgrading twice preserves custom instructions, leaves obsolete defaults
  removed, and adds each available web tool at most once.

## Measuring prompt cache reuse

Anthropic caches Main Agent and Planner prefixes for one hour and local
Worker prefixes for five minutes. OpenAI and Gemini use automatic caching.
A provider may skip short prefixes or evict entries early.

Use a LangChain callback to match `on_chat_model_start` and `on_llm_end`
by `run_id`. Read `metadata["talon_agent"]` (`main`, `planner`, or `worker`)
and the response's `AIMessage.usage_metadata`. Keep only the role, model,
run identifier, and counts. Discard messages, tool arguments, and results.

- `input_tokens` includes cached input.
- `input_token_details.cache_read` counts hits in tokens.
- `input_token_details.cache_creation` counts writes. When Anthropic
  reports writes by lifetime, use `ephemeral_5m_input_tokens` and
  `ephemeral_1h_input_tokens` instead. Price each at its own write rate.

Record missing counts as unavailable and retain reported zeros. Some adapters
normalize missing values to zero, so check provider reporting before treating
a zero as a measured miss.

1. Use a fixed model, effort, and sufficiently long base prompt. Compare the
   first call with the next call after a tool result in the same run.
2. Within five minutes, start a fresh Worker with the same tools in reverse
   order and a different assignment. Compare first calls across Workers.
3. Repeat with one tool removed. The shorter selection can still share part
   of the prefix. Never add access for measurement.

Report cache-read tokens and their share of total input separately from
cache-write tokens and cost. Offline tests verify requests and accounting.
Only provider measurements establish actual hits.
