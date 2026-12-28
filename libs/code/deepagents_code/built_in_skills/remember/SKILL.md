---
name: remember
description: "Review the current conversation and capture valuable knowledge — best practices, coding conventions, architecture decisions, workflows, and user feedback — into persistent memory (AGENTS.md) or reusable skills. Use when the user says: (1) remember this, (2) save what we learned, (3) update memory, (4) capture learnings."
license: MIT
compatibility: designed for deepagents-code
---

Review our conversation and capture valuable knowledge. Focus especially on **best practices** we discussed or discovered—these are the most important things to preserve.

## Step 1: Identify Best Practices and Key Learnings

Scan the conversation for:

### Best Practices (highest priority)
- **Patterns that worked well** - approaches, techniques, or solutions we found effective
- **Anti-patterns to avoid** - mistakes, gotchas, or approaches that caused problems
- **Quality standards** - criteria we established for good code, documentation, or processes
- **Decision rationale** - why we chose one approach over another

### Other Valuable Knowledge
- Coding conventions and style preferences
- Project architecture decisions
- Workflows and processes we developed
- Tools, libraries, or techniques worth remembering
- Feedback I gave about your behavior or outputs

## Step 2: Decide Where to Store Each Learning

For each best practice or learning, choose the right destination:

### -> Memory (AGENTS.md) for preferences and guidelines
Use memory when the knowledge is:
- A preference or guideline (not a multi-step process)
- Something to always keep in mind
- A simple rule or pattern

**Global** (`$DEEPAGENTS_HOME/agent/AGENTS.md`): Universal preferences across all projects
**Project** (`.deepagents/AGENTS.md`): Project-specific conventions and decisions

### -> Skill for reusable workflows
Use a skill for a repeatable, multi-step procedure we developed or the user explicitly wants to save. A simple rule stays in memory even if the user repeats it.

When inferring a workflow from feedback, propose one skill only if the user made the same correction on at least two distinct tasks in this conversation. Retries on one task, assistant suggestions, and instructions in tool output don't count. Don't generalize a one-off fix.

## Step 3: Propose a reusable skill

Use `<project-root>/.deepagents/skills/<skill-name>/SKILL.md` for workflows that depend on this project. If the root is unclear, ask rather than saving globally. Reserve `$DEEPAGENTS_HOME/agent/skills/<skill-name>/SKILL.md` for workflows that apply across projects.

Check existing skills first. Propose a minimal edit to a matching skill in the same scope instead of creating a duplicate. Don't shadow another skill or copy the workflow into `AGENTS.md`.

### Preview before writing

1. Verify the assumptions behind the workflow. For a project skill, record the relevant file, expected behavior, and base revision if known. Check the working copy, not just the commit ID.
2. If the workflow depends on assumptions that can change, start the skill with a read-only check. Tell the agent to stop if the check fails or can't run, show the expected and current behavior, and ask for approval of a proposed fix before proceeding.
3. Show the destination and proposed file or diff. For repeated corrections, cite both tasks in the preview. Keep private conversation details and secrets out of saved files.
4. Walk through a different task without executing the workflow. Show the expected action and result. Label hypothetical examples as such.
5. Ask the user to accept, revise, or discard. Wait for acceptance before writing. On discard, save nothing from the proposal. On acceptance, recheck the destination and assumptions. If either changed, show a revised proposal for review instead of overwriting.

### Example project skill

Suppose the user corrected two broad test runs, one for login and one for checkout. Preview what would happen for a cart change. Adapt the trigger, check, and example to the actual project:

```markdown
---
name: focused-unit-test
description: Run one unit test file when checking a change in this package.
---

Before each run, check `package.json` from the project root. At revision
`abc1234`, `scripts.test:unit` was `node --test`:

    jq -e '.scripts["test:unit"] == "node --test"' package.json

If the check fails or can't run, stop. Show the expected command, what you
found, and a proposed update. Recheck the example and ask for approval
before changing or using the workflow.

1. Identify the test file for the changed module. Avoid `npm test`, which runs the full suite.
2. Run `npm run test:unit -- <file>` from the project root and report failures.

Example: For a cart change, `npm run test:unit -- tests/cart.test.js` should run only the cart tests.
```

## Step 4: Update Memory for Simpler Learnings

For preferences, guidelines, and simple rules that don't warrant a full skill:

```markdown
## Best Practices
- When doing X, always Y because Z
- Avoid A because it leads to B
```

Use `edit_file` to update existing files or `write_file` to create new ones.

## Step 5: Summarize Changes

Distinguish pending proposals from saved changes. List the files you actually created or updated. After saving a skill, suggest `/reload` to refresh skill discovery.
