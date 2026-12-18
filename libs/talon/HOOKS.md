# Hooks

Talon reuses the `deepagents-code` command-hook engine for `PreToolUse`,
`PostToolUse`, and `PostToolUseFailure` events on the main agent and local
subagents, plus `Stop` on the main agent.

Add `hooks.json` to the Talon assistant directory. For the CLI, use
`$DEEPAGENTS_TALON_HOME/$DEEPAGENTS_TALON_ASSISTANT_ID/hooks.json`;
the base directory defaults to `~/.deepagents` and the assistant ID to `default`
(so the default path is `~/.deepagents/default/hooks.json`). Configuration is
loaded at the start of each turn; active turns retain their snapshot. For example:

```json
{
  "hooks": {
    "PreToolUse": [{
      "matcher": "Bash",
      "hooks": [{"type": "command", "command": "/absolute/path/check-command", "timeout": 10}]
    }]
  }
}
```

Commands receive a JSON event on stdin and may return hook decisions as JSON on
stdout. Shell calls use the compatible `Bash` name and `tool_input.command`.
Hooks run on the **host**, including when tools use a remote sandbox. Only install
trusted commands; hooks retain the shared engine's environment filtering,
timeouts, output limits, and cancellation cleanup.

Local subagents inherit the parent turn's hook snapshot, including background
workers and tasks with additional tools. Each invocation has an isolated session
and transcript; hook payloads identify it with `agent_id` and `agent_type`.
Subagents retain their existing approval restrictions: a hook cannot authorize a
protected action. Hooks inside opaque compiled or remote agents, and the
`SubagentStart`/`SubagentStop` lifecycle events, are not supported.

Workspace `.deepagents/hooks.json`, Claude Code settings, plugin hooks, and client
lifecycle events are not loaded by this adapter. Hook `allow`
decisions do not bypass Talon's tool approvals.

## Command rewriting and RTK

A `PreToolUse` hook on a `Bash` call may replace its command with
`hookSpecificOutput.updatedInput.command`. Other `updatedInput` fields must echo
the call's `tool_input` unchanged; a hook that changes any other field, targets
another tool, or returns an empty command is ignored with a diagnostic, and its
`allow` or `ask` is dropped. Unrelated arguments, such as the timeout, are kept.
If several handlers rewrite one call, the last valid rewrite in configuration
order wins; each sees the original input.

The rewrite is applied before Talon's normal authorization, so the approval
prompt shows the rewritten command and the approved command is the one that
runs; `PostToolUse` hooks see it too. A rewrite never grants permission: a hook
`allow` still goes through Talon's approval policy, and a hook `ask` adds a
prompt rather than replacing one. A `deny` from any handler blocks the call and
discards every rewrite. A hook that prints nothing leaves the original command
under the same checks.

[RTK](https://github.com/rtk-ai/rtk)'s native Claude Code hook speaks this
protocol. Point a `Bash` handler at it:

```json
{
  "hooks": {
    "PreToolUse": [{
      "matcher": "Bash",
      "hooks": [{"type": "command", "command": "/absolute/path/to/rtk hook claude", "timeout": 10}]
    }]
  }
}
```

`rtk` must be installed in two places:

- **Host**: the hook runs on the Talon host with its environment, minus
  secret-like variables. Prefer an absolute path so the hook runs the binary you
  installed rather than whatever `PATH` resolves first. RTK reads its own
  config and Claude Code permission rules there, including any project
  `.claude/settings*.json` it finds from the workspace, and records hook
  decisions in its local database.
  Talon treats RTK's `allow` and `ask` verdicts only as described above.
- **Execution environment**: the rewritten command (for example
  `rtk git status`) runs wherever shell tools run, including remote sandboxes,
  so `rtk` must be on that environment's `PATH`. Otherwise approved rewrites
  fail with "command not found".

Register RTK only as a `Bash` `PreToolUse` handler. Command rewriting is the only
`updatedInput` Talon applies; RTK's gates for other tools and its handlers for
other hook events are not supported.
