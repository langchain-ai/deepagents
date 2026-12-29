# Talon privacy mode

Send `/privacy` to check the current conversation. Only operators can switch modes.
The setting applies to everyone in the DM or thread. Wait for confirmation before sharing
sensitive information. The echo runtime does not support privacy mode.

| Command | Effect |
| --- | --- |
| `/privacy on` | Start fresh. Skip LangSmith tracing and Talon's searchable history for new turns. |
| `/new` while private | Delete the private session's checkpoints and start fresh with privacy still on. |
| `/privacy off` | Delete the private session's checkpoints and start fresh with the host's tracing and history settings. |

Repeating the current setting keeps context. Earlier normal sessions and sibling threads are unchanged.
If Talon cannot save a reset or exit, privacy stays on, but the private checkpoints may
already be gone. Check `/privacy` before retrying.

In Slack DMs, use `/talon privacy on`. In Slack threads, use `@Talon /privacy on`.
In Discord, use a DM or an existing thread. Once privacy has been enabled in a Slack or Discord
thread, Talon excludes earlier platform replies from model input even after privacy is off.

## What persists

The mode and private conversation survive restarts. Talon stores private messages and tool
results in the configured checkpoint database (`checkpoints.sqlite` by default). Anyone with
database access can read them. Deleting checkpoints does not erase backups or guarantee secure erasure.

Tools and approvals still work. Media, files, offloaded content, hook logs and tool actions
can outlive the conversation. Chat platforms, model providers and external services can retain
data. Scheduling a job saves its instructions, and the job runs with its own tracing and history
settings.

Private turns cannot open breakout threads. While privacy is on in the Home Conversation,
Talon disables Planner handoffs and holds queued Planner replies until privacy is off.
