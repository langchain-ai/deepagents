# Talon local browser

## Browser configuration

Browsing is disabled by default. `/browser status` reads `browser.json` from the
assistant home (by default, `~/.deepagents/<assistant-id>/browser.json`). If the
file is missing or omits `provider`, Talon reports browsing as disabled. No
environment variable changes the provider or timeouts, and Talon does not
create or migrate the file.

```json
{
  "provider": "local",
  "idle_timeout_seconds": 900,
  "handoff_timeout_seconds": 3600,
  "debug": false
}
```

Both timeouts are positive integers in seconds; the example shows their defaults.
Only these four fields are accepted. Do not put credentials in this file.
For `local`, install `deepagents-talon[browser]` and have Chrome or Chromium on
`PATH` on Linux or macOS (the standard Google Chrome app location also works on
macOS). `langsmith` is unsupported and never falls back to `local`.

**Use local browsing only on a trusted single-user machine.** Chrome opens an
unauthenticated control port on loopback. Other local processes can control the
browser and access signed-in sessions. The extension origin check and separate
profiles do not protect against local users or untrusted workloads.

To acknowledge this risk, set `DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER=1`
in the environment that starts Talon and restart it. Without this setting,
Talon does not register browser tools or launch Main or Public Chrome. This is
an operator acknowledgment, not a check that the machine is isolated.

The local provider needs a desktop session (X11 or XWayland on Linux) and a
non-root Talon process. It starts headed Chrome on first use with its sandbox
left enabled. It never uses an everyday Chrome profile: Main state lives in
`browser-profiles/main` under the assistant home, and each Public task uses a
separate disposable profile. Windows are not restored after shutdown.

Only a verified chat operator can use these controls. They bypass the model and
work during an active turn, without interrupting it:

| Command | Exact chat phrase | Effect |
| --- | --- | --- |
| `/browser status` | `browser status` | Report provider, availability, Main controller, live instance counts, this chat's Main window and idle time, and pending job handoffs. |
| `/browser show` | `show the browser` | Present this chat's existing Main window without transferring control. |
| `/browser pause` | `pause the browser` or `take over the browser` | Stop admitting Talon commands across Main and drain commands already dispatched. |
| `/browser resume` | `resume the browser` or `give control back to Talon` | Return control from the same operator and handoff window after verification. |
| `/browser close` | `close the browser` | Close only this chat's idle Main window without transferring control. |

Status uses cached manager state for live counts and handoffs. It does not
launch or focus a window, query Chrome, or refresh idle time. Active commands
and Main holds show `held` instead of an idle countdown. The pending count
counts only live, unclaimed offers and shows the time to the next expiry.

Scheduled jobs default to a fresh Public profile each run. From the job's
exact originating chat, its configured owner can use `/browser job <job-id> main`
to opt in persistently, or `/browser job <job-id> public` to revert future runs.
Main jobs use a dedicated job window and can read, but cannot click, show, or
take control.

Interactive Public browser delegation is opt-in. With the `local` provider
configured, create `agents/external-research/AGENTS.md` in the assistant home:

```markdown
---
description: Research public sources in a disposable browser profile.
---
Research the delegated question using public sources. Do not sign in.
```

Restart Talon or have the main agent call `reload_subagent_configuration` to
load the definition. Talon does not install this worker by default. Each
`external-research` task gets a fresh Public profile and cannot hand off for
sign-in. The default `worker` cannot select browser tools. Scheduled jobs do
not need this definition to use their own Public profiles.

After a Main job reads its window and successfully requests a handoff, Talon
makes one notice attempt in the originating chat. The window is held until
`handoff_timeout_seconds` (default 3600), instead of the idle timeout. Use
`/browser accept <token>` there to take over and `/browser resume <token>` to
return control on the same verified window. Acceptance cancels expiry. If left
unclaimed, only the offered window is released. Overlapping occurrences of
that job are skipped, not replayed.

Wait for takeover confirmation before using the browser. The drain covers Talon
commands, not browser input or page scripts. If takeover cannot be confirmed,
Main remains blocked; separate Public tasks can continue. After a confirmed
return, each Main window needs its own fresh observation before acting. Idle
collection stops a profile after its last eligible window closes.

A successful browser read yields a status receipt to the conversation and a
one-use observation to the next model call. Talon does not save or restore the
observation, even if inference fails, times out, or is cancelled. The private
call bypasses Talon model tracing and caching. The active model still
receives the observation; Talon does not control provider-side retention.

Summaries and follow-up tool calls are allowed. Talon tries to redact exact
lines, links, labeled credentials and long token-like strings from replies and
rejects tool calls containing those fragments. This is **best effort**, not a
confidentiality boundary. Short or unlabeled values, transformed text and
transcribed images can still reach chat or tools. Do not browse pages whose
contents must never reach those destinations.

Default browser telemetry records provider, tool, duration, and outcome. To
include fixed gate phases at DEBUG level, the operator must launch Talon with
`DEEPAGENTS_TALON_BROWSER_DEBUG=1` and set `debug: true` in `browser.json`. The
file or log level alone cannot enable debug. This never enables SDK wire
diagnostics or logs connection or viewer details.

### Local downloads

Downloads are denied unless the operator starts Talon on Linux with
`DEEPAGENTS_TALON_BROWSER_DOWNLOAD_VOLUME` pointing to a dedicated, private
(`0700`, owned by the Talon user) tmpfs mount with `nosuid,nodev,noexec`, at
most 64 MiB and at most 1,024 inodes. Talon does not mount, resize, or fall back
to an ordinary directory. The mount bounds staging and retrieved files
**together**, including writes Chrome makes before cancellation can take effect.
Talon also limits retrieval to 8 MiB per file and 16 MiB and 32 files per scope.

Completed files are retrieved automatically from bound top-level frames while
Talon controls the window. In a Main chat, `/browser downloads` lists only
retrieved paths for that chat; no path appears in browser tool receipts.
Public files are separate per task and deleted with the disposable lease; this
feature does not transfer them to Main or expose an upload, open, or execute
operation. Unbound targets and non-chat Main jobs do not collect files.
Retrieved Main files remain on the local mount after closing the window, but
are lost on unmount or reboot. After a crash, shut down the owned Chrome before
clearing any orphaned lease directories to reclaim space.
