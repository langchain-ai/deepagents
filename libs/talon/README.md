# Deep Agents Talon

Deep Agents Talon is the local runtime host for long-running Deep Agents. It owns the process lifecycle for channel adapters, cron schedulers, and the agent runtime in a single event loop.

> **Experimental:** Talon is an experimental, alpha-status runtime and is subject to change or removal at any time. It is not intended for production or enterprise use.
>
> **Security support:** Talon does not yet implement production-grade security controls such as complete human-in-the-loop (HITL) approval policy, channel administrator controls, or multi-tenant boundaries. [Sandboxed execution](#sandboxed-execution) is opt-in and does not cover MCP tools. Channel access should be treated as direct access to the operator's agent, model credentials, MCP tools, and local host resources. We do not accept security vulnerability reports for the absence of these known, unimplemented Talon hardening features while Talon remains experimental.

Talon currently includes:

- A host process with graceful shutdown, per-conversation interrupt-and-continue, and `/stop` cancellation.
- A generic channel protocol plus WhatsApp, Telegram, Discord, and Slack adapters (WhatsApp is backed by a loopback Node bridge).
- A persistent cron scheduler with agent-facing cron tool helpers.
- MCP tool loading from explicit config paths or `~/.deepagents/.mcp.json`.
- Optional LangSmith tracing for each channel or cron-triggered run.

## Quickstart

Run the commands in this README from `libs/talon`. From the repository root,
prefix `uv` commands with `--directory libs/talon`.

```bash
cd libs/talon
uv sync --group test
AGENT_ASSISTANT_ID=local AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon --once
```

If `AGENT_MODEL` is unset, Talon starts with the echo runtime. This is useful for checking host lifecycle and channel wiring without provider credentials.

Assistant state lives under `~/.deepagents/<assistant_id>/` by default. The host creates restrictive state directories for the materialized agent manifest, channel sessions, and cron jobs, and persists conversation checkpoints in `checkpoints.sqlite` so chat history survives restarts. Offloaded conversation history and large tool results live in the assistant home's `artifacts/` directory. The default local execution workspace is the current working directory; set `DEEPAGENTS_TALON_WORKSPACE` to use a different directory. The per-invocation graph recursion limit defaults to `5000`; set `DEEPAGENTS_TALON_RECURSION_LIMIT` to tune it.

## Checkpoint backends

Set `DEEPAGENTS_TALON_CHECKPOINT_URI` to select persistent LangGraph checkpoints:

| URI | Install |
| --- | --- |
| Unset, `sqlite:///absolute/path/checkpoints.sqlite`, or `file:///absolute/path/checkpoints.sqlite` | Included by default |
| `postgresql://user:password@host/database` (also `postgres:`) | `uv sync --extra postgres` |
| `mongodb://host/database` or `mongodb+srv://host/database` | `uv sync --extra mongodb` |

Only the selected checkpoint driver is imported. PostgreSQL and MongoDB packages
are optional; SQLite remains installed for the default local conversation archive.
Checkpoint and history URIs are independent. Changing the checkpoint URI does not
migrate existing checkpoints. Use separate databases for separate assistants;
remote checkpoint thread IDs are not automatically namespaced by assistant ID.
SQLite paths containing spaces must be percent-encoded; query options are not supported.

Other LangGraph checkpointers can be supplied by trusted installed packages:

```toml
[project.entry-points."deepagents_talon.checkpoint_backends"]
custom = "my_package:open_checkpointer"
```

Set the checkpoint URI to `custom://...`. The factory receives the unchanged URI
and returns an async context manager yielding an initialized `BaseCheckpointSaver`
with async checkpoint methods. The factory owns setup, connection options, bounded
startup, and cleanup, including cancellation. Built-in schemes take precedence;
unknown or duplicate plugin schemes fail startup. Talon wraps every backend with
`ConversationSaver` so history tools remain available. This plugin API is experimental.
Embedding hosts can also pass any compatible saver directly to `DeepAgentRuntime`.

## Sandboxed execution

By default the agent's shell and file tools run on the host. Set `DEEPAGENTS_TALON_SANDBOX` to a sandbox provider to run them in a remote sandbox instead:

```bash
DEEPAGENTS_TALON_SANDBOX=langsmith AGENT_MODEL=<provider>:<model-id> uv run deepagents-talon
```

Under systemd, put the variable in the service's environment file instead.

Talon uses the `deepagents-code` sandbox providers: `langsmith` works out of the box, and `agentcore`, `daytona`, `modal`, `openshell`, `runloop`, and `vercel` need the matching extra, for example `uv run --with 'deepagents-code[daytona]' deepagents-talon`. Talon also ships an `openshell` extra (`deepagents-talon[openshell]`). Each provider reads its own credentials (such as `LANGSMITH_API_KEY` or `DAYTONA_API_KEY`) in the Talon process; they are not forwarded into the sandbox. OpenShell instead uses the gateway the `openshell` CLI has selected, overridable with `OPENSHELL_GATEWAY`, and the workspace in `OPENSHELL_WORKSPACE` (default `default`). For OpenShell, `DEEPAGENTS_TALON_SANDBOX_ID` takes the sandbox name the CLI shows.

| Variable | Purpose |
| --- | --- |
| `DEEPAGENTS_TALON_SANDBOX` | Provider name. Unset keeps host execution. |
| `DEEPAGENTS_TALON_SANDBOX_ID` | Attach to an existing sandbox instead of creating one. Talon never deletes it. |
| `DEEPAGENTS_TALON_SANDBOX_SNAPSHOT` | Snapshot or blueprint for providers that support one (`langsmith`, `runloop`). LangSmith defaults to `talon-<assistant_id>`, because snapshot names are shared across a workspace. |
| `DEEPAGENTS_TALON_SANDBOX_SETUP` | Host path to a script run once after the sandbox starts. |

Talon creates the sandbox at startup and deletes it on shutdown, so sandbox files do not survive a restart unless you set `DEEPAGENTS_TALON_SANDBOX_ID`. If the sandbox cannot start, Talon exits with an error rather than falling back to host execution. The first LangSmith start builds the snapshot and can outlast the provider's wait; Talon then exits, and the next start uses the snapshot once it is ready. Stopping Talon with SIGTERM while the sandbox is still starting can leave it running; attach with `DEEPAGENTS_TALON_SANDBOX_ID` if that matters.

The assistant's `skills/` and `memory/` directories stay on the host so skills and memory keep working; every other path, including large tool results, lives in the sandbox. `tools.json` and other assistant state are not reachable from sandbox tools. Memory paths from `DEEPAGENTS_TALON_MEMORY_PATHS` or the manifest must sit inside the assistant's `memory/` directory; Talon ignores others with a warning. Extra `DEEPAGENTS_TALON_SKILLS_DIRS` resolve inside the sandbox. MCP tools, web tools, and channel media handling still run on the host, so the sandbox is not a multi-tenant boundary.

## Conversation history

By default, Talon archives channel conversations in `checkpoints.sqlite` without
automatic expiry. [Privacy mode](#privacy-mode) skips the archive.
The agent can list, search, and read past sessions in bounded pages,
restricted to the current channel and chat. History survives context compaction;
text, tool-call arguments, and distinct message revisions are retained.

- `/new` starts fresh and keeps earlier archived sessions searchable.
- To delete a chat's archived sessions and their checkpoints, stop Talon and run
  `deepagents-talon history reset <channel> <chat> --confirm <channel>:<chat>` on its host.
  `<chat>` is the DM or chat ID, or the parent channel ID for Slack and Discord
  threads, whose history is shared. The command refuses to run
  while a host holds the assistant home's `host.lock`, and a host refuses to start
  while it runs; stop hosts on other machines that share remote backends yourself. A
  failure may leave a partial reset; run the command again to finish.

History reset leaves private checkpoints, cron jobs, memory files, downloaded media,
traces, and backups intact.
Attachment binaries and archive-tool results are not indexed. Scheduled runs do not
add conversation history, and existing checkpoints are not backfilled.

The echo runtime and unwrapped custom checkpointers do not support history tools or
reset. Custom async LangGraph checkpointers can enable history with `ConversationSaver`.

Set `DEEPAGENTS_TALON_HISTORY_URI` to `mongodb://host/database` or
`postgresql://user:password@host/database` and install the `mongodb` or `postgres`
extra (`uv sync --extra mongodb`). All three backends use the same archive; SQLite
is the default. This alpha requires fresh history storage. Checkpoints stay local
unless `DEEPAGENTS_TALON_CHECKPOINT_URI` is also configured.
Default SQLite uses the same store factory and assistant namespace as configured
backends, with its own connection to the checkpoint database.

For a separate SQLite database, set the URI to `sqlite:///absolute/path/history.sqlite`
or a SQLite `file:` URI, including connection options such as `?mode=rwc`.
Paths containing spaces must be percent-encoded. All archives are
namespaced by assistant ID, so assistants can share a database.

Additional backends can be installed as Python packages without changing Talon.
Register the URI scheme in the package's `pyproject.toml`:

```toml
[project.entry-points."deepagents_talon.history_backends"]
mysql = "my_history_backend:open_store"
```

The entry point is a trusted operator-installed callable that accepts the unchanged
URI and returns an async context manager yielding an initialized LangGraph
`BaseStore`. It owns connection setup and cleanup, including cancellation, and
validates its backend-specific URI requirements. Talon wraps the store in its shared
archive and verifies write access before startup completes. Built-in schemes take
precedence; unknown or duplicate plugin schemes fail startup. The plugin API is
experimental and may change with Talon.

Archives require one writer per assistant. Retrieval scans at most 500
records and raises an error if it cannot complete the page within that budget.

Set `DEEPAGENTS_TALON_HISTORY_VECTOR_SEARCH=1` to add semantic matches to keyword
search. Select an embedding adapter independently of the history database:

| Adapter | Install extra | Credentials | Inference |
| --- | --- | --- | --- |
| `local` (default) | `history-local` | None | Local CPU, lazy Qwen loading |
| `voyage` | `history-voyage` | `VOYAGE_API_KEY` | Voyage API |
| `openai-compatible` | `history-openai` | `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `AI_GATEWAY_API_KEY` | HTTPS embedding API |
| `atlas` | `mongodb` | Configure the model in Atlas | Atlas Automated Embedding |

Remote adapters do not require torch or sentence-transformers. The former `history`
extra is now `history-local`. Provider packages supply the maintained API integrations;
`langchain-voyageai` and `langchain-openai` are MIT-licensed LangChain packages.

For Voyage, install `uv sync --extra history-voyage` and configure:

```sh
DEEPAGENTS_TALON_HISTORY_VECTOR_SEARCH=1
DEEPAGENTS_TALON_HISTORY_EMBED_ADAPTER=voyage
DEEPAGENTS_TALON_HISTORY_EMBED_MODEL=voyage-4-large
DEEPAGENTS_TALON_HISTORY_EMBED_DIMS=1024
DEEPAGENTS_TALON_HISTORY_EMBED_MAX_INPUT_TOKENS=32000
```

Supply `VOYAGE_API_KEY` through the environment. For OpenRouter, install
`history-openai`, select `openai-compatible`, set `BASE_URL` below to
`https://openrouter.ai/api/v1`, and supply `OPENROUTER_API_KEY`. For example,
`qwen/qwen3-embedding-8b` supports 4096 dimensions and a 32768-token context.
Verify the selected model's limits in the [Voyage documentation](https://docs.voyageai.com/docs/embeddings)
or [OpenRouter catalog](https://openrouter.ai/models?output_modalities=embeddings).
For [Vercel AI Gateway](https://vercel.com/docs/ai-gateway), use the same adapter with
`BASE_URL` set to `https://ai-gateway.vercel.sh/v1`, and supply `AI_GATEWAY_API_KEY`.

Embedding settings use the `DEEPAGENTS_TALON_HISTORY_EMBED_` prefix:

| Suffix | Meaning |
| --- | --- |
| `ADAPTER` | `local`, `voyage`, `openai-compatible`, or `atlas` |
| `MODEL` | Required for remote adapters; local defaults to `Qwen/Qwen3-Embedding-0.6B` |
| `DIMS` | Output width; required for remote client adapters |
| `MAX_INPUT_TOKENS` | Model context budget; required remotely, local defaults to 8192 |
| `BATCH_SIZE` | Local defaults to 4 (maximum 4); remote defaults to 32 (maximum 96) |
| `CONCURRENCY` | Indexing requests in flight; local uses 1, remote defaults to 4 (maximum 16) |
| `BYTES_PER_TOKEN` | UTF-8 bytes budgeted per token, 1-4; defaults to the worst case of 1 |
| `QUERY_PROMPT` | Optional query instruction; Qwen3-Embedding models default to Qwen's prefix |
| `SEND_DIMENSIONS` | Send the OpenAI `dimensions` parameter; set `0` for models that reject it |
| `BASE_URL` | Optional HTTPS endpoint, routable host, without credentials, query, or fragments |
| `API_KEY` | Optional environment override for the adapter's standard API key |
| `QUERY_MODEL` | Optional compatible query-time model, supported only by Atlas |

Queries retain each provider's query/document semantics on all three databases,
and the instruction prefix follows the model rather than the adapter, so a
Qwen3-Embedding model reached through OpenRouter is prompted like a local one.

Inputs use UTF-8 byte counts as a conservative token bound, reserving 128 tokens
for provider instructions. `BYTES_PER_TOKEN` converts the token limit into that
byte measure and defaults to 1, which assumes every byte can become its own token.
Natural non-ASCII text is far cheaper than that -- a CJK character is roughly three
bytes but about one token -- so the default splits transcripts a model could embed
whole. Raising it trades safety margin for fewer splits; the value is part of the
embedding fingerprint, so a change rebuilds the index.

Oversized documents are split without losing text and their vectors are combined
with a length-weighted mean, which is logged once per run because pooled documents
are compared against unpooled queries. Transcript pagination stays unchanged.
Oversized queries fall back to keyword search. Atlas requires a budget
large enough for a complete archive chunk because embedding happens server-side.
A search holds a slot of its own at both the store and the provider, so it never
queues behind indexing and may add one request above `CONCURRENCY`.

`BASE_URL` must name a routable host: address literals in loopback, private,
link-local, or reserved ranges are refused, as is `localhost`, because the
configured endpoint receives the provider API key. Abbreviated IPv4 spellings
that the C resolver still accepts, such as `127.1` and `2130706433`, are
refused as the addresses they reach. A public name that resolves
to a private address still connects, which needs resolution-time control the
embedding clients do not expose.

Remote indexing uses bounded batches and concurrency; errors retain pending work
for retry. Selecting a remote adapter sends archived text and queries to that
provider and may incur charges.

Vector data uses fingerprint-specific SQLite files, PostgreSQL schemas, or MongoDB
collections, keeping incompatible dimensions separate. PostgreSQL uses exact vector
search above 2000 dimensions. Metadata and vectors always use separate Store instances.
Changing a model, endpoint, dimensions, prompt, or input budget fails startup when
an existing index is incompatible. Set `DEEPAGENTS_TALON_HISTORY_REINDEX=1` explicitly
to remove the old vectors and rebuild from retained transcripts; this can incur
embedding charges. Deletion progress survives interruption. Remove the flag afterward;
it does not rebuild an already matching index. Empty old vector files/schemas/collections
remain for operator cleanup. Missing fingerprints on older indexes also require reindexing.
Reset deletes vectors even after semantic search has been disabled.

Backend plugins can optionally register `deepagents_talon.history_vector_backends`
under the same URI scheme. The vector factory receives `(uri, *, index, generation)`
and yields a separate initialized `BaseStore`; `index=None` means deletion-only mode.
It must isolate generations, own cleanup, and apply backend-specific index options.
The existing metadata factory remains unchanged. Atlas mode requires MongoDB.

`search_conversations` returns results, indexing coverage, and an opaque
`next_after` token. Continue with the same query and chat; expired tokens require
a new search. Semantic errors and timeouts fall back to keyword matches. Unknown
or pending indexing coverage means an empty page does not prove history is absent.

When asked, the agent can use `delete_conversations` with one session ID or a list
from `list_conversations` or `search_conversations`. This deletes those sessions'
transcripts, search indexes, and checkpoints in the current chat. The active
conversation is protected; use `/new` before asking to delete it. Failed batches
may be partially deleted and can be retried with the same IDs.

## Interrupt and Continue

A new message in a conversation cancels the active turn, records an interruption marker after the latest committed graph checkpoint, and starts the new message on the same thread. Partial output from the cancelled turn is not fabricated or delivered. `/stop` and `/new` also recover interrupted state; process shutdown does not. If cancellation does not finish within 30 seconds, Talon leaves the existing run isolated and does not start the new message; restart Talon to recover.

## Local Agent Activity Logs

Set `DEEPAGENTS_TALON_AGENT_ACTIVITY_LOGGING=true` to emit agent run, model activity, and tool call events to the local process logs at `INFO`. Tool inputs and outputs are redacted and truncated to 1,000 characters, but may still contain sensitive application data; enable these logs only where local log access is appropriately restricted. "Thinking" events report model-call lifecycle activity and do not expose hidden chain-of-thought.

## Tool Approvals

Each assistant has one fixed policy at `TalonConfig.home / "tools.json"`, normally
`~/.deepagents/<assistant_id>/tools.json`. It is a flat JSON object mapping exact
tool names to booleans: `true` requires a channel approval prompt; `false` does
not. There are no patterns or per-agent policy files. The defaults are:

```json
{
  "update_tool_approvals": true,
  "delete_conversations": true,
  "update_mcp_server": true,
  "start_async_task": true,
  "send_message": true
}
```

Native and container startup create these defaults when the file is missing and
preserve existing configuration. `send_message` prompts before an agent progress
update, including one with Slack mentions. It does not gate the final reply or
host-generated messages. Existing policy files retain their settings; add
`"send_message": true` to an existing `tools.json` to opt in. Local session sends (`message_claude_session`,
`message_codex_session`, and `message_dcode_session`) prompt by default, including
with existing policy files. Set an individual send tool to `false` to skip its
prompt. Other unspecified tools default to `false`; listing, searching, and reading conversation history do not prompt by default. A `false` value controls prompting, not tool
availability or authorization. There is no migration from the old approval settings.

Read `get_tool_approvals` before editing:

- `tools` is the persisted policy; `active_tools` is the current invocation's policy.
- `persisted_revision` is the revision to use for the next write; `active_revision`
  identifies the current invocation's snapshot.
- `saved_changes_inactive` indicates that saved changes are not active in this invocation.

Call `update_tool_approvals(updates={"execute": true, "delete_conversations": true},
expected_revision=<persisted_revision>)` with an updates mapping and the revision
returned by the read. The batch is atomic compare-and-swap: a stale revision
rejects the entire write, and unrelated entries are preserved. Read again and
review before retrying; do not replace the whole file to resolve a conflict.

Saved changes activate on the next invocation without a restart. Existing turns
and tasks keep their policy snapshot. An invalid file fails closed on the next
invocation rather than silently using an older policy; repair it as the operator.

Policy self-edits are checked against the **pre-edit** policy, so disabling
`update_tool_approvals` prompting cannot bypass the approval required for that
edit. An operator is required even when its prompt is `false`. In `self` exposure,
messages identified as `from_self` qualify without an extra operator list;
otherwise only the configured channel operator IDs qualify, not chat/user
allowlists or mention matches. Configure `DEEPAGENTS_TALON_WHATSAPP_OPERATOR_ID`,
`DEEPAGENTS_TALON_TELEGRAM_OPERATOR_ID`, `DEEPAGENTS_TALON_DISCORD_OPERATOR_ID`, or
`DEEPAGENTS_TALON_SLACK_OPERATOR_ID` for the applicable channel. Unidentified senders, scheduled runs, detached workers,
and background-result follow-ups cannot edit policy. Unattended follow-ups cannot
start interactive approvals or authorization flows.

`DeepAgentRuntime` no longer accepts `interrupt_on`; embedding hosts can pass an
`approval_store=ToolApprovalStore(path)` instead. The underlying Deep Agents
`interrupt_on` graph API is unchanged. Embedding hosts are responsible for supplying
trusted `AgentRequest.metadata["tool_approval_operator"]` authorization; never copy
that value from model arguments or untrusted inbound metadata.

Keep the assistant home outside the workspace, just like MCP configuration, and
persist its parent directory rather than bind-mounting a single `tools.json`:
updates use atomic file replacement. These controls are not a sandbox boundary.
A shell running as the same UID can bypass the tool API and edit the file directly;
filesystem isolation must be enforced separately. Talon-built local subagents inherit
this policy for their attached tools. Delegation to embedding-supplied precompiled
subagents is refused whenever any tool approval is enabled, including the default
policy: Talon cannot verify their internal tool calls or retrofit approval middleware.
The parent conversation and policy-management tools remain available. Supply a fresh
subagent definition with explicit tools instead. Precompiled subagents can run when
no approvals are enabled. Local tool gates do not enforce policy
inside opaque remote graphs: `start_async_task` gates delegation, not the remote
graph's internal calls.

## WhatsApp

The WhatsApp channel uses a local Node bridge packaged with this library. The Python adapter talks to the bridge over loopback only.

```bash
cd deepagents_talon/channels/whatsapp_bridge
npm install
cd ../../..

DEEPAGENTS_TALON_WHATSAPP_ENABLED=true \
DEEPAGENTS_TALON_WHATSAPP_START_BRIDGE=true \
AGENT_ASSISTANT_ID=whatsapp-local \
AGENT_MODEL=<provider>:<model-id> \
uv run deepagents-talon --whatsapp
```

The bridge prints a QR code during pairing. By default, inbound exposure is `self`, so only messages from the paired account trigger the agent. Configure `DEEPAGENTS_TALON_WHATSAPP_EXPOSURE=allowlist` with `DEEPAGENTS_TALON_WHATSAPP_ALLOWLIST_CHATS` or `DEEPAGENTS_TALON_WHATSAPP_MENTION_PATTERNS` to allow specific chats. `DEEPAGENTS_TALON_WHATSAPP_OPERATOR_ID` accepts one or more comma-separated operator IDs for `self` exposure. Outbound WhatsApp messages include a `deepagents bot` header by default so self-message conversations clearly distinguish agent replies from operator messages. Set `DEEPAGENTS_TALON_WHATSAPP_BOT_HEADER` to customize that label. `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` caps inbound and outbound channel media across providers and defaults to `1073741824` (1 GiB), but WhatsApp is clamped to `67108864` (64 MiB) because the bridge library materializes downloads in memory before writing them.

Inbound voice transcription is opt-in:

```bash
DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_ENABLED=true
```

When enabled without `DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_MODEL`, Talon uses the same local default as the original WhatsApp example: `nvidia/parakeet-tdt-0.6b-v3` through Transformers, with ffmpeg converting inbound audio to 16 kHz mono WAV first. Set `DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_DEVICE=cuda` to use a GPU. The legacy example variables `SPEECH_ENABLED` and `SPEECH_DEVICE` are also accepted. Setting `DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_MODEL` to a non-Parakeet model keeps the existing OpenAI SDK transcription path.

Local Parakeet and Qwen embedding model downloads share a Hugging Face cache in
`$DEEPAGENTS_TALON_HOME/cache/models/huggingface` (default:
`~/.deepagents/cache/models/huggingface`), shared across assistants.

`open` exposure allows arbitrary WhatsApp senders to trigger the agent while it runs with the operator's model credentials, channel credentials, MCP tool access, and local-host access when the local execution backend is active. Enabling it requires explicit acknowledgement:

```bash
DEEPAGENTS_TALON_WHATSAPP_EXPOSURE=open
DEEPAGENTS_TALON_WHATSAPP_OPEN_ACK=allow-arbitrary-senders
```

See `../../examples/talon/` for a runnable Docker Compose topology and `.env` reference.

## Telegram

The Telegram channel uses the Bot API with long polling. Provide a bot token from BotFather and a model so Talon runs the real Deep Agents runtime instead of the echo runtime:

```bash
DEEPAGENTS_TALON_TELEGRAM_ENABLED=true \
DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN=... \
DEEPAGENTS_TALON_TELEGRAM_EXPOSURE=allowlist \
DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_USERS=123456789 \
DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_CHATS=-1001234567890 \
AGENT_ASSISTANT_ID=telegram-local \
AGENT_MODEL=<provider>:<model-id> \
uv run deepagents-talon --telegram
```

From the repository root, run the same host with:

```bash
DEEPAGENTS_TALON_TELEGRAM_ENABLED=true \
DEEPAGENTS_TALON_TELEGRAM_BOT_TOKEN=... \
DEEPAGENTS_TALON_TELEGRAM_EXPOSURE=allowlist \
DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_USERS=123456789 \
DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_CHATS=-1001234567890 \
AGENT_ASSISTANT_ID=telegram-local \
AGENT_MODEL=<provider>:<model-id> \
uv run --directory libs/talon deepagents-talon --telegram
```

In `allowlist` mode, `DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_USERS` allows private bot DMs from specific Telegram user IDs, while `DEEPAGENTS_TALON_TELEGRAM_ALLOWLIST_CHATS` allows channel posts from specific channel chat IDs. `DEEPAGENTS_TALON_TELEGRAM_OPERATOR_ID` accepts one or more comma-separated operator IDs for `self` exposure. `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` caps inbound and outbound channel media across providers and defaults to `1073741824` (1 GiB); Telegram's smaller Bot API upload limits still apply. If `AGENT_MODEL` and `DEEPAGENTS_TALON_MODEL` are both unset, Talon uses the echo runtime and replies with the inbound text unchanged.

## Discord

The Discord channel uses the [`discord.py`](https://discordpy.readthedocs.io/) Gateway client for real-time message delivery. Create a bot application in the [Discord Developer Portal](https://discord.com/developers/applications), copy its token, and enable the **Message Content** privileged intent under the Bot settings — without it, the bot receives events but not message text:

```bash
DEEPAGENTS_TALON_DISCORD_ENABLED=true \
DEEPAGENTS_TALON_DISCORD_BOT_TOKEN=... \
DEEPAGENTS_TALON_DISCORD_EXPOSURE=allowlist \
DEEPAGENTS_TALON_DISCORD_ALLOWLIST_USERS=123456789012345678 \
DEEPAGENTS_TALON_DISCORD_ALLOWLIST_CHATS=234567890123456789 \
AGENT_ASSISTANT_ID=discord-local \
AGENT_MODEL=<provider>:<model-id> \
uv run deepagents-talon --discord
```

From the repository root, run the same host with:

```bash
DEEPAGENTS_TALON_DISCORD_ENABLED=true \
DEEPAGENTS_TALON_DISCORD_BOT_TOKEN=... \
DEEPAGENTS_TALON_DISCORD_EXPOSURE=allowlist \
DEEPAGENTS_TALON_DISCORD_ALLOWLIST_USERS=123456789012345678 \
DEEPAGENTS_TALON_DISCORD_ALLOWLIST_CHATS=234567890123456789 \
AGENT_ASSISTANT_ID=discord-local \
AGENT_MODEL=<provider>:<model-id> \
uv run --directory libs/talon deepagents-talon --discord
```

Talon's commands are also registered as native Discord slash commands, so typing `/` in a chat with the bot offers `/help`, `/new`, `/stop`, `/mcp-reload`, `/status`, and `/model` with autocomplete. The reply arrives as that command's own response rather than as a separate message.

Registration needs the **`applications.commands`** scope alongside `bot` in the bot's invite URL. A bot invited with only `bot` still receives messages, but a guild-scoped registration is rejected. Registration runs once per process, the first time the Gateway reports ready; a failure is logged and leaves the channel connected and usable. Because Discord requires a response to every slash command, an invocation that the exposure policy refuses now receives a brief private refusal, where a typed command is silently ignored — slash commands are visible to anyone who can see the bot, so the exposure policy, not their visibility, is what restricts use.

`DEEPAGENTS_TALON_DISCORD_COMMAND_GUILD_ID` scopes registration to one guild, which applies immediately and is useful while developing; global registration can take several minutes to propagate but is the only kind that reaches DMs, so leave this unset for an operator-DM deployment. `DEEPAGENTS_TALON_DISCORD_SLASH_COMMANDS=false` disables registration entirely, leaving commands available as typed text.

Talon adapts to where it is talking, the way it does on Slack. A direct message with the bot is one conversation, and every message in it is a turn. In a server (guild), the bot answers only when a message mentions it — either `@Talon` itself or its integration role, which Discord's autocomplete offers alongside it; replying to one of the bot's messages with the ping left on also counts. A mention in a text channel opens a public thread on the mentioning message, named after its first line, and the bot replies there. A mention inside an existing thread is answered in that thread. Each thread is its own conversation, so follow-ups mention the bot in the thread, for example `@Talon /new`. A message that does not mention the bot is ignored, even in an allowlisted channel. If the bot cannot open a thread — most often because it lacks **Create Public Threads** — it logs a warning and replies in the channel instead. Guild use needs the bot's **Send Messages in Threads**, **Create Public Threads**, and **Read Message History** permissions.

To drop the mention requirement in particular channels, set `DEEPAGENTS_TALON_DISCORD_MENTION_OPTIONAL_CHATS` to a comma-separated list of channel IDs, or to `*` for every guild channel. There, any message from a person is a turn, in the channel and in its threads: a top-level message opens its own thread just as a mention would, and follow-ups in that thread need no mention. This lifts only the mention requirement — the exposure policy still decides who is admitted, so in `self` mode only operators trigger the bot. With `allowlist` or `open` exposure, though, every message from anyone admitted in such a channel becomes a turn and a new thread. Messages from other bots must still mention Talon, so two bots that each answer everything cannot reply to each other forever.

When the bot is addressed in an existing thread, it reads up to 40 earlier thread messages, including the message that started the thread, and gives the ones posted since its own last reply to the agent as context rather than instructions; anything older is already in its history. As on Slack, only messages from operators and `DEEPAGENTS_TALON_DISCORD_ALLOWLIST_USERS` are included, other bots' messages are marked as bot-authored, the bot's own replies are left out because they are already in its history, and a message containing an OAuth callback URL is dropped whole. Set `DEEPAGENTS_TALON_DISCORD_INCLUDE_OTHER_THREAD_PARTICIPANTS=1` to include every participant, accepting that their text can steer an agent with privileged tools. If the history cannot be read, the agent is told so.

`conversation_id` is the Discord channel ID of the DM or thread. A public guild thread, including one Talon opened, keeps its own conversation and reply destination, but its archived history is shared with its parent channel and other public threads there. Private threads and DMs retain separate history. Existing thread-scoped history is not moved into the parent channel. `/new` starts a new conversation only in the current thread. In `allowlist` mode, `DEEPAGENTS_TALON_DISCORD_ALLOWLIST_USERS` allows DMs from specific Discord user IDs regardless of channel, while `DEEPAGENTS_TALON_DISCORD_ALLOWLIST_CHATS` allows messages from specific channel IDs (DM or guild); an allowlisted guild channel also admits every thread in it, so anyone there can mention the bot. `DEEPAGENTS_TALON_DISCORD_OPERATOR_ID` accepts one or more comma-separated operator IDs for `self` exposure, the default mode, which only accepts DMs from those operators. Outbound text over Discord's 2000-character message limit is split into multiple separate messages sent in order; outbound media is sent as a file attachment with the caption as the message content when it fits, or as a preceding separate message otherwise. `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` caps inbound and outbound channel media across providers and defaults to `1073741824` (1 GiB). If `AGENT_MODEL` and `DEEPAGENTS_TALON_MODEL` are both unset, Talon uses the echo runtime and replies with the inbound text unchanged.

## Slack

The Slack channel uses [`slack_sdk`](https://docs.slack.dev/tools/python-slack-sdk/) Socket Mode, so Talon opens an outbound WebSocket and needs no public HTTP endpoint. Create an app at [api.slack.com/apps](https://api.slack.com/apps) with **From a manifest**, using this manifest as a starting point:

```yaml
display_information:
  name: Talon
features:
  bot_user:
    display_name: Talon
    always_online: true
  app_home:
    messages_tab_enabled: true
    messages_tab_read_only_enabled: false
  slash_commands:
    - command: /talon
      description: Run a Talon command
      usage_hint: "[help | new | stop | mcp-reload | status]"
oauth_config:
  scopes:
    bot:
      - app_mentions:read
      - channels:history
      - groups:history
      - chat:write
      - commands
      - files:read
      - files:write
      - im:history
      - im:write
      - reactions:read
settings:
  event_subscriptions:
    bot_events:
      - app_mention
      - message.im
      - reaction_added
  socket_mode_enabled: true
```

Install the app to the workspace, copy the **Bot User OAuth Token** (`xoxb-`), and under **Basic Information → App-Level Tokens** create a token with the `connections:write` scope (`xapp-`):

```bash
DEEPAGENTS_TALON_SLACK_ENABLED=true \
DEEPAGENTS_TALON_SLACK_BOT_TOKEN=xoxb-... \
DEEPAGENTS_TALON_SLACK_APP_TOKEN=xapp-... \
DEEPAGENTS_TALON_SLACK_OPERATOR_ID=U0123456789 \
AGENT_ASSISTANT_ID=slack-local \
uv run --directory libs/talon deepagents-talon --slack
```

A direct message with the bot is one conversation. In channels the bot answers only when mentioned, and it replies in a thread under the mentioning message. Each thread is its own active conversation, identified as `<channel id>:<thread ts>`, so mention the bot again in the thread to continue. Archived history for channel threads is shared by channel: `list_conversations`, `search_conversations`, and the other conversation tools can see sibling threads, but their active contexts and reply destinations remain separate. DMs keep separate history. Existing thread-scoped sessions continue writing to their original archive and are not included in channel-wide history tools or resets; use `/new` to start a channel-scoped archive without moving the old history. `/new` starts a new conversation only in that thread. Invite the bot to a channel with `/invite @Talon` before mentioning it there.

When mentioned in an existing channel thread, Talon includes bounded preceding replies from configured operators and allowlisted users as model context. By default, replies from other senders are excluded, even in open or channel-allowlist exposure. Set `DEEPAGENTS_TALON_SLACK_INCLUDE_OTHER_THREAD_PARTICIPANTS=1` to include other humans' and bots' messages, such as a root question addressed to a different bot; the default is `0`. This changes historical context only, not who may trigger Talon. Enable it only where you trust every participant, including external Slack Connect participants: their messages can influence an agent using the operator's shell, MCP tools, and credentials. Escaping and labeling history as context do not prevent prompt injection. OAuth callback messages remain excluded. Existing installations must add `channels:history` (public channels) and `groups:history` (private channels) to the bot scopes and reinstall the app. If fetching history fails or exceeds the retrieval limit, Talon tells the model history is unavailable rather than supplying stale replies.

Slack treats any message that starts with `/` as a slash command, so Talon's commands are reached through the single `/talon` command: `/talon new`, `/talon stop`, `/talon mcp-reload`, `/talon status`, and `/talon help` (the default when no argument is given). The command can have any name: an app that names it `/talon-dev` in its manifest uses `/talon-dev new`, and so on. Anything after the command name is passed along as typed, so `/talon model <provider>:<model>` behaves like `/model <provider>:<model>`. A slash command carries no thread, so `/talon` works only in a direct message with the bot. In a channel thread, mention the bot followed by the command instead, for example `@Talon /new`. Refusals from `/talon`, including one from the exposure policy, are shown only to the invoking user.

`DEEPAGENTS_TALON_SLACK_OPERATOR_ID` accepts one or more comma-separated Slack user IDs (member IDs starting with `U`) for `self` exposure, the default mode. In `allowlist` mode, `DEEPAGENTS_TALON_SLACK_ALLOWLIST_USERS` allows DMs from specific user IDs, and `DEEPAGENTS_TALON_SLACK_ALLOWLIST_CHATS` allows mentions in specific channel IDs, covering every thread in them. `open` mode also requires `DEEPAGENTS_TALON_SLACK_OPEN_ACK=allow-arbitrary-senders`. Reactions are accepted only from operators and allowlisted users; a 👍 (`:+1:`, `:thumbsup:`, or `:thumbsup_all:`) or 👎 reaction on an approval prompt approves or rejects it, as on other channels. To finish an MCP OAuth sign-in, paste the callback URL into the DM, or into the thread after mentioning the bot.

Outbound Markdown is converted to Slack `mrkdwn`. Literal `<@USER_ID>` references to Slack user IDs (starting with `U` or `W`, including bot users) in prose can notify those users; code spans, other Slack control sequences, and `@channel` remain escaped. To restrict outbound mentions, set `DEEPAGENTS_TALON_SLACK_MENTION_ALLOWLIST_USERS` to comma-separated user IDs; if unset, any valid user mention is allowed, and if set to an empty value, none are allowed. This is separate from the inbound sender allowlist. Only allow outbound mentions where agent-generated text is trusted to notify recipients. Text over 4000 characters is split across posts. Media is uploaded as a file with the caption as its comment. Inbound files are downloaded with the bot token, which is sent only to `https://files.slack.com`, and redirects are refused. `DEEPAGENTS_TALON_SLACK_MEDIA_DIR` overrides the download directory, and `DEEPAGENTS_TALON_MAX_MEDIA_BYTES` applies here as on other channels. Slack has no bot typing indicator, so none is shown while the agent works.

## Sender pairing

Sender pairing lets the operator admit a new person on Discord, Telegram, or Slack without editing env and restarting. It is off by default. It is unrelated to WhatsApp's QR pairing. WhatsApp does not support it: its bridge runs on the operator's own account, so it would answer everyone who texts them.

Set `DEEPAGENTS_TALON_DISCORD_PAIRING=enabled`, `DEEPAGENTS_TALON_TELEGRAM_PAIRING=enabled`, or `DEEPAGENTS_TALON_SLACK_PAIRING=enabled`. Pairing works with `self` and `allowlist` exposure and is refused with `open`.

On Slack, the client treats a message starting with `/` as a slash command, so the operator reaches `/pair` through `/talon`: `/talon pair approve K7QM-3XRD`, `/talon pair list`, and `/talon pair revoke <member-id>`. Slack sender ids are member ids starting with `U`, and `/talon pair list` shows them. The requester can DM the bot or mention it in a channel the app has joined. The Slack app's Messages tab must be enabled, as it is in the manifest above. The `im:write` scope lets Talon open a DM for a channel mention; existing installations must add that scope and reinstall the app.

1. An unknown sender DMs or mentions the bot in a channel. Their message is dropped before it reaches the host or the model, and the bot sends a code such as `K7QM-3XRD` only in the sender's DM, never in the channel. If the bot cannot open the DM, no request is recorded. The code is bound to that sender on that channel, expires after 1 hour, and works once.
2. The sender passes the code to the operator by any other means.
3. The operator approves it with `/pair approve K7QM-3XRD` in any chat where the bot accepts their messages, or with `deepagents-talon pairing approve <channel> K7QM-3XRD`, where `<channel>` is the requester's channel (`discord`, `slack`, or `telegram`); a code only approves on the channel it was issued on. The sender is told they were approved. From then on they reach the agent wherever the bot is, the way an env operator does: in their DM, by mentioning the bot in any Slack channel it has joined, and in any Discord server channel it can read.

`/pair list` shows pending codes and paired senders. `/pair revoke <sender-id>` removes a sender, stops all in-flight work, including background workers, in every chat they have used since that chat was last idle, pauses the cron jobs they created in any chat, and stops any of those jobs' runs in progress so their results are not delivered. Paused jobs stay paused if the sender is approved again. The CLI has matching `list`, `approve`, and `revoke` subcommands. A CLI revoke takes effect on the sender's next message but cannot cancel a run in progress. It lists their enabled cron jobs and prints a `deepagents-talon pairing pause-jobs <channel> <sender-id>` command to pause them. Run that only while Talon is stopped, because the running host is the cron store's only writer.

Only an operator id from `DEEPAGENTS_TALON_<CHANNEL>_OPERATOR_ID` can run `/pair`. Approval works in DMs and shared chats; listing and revocation remain DM-only. A paired sender cannot approve anyone, and the model has no pairing tool. Codes are accepted only on those operator surfaces, so strangers have nowhere to guess them. Each sender holds at most one live code, and a channel holds at most 16; further requests are dropped silently. Set `DEEPAGENTS_TALON_<CHANNEL>_PAIRING_REPLY=false` to keep the bot silent and read pending codes from `/pair list` instead.

A paired sender is admitted in every chat the bot can see, like an env operator, but never gains operator controls: they cannot run `/pair` or change tool approval policy, and tool approval prompts for their runs go to them. On Discord, where the bot reads every message in the channels it can see, any message a paired sender posts in those channels starts a run. Telegram group chats stay ignored for everyone. With pairing enabled, `DEEPAGENTS_TALON_<CHANNEL>_ALLOWLIST_USERS` also admits DMs in `self` mode; allowlisted users stay DM-only. Env stays authoritative: env operators and allowlisted users never receive codes and cannot be revoked with `/pair`. Paired senders are stored in `pairing.json` in the assistant home. If that file is unreadable or invalid, only env senders are admitted.

A paired sender has the same access to the agent as the operator: model credentials, MCP tools, and the local host. The agent's replies to a paired sender in a shared channel are visible to everyone in that channel, including members of other organizations in a Slack Connect channel. Because background work belongs to a chat rather than a person, revoking a sender also stops other people's in-flight work in chats the sender shared with them. Anyone admitted in a thread can edit that thread's scheduled jobs, and revocation pauses only the jobs the revoked sender created. Pair only people you would hand your terminal to.

## Tracing

LangSmith tracing is opt-in. Set both values before starting the host:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=deepagents-talon
```

When enabled, Talon traces agent runs outside [privacy mode](#privacy-mode) with
the assistant ID, conversation ID, trigger metadata, and source message metadata.

## Chat commands

The agent can call `send_message(text)` to post a progress update to the same chat
while continuing to work. Updates do not end the turn; the final reply is sent
normally. The destination is fixed by the host, and sending is disabled once the
originating turn finishes or is superseded. Runs without a channel cannot send updates.

Send `/help` for a brief guide to Talon, its built-in commands (`/new`, `/stop`,
`/goal`, `/privacy`, `/mcp-reload`, `/status`, `/model`, and `/effort`), and using MCP configuration
and OAuth through chat. Help does not interrupt current work or consume a pending
approval or sign-in response.

Send `/status` to estimate the token cost of the configured system prompt,
memory, skill index, and all active tool schemas (including MCP). It also shows
the current conversation estimate and the last provider-reported input count,
when available. Estimates exclude middleware additions and provider overhead.
The command reads the current chat's checkpoint without calling the model,
changing history, or interrupting active work. It reports counts, not contents.

Send `/model` to see which model the current chat uses and which providers are
available, and `/model <provider>` to list one provider's models. Talon discovers
the models that support tool calling from the installed LangChain provider
packages, using the same catalog as `dcode`. It lists only providers whose API key
is set in Talon's environment. `AGENT_MODEL` (the default) is always available.
An operator can send `/model <provider:model>` to switch the chat to one of those
models, or `/model default` to switch back. The switch applies from the chat's
next turn, lasts across `/new` and restarts, and does not affect other chats.
The chat's context is sized for the selected model, so switching to a model with a
larger or smaller context window changes when history is compacted. Scheduled jobs
and subagents keep their own models. The model is built the first time a chat
selects it, so a model that cannot be loaded is reported when you switch to it.

Commands work as ordinary message text on every channel, and are case-insensitive
with an optional `@bot` suffix. On Discord they are additionally registered as
native slash commands, so typing `/` offers them with autocomplete and the reply
arrives as that command's own response; see [Discord](#discord) below.

### Privacy mode

Send `/privacy` to check the mode for everyone in the current conversation. Only operators
can switch modes. Wait for confirmation before sharing sensitive information.

| Command | Effect |
| --- | --- |
| `/privacy on` | Start fresh and pause LangSmith tracing and searchable history for new turns. |
| `/new` while private | Delete private checkpoints and start fresh with privacy still on. |
| `/privacy off` | Delete private checkpoints and start fresh with the host's tracing and history settings. |

Repeating the current setting keeps context. Earlier archived sessions and sibling threads
are unchanged. The echo runtime does not support privacy mode.

In Slack DMs, use `/talon privacy on`. In Slack threads, use `@Talon /privacy on`.
In Discord, use a DM or an existing thread. Once a Slack or Discord thread has used
privacy mode, Talon excludes earlier platform replies from model input even after exit.

**Privacy mode and private context survive restarts.** Anyone with checkpoint database
access can read messages and tool results. Deletion does not erase backups or guarantee
secure erasure. If saving a reset or exit fails, privacy stays on but the checkpoints may
already be gone.

Talon still reads memory, but pauses `write_file` and `edit_file` updates to managed memory.
Shell commands and other tools can still change those files.

Tools and approvals still work. Files, media, offloaded content, hook logs and tool actions
can persist. Chat platforms, model providers and external services may retain data. Scheduled
jobs save their instructions and run independently. Private turns cannot open breakout
threads or manage goals. Existing goals run independently with their own history.

## Conversation goals

**Upgrading from planner mode?** `/planner` is retired. You no longer need a
Home DM or a setup command. Talon ignores old planner wakes and does not import
Markdown goals. Start any work you want to continue with `/goal` in the chat
where you want to receive decisions and results.

### Start and manage a goal

An operator can start a finite task in any authorized conversation with
`/goal Fix the failing export test and verify the full suite passes`. Talon
shows the numeric ID and completion criteria (the rubric), accepts the rubric
automatically, and starts work. Talon can read named workspace files while
drafting only in a confirmed private chat. A successful read pauses the goal
for your review. Check the proposed criteria and send `/goal resume ID` to
accept them or `/goal amend ID <objective>` to revise them. On Slack, use `/talon goal <objective>` in a
DM or `@Talon /goal <objective>` in a thread. Use `/help goal` for all goal commands.
For recurring monitoring, use [cron](#cron-schedules).

IDs are local to the conversation. Only the operator who started a goal can
change it or answer its requests. Omit an optional ID only when the target is
unambiguous. `/stop` and `/new` affect chat work, not goals or their IDs.

| Command | Effect |
| --- | --- |
| `/goal` | Summarize unfinished goals, saved progress and next steps here. |
| `/goal show ID` | Inspect one goal's criteria, latest review, check time and pending requests. |
| `/goal list` | Show details for all unfinished goals. |
| `/goal list all` | Include completed goals. |
| `/goal pause [ID]` | Stop work until you resume it. |
| `/goal pause <ID> until goal <N> completes` | Allow a background check to resume work once Talon verifies that your other goal completed in this conversation. |
| `/goal pause <ID> until <condition>` | Ask for confirmation when a background check reports the condition is met. |
| `/goal resume [ID]` | Continue paused work. |
| `/goal direct [ID] <direction>` | Update a running or waiting goal without starting a chat turn. |
| `/goal amend [ID] <objective>` | Keep the ID and history, replace the rubric, discard previous grades, and continue. |
| `/goal clear [ID]` | Cancel work and remove the goal from the list. |
| `/goal pause all`, `/goal clear all` | Pause or clear only your goals in this conversation. |
| `/goal answer [ID] <answer>` | Answer a clarification for that goal. |
| `/goal files [ID] on` or `/goal files [ID] off` | Allow or stop file delivery for that goal. Delivery is off by default. |
| `/goal files all off` | Stop file delivery for all your goals here, including running ones. |
| `/goal defer` | Set the current request aside without resolving it and show the next one, if any. |

You can say "Start a goal: verify build 42" or "For goal 2, use the CSV
fixture." Talon checks that the objective or change matches your message or
an explicitly approved proposal before drafting the testing criteria. You can also say "pause goal 2", "resume goal 2",
"clear goal 2", or "for goal 2, my answer is CSV". A short "yes" only confirms
a standalone proposal if your next message replies directly to it within five
minutes. If your channel cannot identify replies, repeat the full instruction,
such as "clear goal 2". Tool approvals still require a response to the original
approval prompt.

Use `/goal direct 2 Use the CSV fixture` to send the direction
straight to the background goal without starting a chat turn. A direction
updates the objective and criteria. Use `/goal amend 2 Export both CSV and JSON`
to replace the objective instead. Talon asks which
goal you mean if several match. Unrelated chat messages don't become instructions
for running goals.

Scheduled runs and background follow-ups can list goal IDs and statuses in the
original conversation and add notes to running goals. Include the goal ID in a
scheduled check. With `/goal pause 3 until goal 2 completes`,
Talon checks its own records before resuming goal 3. For a condition such as
`/goal pause 3 until build 42 passes`, Talon can notify you of a new finding.
Check the report and send `/goal resume 3` to continue. A plain pause stays
in effect until you resume the goal. Background reports cannot answer pending
questions, grant tool approvals or accept file-derived criteria.
File delivery settings also apply to breakout
threads started by the goal.

### Execution and completion

Each goal starts from a snapshot of the conversation and runs in its own
thread with the chat's model, reasoning, skills, tools, and normal permissions.
Goals can run concurrently and delegate bounded tasks to Workers.
Goal runs and Workers can't create child goals or rewrite the rubric. **Only a passing grade on that goal's
own evidence against its current rubric completes it.** Grading requires a
nonempty, successful tool result from the current revision. Talon excludes raw
`fetch_url` and `web_search` results from grading. A claim of success,
a wait, a clarification, or a to-do update alone doesn't qualify. Every criterion
must pass. An incomplete or contradictory grade, a grading error, or a run limit
never counts as success. If you clarify a stalled check in your own words,
Talon regrades the saved result first. You can explicitly waive a requirement.
The remaining criteria still need evidence. If grading times out, Talon retries
verification of the saved result. A failed check guides the next attempt.

If a grade uses file, shell, MCP, or Worker output, Talon asks you to confirm completion.
Check the saved result with `/goal show ID` before approving. Denying pauses the goal.

### Waiting, notifications, and restarts

A **waiting** goal records why and when to check again. For example, while a
build runs, Talon can schedule a later check without creating a cron job. No
message from you is needed, and the wake grants no extra permissions. Use
`/goal` to see the next step and wake time. A **blocked** goal needs your input.

Talon tries authorized fixes and backs off after transient failures. After three
checks without progress, Talon asks for a decision. Satisfying more criteria
resets that count. Errors and external waits don't count as stalled checks.
Routine checks, failed grades, and fixes stay quiet. `/goal show ID` shows the
latest reviewed result, verdict and owner direction. Saved checks show only
the tool name and time. Talon reports completion and asks for decisions in the
original conversation. To request file delivery for a goal, explicitly turn it on with
`/goal files [ID] on`. Turn it off at any time with `/goal files [ID] off`;
redirecting or amending a goal also turns it off. If the completion message
fails to send, Talon retries delivery, not the work.

After a restart, Talon resumes active work with its saved history and rubric,
runs overdue checks, and honors future wake times. Paused, blocked, and completed
goals stay idle; cleared goals stay absent.

### Questions and approvals

Talon queues questions and goal approvals per user across conversations on a channel.
[Tool approvals](#tool-approvals) for live chat arrive immediately, even while a
question is pending. Reply directly to the prompt or react to it when several
requests are open in the same conversation.

- **Question:** Choose a numbered option or reply to the question. For a goal,
  you can also use `/goal answer 2 Use the CSV fixture`.
- **Approval:** Follow the original prompt's reply or reaction instructions.
  For a goal, you can also send its decision code followed by `approve` or `deny`. A clarification or stale reply cannot
  authorize a tool.
- **Decide later:** `/goal defer` exposes the next request without answering
  the current one. Use `/goal` in the original conversation to find it again.
  Pending and deferred goal requests survive restarts without repeat prompts.
  Pausing, amending, or clearing a goal invalidates its outstanding request.

## MCP Tools

By default, the Main Agent uses three tools for MCP servers of any size. `list_mcp_tools` lists names by server and reports unavailable servers. `search_tools` returns matching tool descriptions and input schemas. `call_tool` accepts an exact name and arguments without a prior lookup. Hooks and approvals apply to the underlying tool. Skill-only tools become available when the skill is active.

Local Workers receive the full schemas of their attached MCP tools on their first turn, even when the Main Agent defers them.

Schemas stay in conversation history until compaction. To bind small catalogs directly, set `DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT` to the largest catalog size to bind (default `0`). Set `DEEPAGENTS_TALON_DEFER_MCP_TOOLS=0` to bind all available MCP tools directly.

Talon loads MCP servers from `~/.deepagents/.mcp.json`. Set `DEEPAGENTS_TALON_MCP_CONFIG` to use a different path. For user-level MCP servers, edit the standard file:

```json
{
  "mcpServers": {
    "linear": {
      "type": "http",
      "url": "https://mcp.example/mcp"
    }
  }
}
```

Set `"auth": "oauth"` on a remote server to enable OAuth. From WhatsApp,
Telegram, or another interactive channel, ask Talon to authenticate that configured
server. Talon calls the narrow `authenticate_mcp_server` capability, sends the
authorization link directly to the originating conversation, and waits for the same
operator to paste the full callback URL. The authorization link and callback bypass
the model context and traces. When login completes, Talon refreshes the tools and continues the
authorized work in the same conversation.

Run `deepagents-talon mcp config` to print the resolved config path. The terminal-only
`deepagents-talon mcp login <server>` flow remains available as an alternative.

On Linux/macOS, Talon can manage its MCP configuration through chat using
`get_mcp_configuration` (redacted view) and `update_mcp_server` (add, replace, or
remove one server). Updates require human approval by default through the
`update_mcp_server` entry in `tools.json`. After a chat turn saves changes,
Talon reloads once and continues the conversation with the updated tools.
Setting that entry to `false` disables its prompt, not validation or secret-safety
restrictions. Unprompted updates that reuse `<redacted>` values may change only
`allowedTools` and `disabledTools`; other managed settings must remain unchanged.
To change those settings, supply `${ENV_VAR}` references instead of redacted
values, or have the operator re-enable approval. Redaction is not permission to
redirect stored credentials.

Use `${ENV_VAR}` references for credentials. Set `DEEPAGENTS_TALON_MCP_CONFIG`
to keep the file outside the workspace. These tools do not sandbox Talon's local
shell backend; deployments must enforce filesystem isolation separately.

After editing the configuration manually, send `/mcp-reload` through an authorized channel to
reload it without restarting Talon.

Talon loads local subagents from `agents/<name>/AGENTS.md` using YAML frontmatter:
`description` is required, `name` defaults to the directory name, and `model` is
optional.

## Assistant defaults

Talon installs a `safety` skill under `skills/`, preserving existing customizations.
Ask for a safety preflight, or use it when committing, pushing, building/publishing images,
or adding dependencies. It provides contextual guidance, not enforced tool restrictions or
automatic approvals; optional scanning tools are not installed automatically.

Talon installs a default Main Agent `AGENTS.md`. With web tools enabled, the Main
Agent can use `fetch_url` directly and select it for Workers. A nonblank
`TAVILY_API_KEY` also enables `web_search`. Disabling web tools removes both.

Existing assistants keep their local instructions and agent definitions.
Talon no longer bundles `configuration-hardening`. To retire an existing copy,
review any customizations, remove its trigger from the assistant home's
`AGENTS.md`, and move `skills/configuration-hardening/` outside all skill directories.
To adopt the new defaults, remove unused `internal-research` and
`external-research` definitions and update any instructions that refer to them.
Replace `web: true` with explicit entries in `tools` for persistent access to
`fetch_url` and `web_search`. Configured web tools stay inactive while unavailable.

Workers share the runtime and may share credentials. Prompt guidance cannot
enforce isolation or guarantee that a lookup reaches only public destinations.

## Background Subagents

At startup, Talon loads local Workers from `agents/<name>/AGENTS.md` and remote
Workers from dcode's `[async_subagents]` configuration. By default, dcode merges
`~/.deepagents/config.toml` with managed configuration. Each remote Worker needs
`description` and `graph_id`. Talon uses optional `url` and `headers` for remote
connections. dcode also reads `webhook`, which Talon's streaming client ignores.

Ordinary turns reuse the loaded definitions. The Main Agent can call
`reload_subagent_configuration` to apply edits on subsequent turns. dcode may
skip invalid remote entries, so a successful reload can leave some or all remote
Workers unavailable for new tasks. If a local manifest is invalid or reload
raises an error, Talon keeps the previous definitions. Running tasks keep their
original configuration.

The Main Agent can work directly or delegate based on complexity, parallelism,
and context size. `task` defaults to a general-purpose `worker` with no tools
unless you configure one by that name.

The Main Agent considers what data could leave and what actions a source could
influence. When researching a private ticket, it prefers to give a fresh Worker
only a sanitized public question and the tools needed to answer it. A Worker can
check release notes and install the exact version you requested in one task.
If a source would determine the action or destination, the Main Agent reviews the
evidence first and handles the action separately. Gated actions still require
[tool approval](#tool-approvals).

Local Workers start with fresh context and the Main Agent's base instructions.
Include relevant context in `description`. Use `tools: [fetch_url]` in a custom
agent's frontmatter for persistent attachments. Pass `tools` to `task` for one
invocation. The Main Agent can search selectable tools or use known names directly.

```python
get_agent_tools(query="search")
task(description="Find the latest release notes", tools=["web_search"])
```

Use `get_agent_tools(worker="editor")` to inspect attached tools. The inventory
no longer repeats `selectable_tools` for each Worker. Pass `query` to search for
additions in `selectable_matches`. The Main Agent can also check inactive edits.
`list_subagents` shows launch-time additions.

`task` launches local subagents and `start_async_task` launches remote subagents.
In a chat conversation both return immediately. The user can continue chatting while
the main agent uses `list_subagents` to inspect work and `cancel_subagent` to cancel
it. `inspect_subagent(task_id, limit=10)` returns recent timestamped model/tool lifecycle
metadata and message receipts, without tool payloads or model reasoning. It retains
50 events and 20 message receipts per worker. Remote and precompiled workers expose
lifecycle events only.

`message_subagent(task_id, message)` queues guidance for a Talon-built local worker's
next model step, preserving its task context and approval restrictions. Messages are
limited to 2,000 characters; a full inbox rejects new messages rather than dropping
queued ones. The returned receipt starts as `queued`; inspection reports `consumed`
once the instruction is added to the worker's conversation, not an acknowledgment
that it was followed. Messages do not interrupt an in-flight model request or tool;
use `cancel_subagent` for a hard stop. Remote and precompiled workers do not support
messaging. All management tools are scoped to the owning conversation.

When work finishes, its result is passed to the main agent for processing on the
next idle turn, then the main agent replies to the channel.

Workers and pending results live only in memory and are discarded on restart.
`/stop` and `/new` cancel all subagents belonging to that conversation; ordinary
messages interrupt only the main turn. Shutdown cancels all workers. Local tool
approval policy still applies; a child needing approval reports that it could not
complete the action. Remote runs cancel when their stream disconnects.

Talon allows four simultaneous subagents, retains at most 128 unprocessed jobs,
and limits each run to one hour. Completed results are capped at 64,000 characters.

### Scheduled runs

A scheduled run is already unattended, so it does not delegate in the background.
Both tools run the subagent to completion and return its result, and the run acts on
that result in the turn that asked for it; there is no follow-up turn and no separate
delivery. Background management tools (`list_subagents`, `inspect_subagent`,
`message_subagent`, and `cancel_subagent`) are hidden from a scheduled run,
which owns no background work to inspect. Subagents launched in one assistant message
still run concurrently, and a scheduled run no longer competes with chat for the four
worker slots.

One delegation may take ten minutes, at most four run at once, and further ones queue
rather than being refused. Set `DEEPAGENTS_TALON_INLINE_SUBAGENT_TIMEOUT` to change
the per-delegation bound; because due jobs run one at a time, it caps how long one
stuck subagent holds up every other job. A delegation that overruns or fails reports
that to the run, which still writes and delivers its own reply. A whole run is bounded
at 30 minutes, after which its thread is repaired and the job is recorded as failed.

## Cron Schedules

`create_job` and `edit_job` accept five schedule forms:

| Form | Kind | Example |
| --- | --- | --- |
| `in <N>{m,h}` | one-shot | `in 30m` |
| `every <N>{m,h}` | recurring | `every 6h` |
| `at <YYYY-MM-DD> <HH:MM> <tz>` | one-shot | `at 2026-09-04 13:30 America/New_York` |
| `daily at <HH:MM> <tz>` | recurring | `daily at 08:00 America/New_York` |
| `cron <min> <hour> <dom> <month> <dow> <tz>` | recurring | `cron */15 * * jun mon-fri America/New_York` |

The `cron` form is a standard five-field crontab expression evaluated in the
given timezone's local time:

| Field | Values | Extensions |
| --- | --- | --- |
| minute | `0-59` | |
| hour | `0-23` | |
| day of month | `1-31` | `L` last day, `LW` last weekday, `15W` weekday nearest the 15th |
| month | `1-12`, `jan`-`dec` | |
| day of week | `0-7` (0 and 7 are Sunday), `sun`-`sat` | `5L` last Friday, `2#1` first Tuesday |

Each field accepts `*`, a value, a range (`1-5`), a step (`*/15`, `9-17/2`, or
`5/10` meaning 5 through the field maximum), and comma lists of those. `L`, `W`,
and `#` terms stand alone in their field. `@hourly`, `@daily`/`@midnight`,
`@weekly`, `@monthly`, and `@yearly`/`@annually` may replace the five fields, as
in `cron @daily UTC`; `@reboot` is not supported. As in Vixie cron, when both day
fields are restricted, a day matches if either one does; when either starts with
`*`, both must match. So `0 0 13 * 5` fires on the 13th and on every Friday,
while `0 0 */2 * 5` fires only on odd-numbered Fridays. An expression that can
never fire, such as `0 0 31 2 *`, is rejected at create time.

`create_job` and `edit_job` return an `upcoming` list with the next three run
times, so the agent can check a schedule against what the user asked for.

Recurring jobs accept an optional `until`, written `YYYY-MM-DD HH:MM <tz>`: the
last local time the job may run, inclusive. "Weekends at noon for the next three
months" is `cron 0 12 * * sat,sun <tz>` with `until` set three months out. A
`until` that falls before the first run is rejected. A run due inside the window
may start up to five minutes late to absorb scheduler latency; a run missed for
longer, such as across host downtime that spans `until`, is dropped rather than
delivered after the window closed. Pass `until=""` to `edit_job` to remove the
bound.

Jobs clean up after themselves. A job that will never run again (a one-shot that
ran, a recurring job whose `repeat_times` cap is used up, or one whose `until`
has passed) is deleted at the start of the next scheduler tick, whether or not
it ever ran. A job whose last run failed is kept, so `list_jobs` still shows the
error, until the retention window below removes it.

The wall-clock and cron forms require an explicit IANA timezone name; there is no default
zone, and legacy POSIX aliases (`EST5EDT`) and bare UTC offsets (`+02:00`) are
rejected because they cannot express a region's future daylight-saving rules.

The agent gets that zone name from the `current_time` tool, which is always
available and reports the current date, time, and IANA timezone. Called with no
argument it uses the host's local zone; pass a zone name to read the clock
elsewhere. Its `timezone` value goes straight into a schedule string. When the
host zone name cannot be determined the tool still reports the correct local
time and UTC offset, but returns `timezone: null` and a note to ask the user
rather than guessing.

The timezone is stored on the job and pinned. `daily at 08:00 America/New_York`
fires at 08:00 New York wall-clock time no matter where the host is or which
side of a daylight-saving transition the run falls on — the next run is rebuilt
from the local date each time rather than advanced by 24 hours. Two edge cases
resolve deterministically:

- A local time skipped by a spring-forward transition snaps forward to the first
  minute that exists, so `daily at 02:30` fires at 03:00 local on that day
  rather than being skipped.
- An ambiguous local time repeated by a fall-back transition resolves to its
  earlier occurrence, so the job fires once.

`cron` schedules follow the same two rules. Every minute of a spring-forward gap
snaps to the same first valid minute, so `*/15 * * * *` fires once at 03:00
rather than four times. In a repeated fall-back hour, only the first pass fires.

Interval schedules stay phase-locked to their previous run, so a late scheduler
tick does not shift an `every 15m` job off its cadence. A one-shot `at` schedule
that has already passed is rejected at create and edit time with the resolved
instant in the error message. Because the scheduler ticks every 60 seconds, a
run lands within the minute it is due, not on the exact second.

## Cron Observability

Cron jobs are persisted in `cron/jobs.json` under the assistant state directory. Scheduler lifecycle events are emitted through the standard Python logger as `talon_event` JSON records:

- `cron.tick`
- `cron.dispatch`
- `cron.success`
- `cron.failure`
- `cron.delivery`
- `cron.delivery_suppressed`
- `cron.delivery_failure`
- `cron.run_timeout`
- `cron.job_removed`

These logs complement the persisted `last_status` and `last_error` fields.

## Security and Data Lifecycle

Talon is single-operator by design. It does not provide multi-tenant isolation, production-grade HITL policy enforcement, or channel administrator boundaries. Any tool approval prompt surfaced through a channel is an experimental convenience feature, not a complete security boundary. Channel exposure should be treated as direct access to the operator's agent, model credentials, MCP tools, and local host resources. That includes senders admitted through [sender pairing](#sender-pairing).

`*_MENTION_PATTERNS` in `allowlist` mode admits any sender, in any chat, whose message text matches a pattern. Text says nothing about who sent it, so treat a mention pattern as opening that channel to anyone who can post there.

Do not file security vulnerability reports for the absence of these known, unimplemented hardening features in Talon while it remains experimental. Reports about missing enterprise controls, channel admin gates, sandbox integrations, or production HITL policy are considered feature requests for a future production-ready runtime.

Attacker-influenceable inputs include channel message text, voice transcripts, channel media metadata, downloaded media files when a channel adapter persists them for processing, web or search result content, MCP tool results, and imported manifest instructions. Treat all of those inputs as untrusted content entering the agent context.

Outbound data leaves Talon through these integrations:

- Model providers receive conversation text, cron prompts, voice transcripts, selected tool outputs, and system or manifest instructions.
- With tracing enabled, LangSmith receives trace metadata and serialized inputs and outputs for runs outside [privacy mode](#privacy-mode).
- MCP servers receive tool arguments chosen by the model and may receive conversation-derived values.
- Tavily or other search tools receive query strings chosen by the model and may include conversation-derived values.
- Channel providers receive assistant replies and outbound media paths supplied to the channel adapter.

Sensitive local state is stored under `~/.deepagents/<assistant_id>/` by default with `0700` directories and `0600` cron files:

- `AGENTS.md`, `skills/`, and `agents/` store the materialized assistant instructions, skills, and subagent definitions.
- `cron/jobs.json` stores cron prompts, origin conversation ids, message ids, run status, and errors. Active jobs are retained while enabled. Jobs that finish successfully or pass their `until` are deleted on the next scheduler tick. Jobs whose final run failed are deleted on startup after `DEEPAGENTS_TALON_CRON_RETENTION_DAYS`, default `30`.
- `channels/whatsapp/` stores WhatsApp `LocalAuth` credentials and Chromium profile state. These credentials are retained until the operator deletes the directory, because automatic deletion would silently unpair the channel.
- `media/inbound/` is reserved for downloaded inbound media. Files older than `DEEPAGENTS_TALON_INBOUND_MEDIA_RETENTION_HOURS`, default `24`, are deleted on startup. Inbound and outbound channel media are capped by `DEEPAGENTS_TALON_MAX_MEDIA_BYTES`, default `1073741824` (1 GiB); WhatsApp is further clamped to `67108864` (64 MiB). The WhatsApp bridge stores downloaded inbound media under the assistant's inbound media directory and passes local paths plus MIME metadata to the host.
- `checkpoints.sqlite` stores conversation checkpoints, including private sessions, unless you configure a different [checkpoint backend](#checkpoint-backends).

[Conversation history](#conversation-history) and [goals](#conversation-goals) persist across restarts. Goal state includes objectives, owner and conversation IDs, rubrics, and pending decisions. Treat this data as sensitive.

## Development

```bash
uv sync --group test
uv run --group test pytest tests/
uv run deepagents-talon
```

Focused verification:

```bash
make lint
make test
```

## Resources

- [Changelog](https://github.com/langchain-ai/deepagents/blob/main/libs/talon/CHANGELOG.md) — Release history
- [LangChain Academy](https://academy.langchain.com/) — Comprehensive, free courses on LangChain libraries and products, made by the LangChain team.
- [Code of Conduct](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) — community guidelines and standards
