# threadfs-memory: LongMemEval-S over Agent Server threads

Replicates the LongMemEval V1-S result of [The bitter lesson for agent memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)
(raw-log FTS5 + SQL tools: 85.8% with GPT-6 Luna, 94.6% with GPT-6.1 Sol), following its released
runners ([clavia-labs/agent-memory-benchmarks](https://github.com/clavia-labs/agent-memory-benchmarks),
`benchmarks/longmemeval-v1`). It also runs grep over the same logs, exposed as files by threadfs (an
experimental FUSE mount of LangGraph Agent Server threads), as a variant.

One Harbor task per question. A trial's sandbox gets the question and its own haystack sessions
(no answers). The gold answer is only in `tests/`, which Harbor uploads to the verifier after the
agent finishes. The arms are in `deepagents_harbor/langgraph_project/threadfs_memory.py`:

| `agent_impl` | what the model gets |
| --- | --- |
| `threadfs-sql` | the essay's tools: `sessions_list`, `sessions_search` (FTS5), `sessions_read`, `sessions_query` (SQL) |
| `threadfs-grep` | the same agent and prompt, with only a shell over the sessions mounted at `/threads` by threadfs |
| `threadfs-full` | the essay's bare in-context baseline: every session in the system prompt, no tools |

## Parity with the essay

| | essay (released code) | here |
| --- | --- | --- |
| dataset | `longmemeval_s_cleaned.json`, all 500 questions | same |
| models | GPT-6 Luna, 6.1 Terra, 6.1 Sol at `reasoning_effort=high` | same, via `models` and `reasoning_effort` |
| judge | LongMemEval's prompts, `gpt-4o-2024-08-06`, temperature 0, 10 tokens; pass if the verdict starts with "yes" | same |
| scoring | accuracy overall and per `question_type`; `_abs` questions graded by the abstention prompt within their type | same; runs that error count as failures here, while the essay grades only completed runs |
| tools | four session tools; index `sessions(session_id, session_index, date, turn_count, preview)`, `turns(session_id, session_index, date, seq, role, content)`, FTS5 `porter unicode61`; result limits 50 / 25 / 60 turns / 100 rows / 32,768 chars | same names, descriptions, schema and limits; arguments are snake_case |
| system prompt | their raw-log prompt | same; the grep arm only swaps the tool sentence |
| dates | user prompt `Current date: <question_date>\n\nQuestion: <question>`; session dates as stored | same; threadfs puts the session date in each `thread.md` heading |
| context | fresh agent per question with Tardigrade's default compaction | fresh agent, no compaction (unspecified in essay; LongMemEval-S fits in the window) |
| step limit | unspecified in essay | recursion limit 1000 |
| output budget | 16,384 tokens per call | same |
| bare ICL | `--- Session i (date) ---` blocks of `User:` / `Assistant:` turns in the system prompt under their intro | same |
| cost | per-call token usage times a per-model price table | Harbor's token usage and cost per trial in the LangSmith experiment |

Both setups pass LongMemEval's raw session ids through, and evidence sessions there start with `answer_`.

## Run

Dispatch **📊 Evals - Harbor** with `dataset_path=datasets/threadfs-memory`, `agent_impl=threadfs-sql`
(then `threadfs-grep`, `threadfs-full`), `models=openai:gpt-6-luna` (or `openai:gpt-6.1-sol`),
`reasoning_effort=high`, `sandbox_env=langsmith`, `judge_models=gpt-4o-2024-08-06`,
`rollouts_per_task=1`, `n_tasks=0` for all 500 (or `20` for a smoke), and `force_build=true` on the
first run. CI populates the tasks (`python -m harbor_adapters.longmemeval.main --populate datasets/threadfs-memory`,
which downloads the dataset); they are git-ignored.

Every task's environment is `harbor_adapters/longmemeval/environment/` plus its own sessions.json:
a public `python:3.12-slim` base with the message-store Agent Server, sqlite3, ripgrep, and a
committed static threadfs build (`threadfs-x86_64-musl.tar.gz`; the source commit and rebuild steps
are in that Dockerfile). Harbor names LangSmith snapshots per task, so each task builds its own
snapshot on its first run.
