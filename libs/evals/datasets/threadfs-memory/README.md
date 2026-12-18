# threadfs-memory: LongMemEval-S over Agent Server threads

Replicates [The bitter lesson for agent memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)
(agentic FTS5 + SQL over raw session logs: 94.6% on LongMemEval-S with their strongest model) and
compares it with grep over the same logs exposed as files by threadfs, an experimental FUSE mount
of LangGraph Agent Server threads.

One Harbor task per LongMemEval-S question. A trial's sandbox gets the question and that
question's haystack sessions (`environment/sessions.json`, no answers); the gold answer is only in
`tests/`, which Harbor uploads to the verifier after the agent finishes. The arms are graphs in
`deepagents_harbor/langgraph_project/threadfs_memory.py`:

| `agent_impl` | what the model gets |
| --- | --- |
| `threadfs-grep` | `execute` only, with the sessions seeded into a local Agent Server and mounted read-only at `/threads` by threadfs |
| `threadfs-sql` | `execute` only, with `/threads.sqlite`: a `messages` table and its FTS5 index `messages_fts` |
| `threadfs-full` | every session in the prompt, LongMemEval's reader prompt, no tools |

The verifier runs LongMemEval's judge prompts verbatim on the first of the harness's `judge_models`
(LongMemEval uses `gpt-4o-2024-08-06`) and reports `reward` and `tool_calls`.

## Run

Dispatch **📊 Evals - Harbor** with `dataset_path=datasets/threadfs-memory`, `agent_impl=threadfs-grep`
(or `-sql`, `-full`), `models=anthropic:claude-sonnet-5-5`, `sandbox_env=langsmith`,
`judge_models=gpt-4o-2024-08-06`, `rollouts_per_task=1`, `n_tasks=20` for a smoke, and
`force_build=true` the first time. CI populates the tasks
(`python -m harbor_adapters.longmemeval.main --populate datasets/threadfs-memory`, which downloads
LongMemEval-S); the tasks are git-ignored.

Every task's environment is `harbor_adapters/longmemeval/environment/` plus its own sessions.json:
a public `python:3.12-slim` base with the message-store Agent Server, sqlite3, ripgrep, and a
committed static threadfs build (`threadfs-x86_64-musl.tar.gz`; source commit and rebuild steps are
in that Dockerfile). There's no registry to push to. Harbor names LangSmith snapshots per task, so
each task builds its own snapshot on its first run.
