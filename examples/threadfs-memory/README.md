# threadfs memory experiment

Does a deep agent with nothing but a shell, pointed at its raw past threads, make a good memory
system? This replicates [The bitter lesson for agent memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)
(agentic SQL/FTS over raw event logs: 94.6% on LongMemEval-S with their strongest model) on
LangGraph Agent Server threads, using threadfs (an experimental, LangChain-internal FUSE mount of
Agent Server threads) to expose them as files.

Every LongMemEval-S haystack session is a thread on one Agent Server, with metadata
`{question_id, session_id, session_date}`. Each question is a [Harbor](https://github.com/harbor-framework/harbor)
task run in a LangSmith sandbox, and each arm × model is a LangSmith experiment:

| arm (`graph=`) | what the model gets |
| --- | --- |
| `grep` | a deep agent whose only tool is `execute`, with the question's sessions mounted read-only at `/threads` by threadfs |
| `sql` | the same agent with `/threads.sqlite`: `messages(session_id, session_date, role, content, idx)` for the same sessions, with an FTS5 index `messages_fts` (a stand-in for a threadfs view) |
| `full` | every session in the prompt, with LongMemEval's own reader prompt; no tools |

The trial sandbox holds no dataset and no answers: the agent sees only its question and its own
sessions. Harbor's verifier then runs LongMemEval's judge (`judge/judge.py`, prompts copied
verbatim, `gpt-4o-2024-08-06`) and reports `reward` (correct) and `tool_calls` as feedback; tokens
and cost come from the traces.

## Run

Needs `LANGSMITH_API_KEY`, `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`, plus a static threadfs build
(`cargo build --release --target x86_64-unknown-linux-musl` in `experimental/hntrl/threadfs` in langchainplus).

```bash
uv sync
THREADFS_BIN=<path to threadfs> uv run python infra.py snapshot   # trial snapshot, once
eval "$(uv run python infra.py server)"                            # Agent Server sandbox; exports THREADS_URL, THREADS_TOKEN (24h)
uv run python seed.py --limit 20                                   # downloads LongMemEval-S (~280 MB) on first use
uv run python tasks.py --limit 20                                  # Harbor tasks in tasks/

ARM=grep MODEL=anthropic:claude-sonnet-5-5
uv run harbor run -p tasks -n 8 --yes --jobs-dir jobs \
  --agent langgraph --agent-kwarg project_path=agent --agent-kwarg config=langgraph.json \
  --agent-kwarg graph=$ARM --agent-kwarg python_version=3.12 \
  --agent-env 'ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}' --agent-env LANGSMITH_TRACING=true \
  --model $MODEL --env langsmith --ek snapshot_name=threadfs-memory \
  --plugin langsmith --plugin-kwarg dataset_name=longmemeval-s \
  --plugin-kwarg experiment_name=threadfs-memory-$ARM-${MODEL#*:}
```

`--limit N` takes N questions spread evenly over the file (it is grouped by question type);
`--question-types` filters first. `seed.py` and `tasks.py` take the same flags. `seed.py` skips a
question whose thread count matches its haystack and re-seeds any other, so an interrupted seed
is fixed by running it again. Delete the server sandbox (`threadfs-memory-server`) when done.
