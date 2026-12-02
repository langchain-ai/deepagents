# threadfs memory experiment

Does a deep agent with nothing but a shell, pointed at its raw past threads, make a good memory
system? This replicates [The bitter lesson for agent memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory)
(agentic SQL/FTS over raw event logs: 94.6% on LongMemEval-S with their strongest model) on
LangGraph Agent Server threads, using threadfs (an experimental, LangChain-internal FUSE mount of
Agent Server threads) to expose them as files.

Each LongMemEval-S question has ~50 haystack sessions. Every session becomes one Agent Server
thread with metadata `{question_id, session_id, session_date}`. Three arms answer each question:

| arm | what the model gets |
| --- | --- |
| `grep` | a deep agent whose only tool is `execute`, run in a directory where `threads/` is a threadfs mount filtered to the question's sessions |
| `sql` | the same agent with `threads.sqlite`, a read-only `messages(session_id, session_date, role, content, idx)` table of the same sessions (a stand-in for a threadfs view) |
| `full` | every session in the prompt, with LongMemEval's own reader prompt; no tools |

Answers are graded with LongMemEval's judge prompts (`judge.py`, copied verbatim) and its judge
model, `gpt-4o-2024-08-06`.

## Setup

Linux with FUSE, as root (threadfs mounts `/dev/fuse` directly), plus `sqlite3` on `PATH`.
`ANTHROPIC_API_KEY` for the agent and `OPENAI_API_KEY` for the judge.

```bash
uv sync

# threadfs: build it from experimental/hntrl/threadfs in langchainplus and point THREADFS_BIN at it
cd <langchainplus>/experimental/hntrl/threadfs && cargo build --release
export THREADFS_BIN=$PWD/target/release/threadfs
```

## Run

```bash
uv run langgraph dev --no-browser                 # in another shell: a graph that only stores messages
uv run python seed.py --limit 20                  # downloads LongMemEval-S (~280 MB) on first use
uv run python run.py --arm grep --limit 20        # default model: Sonnet 5.5
uv run python run.py --arm sql --limit 20 --model opus
uv run python run.py --arm full --limit 20
uv run python run.py --arm grep --summary         # table for results/grep-<model>.jsonl
```

`--limit N` takes N questions spread evenly over the file (it is grouped by question type);
`--question-types` filters first. `seed.py` and `run.py` take the same selection flags. Runs
resume: questions already in the results file are skipped. `--model fake` swaps in a scripted
model that greps for the gold answer once, to check the plumbing without API keys.
