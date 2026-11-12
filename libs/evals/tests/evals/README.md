# tests/evals/

Eval test suites for the Deep Agents SDK. See the [root README](../../README.md) for architecture, assertion model, how to write evals, and running instructions.

## Directory layout

- `conftest.py` — pytest fixtures (`--model`, `model` / `model_name`, LangSmith metadata)
- `utils.py` — core framework: `AgentTrajectory`, assertion classes, `TrajectoryScorer`, `run_agent`
- `llm_judge.py` — LLM-as-judge assertion via [openevals](https://github.com/langchain-ai/openevals)
- `pytest_reporter.py` — custom pytest plugin for efficiency summary reports
- `fixtures/` — static test data
- `data/` — benchmark samples and BFCL API implementations
- `memory_agent_bench/` — MemoryAgentBench (ICLR 2026) runner
- `tau2_airline/` — tau2-bench airline domain (vendored from [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench), MIT License; see [`libs/evals/AGENTS.md`](../../AGENTS.md#vendored-data) for formatting exclusions)

## Tweak harness

WIP: logic to switch the middlewares set experimented in test_file_operations
Metadatas should now include which "agent-factory" was used = which middleware harness

```sh
for f in default early-return; do
  LANGSMITH_TRACING=true LANGSMITH_PROJECT=deep-agents uv run --group test python -m pytest tests/evals/test_file_operations.py \
     -q --model openrouter:deepseek/deepseek-v4-flash --agent-factory "$f"
done
```