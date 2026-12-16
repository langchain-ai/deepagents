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

## Comparing harnesses

Evals hold the model fixed and can vary the *harness*: extra middleware layered on every
`create_deep_agent` call. Variants live in `harnesses.py` (`HARNESSES`); an autouse fixture in
`conftest.py` swaps them in, so test files are not modified. `default` is the untouched SDK.
The variant is recorded as `agent_factory` in the LangSmith experiment metadata.

Tests built on bare `create_agent` (`test_langchain_middleware_todo`, `test_goal_tools`) and
`test_auto_mode_authorization` are unaffected by the harness.

Harness comparisons skip the external MemoryAgentBench and tau2 airline benchmarks and run
only the local eval suites:

```sh
for f in default early-return; do
  LANGSMITH_TRACING=true LANGSMITH_PROJECT=deep-agents uv run --group test python -m pytest tests/evals \
     --ignore=tests/evals/memory_agent_bench --ignore=tests/evals/tau2_airline \
     -q --model openrouter:deepseek/deepseek-v4-flash --agent-factory "$f"
done
```

### Quick runs on a harness subset

The full local suite is large (~170 tests) and many tests are unrelated to a given middleware.
`HARNESS_SUBSETS` in `harnesses.py` maps a harness to the tests worth running for it: the cases
the middleware targets, plus a few damage-control cases where it should stay out of the way.
`--harness-subset` keeps only those tests; pass the same value to both runs, `default` included,
so the comparison is on the same tests. External benchmarks are outside every subset, so the
`--ignore` flags are not needed.

```sh
for f in default early-return; do
  LANGSMITH_TRACING=true LANGSMITH_PROJECT=deep-agents uv run --group test python -m pytest tests/evals \
     -q --model openrouter:deepseek/deepseek-v4-flash --agent-factory "$f" --harness-subset early-return
done
```

The `early-return` subset (~75 tests) targets file operations, tool selection, and short
lookup chains, where a tool's output can be the final answer. For damage control it adds
follow-up questions, multi-answer synthesis, and a few memory, todo, and subagent tests.
An `include` pattern that no longer matches a test in a collected module aborts the run.
