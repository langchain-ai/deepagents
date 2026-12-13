# Compare stock Deep Agents with a shell-only harness

This smoke test asks both agents to total paid orders from the same CSV. Stock uses the SDK defaults. Minimal replaces the authored prompt with a description of the environment, disables general-purpose delegation, and filters file tools from model requests so only `execute` remains. Both retain automatic summarization. This tests a combination of changes, not the full [Freehand protocol](https://arxiv.org/html/2612.02442v2). Neither resource feedback nor editable history is enabled.

From the repository root, install the SDK development environment and run the offline checks:

```sh
uv sync --project libs/deepagents --locked --all-groups
cd examples/freehand
uv run --project ../../libs/deepagents --no-sync python -m pytest tests/unit_tests/test_runner.py
```

For a live pair, configure `LANGSMITH_API_KEY`, the model provider's credentials, `MODEL` (a `provider:model` identifier), and `SNAPSHOT_ID` (a LangSmith Linux sandbox snapshot with a writable `/tmp`). Use a clean snapshot without secrets or shared volumes. Both agents can execute arbitrary commands inside the sandbox. Tool filtering is not isolation. Runs incur model and sandbox charges. Optionally enable `LANGSMITH_TRACING=true` to inspect the two traces.

```sh
for arm in stock minimal; do
  uv run --project ../../libs/deepagents --no-sync python runner.py "$arm" \
    --model "$MODEL" --snapshot "$SNAPSHOT_ID"
done
```

Use separate processes because registration changes the model's profile for the process. Each invocation creates a fresh sandbox and requests deletion on exit. The JSON result reports exact answer correctness (east 56, west 83), agent wall time excluding setup, and provider-reported token usage by model (`null` if unavailable). Execution errors raise rather than counting as incorrect answers. A single pair verifies wiring, not a performance advantage.
