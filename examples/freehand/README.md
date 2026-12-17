# Compare stock Deep Agents with a shell-only harness

This smoke test asks all four agents to total paid orders from the same CSV. Stock uses the SDK defaults. Minimal replaces the authored prompt with a description of the environment, disables general-purpose delegation, and filters file tools from model requests so only `execute` remains. Stock, Minimal, and Metered retain automatic summarization. This tests a combination of changes, not the full [Freehand protocol](https://arxiv.org/html/2612.02442v2). Metered adds a separate developer message after each turn’s last tool result, replaying prior reports unchanged, without changing Minimal’s system prompt or stored history. For `openai:` models, all arms use the Responses API with high reasoning effort, stateless encrypted reasoning replay and a fresh prompt-cache key per trial.

`runner.shell_profile` defines the shell-only `HarnessProfile`. Editable extends it with its prompt, `execute` description and request middleware. On OpenAI the middleware moves the assembled text to Responses `instructions` without an empty system message. Other providers use `init_chat_model` defaults and native system handling. The sandbox, meter and overflow recovery belong to the trial, not the process-wide profile. Editable uses the same meter as Metered but excludes the SDK summarizer through `HarnessProfile.excluded_middleware`. Its [Freehand-inspired](https://github.com/microsoft/FreeHand/blob/main/src/freehand/prompt.md) prompt encourages efficient, accurate work. A separate `[harness]` developer message estimates the outgoing message tokens after edits, including prior reports but excluding the new footer, tool schemas and provider overhead. It shows utilization and remaining tokens when a configured or model-profile input limit is available. It separately reports the last provider-reported input count, cumulative cache reads, estimated USD and elapsed minutes since the first model request. For [GPT-6.3 Astra](https://github.com/anomalyco/models.dev/blob/main/providers/openai/models/gpt-6.3-astra.toml), estimates assume default cache writes for all noncached input and apply long-context rates per request above 272k tokens. Unsupported prices or missing usage show as unknown. It leaves the compaction strategy to the model.

### Editable working context

The runner creates `/agent` in the sandbox by default. To use another writable absolute sandbox directory, set `FREEHAND_SESSION` on the runner (for example, `export FREEHAND_SESSION=/tmp/agent`). For OpenAI the shell sees `/agent/context.json` by default, a JSON array of native Responses assistant, reasoning and tool items serialized by ChatOpenAI. Edit `output` on `function_call_output` items, remove complete exchanges, or reorder them within a user turn. Keep each assistant’s items together and preserve encrypted reasoning and call metadata. You can also shorten an unambiguous standalone plain-text assistant message. The harness reports applied or rejected edits in developer feedback. Invalid edits and files over 4 MiB leave the previous history intact. Edits can invalidate cached prefixes. System, user and developer messages stay outside the file.

For Anthropic the same file exposes `tool_use` and `tool_result` blocks. Edit `content` on results. Signed thinking stays in checkpointed messages and is replayed with the original assistant turn. Use an Anthropic model supporting mid-conversation system messages for the meter. Other transcript formats have not been validated.

Before inference, one middleware node reconciles edits and appends newly completed messages in graph order. A private `DeltaChannel` stores references and edited text, not a second copy of every tool result. The model request resolves those references without writing back to `messages`. Only after projection, an estimated 95% of a known input limit or a `ContextOverflowError` triggers one emergency compaction attempt. The harness preserves user messages and up to two recent exchanges, summarizes older work as assistant memory, and reports compaction separately. The checkpointer retains original messages. Failed summaries and repeated overflow propagate rather than replacing history with a placeholder. Use one fresh sandbox and graph per trial. Every arm uses a fresh `InMemorySaver` and thread ID per trial. This does not persist across processes or snapshot the sandbox. Editable rewrites the complete JSON file on each normal model call; unchanged history only appends new references to the delta channel.

From the repository root, install the SDK development environment and run the offline checks:

```sh
uv sync --project libs/deepagents --locked --all-groups
cd examples/freehand
uv run --project ../../libs/deepagents --no-sync python -m pytest tests/unit_tests/test_runner.py
```

For a live comparison, configure `LANGSMITH_API_KEY`, the model provider's credentials, `MODEL` (a `provider:model` identifier), and `SNAPSHOT_ID` (a LangSmith Linux sandbox snapshot with a writable `/tmp`). Use a clean snapshot without secrets or shared volumes. All agents can execute arbitrary commands inside the sandbox. Tool filtering is not isolation. Runs incur model and sandbox charges. Optionally enable `LANGSMITH_TRACING=true` to inspect the traces.

```sh
for arm in stock minimal metered editable; do
  uv run --project ../../libs/deepagents --no-sync python runner.py "$arm" \
    --model "$MODEL" --snapshot "$SNAPSHOT_ID"
done
```

Use separate processes because registration changes the model's profile for the process. Each invocation creates a fresh sandbox and requests deletion on exit. The JSON result reports exact answer correctness (east 56, west 83), agent wall time excluding setup, and provider-reported token usage by model (`null` if unavailable). Execution errors raise rather than counting as incorrect answers. A single comparison verifies wiring, not a performance advantage.

## Save and compare experiments in LangSmith

With the same environment as above, run the following from `examples/freehand`:

```sh
export LANGSMITH_TRACING=true
for arm in stock minimal metered editable; do
  uv run --project ../../libs/deepagents --no-sync python experiment.py "$arm" \
    --model "$MODEL" --snapshot "$SNAPSHOT_ID" --dataset freehand-smoke-v1 || break
done
```

The first invocation creates the dataset if needed. All runs verify the same prompts, files, and references and reuse the same example IDs. Use a new name for changed fixtures. Each arm runs four cases sequentially: CSV totals, a two-file join, duplicate errors in a noisy log, and a Python pricing boundary bug. Budget for 16 sandbox sessions plus model calls. The dataset and traces contain synthetic file contents and model outputs.

Open the printed experiment links or select `freehand-stock-*`, `freehand-minimal-*`, `freehand-metered-*`, and `freehand-editable-*` in the dataset's Experiments tab and click Compare. Check `correct` (1 or 0), then inspect paired traces and token usage. Root latency includes sandbox setup and teardown; `seconds` measures agent execution only. Check run errors separately from wrong answers. These four cases are a wiring check, not evidence of superiority.

## Run the larger suite

Replace `--dataset freehand-smoke-v1` with `--challenge` in the loop above. This uses `freehand-challenge-v1` without changing the smoke dataset. Each arm runs 12 new tasks: four program analysis problems, four data reconciliation problems, and four evidence searches across 16,000 log lines each. Budget for 48 sandbox sessions per model. Large files test selective retrieval but do not guarantee context compaction.

`model_calls` uses LangSmith model run IDs. Only `usage` contains provider counts. Do not add cached input or reasoning again. Other fields estimate overlapping parts of each request: `messages` includes system and tool messages, `schemas` is separate, and tool call IDs distinguish new from replayed observations. Metered estimates message size before adding the report. Earlier reports consume context but keep the prefix reusable. The first request has no usage report. Compare cache reads separately.
