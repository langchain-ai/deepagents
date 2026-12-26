# Editable working context with Deep Agents

This [Freehand-inspired example](https://arxiv.org/html/2612.02442v2) shows how a Deep Agent can use the shell to edit what it sees on the next turn. After reading a long log, the agent can keep just two lines in its working context while LangGraph preserves the full result in the checkpoint.

The example uses the existing `HarnessProfile` API and custom middleware in `examples/freehand`. It adds no built-in profile or SDK option.

## Run a task

From `examples/freehand`, configure `LANGSMITH_API_KEY`, your provider credentials, `MODEL` (a provider-qualified chat model), and `SNAPSHOT_ID` (a Linux sandbox snapshot with a writable `/agent`). Use an OpenAI reasoning model supporting stateless Responses or an Anthropic chat model with its provider integration installed.

```bash
uv run --project ../../libs/deepagents python runner.py --model "$MODEL" --snapshot "$SNAPSHOT_ID" 'List the five largest files under /usr/bin and report their sizes.'
```

The CLI prints the final answer and requests sandbox deletion even on failure. It runs arbitrary model-generated shell commands. Use an isolated sandbox without secrets. The transcript can contain sensitive tool outputs.

## Run the example from Python

`freehand_profile` defines the prompt, shell-only tool surface, editable transcript, and resource meter. Use `create_freehand_agent` to bind the sandbox and usage collector while the SDK builds the middleware stack. The process-wide profile does not retain either resource. The SDK merges registrations, so the example registers once per model. Use a model without conflicting middleware.

```python
from runner import create_freehand_agent

agent = create_freehand_agent(model, backend, session_dir="/agent")
result = agent.invoke(
    {"messages": [{"role": "user", "content": task}]},
    config={"configurable": {"thread_id": "example"}, "recursion_limit": 400},
)
print(result["messages"][-1].text)
```

Pass a provider-qualified `model` string, a `LangSmithSandbox` backend, and a `task` string. Registration affects the process. Use a dedicated process for this profile and one synchronous session per agent and sandbox directory. Reuse the thread ID, checkpointer, and sandbox to resume.

## What the model controls

The agent can shorten tool results in `/agent/context.json` or remove complete exchanges. All providers use the same `function_call_output` rows with an editable `output` field. Signed thinking and encrypted reasoning stay in checkpoint messages, outside the sandbox transcript. The harness validates edits before inference, keeps user messages outside the editable file, and rejects invalid edits or files over 4 MiB. Emergency summarization remains available near the context limit or on provider overflow.

The meter estimates outgoing message size before the latest footer, schemas, and provider overhead. It reports remaining capacity when known, provider usage, elapsed time, and estimated cost for recognized pricing only. It does not prescribe when to compact.

## Offline checks

```bash
uv run --project ../../libs/deepagents --no-sync python -m pytest tests/unit_tests/test_runner.py tests/unit_tests/test_working.py
```
