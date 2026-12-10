"""Prompt/rendering helpers for REPL and PTC system prompts."""

from __future__ import annotations

import contextlib
import inspect
import json
import re
import threading
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Literal, get_type_hints

from langchain_core.utils.json_schema import dereference_refs
from pydantic import TypeAdapter

if TYPE_CHECKING:
    from collections.abc import Sequence, Set as AbstractSet

    from langchain_core.tools import BaseTool

_CAMEL_SEP = re.compile(r"[-_]([a-z])")
_JS_IDENTIFIER = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")
_SCALAR_TYPES = {
    "string": "string",
    "integer": "number",
    "number": "number",
    "boolean": "boolean",
    "null": "null",
}
_REPL_SYSTEM_PROMPT_TEMPLATE = (
    "### Interpreter\n\n"
    "{repl_intro_line}\n\n"
    "{state_persistence_line}\n"
    "- Top-level `await` works; Promises resolve before the call returns.\n"
    "- Make one `{tool_name}` call at a time: a call made while another runs "
    "fails. For parallel work, use `Promise.allSettled` inside one call.\n"
    "{sandbox_line}\n"
    "{side_effects_line}\n"
    "- {timeout_line}Memory: {memory_limit_mb} MB total.\n"
    "{output_lines}"
)
_CONSOLE_OUTPUT_LINES = (
    "- `console.log` output is captured and returned alongside the result.\n"
    "- The returned value and the console output are each cut at "
    "{max_result_chars:,} characters, ending in a `[truncated N chars]` marker. "
    "Return or print only what you need: slice, summarize, or select fields in JS."
)
_RESULT_OUTPUT_LINES = (
    "- The returned value is cut at {max_result_chars:,} characters, ending in a "
    "`[truncated N chars]` marker. Return only what you need: slice, summarize, "
    "or select fields in JS."
)
FS_SYSTEM_PROMPT = """

### Files: `fs`

`fs` is a global over this agent's files, the same files your file tools see. \
Its functions return Promises, as Node's `fs/promises` does (`fs.promises` is \
the same API), and read and write UTF-8 text. Paths are absolute; relative \
paths resolve from `/`.

- `await fs.readFile(path)` returns the whole file as a string, without line \
numbers or headers, as in `JSON.parse(await fs.readFile("/a.json"))`. \
`await fs.readFile(path, "base64")` returns any file, such as an image, as base64.
- To look at an image, make it the final value: `({type: "image", base64: \
await fs.readFile("/chart.png", "base64"), mime_type: "image/png"})`. Set \
`mime_type` to the file's actual format, such as `image/jpeg` for a JPEG. An \
array of images and strings shows each in order.
- `await fs.writeFile(path, text)` creates or replaces a file, creating parent \
directories.
- `await fs.readdir(dir)` lists entry names. `await fs.access(path)` rejects \
with `ENOENT` if the path is missing; as a boolean, \
`await fs.access(path).then(() => true, () => false)`.
- `await fs.rm(path, { recursive, force })` deletes as Node's does: a directory \
needs `recursive: true`, and `force: true` ignores a missing path.
- Errors are Node errors: check `err.code`, such as `ENOENT`, `EISDIR`, or \
`EACCES`.
- There are no sync functions such as `readFileSync`, no streams or callbacks, \
and no `require`."""
_SUBAGENT_SYSTEM_PROMPT_TEMPLATE = """

### Dispatching Subagents with `task`

`task` is your primitive for running configured subagents from inside the
JavaScript REPL. Your job here is to DISTRIBUTE work, not to do it yourself:
write JavaScript that fans work out to subagents and assembles their results.
You handle the orchestration - fan-out, filtering, deduplication, multi-stage
flow, and synthesis - in plain JavaScript.

#### The primitive

```javascript
await task({
  description,      // full autonomous task prompt
  subagentType,     // configured subagent name
  label,            // optional short UI label for this dispatch
  responseSchema,   // optional JSON Schema for structured output
}); // -> Promise<unknown>
```

`task` runs a full agentic loop for the selected configured subagent. The
subagent can use whatever tools it was configured with, iterate, inspect
context, and return one final result. `subagentType` is required; use one of
the configured subagent names.

`description` is the only prompt the subagent receives for this dispatch. Make
it complete: the goal, the constraints, what to inspect, and the exact shape
or level of detail you expect back. Give context as locators — file paths and
symbol names — not as pasted file contents. If you already read a file while
exploring, still pass its path and let the subagent read it; do not paste back
what you read. Each dispatch is stateless from the caller's perspective; you
cannot send follow-up messages to the same subagent run.

`label` is optional: when provided, it is shown in the live progress UI
instead of the default description-derived fallback. It is not sent to the
subagent and does not affect execution.

`responseSchema` is optional, but set it on any dispatch whose result feeds
later code. A deterministic, typed shape is what lets you compose the next
stage reliably — index it, sort it, compare fields, branch on it, merge it —
instead of parsing free-form text. This is what makes a whole workflow
composable as one script. When provided, the resolved value is already a typed
JavaScript value matching the schema; do not call `JSON.parse` unless the
subagent intentionally returned a JSON string. Dynamic schemas work for
declarative subagents; runnable-backed subagents reject dynamic schemas because
their runnable is already compiled.

#### Approval model

`task` dispatches from inside the already-running `{tool_name}` call. It
does not route through the parent agent's `ToolNode`-managed `task` tool and
does not trigger parent-level `interrupt_on` / HITL approval for each dispatch.
Declarative subagents still honor approval middleware configured inside their
own spec. If you need approval before launching a subagent from the parent, use
the normal `task` tool outside JavaScript or ensure the `{tool_name}` call
itself is approval-gated.

#### Mental model

Hold your work in JS: an array of items in, an array of results out. Merge each
dispatch result back onto its item. Multi-stage analysis means: run a pass,
filter or regroup the array in JS, then run another pass over the survivors.
{split_calls}
#### Fan out with bounded concurrency

Dispatch independent work in parallel with `Promise.allSettled`, so one failed
dispatch doesn't lose the rest of the batch. Batches around 10 are a
conservative recommendation, not a required limit; use larger batches when
appropriate for the workload and its admission controls. The bridge enforces
a per-REPL cap of {max_subagent_concurrency} concurrent subagent calls; excess
calls wait for capacity.

```javascript
const files = ["/src/a.ts", "/src/b.ts", "/src/c.ts"]; // found while exploring
const batchSize = 10;
const reviewed = [];
for (let i = 0; i < files.length; i += batchSize) {
  const batch = files.slice(i, i + batchSize);
  const outcomes = await Promise.allSettled(batch.map(async (file) => {
    const result = await task({
      description: "Read " + file + " and review it for SQL injection. " +
        "Cite line numbers.",
      subagentType: "reviewer",
      responseSchema: {
        type: "object",
        properties: {
          vulnerabilities: {
            type: "array",
            items: {
              type: "object",
              properties: {
                type: { type: "string" },
                line: { type: "number" },
                evidence: { type: "string" },
              },
              required: ["type", "line", "evidence"],
            },
          },
        },
        required: ["vulnerabilities"],
      },
    });
    return { file, ...result };
  }));
  reviewed.push(...outcomes.map((outcome, j) => outcome.status === "fulfilled"
    ? outcome.value
    : { file: batch[j], error: String(outcome.reason) }));
}
reviewed;
```

#### Explore with your own tools first, then distribute

You already have your normal tools for reading, listing, globbing, and
grepping files. Use them to explore and understand the task BEFORE you write
the orchestration script. These are ordinary tool calls, separate from the
`{tool_name}` tool: read the data file, list or glob the directory, grep for
what matters, then decide how to split the work.

Never write `{tool_name}` code that spawns a subagent just to read or parse a
file or list a directory. That is a deterministic step you do yourself with a
direct tool call; spending a whole agent loop on it is wasteful.

Once you understand the shape of the work, you have creative freedom in how
you split it:

- One dispatch per file or per record, when the items are already separate.
- Chunk a large input yourself — read it, split it, optionally write a small
  input file per chunk — and dispatch one subagent per chunk.
- A cheap classification pass first, then deeper dispatches only for the items
  that warrant them.

Then write JavaScript in the `{tool_name}` tool that distributes the heavy,
agentic work to subagents with `task()`: analyzing file contents, exploring a
codebase, making judgment calls, rewriting code, or synthesizing a report.

Hand each subagent a locator, not a payload. Subagents have their own file
tools, so for anything that lives in a file — a file to review, rewrite, or
audit — pass the path and let the subagent read it. Do NOT read a whole file
just to paste its contents into the description; that bloats every dispatch
and duplicates the file across them. Reserve inline content for small or
derived data that has no path of its own: a single parsed record, or a chunk
you split out of a larger input (write the chunk to its own file and pass that
path if it is large). Assemble the results in JS.

#### Compose multiple stages

Filter the fulfilled results in JS between passes. For example: first ask
subagents for a cheap classification, filter to the risky items, then dispatch
deeper reviews only for those items. Keep failed dispatches next to their
inputs so they can be reported or retried.

```javascript
const tagged = await Promise.allSettled(files.map((file) =>
  task({
    description: "Read " + file + " and classify it as handler, util, " +
      "test, or config.",
    subagentType: "reviewer",
    responseSchema: {
      type: "object",
      properties: { kind: { type: "string" }, risky: { type: "boolean" } },
      required: ["kind", "risky"],
    },
  })
));

const failed = files.filter((_, i) => tagged[i].status === "rejected");
const riskyHandlers = files.filter((_, i) => tagged[i].status === "fulfilled" &&
  tagged[i].value.kind === "handler" && tagged[i].value.risky);
const reviews = await Promise.allSettled(riskyHandlers.map((file) =>
  task({
    description: "Deep security review of " + file + ". Cite line numbers.",
    subagentType: "reviewer",
  })
));
const deepReviews = reviews.map((outcome, i) =>
  ({ file: riskyHandlers[i], ...outcome }));
({ deepReviews, failed });
```

#### Return results via the last expression

The value of the last expression in an `{tool_name}` call (or a resolved
top-level `await`) is returned to you as the result. Make that final
expression the variable holding your result and read it from there.
Use `console.log` only for incidental debugging.

{file_output}

{reuse_section}#### When the user asks for a "workflow"

If the user's request mentions running a "workflow" (or otherwise uses the
word "workflow"), fan the work out to subagents rather than doing it all
yourself. Explore with your own tools first as needed, then write JavaScript
in the `{tool_name}` tool that dispatches subagents with `task()` and
assembles their results. The point is to distribute the heavy work in
parallel, not to grind through it one tool call at a time.
"""
# Subagent-prompt pieces that only hold when REPL state outlives one call.
_SPLIT_CALLS_PARAGRAPH = """
You can run the whole workflow in one `{tool_name}` call or split it across
several — both are fine. A single end-to-end script (generate, compare, pick a
winner; or review every item, then synthesize) is clean when you can write it
in one go; splitting is also fine when you want to inspect results between
stages. Either way, don't redo work across calls — reuse what is already in
scope (see "Reuse what earlier evals left in scope" below).
"""
_KEEP_IN_STATE_FILE_OUTPUT = """\
Keep large data in a JS variable rather than returning it; it lasts as long
as REPL state does (see the state rule above). Write output to a file only
when it must outlive REPL state or another tool must read it."""
_CALL_MODE_FILE_OUTPUT = """\
Write output to a file only when a later call or another tool must read it."""
_FS_FILE_ROUTE = "Use `fs.writeFile` for that."
_SUBAGENT_FILE_ROUTE = """\
For that, have a subagent write it, or write it with your own file tool once
the `{tool_name}` call returns."""
_REUSE_SECTION = """\
#### Reuse what earlier evals left in scope

While REPL state lasts (see the state rule above), every top-level variable,
function, and class you declare is kept and is available in your next
`{tool_name}` call. So if a later step needs something an earlier eval
produced or bound, **reference that variable by name** — do not write a new
literal that re-types data a previous eval already returned or computed.

If you catch yourself pasting a big array or object of values you produced in
an earlier call, that is the tell: the variable is still in scope, so use it.
Re-typing prior results as a fresh literal wastes tokens and drifts from what
actually ran.

```javascript
// An earlier eval bound these:
//   const auditOutcomes = await Promise.allSettled(files.map(/* ...audit... */));

// A later eval — reference them; do NOT paste the findings back in as a literal:
const findings = auditOutcomes.flatMap((outcome, i) =>
  outcome.status === "fulfilled"
    ? outcome.value.findings.map((f) => ({ ...f, file: files[i] }))
    : []
);
const verified = await Promise.allSettled(findings.map((f) =>
  task({
    description: "Verify this finding: " + f.evidence,
    subagentType: "verifier",
  })
));
verified.map((outcome, i) => ({ finding: findings[i], ...outcome }));
```

"""


def render_repl_system_prompt(
    *,
    tool_name: str,
    timeout: float | None,
    memory_limit_mb: int,
    max_result_chars: int,
    mode: Literal["thread", "turn", "call"],
    ptc_attached: bool = False,
    files_attached: bool = False,
    capture_console: bool = True,
) -> str:
    """Render the base REPL system prompt text for `CodeInterpreterMiddleware`.

    `ptc_attached` controls the "external side effects" bullet: when host
    tools are exposed as the `tools.*` namespace it points the model at the
    API reference; otherwise it states the REPL is pure computation.
    Without `capture_console` the guest has no `console`, so the prompt
    leaves it out.
    """
    if files_attached:
        sandbox_line = (
            "- Runtime sandbox: no network, stdlib, or wall-clock APIs (`fetch`, "
            "`process`, real `Date.now()` are unavailable or stubbed). Files are "
            "reachable through `fs`, documented below."
        )
    else:
        sandbox_line = (
            "- Runtime sandbox: no built-in filesystem, network, stdlib, or wall-clock "
            "APIs (`fetch`, `require`, `fs`, `process`, real `Date.now()` are "
            "unavailable or stubbed)."
        )
    if ptc_attached:
        side_effects_line = (
            "- External side effects from inside the REPL are only reachable "
            "via the `tools.*` namespace documented in the API reference below."
        )
    elif files_attached:
        side_effects_line = (
            "- Apart from `fs`, the REPL has no access to host tools or the "
            "network. Return values to communicate results."
        )
    else:
        side_effects_line = (
            "- The REPL has no access to host tools, files, or the network: it "
            "is pure computation. Return values to communicate results."
        )
    if mode == "call":
        repl_intro_line = (
            f"An `{tool_name}` tool is available. It runs JavaScript in a fresh "
            "sandboxed REPL for each invocation."
        )
        state_persistence_line = (
            "- State (variables, functions) does not persist across tool calls. "
            "Each invocation starts from a blank environment."
        )
    elif mode == "thread":
        repl_intro_line = (
            f"An `{tool_name}` tool is available. It runs JavaScript in a persistent "
            "REPL."
        )
        state_persistence_line = (
            "- State (variables, functions) persists across tool calls and across "
            "multiple turns for this conversation thread."
        )
    else:
        repl_intro_line = (
            f"An `{tool_name}` tool is available. It runs JavaScript in a persistent "
            "REPL."
        )
        state_persistence_line = (
            "- State (variables, functions) persists across tool calls within "
            "a single turn of conversation. They DO NOT persist across multiple turns."
        )
    return _REPL_SYSTEM_PROMPT_TEMPLATE.format(
        tool_name=tool_name,
        repl_intro_line=repl_intro_line,
        state_persistence_line=state_persistence_line,
        sandbox_line=sandbox_line,
        side_effects_line=side_effects_line,
        timeout_line=("" if timeout is None else f"Timeout: {timeout}s per call. "),
        memory_limit_mb=memory_limit_mb,
        output_lines=(
            _CONSOLE_OUTPUT_LINES if capture_console else _RESULT_OUTPUT_LINES
        ).format(max_result_chars=max_result_chars),
    )


def render_subagent_system_prompt(
    *,
    mode: Literal["thread", "turn", "call"],
    tool_name: str = "eval",
    max_subagent_concurrency: int = 32,
    files_attached: bool = False,
) -> str:
    """Render guidance for the top-level QuickJS `task` global.

    In `call` mode REPL state ends with each call, so advice that relies on
    reusing variables across calls is left out.
    """
    persistent = mode != "call"
    file_output = (
        (_KEEP_IN_STATE_FILE_OUTPUT if persistent else _CALL_MODE_FILE_OUTPUT)
        + "\n"
        + (_FS_FILE_ROUTE if files_attached else _SUBAGENT_FILE_ROUTE)
    )
    prompt = (
        _SUBAGENT_SYSTEM_PROMPT_TEMPLATE.replace(
            "{split_calls}", _SPLIT_CALLS_PARAGRAPH if persistent else ""
        )
        .replace("{file_output}", file_output)
        .replace("{reuse_section}", _REUSE_SECTION if persistent else "")
    )
    return prompt.replace("{tool_name}", tool_name).replace(
        "{max_subagent_concurrency}", str(max_subagent_concurrency)
    )


def render_eval_tool_code_doc(*, mode: Literal["thread", "turn", "call"]) -> str:
    """Render the eval tool's `code` argument description."""
    if mode == "call":
        persistence = (
            "Each call runs in a fresh REPL environment (no cross-call state)."
        )
    elif mode == "thread":
        persistence = (
            "State persists across calls and across turns in this conversation."
        )
    else:
        persistence = (
            "State persists across calls within a turn, but resets between turns."
        )
    return (
        "JavaScript expression or statement(s) to evaluate in the sandboxed REPL. "
        f"{persistence}"
    )


def render_eval_tool_description(
    *, mode: Literal["thread", "turn", "call"], files_attached: bool = False
) -> str:
    """Render the public eval tool description."""
    if mode == "call":
        state_line = (
            "Each call runs in a fresh sandboxed REPL with no state carried over."
        )
    elif mode == "thread":
        state_line = (
            "Persistent state is enabled: variables and functions defined in one "
            "call are visible to subsequent calls in this conversation."
        )
    else:
        state_line = (
            "Persistent state is enabled within a single turn: variables and "
            "functions defined in one call are visible to later calls within "
            "the same turn, but reset between turns."
        )
    missing = "network or" if files_attached else "built-in filesystem, network, or"
    return (
        "Execute JavaScript in a sandboxed REPL. "
        f"{state_line} No {missing} real clock. "
        "Top-level `await` is supported; a final-expression Promise resolves "
        "before the call returns. Only one call can run at a time: do not "
        "issue parallel calls; use `Promise.allSettled` inside a single call "
        "instead."
    )


def to_camel_case(name: str) -> str:
    """Convert `snake_case` / `kebab-case` → `camelCase`."""
    return _CAMEL_SEP.sub(lambda m: m.group(1).upper(), name)


def is_valid_js_identifier(name: str) -> bool:
    """Return whether `name` is a valid JavaScript identifier."""
    return _JS_IDENTIFIER.fullmatch(name) is not None


def is_valid_ptc_tool_name(name: str) -> bool:
    """Return whether a tool can be exposed as `tools.<camelCaseName>`."""
    return is_valid_js_identifier(to_camel_case(name))


def render_ptc_prompt(
    tools: Sequence[BaseTool],
    *,
    tool_name: str = "eval",
    deferred: AbstractSet[str] = frozenset(),
) -> str:
    """Build the `tools` namespace section of the system prompt.

    Tools named in `deferred` stay callable but are left out of the reference;
    one line tells the model it can call them once tool search finds them.
    """
    listed = [tool for tool in tools if tool.name not in deferred]
    search_line = (
        "\n\nTools found through tool search can also be called from code as "
        "`await tools.<camelCaseName>({ ... })`."
        if len(listed) < len(tools)
        else ""
    )
    if not listed:
        return search_line
    body = "\n\n".join(_render_tool_block(tool) for tool in listed)
    return (
        "\n\n"
        "### API Reference — `tools` namespace\n\n"
        "The agent tools listed below are exposed on the global object at "
        "`globalThis.tools` (also reachable as `tools`). Each takes a single "
        "object argument and returns a Promise that resolves to the tool's "
        "native value: strings as strings, numbers as numbers, lists as "
        "arrays, dicts as objects, and `None` as `null`. You do NOT need to "
        "`JSON.parse` results — they are already typed.\n\n"
        "Invocation pattern: `await tools.<name>({ ... })`.\n\n"
        "- Start independent calls together with `Promise.allSettled`, in "
        "bounded batches for long lists, so one rejected call doesn't lose the "
        "rest. Keep each input next to its outcome. A tool that reports an "
        "error rejects with its error text.\n"
        f"- If the task needs multiple tool calls, prefer one `{tool_name}` "
        "invocation that performs all of them rather than splitting the work "
        f"across multiple `{tool_name}` calls — each round-trip costs a model "
        "turn.\n"
        "- Pipeline dependent calls within a single program. If a result from "
        "one tool is needed as input to a later tool, chain them in one "
        "program instead of returning the intermediate value to the model.\n"
        "- If a tool returns an ID or other value that can be passed directly "
        "into the next tool, trust it and chain the calls instead of stopping "
        "to double-check it.\n"
        "- To inspect an intermediate value, `console.log` it inside the same "
        "program; otherwise, fetch as much information as possible in one "
        "call.\n"
        f"- Only split work across multiple `{tool_name}` invocations when "
        "you genuinely cannot determine what to do next without additional "
        "model reasoning or user input.\n\n"
        "Example shape — substitute real tool names:\n\n"
        "```typescript\n"
        'const users = await tools.findUsers({ name: "Ada" });\n'
        "const userId = users[0].id;\n"
        "const [city, normalized] = await Promise.allSettled([\n"
        "  tools.cityForUser({ user_id: userId }),\n"
        '  tools.normalize({ name: "Ada" }),\n'
        "]);\n"
        "\n"
        "// Long list: bound each batch and keep each id with its outcome.\n"
        "const threads = [];\n"
        "for (let i = 0; i < ids.length; i += 8) {\n"
        "  const batch = ids.slice(i, i + 8);\n"
        "  const outcomes = await Promise.allSettled(\n"
        "    batch.map((id) => tools.getThread({ thread_id: id })),\n"
        "  );\n"
        "  threads.push(...outcomes.map((o, j) => ({ id: batch[j], ...o })));\n"
        "}\n"
        "({ city, normalized, threads });\n"
        "```\n\n"
        "```typescript\n"
        f"{body}\n"
        "```"
        f"{search_line}"
    )


# Rendered blocks, shared across middleware instances and threads so agents
# rebuilt per run don't render them again. Keyed on what a block is built from.
_TOOL_BLOCKS: OrderedDict[tuple[Any, ...], str] = OrderedDict()
_TOOL_BLOCKS_LOCK = threading.Lock()
_MAX_TOOL_BLOCKS = 256


def _render_tool_block(tool: BaseTool) -> str:
    key = _tool_block_key(tool)
    if key is not None:
        with _TOOL_BLOCKS_LOCK:
            if (block := _TOOL_BLOCKS.get(key)) is not None:
                _TOOL_BLOCKS.move_to_end(key)
                return block
    signature = _render_signature(
        to_camel_case(tool.name),
        _safe_json_schema(tool),
        return_type=_render_return_type(tool),
    )
    description = (
        (tool.description or "").strip().splitlines()[0] if tool.description else ""
    )
    block = f"/** {description} */\n{signature}"
    if key is not None:
        with _TOOL_BLOCKS_LOCK:
            _TOOL_BLOCKS[key] = block
            if len(_TOOL_BLOCKS) > _MAX_TOOL_BLOCKS:
                _TOOL_BLOCKS.popitem(last=False)
    return block


def _tool_block_key(tool: BaseTool) -> tuple[Any, ...] | None:
    """Key a tool's block by content; `None` (not cached) if that's unhashable."""
    schema = tool.args_schema
    if isinstance(schema, dict):  # e.g. MCP tools: key on the schema itself
        schema = json.dumps(schema, sort_keys=True, default=str)
    key = (tool.name, tool.description, schema, _return_annotation(tool))
    try:
        hash(key)
    except TypeError:  # e.g. an `Annotated[..., {dict}]` return annotation
        return None
    return key


def _safe_json_schema(tool: BaseTool) -> dict[str, Any] | None:
    try:
        if tool.args_schema is None:
            return None
        schema = tool.tool_call_schema
        # MCP adapters (and other dict-based tools) pass raw JSON Schema.
        if isinstance(schema, dict):
            return dereference_refs(schema)
        model_json_schema = getattr(schema, "model_json_schema", None)
        if callable(model_json_schema):
            return dereference_refs(model_json_schema())
    except Exception:  # noqa: BLE001 — prompt rendering is best-effort
        return None
    return None


def _render_signature(
    fn_name: str,
    schema: dict[str, Any] | None,
    *,
    return_type: str = "unknown",
) -> str:
    return_clause = f"Promise<{return_type}>"
    default_signature = (
        f"tools.{fn_name}(input: Record<string, unknown>): {return_clause}"
    )
    if not schema or not isinstance(schema.get("properties"), dict):
        return default_signature
    props: dict[str, Any] = schema["properties"]
    required = set(schema.get("required", []))
    fields = []
    for key, prop in props.items():
        optional = "" if key in required else "?"
        type_str = _json_schema_to_ts(prop)
        desc = prop.get("description") if isinstance(prop, dict) else None
        prefix = f"/**\n *{desc}\n */ " if desc else ""
        fields.append(f"  {prefix}{key}{optional}: {type_str};")
    body = "\n".join(fields) if fields else ""
    if not body:
        return default_signature
    return f"tools.{fn_name}(input: {{\n{body}\n}}): {return_clause}"


# Return types come from the tool's underlying function annotation (LangChain
# has no output schema for function tools). We feed the annotation through
# `pydantic.TypeAdapter` to get a JSON Schema and render it through the same
# `_json_schema_to_ts` we use for input args.


def _return_annotation(tool: BaseTool) -> Any:
    target = getattr(tool, "func", None) or getattr(tool, "coroutine", None)
    annotation = inspect.Signature.empty
    if target is not None:
        with contextlib.suppress(TypeError, ValueError, NameError):
            signature = inspect.signature(target)
            resolved = get_type_hints(target)
            annotation = resolved.get("return", signature.return_annotation)
    return annotation


def _render_return_type(tool: BaseTool) -> str:
    """Render the return annotation as a TS type, defaulting to `unknown`."""
    annotation = _return_annotation(tool)
    if annotation is inspect.Signature.empty or annotation is Any:
        return "unknown"
    try:
        schema = TypeAdapter(annotation).json_schema()
    except Exception:  # noqa: BLE001 — schema generation is best-effort
        return "unknown"
    return _json_schema_to_ts(dereference_refs(schema))


def _json_schema_to_ts(prop: dict[str, Any] | bool) -> str:  # noqa: FBT001  # bool subschema
    """JSON-Schema → TS type renderer for `$ref`-free (dereferenced) schemas."""
    # Raw (e.g. MCP) schemas may use boolean subschemas: `true` means any value.
    if not isinstance(prop, dict):
        return "unknown"
    if "const" in prop:
        return json.dumps(prop["const"])
    if "enum" in prop:
        return " | ".join(json.dumps(v) for v in prop["enum"])
    for key, separator in (("anyOf", " | "), ("oneOf", " | "), ("allOf", " & ")):
        if key in prop:
            parts = [_json_schema_to_ts(part) for part in prop[key]]
            return separator.join(dict.fromkeys(parts))
    t = prop.get("type")
    if t in _SCALAR_TYPES:
        return _SCALAR_TYPES[t]
    if t == "array":
        return _render_array(prop.get("items"))
    if t == "object":
        return _render_object(prop)
    return "unknown"


def _render_array(items: Any) -> str:
    if not isinstance(items, dict):
        return "unknown[]"
    inner = _json_schema_to_ts(items)
    is_union = any(key in items for key in ("anyOf", "oneOf", "allOf", "enum"))
    return f"({inner})[]" if is_union else f"{inner}[]"


def _render_object(prop: dict[str, Any]) -> str:
    sub_props = prop.get("properties")
    if isinstance(sub_props, dict) and sub_props:
        required = set(prop.get("required", []))
        fields = [
            f"{k}{'' if k in required else '?'}: {_json_schema_to_ts(v)}"
            for k, v in sub_props.items()
        ]
        return "{ " + "; ".join(fields) + " }"
    values = prop.get("additionalProperties")
    if isinstance(values, dict) and values:
        return f"Record<string, {_json_schema_to_ts(values)}>"
    return "Record<string, unknown>"
