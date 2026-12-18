"""Replay Harbor ATIF trajectories as LangSmith runs.

Each model call becomes an `llm` run carrying that call's `usage_metadata`, and each tool
call becomes a `tool` run. Claude Code subagent calls are grouped under a `subagent` chain
run with their own message history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import NAMESPACE_URL, uuid5

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ROLES = {"system": "system", "user": "user", "agent": "assistant"}
MAIN = ""
MAX_BATCH_BYTES = 10_000_000


def stable_id(*parts: str) -> str:
    """Reproduce harbor-langsmith's deterministic run ids."""
    return str(uuid5(NAMESPACE_URL, "harbor-langsmith:" + ":".join(parts)))


def parse_ts(value: str) -> datetime:
    """Parse an ATIF or session-log timestamp as UTC."""
    return datetime.fromisoformat(value).astimezone(UTC)


def utc(value: datetime) -> datetime:
    """Treat naive datetimes as UTC, matching harbor-langsmith."""
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def format_ts(value: datetime) -> str:
    """Format a time the way LangSmith run payloads expect."""
    return utc(value).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def dotted_segment(start: datetime, run_id: str) -> str:
    """Build one LangSmith dotted-order segment: `<UTC %Y%m%dT%H%M%S%fZ><run_id>`."""
    return utc(start).strftime("%Y%m%dT%H%M%S%fZ") + run_id


@dataclass(frozen=True)
class Parent:
    """The run that replayed runs nest under."""

    id: str
    trace_id: str
    session_id: str
    dotted_order: str
    start_time: datetime

    def child(self, run_id: str, start: datetime) -> Parent:
        """Return the handle for a run nested directly under this one."""
        order = f"{self.dotted_order}.{dotted_segment(start, run_id)}"
        return Parent(run_id, self.trace_id, self.session_id, order, start)


@dataclass
class TrialLogs:
    """A trial's trajectory plus details recovered from the CLI session logs."""

    model: str
    trajectory: dict[str, Any]
    tool_ends: dict[str, datetime] = field(default_factory=dict)
    system_prompt: str | None = None


def load_trial_logs(trial_dir: Path, model: str) -> TrialLogs | None:
    """Read a trial's trajectory plus the CLI session logs that fill in what ATIF omits."""
    path = trial_dir / "agent" / "trajectory.json"
    if not path.is_file():
        return None
    events = list(session_events(trial_dir))
    return TrialLogs(
        model=model,
        trajectory=json.loads(path.read_text()),
        tool_ends=tool_ends(events),
        system_prompt=pi_system_prompt(events),
    )


def session_events(trial_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield events from the CLI's raw session logs (Codex, Pi, Claude Code)."""
    for session in sorted((trial_dir / "agent").rglob("sessions/**/*.jsonl")):
        for line in session.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                yield event


def tool_ends(events: list[dict[str, Any]]) -> dict[str, datetime]:
    """Map tool call ids to when their result was recorded, which ATIF omits."""
    return {
        call_id: parse_ts(event["timestamp"])
        for event in events
        if event.get("timestamp")
        for call_id in result_call_ids(event)
    }


def result_call_ids(event: dict[str, Any]) -> list[str]:
    """Return the tool call ids a Codex, Pi, or Claude Code session event reports results for."""
    payload = event.get("payload") or {}
    if str(payload.get("type", "")).endswith("_output") and payload.get("call_id"):
        return [payload["call_id"]]
    message = event.get("message") or {}
    if message.get("role") == "toolResult" and message.get("toolCallId"):
        return [message["toolCallId"]]
    content = message.get("content") if event.get("type") == "user" else None
    if not isinstance(content, list):
        return []
    return [
        part["tool_use_id"]
        for part in content
        if isinstance(part, dict) and part.get("type") == "tool_result" and part.get("tool_use_id")
    ]


def pi_system_prompt(events: list[dict[str, Any]]) -> str | None:
    """Pi's ATIF drops its system prompt; rebuild it from the session's sections."""
    for event in events:
        message = event.get("message") or {}
        if message.get("role") == "system" and isinstance(message.get("sections"), dict):
            return "\n\n".join(map(str, message["sections"].values()))
    return None


def subagent_prompts(steps: list[dict[str, Any]]) -> dict[str, str]:
    """Map Claude Code subagent ids to the prompt their launching tool call passed."""
    arguments = {
        call["tool_call_id"]: call.get("arguments") or {}
        for step in steps
        for call in step.get("tool_calls") or []
    }
    prompts: dict[str, str] = {}
    for step in steps:
        for result in (step.get("observation") or {}).get("results") or []:
            metadata = ((result.get("extra") or {}).get("tool_result_metadata") or {}).get(
                "tool_use_result"
            )
            if isinstance(metadata, dict) and metadata.get("agentId"):
                launch = arguments.get(result.get("source_call_id"), {})
                prompts[metadata["agentId"]] = str(launch.get("prompt", ""))
    return prompts


def text(content: object) -> str:
    """Flatten ATIF content (string or list of content parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return json.dumps(content)


def assistant_message(step: dict[str, Any]) -> dict[str, Any]:
    """Render an agent step as an OpenAI-style assistant message."""
    content: str | list[dict[str, str]] = text(step.get("message"))
    if step.get("reasoning_content"):
        content = [{"type": "reasoning", "reasoning": step["reasoning_content"]}] + (
            [{"type": "text", "text": content}] if content else []
        )
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if step.get("tool_calls"):
        message["tool_calls"] = [
            {
                "id": call["tool_call_id"],
                "type": "function",
                "function": {
                    "name": call["function_name"],
                    "arguments": json.dumps(call.get("arguments") or {}),
                },
            }
            for call in step["tool_calls"]
        ]
    return message


def tool_messages(step: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map a step's tool call ids to the tool messages holding their results."""
    results = (step.get("observation") or {}).get("results") or []
    return {
        r.get("source_call_id"): {
            "role": "tool",
            "tool_call_id": r.get("source_call_id"),
            "content": text(r.get("content")),
        }
        for r in results
    }


def usage_metadata(metrics: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert one ATIF step's metrics; `prompt_tokens` already includes cached input."""
    if not metrics:
        return None
    prompt = metrics.get("prompt_tokens") or 0
    completion = metrics.get("completion_tokens") or 0
    extra = metrics.get("extra") or {}
    details = {
        "cache_read": metrics.get("cached_tokens") or 0,
        "cache_creation": extra.get("cache_write_input_tokens")
        or extra.get("cache_write_tokens")
        or extra.get("cache_creation_input_tokens")
        or 0,
        **(extra.get("cache_creation") or {}),
    }
    reasoning = (
        extra.get("reasoning_output_tokens")
        or extra.get("reasoning_tokens")
        or (extra.get("output_tokens_details") or {}).get("thinking_tokens")
        or 0
    )
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "total_tokens": prompt + completion,
        "input_token_details": {k: v for k, v in details.items() if v},
        "output_token_details": {"reasoning": reasoning},
    }


def model_metadata(model: str) -> dict[str, str]:
    """Split `<provider>/<model>` the way harbor-langsmith does, so LangSmith can price calls."""
    provider, _, bare = model.partition("/") if "/" in model else ("", "", model)
    metadata = {"ls_model_name": bare, "ls_model_type": "chat"}
    if provider:
        metadata["ls_provider"] = provider
    return metadata


def run_payload(
    parent: Parent,
    run_id: str,
    name: str,
    run_type: str,
    span: tuple[datetime, datetime],
    io: tuple[dict[str, Any], dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Build a `/runs/batch` post payload nested under `parent`."""
    start, end = span
    return {
        "id": run_id,
        "name": name,
        "run_type": run_type,
        "inputs": io[0],
        "outputs": io[1],
        "start_time": format_ts(start),
        "end_time": format_ts(max(start, end)),
        "parent_run_id": parent.id,
        "trace_id": parent.trace_id,
        "session_id": parent.session_id,
        "dotted_order": parent.child(run_id, start).dotted_order,
        "extra": {"metadata": metadata},
        "tags": ["harbor", "atif"],
    }


def build_runs(logs: TrialLogs, parent: Parent) -> list[dict[str, Any]]:
    """Replay `logs` as run payloads nested under `parent` (the trial's agent-start run)."""
    return _Replay(logs, parent).build()


def batches(
    runs: list[dict[str, Any]], limit: int = MAX_BATCH_BYTES
) -> Iterator[list[dict[str, Any]]]:
    """Split run payloads into request-sized batches, keeping their order."""
    batch: list[dict[str, Any]] = []
    size = 0
    for run in runs:
        n = len(json.dumps(run))
        if batch and size + n > limit:
            yield batch
            batch, size = [], 0
        batch.append(run)
        size += n
    if batch:
        yield batch


class _Replay:
    """Walks the trajectory once, keeping a history and clock per agent (main or subagent)."""

    def __init__(self, logs: TrialLogs, parent: Parent) -> None:
        self.logs = logs
        self.steps: list[dict[str, Any]] = logs.trajectory.get("steps") or []
        self.tools = (logs.trajectory.get("agent") or {}).get("tool_definitions")
        self.metadata = model_metadata(logs.model)
        self.prompts = subagent_prompts(self.steps)
        self.parents = {MAIN: parent}
        self.histories: dict[str, list[dict[str, Any]]] = {MAIN: []}
        if logs.system_prompt and not any(s.get("source") == "system" for s in self.steps):
            self.histories[MAIN].append({"role": "system", "content": logs.system_prompt})
        self.cursors = {MAIN: utc(parent.start_time)}
        self.latest = utc(parent.start_time)
        self.runs: dict[str, list[dict[str, Any]]] = {MAIN: []}

    def build(self) -> list[dict[str, Any]]:
        for step in self.steps:
            self.step(step)
        out = self.runs[MAIN]
        for key, runs in self.runs.items():
            if key != MAIN and runs:
                out += [self.subagent_run(key, runs), *runs]
        return out

    def step(self, step: dict[str, Any]) -> None:
        extra = step.get("extra") or {}
        key = str(extra.get("agent_id") or "") if extra.get("is_sidechain") else MAIN
        self.enter(key)
        end = parse_ts(step["timestamp"])
        if step.get("source") == "agent":
            end = self.model_call(key, step, end)
        else:
            self.histories[key].append(
                {"role": ROLES[step["source"]], "content": text(step.get("message"))}
            )
        self.cursors[key] = max(self.cursors[key], end)
        self.latest = max(self.latest, self.cursors[key])

    def enter(self, key: str) -> None:
        if key in self.parents:
            return
        main = self.parents[MAIN]
        self.parents[key] = main.child(stable_id(main.id, "atif", "subagent", key), self.latest)
        prompt = self.prompts.get(key)
        self.histories[key] = [{"role": "user", "content": prompt}] if prompt else []
        self.cursors[key] = self.latest
        self.runs[key] = []

    def model_call(self, key: str, step: dict[str, Any], end: datetime) -> datetime:
        """Record one model call and its tool calls; return when the last tool finished."""
        parent, history = self.parents[key], self.histories[key]
        llm_id = stable_id(self.parents[MAIN].id, "atif", str(step["step_id"]))
        metadata: dict[str, Any] = {**self.metadata, "atif_step_id": step["step_id"]}
        if model := step.get("model_name"):
            metadata |= model_metadata(model)
        if usage := usage_metadata(step.get("metrics")):
            metadata["usage_metadata"] = usage
        if (cost := (step.get("metrics") or {}).get("cost_usd")) is not None:
            metadata["atif_cost_usd"] = cost
        inputs: dict[str, Any] = {"messages": list(history)}
        if self.tools:
            inputs["tools"] = self.tools
        reply = assistant_message(step)
        name = step.get("model_name") or self.logs.model
        span = (self.cursors[key], end)
        self.runs[key].append(
            run_payload(
                parent,
                llm_id,
                name,
                "llm",
                span,
                (inputs, {"choices": [{"message": reply}]}),
                metadata,
            )
        )
        history.append(reply)
        observations = tool_messages(step)
        last = end
        for call in step.get("tool_calls") or []:
            last = max(last, self.tool_call(key, llm_id, call, end, observations))
        history.extend(observations.values())
        return last

    def tool_call(
        self,
        key: str,
        llm_id: str,
        call: dict[str, Any],
        start: datetime,
        observations: dict[str, dict[str, Any]],
    ) -> datetime:
        call_id = call["tool_call_id"]
        end = self.logs.tool_ends.get(call_id, start)
        output = {"output": observations.get(call_id, {}).get("content", "")}
        self.runs[key].append(
            run_payload(
                self.parents[key],
                stable_id(llm_id, "tool", call_id),
                call["function_name"],
                "tool",
                (start, end),
                (call.get("arguments") or {}, output),
                {"tool_call_id": call_id},
            )
        )
        return end

    def subagent_run(self, key: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
        parent = self.parents[key]
        main = self.parents[MAIN]
        end = max(parse_ts(r["end_time"]) for r in runs)
        inputs = {"agent_id": key, "prompt": self.prompts.get(key, "")}
        return run_payload(
            main,
            parent.id,
            "subagent",
            "chain",
            (parent.start_time, end),
            (inputs, {}),
            {"agent_id": key},
        )
