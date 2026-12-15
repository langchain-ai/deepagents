"""A request-only transcript backed by checkpointed message references."""

import json
import shlex
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Annotated, Any, NotRequired, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage
from langgraph.channels import DeltaChannel
from langgraph.runtime import Runtime

from deepagents import DeepAgentState
from deepagents.backends.langsmith import LangSmithSandbox

LIMIT = 4_194_304


def reduce_context(state: dict, writes: Sequence[dict]) -> dict:
    """Fold append or replacement writes in replay order without mutating snapshots."""
    for write in writes:
        previous = write.get("replace", state.get("refs", []))
        state = {"refs": previous + write["append"], "cursor": write["cursor"]}
    return state


class ContextState(DeepAgentState):
    """Keep context references out of graph inputs and outputs."""

    working_context: Annotated[
        NotRequired[dict],
        DeltaChannel(reduce_context, snapshot_frequency=50),
        PrivateStateAttr,
    ]


def project(messages: Sequence[AnyMessage], refs: list[dict]) -> list[AnyMessage]:
    """Resolve references against canonical messages without rewriting them."""
    originals = {m.id: m for m in messages}
    return [
        originals[r["id"]].model_copy(update={"content": r["content"]})
        if "content" in r
        else originals[r["id"]]
        for r in refs
    ]


def transcript(messages: Sequence[AnyMessage]) -> list[dict]:
    """Expose only assistant and tool history, without runtime metadata."""
    rows = []
    for m in messages:
        if isinstance(m, AIMessage):
            rows.append(
                {
                    "id": m.id,
                    "role": "assistant",
                    "content": m.text,
                    "tool_calls": m.tool_calls,
                }
            )
        elif isinstance(m, ToolMessage):
            rows.append(
                {
                    "id": m.id,
                    "role": "tool",
                    "content": m.text,
                    "tool_call_id": m.tool_call_id,
                }
            )
    return rows


def revision(
    raw: bytes, messages: Sequence[AnyMessage], refs: list[dict]
) -> list[dict] | None:
    """Allow text edits and pruning of complete exchanges, never injected roles or calls."""
    if len(raw) > LIMIT:
        return None
    try:
        rows = json.loads(raw)
        if not isinstance(rows, list):
            return None
        original = transcript(messages)
        if rows == original:
            return None
        by_id = {row["id"]: row for row in original}
        changed = {}
        pending = set()
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("content"), str):
                return None
            row["content"].encode()
            key = row["id"]
            old = by_id[key]
            if key in changed or row != {**old, "content": row["content"]}:
                return None
            if row["role"] == "assistant":
                if pending:
                    return None
                pending = {call["id"] for call in row["tool_calls"]}
            else:
                pending.remove(row["tool_call_id"])
            changed[key] = row["content"]
        if pending:
            return None
    except (KeyError, TypeError, ValueError, RecursionError):
        return None
    refs_by_id = {ref["id"]: ref for ref in refs}
    kept = []
    remaining = iter(changed)
    group = set()
    for ref in [*refs, {"id": None}]:
        key = ref["id"]
        if key in by_id:
            if key in changed:
                group.add(key)
            continue
        for _ in range(len(group)):
            item = next(remaining)
            if item not in group:
                return None
            kept.append(
                refs_by_id[item]
                if changed[item] == by_id[item]["content"]
                else {"id": item, "content": changed[item]}
            )
        group.clear()
        if key is not None:
            kept.append(ref)
    return kept


class EditableContext(AgentMiddleware[Any]):
    """Reconcile once after parallel tools and project only at inference time."""

    state_schema = ContextState

    def __init__(self, backend: LangSmithSandbox, session_dir: str) -> None:
        directory = PurePosixPath(session_dir)
        if not directory.is_absolute() or ".." in directory.parts:
            raise ValueError(
                "Session directory must be an absolute sandbox path without .."
            )
        self.digest: bytes | None = None
        self.backend = backend
        self.path = str(directory / "context.json")
        result = backend.execute(
            f"mkdir -p -- {shlex.quote(str(directory))}", timeout=5
        )
        if result.exit_code != 0:
            raise RuntimeError(
                f"Cannot create {directory}; set FREEHAND_SESSION to a writable sandbox directory"
            )

    def before_model(
        self, state: ContextState, runtime: Runtime
    ) -> dict[str, Any] | None:
        messages = state["messages"]
        context = state.get("working_context", {})
        cursor = context.get("cursor")
        start = (
            next((i + 1 for i, m in enumerate(messages) if m.id == cursor), 0)
            if cursor
            else 0
        )
        if start and not {r["id"] for r in context["refs"]} <= {
            m.id for m in messages[:start]
        }:
            start = 0
        if start == len(messages):
            return None
        write = {
            "cursor": messages[-1].id,
            "append": [{"id": m.id} for m in messages[start:]],
        }
        if not start:
            write["replace"] = []
        elif isinstance(messages[-1], ToolMessage):
            refs = context["refs"]
            path = shlex.quote(self.path)
            result = self.backend.execute(
                f"test -f {path} && head -c {LIMIT + 1} {path}", timeout=5
            )
            if result.exit_code == 0 and not result.truncated:
                raw = result.output.encode()
                if self.digest is None or sha256(raw).digest() == self.digest:
                    return {"working_context": write}
                replacement = revision(raw, project(messages, refs), refs)
                if replacement is not None:
                    write["replace"] = replacement
        return {"working_context": write}

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        state = cast(ContextState, request.state)
        self.digest = None
        if state.get("_summarization_event") or request.messages != state["messages"]:
            return handler(request)
        messages = project(request.messages, state["working_context"]["refs"])
        raw = json.dumps(transcript(messages), ensure_ascii=False).encode()
        if self.backend.upload_files([(self.path, raw)])[0].error:
            raise RuntimeError("Cannot materialize working context")
        self.digest = sha256(raw).digest()
        return handler(request.override(messages=messages))
