"""A request-only transcript backed by checkpointed message references."""

import json
import shlex
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Annotated, Any, NotRequired, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage, ToolMessage
from langchain_openai.chat_models.base import _construct_responses_api_input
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

    materialized: Annotated[NotRequired[dict], PrivateStateAttr]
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
    """Use ChatOpenAI's stateless Responses serialization for editable items."""
    return _construct_responses_api_input(
        [m for m in messages if isinstance(m, (AIMessage, ToolMessage))], store=False
    )


def anthropic_items(messages: Sequence[AnyMessage]) -> list[dict]:
    """Expose tool exchanges without putting signed thinking blocks in the sandbox."""
    rows: list[dict] = []
    for message in messages:
        if isinstance(message, AIMessage):
            rows.extend(
                dict(
                    type="tool_use",
                    id=call["id"],
                    name=call["name"],
                    input=call["args"],
                )
                for call in message.tool_calls
            )
        elif isinstance(message, ToolMessage):
            rows.append(
                dict(
                    type="tool_result",
                    tool_use_id=message.tool_call_id,
                    content=message.content,
                )
            )
    return rows


def revision(
    raw: bytes,
    messages: Sequence[AnyMessage],
    refs: list[dict],
    *,
    anthropic: bool = False,
) -> list[dict] | None:
    """Match whole assistant item groups and allow output edits without injecting calls."""
    render = anthropic_items if anthropic else transcript
    result_type, call_key, text_key = (
        ("tool_result", "tool_use_id", "content")
        if anthropic
        else ("function_call_output", "call_id", "output")
    )
    if len(raw) > LIMIT:
        return None
    try:
        rows = json.loads(raw)
        if not isinstance(rows, list) or rows == render(messages):
            return None
        by_id = {m.id: m for m in messages if isinstance(m, (AIMessage, ToolMessage))}
        outputs = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
        assistants = [(m, render([m])) for m in messages if isinstance(m, AIMessage)]
        changed = {}
        pending = set()
        i = 0
        while i < len(rows):
            row = rows[i]
            if not isinstance(row, dict):
                return None
            if row.get("type") == result_type:
                tool = outputs[row[call_key]]
                text = row[text_key]
                if (
                    not isinstance(text, str)
                    or tool.id in changed
                    or row != {**render([tool])[0], text_key: text}
                ):
                    return None
                text.encode()
                pending.remove(tool.tool_call_id)
                changed[tool.id] = text
                i += 1
            else:
                if pending:
                    return None
                match = next(
                    (
                        (m, items)
                        for m, items in assistants
                        if items
                        and m.id not in changed
                        and rows[i : i + len(items)] == items
                    ),
                    None,
                )
                if match is None:
                    candidates = [
                        m
                        for m, items in assistants
                        if m.id not in changed
                        and isinstance(m.content, str)
                        and not m.tool_calls
                        and len(items) == 1
                        and items[0].get("type") == "message"
                    ]
                    if len(candidates) != 1:
                        return None
                    original = candidates[0]
                    text = row["content"][0]["text"]
                    if (
                        not isinstance(text, str)
                        or len(text) > len(original.text)
                        or render([original.model_copy(update={"content": text})])
                        != [row]
                    ):
                        return None
                    text.encode()
                    changed[original.id] = text
                    i += 1
                    continue
                assistant, items = match
                pending = {call["id"] for call in assistant.tool_calls}
                changed[assistant.id] = assistant.text
                i += len(items)
        if pending:
            return None
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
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
                if changed[item] == by_id[item].text
                else {"id": item, "content": changed[item]}
            )
        group.clear()
        if key is not None:
            kept.append(ref)
    return kept


class EditableContext(AgentMiddleware[Any]):
    """Reconcile once after parallel tools and project only at inference time."""

    state_schema = ContextState

    def __init__(
        self, backend: LangSmithSandbox, session_dir: str, *, anthropic: bool = False
    ) -> None:
        self.anthropic = anthropic
        directory = PurePosixPath(session_dir)
        if not directory.is_absolute() or ".." in directory.parts:
            raise ValueError(
                "Session directory must be an absolute sandbox path without .."
            )
        self.digest: bytes | None = None
        self.visible_refs: list[dict] = []
        self.backend = backend
        self.path = str(directory / "context.json")
        result = backend.execute(
            f"mkdir -p -- {shlex.quote(str(directory))}", timeout=5
        )
        if result.exit_code != 0:
            raise RuntimeError(
                f"Cannot create {directory}; set FREEHAND_SESSION to a writable sandbox directory"
            )

    def after_model(self, state: ContextState, runtime: Runtime) -> dict[str, Any]:
        """Checkpoint the last sandbox projection before tools can edit it."""
        return {
            "materialized": {
                "digest": self.digest.hex() if self.digest else None,
                "ids": [ref["id"] for ref in self.visible_refs],
            }
        }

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
            path = shlex.quote(self.path)
            result = self.backend.execute(
                f"test -f {path} && head -c {LIMIT + 1} {path}", timeout=5
            )
            appended = write["append"]
            if result.exit_code != 0 or result.truncated:
                appended[-1]["notice"] = (
                    "Could not read context.json. Previous context preserved."
                )
            else:
                raw = result.output.encode()
                snapshot = state.get("materialized", {})
                digest = snapshot.get("digest")
                if not digest or sha256(raw).hexdigest() == digest:
                    return {"working_context": write}
                ids = set(snapshot["ids"])
                refs = [ref for ref in context["refs"] if ref["id"] in ids]
                replacement = revision(
                    raw, project(messages[:start], refs), refs, anthropic=self.anthropic
                )
                if replacement is not None:
                    write["replace"] = replacement
                    appended[-1]["notice"] = "Loaded your edited context.json."
                else:
                    appended[-1]["notice"] = (
                        "Context edit not applied. Previous context preserved."
                    )
        return {"working_context": write}

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        state = cast(ContextState, request.state)
        self.digest = None
        canonical = {m.id for m in state["messages"]}
        split = next(
            (
                i
                for i, m in enumerate(request.messages)
                if m.id is not None and m.id in canonical
            ),
            len(request.messages),
        )
        prefix, tail = request.messages[:split], request.messages[split:]
        ids = {m.id for m in tail}
        if None in ids or not ids <= canonical:
            raise ValueError("Cannot reconcile the effective message history")
        self.visible_refs = [
            ref for ref in state["working_context"]["refs"] if ref["id"] in ids
        ]
        visible = project(tail, self.visible_refs)
        messages = list(prefix)
        for message, ref in zip(visible, self.visible_refs, strict=True):
            messages.append(message)
            if notice := ref.get("notice"):
                messages.append(
                    SystemMessage(
                        content=f"[harness] {notice}",
                        additional_kwargs={"__openai_role__": "developer"},
                    )
                )
        raw = json.dumps(
            anthropic_items(visible) if self.anthropic else transcript(visible),
            ensure_ascii=False,
        ).encode()
        if self.backend.upload_files([(self.path, raw)])[0].error:
            raise RuntimeError("Cannot materialize working context")
        self.digest = sha256(raw).digest()
        return handler(request.override(messages=messages))
