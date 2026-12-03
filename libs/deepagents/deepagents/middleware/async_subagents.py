"""Middleware for async subagents running on remote Agent Protocol servers.

Async subagents use the LangGraph SDK to launch background runs on remote
[Agent Protocol](https://github.com/langchain-ai/agent-protocol) servers.
Unlike synchronous subagents (which block until completion), async subagents
return a task ID immediately, allowing the main agent to monitor progress and
send updates while the subagent works.

Compatible with LangGraph Platform (managed) and self-hosted servers.
"""

import asyncio
import dataclasses
import html
import json
import logging
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, NotRequired, TypedDict, cast

import httpx
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
    TracePolicy,
    hook_config,
    omit_payload,
)
from langchain.tools import ToolRuntime
from langchain_core._api.beta_decorator import warn_beta
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    ContentBlock,
    HumanMessage,
    ToolMessage,
    add_notification_metadata,
    convert_to_messages,
    get_notification_metadata,
)
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from langgraph.runtime import Runtime
from langgraph.types import Command
from langgraph_sdk import get_client, get_sync_client
from langgraph_sdk.client import LangGraphClient, SyncLangGraphClient
from langgraph_sdk.errors import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
)
from langgraph_sdk.schema import Interrupt, Run, Thread
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, Field

from deepagents.middleware._blob_offload import _BLOB_PAYLOADS_KEY, _ahydrate_tool_messages, _hydrate_tool_messages
from deepagents.middleware._utils import append_to_system_message
from deepagents.middleware.filesystem import NUM_CHARS_PER_TOKEN
from deepagents.middleware.subagents import _fork_messages, _refusal_in, _refusal_notice
from deepagents.middleware.summarization import SUMMARIZATION_EVENT_KEY

logger = logging.getLogger(__name__)


class AsyncSubAgent(TypedDict):
    """Specification for an async subagent running on a remote [Agent Protocol](https://github.com/langchain-ai/agent-protocol) server.

    Async subagents connect to any Agent Protocol-compliant server via the
    LangGraph SDK. They run as background tasks that the main agent can
    monitor and update.

    Compatible with LangGraph Platform / LangSmith Deployment (managed) and
    self-hosted servers.

    Authentication for LangGraph Platform / LangSmith Deployment is handled
    automatically by the SDK via environment variables (`LANGGRAPH_API_KEY`,
    `LANGSMITH_API_KEY`, or `LANGCHAIN_API_KEY`). For self-hosted servers,
    pass custom auth via `headers`.

    !!! note "Async invocation required for local ASGI transport"

        Omitting `url` uses in-process ASGI transport for a local server. This
        transport is available only through an async parent-agent entrypoint,
        such as `ainvoke`. The synchronous `invoke` path requires a URL for a
        reachable Agent Protocol server.

    !!! warning "Beta"

        When tracing is on, launches and updates of subagents on this deployment
        (no `url`) send the parent's LangSmith trace headers, so a receiver can
        nest the subagent's run under the parent's trace. This may change.

        Each task's thread is created with
        `metadata={"subagent_name": ..., "parent_thread_id": ...}`, so apps can
        find a parent's subagent threads with `threads.search`, and a subagent's
        graph factory can read them from its run's `config["metadata"]`.
        `subagent_name` is this spec's `name`. This may change.

        Launches and updates on this deployment run with the parent's current run
        context, not the child's prior context. Queued updates capture that context
        when sent, not when they start. A remote subagent (`url`) receives no context.
    """

    name: str
    """Unique identifier for the async subagent."""

    description: str
    """What this subagent does.

    The main agent uses this to decide when to delegate.
    """

    graph_id: str
    """The graph name or assistant ID on the remote server."""

    url: NotRequired[str]
    """URL of the [Agent Protocol](https://github.com/langchain-ai/agent-protocol) server.

    Defaults to the LangGraph SDK's default endpoint. Omit to use ASGI
    transport for local servers.
    """

    headers: NotRequired[dict[str, str]]
    """Additional headers to include in requests to the remote server."""

    webhook: NotRequired[str]
    """URL the Agent Server calls whenever a run of this subagent finishes."""

    update_strategy: NotRequired[Literal["interrupt", "enqueue"]]
    """How `update_async_task` sends a follow-up while a run is active. Defaults to `'interrupt'`.

    - `interrupt`: stop the current run and start the follow-up.
    - `enqueue`: queue the follow-up behind the current run. The task is `pending`
        until the follow-up starts. If the current run stops to ask its user for
        approval or input, the follow-up still starts, and that request is dropped.

    !!! warning "Beta"

        `update_strategy` may change along with how queued follow-ups are tracked.
    """

    notify_parent: NotRequired[bool]
    """Whether this subagent may wake this agent when it finishes while this agent is idle. Defaults to `True`.

    Set it to `False` when the application delivers results itself, for example
    through `webhook`. This agent still sees the subagent's updates while it runs.

    !!! warning "Beta"

        `notify_parent` may change along with how subagents wake their parent.
    """

    mode: NotRequired[Literal["isolated", "fork"]]
    """When using `mode="fork"`, configure the remote agent to match the parent's model,
    system prompt, tools, and prompt-processing middleware if you want prompt-cache
    reuse. Fork mode copies conversation history; it does not synchronize those
    settings. Matching configuration is necessary but not sufficient: the rendered
    prefix must match, and cache hits depend on the provider.

    - `isolated` (default): send only the delegated task description.
    - `fork`: send a snapshot of the parent's conversation at launch, followed
        by the task description, for background work.

    Different configurations are supported for context sharing, but you should
    not expect parent-to-child cache reuse with them.

    !!! warning "Experimental"

        `mode="fork"` is experimental and may change in a future release.
    """


_WAITING = "waiting"
"""Task status for a subagent waiting for a human: its run finished but its thread is interrupted."""

_LOST = "lost"
"""Task status for a run this agent can no longer follow: it no longer exists on the server, or the server stayed unreachable."""

_MAX_CONSECUTIVE_FAILURES = 3
"""Consecutive unreachable checks before a task is marked `lost`.

A single blip, such as a deploy or a brief network partition, shouldn't discard
live work. But every pull can wait up to `_PULL_TIMEOUT_SECONDS`, so a dead
server must stop costing the parent a timeout before every model call. Three
allows two retries without letting one outage stall the parent indefinitely.
"""

_UpdateStrategy = Literal["interrupt", "enqueue"]
"""How a follow-up runs while the subagent is busy, as `AsyncSubAgent.update_strategy`."""

_THREAD_TO_TASK_STATUS = {"interrupted": _WAITING, "busy": "running", "error": "error"}
"""Task status implied by the thread when the tracked run finished but the thread moved on."""

_TERMINAL_STATUSES = frozenset({"cancelled", "success", "error", "timeout", "interrupted", _LOST})
"""Task statuses that will never change, so live-status fetches can be skipped.

`interrupted` is a run cancelled or replaced on the server, which tasks now report
as `cancelled`; older state may still hold it. `lost` means the run disappeared or
its server stayed unreachable, so no check can recover it. A subagent paused by
`interrupt()` is `waiting`, which isn't terminal.
"""


class AsyncTask(TypedDict):
    """A tracked async subagent task persisted in agent state."""

    task_id: str
    """Unique identifier for the task (same as `thread_id`)."""

    agent_name: str
    """Name of the async subagent type that is running."""

    thread_id: str
    """Thread ID on the remote server."""

    run_id: str
    """Run ID of the newest run this task knows of on its thread. A queued follow-up's run may not have started yet."""

    superseded_run_ids: NotRequired[list[str]]
    """Earlier runs of this task, oldest first, from before a queued follow-up.

    Their notifications don't complete the task, and cancelling the task also
    cancels any that are still active. Set only with `update_strategy='enqueue'`.
    """

    status: str
    """Current task status (e.g., `'pending'`, `'running'`, `'waiting'`, `'success'`, `'error'`, `'cancelled'`, `'lost'`).

    `'pending'` means the latest run hasn't started yet. After a queued follow-up,
    an earlier run may still be working. `'lost'` means its run no longer exists on
    the server (404), or the server stayed unreachable for `_MAX_CONSECUTIVE_FAILURES`
    checks; the result can't be recovered through this task.

    Typed as `str` rather than a `Literal` because the LangGraph SDK's
    `Run.status` is `str` — using a `Literal` here would require `cast` at every
    SDK boundary.

    !!! warning "Beta"

        `'waiting'` means the subagent paused for its user (an approval or a
        question), who answers it on the subagent's own thread. This may change.
    """

    created_at: str
    """ISO-8601 timestamp (UTC) when the task was created, with second precision.

    Format: `YYYY-MM-DDTHH:MM:SSZ` (e.g., `2024-01-15T10:30:00Z`).
    """

    last_checked_at: str
    """ISO-8601 timestamp (UTC) when the task status was last checked via SDK.

    Format: `YYYY-MM-DDTHH:MM:SSZ` (e.g., `2024-01-15T10:30:00Z`).
    """

    last_updated_at: str
    """ISO-8601 timestamp (UTC) when the task status changes or when a follow-up message is sent via the update tool.

    Format: `YYYY-MM-DDTHH:MM:SSZ` (e.g., `2024-01-15T10:30:00Z`).
    """

    consecutive_failures: NotRequired[int]
    """Consecutive status checks that failed because the server was unreachable.

    Connection failures, timeouts, and 5xx responses count. A successful check
    clears it; at `_MAX_CONSECUTIVE_FAILURES` the task becomes `lost`.
    """

    last_failure_kind: NotRequired[str]
    """The most recent classified failure: `'not_found'`, `'authentication'`, or `'unreachable'`.

    Kept in state so the middleware tells the model once about a configuration
    problem instead of repeating the same notice on every pull.
    """


def _tasks_reducer(
    existing: dict[str, AsyncTask] | None,
    update: dict[str, AsyncTask],
) -> dict[str, AsyncTask]:
    """Merge task updates into the existing tasks dict."""
    merged = dict(existing or {})
    merged.update(update)
    return merged


class AsyncSubAgentState(AgentState):
    """State extension for async subagent task tracking."""

    async_tasks: Annotated[NotRequired[dict[str, AsyncTask]], _tasks_reducer]


class StartAsyncTaskSchema(BaseModel):
    """Input schema for the `start_async_task` tool."""

    description: str = Field(description="A detailed description of the task for the async subagent to perform.")
    subagent_type: str = Field(description="The type of async subagent to use. Must be one of the available types listed in the tool description.")


class CheckAsyncTaskSchema(BaseModel):
    """Input schema for the `check_async_task` tool."""

    task_id: str = Field(description="The exact task_id string returned by start_async_task. Pass it verbatim.")


class UpdateAsyncTaskSchema(BaseModel):
    """Input schema for the `update_async_task` tool."""

    task_id: str = Field(description="The exact task_id string returned by start_async_task. Pass it verbatim.")
    message: str = Field(description="Follow-up instructions or context to send to the subagent.")


class CancelAsyncTaskSchema(BaseModel):
    """Input schema for the `cancel_async_task` tool."""

    task_id: str = Field(description="The exact task_id string returned by start_async_task. Pass it verbatim.")


class ListAsyncTasksSchema(BaseModel):
    """Input schema for the `list_async_tasks` tool."""

    status_filter: Literal["running", "pending", "waiting", "success", "error", "cancelled", "lost", "all"] | None = Field(
        default=None,
        description=(
            "Filter tasks by status. One of: 'running', 'pending', 'waiting', 'success', 'error', 'cancelled', 'lost', 'all'. Defaults to 'all'."
        ),
    )


ASYNC_TASK_TOOL_DESCRIPTION = """Start an async subagent on a remote server. The subagent runs in the background and returns a task ID immediately.

Available async agent types:
{available_agents}

## Usage notes:
1. This tool launches a background task and returns immediately with a task ID for internal coordination. Briefly describe the delegated work and whether you are continuing other work or waiting for results. Omit task IDs from user-facing replies unless explicitly requested or necessary for actionable troubleshooting. Do NOT immediately check status.
2. You'll usually be told when a task finishes, fails or needs input, so don't check just to see if it's done; use `check_async_task` when the user asks or a notification says to.
3. Use `update_async_task` to send new instructions to a running task.
4. Multiple async subagents can run concurrently — launch several and let them run in the background.
5. The subagent runs on a remote server, so it has its own tools and capabilities.
6. A task with status `waiting` is waiting for a human (an approval or an answer). The user answers it directly; you can't answer or approve it for them. Keep working, and tell the user it's waiting if they ask."""  # noqa: E501


def _resolve_headers(spec: AsyncSubAgent) -> dict[str, str]:
    """Build headers for a remote Agent Protocol server.

    Adds `x-auth-scheme: langsmith` by default unless already provided.
    For self-hosted servers that don't require this header, it is typically
    ignored. Override via the `headers` field on the `AsyncSubAgent` config.
    """
    headers: dict[str, str] = dict(spec.get("headers") or {})
    if "x-auth-scheme" not in headers:
        headers["x-auth-scheme"] = "langsmith"
    return headers


_NEST_UNDER_PARENT = "ls_nest_under_parent"
"""Baggage metadata key (JSON `true`) marking trace headers as a parent to nest under.

Receivers that adopt the trace check for it (Managed Deep Agents does), so keep the name stable.
"""


def _trace_headers(spec: AsyncSubAgent) -> dict[str, str]:
    """Build LangSmith headers pointing at the current span, or `{}` when tracing is off.

    Only sent to subagents on this deployment (no `url`), so the parent's trace
    details don't reach another server. The baggage carries the project and the
    `_NEST_UNDER_PARENT` flag, not the caller's run metadata (such as its
    `thread_id`), so a receiver can't copy that onto the subagent's runs. Any
    `baggage` in the spec's headers is kept, since other tools use it too.
    """
    run_tree = get_current_run_tree()
    if spec.get("url") or run_tree is None or not run_tree.trace_id:
        return {}
    baggage = [value for key, value in (spec.get("headers") or {}).items() if key.lower() == "baggage" and value]
    baggage.append(f"langsmith-metadata={urllib.parse.quote(json.dumps({_NEST_UNDER_PARENT: True}))}")
    if run_tree.session_name:
        baggage.append(f"langsmith-project={urllib.parse.quote(run_tree.session_name)}")
    return {"langsmith-trace": run_tree.dotted_order, "baggage": ",".join(baggage)}


_PARENT_KEY = "deepagents_parent"
"""`configurable` key carrying the launching agent's `_ParentReference` to an async subagent's run.

Apps read it directly (Managed Deep Agents does), so keep the key and shape stable.
It's only there when deepagents starts the run without the parent's context (the
Agent Server takes `context` or `configurable`, not both). Apps that need the parent
in every run read it here, else from the run's `parent_thread_id` and
`parent_assistant_id` metadata, which the Agent Server copies from the task thread.
"""


class _ParentReference(TypedDict):
    """What an async subagent's run knows about the agent that launched it."""

    thread_id: NotRequired[str]
    """The parent's thread, where notifications for the parent go."""

    assistant_id: NotRequired[str]
    """The parent's assistant, which handles runs queued on its thread."""


def _parent_reference(config: RunnableConfig) -> _ParentReference:
    """Describe the running agent so the async subagent it launches can find it."""
    reference: _ParentReference = {}
    if thread_id := (config.get("configurable") or {}).get("thread_id"):
        reference["thread_id"] = str(thread_id)
    if assistant_id := (config.get("metadata") or {}).get("assistant_id") or (config.get("configurable") or {}).get("assistant_id"):
        reference["assistant_id"] = str(assistant_id)
    return reference


def _reference_for(spec: AsyncSubAgent, runtime: ToolRuntime) -> _ParentReference:
    """The parent reference sent to `spec`'s runs.

    A subagent on another server (`url`), or one with `notify_parent=False`, gets
    only the parent's thread, to know what started it: the parent's assistant is
    only for waking the parent, which it can't do from another deployment.
    """
    reference = _parent_reference(runtime.config)
    if spec.get("url") or spec.get("notify_parent") is False:
        reference.pop("assistant_id", None)
    return reference


def _thread_metadata(spec: AsyncSubAgent, runtime: ToolRuntime) -> dict[str, str]:
    """Metadata for a task's thread, so apps can find a parent's subagent threads with `threads.search`.

    It names the subagent as the parent knows it, so its notifications match the
    parent's tracked task. For subagents on this deployment, it also keeps the
    parent's assistant, so runs started elsewhere on the thread (such as the user
    answering the subagent) can still notify the parent.
    """
    reference = _reference_for(spec, runtime)
    metadata = {"subagent_name": spec["name"]}
    if "thread_id" in reference:
        metadata["parent_thread_id"] = reference["thread_id"]
    if "assistant_id" in reference:
        metadata["parent_assistant_id"] = reference["assistant_id"]
    return metadata


_STREAM_OPTIONS: dict[str, Any] = {
    "stream_mode": ["values", "updates", "messages-tuple", "custom"],
    "stream_subgraphs": True,
    "stream_resumable": True,
}
"""Streaming for the runs this middleware starts on this deployment.

An app that shows a subagent's thread, or the parent's thread after a
notification, joins runs it didn't start, and a join gets only what the run
streams. Like an app's own runs, these stream tokens and subgraphs, and keep
their events for a late join.
"""


def _run_options(spec: AsyncSubAgent, runtime: ToolRuntime) -> dict[str, Any]:
    """Keyword arguments for `runs.create` that link a run to this agent and set the subagent's webhook.

    A subagent on this deployment runs with this agent's context, like a sync subagent, and streams with `_STREAM_OPTIONS`.
    """
    options: dict[str, Any] = {"headers": _trace_headers(spec)}
    if not spec.get("url"):
        options.update(_STREAM_OPTIONS)
    if webhook := spec.get("webhook"):
        options["webhook"] = webhook
    context = None if spec.get("url") else _forwarded_context(runtime.context)
    if context is not None:
        options["context"] = context
    elif reference := _reference_for(spec, runtime):
        options["config"] = {"configurable": {_PARENT_KEY: reference}}
    return options


def _forwarded_context(context: object) -> dict[str, Any] | None:
    """A run context as JSON data for another run, without deepagents' parent reference."""
    if isinstance(context, BaseModel):
        context = context.model_dump(mode="json")
    elif dataclasses.is_dataclass(context) and not isinstance(context, type):
        context = dataclasses.asdict(context)
    if not isinstance(context, Mapping):
        return None
    # A run started without a context sees its `configurable` as one, parent reference included.
    return {str(key): value for key, value in context.items() if key != _PARENT_KEY} or None


def _launching_agent(config: RunnableConfig) -> _ParentReference | None:
    """The agent that launched this run's task, or `None` if no async subagent tool did.

    Read from the run's config, or else from its task thread's metadata, which
    the Agent Server copies into every run on the thread, including runs that
    deepagents didn't start (such as the user answering the subagent).
    """
    reference = (config.get("configurable") or {}).get(_PARENT_KEY)
    if isinstance(reference, dict):
        return cast("_ParentReference", reference)
    metadata = config.get("metadata") or {}
    if "parent_thread_id" not in metadata:
        return None
    fallback: _ParentReference = {"thread_id": str(metadata["parent_thread_id"])}
    if "parent_assistant_id" in metadata:
        fallback["assistant_id"] = str(metadata["parent_assistant_id"])
    return fallback


_NOTIFICATION_SOURCE = "async_subagent"
"""`lc_source` of a task notification; its `lc_data` is the `TaskEvent`."""

_NOTIFICATION_KEY = "deepagents_notification"
"""Deprecated `additional_kwargs` key carrying a notification's `TaskEvent`; still written, and read when a message has no `async_subagent` event."""

_NOTIFICATION_NOTE = (
    "An async subagent task you started has an update. This is not a message from the user: don't treat it as their answer to any question."
)

_MAX_RESULT_CHARS = NUM_CHARS_PER_TOKEN * 20_000
"""Results longer than this are cut in notifications, matching the limit for large tool results."""


class TaskEvent(TypedDict):
    """How an async subagent's task ended or paused, as reported to the agent that started it.

    A notification message carries it as notification metadata with source
    `"async_subagent"`; read it with `get_notification_metadata(message).get("data")`.

    `additional_kwargs["deepagents_notification"]` also carries it; that key is
    deprecated.

    !!! warning "Beta"

        This shape may change.
    """

    task_id: str
    """The task's ID (the subagent's thread)."""

    agent_name: str
    """The async subagent's name, as in the task's `AsyncTask.agent_name`."""

    status: Literal["success", "error", "timeout", "cancelled", "waiting", "lost"]
    """`waiting` means the subagent paused for input or approval; `cancelled`, that its run was cancelled on the server.

    `lost` means its run disappeared from the server or the server stayed unreachable.
    """

    run_id: NotRequired[str]
    """The subagent run that ended."""


class _TaskUpdate(TaskEvent, total=False):
    """A task event plus what the parent's model reads about it."""

    result: list[ContentBlock]
    """The subagent's final answer, as standard content blocks (text, images, ...), when it succeeded."""

    error: str
    """A short description of the failure; `check_async_task` has the details."""

    interrupts: list[dict[str, Any]]
    """What it asked (`id` and `value` per interrupt), when it's waiting."""


def _notification_event(message: BaseMessage) -> TaskEvent | None:
    """The task event a notification message carries, or `None` for any other message."""
    metadata = get_notification_metadata(message)
    event = metadata.get("data") if metadata is not None and metadata["source"] == _NOTIFICATION_SOURCE else None
    if event is None:
        event = message.additional_kwargs.get(_NOTIFICATION_KEY)
    return cast("TaskEvent", event) if isinstance(event, dict) else None


def _notification_body(update: _TaskUpdate) -> list[dict[str, Any]]:
    """The body of a task update's notification; `_labeled` adds the note and task header.

    The result keeps its own content blocks, so an image reaches the model as an image.
    """
    next_step = {
        "success": "Use the result to continue; report back to the user if they're waiting on it.",
        "error": "Use `check_async_task` for details, then decide whether to retry, try another approach, or tell the user.",
        "timeout": "The task ran too long and was stopped. Decide whether to retry with a smaller task, or tell the user.",
        "cancelled": "The task's run was cancelled before it finished, outside your tools. Decide whether to start it again, or tell the user.",
        "waiting": "The subagent is waiting for the user, who answers it on the subagent's own thread; you can't answer or approve it. Keep working.",
        "lost": (
            "This agent can no longer track the task. Check the subagent server directly if it might still be running, "
            "or start a new task if the work is still needed."
        ),
    }[update["status"]]
    blocks: list[dict[str, Any]] = []
    if "result" in update:
        blocks += [_text_block("<result>\n"), *_result_blocks(update["result"]), _text_block("\n</result>\n")]
    if details := {key: update[key] for key in ("error", "interrupts") if key in update}:
        blocks.append(_text_block(f"<details>{_escape(_clip(json.dumps(details, default=str)))}</details>\n"))
    blocks.append(_text_block(f"</task-notification>\n{next_step}"))
    return blocks


def _superseded_notification_content(message: BaseMessage, event: TaskEvent) -> list[dict[str, Any]]:
    """Reframe an earlier run's notification so the model doesn't think the queued follow-up finished.

    Only the closing next step changes. The earlier run's result and details stay,
    since `check_async_task` reads only the latest run.
    """
    content = message.content
    closing = content[-1] if isinstance(content, list) and content else None
    if isinstance(closing, dict) and str(closing.get("text", "")).startswith("</task-notification>"):
        body = [block for block in content[:-1] if isinstance(block, dict)]
    else:
        body = _header_blocks(event)
    return [
        *body,
        _text_block(
            "</task-notification>\n"
            "This update is from an earlier run of this task, before your latest follow-up. "
            "It is not the result of the follow-up. Use `check_async_task` to get the current status of the task."
        ),
    ]


def _header_blocks(event: TaskEvent) -> list[dict[str, Any]]:
    """The notification note and `event`'s task header."""
    return [_text_block(f"{_NOTIFICATION_NOTE}\n"), _task_header(event)]


def _labeled(body: list[dict[str, Any]], event: TaskEvent) -> HumanMessage:
    """`body` under the note and task header, labeled with `event`."""
    content: list[str | dict[Any, Any]] = [*_header_blocks(event), *body]
    return add_notification_metadata(HumanMessage(content=content), source=_NOTIFICATION_SOURCE, data=dict(event))


def _task_header(event: TaskEvent) -> dict[str, Any]:
    return _text_block(
        f"<task-notification>\n<task-id>{_escape(event['task_id'])}</task-id>\n<agent-name>{_escape(event['agent_name'])}</agent-name>\n"
        f"<status>{_escape(event['status'])}</status>\n"
    )


def _text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


_MEDIA_BLOCK_TYPES = frozenset({"image", "audio", "video", "file"})
"""Standard content blocks passed on as they are; a notification is a user message, where providers reject the rest."""


def _result_blocks(blocks: Sequence[ContentBlock]) -> list[dict[str, Any]]:
    """The subagent's answer as user content: text escaped and cut when very long, media as it is.

    Reasoning, tool calls and blocks LangChain doesn't recognize are dropped.
    """
    kept: list[dict[str, Any]] = []
    for block in blocks:
        if block["type"] == "text":
            kept.append(_text_block(_escape(_clip(block["text"]))))
        elif block["type"] in _MEDIA_BLOCK_TYPES:
            kept.append(dict(block))
    return kept


def _escape(text: str) -> str:
    """Escape subagent-controlled text so it can't close the notification's tags and pose as the system."""
    return html.escape(text, quote=False)


def _clip(text: str) -> str:
    if len(text) <= _MAX_RESULT_CHARS:
        return text
    return text[:_MAX_RESULT_CHARS] + "\n... [cut off; use `check_async_task` for the full details]"


def _failure_text(error: BaseException) -> str:
    """Describe a failure without its message, which can carry internals into the parent's conversation."""
    return f"The subagent failed ({type(error).__name__})."


_FailureKind = Literal["not_found", "authentication", "unreachable", "other"]

_LOST_MISSING_NOTE = (
    "The task is lost: its run no longer exists on the subagent server (404), so its result can't be recovered. "
    "Start a new task if you still need this work."
)
_LOST_UNREACHABLE_NOTE = (
    "The task is lost: the subagent server was unreachable for {limit} consecutive checks. "
    "The run may still be active remotely, but this agent can no longer track it. "
    "Check the subagent server directly, or start a new task if the work is still needed."
)
_UNREACHABLE_NOTE = "The subagent server is unreachable (connection failure, timeout, or server error). The task's status is unchanged."
_AUTH_NOTE = (
    "The subagent server rejected the request with an authentication or permission error. "
    "This is a configuration problem, not a failed task; the task's status is unchanged. "
    "Fix the subagent's credentials or headers, then check the task again."
)
_CANCEL_LOST_MISSING_NOTE = "The remote run no longer exists (404), so there was nothing left to cancel. The task is marked cancelled locally."


def _error_status_code(error: BaseException) -> int | None:
    """The HTTP status an SDK or httpx error carries, if any."""
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        return status
    response_status = getattr(getattr(error, "response", None), "status_code", None)
    return response_status if isinstance(response_status, int) else None


def _classify_task_error(error: BaseException) -> _FailureKind:
    """Classify a failed task operation so every caller handles it the same way.

    A missing run is permanent. Authentication and permission errors are a
    configuration problem, not a dead task. Connection failures, timeouts, and
    5xx responses are transient until they exhaust `_MAX_CONSECUTIVE_FAILURES`.
    Anything else keeps the previous behavior for that path.
    """
    if isinstance(error, NotFoundError):
        return "not_found"
    if isinstance(error, (AuthenticationError, PermissionDeniedError)):
        return "authentication"
    if isinstance(error, (httpx.TransportError, APIConnectionError, APITimeoutError, TimeoutError)):
        return "unreachable"
    status = _error_status_code(error)
    if status == httpx.codes.NOT_FOUND:
        return "not_found"
    if status in {httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN}:
        return "authentication"
    return "unreachable" if status is not None and status >= httpx.codes.INTERNAL_SERVER_ERROR else "other"


def _record_failure(task: AsyncTask, kind: _FailureKind) -> tuple[AsyncTask, bool]:
    """Apply a classified failure to `task`; return it and whether to tell the model now.

    A missing run becomes `lost` immediately. A configuration error keeps the
    task's status and is reported once. An unreachable server is counted and
    becomes `lost` at `_MAX_CONSECUTIVE_FAILURES`.
    """
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if kind == "not_found":
        updated: AsyncTask = {
            **task,
            "status": _LOST,
            "last_failure_kind": kind,
            "last_checked_at": now,
            "last_updated_at": now,
        }
        updated.pop("consecutive_failures", None)
        return updated, True
    if kind == "authentication":
        report = task.get("last_failure_kind") != kind
        auth_task: AsyncTask = {
            **task,
            "consecutive_failures": 0,
            "last_failure_kind": kind,
            "last_checked_at": now,
        }
        return auth_task, report
    if kind == "unreachable":
        failures = task.get("consecutive_failures", 0) + 1
        unreachable_task: AsyncTask = {
            **task,
            "consecutive_failures": failures,
            "last_failure_kind": kind,
            "last_checked_at": now,
        }
        if failures >= _MAX_CONSECUTIVE_FAILURES:
            unreachable_task["status"] = _LOST
            unreachable_task["last_updated_at"] = now
            return unreachable_task, True
        return unreachable_task, False
    return task, False


def _clear_failure_fields(task: AsyncTask) -> AsyncTask:
    """Forget failure bookkeeping after a successful operation, keeping why a lost task was lost."""
    if task["status"] == _LOST:
        return task
    cleared = dict(task)
    cleared.pop("consecutive_failures", None)
    cleared.pop("last_failure_kind", None)
    return cast("AsyncTask", cleared)


def _failure_note(kind: _FailureKind, task: AsyncTask) -> str:
    """Explain a classified failure and what the model can do next."""
    if kind == "not_found":
        return _LOST_MISSING_NOTE
    if kind == "authentication":
        return _AUTH_NOTE
    if kind == "unreachable":
        if task["status"] == _LOST:
            return _LOST_UNREACHABLE_NOTE.format(limit=_MAX_CONSECUTIVE_FAILURES)
        remaining = max(_MAX_CONSECUTIVE_FAILURES - task.get("consecutive_failures", 0), 1)
        return f"{_UNREACHABLE_NOTE} It will be marked lost after {remaining} more failed check(s); retry later."
    return "The task's status couldn't be checked."


def _failure_result(task: AsyncTask, kind: _FailureKind) -> dict[str, Any]:
    """A check result for a classified failure, preserving the task's status when it didn't change."""
    return {"status": task["status"], "thread_id": task["thread_id"], "note": _failure_note(kind, task)}


def _check_failure_command(task: AsyncTask, kind: _FailureKind, tool_call_id: str | None) -> Command:
    """Record a classified check failure and return its result to the model."""
    updated, _ = _record_failure(task, kind)
    return Command(
        update={
            "messages": [ToolMessage(json.dumps(_failure_result(updated, kind)), tool_call_id=tool_call_id)],
            "async_tasks": {task["task_id"]: updated},
        }
    )


def _status_notice_message(task: AsyncTask, note: str) -> dict[str, Any]:
    """A pull notice that doesn't record a new task outcome, such as an authentication problem."""
    text = (
        f"{_NOTIFICATION_NOTE}\n<task-notification>\n<task-id>{_escape(task['task_id'])}</task-id>\n"
        f"<agent-name>{_escape(task['agent_name'])}</agent-name>\n<status>{_escape(task['status'])}</status>\n"
        f"</task-notification>\n{note}"
    )
    return {"role": "user", "content": [_text_block(text)]}


def _current_run_id(config: RunnableConfig) -> str | None:
    run_id = (config.get("metadata") or {}).get("run_id")
    return str(run_id) if run_id else None


def _event(task_id: str, agent_name: str, status: str, run_id: str | None, **details: object) -> _TaskUpdate:
    """Build a task update; `details` are the status's `result`, `error` or `interrupts`."""
    event: dict[str, object] = {"task_id": task_id, "agent_name": agent_name, "status": status, **details}
    if run_id:
        event["run_id"] = run_id
    return cast("_TaskUpdate", event)


def _task_event(config: RunnableConfig, agent_name: str, status: Literal["success", "error", "waiting"], **details: object) -> _TaskUpdate:
    """Describe how this run's task ended."""
    return _event(str((config.get("configurable") or {}).get("thread_id", "")), agent_name, status, _current_run_id(config), **details)


def _final_content(values: Mapping[str, Any]) -> list[ContentBlock]:
    """The subagent's last message as standard content blocks, the task's result; it may hold images."""
    messages = values.get("messages") or []
    if not messages:
        return [{"type": "text", "text": "(completed with no output messages)"}]
    try:
        last_message = convert_to_messages(messages[-1:])[0]
    except ValueError:  # a message LangChain can't read, e.g. from a non-LangChain server
        last = messages[-1]
        return [{"type": "text", "text": str(last.get("content", "") if isinstance(last, Mapping) else last)}]
    if refusal := _refusal_in(last_message):
        return [{"type": "text", "text": _refusal_notice(refusal)}]
    return last_message.content_blocks


_LAST_MESSAGE = "last_message"
"""The `extract` alias for a thread's last message."""

_OBSERVED_THREAD = {"select": ["thread_id", "status", "interrupts"], "extract": {_LAST_MESSAGE: "values.messages[-1]"}}
"""Read only what a task check needs, so the thread's state doesn't leave the server."""

_THREAD_STATUS = {"select": ["thread_id", "status"]}
"""Read only a thread's status."""


def _slim_thread(found: Sequence[Thread], query: Mapping[str, Any]) -> Thread | None:
    """The thread a `threads.search` by ID found; with `extract`, its last message is its only value.

    `None` sends the caller back to `threads.get`: the search found nothing (so `get`
    raises the real error), or an Agent Server older than `extract` ignored it.
    """
    thread = next(iter(found), None)
    extracted = thread.get("extracted") if thread else None
    if thread is None or ("extract" in query and not isinstance(extracted, Mapping)):
        return None
    if "extract" in query:
        last = cast("Mapping[str, Any]", extracted).get(_LAST_MESSAGE)
        thread = cast("Thread", {**thread, "values": {"messages": [] if last is None else [last]}})
    return thread


def _read_thread(client: SyncLangGraphClient, thread_id: str, query: Mapping[str, Any]) -> Thread:
    """Read a thread's `query` fields with a search by ID, which skips its full state; `threads.get` as the fallback."""
    found = client.threads.search(ids=[thread_id], limit=1, **query)
    return _slim_thread(found, query) or client.threads.get(thread_id=thread_id)


async def _aread_thread(client: LangGraphClient, thread_id: str, query: Mapping[str, Any]) -> Thread:
    """Async version of `_read_thread`."""
    found = await client.threads.search(ids=[thread_id], limit=1, **query)
    return _slim_thread(found, query) or await client.threads.get(thread_id=thread_id)


_DELIVERABLE_THREAD_STATUSES = frozenset({"idle", "error"})
"""Parent thread statuses a notification run can start on: neither running nor waiting for a human."""


async def _awake_parent(parent_thread_id: str, assistant_id: str, event: _TaskUpdate, context: dict[str, Any] | None = None) -> None:
    """Start a notification run on the parent's thread only while it's idle (or its last run failed).

    A new run on a thread waiting for a human would cancel that approval; `reject` covers a thread that just became busy.
    A busy parent picks the update up itself, before its next model call or after its final answer. Never raises.
    """
    client = get_client()
    try:
        if (await _aread_thread(client, parent_thread_id, _THREAD_STATUS)).get("status") not in _DELIVERABLE_THREAD_STATUSES:
            return
        await client.runs.create(
            thread_id=parent_thread_id,
            assistant_id=assistant_id,
            input={"messages": [_notification_message(event)]},
            multitask_strategy="reject",
            **_STREAM_OPTIONS,
            **({"context": context} if context is not None else {}),
        )
    except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
        status = getattr(getattr(e, "response", None), "status_code", None)
        log = logger.debug if status in {404, 409} else logger.warning  # 404: parent gone; 409: became busy
        log("Didn't deliver the notification for task %s", event["task_id"], exc_info=True)


async def _notify_parent(config: RunnableConfig, event: _TaskUpdate, context: object = None) -> None:
    """Wake the parent if it's idle; otherwise it finds out on its own.

    A busy parent sees the status update before its next model call or after its
    final answer, a paused one after the user answers its approval. The parent's
    run gets this run's context back. Never raises.
    """
    parent = _launching_agent(config) or {}
    if "thread_id" in parent and "assistant_id" in parent:
        await _awake_parent(parent["thread_id"], parent["assistant_id"], event, _forwarded_context(context))


class _ClientCache:
    """Lazily-created, cached Agent Protocol clients keyed by (url, headers)."""

    def __init__(self, agents: dict[str, AsyncSubAgent]) -> None:
        self._agents = agents
        self._sync: dict[tuple[str | None, frozenset[tuple[str, str]]], SyncLangGraphClient] = {}
        self._async: dict[tuple[str | None, frozenset[tuple[str, str]]], LangGraphClient] = {}

    def _cache_key(self, spec: AsyncSubAgent) -> tuple[str | None, frozenset[tuple[str, str]]]:
        """Build a cache key from the agent spec's url and resolved headers."""
        return (spec.get("url"), frozenset(_resolve_headers(spec).items()))

    def get_sync(self, name: str) -> SyncLangGraphClient:
        """Get or create a sync client for the named agent."""
        spec = self._agents[name]
        if spec.get("url") is None:
            msg = f"Async subagent '{name}' has no url configured. ASGI transport (url=None) requires async invocation."
            raise ValueError(msg)
        key = self._cache_key(spec)
        if key not in self._sync:
            self._sync[key] = get_sync_client(
                url=spec.get("url"),
                headers=_resolve_headers(spec),
            )
        return self._sync[key]

    def get_async(self, name: str) -> LangGraphClient:
        """Get or create an async client for the named agent."""
        spec = self._agents[name]
        key = self._cache_key(spec)
        if key not in self._async:
            self._async[key] = get_client(
                url=spec.get("url"),
                headers=_resolve_headers(spec),
            )
        return self._async[key]


def _validate_agent_type(agent_map: dict[str, AsyncSubAgent], agent_type: str) -> str | None:
    """Return an error message if `agent_type` is not in `agent_map`, or `None` if valid."""
    if agent_type not in agent_map:
        allowed = ", ".join(f"`{k}`" for k in agent_map)
        return f"Unknown async subagent type `{agent_type}`. Available types: {allowed}"
    return None


_ASYNC_FORK_TASK_PREAMBLE = (
    "[The messages above are prior conversation inherited from the parent agent. "
    "You are the background subagent it has already invoked. Use the established "
    "context to complete the task below, not to repeat the prior delegation. "
    "You have your own tools and runtime; the parent's resources may not be available.]\n\n"
)


def _fork_task_messages(runtime: ToolRuntime, description: str) -> list[AnyMessage]:
    """Snapshot effective history before media downloads can yield to parent edits."""
    messages = _fork_messages(
        runtime.state.get("messages", []),
        runtime.state.get(SUMMARIZATION_EVENT_KEY),
        description,
        preamble=_ASYNC_FORK_TASK_PREAMBLE,
    )
    # Artifacts are local tool data and may contain objects that cannot be copied.
    return deepcopy([message.model_copy(update={"artifact": None}) if isinstance(message, ToolMessage) else message for message in messages])


def _serialize_fork_messages(messages: list[AnyMessage]) -> list[dict[str, Any]]:
    """Serialize portable conversation content for the remote child."""
    # Eviction tags point to parent-local files; forwarding them would make the
    # child's filesystem middleware hide the full content sent in this snapshot.
    return [message.model_dump(exclude={"artifact": True, "additional_kwargs": {"lc_evicted_to"}}) for message in messages]


def _start_task_messages(spec: AsyncSubAgent, runtime: ToolRuntime, description: str) -> list[dict[str, Any]]:
    """Snapshot the effective conversation for forks, or send only the task."""
    if spec.get("mode") != "fork":
        return [{"role": "user", "content": description}]
    messages = _fork_task_messages(runtime, description)
    # Restore media here so unrelated tools and isolated launches never reload it,
    # including when an approval edits the target before this tool executes.
    messages = _hydrate_tool_messages(messages, runtime.state.get(_BLOB_PAYLOADS_KEY) or {})
    return _serialize_fork_messages(messages)


async def _astart_task_messages(spec: AsyncSubAgent, runtime: ToolRuntime, description: str) -> list[dict[str, Any]]:
    """Async version of `_start_task_messages`."""
    if spec.get("mode") != "fork":
        return [{"role": "user", "content": description}]
    messages = _fork_task_messages(runtime, description)
    messages = await _ahydrate_tool_messages(messages, runtime.state.get(_BLOB_PAYLOADS_KEY) or {})
    return _serialize_fork_messages(messages)


def _describe_async_subagent(spec: AsyncSubAgent) -> str:
    """Describe a remote subagent's context inheritance without promising shared tools."""
    suffix = " (inherits your conversation at launch; uses its own system prompt and tools)" if spec.get("mode") == "fork" else ""
    return f"- {spec['name']}: {spec['description']}{suffix}"


def _build_start_tool(
    agent_map: dict[str, AsyncSubAgent],
    clients: _ClientCache,
    tool_description: str,
) -> StructuredTool:
    """Build the `start_async_task` tool."""

    def start_async_task(
        description: str,
        subagent_type: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        error = _validate_agent_type(agent_map, subagent_type)
        if error:
            return error
        spec = agent_map[subagent_type]
        messages = _start_task_messages(spec, runtime, description)
        try:
            client = clients.get_sync(subagent_type)
            thread = client.threads.create(metadata=_thread_metadata(spec, runtime))
            run = client.runs.create(
                thread_id=thread["thread_id"],
                assistant_id=spec["graph_id"],
                input={"messages": messages},
                **_run_options(spec, runtime),
            )
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to launch async subagent '%s': %s", subagent_type, e)
            return f"Failed to launch async subagent '{subagent_type}': {e}"
        task_id = thread["thread_id"]
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        task: AsyncTask = {
            "task_id": task_id,
            "agent_name": subagent_type,
            "thread_id": task_id,
            "run_id": run["run_id"],
            "status": "running",
            "created_at": now,
            "last_checked_at": now,
            "last_updated_at": now,
        }
        msg = f"Launched async subagent. task_id: {task_id}"
        return Command(
            update={
                "messages": [ToolMessage(msg, tool_call_id=runtime.tool_call_id)],
                "async_tasks": {task_id: task},
            }
        )

    async def astart_async_task(
        description: str,
        subagent_type: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        error = _validate_agent_type(agent_map, subagent_type)
        if error:
            return error
        spec = agent_map[subagent_type]
        messages = await _astart_task_messages(spec, runtime, description)
        try:
            client = clients.get_async(subagent_type)
            thread = await client.threads.create(metadata=_thread_metadata(spec, runtime))
            run = await client.runs.create(
                thread_id=thread["thread_id"],
                assistant_id=spec["graph_id"],
                input={"messages": messages},
                **_run_options(spec, runtime),
            )
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to launch async subagent '%s': %s", subagent_type, e)
            return f"Failed to launch async subagent '{subagent_type}': {e}"
        task_id = thread["thread_id"]
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        task: AsyncTask = {
            "task_id": task_id,
            "agent_name": subagent_type,
            "thread_id": task_id,
            "run_id": run["run_id"],
            "status": "running",
            "created_at": now,
            "last_checked_at": now,
            "last_updated_at": now,
        }
        msg = f"Launched async subagent. task_id: {task_id}"
        return Command(
            update={
                "messages": [ToolMessage(msg, tool_call_id=runtime.tool_call_id)],
                "async_tasks": {task_id: task},
            }
        )

    return StructuredTool.from_function(
        name="start_async_task",
        func=start_async_task,
        coroutine=astart_async_task,
        description=tool_description,
        infer_schema=False,
        args_schema=StartAsyncTaskSchema,
    )


def _task_status(run: Run, thread: Thread | None) -> str:
    """Return a task's status from its latest run, reading the thread to spot pauses.

    A run that hits `interrupt()` ends as `success`; only its thread shows the pause.
    A run cancelled on the server ends `interrupted`, which a task reports as `cancelled`.
    """
    if run["status"] == "interrupted":
        return "cancelled"
    if run["status"] != "success" or thread is None:
        return run["status"]
    return _THREAD_TO_TASK_STATUS.get(thread.get("status"), "success")


def _needs_latest_run(run: Run, thread: Thread | None) -> bool:
    """Whether a newer run exists than the tracked one, e.g. after a resume from another client."""
    return run["status"] == "success" and thread is not None and thread.get("status") in {"busy", "error"}


def _observe(client: SyncLangGraphClient, task: AsyncTask) -> tuple[Run, Thread | None]:
    """Fetch a task's latest run and, when that run finished, its thread.

    A tracked run that another client's run interrupted hands over to the newest run;
    the tracked run is reported `cancelled` only when nothing replaced it. A task the
    parent cancelled isn't followed, so another client's run can't revive it.

    Raises if the thread can't be read, since a paused run also ends as `success`.
    """
    run = client.runs.get(thread_id=task["thread_id"], run_id=task["run_id"])
    if run["status"] == "interrupted" and task["status"] != "cancelled":
        run = next(iter(client.runs.list(thread_id=task["thread_id"], limit=1)), run)
    if run["status"] != "success":
        return run, None
    thread = _read_thread(client, task["thread_id"], _OBSERVED_THREAD)
    if _needs_latest_run(run, thread):
        run = next(iter(client.runs.list(thread_id=task["thread_id"], limit=1)), run)
    return run, thread


async def _aobserve(client: LangGraphClient, task: AsyncTask) -> tuple[Run, Thread | None]:
    """Async version of `_observe`."""
    run = await client.runs.get(thread_id=task["thread_id"], run_id=task["run_id"])
    if run["status"] == "interrupted" and task["status"] != "cancelled":
        run = next(iter(await client.runs.list(thread_id=task["thread_id"], limit=1)), run)
    if run["status"] != "success":
        return run, None
    thread = await _aread_thread(client, task["thread_id"], _OBSERVED_THREAD)
    if _needs_latest_run(run, thread):
        run = next(iter(await client.runs.list(thread_id=task["thread_id"], limit=1)), run)
    return run, thread


def _pending_interrupts(thread: Thread | None) -> list[Interrupt]:
    """Flatten a thread's pending interrupts, including ones raised inside subgraphs."""
    if not thread:
        return []
    return [item for items in (thread.get("interrupts") or {}).values() for item in items]


_WAITING_NOTE = (
    "The subagent is waiting for a human. The user answers it directly; you can't answer or approve it. "
    "Keep working; check again later for its result."
)


def _build_check_result(run: Run, thread_id: str, thread: Thread | None) -> dict[str, Any]:
    """Build the result dict from a task's latest run and its thread.

    A finished task's `result` is its answer as standard content blocks, as notifications get it.
    """
    status = _task_status(run, thread)
    result: dict[str, Any] = {"status": status, "thread_id": thread_id}
    if status == "pending":
        result["note"] = "The latest run hasn't started yet. If it is a queued follow-up, an earlier run may still be working."
    elif status == "success":
        values = thread.get("values") if thread else None
        result["result"] = _final_content(values if isinstance(values, Mapping) else {})
    elif status == "error":
        error_detail = run.get("error")
        result["error"] = str(error_detail) if error_detail else "The async subagent encountered an error."
    elif status == _WAITING:
        interrupts = _pending_interrupts(thread)
        result["interrupts"] = [{"id": item["id"], "value": item["value"]} for item in interrupts]
        result["note"] = _WAITING_NOTE
    return result


def _build_check_command(
    result: dict[str, Any],
    task: AsyncTask,
    run_id: str,
    tool_call_id: str | None,
) -> Command:
    """Build the `Command` update for a check result."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    changed = result["status"] != task["status"] or run_id != task["run_id"]
    updated_task: AsyncTask = _clear_failure_fields(
        {
            **task,
            "run_id": run_id,
            "status": result["status"],
            "last_checked_at": now,
            "last_updated_at": now if changed else task["last_updated_at"],
        }
    )
    return Command(
        update={
            "messages": [ToolMessage(_check_output(result), tool_call_id=tool_call_id)],
            "async_tasks": {task["task_id"]: updated_task},
        }
    )


def _check_output(result: dict[str, Any]) -> str | list[str | dict[Any, Any]]:
    """A check result as tool output: JSON, with a text-only answer's text in `result`.

    An answer with media follows the JSON as its own blocks, in order, so each image stays by
    its text. Reasoning and tool-call blocks are dropped, as in notifications; the text isn't cut.
    """
    blocks = result.get("result")
    if not isinstance(blocks, list):
        return json.dumps(result)
    if not any(block["type"] in _MEDIA_BLOCK_TYPES for block in blocks):
        return json.dumps({**result, "result": "".join(block["text"] for block in blocks if block["type"] == "text")})
    status = {key: value for key, value in result.items() if key != "result"}
    answer: list[str | dict[Any, Any]] = [
        _text_block(block["text"]) if block["type"] == "text" else dict(block)
        for block in blocks
        if block["type"] == "text" or block["type"] in _MEDIA_BLOCK_TYPES
    ]
    return [_text_block(json.dumps(status)), *answer]


def _keep_cancelled(task: AsyncTask, result: dict[str, Any]) -> dict[str, Any]:
    """Keep a task cancelled while paused as cancelled; its thread still shows the old pause."""
    if task["status"] == "cancelled" and result["status"] == _WAITING:
        return {"status": "cancelled", "thread_id": result["thread_id"]}
    return result


def _lost_note(task: AsyncTask) -> str:
    """Explain why a lost task can't be checked, without contacting its server again."""
    kind: _FailureKind = "unreachable" if task.get("last_failure_kind") == "unreachable" else "not_found"
    return _failure_note(kind, task)


def _resolve_tracked_task(
    task_id: str,
    runtime: ToolRuntime,
) -> AsyncTask | str:
    """Look up a tracked task from state by its `task_id` (`thread_id`).

    Returns:
        The tracked `AsyncTask` on success, or an error string.
    """
    tasks: dict[str, AsyncTask] = runtime.state.get("async_tasks") or {}
    tracked = tasks.get(task_id.strip())
    if not tracked:
        return f"No tracked task found for task_id: {task_id!r}"
    return tracked


def _lost_check_command(task: AsyncTask, tool_call_id: str | None) -> Command:
    """Return a lost task's result without contacting its server again."""
    result = {"status": _LOST, "thread_id": task["thread_id"], "note": _lost_note(task)}
    return _build_check_command(result, task, task["run_id"], tool_call_id)


def _check_failure_result(task: AsyncTask, error: Exception, tool_call_id: str | None) -> str | Command:
    """Turn a check error into either a classified failure command or the legacy error text."""
    kind = _classify_task_error(error)
    if kind == "other":
        return f"Failed to get run status: {error}"
    return _check_failure_command(task, kind, tool_call_id)


def _build_check_tool(
    clients: _ClientCache,
) -> StructuredTool:
    """Build the `check_async_task` tool."""

    def check_async_task(
        task_id: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        task = _resolve_tracked_task(task_id, runtime)
        if isinstance(task, str):
            return task
        if task["status"] == _LOST:
            return _lost_check_command(task, runtime.tool_call_id)
        try:
            run, thread = _observe(clients.get_sync(task["agent_name"]), task)
        except Exception as e:  # noqa: BLE001  # get_sync() may raise ValueError; SDK raises untyped errors
            return _check_failure_result(task, e, runtime.tool_call_id)
        result = _keep_cancelled(task, _build_check_result(run, task["thread_id"], thread))
        return _build_check_command(result, task, run["run_id"], runtime.tool_call_id)

    async def acheck_async_task(
        task_id: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        task = _resolve_tracked_task(task_id, runtime)
        if isinstance(task, str):
            return task
        if task["status"] == _LOST:
            return _lost_check_command(task, runtime.tool_call_id)
        try:
            run, thread = await _aobserve(clients.get_async(task["agent_name"]), task)
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            return _check_failure_result(task, e, runtime.tool_call_id)
        result = _keep_cancelled(task, _build_check_result(run, task["thread_id"], thread))
        return _build_check_command(result, task, run["run_id"], runtime.tool_call_id)

    return StructuredTool.from_function(
        name="check_async_task",
        func=check_async_task,
        coroutine=acheck_async_task,
        description=(
            "Check the status of an async subagent task. Returns the current status and, if complete, the result. "
            "If the status is `waiting`, it also returns what the subagent is asking the user. "
            "Statuses shown earlier in the conversation are always stale, so call this to get the current status "
            "rather than reporting a status from a previous tool result."
        ),
        infer_schema=False,
        args_schema=CheckAsyncTaskSchema,
    )


def _update_message(tracked: AsyncTask, strategy: _UpdateStrategy) -> str:
    """Confirm an update: queued behind an active run, or started, noting when it dropped a waiting human request."""
    if strategy == "enqueue" and tracked["status"] in {"running", "pending"}:
        return f"Queued follow-up to async subagent without interrupting its current run. task_id: {tracked['task_id']}"
    msg = f"Updated async subagent. task_id: {tracked['task_id']}"
    if tracked["status"] == _WAITING:
        msg += ". It was waiting for a human; that request was dropped."
    return msg


def _parallel_update_error(task_id: str, runtime: ToolRuntime) -> str | None:
    """Refuse every queued follow-up to a task after the first in one model turn.

    Parallel tool calls read the same state, so each would record its run as the only
    queued follow-up, and the task would lose track of the others.
    """
    messages = runtime.state.get("messages") or []
    turn = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    ids = [
        call["id"]
        for call in (turn.tool_calls if turn else [])
        if call["name"] == "update_async_task" and str(call["args"].get("task_id", "")).strip() == task_id
    ]
    if runtime.tool_call_id not in ids[1:]:
        return None
    return (
        f"Not sent: an earlier `update_async_task` call in this turn already queues a follow-up for task {task_id}. "
        "Send this follow-up in a later turn, or combine the two into one message."
    )


def _build_update_command(tracked: AsyncTask, run: Run, strategy: _UpdateStrategy, tool_call_id: str | None) -> Command:
    """Build the `Command` update for a follow-up that created `run`, which may still be queued."""
    task: AsyncTask = _clear_failure_fields(
        {
            **tracked,
            "run_id": run["run_id"],
            "status": "running",
            "last_updated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
    )
    if strategy == "enqueue":
        task["status"] = run["status"]
        task["superseded_run_ids"] = _superseded_after_update(tracked)
    return Command(
        update={
            "messages": [ToolMessage(_update_message(tracked, strategy), tool_call_id=tool_call_id)],
            "async_tasks": {tracked["task_id"]: task},
        }
    )


def _superseded_after_update(tracked: AsyncTask) -> list[str]:
    """The runs a queued follow-up leaves behind it.

    The list grows while the task is unfinished. Otherwise it restarts with the tracked
    run: enqueued runs start in order, so earlier runs ended before that run started.
    A follow-up cancelled before it started is the exception; an earlier run may still be active.
    """
    earlier = tracked.get("superseded_run_ids", []) if tracked["status"] in _UNFINISHED_STATUSES else []
    return [*earlier, tracked["run_id"]]


def _build_update_tool(
    agent_map: dict[str, AsyncSubAgent],
    clients: _ClientCache,
) -> StructuredTool:
    """Build the `update_async_task` tool.

    Sends a follow-up message to an async subagent by creating a new run on the
    same thread. The subagent sees the full conversation history (including the
    original task and any prior results) plus the new message. The `task_id`
    remains the same. The subagent's `update_strategy` decides whether the new run
    interrupts the current run or queues behind it.
    """

    def update_async_task(
        task_id: str,
        message: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked
        spec = agent_map[tracked["agent_name"]]
        strategy = spec.get("update_strategy", "interrupt")
        if strategy == "enqueue" and (error := _parallel_update_error(tracked["task_id"], runtime)):
            return error
        try:
            client = clients.get_sync(tracked["agent_name"])
            run = client.runs.create(
                thread_id=tracked["thread_id"],
                assistant_id=spec["graph_id"],
                input={"messages": [{"role": "user", "content": message}]},
                multitask_strategy=strategy,
                **_run_options(spec, runtime),
            )
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to update async subagent '%s': %s", tracked["agent_name"], e)
            return f"Failed to update async subagent: {e}"
        return _build_update_command(tracked, run, strategy, runtime.tool_call_id)

    async def aupdate_async_task(
        task_id: str,
        message: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked
        spec = agent_map[tracked["agent_name"]]
        strategy = spec.get("update_strategy", "interrupt")
        if strategy == "enqueue" and (error := _parallel_update_error(tracked["task_id"], runtime)):
            return error
        try:
            client = clients.get_async(tracked["agent_name"])
            run = await client.runs.create(
                thread_id=tracked["thread_id"],
                assistant_id=spec["graph_id"],
                input={"messages": [{"role": "user", "content": message}]},
                multitask_strategy=strategy,
                **_run_options(spec, runtime),
            )
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to update async subagent '%s': %s", tracked["agent_name"], e)
            return f"Failed to update async subagent: {e}"
        return _build_update_command(tracked, run, strategy, runtime.tool_call_id)

    description = (
        "Send updated instructions to an async subagent. Interrupts the current run and starts "
        "a new one on the same thread, so the subagent sees the full conversation history plus "
        "your new message. The task_id remains the same."
    )
    queued_agents = ", ".join(f"`{name}`" for name, spec in agent_map.items() if spec.get("update_strategy") == "enqueue")
    if queued_agents:
        description += (
            f"\n\nException: for {queued_agents}, follow-ups queue behind the current run without interrupting it. "
            "A pending status means the latest follow-up is queued and earlier work may still be running. "
            "If the current run stops to ask the user something, the queued follow-up still starts and that request is dropped. "
            "Send one follow-up per task per turn; combine several into one message."
        )

    return StructuredTool.from_function(
        name="update_async_task",
        func=update_async_task,
        coroutine=aupdate_async_task,
        description=description,
        infer_schema=False,
        args_schema=UpdateAsyncTaskSchema,
    )


def _cancel_earlier_runs(client: SyncLangGraphClient, task: AsyncTask) -> None:
    """Cancel earlier runs that are still pending or running, newest first.

    Newest first, so cancelling an active run doesn't let a queued run behind it start.
    A run that can't be read or cancelled is skipped, so one stale run doesn't fail the cancel.
    """
    for run_id in reversed(task.get("superseded_run_ids", [])):
        try:
            run = client.runs.get(thread_id=task["thread_id"], run_id=run_id)
            if run["status"] in {"running", "pending"}:
                client.runs.cancel(thread_id=task["thread_id"], run_id=run_id)
        except Exception:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to cancel earlier run %s of task %s", run_id, task["task_id"], exc_info=True)


async def _acancel_earlier_runs(client: LangGraphClient, task: AsyncTask) -> None:
    """Async version of `_cancel_earlier_runs`."""
    for run_id in reversed(task.get("superseded_run_ids", [])):
        try:
            run = await client.runs.get(thread_id=task["thread_id"], run_id=run_id)
            if run["status"] in {"running", "pending"}:
                await client.runs.cancel(thread_id=task["thread_id"], run_id=run_id)
        except Exception:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            logger.warning("Failed to cancel earlier run %s of task %s", run_id, task["task_id"], exc_info=True)


def _cancelled_command(tracked: AsyncTask, msg: str, tool_call_id: str | None) -> Command:
    """Record a task as cancelled locally and return the confirmation to the model."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    updated: AsyncTask = _clear_failure_fields(
        {
            **tracked,
            "status": "cancelled",
            "last_checked_at": now,
            "last_updated_at": now,
        }
    )
    return Command(
        update={
            "messages": [ToolMessage(msg, tool_call_id=tool_call_id)],
            "async_tasks": {tracked["task_id"]: updated},
        }
    )


def _cancel_failure_command(tracked: AsyncTask, kind: _FailureKind, tool_call_id: str | None) -> Command:
    """Record a classified cancel failure; the task keeps its status unless the failure made it lost."""
    updated, _ = _record_failure(tracked, kind)
    msg = f"Failed to cancel async subagent task: {tracked['task_id']}. {_failure_note(kind, updated)}"
    return Command(
        update={
            "messages": [ToolMessage(msg, tool_call_id=tool_call_id)],
            "async_tasks": {tracked["task_id"]: updated},
        }
    )


def _cancel_local(tracked: AsyncTask, tool_call_id: str | None) -> Command:
    """Mark a waiting or already-lost task cancelled without contacting its server."""
    msg = f"Cancelled async subagent task: {tracked['task_id']}"
    if tracked["status"] == _LOST:
        msg += ". It was already lost; marked cancelled locally."
    return _cancelled_command(tracked, msg, tool_call_id)


def _cancel_failure_result(tracked: AsyncTask, error: Exception, tool_call_id: str | None) -> str | Command:
    """Turn a cancel error into a local cancellation, classified failure, or legacy error text."""
    kind = _classify_task_error(error)
    if kind == "other":
        return f"Failed to cancel run: {error}"
    if kind == "not_found":
        msg = f"Cancelled async subagent task: {tracked['task_id']}. {_CANCEL_LOST_MISSING_NOTE}"
        return _cancelled_command(tracked, msg, tool_call_id)
    return _cancel_failure_command(tracked, kind, tool_call_id)


def _build_cancel_tool(
    clients: _ClientCache,
) -> StructuredTool:
    """Build the `cancel_async_task` tool."""

    def cancel_async_task(
        task_id: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked

        # A paused or lost subagent has no active run to cancel; marking the task is enough.
        if tracked["status"] in {_WAITING, _LOST}:
            return _cancel_local(tracked, runtime.tool_call_id)
        try:
            client = clients.get_sync(tracked["agent_name"])
            client.runs.cancel(thread_id=tracked["thread_id"], run_id=tracked["run_id"])
            _cancel_earlier_runs(client, tracked)
        except Exception as e:  # noqa: BLE001  # get_sync() may raise ValueError; SDK raises untyped errors
            return _cancel_failure_result(tracked, e, runtime.tool_call_id)
        return _cancelled_command(tracked, f"Cancelled async subagent task: {tracked['task_id']}", runtime.tool_call_id)

    async def acancel_async_task(
        task_id: str,
        runtime: ToolRuntime,
    ) -> str | Command:
        tracked = _resolve_tracked_task(task_id, runtime)
        if isinstance(tracked, str):
            return tracked

        # A paused or lost subagent has no active run to cancel; marking the task is enough.
        if tracked["status"] in {_WAITING, _LOST}:
            return _cancel_local(tracked, runtime.tool_call_id)
        try:
            client = clients.get_async(tracked["agent_name"])
            await client.runs.cancel(thread_id=tracked["thread_id"], run_id=tracked["run_id"])
            await _acancel_earlier_runs(client, tracked)
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
            return _cancel_failure_result(tracked, e, runtime.tool_call_id)
        return _cancelled_command(tracked, f"Cancelled async subagent task: {tracked['task_id']}", runtime.tool_call_id)

    return StructuredTool.from_function(
        name="cancel_async_task",
        func=cancel_async_task,
        coroutine=acancel_async_task,
        description="Cancel a running, pending, or waiting async subagent task. Use this to stop a task that is no longer needed.",
        infer_schema=False,
        args_schema=CancelAsyncTaskSchema,
    )


def _live_status_failure(task: AsyncTask, error: Exception) -> tuple[AsyncTask, str | None]:
    """Apply a classified live-status failure; unclassified errors keep the cached status."""
    kind = _classify_task_error(error)
    if kind == "other":
        _warn_cached_status(task, error)
        return task, None
    updated, _ = _record_failure(task, kind)
    logger.warning("Failed to fetch live status for task %s (%s)", task["task_id"], kind, exc_info=error)
    return updated, _failure_note(kind, updated)


def _fetch_live_status(clients: _ClientCache, task: AsyncTask) -> tuple[AsyncTask, str | None]:
    """Fetch a task's current status and run ID, or classify the failure and update its record."""
    if task["status"] in _TERMINAL_STATUSES:
        return task, None
    try:
        run, thread = _observe(clients.get_sync(task["agent_name"]), task)
    except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
        return _live_status_failure(task, e)
    return _observed(task, _task_status(run, thread), run["run_id"]), None


async def _afetch_live_status(clients: _ClientCache, task: AsyncTask) -> tuple[AsyncTask, str | None]:
    """Async version of `_fetch_live_status`."""
    if task["status"] in _TERMINAL_STATUSES:
        return task, None
    try:
        run, thread = await _aobserve(clients.get_async(task["agent_name"]), task)
    except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors
        return _live_status_failure(task, e)
    return _observed(task, _task_status(run, thread), run["run_id"]), None


def _warn_cached_status(task: AsyncTask, error: Exception) -> None:
    logger.warning(
        "Failed to fetch live status for task %s (agent=%s), returning cached status %r",
        task["task_id"],
        task["agent_name"],
        task["status"],
        exc_info=error,
    )


def _format_task_entry(task: AsyncTask, status: str) -> str:
    """Format a single task as a display string for list output."""
    return f"- task_id: {task['task_id']}  agent: {task['agent_name']}  status: {status}"


def _filter_tasks(
    tasks: dict[str, AsyncTask],
    status_filter: str | None,
) -> list[AsyncTask]:
    """Filter tasks by cached status from agent state.

    Filtering happens on the cached status, not live server status. Live
    statuses are fetched after filtering by the calling tool.

    Args:
        tasks: All tracked tasks from state.
        status_filter: If `None` or `'all'`, return all tasks.

            Otherwise return only tasks whose cached status matches.

    Returns:
        Filtered list of tasks.
    """
    if not status_filter or status_filter == "all":
        return list(tasks.values())
    return [task for task in tasks.values() if task["status"] == status_filter]


def _build_list_command(filtered: list[AsyncTask], live: list[tuple[AsyncTask, str | None]], tool_call_id: str | None) -> Command:
    """Build the `Command` listing tasks with their live statuses and storing them."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries: list[str] = []
    updated: dict[str, AsyncTask] = {}
    for task, (current, note) in zip(filtered, live, strict=True):
        entries.append(_format_task_entry(current, current["status"]))
        if note:
            entries.append(f"  {note}")
        changed = current["status"] != task["status"] or current["run_id"] != task["run_id"]
        updated[task["task_id"]] = {
            **current,
            "last_checked_at": now,
            "last_updated_at": now if changed else current["last_updated_at"],
        }
    msg = f"{len(filtered)} tracked task(s):\n" + "\n".join(entries)
    return Command(
        update={
            "messages": [ToolMessage(msg, tool_call_id=tool_call_id)],
            "async_tasks": updated,
        }
    )


def _build_list_tasks_tool(clients: _ClientCache) -> StructuredTool:
    """Build the list_async_tasks tool."""

    def list_async_tasks(
        runtime: ToolRuntime,
        status_filter: Literal["running", "pending", "waiting", "success", "error", "cancelled", "lost", "all"] | None = None,
    ) -> str | Command:
        tasks: dict[str, AsyncTask] = runtime.state.get("async_tasks") or {}
        filtered = _filter_tasks(tasks, status_filter)
        if not filtered:
            return "No async subagent tasks tracked."
        live = [_fetch_live_status(clients, task) for task in filtered]
        return _build_list_command(filtered, live, runtime.tool_call_id)

    async def alist_async_tasks(
        runtime: ToolRuntime,
        status_filter: Literal["running", "pending", "waiting", "success", "error", "cancelled", "lost", "all"] | None = None,
    ) -> str | Command:
        tasks: dict[str, AsyncTask] = runtime.state.get("async_tasks") or {}
        filtered = _filter_tasks(tasks, status_filter)
        if not filtered:
            return "No async subagent tasks tracked."
        live = await asyncio.gather(*(_afetch_live_status(clients, task) for task in filtered))
        return _build_list_command(filtered, list(live), runtime.tool_call_id)

    return StructuredTool.from_function(
        name="list_async_tasks",
        func=list_async_tasks,
        coroutine=alist_async_tasks,
        description=(
            "List tracked async subagent tasks with their current live statuses. "
            "By default shows all tasks. Use `status_filter` to narrow by status "
            "(e.g. 'running', 'pending', 'waiting', 'success', 'error', 'cancelled', 'lost'). "
            "Use `check_async_task` to get the full result of a specific completed task, "
            "or what a `waiting` task is asking the user. "
            "Statuses shown earlier in the conversation are always stale, so call this to read current "
            "statuses rather than reporting one from a previous tool result."
        ),
        infer_schema=False,
        args_schema=ListAsyncTasksSchema,
    )


def _build_async_subagent_tools(
    agents: list[AsyncSubAgent],
) -> list[StructuredTool]:
    """Build the async subagent tools from agent specs.

    Args:
        agents: List of async subagent specifications.

    Returns:
        List of `StructuredTools` for launch, check, update, cancel, and list operations.
    """
    agent_map: dict[str, AsyncSubAgent] = {a["name"]: a for a in agents}
    clients = _ClientCache(agent_map)
    agents_desc = "\n".join(_describe_async_subagent(a) for a in agents)
    launch_desc = ASYNC_TASK_TOOL_DESCRIPTION.format(available_agents=agents_desc)

    return [
        _build_start_tool(agent_map, clients, launch_desc),
        _build_check_tool(clients),
        _build_update_tool(agent_map, clients),
        _build_cancel_tool(clients),
        _build_list_tasks_tool(clients),
    ]


def _check_event(task: AsyncTask, run: Run, thread: Thread | None, status: str) -> _TaskUpdate | None:
    """The notification for a task outcome a check found, or `None` for outcomes not worth waking for."""
    if status not in {"success", "error", "timeout", "cancelled", _WAITING}:
        return None
    result = _build_check_result(run, task["thread_id"], thread)
    details: dict[str, object] = {"interrupts": result["interrupts"]} if "interrupts" in result else {}
    if status == "success":
        details["result"] = result["result"]
    if status == "error":
        details["error"] = "The subagent failed."
    return _event(task["task_id"], task["agent_name"], status, run.get("run_id", task["run_id"]), **details)


_PULL_TIMEOUT_SECONDS = 5
"""How long the parent waits on one task's status before skipping it until the next check."""

_UNFINISHED_STATUSES = frozenset({"running", "pending", _WAITING})
"""Tracked task statuses that can still change, so the parent checks them for status updates."""


@dataclasses.dataclass(frozen=True)
class _TaskCheckFailure:
    """A classified pull failure, kept apart from a successful `(Run, Thread)` observation."""

    kind: _FailureKind
    error: BaseException


def _notification_message(update: _TaskUpdate) -> dict[str, Any]:
    """A task update as the message the parent's model sees, labeled with its `TaskEvent`."""
    event = cast("TaskEvent", {key: update[key] for key in ("task_id", "agent_name", "status", "run_id") if key in update})
    message = _labeled(_notification_body(update), event)
    return {"role": "user", "content": message.content, "additional_kwargs": {**message.additional_kwargs, _NOTIFICATION_KEY: event}}


def _observed(task: AsyncTask, status: str, run_id: str) -> AsyncTask:
    """`task` updated to what a check found, clearing any earlier failure bookkeeping."""
    now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    changed = status != task["status"] or run_id != task["run_id"]
    return _clear_failure_fields(
        {
            **task,
            "run_id": run_id,
            "status": status,
            "last_checked_at": now,
            "last_updated_at": now if changed else task["last_updated_at"],
        }
    )


class AsyncSubAgentMiddleware(AgentMiddleware[Any, ContextT, ResponseT]):
    """Middleware for async subagents running on remote Agent Protocol servers.

    This middleware adds tools for launching, monitoring, and updating
    background tasks on remote Agent Protocol servers. Unlike the synchronous
    `SubAgentMiddleware`, async subagents return immediately with a task ID,
    allowing the main agent to continue working while subagents execute.

    Works with any Agent Protocol-compliant server — LangGraph Platform
    (managed) or self-hosted (e.g. a FastAPI server implementing the Agent
    Protocol spec).

    Task IDs are persisted in the agent state under `async_tasks` so they
    survive context compaction/offloading and can be accessed programmatically.

    !!! warning "Beta"

        On an Agent Server, the agent is told when its async subagent tasks
        finish, fail or wait for the user: before each model call and after
        its final answer while it runs, and through a new run when a deep
        agent subagent on this deployment ends while it's idle. This needs the async path (`ainvoke`,
        which the Agent Server uses); with `invoke`, only the tools work. This
        may change.

    Args:
        async_subagents: List of async subagent specifications.

            Each must include `name`, `description`, and `graph_id`. `url` is
            optional — omit it to use ASGI transport for local servers.
        system_prompt: Instructions appended to the main agent's system prompt
            about how to use the async subagent tools.

    Example:
        ```python
        from deepagents.middleware.async_subagents import AsyncSubAgentMiddleware

        middleware = AsyncSubAgentMiddleware(
            async_subagents=[
                {
                    "name": "researcher",
                    "description": "Research agent for deep analysis",
                    "url": "https://my-deployment.langsmith.dev",
                    "graph_id": "research_agent",
                }
            ],
        )
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    state_schema = AsyncSubAgentState

    def __init__(
        self,
        *,
        async_subagents: list[AsyncSubAgent],
        system_prompt: str | None = None,
    ) -> None:
        """Initialize the `AsyncSubAgentMiddleware`."""
        super().__init__()
        if not async_subagents:
            msg = "At least one async subagent must be specified"
            raise ValueError(msg)

        names = [a["name"] for a in async_subagents]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            msg = f"Duplicate async subagent names: {dupes}"
            raise ValueError(msg)

        for spec in async_subagents:
            strategy = spec.get("update_strategy", "interrupt")
            if strategy not in ("interrupt", "enqueue"):
                msg = f"AsyncSubAgent '{spec['name']}' has invalid update_strategy '{strategy}'; expected 'interrupt' or 'enqueue'"
                raise ValueError(msg)
            mode = spec.get("mode", "isolated")
            if mode not in ("isolated", "fork"):
                msg = f"AsyncSubAgent '{spec['name']}' has invalid mode '{mode}'; expected 'isolated' or 'fork'"
                raise ValueError(msg)
        if any(spec.get("mode") == "fork" for spec in async_subagents):
            warn_beta(name="forked subagents", obj_type="feature")

        self._clients = _ClientCache({a["name"]: a for a in async_subagents})
        self.tools = _build_async_subagent_tools(async_subagents)

        if system_prompt:
            agents_desc = "\n".join(_describe_async_subagent(a) for a in async_subagents)
            self.system_prompt: str | None = system_prompt + "\n\nAvailable async subagent types:\n\n" + agents_desc
        else:
            self.system_prompt = system_prompt

    def before_agent(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """Record the task notification that started this run, if one did."""
        return self._record_notification(state)

    async def abefore_agent(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """(async) Record the notification that started this run, then add status updates from this agent's tasks."""
        recorded = self._record_notification(state) or {}
        tasks = {**(state.get("async_tasks") or {}), **recorded.get("async_tasks", {})}
        updates = await self._apull(tasks)
        if recorded.get("messages"):
            updates["messages"] = [*recorded["messages"], *updates.get("messages", [])]
        return {
            **recorded,
            **updates,
            "async_tasks": {**recorded.get("async_tasks", {}), **updates.get("async_tasks", {})},
        }

    def before_model(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """Pass through: checking tasks needs the async path, which the Agent Server uses."""
        return None

    async def abefore_model(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """(async) Add status updates from this agent's tasks before the model call."""
        return await self._apull(state.get("async_tasks") or {}) or None

    def after_model(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """Pass through: checking tasks needs the async path, which the Agent Server uses."""
        return None

    @hook_config(can_jump_to=["model"])
    async def aafter_model(self, state: AsyncSubAgentState, runtime: Runtime[ContextT]) -> dict[str, Any] | None:  # noqa: ARG002  # signature set by AgentMiddleware
        """(async) After a final answer, check tasks once more; on a status update, give the model another turn.

        Each extra turn needs a new status update, so the tasks themselves bound how many there are.
        """
        messages = state.get("messages") or []
        if not messages or getattr(messages[-1], "tool_calls", None):
            return None
        updates = await self._apull(state.get("async_tasks") or {})
        if not updates.get("messages"):
            return updates or None
        return {**updates, "jump_to": "model"}

    async def _apull(self, tasks: Mapping[str, AsyncTask]) -> dict[str, Any]:
        """Check unfinished tasks; return their updated records and a notification per new outcome.

        Outcomes the agent already saw (through a check, a list, or an earlier
        notification) aren't reported again. Missing runs and configuration
        errors are recorded immediately; an unreachable server is retried until
        `_MAX_CONSECUTIVE_FAILURES`, when the task becomes `lost` so pulls stop
        paying the timeout.
        """
        unfinished = [task for task in tasks.values() if task["status"] in _UNFINISHED_STATUSES]
        observed = await asyncio.gather(*(self._aobserve_task(task) for task in unfinished))
        records: dict[str, AsyncTask] = {}
        messages: list[dict[str, Any]] = []
        for task, found in zip(unfinished, observed, strict=True):
            if isinstance(found, _TaskCheckFailure):
                updated, report = _record_failure(task, found.kind)
                records[task["task_id"]] = updated
                if not report:
                    continue
                note = _failure_note(found.kind, updated)
                if updated["status"] == _LOST:
                    event = _event(task["task_id"], task["agent_name"], _LOST, updated["run_id"], error=note)
                    messages.append(_notification_message(event))
                else:
                    messages.append(_status_notice_message(updated, note))
                continue
            if found is None:
                continue
            run, thread = found
            status = _task_status(run, thread)
            if status == task["status"] and run["run_id"] == task["run_id"]:
                continue
            records[task["task_id"]] = _observed(task, status, run["run_id"])
            if status != task["status"] and (event := _check_event(task, run, thread, status)):
                messages.append(_notification_message(event))
        update: dict[str, Any] = {"async_tasks": records} if records else {}
        if messages:
            update["messages"] = messages
        return update

    async def _aobserve_task(self, task: AsyncTask) -> tuple[Run, Thread | None] | _TaskCheckFailure | None:
        try:
            return await asyncio.wait_for(_aobserve(self._clients.get_async(task["agent_name"]), task), _PULL_TIMEOUT_SECONDS)
        except Exception as e:  # noqa: BLE001  # LangGraph SDK raises untyped errors, or it timed out; classified below
            kind = _classify_task_error(e)
            if kind == "other":
                logger.warning("Failed to check task %s", task["task_id"], exc_info=True)
                return None
            logger.warning("Failed to check task %s (%s)", task["task_id"], kind, exc_info=True)
            return _TaskCheckFailure(kind, e)

    @staticmethod
    def _record_notification(state: Mapping[str, Any]) -> dict[str, Any] | None:
        """When a task notification started this run, record the task's outcome so checks don't report it again.

        A notification from an earlier run that a queued follow-up replaced is rewritten
        instead, so the model doesn't take it as the task's outcome.
        """
        messages = state.get("messages") or []
        event = _notification_event(messages[-1]) if messages else None
        task = (state.get("async_tasks") or {}).get(event["task_id"]) if event else None
        if event is None or task is None:
            return None
        run_id = event.get("run_id", task["run_id"])
        if run_id in task.get("superseded_run_ids", []):
            # The copy keeps the message ID and `additional_kwargs`.
            return {"messages": [messages[-1].model_copy(update={"content": _superseded_notification_content(messages[-1], event)})]}
        # Answering a pause starts a new run, so a new run ID still counts while the task is unfinished.
        # An interrupting update cancels the old run before it can report.
        if run_id != task["run_id"] and task["status"] not in _UNFINISHED_STATUSES:
            return None
        return {"async_tasks": {task["task_id"]: _observed(task, event["status"], run_id)}}

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Update the system message to include async subagent instructions."""
        if self.system_prompt is not None:
            new_system_message = append_to_system_message(request.system_message, self.system_prompt)
            return handler(request.override(system_message=new_system_message))
        return handler(request)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """(async) Update the system message to include async subagent instructions."""
        if self.system_prompt is not None:
            new_system_message = append_to_system_message(request.system_message, self.system_prompt)
            return await handler(request.override(system_message=new_system_message))
        return await handler(request)
