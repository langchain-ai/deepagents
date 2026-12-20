"""`CodeInterpreterMiddleware`: exposes a sandboxed JavaScript REPL tool."""

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable, Collection, Mapping
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, cast

from deepagents.backends import BackendConsumer, StateBackend
from deepagents.backends.protocol import BackendProtocol
from deepagents.middleware._utils import append_to_system_message
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    ResponseT,
    TracePolicy,
    omit_payload,
)
from langchain.tools import BaseTool, ToolRuntime
from langchain_core._api import beta
from langchain_core.callbacks import BaseCallbackManager
from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.runnables.config import patch_config
from langchain_core.tools import StructuredTool
from langgraph.channels import DeltaChannel
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

if TYPE_CHECKING:
    from langgraph.runtime import Runtime

from langchain_quickjs._format import _truncate, format_outcome
from langchain_quickjs._freeform import (
    as_code_calls,
    as_custom_tool,
    offers_custom_tool,
    with_custom_calls,
    with_custom_tool,
    without_custom_calls,
)
from langchain_quickjs._prompt import (
    FS_SYSTEM_PROMPT,
    render_eval_tool_code_doc,
    render_eval_tool_description,
    render_repl_system_prompt,
    render_subagent_system_prompt,
)
from langchain_quickjs._ptc import (
    PTCOption,
    filter_tools_for_ptc,
    render_ptc_prompt,
)
from langchain_quickjs._repl import (
    _DEFAULT_MAX_SUBAGENT_CONCURRENCY,
    _REGISTRY,
    EvalOutcome,
    PersistenceMode,
    _PTCBindings,
    _Slot,
    _SlotConfig,
    _SnapshotRestoreError,
)
from langchain_quickjs._snapshot import (
    encode_snapshot,
    normalize_signing_key,
    replay_snapshot_chain,
    sign_snapshot,
    verify_snapshot,
)
from langchain_quickjs._subagent import find_subagent_task_tool

logger = logging.getLogger(__name__)

_DEFAULT_MEMORY_LIMIT = 64 * 1024 * 1024
_DEFAULT_TIMEOUT = 5.0
_DEFAULT_MAX_PTC_CALLS = 256
_DEFAULT_MAX_RESULT_CHARS = 40_000
_DEFAULT_TOOL_NAME = "eval"
_MAX_STRAY_KEYS_CHARS = 200
_STRAY_KEYS_MESSAGE = (
    "The call also passed unexpected argument(s) {keys}, which usually means "
    'an unescaped `"` ended this string early. Escape double quotes inside '
    "the code. The code was not run."
)


class REPLState(AgentState):
    """State schema for `CodeInterpreterMiddleware`."""

    _quickjs_slot_id: NotRequired[Annotated[str, PrivateStateAttr]]
    _quickjs_snapshot_payload: NotRequired[
        Annotated[
            bytes,
            DeltaChannel(replay_snapshot_chain),
            PrivateStateAttr,
        ]
    ]
    _quickjs_snapshot_hmac: NotRequired[Annotated[bytes, PrivateStateAttr]]


class EvalSchema(BaseModel):
    """Input schema for the `eval` tool."""

    code: str = Field(
        description=(
            "JavaScript expression or statement(s) to evaluate. "
            "No network/real-clock access."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_unexpected_keys(cls, data: Any) -> Any:
        """Reject keys other than `code`, which usually mean `code` was cut short.

        The error sits at `code`: `ToolNode` leaves errors without a field
        location out of the message the model sees.
        """
        # Without `code`, the "missing field" error is the accurate one.
        if not isinstance(data, dict) or "code" not in data:
            return data
        # `ToolNode` adds the injected `runtime` to the arguments it validates.
        stray = [k for k in data if k not in cls.model_fields and k != "runtime"]
        if not stray:
            return data
        keys = _truncate(", ".join(f"`{k}`" for k in stray), _MAX_STRAY_KEYS_CHARS)
        error = PydanticCustomError(
            "unexpected_argument", _STRAY_KEYS_MESSAGE, {"keys": keys}
        )
        raise ValidationError.from_exception_data(
            cls.__name__,
            [{"type": error, "loc": ("code",), "input": {k: data[k] for k in stray}}],
        )


def _resolve_mode(
    *,
    mode: str | None,
) -> PersistenceMode:
    """Normalize persistence mode and enforce invariant constraints."""
    match mode:
        case None | "thread":
            return "thread"
        case "turn":
            return "turn"
        case "call":
            return "call"
        case _:
            msg = "`mode` must be one of 'thread', 'turn', or 'call'."
            raise ValueError(msg)


def _new_slot_id() -> str:
    """Create a private interpreter slot id."""
    return f"qjs_{uuid.uuid4().hex}"


@beta()
class CodeInterpreterMiddleware(
    AgentMiddleware[REPLState, ContextT, ResponseT], BackendConsumer
):
    """Middleware exposing a JS REPL to the agent.

    Each LangGraph thread gets its own QuickJS slot (worker + runtime +
    context), so globals from one conversation cannot leak into another.

    !!! danger "`fs` bypasses file permissions and approvals"

        With `fs` set, code the model writes can read, write, and delete
        anything the backend can reach. `fs` calls the backend directly, so
        `FilesystemMiddleware` permission rules, `create_deep_agent`
        `permissions`, and `interrupt_on` approval do not apply to it. On a
        `FilesystemBackend` with `virtual_mode=False`, or a local shell
        backend, that is the host's filesystem. Enable `fs` only for trusted
        use or with a backend sandboxed to files the agent may change.

    Args:
        memory_limit: Bytes the QuickJS heap may use. Shared across all
            contexts under the same Runtime. Default 64 MiB.
        timeout: Per-call timeout in seconds. Applied to every
            `eval` on every context. `None` disables the deadline. Default 5.

            !!! warning

                This budget measures QuickJS VM execution time, not Python
                wall-clock time. Time spent outside the VM (notably while
                awaiting `tools.*` host calls which run as Python coroutines)
                is not counted against it. A slow or blocking host call can
                therefore stall an `eval` for longer than `timeout` seconds, so
                do not rely on it to bound total wall-clock duration.

            !!! warning

                Avoid `timeout=None` unless absolutely needed: a runaway `eval`
                then runs forever, and asyncio cancellation cannot stop it.
                Only use it with an external limit that can, such as a
                process kill or workflow timeout.
        max_ptc_calls: Maximum number of `tools.*` bridge calls allowed
            during one `eval` execution. Exceeding this budget throws
            from the host-function bridge before invoking the tool.
            Uncaught overflows surface as `PTCCallBudgetExceeded`.
            `None` disables the budget (unsafe for untrusted prompts;
            enables PTC-call DoS patterns). Default 256.

            !!! warning

                Setting `max_ptc_calls=None` disables the call budget and can allow
                unbounded PTC host-call loops (DoS risk). Only disable in trusted
                environments.

        tool_name: Name of the tool exposed to the model. Default `eval`.
        max_result_chars: Result and stdout blocks are independently
            truncated to this many characters before being sent back to
            the model. Console buffering is also bounded to this value
            during collection. Default 40000.
        capture_console: If `True`, install a `console` object that
            buffers `console.log/warn/error` calls and emits them in
            `<stdout>` blocks alongside the result. Default `True`.
        subagents: If `True`, expose the top-level `task(...)`
            JavaScript API when the current agent has a Deep Agents `task`
            tool. Set to `False` to require subagent dispatch through the
            normal parent `task` tool path instead.

            !!! warning
                `task(...)` calls run inside an already-approved `eval`
                invocation and do not trigger parent-level `interrupt_on` /
                HITL approval per dispatch. Gate the `eval` tool itself, add
                approval middleware inside subagent specs, or set
                `subagents=False` if per-dispatch parent approval is required.
        max_subagent_concurrency: Positive integer limiting simultaneous `task()`
            calls per REPL, defaulting to 32. Excess calls wait for capacity.
            Higher values increase memory use, downstream load, and model cost;
            use external admission controls when increasing this limit.
            This is not a process-wide limit or a total dispatch budget.
        ptc: Programmatic tool calling — expose agent tools inside the
            REPL as `tools.<camelCase>(input) => Promise<string>`. One
            `eval` call can then orchestrate many tool calls (loops,
            `Promise.all`, conditional branching). Accepts:

            - `None` (default) — disabled.
            - `list[str | BaseTool]` — allowlist entries may be:
              - `str` tool names, matched against the agent's toolset.
              - `BaseTool` instances, exposed directly even if not on
                the agent's tool list.

            Mixed lists are supported. Explicit `BaseTool` entries are
            considered first; then name-matched agent tools are added.
            Duplicate names are deduplicated.

            !!! warning
                PTC calls currently execute through the REPL bridge and
                do **not** go through the normal `ToolNode` path. As a
                result, `interrupt_on` / HITL approval workflows are not
                enforced per PTC-invoked tool call.

            The REPL's own tool is always excluded; a model asking for
            `tools.eval("...")` would recurse pointlessly.

            Tools with `extras["defer_loading"]` stay callable from code but
            are left out of the prompt's API reference until tool search
            finds them, and out of `Object.keys(tools)`.
            `ProviderToolSearchMiddleware` sets that flag per model call, so
            list it before this middleware.
        deferred_tools: Original tool names to omit from the PTC API reference
            and `Object.keys(tools)`, in addition to tools flagged with
            `extras["defer_loading"]`. This does not change which tools are
            callable from code. Accepts a
            collection or a callable evaluated with the current `ModelRequest`
            on each model call when PTC is enabled. Async callables require
            async agent execution.

            For tool search that hides tools without flagging them, list this
            middleware before the search middleware so it sees the full tool
            list. When the search catalog comes from a callable, reuse it in
            `deferred_tools`, mapping its returned tools to their `.name`s.
        fs: Backend for a Node-style `fs` global in code: `readFile`,
            `writeFile`, `readdir`, `access`, and `rm`, also under
            `fs.promises`. `None` (default) gives code no `fs`. `True` uses
            the backend `create_deep_agent` gives its file tools; with any
            other agent factory, pass the backend itself. One middleware
            instance with `fs=True` serves one agent's backend. `fs` reads
            UTF-8 text or base64, writes UTF-8 text, and has only async
            functions. A final value of `{type: "image", base64, mime_type}`
            shows the model the image. A file too big for the QuickJS heap
            (`memory_limit`) ends the eval with `MarshalError`.

            !!! danger
                `fs` calls the backend directly, not the file tools, so no
                permission rule or approval guards it: code can read, write,
                and delete anything the backend can reach. Leave `fs` unset
                for an agent that relies on `FilesystemMiddleware`
                permissions, `create_deep_agent` `permissions`, or
                `interrupt_on` for files. `fs=True` gives code the same reach
                as the agent's own backend.
        mode: REPL state persistence mode.
            - `"thread"`: state persists across calls and across turns.
            - `"turn"`: state persists across calls within a turn only.
            - `"call"`: each eval call runs in a fresh REPL.
            If omitted, defaults to `"thread"`
        max_snapshot_bytes: Maximum serialized snapshot payload size allowed
            in middleware state. If a snapshot exceeds this size, it is
            dropped (`_quickjs_snapshot_payload=None`). Defaults to
            `memory_limit`.
        snapshot_signing_key: Secret key (`str` or `bytes`) used to
            HMAC-sign persisted REPL snapshots. When set (and `mode="thread"`),
            each materialized snapshot is signed before it is written to the
            checkpointer and its signature is verified before restore. A
            snapshot whose signature is missing or does not match is rejected
            and discarded instead of executed.

            !!! warning

                When left unset, persisted snapshots are **not** integrity-checked.
                Set `snapshot_signing_key` to a high-entropy secret in any deployment
                where the checkpointer is not fully trusted. Use the same key across
                all processes that share a thread, and rotate it by starting fresh
                threads.

    Example:
        ```python
        from deepagents import create_deep_agent
        from langchain_quickjs import CodeInterpreterMiddleware

        agent = create_deep_agent(
            model="claude-sonnet-4-6",
            middleware=[CodeInterpreterMiddleware()],
        )
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    state_schema = REPLState

    def __init__(
        self,
        *,
        memory_limit: int = _DEFAULT_MEMORY_LIMIT,
        timeout: float | None = _DEFAULT_TIMEOUT,
        max_ptc_calls: int | None = _DEFAULT_MAX_PTC_CALLS,
        tool_name: str = _DEFAULT_TOOL_NAME,
        max_result_chars: int = _DEFAULT_MAX_RESULT_CHARS,
        capture_console: bool = True,
        subagents: bool = True,
        max_subagent_concurrency: int = _DEFAULT_MAX_SUBAGENT_CONCURRENCY,
        ptc: PTCOption | None = None,
        deferred_tools: Collection[str]
        | Callable[
            [ModelRequest[ContextT]], Collection[str] | Awaitable[Collection[str]]
        ]
        | None = None,
        fs: BackendProtocol | bool | None = None,
        mode: PersistenceMode | None = None,
        max_snapshot_bytes: int | None = None,
        snapshot_signing_key: str | bytes | None = None,
    ) -> None:
        """Initialize REPL middleware state and build the exposed eval tool."""
        super().__init__()
        if timeout is not None and not timeout > 0:
            msg = "`timeout` must be > 0 or None"
            raise ValueError(msg)
        if max_ptc_calls is not None and max_ptc_calls < 1:
            msg = "`max_ptc_calls` must be >= 1 or None"
            raise ValueError(msg)
        if max_snapshot_bytes is not None and max_snapshot_bytes < 1:
            msg = "`max_snapshot_bytes` must be >= 1 or None"
            raise ValueError(msg)
        if type(max_subagent_concurrency) is not int or max_subagent_concurrency < 1:
            msg = "`max_subagent_concurrency` must be a positive integer"
            raise ValueError(msg)
        self._memory_limit = memory_limit
        self._timeout = timeout
        self._max_ptc_calls = max_ptc_calls
        self._tool_name = tool_name
        self._max_result_chars = max_result_chars
        self._capture_console = capture_console
        self._subagents = subagents
        self._max_subagent_concurrency = max_subagent_concurrency
        self._ptc = ptc
        self._deferred_tools = deferred_tools
        self._fs_from_agent = fs is True
        self._fs = None if isinstance(fs, bool) else fs
        self._mode = _resolve_mode(mode=mode)
        self._max_snapshot_bytes = (
            memory_limit if max_snapshot_bytes is None else max_snapshot_bytes
        )
        self._snapshot_signing_key = (
            normalize_signing_key(snapshot_signing_key)
            if snapshot_signing_key is not None
            else None
        )
        self._slot_config = _SlotConfig(
            memory_limit=memory_limit,
            timeout=timeout,
            capture_console=capture_console,
            max_stdout_chars=max_result_chars,
            max_ptc_calls=max_ptc_calls,
            subagents_enabled=subagents,
            max_subagent_concurrency=max_subagent_concurrency,
        )
        self._registry = _REGISTRY
        self._memory_limit_mb = memory_limit // (1024 * 1024)
        self._base_prompt_cache: dict[bool, str] = {}
        self._ptc_tools_by_slot: dict[str, _PTCBindings] = {}
        self.tools: list[BaseTool] = [self._build_tool()]

    def _build_tool(self) -> BaseTool:
        tool_name = self._tool_name
        max_chars = self._max_result_chars
        middleware = self
        code_doc = render_eval_tool_code_doc(mode=self._mode)
        tool_description = render_eval_tool_description(
            mode=self._mode, files_attached=self._fs_enabled
        )

        def _make_tool_output(
            outcome: EvalOutcome,
            tool_call_id: str | None,
        ) -> ToolMessage:
            text = format_outcome(outcome, max_result_chars=max_chars)
            content: str | list[str | dict[str, Any]] = text
            if outcome.blocks is not None:
                content = [{"type": "text", "text": text}, *outcome.blocks]
            return ToolMessage(
                content=content,
                tool_call_id=tool_call_id,
                name=tool_name,
            )

        def _restore_error_output(
            exc: _SnapshotRestoreError, tool_call_id: str | None
        ) -> Command:
            return Command(
                update={
                    "messages": [
                        _make_tool_output(
                            EvalOutcome(
                                error_type=type(exc).__name__,
                                error_message=(
                                    "Failed to restore JavaScript state; "
                                    "saved state was cleared. "
                                    "The requested code was not executed."
                                ),
                            ),
                            tool_call_id,
                        )
                    ],
                    "_quickjs_snapshot_payload": None,
                    "_quickjs_snapshot_hmac": None,
                }
            )

        def _with_eval_callbacks(
            runtime: ToolRuntime[None, Any], callbacks: BaseCallbackManager | None
        ) -> ToolRuntime[None, Any]:
            # Parent PTC tool calls and `task()` subagents on the eval run, not
            # on the agent's tools step.
            return replace(
                runtime, config=patch_config(runtime.config, callbacks=callbacks)
            )

        def sync_eval(
            runtime: ToolRuntime[None, Any],
            code: Annotated[str, code_doc],
            callbacks: BaseCallbackManager | None = None,
        ) -> ToolMessage | Command:
            slot_id = middleware._slot_id(runtime.state)
            slot = middleware._registry.acquire(slot_id, middleware._slot_config)
            try:
                outcome = middleware._eval(
                    slot,
                    runtime.state,
                    code,
                    outer_runtime=_with_eval_callbacks(runtime, callbacks),
                    tools=middleware._tools_for_eval(slot_id),
                    fs=middleware._fs,
                )
            except _SnapshotRestoreError as exc:
                return _restore_error_output(exc, runtime.tool_call_id)
            finally:
                middleware._registry.release(slot)
            return _make_tool_output(outcome, runtime.tool_call_id)

        async def async_eval(
            runtime: ToolRuntime[None, Any],
            code: Annotated[str, code_doc],
            callbacks: BaseCallbackManager | None = None,
        ) -> ToolMessage | Command:
            slot_id = middleware._slot_id(runtime.state)
            slot = await middleware._registry.aacquire(slot_id, middleware._slot_config)
            try:
                outcome = await middleware._aeval(
                    slot,
                    runtime.state,
                    code,
                    outer_runtime=_with_eval_callbacks(runtime, callbacks),
                    tools=middleware._tools_for_eval(slot_id),
                    outer_loop=asyncio.get_running_loop(),
                    fs=middleware._fs,
                )
            except _SnapshotRestoreError as exc:
                return _restore_error_output(exc, runtime.tool_call_id)
            finally:
                middleware._registry.release(slot)
            return _make_tool_output(outcome, runtime.tool_call_id)

        return StructuredTool.from_function(
            name=tool_name,
            description=tool_description,
            func=sync_eval,
            coroutine=async_eval,
            infer_schema=False,
            args_schema=EvalSchema,
            metadata={"ls_code_input_language": "javascript"},
        )

    def _ptc_tool_names(self) -> set[str]:
        """Collect tool names from the PTC configuration."""
        names: set[str] = set()
        for entry in self._ptc or []:
            if isinstance(entry, str):
                names.add(entry)
            elif isinstance(entry, BaseTool):
                names.add(entry.name)
        return names

    def _tools_for_eval(self, slot_id: str) -> _PTCBindings | None:
        """Return current bindings without allocating an interpreter."""
        return self._ptc_tools_by_slot.get(slot_id) if self._ptc is not None else None

    def _eval(
        self, slot: _Slot, state: Mapping[str, object], code: str, **kwargs: Any
    ) -> EvalOutcome:
        """Run one eval on `slot`, applying the persistence mode around it."""
        if snapshot := self._snapshot_for_eval(state):
            slot.restore_snapshot(snapshot)
        return slot.eval_sync(code, close_context_after=self._mode == "call", **kwargs)

    async def _aeval(
        self, slot: _Slot, state: Mapping[str, object], code: str, **kwargs: Any
    ) -> EvalOutcome:
        """Async variant of `_eval`."""
        if snapshot := self._snapshot_for_eval(state):
            await slot.arestore_snapshot(snapshot)
        return await slot.eval_async(
            code, close_context_after=self._mode == "call", **kwargs
        )

    def _snapshot_for_eval(self, state: Mapping[str, object]) -> bytes | None:
        """Return authenticated thread state for lazy restoration."""
        payload = state.get("_quickjs_snapshot_payload")
        if (
            self._mode == "thread"
            and isinstance(payload, bytes)
            and payload
            and self._snapshot_authenticated(payload, state)
        ):
            return payload
        return None

    def _slot_id(self, state: Mapping[str, object]) -> str:
        """Return the private interpreter slot initialized by `before_agent`."""
        slot_id = state.get("_quickjs_slot_id")
        if isinstance(slot_id, str) and slot_id:
            return slot_id
        msg = (
            "QuickJS private state is missing `_quickjs_slot_id`; "
            "`CodeInterpreterMiddleware.before_agent` must run before eval."
        )
        raise ValueError(msg)

    def _slot_update_for_runtime(self) -> dict[str, str]:
        """Build a private state update with a fresh slot id when needed."""
        return {"_quickjs_slot_id": _new_slot_id()}

    def _snapshot_authenticated(
        self, payload: bytes, state: Mapping[str, object]
    ) -> bool:
        """Whether ``payload`` may be restored under the current signing policy.

        With a signing key configured, the materialized ``payload`` must carry a
        matching ``_quickjs_snapshot_hmac`` tag: a missing or
        mismatched tag means the snapshot was not produced by us, or was tampered
        with in the store, so it is rejected. With no key configured we cannot
        verify anything and fall back to the (unauthenticated) legacy behavior.
        """
        if self._snapshot_signing_key is None:
            return True
        slot_id = self._slot_id(state)
        # `_quickjs_snapshot_hmac` is `NotRequired`: an unsigned or legacy
        # snapshot has no tag, and a store adversary can strip it. Default to
        # `None` so a missing tag flows into `verify_snapshot` as a rejection
        # rather than raising `KeyError`.
        tag = state.get("_quickjs_snapshot_hmac")
        if isinstance(tag, bytes) and verify_snapshot(
            self._snapshot_signing_key, payload, slot_id, tag
        ):
            return True
        logger.warning(
            "Rejecting QuickJS snapshot for slot_id=%s: HMAC verification "
            "failed (missing or tampered signature). Snapshot will not be "
            "restored.",
            slot_id,
        )
        return False

    def before_agent(
        self,
        state: REPLState,
        runtime: "Runtime[ContextT]",  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """Assign a private slot and authenticate snapshots without creating a VM."""
        # Never runs on resume. Keep a live Context only if it still matches
        # the checkpoint's snapshot; one left by a run that died before
        # `after_agent`, or behind a retry or fork, is closed so the next eval
        # restores the snapshot. The slot's worker and Runtime stay warm.
        if slot_id := state.get("_quickjs_slot_id"):
            self._drop_slot_caches(slot_id)
            self._registry.close_context(
                slot_id, self._slot_config, keep_snapshot=self._snapshot_for_eval(state)
            )
        return self._prepare_slot(state)

    async def abefore_agent(
        self,
        state: REPLState,
        runtime: "Runtime[ContextT]",  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """Async variant of `before_agent`."""
        # See `before_agent`: any live Context here was left by a dead run.
        if slot_id := state.get("_quickjs_slot_id"):
            self._drop_slot_caches(slot_id)
            await self._registry.aclose_context(
                slot_id, self._slot_config, keep_snapshot=self._snapshot_for_eval(state)
            )
        return self._prepare_slot(state)

    def _drop_slot_caches(self, slot_id: str) -> None:
        self._ptc_tools_by_slot.pop(slot_id, None)

    def _prepare_slot(self, state: REPLState) -> dict[str, Any] | None:
        slot_id = state.get("_quickjs_slot_id")
        update: dict[str, Any] | None = None
        if not isinstance(slot_id, str) or not slot_id:
            update = self._slot_update_for_runtime()
            slot_id = update["_quickjs_slot_id"]
        if self._mode != "thread":
            return update
        payload = state.get("_quickjs_snapshot_payload")
        if not payload:
            return update
        if not self._snapshot_authenticated(
            payload, {**state, "_quickjs_slot_id": slot_id}
        ):
            return {
                **(update or {}),
                "_quickjs_snapshot_payload": None,
                "_quickjs_snapshot_hmac": None,
            }
        return update

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Inject the REPL's prompt; raise `TypeError` for async `deferred_tools`."""
        deferred = self._resolve_deferred_tools(request)
        if inspect.isawaitable(deferred):
            if inspect.iscoroutine(deferred):
                deferred.close()
            msg = "Async `deferred_tools` requires async execution (e.g. `ainvoke`)."
            raise TypeError(msg)
        prompt = self._prepare_for_call(request, deferred=deferred)
        if not offers_custom_tool(getattr(request, "model", None)):
            return handler(self._structured_request(request, prompt))
        response = handler(self._custom_tool_request(request, prompt))
        return as_code_calls(response, self._tool_name)

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[
            [ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]
        ],
    ) -> ModelResponse[ResponseT]:
        """(async) Inject the REPL's system-prompt snippet on every model call."""
        deferred = self._resolve_deferred_tools(request)
        if inspect.isawaitable(deferred):
            deferred = await cast("Awaitable[Collection[str]]", deferred)
        prompt = self._prepare_for_call(request, deferred=deferred)
        if not offers_custom_tool(getattr(request, "model", None)):
            return await handler(self._structured_request(request, prompt))
        response = await handler(self._custom_tool_request(request, prompt))
        return as_code_calls(response, self._tool_name)

    def _structured_request(
        self, request: ModelRequest[ContextT], prompt: str
    ) -> ModelRequest[ContextT]:
        return request.override(
            system_message=self._extend(request.system_message, prompt),
            messages=without_custom_calls(
                getattr(request, "messages", []), self._tool_name
            ),
        )

    def _custom_tool_request(
        self, request: ModelRequest[ContextT], prompt: str
    ) -> ModelRequest[ContextT]:
        """Offer the REPL tool as an OpenAI custom tool, so code is never escaped."""
        tools = with_custom_tool(request.tools, self._custom_tool)
        offered = any(tool is self._custom_tool for tool in tools)
        return request.override(
            system_message=self._extend(request.system_message, prompt),
            tools=tools,
            messages=with_custom_calls(
                getattr(request, "messages", []), self._tool_name, offered=offered
            ),
        )

    @cached_property
    def _custom_tool(self) -> BaseTool:
        return as_custom_tool(self.tools[0])

    def _resolve_deferred_tools(
        self, request: ModelRequest[ContextT]
    ) -> Collection[str] | Awaitable[Collection[str]]:
        deferred = self._deferred_tools
        if self._ptc is None or deferred is None:
            return ()
        if isinstance(deferred, Collection):
            return cast("Collection[str]", deferred)
        return deferred(request)

    def _base_prompt(self, *, ptc_attached: bool) -> str:
        """Return the base REPL system prompt, rendered lazily and memoized.

        The text depends only on construction-time config and `ptc_attached`,
        so it's computed on first use per boolean and cached. Avoids rendering
        the `tools.*` variant at all when PTC is disabled.
        """
        cached = self._base_prompt_cache.get(ptc_attached)
        if cached is None:
            cached = render_repl_system_prompt(
                tool_name=self._tool_name,
                timeout=self._timeout,
                memory_limit_mb=self._memory_limit_mb,
                max_result_chars=self._max_result_chars,
                mode=self._mode,
                ptc_attached=ptc_attached,
                files_attached=self._fs_enabled,
                capture_console=self._capture_console,
            )
            self._base_prompt_cache[ptc_attached] = cached
        return cached

    def _prepare_for_call(
        self, request: ModelRequest[ContextT], *, deferred: Collection[str] = ()
    ) -> str:
        """Cache live PTC bindings and return the prompt addendum.

        Called from both sync and async model-call wrappers. Reads the
        live tool list off the request (middlewares upstream may have
        filtered it) and renders matching API-reference text without creating a VM.
        """
        if self._fs_from_agent and self._fs is None:
            msg = (
                "CodeInterpreterMiddleware(fs=True) has no backend: build the agent "
                "with create_deep_agent, or pass the backend as fs."
            )
            raise ValueError(msg)
        # Provider tool specs (e.g. a tool search tool) are dicts; skip them.
        request_tools = [
            tool
            for tool in getattr(request, "tools", []) or []
            if isinstance(tool, BaseTool)
        ]

        subagent_section = ""
        if self._subagents and find_subagent_task_tool(request_tools) is not None:
            subagent_section = render_subagent_system_prompt(
                mode=self._mode,
                tool_name=self._tool_name,
                max_subagent_concurrency=self._max_subagent_concurrency,
                files_attached=self._fs_enabled,
            )

        if self._ptc is None:
            return self._with_fs(
                self._base_prompt(ptc_attached=False) + subagent_section
            )

        exposed = filter_tools_for_ptc(
            request_tools,
            self._ptc,
            self_tool_name=self._tool_name,
        )
        prompt = self._base_prompt(ptc_attached=bool(exposed)) + subagent_section
        slot_id = self._slot_id(getattr(request, "state", {}))
        exposed_tools = tuple(exposed)
        flagged = frozenset(
            tool.name
            for tool in (*request_tools, *exposed_tools)
            if (tool.extras or {}).get("defer_loading") is True
        )
        hidden = flagged.union(deferred)
        self._ptc_tools_by_slot[slot_id] = _PTCBindings(exposed_tools, hidden)
        return self._with_fs(
            prompt
            + render_ptc_prompt(
                exposed_tools,
                tool_name=self._tool_name,
                deferred=hidden,
            )
        )

    def _with_fs(self, prompt: str) -> str:
        if not self._fs_enabled:
            return prompt
        return prompt.rstrip("\n") + FS_SYSTEM_PROMPT

    @property
    def _fs_enabled(self) -> bool:
        return self._fs_from_agent or self._fs is not None

    def bind_backend(self, backend: BackendProtocol) -> None:
        """Use the agent's backend for `fs=True`; `create_deep_agent` calls this."""
        if not self._fs_from_agent:
            return
        # Every `StateBackend` reads the running graph's own state, so any two
        # are interchangeable; other backends must be the same object.
        interchangeable = type(self._fs) is type(backend) is StateBackend
        if self._fs is not None and self._fs is not backend and not interchangeable:
            msg = (
                "This CodeInterpreterMiddleware(fs=True) already serves another "
                "agent's backend; create one middleware per agent."
            )
            raise ValueError(msg)
        self._fs = backend

    def _extend(
        self, system_message: SystemMessage | None, prompt: str
    ) -> SystemMessage:
        return append_to_system_message(system_message, prompt)

    def _snapshot_update(
        self, *, payload: bytes, prior: bytes, slot_id: str
    ) -> dict[str, Any]:
        """Build a patch-chain state update for a fresh snapshot ``payload``."""
        size = len(payload)
        if size > self._max_snapshot_bytes:
            logger.warning(
                (
                    "Dropping QuickJS snapshot for slot_id=%s "
                    "(size=%d bytes exceeds max_snapshot_bytes=%d)"
                ),
                slot_id,
                size,
                self._max_snapshot_bytes,
            )
            # Clear the stale signature too, so a dropped snapshot cannot leave a
            # tag that would later authenticate a mismatched payload.
            return {"_quickjs_snapshot_payload": None, "_quickjs_snapshot_hmac": None}
        # Sign the full payload *before* `encode_snapshot` folds it into a
        # `bsdiff` patch record. Restore recomputes the tag over the bytes the
        # patch chain replays back to, so the signature authenticates the
        # reconstructed snapshot rather than any single delta.
        update: dict[str, Any] = {
            "_quickjs_snapshot_payload": encode_snapshot(payload, prior)
        }
        if self._snapshot_signing_key is not None:
            update["_quickjs_snapshot_hmac"] = sign_snapshot(
                self._snapshot_signing_key, payload, slot_id
            )
        return update

    def after_agent(
        self,
        state: REPLState,
        runtime: "Runtime[ContextT]",  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """Snapshot REPL state, keeping the Context warm (`thread`), or close it."""
        slot_id = self._slot_id(state)
        self._drop_slot_caches(slot_id)
        if self._mode != "thread":
            self._registry.close_context(slot_id, self._slot_config)
            return None
        slot = self._registry.lease_if_exists(slot_id, self._slot_config)
        if slot is None:
            return None
        prior = state.get("_quickjs_snapshot_payload") or b""
        update: dict[str, Any] | None
        try:
            payload = slot.create_snapshot()
            update = (
                None
                if payload is None
                else self._snapshot_update(
                    payload=payload, prior=prior, slot_id=slot_id
                )
            )
        except Exception:  # noqa: BLE001  # best-effort snapshot path
            logger.warning(
                "Failed to create QuickJS snapshot for slot_id=%s",
                slot_id,
                exc_info=True,
            )
            update = {"_quickjs_snapshot_payload": None, "_quickjs_snapshot_hmac": None}
        finally:
            self._registry.release(slot)
        return update

    async def aafter_agent(
        self,
        state: REPLState,
        runtime: "Runtime[ContextT]",  # noqa: ARG002
    ) -> dict[str, Any] | None:
        """Async variant of `after_agent`."""
        slot_id = self._slot_id(state)
        self._drop_slot_caches(slot_id)
        if self._mode != "thread":
            await self._registry.aclose_context(slot_id, self._slot_config)
            return None
        slot = self._registry.lease_if_exists(slot_id, self._slot_config)
        if slot is None:
            return None
        prior = state.get("_quickjs_snapshot_payload") or b""
        update: dict[str, Any] | None
        try:
            payload = await slot.acreate_snapshot()
            update = (
                None
                if payload is None
                else self._snapshot_update(
                    payload=payload, prior=prior, slot_id=slot_id
                )
            )
        except Exception:  # noqa: BLE001  # best-effort snapshot path
            logger.warning(
                "Failed to create QuickJS snapshot for slot_id=%s",
                slot_id,
                exc_info=True,
            )
            update = {"_quickjs_snapshot_payload": None, "_quickjs_snapshot_hmac": None}
        finally:
            self._registry.release(slot)
        return update
