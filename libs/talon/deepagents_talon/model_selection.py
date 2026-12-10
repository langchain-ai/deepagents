"""Per-chat model selection behind the `/model` command.

Talon is an experimental runtime and is subject to change or removal at any time.

A chat's choice travels to the runtime on each `AgentRequest`. The runtime turns
it into a chat model the first time any chat picks it, keeps that model for
later turns, and binds it for the turn; `ModelSelectionMiddleware` then swaps it
into every main-agent model call, so switching never recompiles the graph.

Swapping the model is not enough on its own. Deep Agents runs its summarizer
ahead of custom middleware, so it would size the context against the startup
model. `SelectedModelSummarization` takes over the summarizer's slot, the way
`deepagents-code` does for its `/model`, so a switch brings the selected model's
context budget and compaction thresholds with it.

Which models may be chosen is discovered rather than configured: the tool-calling
models that installed LangChain provider packages advertise, limited to
providers whose credentials are set in Talon's own environment. Chat input is
untrusted, so a requested model must match that catalog exactly before anything
is built from it.
"""

from __future__ import annotations

import contextvars
import logging
import re
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

import httpx
from deepagents.middleware.summarization import (
    DEEPAGENTS_DEFAULT_SUMMARY_PROMPT,
    SUMMARIZATION_EVENT_KEY,
    SUMMARIZATION_SESSION_ID_KEY,
    SummarizationMiddleware,
    SummarizationState,
    _cutoff_message_id,
    compute_summarization_defaults,
)
from langchain.agents.middleware.internal_call_transformer import internal_call_metadata
from langchain.agents.middleware.types import (
    AgentMiddleware,
    ExtendedModelResponse,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables.config import ensure_config, merge_configs, var_child_runnable_config
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphBubbleUp

from deepagents_code.model_config import (
    LANGSMITH_GATEWAY_API_KEY_ENV,
    LANGSMITH_GATEWAY_ENV,
    get_available_models,
    get_credential_env_var,
    is_langsmith_gateway_host,
)
from deepagents_talon.background import _IN_SUBAGENT
from deepagents_talon.effort import ACTIVE_EFFORT
from deepagents_talon.planner import SKIP_GOALS_MESSAGE

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence

    from deepagents.backends.protocol import BackendProtocol
    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig

    from deepagents_talon.mcp_middleware import DeferredMCPMiddleware

logger = logging.getLogger(__name__)

ACTIVE_MODEL: contextvars.ContextVar[BaseChatModel | None] = contextvars.ContextVar(
    "talon_active_model",
    default=None,
)
"""Model the current turn's chat selected, or `None` to keep the graph's default."""


class UnknownModelError(ValueError):
    """Requested model is not in the discovered catalog."""


_GATEWAY_MODEL_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*\Z")


def gateway_connection(env: Mapping[str, str]) -> tuple[str, str] | None:
    """Return the authenticated unified gateway endpoint, if configured."""
    gateway = env.get(LANGSMITH_GATEWAY_ENV, "")
    gateway_on = bool(gateway) and gateway.lower() not in {"false", "0", "no"}
    if base_url := env.get("OPENAI_BASE_URL"):
        key = env.get("OPENAI_API_KEY", "") or (
            env.get(LANGSMITH_GATEWAY_API_KEY_ENV, "") if gateway_on else ""
        )
    elif gateway_on:
        base = (
            "https://gateway.smith.langchain.com"
            if gateway.lower() in {"true", "1", "yes"}
            else gateway.rstrip("/")
        )
        base_url = f"{base}/v1"
        key = env.get(LANGSMITH_GATEWAY_API_KEY_ENV) or env.get("LANGSMITH_API_KEY", "")
    else:
        return None
    try:
        parsed = urlsplit(base_url.rstrip("/"))
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "https"
        or port not in (None, 443)
        or parsed.username
        or parsed.password
        or not is_langsmith_gateway_host(parsed.hostname)
        or parsed.path != "/v1"
        or parsed.query
        or parsed.fragment
        or not key.strip()
    ):
        return None
    return f"https://{parsed.hostname}/v1", key


def _gateway_models(env: Mapping[str, str]) -> list[str]:
    if (connection := gateway_connection(env)) is None:
        return []
    base_url, key = connection
    with httpx.Client(timeout=5.0, follow_redirects=False) as client:
        response = client.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        response.raise_for_status()
        data = response.json()
    if (
        not isinstance(data, dict)
        or data.get("object") != "list"
        or not isinstance(data.get("data"), list)
    ):
        msg = "Invalid gateway model catalog"
        raise ValueError(msg)
    return [
        identifier
        for item in data["data"]
        if isinstance(item, dict)
        and isinstance(identifier := item.get("id"), str)
        and _GATEWAY_MODEL_ID.fullmatch(identifier)
        and (
            "supported_endpoints" not in item
            or "/v1/chat/completions" in item["supported_endpoints"]
        )
    ]


def discover_models(env: Mapping[str, str]) -> dict[str, list[str]]:
    """List the models each credentialed provider offers.

    Native models come from `deepagents-code`; configured gateway models come
    from its unified endpoint. Credentials are checked against `env` alone: a
    key only in `dcode`'s store cannot build Talon's models.

    Args:
        env: Environment Talon's models are built from.

    Returns:
        Model names keyed by provider, for providers with credentials set.
    """
    catalog: dict[str, list[str]] = {}
    for provider, models in get_available_models().items():
        variable = get_credential_env_var(provider)
        if variable and env.get(variable, "").strip():
            catalog[provider] = list(models)
    for identifier in _gateway_models(env):
        if identifier not in catalog.setdefault("openai", []):
            catalog["openai"].append(identifier)
    return catalog


class ModelSelection:
    """Catalog of selectable models and a cache of the ones already built.

    Args:
        default: Model spec the graph was built with. Always selectable, and
            never rebuilt, because selecting it means making no override.
        build: Builds a chat model from a `provider:model` spec.
        discover: Returns the selectable models keyed by provider.
    """

    def __init__(
        self,
        default: str,
        *,
        build: Callable[[str], BaseChatModel],
        discover: Callable[[], Mapping[str, Sequence[str]]],
    ) -> None:
        """Initialize without discovering or building anything."""
        self.default = default
        self._build = build
        self._discover = discover
        self._models: dict[str, BaseChatModel] = {}
        self._lock = threading.Lock()

    def catalog(self) -> dict[str, list[str]]:
        """Return the selectable models keyed by provider.

        Returns:
            The discovered catalog, with the default model included.
        """
        catalog = {provider: list(models) for provider, models in self._discover().items()}
        provider, _, name = self.default.partition(":")
        if name and name not in catalog.setdefault(provider, []):
            catalog[provider].append(name)
        return catalog

    def allows(self, spec: str) -> bool:
        """Report whether `spec` names a selectable model exactly.

        Args:
            spec: Requested `provider:model` spec.

        Returns:
            Whether the spec is the default or appears in the catalog.
        """
        if spec == self.default:
            return True
        provider, separator, name = spec.partition(":")
        return bool(separator) and name in self.catalog().get(provider, ())

    def resolve(self, spec: str) -> BaseChatModel | None:
        """Return the chat model for `spec`, building it on first use.

        Blocking: discovery reads provider profile data and building a model may
        import its provider package, so async callers run this in a thread.

        Args:
            spec: Requested `provider:model` spec.

        Returns:
            The built model, or `None` for the default model.

        Raises:
            UnknownModelError: If `spec` is not a selectable model.
        """
        if spec == self.default:
            return None
        if not self.allows(spec):
            msg = "Requested model is not available"
            raise UnknownModelError(msg)
        with self._lock:
            model = self._models.get(spec)
            if model is None:
                model = self._models[spec] = self._build(spec)
        return model


class ModelSelectionMiddleware(AgentMiddleware[Any, Any, Any]):
    """Swap the turn's selected model into each main-agent model call.

    It is installed outermost, so everything inside it — prompt caching
    included — sees the selected model rather than the one the graph was built
    with.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Call the model the turn selected.

        Returns:
            The handler's response for the selected model.
        """
        return handler(_selected(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Call the model the turn selected.

        Returns:
            The handler's response for the selected model.
        """
        return await handler(_selected(request))


def _selected(request: ModelRequest[Any]) -> ModelRequest[Any]:
    model = ACTIVE_MODEL.get()
    if model is not None:
        request = request.override(model=model)
    if not _IN_SUBAGENT.get() and (settings := ACTIVE_EFFORT.get()):
        request = _with_effort(request, settings)
    return request


def _with_effort(request: ModelRequest[Any], settings: Mapping[str, Any]) -> ModelRequest[Any]:
    merged = {**request.model_settings, **settings}
    if "extra_body" in settings:
        previous = request.model_settings.get("extra_body") or {}
        merged["extra_body"] = {**previous, **settings["extra_body"]}
        if "thinking" in settings["extra_body"]:
            merged["extra_body"]["thinking"] = {
                **previous.get("thinking", {}),
                **settings["extra_body"]["thinking"],
            }
    return request.override(model_settings=merged)


def _summarization_middleware(
    model: BaseChatModel, backend: BackendProtocol
) -> SummarizationMiddleware:
    profile = getattr(model, "profile", None)
    limit = profile.get("max_input_tokens") if isinstance(profile, dict) else None
    trim = (
        max(1, limit * 4 // 5)
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
        else 4_000
    )
    defaults = compute_summarization_defaults(model)
    return _PromptSharingSummarization(
        model=model,
        backend=backend,
        trigger=defaults["trigger"],
        keep=defaults["keep"],
        trim_tokens_to_summarize=trim,
        truncate_args_settings=defaults["truncate_args_settings"],
    )


_SUMMARIZED_CALL: contextvars.ContextVar[tuple[ModelRequest[Any], Callable[..., Any]] | None] = (
    contextvars.ContextVar("talon_summarized_call", default=None)
)
"""Model call the summarizer is compacting for, with the handler that sends it."""

_FORK_PROMPT = (
    "Pause the task for this one reply: the conversation above is about to be replaced "
    "by a summary, and you write that summary now. Do not call any tools. Reply with "
    "only the summary.\n\n"
) + DEEPAGENTS_DEFAULT_SUMMARY_PROMPT.format(messages="Every message above this one.")


_FORK_FAILED = "Prompt-sharing summary failed; summarizing standalone."


class _PromptSharingSummarization(SummarizationMiddleware):
    """Write the summary as a continuation of the agent's own prompt.

    A standalone summary prompt shares no prefix with the agent's calls, so
    providers bill the whole history again at full input price. Sending the
    summary request through the agent's handler keeps its system prompt, tools,
    and history ahead of the summary instructions, so prompt caching covers them.
    If that call fails or does not return plain text, the standalone summary runs.
    """

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Remember the call being compacted for, then summarize as usual.

        Returns:
            The handler's response.
        """
        token = _SUMMARIZED_CALL.set((request, handler))
        try:
            return super().wrap_model_call(request, handler)
        finally:
            _SUMMARIZED_CALL.reset(token)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Remember the call being compacted for, then summarize as usual.

        Returns:
            The handler's response.
        """
        token = _SUMMARIZED_CALL.set((request, handler))
        try:
            return await super().awrap_model_call(request, handler)
        finally:
            _SUMMARIZED_CALL.reset(token)

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        if (call := self._shared_prompt_call(messages_to_summarize)) is not None:
            fork, handler = call
            try:
                with _summary_call():
                    summary = _summary_text(handler(fork))
            except GraphBubbleUp:
                raise
            except Exception:  # noqa: BLE001  # the standalone summary below is the fallback
                logger.warning(_FORK_FAILED, exc_info=True)
                summary = None
            if summary:
                return summary
        return super()._create_summary(messages_to_summarize)

    async def _acreate_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        if (call := self._shared_prompt_call(messages_to_summarize)) is not None:
            fork, handler = call
            try:
                with _summary_call():
                    response = await handler(fork)
                summary = _summary_text(response)
            except GraphBubbleUp:
                raise
            except Exception:  # noqa: BLE001  # the standalone summary below is the fallback
                logger.warning(_FORK_FAILED, exc_info=True)
                summary = None
            if summary:
                return summary
        return await super()._acreate_summary(messages_to_summarize)

    def _shared_prompt_call(
        self, messages: list[AnyMessage]
    ) -> tuple[ModelRequest[Any], Callable[..., Any]] | None:
        """Return the summary request that shares the agent's prompt, if it fits the model."""
        if (call := _SUMMARIZED_CALL.get()) is None or not messages:
            return None
        request, handler = call
        fork = request.override(messages=[*messages, HumanMessage(content=_FORK_PROMPT)])
        tokens = self._count_tokens(fork.messages, fork.system_message, fork.tools)
        return None if self._over_budget(fork, tokens) else (fork, handler)


@contextmanager
def _summary_call() -> Generator[None]:
    """Tag the model call as an internal summary, so it is neither streamed nor kept.

    Planner goals are left out, so the summary instructions stay the model's last input.
    """
    extra: RunnableConfig = {
        "metadata": {"lc_source": "summarization", **internal_call_metadata()},
        "tags": [TAG_NOSTREAM],
    }
    token = var_child_runnable_config.set(merge_configs(ensure_config(), extra))
    goals = SKIP_GOALS_MESSAGE.set(True)
    try:
        yield
    finally:
        SKIP_GOALS_MESSAGE.reset(goals)
        var_child_runnable_config.reset(token)


def _summary_text(response: ModelResponse[Any] | ExtendedModelResponse[Any]) -> str | None:
    if isinstance(response, ExtendedModelResponse):
        response = response.model_response
    message = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
    if message is None or message.tool_calls:
        return None
    return message.text.strip() or None


class SelectedModelSummarization(AgentMiddleware[Any, Any, Any]):
    """Summarize against the turn's selected model rather than the startup model.

    It reports the Deep Agents summarizer's name, so `create_deep_agent` puts it
    in that summarizer's slot, ahead of custom middleware. Each selected model
    gets its own summarizer, built the first time it is needed, whose trigger
    thresholds follow that model's profile. The request's model is swapped before
    delegating, because the summarizer checks the input budget against
    `request.model`.

    Delegated subagents keep the startup summarizer: Deep Agents hands this
    middleware to its general-purpose subagent too, and that subagent still calls
    the startup model.

    Args:
        startup: Returns the startup model the default summarizer sizes against.
            Called on first use, so building the graph builds no model.
        backend: Backend the summarizer offloads evicted history to.
        deferred: Main-agent tool selection used to estimate request size.
    """

    state_schema = SummarizationState
    trace_policy = SummarizationMiddleware.trace_policy

    def __init__(
        self,
        startup: Callable[[], BaseChatModel],
        backend: BackendProtocol,
        *,
        deferred: DeferredMCPMiddleware | None = None,
    ) -> None:
        """Keep what summarizers need; each is built the first time a turn needs it."""
        self._deferred = deferred
        self._startup = startup
        self._backend = backend
        self._default: SummarizationMiddleware | None = None
        self._summarizers: dict[int, tuple[BaseChatModel, SummarizationMiddleware]] = {}
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        """Take over the Deep Agents summarizer's slot by sharing its name."""
        return SummarizationMiddleware.serialized_name

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Summarize, if needed, against the selected model's context budget.

        Returns:
            The handler's response.
        """
        summarizer, request = self._for_turn(request)
        return summarizer.wrap_model_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | ExtendedModelResponse[Any]:
        """Summarize, if needed, against the selected model's context budget.

        Returns:
            The handler's response.
        """
        summarizer, request = self._for_turn(request)
        if self._deferred is None or _IN_SUBAGENT.get():
            return await summarizer.awrap_model_call(request, handler)

        # Downstream middleware can narrow the catalog before discovery binds it.
        return await summarizer.awrap_model_call(
            self._deferred.bind_request(request, record=False),
            lambda compacted: handler(compacted.override(tools=request.tools)),
        )

    async def acompact(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """Summarize history older than the retention window outside a turn.

        Uses the same summarizer, retention policy, and history offload as
        automatic compaction, but ignores the trigger threshold.

        Args:
            state: Checkpointed main-agent state.

        Returns:
            The state update recording the new summary, or `None` when nothing
                falls outside the retention window or the history could not be saved.
        """
        # Deep Agents compacts only inside a model call, so this repeats its in-turn steps.
        s = self._summarizer(ACTIVE_MODEL.get())
        messages = list(state.get("messages") or [])
        event = state.get(SUMMARIZATION_EVENT_KEY)
        effective = s._apply_event_to_messages(messages, event)  # noqa: SLF001
        cutoff = s._determine_cutoff_index(effective)  # noqa: SLF001
        # With a prior event, effective[0] is the old summary; resummarizing it alone gains nothing.
        if cutoff <= (0 if event is None else 1):
            return None
        session_id, create = s._resolve_session_id(state)  # noqa: SLF001
        to_summarize, _ = s._partition_messages(effective, cutoff)  # noqa: SLF001
        to_summarize, failed = await s._aoffload_inline_media(s._backend, to_summarize)  # noqa: SLF001
        if failed:
            return None
        summary = await s._acreate_summary(to_summarize)  # noqa: SLF001
        path = await s._aoffload_to_backend(s._backend, to_summarize, session_id, create=create)  # noqa: SLF001
        # Optional compaction must not hide history it could not save.
        if path is None:
            return None
        state_cutoff = s._compute_state_cutoff(event, cutoff, messages)  # noqa: SLF001
        return {
            SUMMARIZATION_EVENT_KEY: {
                "cutoff_index": state_cutoff,
                "cutoff_message_id": _cutoff_message_id(messages, state_cutoff),
                "summary_message": s._build_new_messages_with_path(summary, path)[0],  # noqa: SLF001
                "file_path": path,
                "created_at_index": len(messages),
            },
            SUMMARIZATION_SESSION_ID_KEY: session_id,
        }

    def _for_turn(
        self, request: ModelRequest[Any]
    ) -> tuple[SummarizationMiddleware, ModelRequest[Any]]:
        model = None if _IN_SUBAGENT.get() else ACTIVE_MODEL.get()
        summarizer = self._summarizer(model)
        return summarizer, request if model is None else request.override(model=model)

    def _summarizer(self, model: BaseChatModel | None) -> SummarizationMiddleware:
        with self._lock:
            if model is None:
                if self._default is None:
                    self._default = _summarization_middleware(self._startup(), self._backend)
                return self._default
            cached = self._summarizers.get(id(model))
            if cached is None or cached[0] is not model:
                cached = (model, _summarization_middleware(model, self._backend))
                self._summarizers[id(model)] = cached
            return cached[1]
