"""Discovery of MCP tools through native search or client-side dispatch."""

from __future__ import annotations

import logging
import re
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypedDict
from urllib.parse import urlparse

from langchain.agents.middleware import ProviderToolSearchMiddleware
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool
from langgraph.types import Command

if TYPE_CHECKING:
    from collections.abc import (
        Awaitable,
        Callable,
        Collection,
        Iterator,
        Mapping,
        Sequence,
    )

logger = logging.getLogger(__name__)

TOOL_SEARCH_STATE_KEY = "_tool_search"
"""Private state channel holding the latest request's `ToolSearchSummary`."""

ToolSearchMode = Literal["native", "dispatch", "eager"]
"""How a request exposed MCP tools.

`native` defers them behind provider search, `dispatch` hides them behind the
client-side `search_tools` and `call_tool` tools, and `eager` sends them in full.
"""


class ToolSearchSummary(TypedDict):
    """How the latest model request exposed MCP tools."""

    mode: ToolSearchMode
    """How the request exposed MCP tools."""

    sent: int
    """Tool definitions the model saw in full, including the provider search tool."""

    deferred: int
    """MCP tools the model could find on demand instead of seeing up front."""

    provider: NotRequired[Literal["openai", "anthropic"]]
    """Provider whose native search deferred the tools; set only in `native` mode."""


class ToolSearchState(AgentState):
    """Agent state carrying the latest `ToolSearchSummary`."""

    _tool_search: Annotated[NotRequired[ToolSearchSummary], PrivateStateAttr]


def read_tool_search_summary(values: Mapping[str, Any]) -> ToolSearchSummary | None:
    """Return a well-formed summary from thread state values, if present."""
    raw = values.get(TOOL_SEARCH_STATE_KEY)
    modes = {"native", "dispatch", "eager"}
    if not isinstance(raw, dict) or raw.get("mode") not in modes:
        return None
    sent, deferred = raw.get("sent"), raw.get("deferred")
    if not all(type(n) is int and n >= 0 for n in (sent, deferred)):
        return None
    summary = ToolSearchSummary(mode=raw["mode"], sent=sent, deferred=deferred)
    if raw["mode"] == "native" and raw.get("provider") in {"openai", "anthropic"}:
        summary["provider"] = raw["provider"]
    return summary


def format_tool_search_summary(summary: ToolSearchSummary) -> str:
    """Describe a summary in one short line for the TUI, after a "Tools:" label.

    Returns:
        Text such as "19 sent in full, 137 MCP deferred (native tool search)".
    """
    if summary["mode"] != "eager":
        how = "native" if summary["mode"] == "native" else "client-side"
        return (
            f"{summary['sent']} sent in full, "
            f"{summary['deferred']} MCP deferred ({how} tool search)"
        )
    return f"{summary['sent']} sent in full (no MCP tool search)"


@contextmanager
def _trace_metadata(summary: ToolSearchSummary) -> Iterator[None]:
    """Add the summary to the metadata of model runs started in this block."""
    from langsmith.run_helpers import get_tracing_context, tracing_context

    context = get_tracing_context()
    metadata = {
        **(context.get("metadata") or {}),
        "mcp_tool_search": summary["mode"],
        "tools_sent": summary["sent"],
        "mcp_tools_deferred": summary["deferred"],
    }
    # Restore the current context field by field with the metadata added, the
    # snapshot idiom the SDK documents for `tracing_context`.
    with tracing_context(
        parent=context.get("parent"),
        project_name=context.get("project_name"),
        address=context.get("address"),
        tags=context.get("tags"),
        metadata=metadata,
        enabled=context.get("enabled"),
        client=context.get("client"),
        replicas=context.get("replicas"),
        distributed_parent_id=context.get("distributed_parent_id"),
    ):
        yield


def _supported_endpoint(endpoint: object, provider: str) -> bool:
    """Return whether the endpoint exposes the provider's native request format."""
    if not endpoint:
        return True
    from deepagents_code.model_config import is_langsmith_gateway_host

    parsed = urlparse(str(endpoint))
    if parsed.hostname == f"api.{provider}.com":
        return True
    paths = {"/v1", f"/{provider}/v1"}
    if provider == "anthropic":
        paths.add("/anthropic")
    return (
        parsed.scheme == "https"
        and is_langsmith_gateway_host(parsed.hostname)
        and parsed.path.rstrip("/") in paths
    )


def _loaded_class(module: str, name: str) -> type | None:
    """Return a provider class only if its package is already imported.

    A model instance implies its package is loaded, so this avoids importing
    provider SDKs on the event loop just to rule them out.
    """
    return getattr(sys.modules.get(module), name, None)


_OPENAI_SEARCH_MODELS = frozenset(
    {
        "gpt-5.4",
        "gpt-5.5",
        "gpt-6-astra",
        "gpt-6-sol",
        "gpt-6-luna",
        "gpt-6.1-sol",
        "gpt-6.2-astra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
    }
)
_ANTHROPIC_SEARCH_MODELS = re.compile(
    r"claude-(?:sonnet-4[.-][56]|opus-4[.-][5-8]|haiku-4[.-]5|"
    r"(?:sonnet|opus|haiku)-5(?:[.-]5)?|(?:fable|mythos)-5(?:[.-]1)?)"
    r"(?:-\d{8})?"
)


def native_search_provider(
    kind: str,
    name: str,
    *,
    endpoint: object,
    capability: object = None,
    use_responses_api: object = None,
) -> str | None:
    """Return the provider whose native tool search this model can use.

    Args:
        kind: `openai` for `ChatOpenAI`, `anthropic` for `ChatAnthropic`.
        name: Model name, optionally prefixed with `openai/` or `anthropic/`.
        endpoint: Configured base URL, or `None` for the provider default.
        capability: The profile's `provider_tool_search` value, which overrides
            the model and endpoint checks when it is a bool.
        use_responses_api: `False` when OpenAI requests use Chat Completions.

    Returns:
        `openai` or `anthropic`, or `None` when MCP tools are sent in full.
    """
    if capability is False:
        return None
    # Upstream profiles lack a native tool-search capability, and the middleware
    # validates providers only. Keep model gates until upstream exposes one;
    # profile.provider_tool_search overrides automatic detection in the meantime.
    if kind == "openai":
        if capability is not True and not _supported_endpoint(endpoint, "openai"):
            return None
        if use_responses_api is False:
            return None
        name = name.removeprefix("openai/")
        if capability is True or name in _OPENAI_SEARCH_MODELS:
            return "openai"
    if kind == "anthropic":
        if capability is not True and not _supported_endpoint(endpoint, "anthropic"):
            return None
        name = name.removeprefix("anthropic/")
        if capability is True or _ANTHROPIC_SEARCH_MODELS.fullmatch(name):
            return "anthropic"
    return None


def _supported_provider(request: ModelRequest) -> str | None:
    """Return a supported provider on direct or LangSmith native-format routes."""
    model = request.model
    profile = model.profile or {}
    name = getattr(model, "model_name", None) or getattr(model, "model", "")
    if not isinstance(name, str):
        return None
    model_type = type(model)
    if model_type is _loaded_class("langchain_openai", "ChatOpenAI"):
        use_responses_api = getattr(model, "use_responses_api", None)
        if request.model_settings.get("use_responses_api") is False:
            use_responses_api = False
        return native_search_provider(
            "openai",
            name,
            endpoint=getattr(model, "openai_api_base", None),
            capability=profile.get("provider_tool_search"),
            use_responses_api=use_responses_api,
        )
    if model_type is _loaded_class("langchain_anthropic", "ChatAnthropic"):
        return native_search_provider(
            "anthropic",
            name,
            endpoint=getattr(model, "anthropic_api_url", None),
            capability=profile.get("provider_tool_search"),
        )
    return None


def predict_tool_search_mode(model_spec: str | None) -> ToolSearchMode | None:
    """Predict, before any request, how a `provider:model` spec will expose MCP tools.

    Mirrors the middleware's gate from configuration alone, for displays shown
    before a request records the real split. Performs blocking config reads, so
    call it off the event loop.

    Returns:
        The predicted mode, or `None` when the spec's provider leaves the
            outcome to the first request.
    """
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.resolver import get_config_resolver
    from deepagents_code.model_config import ModelConfig

    def enabled(key: str) -> bool:
        option = get_option(key)
        return bool(
            option
            and get_config_resolver().resolve_options((option,))[option.key].value
        )

    if not model_spec or ":" not in model_spec:
        return None
    try:
        if enabled("models.mcp_tool_search_dispatch"):
            return "dispatch"
        if not enabled("models.provider_tool_search"):
            return "eager"
        raw_provider, _, name = model_spec.partition(":")
        provider = raw_provider.strip().lower()
        # Only Anthropic's native search is used; every other model dispatches.
        if provider != "anthropic":
            return "dispatch"
        config = ModelConfig.load()
        kwargs = config.get_effective_kwargs(provider, model_name=name)
        endpoint = (
            kwargs.get("base_url")
            if isinstance(kwargs, dict)
            else config.get_base_url(provider)
        )
        capability = config.get_profile_overrides(provider, model_name=name).get(
            "provider_tool_search"
        )
    except Exception:
        logger.debug("Could not predict tool search for %r", model_spec, exc_info=True)
        return None
    found = native_search_provider(
        provider, name, endpoint=endpoint, capability=capability
    )
    return "native" if found else "dispatch"


def _is_search_block(block: dict, provider: str | None) -> bool:
    kind = block.get("type")
    name = str(block.get("name", ""))
    if kind == "non_standard" and isinstance(block.get("value"), dict):
        return _is_search_block(block["value"], provider)
    if provider != "openai" and (
        kind in {"tool_search_call", "tool_search_output"}
        or (
            kind in {"server_tool_call", "server_tool_result"} and name == "tool_search"
        )
    ):
        return True
    return provider != "anthropic" and (
        kind == "tool_search_tool_result"
        or (
            kind in {"server_tool_use", "server_tool_call", "server_tool_result"}
            and name.startswith("tool_search_tool_")
        )
    )


def _portable_history(
    messages: list[AnyMessage], provider: str | None
) -> list[AnyMessage]:
    """Return history with only compatible native search blocks."""
    result = []
    for message in messages:
        if not isinstance(message, AIMessage) or not isinstance(message.content, list):
            result.append(message)
            continue
        content = [
            block
            for block in message.content
            if not isinstance(block, dict) or not _is_search_block(block, provider)
        ]
        extras = dict(message.additional_kwargs)
        outputs = extras.get("tool_outputs")
        if isinstance(outputs, list):
            extras["tool_outputs"] = [
                block
                for block in outputs
                if not isinstance(block, dict) or not _is_search_block(block, provider)
            ]
        result.append(
            message.model_copy(update={"content": content, "additional_kwargs": extras})
            if content != message.content or extras != message.additional_kwargs
            else message
        )
    return result


def _routes_native(request: ModelRequest) -> bool:
    """Whether an `auto` request should use the provider's own tool search.

    Only Anthropic's native search keeps deferred tools entirely out of the
    prompt. OpenAI's still sends every deferred tool's name and description, and
    other providers have no native search, so both use client-side dispatch.

    Returns:
        `True` to use Anthropic's native search, `False` to dispatch.
    """
    return _supported_provider(request) == "anthropic"


class MCPProviderToolSearchMiddleware(AgentMiddleware):
    """Defer only currently exposed MCP tools on verified native endpoints.

    With `mode="dispatch"`, it only records the split: the client-side tool
    search middleware listed after it hides the MCP tools.

    With `mode="auto"`, each request picks: Anthropic's native search when the
    request's model supports it, otherwise dispatch. On a native request it
    drops the dispatch tools (`hide_on_native`) so the model sees only the
    deferred MCP tools.

    Each request's split between tools sent in full and MCP tools deferred is
    added to the model run's LangSmith metadata and kept in the private
    `_tool_search` state channel for the TUI.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    state_schema = ToolSearchState

    def __init__(
        self,
        tools: Sequence[BaseTool],
        *,
        mode: Literal["native", "dispatch", "auto"] = "native",
        hide_on_native: Collection[str] = (),
    ) -> None:
        """Retain eligible identities without modifying executor registrations."""
        self._mode = mode
        self._hide_on_native = frozenset(hide_on_native)
        self._tools = {id(tool) for tool in tools}
        self._warned: set[tuple[str, str]] = set()

    def _prepare(self, request: ModelRequest) -> ModelRequest:
        return self._prepare_with_summary(request)[0]

    def _prepare_with_summary(
        self, request: ModelRequest
    ) -> tuple[ModelRequest, ToolSearchSummary | None]:
        mode = self._mode
        if mode == "auto":
            mode = "native" if _routes_native(request) else "dispatch"
            if mode == "native" and self._hide_on_native:
                request = request.override(
                    tools=[
                        tool
                        for tool in request.tools
                        if getattr(tool, "name", None) not in self._hide_on_native
                    ]
                )
        provider = _supported_provider(request) if mode == "native" else None
        eligible = [
            tool
            for tool in request.tools
            if isinstance(tool, BaseTool) and id(tool) in self._tools
        ]
        request = request.override(
            messages=_portable_history(request.messages, provider)
        )
        if not eligible:
            return request, None
        if mode == "dispatch":
            # `call_tool` and `search_tools` are registered agent tools, so they
            # are already on the request; the dispatch middleware drops the rest.
            return request, ToolSearchSummary(
                mode="dispatch",
                sent=len(request.tools) - len(eligible),
                deferred=len(eligible),
            )
        if provider is None:
            key = (
                type(request.model).__name__,
                str(getattr(request.model, "model_name", "")),
            )
            if key not in self._warned:
                logger.warning(
                    "Native MCP tool search is unavailable for %s; using eager tools. "
                    "Use supported models with OpenAI Responses or Anthropic Messages "
                    "on a direct endpoint or LangSmith gateway.",
                    key,
                )
                self._warned.add(key)
            return request, ToolSearchSummary(
                mode="eager", sent=len(request.tools), deferred=0
            )
        native: ProviderToolSearchMiddleware = ProviderToolSearchMiddleware(
            searchable_tools=list(eligible)
        )
        request = native._prepare_request(request)
        return request, ToolSearchSummary(
            mode="native",
            sent=len(request.tools) - len(eligible),
            deferred=len(eligible),
            provider="openai" if provider == "openai" else "anthropic",
        )

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse | ExtendedModelResponse:
        """Return the response without changing executor registrations."""
        request, summary = self._prepare_with_summary(request)
        if summary is None:
            return handler(request)
        with _trace_metadata(summary):
            response = handler(request)
        return _respond(request, response, summary)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Return the async response after runtime model selection."""
        request, summary = self._prepare_with_summary(request)
        if summary is None:
            return await handler(request)
        with _trace_metadata(summary):
            response = await handler(request)
        return _respond(request, response, summary)


def _respond(
    request: ModelRequest, response: ModelResponse, summary: ToolSearchSummary
) -> ModelResponse | ExtendedModelResponse:
    """Record the summary in state unless the thread already holds it.

    Returns:
        The response, wrapped with a state update when the split changed.
    """
    if read_tool_search_summary(request.state or {}) == summary:
        return response
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={TOOL_SEARCH_STATE_KEY: summary}),
    )


def mcp_dispatch_middleware(
    tools: Sequence[BaseTool], *, auto: bool = False
) -> list[AgentMiddleware]:
    """Return client-side dispatch and strip native search blocks on resume.

    Args:
        tools: The MCP tools to keep out of the tool list.
        auto: Use Anthropic's native search instead of dispatch on requests
            whose model supports it; see `MCPProviderToolSearchMiddleware`.

    Raises:
        ValueError: The installed LangChain has no client-side search middleware.
    """
    from langchain.agents import middleware
    from langchain_core._api import (  # noqa: PLC2701  # re-exported in _api.__all__
        suppress_langchain_beta_warning,
    )

    tool_search = getattr(middleware, "ToolSearchMiddleware", None)
    retriever = getattr(middleware, "BM25ToolRetriever", None)
    if tool_search is None or retriever is None:
        msg = "MCP dispatch requires a LangChain build with client-side tool search."
        raise ValueError(msg)
    cls = tool_search
    if auto:

        class _RoutedDispatch(tool_search):  # ty: ignore[unsupported-base]
            """Dispatch, except on requests that use native search instead."""

            def wrap_model_call(self, request, handler):  # noqa: ANN001, ANN202
                if _routes_native(request):
                    return handler(request)
                return super().wrap_model_call(request, handler)

            async def awrap_model_call(self, request, handler):  # noqa: ANN001, ANN202
                if _routes_native(request):
                    return await handler(request)
                return await super().awrap_model_call(request, handler)

        cls = _RoutedDispatch
    with suppress_langchain_beta_warning():
        dispatch = cls(
            retriever=retriever(),
            loading="dispatch",
            searchable_tools=[tool.name for tool in tools],
            search_tool_name="search_tools",
        )
    dispatch.trace_policy = TracePolicy(process_inputs=omit_payload)
    recorder = MCPProviderToolSearchMiddleware(
        tools,
        mode="auto" if auto else "dispatch",
        hide_on_native=[tool.name for tool in dispatch.tools],
    )
    return [recorder, dispatch]
