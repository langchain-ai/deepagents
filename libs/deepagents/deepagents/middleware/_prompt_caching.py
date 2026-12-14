"""Provider-specific prompt-caching middleware helpers."""

from __future__ import annotations

import logging
import sys
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlparse

from langchain.agents.middleware.types import AgentMiddleware, TracePolicy, omit_payload

from deepagents.middleware._utils import is_anthropic_chat_model

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
    from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

_ANTHROPIC_PROMPT_CACHING_MODULE = "langchain_anthropic.middleware.prompt_caching"


class _LazyAnthropicPromptCachingMiddleware(AgentMiddleware[Any, Any, Any]):
    """Stand-in for `AnthropicPromptCachingMiddleware` that imports it on the first Anthropic request.

    Importing `langchain_anthropic` loads the `anthropic` SDK, which is slow. A
    request model can only be a `ChatAnthropic` once that module is loaded, and
    for any other model the real middleware passes the request through
    unchanged. So the stand-in defers the import until a request needs it, and
    still caches when a session switches to an Anthropic model.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(self) -> None:
        """Initialize without importing `langchain_anthropic`."""
        super().__init__()
        self._delegate: AgentMiddleware[Any, Any, Any] | None = None

    @property
    def name(self) -> str:
        """Use the real middleware's name, so name-based replacement and exclusion still match."""
        return "AnthropicPromptCachingMiddleware"

    @property
    def excluded_as(self) -> type[AgentMiddleware[Any, Any, Any]]:
        """Return the class that a class-form `excluded_middleware` entry must name to drop this middleware.

        A caller that names `AnthropicPromptCachingMiddleware` has imported it,
        so a `sys.modules` lookup finds it without importing.
        """
        module = sys.modules.get(_ANTHROPIC_PROMPT_CACHING_MODULE)
        return module.AnthropicPromptCachingMiddleware if module is not None else type(self)

    def _resolve(self, request: ModelRequest) -> AgentMiddleware[Any, Any, Any] | None:
        """Return the real middleware if `request` targets an Anthropic model, else `None`."""
        if not is_anthropic_chat_model(request.model):
            return None
        if self._delegate is None:
            # Cheap: `langchain_anthropic` is already loaded for the model.
            from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware  # noqa: PLC0415

            self._delegate = AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")
        return self._delegate

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Apply Anthropic prompt caching when the request model is Anthropic."""
        delegate = self._resolve(request)
        if delegate is None:
            return handler(request)
        return delegate.wrap_model_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Apply Anthropic prompt caching when the request model is Anthropic (async version)."""
        delegate = self._resolve(request)
        if delegate is None:
            return await handler(request)
        return await delegate.awrap_model_call(request, handler)


@cache
def _prompt_caching_middleware_class(package: str, name: str) -> Callable[..., AgentMiddleware[Any, Any, Any]] | None:
    """Cache optional provider classes, including unavailable results, without sharing instances."""
    module_name = f"{package}.middleware.prompt_caching"
    try:
        module = import_module(module_name)
    except ImportError as exc:
        if exc.name not in {package, f"{package}.middleware", module_name}:
            raise
        logger.debug("%s is unavailable.", name, exc_info=exc)
        return None
    return cast("Callable[..., AgentMiddleware[Any, Any, Any]]", getattr(module, name))


def _create_bedrock_prompt_caching_middleware() -> AgentMiddleware[Any, Any, Any] | None:
    """Create Bedrock prompt caching middleware when `langchain-aws` is installed."""
    middleware_cls = _prompt_caching_middleware_class("langchain_aws", "BedrockPromptCachingMiddleware")
    return middleware_cls(unsupported_model_behavior="ignore") if middleware_cls is not None else None


def _create_fireworks_prompt_caching_middleware() -> AgentMiddleware[Any, Any, Any] | None:
    """Create Fireworks prompt caching middleware when `langchain-fireworks` is installed."""
    middleware_cls = _prompt_caching_middleware_class("langchain_fireworks", "FireworksPromptCachingMiddleware")
    return middleware_cls(unsupported_model_behavior="ignore") if middleware_cls is not None else None


def _gateway_anthropic_cache_key(request: ModelRequest[Any]) -> str | None:
    """Opt a built-in Gateway Anthropic Responses request into automatic caching."""
    model = cast("ChatOpenAI", request.model)
    model_name = request.model_settings.get("model", model.model_kwargs.get("model", model.model_name))
    if model.use_responses_api is not True or not isinstance(model_name, str) or not model_name.startswith("anthropic/"):
        return None
    clients = [client for client in (model.root_client, model.root_async_client) if client is not None]
    urls = (urlparse(str(client.base_url)) for client in clients)
    if clients and all(url.scheme == "https" and url.hostname == "gateway.smith.langchain.com" for url in urls):
        return "deepagents"
    return None


class _LazyOpenAIPromptCachingMiddleware(AgentMiddleware[Any, Any, Any]):
    """Load the OpenAI caching middleware only for an actual `ChatOpenAI` attempt."""

    trace_policy = TracePolicy(process_inputs=omit_payload)

    def __init__(self) -> None:
        """Initialize without importing `langchain_openai`."""
        super().__init__()
        self._delegate: AgentMiddleware[Any, Any, Any] | None = None

    @property
    def name(self) -> str:
        """Use the provider middleware's name for replacement and exclusion."""
        return "OpenAIPromptCachingMiddleware"

    @property
    def excluded_as(self) -> type[AgentMiddleware[Any, Any, Any]]:
        """Expose the provider class for class-based exclusions without importing it."""
        module = sys.modules.get("langchain_openai.middleware.prompt_caching")
        return getattr(module, self.name, type(self))

    def _resolve(self, request: ModelRequest[Any]) -> AgentMiddleware[Any, Any, Any] | None:
        """Resolve the optional delegate without loading OpenAI for other models."""
        model_cls = getattr(sys.modules.get("langchain_openai.chat_models"), "ChatOpenAI", None)
        if model_cls is None or not isinstance(request.model, model_cls):
            return None
        if self._delegate is None:
            middleware_cls = _prompt_caching_middleware_class("langchain_openai", self.name)
            if middleware_cls is not None:
                self._delegate = middleware_cls(prompt_cache_key=_gateway_anthropic_cache_key)
        return self._delegate

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse],
    ) -> ModelCallResult:
        """Apply Gateway prompt caching on supported synchronous calls."""
        delegate = self._resolve(request)
        return handler(request) if delegate is None else delegate.wrap_model_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Apply Gateway prompt caching on supported asynchronous calls."""
        delegate = self._resolve(request)
        return await (handler(request) if delegate is None else delegate.awrap_model_call(request, handler))


def append_prompt_caching_middleware(middleware: list[AgentMiddleware[Any, Any, Any]]) -> None:
    """Append provider-specific prompt caching middleware."""
    middleware.append(_LazyAnthropicPromptCachingMiddleware())
    bedrock_middleware = _create_bedrock_prompt_caching_middleware()
    if bedrock_middleware is not None:
        middleware.append(bedrock_middleware)
    fireworks_middleware = _create_fireworks_prompt_caching_middleware()
    if fireworks_middleware is not None:
        middleware.append(fireworks_middleware)
    middleware.append(_LazyOpenAIPromptCachingMiddleware())
