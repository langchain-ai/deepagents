"""Provider-specific prompt-caching middleware helpers."""

from __future__ import annotations

import logging
import sys
from functools import cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, ClassVar, cast
from urllib.parse import urlparse

from langchain.agents.middleware.types import AgentMiddleware, TracePolicy, omit_payload

from deepagents.middleware._utils import (
    is_anthropic_chat_model,
    is_bedrock_chat_model,
    is_fireworks_chat_model,
    is_openai_chat_model,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelCallResult, ModelRequest, ModelResponse
    from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)


class _LazyPromptCachingMiddleware(AgentMiddleware[Any, Any, Any]):
    """Stand-in that defers importing provider prompt-caching middleware until a matching model runs.

    Importing provider packages like `langchain_anthropic`, `langchain_openai`,
    `langchain_aws`, or `langchain_fireworks` loads large SDK dependency trees
    even when the agent does not use that provider. A request model can only be
    an instance of a provider's chat model once that provider's module is
    already loaded, and for any other model the real middleware passes the
    request through unchanged. Deferring the import avoids cold-start overhead
    while preserving prompt caching when a session switches models dynamically.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)

    _package: ClassVar[str]
    _class_name: ClassVar[str]

    def __init__(self) -> None:
        """Initialize without importing the provider package."""
        super().__init__()
        self._delegate: AgentMiddleware[Any, Any, Any] | None = None
        self._resolved = False

    @property
    def name(self) -> str:
        """Use the real middleware's name, so name-based replacement and exclusion still match."""
        return self._class_name

    @property
    def excluded_as(self) -> type[AgentMiddleware[Any, Any, Any]]:
        """Return the class that a class-form `excluded_middleware` entry must name to drop this middleware.

        A caller that names the real middleware class has imported it, so a
        `sys.modules` lookup finds it without importing.
        """
        module = sys.modules.get(f"{self._package}.middleware.prompt_caching")
        real_cls = getattr(module, self._class_name, None) if module is not None else None
        return cast("type[AgentMiddleware[Any, Any, Any]]", real_cls) if isinstance(real_cls, type) else type(self)

    def _matches_model(self, model: object) -> bool:
        """Return whether `model` targets this provider."""
        raise NotImplementedError

    def _build_delegate(self) -> AgentMiddleware[Any, Any, Any] | None:
        """Import and instantiate the real provider middleware, or `None` if unavailable."""
        raise NotImplementedError

    def _resolve(self, request: ModelRequest) -> AgentMiddleware[Any, Any, Any] | None:
        """Return the real middleware if `request` targets this provider's model, else `None`."""
        if not self._matches_model(request.model):
            return None
        if not self._resolved:
            self._delegate = self._build_delegate()
            self._resolved = True
        return self._delegate

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelCallResult:
        """Apply provider prompt caching when the request model matches."""
        delegate = self._resolve(request)
        if delegate is None:
            return handler(request)
        return delegate.wrap_model_call(request, handler)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelCallResult:
        """Apply provider prompt caching when the request model matches (async version)."""
        delegate = self._resolve(request)
        if delegate is None:
            return await handler(request)
        return await delegate.awrap_model_call(request, handler)


class _LazyAnthropicPromptCachingMiddleware(_LazyPromptCachingMiddleware):
    """Stand-in for `AnthropicPromptCachingMiddleware` that imports it on the first Anthropic request."""

    _package = "langchain_anthropic"
    _class_name = "AnthropicPromptCachingMiddleware"

    def _matches_model(self, model: object) -> bool:
        """Return whether `model` is a `ChatAnthropic` instance."""
        return is_anthropic_chat_model(model)

    def _build_delegate(self) -> AgentMiddleware[Any, Any, Any]:
        """Instantiate `AnthropicPromptCachingMiddleware`."""
        # Cheap: `langchain_anthropic` is already loaded for the model.
        from langchain_anthropic.middleware import AnthropicPromptCachingMiddleware  # noqa: PLC0415

        return AnthropicPromptCachingMiddleware(unsupported_model_behavior="ignore")


class _LazyBedrockPromptCachingMiddleware(_LazyPromptCachingMiddleware):
    """Stand-in for `BedrockPromptCachingMiddleware` that imports it on the first Bedrock request."""

    _package = "langchain_aws"
    _class_name = "BedrockPromptCachingMiddleware"

    def _matches_model(self, model: object) -> bool:
        """Return whether `model` is a `ChatBedrock` or `ChatBedrockConverse` instance."""
        return is_bedrock_chat_model(model)

    def _build_delegate(self) -> AgentMiddleware[Any, Any, Any] | None:
        """Instantiate `BedrockPromptCachingMiddleware` if `langchain-aws` exposes it."""
        return _create_bedrock_prompt_caching_middleware()


class _LazyFireworksPromptCachingMiddleware(_LazyPromptCachingMiddleware):
    """Stand-in for `FireworksPromptCachingMiddleware` that imports it on the first Fireworks request."""

    _package = "langchain_fireworks"
    _class_name = "FireworksPromptCachingMiddleware"

    def _matches_model(self, model: object) -> bool:
        """Return whether `model` is a `ChatFireworks` instance."""
        return is_fireworks_chat_model(model)

    def _build_delegate(self) -> AgentMiddleware[Any, Any, Any] | None:
        """Instantiate `FireworksPromptCachingMiddleware` if `langchain-fireworks` exposes it."""
        return _create_fireworks_prompt_caching_middleware()


class _LazyOpenAIPromptCachingMiddleware(_LazyPromptCachingMiddleware):
    """Stand-in for `OpenAIPromptCachingMiddleware` that imports it on the first OpenAI request."""

    _package = "langchain_openai"
    _class_name = "OpenAIPromptCachingMiddleware"

    def _matches_model(self, model: object) -> bool:
        """Return whether `model` is a `langchain_openai` chat model."""
        return is_openai_chat_model(model)

    def _build_delegate(self) -> AgentMiddleware[Any, Any, Any] | None:
        """Instantiate `OpenAIPromptCachingMiddleware` if `langchain-openai` exposes it."""
        return _create_openai_prompt_caching_middleware()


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
    middleware_cls = getattr(module, name, None)
    if middleware_cls is None:
        logger.debug("%s is unavailable on %s.", name, module_name)
        return None
    return cast("Callable[..., AgentMiddleware[Any, Any, Any]]", middleware_cls)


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


def _create_openai_prompt_caching_middleware() -> AgentMiddleware[Any, Any, Any] | None:
    """Install the Gateway policy when `langchain-openai` provides the middleware."""
    middleware_cls = _prompt_caching_middleware_class("langchain_openai", "OpenAIPromptCachingMiddleware")
    return middleware_cls(prompt_cache_key=_gateway_anthropic_cache_key) if middleware_cls is not None else None


def append_prompt_caching_middleware(middleware: list[AgentMiddleware[Any, Any, Any]]) -> None:
    """Append lazy provider-specific prompt caching middleware."""
    middleware.append(_LazyAnthropicPromptCachingMiddleware())
    middleware.append(_LazyBedrockPromptCachingMiddleware())
    middleware.append(_LazyFireworksPromptCachingMiddleware())
    middleware.append(_LazyOpenAIPromptCachingMiddleware())
