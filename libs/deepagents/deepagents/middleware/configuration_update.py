"""Keep the prompt cache when reasoning effort changes mid-thread.

Changing the request-level reasoning effort makes OpenAI treat the whole
conversation as new, so nothing is served from the prompt cache. GPT-6 and
later on the Responses API accept a `configuration_update` content block
instead: attached to a message, it changes the effort from that message onward
and leaves everything before it cached.

`ConfigurationUpdateMiddleware` does this for every model call. It remembers the
first effort a thread sent to a model, keeps sending that one, and carries any
later effort in a `configuration_update` block on the latest `HumanMessage`. The
block is saved in `messages` so it keeps its position on later turns. On supported
requests with caller-authored updates, the middleware leaves effort unchanged.
Unsupported requests have all configuration updates removed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    PrivateStateAttr,
)
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.types import Command

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import ModelRequest, ModelResponse
    from langchain_core.language_models import BaseChatModel

CONFIGURATION_UPDATE_TYPE = "configuration_update"
"""Content-block type that `langchain-openai` sends as a Responses input item."""

EFFECTIVE_EFFORT_METADATA_KEY = "effective_reasoning_effort"
"""Model-run metadata key for the effort in force, which can differ from the
request-level effort OpenAI reports."""

_GPT_VERSION = re.compile(r"^gpt-(\d+)")
_FIRST_SUPPORTED_GPT = 6
_MANAGED_EFFORT = "_deepagents_configuration_update_effort"
_RESPONSES_ONLY_SETTINGS = frozenset({"context_management", "include", "previous_response_id", "reasoning", "text", "truncation"})


class EffortPin(TypedDict):
    """The request-level effort a thread keeps sending to one model."""

    model: str
    """Name of the model the effort was first sent to."""

    effort: str | None
    """The effort sent, or `None` for the model's default."""


class ConfigurationUpdateState(AgentState):
    """State for `ConfigurationUpdateMiddleware`."""

    _effort_pin: Annotated[NotRequired[EffortPin | None], PrivateStateAttr]
    """The request-level effort this thread keeps sending."""


def _is_update_block(block: object) -> bool:
    return isinstance(block, Mapping) and block.get("type") == CONFIGURATION_UPDATE_TYPE


def _blocks(message: object) -> list[Any]:
    if not isinstance(message, HumanMessage) or not isinstance(message.content, list):
        return []
    return list(message.content)


def without_configuration_updates(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Remove `configuration_update` blocks from messages.

    Use this on any path that sends stored thread history to a model outside the
    agent, since that model may not accept the blocks.

    Returns:
        `messages` itself when no block is present, otherwise a new list without
            them. A message left with no content is dropped.
    """
    if not any(_is_update_block(block) for message in messages for block in _blocks(message)):
        return messages
    result: list[AnyMessage] = []
    for message in messages:
        blocks = _blocks(message)
        kept = [block for block in blocks if not _is_update_block(block)]
        if len(kept) == len(blocks):
            result.append(message)
        elif kept:
            result.append(message.model_copy(update={"content": kept}))
    return result


def _block_effort(block: object) -> str | None:
    if not isinstance(block, Mapping) or not _is_update_block(block):
        return None
    reasoning = block.get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, Mapping) else None
    return effort if isinstance(effort, str) else None


def _has_managed_update(message: HumanMessage, blocks: list[Any]) -> bool:
    """Recognize the leading effort update this middleware wrote."""
    effort = message.additional_kwargs.get(_MANAGED_EFFORT)
    return bool(blocks and isinstance(effort, str) and _block_effort(blocks[0]) == effort)


def _has_caller_update(messages: list[AnyMessage]) -> bool:
    """Find provider-native updates not written by this middleware."""
    for message in messages:
        if isinstance(message, HumanMessage):
            blocks = _blocks(message)
            if _has_managed_update(message, blocks):
                blocks = blocks[1:]
            if any(_is_update_block(block) for block in blocks):
                return True
    return False


def _latest_block_effort(messages: list[AnyMessage]) -> str | None:
    """Return the effort set by the latest `configuration_update` in history."""
    for message in reversed(messages):
        for block in reversed(_blocks(message)):
            if (effort := _block_effort(block)) is not None:
                return effort
    return None


def _openai_model_name(model: BaseChatModel) -> str | None:
    """Return the model name for an OpenAI (not Azure) chat model, else `None`."""
    if model.get_lc_namespace()[-1:] != ["openai"] or "azure" in type(model).__name__.lower():
        return None
    name = getattr(model, "model_name", None)
    return name if isinstance(name, str) else None


def _supported(request: ModelRequest) -> bool:
    """Return whether this request can carry a `configuration_update` block.

    OpenAI accepts it on GPT-6 and later through the Responses API, in standard
    (not `pro`) reasoning mode and without automatic truncation. With
    `use_responses_api` unset, tools and Responses-only call settings can
    still select the Responses API.
    """
    name = _openai_model_name(request.model)
    match = _GPT_VERSION.match((name or "").lower())
    if match is None or int(match.group(1)) < _FIRST_SUPPORTED_GPT:
        return False
    model = request.model
    responses = getattr(model, "use_responses_api", None)
    model_kwargs = getattr(model, "model_kwargs", {})
    settings = {**model_kwargs, **request.model_settings}
    if responses is False or (
        responses is None
        and not (request.tools or isinstance(request.response_format, ToolStrategy) or _RESPONSES_ONLY_SETTINGS.intersection(settings))
    ):
        return False
    reasoning = settings.get("reasoning", getattr(model, "reasoning", None))
    pro = isinstance(reasoning, Mapping) and reasoning.get("mode") == "pro"
    truncation = settings.get("truncation", getattr(model, "truncation", None))
    return not pro and truncation != "auto"


def _requested_effort(request: ModelRequest) -> str | None:
    """Return the effort this call asks for, from call settings or the model."""
    settings = request.model_settings
    reasoning = settings.get("reasoning")
    if isinstance(reasoning, Mapping) and "effort" in reasoning:
        effort = reasoning["effort"]
    elif "reasoning_effort" in settings:
        effort = settings["reasoning_effort"]
    else:
        reasoning = getattr(request.model, "reasoning", None)
        nested = reasoning.get("effort") if isinstance(reasoning, Mapping) else None
        effort = nested if nested is not None else getattr(request.model, "reasoning_effort", None)
    return effort if isinstance(effort, str) else None


def _with_effort(reasoning: object, effort: str | None) -> dict[str, Any]:
    """Return `reasoning` settings with their effort set to `effort` (dropped for `None`)."""
    nested: dict[str, Any] = {}
    if isinstance(reasoning, Mapping):
        nested = {str(key): value for key, value in reasoning.items() if key != "effort"}
    return {**nested, "effort": effort} if effort is not None else nested


def _sending(request: ModelRequest, effort: str | None, in_force: str | None) -> ModelRequest:
    """Return `request` sending `effort` at request level (none for `None`).

    The effort may be set on the model itself or in call settings, so both are
    rewritten. The effort in force is recorded in the model's run metadata.
    """
    settings = {key: value for key, value in request.model_settings.items() if key != "reasoning_effort"}
    if "reasoning" in settings:
        settings["reasoning"] = _with_effort(settings["reasoning"], effort)
    model = request.model
    reasoning = _with_effort(getattr(model, "reasoning", None), None if "reasoning" in settings else effort)
    metadata = {**(model.metadata or {}), EFFECTIVE_EFFORT_METADATA_KEY: in_force}
    update = {"reasoning_effort": None, "reasoning": reasoning or None, "metadata": metadata}
    return request.override(model=model.model_copy(update=update), model_settings=settings)


def _with_block(message: HumanMessage, effort: str) -> HumanMessage:
    """Return `message` with a `configuration_update` setting `effort` first."""
    content = message.content
    blocks: list[Any] = list(content) if isinstance(content, list) else [{"type": "text", "text": content}]
    block = {"type": CONFIGURATION_UPDATE_TYPE, "reasoning": {"effort": effort}}
    if _has_managed_update(message, blocks):
        blocks[0] = block
    else:
        blocks.insert(0, block)
    return message.model_copy(update={"content": blocks, "additional_kwargs": {**message.additional_kwargs, _MANAGED_EFFORT: effort}})


def _target(request: ModelRequest, wanted: str | None) -> str | None:
    """Return the effort a block must name: `wanted`, or the model's default level."""
    if wanted is not None:
        return wanted
    default = (getattr(request.model, "profile", None) or {}).get("reasoning_effort_default")
    return default if isinstance(default, str) else None


def _latest_saved_human(request: ModelRequest) -> tuple[HumanMessage, HumanMessage] | None:
    """Return the latest `HumanMessage` saved in thread state, as (sent, stored) copies.

    Middleware may add messages to a request without saving them (context
    envelopes, summaries), so only a message already in state can carry the
    block. Middleware may also rewrite a saved message for one request only
    (eviction previews, unsupported-content notices), so the block is saved on
    the stored copy and sent on the request copy.
    """
    stored = {
        message.id: message for message in (request.state or {}).get("messages") or [] if isinstance(message, HumanMessage) and message.id is not None
    }
    for message in reversed(request.messages):
        if isinstance(message, HumanMessage) and message.id is not None and message.id in stored:
            return message, stored[message.id]
    return None


@dataclass
class _Plan:
    """A request to send and the state update to save with its response."""

    request: ModelRequest
    update: dict[str, Any] = field(default_factory=dict)


def _plan(request: ModelRequest) -> _Plan:
    """Decide how to send `request` so an effort change keeps the cache."""
    if not _supported(request):
        return _Plan(request.override(messages=without_configuration_updates(request.messages)))
    pin = (request.state or {}).get("_effort_pin")
    if _has_caller_update(request.messages):
        return _Plan(request, {"_effort_pin": None} if pin is not None else {})
    name = _openai_model_name(request.model) or ""
    wanted = _requested_effort(request)
    plan = _Plan(request)
    if isinstance(pin, Mapping) and pin.get("model") == name:
        pinned = pin.get("effort")
    else:
        # First call on this model: its effort becomes the thread's request-level one.
        pinned = wanted
        plan.update["_effort_pin"] = EffortPin(model=name, effort=wanted)
    # Blocks saved for an earlier model still apply, so they count here too.
    in_force = _latest_block_effort(request.messages) or pinned
    target = _target(request, wanted)
    # With `wanted` unset, a block naming the model's default level also matches.
    if in_force == wanted or (target is not None and in_force == target):
        plan.request = _sending(request, pinned, in_force)
        return plan
    return _carry(request, plan, name, pinned, wanted, target)


def _carry(request: ModelRequest, plan: _Plan, name: str, pinned: str | None, wanted: str | None, target: str | None) -> _Plan:
    """Carry the effort change in a block, or at request level when it can't be."""
    latest = _latest_saved_human(request)
    if target is None or latest is None:
        # Send the change at request level and keep it from now on.
        stripped = request.override(messages=without_configuration_updates(request.messages))
        return _Plan(_sending(stripped, wanted, wanted), {"_effort_pin": EffortPin(model=name, effort=wanted)})
    sent, stored = latest
    updated = _with_block(sent, target)
    messages = [updated if message is sent else message for message in request.messages]
    plan.request = _sending(request.override(messages=messages), pinned, target)
    plan.update["messages"] = [_with_block(stored, target)]
    return plan


def _respond(response: ModelResponse, update: dict[str, Any]) -> ModelResponse | ExtendedModelResponse:
    if not update:
        return response
    return ExtendedModelResponse(model_response=response, command=Command(update=update))


class ConfigurationUpdateMiddleware(AgentMiddleware[ConfigurationUpdateState, Any, Any]):
    """Carry mid-thread reasoning effort changes in `configuration_update` blocks.

    `create_deep_agent` adds it innermost, after any middleware that picks the
    model or effort, so it sees the model actually called and the summarized
    history. Exclude it by name with `HarnessProfile.excluded_middleware` to send
    effort changes at request level instead.
    """

    state_schema = ConfigurationUpdateState

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | ExtendedModelResponse:
        """Send effort changes as `configuration_update` blocks where supported.

        Returns:
            The model response, with any saved block or new pin as a state update.
        """
        plan = _plan(request)
        return _respond(handler(plan.request), plan.update)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Async version of `wrap_model_call`.

        Returns:
            The model response, with any saved block or new pin as a state update.
        """
        plan = _plan(request)
        return _respond(await handler(plan.request), plan.update)
