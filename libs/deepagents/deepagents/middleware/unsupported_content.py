"""Replace input content blocks the active model can't accept."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Final, cast

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ContextT,
    ModelRequest,
    ModelResponse,
    ResponseT,
    TracePolicy,
    omit_payload,
)
from langchain_core.messages import HumanMessage, ToolMessage

from deepagents.backends.utils import _OPENAI_FILE_MIME_TYPES

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AnyMessage, ContentBlock

_PROFILE_FIELD_BY_BLOCK_TYPE: Final[Mapping[str, str]] = {
    "image": "image_inputs",
    "audio": "audio_inputs",
    "video": "video_inputs",
    "file": "pdf_inputs",
}
"""`ModelProfile` field gating each block type outside of a `ToolMessage`."""

_TOOL_MESSAGE_FIELD_BY_BLOCK_TYPE: Final[Mapping[str, str]] = {
    "image": "image_tool_message",
    "file": "pdf_tool_message",
}
"""Additional `ModelProfile` field gating a block type inside a `ToolMessage`."""

_PDF_MIME_TYPE: Final = "application/pdf"


def _inline_av_type(block: ContentBlock) -> str | None:
    """Identify audio and video carried as inline file blocks."""
    if block["type"] == "file" and "base64" in block:
        mime_type = block.get("mime_type") or ""
        media_type, separator, _ = mime_type.lower().partition("/")
        if separator and media_type in {"audio", "video"}:
            return media_type
    return None


def _profile_accepts(block: ContentBlock, profile: Mapping[str, Any], *, in_tool_message: bool) -> bool:
    """Return whether the profile explicitly allows or has no data for the block."""
    block_type = _inline_av_type(block) or block["type"]
    field = _PROFILE_FIELD_BY_BLOCK_TYPE.get(block_type)
    if field is None:
        return True
    if block_type == "file" and ("base64" not in block or block.get("mime_type") != _PDF_MIME_TYPE):
        # URL- and file-ID-backed references are provider-managed, and no profile
        # field describes non-PDF payloads (`.docx`, `.pptx`, ...).
        return True
    if in_tool_message:
        tool_field = _TOOL_MESSAGE_FIELD_BY_BLOCK_TYPE.get(block_type)
        if tool_field is not None and profile.get(tool_field) is False:
            return False
    return profile.get(field) is not False


# deepagents-specific: behavior `ModelProfile` can't express yet. Outside this
# section and the `_OPENAI_FILE_MIME_TYPES` / `langchain_openai` lookups it uses,
# the module has no deepagents dependencies.


def _is_inline_document(block: ContentBlock) -> bool:
    """Identify inline documents without a corresponding profile field."""
    return block["type"] == "file" and "base64" in block and block.get("mime_type") != _PDF_MIME_TYPE and _inline_av_type(block) is None


def _openai_file_model_types() -> tuple[type[Any], ...]:
    """Return the loaded `ChatOpenAI` and `AzureChatOpenAI` classes.

    Reads `sys.modules` rather than importing `langchain_openai`: an instance of
    either class implies its module is loaded, and importing it eagerly would
    add the `openai` SDK to every `deepagents` import.
    """
    found = (
        getattr(sys.modules.get("langchain_openai.chat_models.base"), "ChatOpenAI", None),
        getattr(sys.modules.get("langchain_openai.chat_models.azure"), "AzureChatOpenAI", None),
    )
    return tuple(cls for cls in found if cls is not None)


def _openai_responses_accepts(block: ContentBlock, model: BaseChatModel) -> bool:
    """Return whether `model` is an OpenAI Responses model accepting `block`'s MIME type."""
    return block.get("mime_type") in _OPENAI_FILE_MIME_TYPES and isinstance(model, _openai_file_model_types()) and bool(model.use_responses_api)


def _omitted_media_placeholder(block: Mapping[str, object], message: AnyMessage, *, reason: str, mime_type: str | None = None) -> dict[str, str]:
    """Describe an omitted attachment and retain any available file details."""
    extras = block.get("extras")
    extras = extras if isinstance(extras, dict) else {}
    filename = block.get("filename") or extras.get("filename")
    path = (
        block.get("saved_path")
        or extras.get("saved_path")
        or block.get("file_path")
        or extras.get("file_path")
        or message.additional_kwargs.get("read_file_path")
        or message.additional_kwargs.get("saved_path")
    )
    source = (message.name or "tool result") if isinstance(message, ToolMessage) else "attachment"
    media_mime = mime_type or block.get("mime_type") or "unknown MIME type"
    details = f" {filename}" if filename else ""
    if path:
        details += f" (saved at {path})"
    return {"type": "text", "text": f"[{source}: media{details} ({media_mime}) was not attached because {reason}.]"}


def _read_file_placeholder(block: ContentBlock, message: AnyMessage) -> ContentBlock:
    """Build a placeholder naming the `read_file` path, so the model knows what's missing."""
    mime_type = block.get("mime_type", "unknown")
    path = message.additional_kwargs.get("read_file_path", "the requested file")
    return cast(
        "ContentBlock",
        {
            "type": "text",
            "text": f"[read_file: {path} was not attached because this model does not support {block['type']} content ({mime_type}).]",
        },
    )


class UnsupportedContentMiddleware(AgentMiddleware[AgentState[ResponseT], ContextT, ResponseT]):
    """Replace multimodal input blocks the active model can't accept with a text notice.

    Without it, a request carrying content the model can't accept (e.g. an image sent
    to a text-only model) fails, and since that content stays in the thread, every
    later request fails too. This middleware replaces such blocks with a text notice
    on every model request. The thread itself keeps the original content, so switching
    to a model that accepts it sends it again.

    Support is read from
    [`model.profile`](https://docs.langchain.com/oss/python/langchain/models#model-profiles).

    Place this middleware last in the `middleware` list, so that if
    `ModelRequest.model` changes, this middleware will apply to the correct one.

    [`create_deep_agent`][deepagents.graph.create_deep_agent] adds it automatically.

    Example:
        ```python
        from deepagents.middleware import FilesystemMiddleware, UnsupportedContentMiddleware
        from langchain.agents import create_agent

        agent = create_agent(model, middleware=[FilesystemMiddleware(), UnsupportedContentMiddleware()])
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    def _is_supported(self, block: ContentBlock, *, model: BaseChatModel, in_tool_message: bool) -> bool:
        """Return whether `model` accepts `block`.

        A model with no profile is read as an empty profile rather than skipped, so
        the checks that don't depend on profile data still run.
        """
        if _is_inline_document(block):
            return _openai_responses_accepts(block, model)
        return _profile_accepts(block, model.profile or {}, in_tool_message=in_tool_message)

    def _replace(self, block: ContentBlock, message: AnyMessage) -> ContentBlock:
        """Build the text block replacing a `block` the active model can't accept."""
        if _inline_av_type(block):
            return cast("ContentBlock", _omitted_media_placeholder(block, message, reason="this model does not support this media type"))
        return _read_file_placeholder(block, message)

    def _filter_message(self, message: AnyMessage, *, model: BaseChatModel) -> AnyMessage:
        """Return `message`, or a copy with unsupported blocks replaced."""
        in_tool_message = isinstance(message, ToolMessage)
        blocks = message.content_blocks
        new_blocks = [
            block if self._is_supported(block, model=model, in_tool_message=in_tool_message) else self._replace(block, message) for block in blocks
        ]
        if new_blocks == blocks:
            return message
        return message.model_copy(update={"content": new_blocks})

    def _filter_request(self, request: ModelRequest[ContextT]) -> ModelRequest[ContextT]:
        """Return `request`, or an override whose messages the active model accepts."""
        model = request.model
        messages: list[AnyMessage] = []
        changed = False
        for message in request.messages:
            if not isinstance(message, (HumanMessage, ToolMessage)):
                messages.append(message)
                continue
            filtered = self._filter_message(message, model=model)
            changed = changed or filtered is not message
            messages.append(filtered)
        return request.override(messages=messages) if changed else request

    def wrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], ModelResponse[ResponseT]],
    ) -> ModelResponse[ResponseT]:
        """Filter unsupported input blocks, then invoke the model.

        Args:
            request: Model request to execute.
            handler: Callback that executes the model request.

        Returns:
            The result of invoking the handler.
        """
        return handler(self._filter_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[ContextT],
        handler: Callable[[ModelRequest[ContextT]], Awaitable[ModelResponse[ResponseT]]],
    ) -> ModelResponse[ResponseT]:
        """Filter unsupported input blocks, then invoke the model.

        Args:
            request: Model request to execute.
            handler: Async callback that executes the model request.

        Returns:
            The result of invoking the handler.
        """
        return await handler(self._filter_request(request))
