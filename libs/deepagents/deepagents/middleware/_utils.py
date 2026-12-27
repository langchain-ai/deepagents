"""Utility functions for middleware."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, TypeGuard

from langchain_core.messages import ContentBlock, SystemMessage

if TYPE_CHECKING:
    from langchain_anthropic import ChatAnthropic
    from langchain_openai.chat_models.base import BaseChatOpenAI


def append_to_system_message(
    system_message: SystemMessage | None,
    text: str,
) -> SystemMessage:
    """Append text to a system message.

    Args:
        system_message: Existing system message or None.
        text: Text to add to the system message.

    Returns:
        New SystemMessage with the text appended.
    """
    new_content: list[ContentBlock] = list(system_message.content_blocks) if system_message else []
    if new_content:
        text = f"\n\n{text}"
    new_content.append({"type": "text", "text": text})
    return SystemMessage(content_blocks=new_content)


def is_anthropic_chat_model(model: object) -> TypeGuard[ChatAnthropic]:
    """Return whether `model` is a `langchain_anthropic` chat model.

    Reads `sys.modules` rather than importing `langchain_anthropic`: an instance
    of `ChatAnthropic` implies its module is loaded, and importing it eagerly
    would add the `anthropic` SDK to every `deepagents` import.
    """
    chat_models = sys.modules.get("langchain_anthropic.chat_models")
    chat_cls = getattr(chat_models, "ChatAnthropic", None)
    return isinstance(chat_cls, type) and isinstance(model, chat_cls)


def is_openai_chat_model(model: object) -> TypeGuard[BaseChatOpenAI]:
    """Return whether `model` is a `langchain_openai` chat model.

    Reads `sys.modules` rather than importing `langchain_openai`: an instance of
    `ChatOpenAI` or `AzureChatOpenAI` implies its base module is loaded, and
    importing it eagerly would pull in the `openai` SDK even when unused.
    """
    base = sys.modules.get("langchain_openai.chat_models.base")
    base_cls = getattr(base, "BaseChatOpenAI", None)
    return isinstance(base_cls, type) and isinstance(model, base_cls)


def is_bedrock_chat_model(model: object) -> bool:
    """Return whether `model` is a `langchain_aws` Bedrock chat model.

    Reads `sys.modules` rather than importing `langchain_aws`: an instance of
    `ChatBedrock` or `ChatBedrockConverse` implies its module is loaded, and
    importing it eagerly would pull in `boto3`/`botocore` even when unused.
    """
    model_types = tuple(
        cls
        for cls in (
            getattr(sys.modules.get("langchain_aws.chat_models.bedrock"), "ChatBedrock", None),
            getattr(sys.modules.get("langchain_aws.chat_models.bedrock_converse"), "ChatBedrockConverse", None),
        )
        if isinstance(cls, type)
    )
    return bool(model_types) and isinstance(model, model_types)


def is_fireworks_chat_model(model: object) -> bool:
    """Return whether `model` is a `langchain_fireworks` chat model.

    Reads `sys.modules` rather than importing `langchain_fireworks`: an instance
    of `ChatFireworks` implies its module is loaded.
    """
    chat_models = sys.modules.get("langchain_fireworks.chat_models")
    chat_cls = getattr(chat_models, "ChatFireworks", None)
    return isinstance(chat_cls, type) and isinstance(model, chat_cls)
