from __future__ import annotations

from typing import TYPE_CHECKING, Self

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from langchain_core.tools import BaseTool


class ToolModel(FakeMessagesListChatModel):
    def bind_tools(self, _tools: Sequence[BaseTool], **_kwargs: object) -> Self:
        return self
