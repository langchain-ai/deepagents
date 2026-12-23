"""Tests for recording the latest model request's size."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ExtendedModelResponse
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver

from deepagents_code.request_size import (
    RequestSize,
    RequestSizeMiddleware,
    _respond,
    read_request_size,
)

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig


@tool
def read_notes(path: str) -> str:
    """Read a note."""
    return path


@tool
def lookup(query: str) -> str:
    """Look something up on an MCP server."""
    return query


lookup.metadata = {"_deepagents_code_mcp": True}


class _BindableFake(GenericFakeChatModel):
    def bind_tools(self, tools: object, **kwargs: object) -> _BindableFake:  # noqa: ARG002
        return self


@pytest.mark.parametrize("use_async", [False, True])
async def test_records_system_prompt_and_non_mcp_tools(*, use_async: bool) -> None:
    graph = create_agent(
        _BindableFake(messages=iter([AIMessage("ok")])),
        tools=[read_notes, lookup],
        system_prompt="You are helpful.",
        middleware=[RequestSizeMiddleware()],
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": f"size-{use_async}"}}
    message = {"messages": [HumanMessage("hi")]}
    if use_async:
        await graph.ainvoke(message, config)
    else:
        graph.invoke(message, config)

    schema = json.dumps(
        convert_to_openai_tool(read_notes), separators=(",", ":"), sort_keys=True
    )
    assert graph.get_state(config).values["_request_size"] == {
        "system_chars": len("You are helpful."),
        "tool_chars": len(schema),
        "tools": 1,
        "sections": [{"heading": "", "chars": len("You are helpful.")}],
    }


def test_split_sections_at_headings_up_to_level_three() -> None:
    from deepagents_code.request_size import split_sections

    text = (
        "Intro\n# Base\nbody\n## Local Context\nctx\n"
        "### Interpreter\nmore\n#### Detail\nstill interpreter\n"
    )
    assert split_sections(text) == [
        ("", "Intro\n"),
        ("Base", "# Base\nbody\n"),
        ("Local Context", "## Local Context\nctx\n"),
        ("Interpreter", "### Interpreter\nmore\n#### Detail\nstill interpreter\n"),
    ]
    assert split_sections("# Only\nx") == [("Only", "# Only\nx")]
    assert split_sections("") == []


def test_read_request_size_keeps_well_formed_sections_only() -> None:
    from deepagents_code.request_size import read_request_size

    base = {"system_chars": 1, "tool_chars": 0, "tools": 0}
    good = {**base, "sections": [{"heading": "A", "chars": 3, "tokens": 1}]}
    assert read_request_size({"_request_size": good}) == good
    bad = {**base, "sections": [{"heading": 1, "chars": 3}]}
    assert read_request_size({"_request_size": bad}) == base


def test_records_openai_tokens_once_the_tokenizer_is_ready(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code import request_size, token_count

    class _WordEncoder:
        def encode(self, text: str, **_: object) -> list[str]:
            return text.split()

    encoder: _WordEncoder | None = None
    monkeypatch.setattr(request_size, "_uses_openai_tokenizer", lambda _: True)
    monkeypatch.setattr(token_count, "openai_encoder", lambda *, wait: encoder)  # noqa: ARG005
    middleware = RequestSizeMiddleware()
    request = MagicMock(
        system_message=MagicMock(text="You are very helpful."), tools=[read_notes]
    )
    assert "system_tokens" not in (middleware._measure(request) or {})

    encoder = _WordEncoder()
    schema = json.dumps(
        convert_to_openai_tool(read_notes), separators=(",", ":"), sort_keys=True
    )
    size = middleware._measure(request)
    assert size is not None
    assert size["system_tokens"] == 4
    assert size["tool_tokens"] == len(schema.split())


def test_skips_state_write_when_size_is_unchanged() -> None:
    size = RequestSize(system_chars=10, tool_chars=20, tools=1)
    request = MagicMock(state={"_request_size": dict(size)})
    response = MagicMock()
    assert _respond(request, response, size) is response
    assert _respond(request, response, None) is response
    request.state = {}
    wrapped = _respond(request, response, size)
    assert isinstance(wrapped, ExtendedModelResponse)
    assert wrapped.command is not None
    assert wrapped.command.update == {"_request_size": size}


@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        ({"system_chars": 1, "tool_chars": 2, "tools": 3}, True),
        (
            {
                "system_chars": 1,
                "tool_chars": 2,
                "tools": 3,
                "system_tokens": 1,
                "tool_tokens": 1,
            },
            True,
        ),
        ({"system_chars": -1, "tool_chars": 2, "tools": 3}, False),
        ({"system_chars": True, "tool_chars": 2, "tools": 3}, False),
        ({"system_chars": 1, "tool_chars": 2}, False),
        (None, False),
    ],
)
def test_read_request_size_validates(raw: object, *, valid: bool) -> None:
    result = read_request_size({"_request_size": raw})
    assert (result == raw) if valid else result is None
