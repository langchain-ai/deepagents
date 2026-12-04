
"""Tests for the overflow-clip short-TM fix (issue #8157)."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

from deepagents.middleware._overflow_clip import (
    _CLIP_MIN_CONTENT_CHARS,
    _aclip_overflow_tail,
    _clip_overflow_tail,
)
from tests.unit_tests.middleware.test_summarization_middleware import MockBackend


def _char_token_counter(msgs: list[AnyMessage]) -> int:
    """Token counter that approximates 1 token per 4 characters."""
    total = 0
    for m in msgs:
        c = m.content if isinstance(m.content, str) else str(m.content)
        total += len(c) // 4
    return total


def _build_batch(*, large_content: str, small_content: str, small_name: str = "search") -> list[AnyMessage]:
    """Build a message list whose trailing batch has one large and one small TM."""
    return [
        AIMessage(content="", tool_calls=[
            {"id": "call_large", "name": "search", "args": {}},
            {"id": "call_small", "name": small_name, "args": {}},
        ]),
        ToolMessage(content=large_content, tool_call_id="call_large", name="search"),
        ToolMessage(content=small_content, tool_call_id="call_small", name=small_name),
    ]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_short_read_file_tm_is_not_clipped(*, asynchronous: bool) -> None:
    """A short read_file TM in the batch keeps its original content (no truncation notice)."""
    backend = MockBackend()
    messages = _build_batch(
        large_content="x" * 100_000,
        small_content="short",
        small_name="read_file",
    )
    # Rebuild with read_file tool calls so _read_file_original_path finds the path.
    messages = [
        AIMessage(content="", tool_calls=[
            {"id": "call_large", "name": "read_file", "args": {"file_path": "/big/file"}},
            {"id": "call_small", "name": "read_file", "args": {"file_path": "/small/file"}},
        ]),
        ToolMessage(content="x" * 100_000, tool_call_id="call_large", name="read_file"),
        ToolMessage(content="short", tool_call_id="call_small", name="read_file"),
    ]

    if asynchronous:
        result, replacements = await _aclip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )
    else:
        result, replacements = _clip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )

    small_tm = [m for m in result if isinstance(m, ToolMessage) and m.tool_call_id == "call_small"][0]
    # The small TM should keep its original content without a truncation notice.
    assert small_tm.content == "short"
    assert "truncated" not in str(small_tm.content).lower()
    # The large TM should still be clipped.
    large_tm = [m for m in result if isinstance(m, ToolMessage) and m.tool_call_id == "call_large"][0]
    assert "truncated" in str(large_tm.content).lower()


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_short_generic_tm_is_not_offloaded(*, asynchronous: bool) -> None:
    """A short non-read_file TM in the batch keeps its original content (no too-large notice)."""
    backend = MockBackend()
    messages = _build_batch(
        large_content="x" * 100_000,
        small_content="ok",
        small_name="search",
    )

    if asynchronous:
        result, replacements = await _aclip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )
    else:
        result, replacements = _clip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )

    small_tm = [m for m in result if isinstance(m, ToolMessage) and m.tool_call_id == "call_small"][0]
    # The small TM should keep its original content without a too-large notice.
    assert small_tm.content == "ok"
    assert "too large" not in str(small_tm.content).lower()
    # The large TM should still be offloaded.
    large_tm = [m for m in result if isinstance(m, ToolMessage) and m.tool_call_id == "call_large"][0]
    assert "too large" in str(large_tm.content).lower()
    # The backend should have been written to for the large TM only.
    assert any("call_large" in path for path, _ in backend.write_calls)
    assert not any("call_small" in path for path, _ in backend.write_calls)


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_large_tms_are_still_clipped(*, asynchronous: bool) -> None:
    """Both large TMs in the batch are still clipped/offloaded."""
    backend = MockBackend()
    messages = _build_batch(
        large_content="y" * 100_000,
        small_content="z" * 100_000,
        small_name="search",
    )

    if asynchronous:
        result, replacements = await _aclip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )
    else:
        result, replacements = _clip_overflow_tail(
            messages, backend,
            keep=("tokens", 1000),
            max_input_tokens=100_000,
            token_counter=_char_token_counter,
            large_tool_results_prefix="/large_tool_results",
        )

    for tm_id in ("call_large", "call_small"):
        tm = [m for m in result if isinstance(m, ToolMessage) and m.tool_call_id == tm_id][0]
        assert "too large" in str(tm.content).lower()
