"""Tests for `AnthropicCacheKeepaliveMiddleware`."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables.config import ensure_config, var_child_runnable_config
from langgraph.constants import TAG_NOSTREAM

from deepagents.middleware import AnthropicCacheKeepaliveMiddleware

if TYPE_CHECKING:
    import pytest

INTERVAL = 0.05


def _request(*, anthropic: bool = True, thinking: dict[str, Any] | None = None) -> ModelRequest:
    model: Any = (
        ChatAnthropic(model_name="claude-opus-5-5", anthropic_api_key="fake", thinking=thinking)  # type: ignore[call-arg]
        if anthropic
        else GenericFakeChatModel(messages=iter([]))
    )
    return ModelRequest(model=model, messages=[HumanMessage("hi")], state={"messages": []}, model_settings={"cache_control": {"type": "ephemeral"}})


def _response(*ids: str) -> ModelResponse:
    calls = [{"id": i, "name": "slow", "args": {}} for i in ids]
    return ModelResponse(result=[AIMessage(content="", tool_calls=calls)])


def _tool_request(tool_call_id: str) -> ToolCallRequest:
    return ToolCallRequest(tool_call={"id": tool_call_id, "name": "slow", "args": {}}, tool=None, state={}, runtime=None)  # type: ignore[arg-type]


class _Recorder:
    """Model handler that records ping requests after the first (real) call."""

    def __init__(self, *, fail_pings: bool = False) -> None:
        self.calls: list[ModelRequest] = []
        self.fail_pings = fail_pings

    def respond(self, request: ModelRequest, ids: tuple[str, ...]) -> ModelResponse:
        self.calls.append(request)
        if len(self.calls) > 1 and self.fail_pings:
            msg = "ping rejected"
            raise RuntimeError(msg)
        if len(self.calls) == 1:
            return _response(*ids)
        return ModelResponse(result=[AIMessage(content="")])

    @property
    def pings(self) -> list[ModelRequest]:
        return self.calls[1:]


async def _arun(
    mw: AnthropicCacheKeepaliveMiddleware,
    recorder: _Recorder,
    *,
    tool_seconds: float,
    anthropic: bool = True,
    thinking: dict[str, Any] | None = None,
) -> ToolMessage:
    async def model_handler(request: ModelRequest) -> ModelResponse:
        return recorder.respond(request, ("t1",))

    async def tool_handler(request: ToolCallRequest) -> ToolMessage:
        await asyncio.sleep(tool_seconds)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    await mw.awrap_model_call(_request(anthropic=anthropic, thinking=thinking), model_handler)
    result = await mw.awrap_tool_call(_tool_request("t1"), tool_handler)
    assert isinstance(result, ToolMessage)
    return result


async def test_pings_while_tool_runs_and_stops_after() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL, max_pings=50)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL * 3.5)
    pings = len(recorder.pings)
    assert 2 <= pings <= 4
    await asyncio.sleep(INTERVAL * 3)
    assert len(recorder.pings) == pings


async def test_ping_resends_same_request_with_one_output_token() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL * 1.5)
    original, ping = recorder.calls[0], recorder.pings[0]
    assert ping.messages == original.messages
    assert ping.model_settings == {**original.model_settings, "max_tokens": 1, "stream": False}


async def test_short_tool_sends_no_ping() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL / 5)
    assert recorder.pings == []


async def test_hung_tool_is_capped_at_max_pings() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL, max_pings=2)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL * 6)
    assert len(recorder.pings) == 2


async def test_failed_ping_stops_pinging_and_tool_still_returns() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder(fail_pings=True)
    result = await _arun(mw, recorder, tool_seconds=INTERVAL * 4)
    assert result.content == "done"
    assert len(recorder.pings) == 1


async def test_budget_thinking_is_not_pinged_and_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()
    thinking = {"type": "enabled", "budget_tokens": 2048}
    await _arun(mw, recorder, tool_seconds=INTERVAL * 3, thinking=thinking)
    await _arun(mw, recorder, tool_seconds=INTERVAL * 3, thinking=thinking)
    assert len(recorder.calls) == 2
    assert sum("budgeted extended thinking" in r.getMessage() for r in caplog.records) == 1


async def test_adaptive_thinking_is_pinged() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL * 1.5, thinking={"type": "adaptive"})
    assert len(recorder.pings) == 1


async def test_non_anthropic_model_is_not_pinged() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()
    await _arun(mw, recorder, tool_seconds=INTERVAL * 3, anthropic=False)
    assert recorder.pings == []


async def test_parallel_tool_calls_share_one_ping_loop() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL, max_pings=50)
    recorder = _Recorder()

    async def model_handler(request: ModelRequest) -> ModelResponse:
        return recorder.respond(request, ("a", "b"))

    async def tool_handler(request: ToolCallRequest) -> ToolMessage:
        await asyncio.sleep(INTERVAL * (3.5 if request.tool_call["id"] == "b" else 0.5))
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    await mw.awrap_model_call(_request(), model_handler)
    await asyncio.gather(mw.awrap_tool_call(_tool_request("a"), tool_handler), mw.awrap_tool_call(_tool_request("b"), tool_handler))
    assert 2 <= len(recorder.pings) <= 4


def test_sync_path_pings_and_stops() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL, max_pings=50)
    recorder = _Recorder()
    lock = threading.Lock()

    def model_handler(request: ModelRequest) -> ModelResponse:
        with lock:
            return recorder.respond(request, ("t1",))

    def tool_handler(request: ToolCallRequest) -> ToolMessage:
        time.sleep(INTERVAL * 3.5)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    mw.wrap_model_call(_request(), model_handler)
    mw.wrap_tool_call(_tool_request("t1"), tool_handler)
    pings = len(recorder.pings)
    assert 2 <= pings <= 4
    time.sleep(INTERVAL * 3)
    assert len(recorder.pings) == pings


async def test_tool_starting_after_cache_may_have_expired_is_not_pinged(monkeypatch: pytest.MonkeyPatch) -> None:
    # e.g. a tool call held for human review past the cache TTL: a ping would only rewrite the cache.
    monkeypatch.setattr("deepagents.middleware.cache_keepalive._LATE_GRACE_SECONDS", 0.0)
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()

    async def model_handler(request: ModelRequest) -> ModelResponse:
        return recorder.respond(request, ("t1",))

    async def tool_handler(request: ToolCallRequest) -> ToolMessage:
        await asyncio.sleep(INTERVAL * 3)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    await mw.awrap_model_call(_request(), model_handler)
    await asyncio.sleep(INTERVAL * 2)
    await mw.awrap_tool_call(_tool_request("t1"), tool_handler)
    assert recorder.pings == []


async def test_new_model_call_in_thread_replaces_the_pending_one() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorder = _Recorder()

    async def first(request: ModelRequest) -> ModelResponse:
        return recorder.respond(request, ("old",))

    async def second(_request: ModelRequest) -> ModelResponse:
        return ModelResponse(result=[AIMessage(content="final answer")])

    async def tool_handler(request: ToolCallRequest) -> ToolMessage:
        await asyncio.sleep(INTERVAL * 1.5)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    await mw.awrap_model_call(_request(), first)
    await mw.awrap_model_call(_request(), second)
    await mw.awrap_tool_call(_tool_request("old"), tool_handler)
    assert recorder.pings == []


async def test_threads_keep_separate_pending_calls() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    recorders = {"a": _Recorder(), "b": _Recorder()}

    async def run(thread_id: str) -> None:
        var_child_runnable_config.set({"configurable": {"thread_id": thread_id}})
        recorder = recorders[thread_id]

        async def model_handler(request: ModelRequest) -> ModelResponse:
            return recorder.respond(request, (f"{thread_id}-1",))

        async def tool_handler(request: ToolCallRequest) -> ToolMessage:
            await asyncio.sleep(INTERVAL * 1.5)
            return ToolMessage("done", tool_call_id=request.tool_call["id"])

        await mw.awrap_model_call(_request(), model_handler)
        await asyncio.sleep(0)  # let the other thread register its own model call
        await mw.awrap_tool_call(_tool_request(f"{thread_id}-1"), tool_handler)

    await asyncio.gather(run("a"), run("b"))
    assert len(recorders["a"].pings) == 1
    assert len(recorders["b"].pings) == 1


async def test_abandoned_threads_are_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    # e.g. a review nobody resumed: the entry must not hold the request forever.
    monkeypatch.setattr("deepagents.middleware.cache_keepalive._LATE_GRACE_SECONDS", 0.0)
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)

    async def register(thread_id: str) -> None:
        var_child_runnable_config.set({"configurable": {"thread_id": thread_id}})

        async def model_handler(request: ModelRequest) -> ModelResponse:
            return _Recorder().respond(request, (f"{thread_id}-1",))

        await mw.awrap_model_call(_request(), model_handler)

    await asyncio.gather(*(register(f"old-{i}") for i in range(5)))
    await asyncio.sleep(INTERVAL * 2)
    await asyncio.create_task(register("new"))
    assert list(mw._pending) == ["new"]


def test_parallel_sync_tool_calls_start_exactly_one_ping_loop() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL, max_pings=50)
    recorder = _Recorder()
    lock = threading.Lock()
    ids = tuple(f"t{i}" for i in range(8))

    def model_handler(request: ModelRequest) -> ModelResponse:
        with lock:
            return recorder.respond(request, ids)

    barrier = threading.Barrier(len(ids))

    def tool_handler(request: ToolCallRequest) -> ToolMessage:
        time.sleep(INTERVAL * 2.5)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    def run(tool_call_id: str) -> None:
        barrier.wait()
        mw.wrap_tool_call(_tool_request(tool_call_id), tool_handler)

    mw.wrap_model_call(_request(), model_handler)
    threads = [threading.Thread(target=run, args=(i,)) for i in ids]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert 1 <= len(recorder.pings) <= 3


def test_unknown_tool_call_passes_through() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    result = mw.wrap_tool_call(_tool_request("missing"), lambda r: ToolMessage("ok", tool_call_id=r.tool_call["id"]))
    assert isinstance(result, ToolMessage)
    assert result.content == "ok"


async def test_ping_is_tagged_nostream_so_message_streams_skip_it() -> None:
    mw = AnthropicCacheKeepaliveMiddleware(interval=INTERVAL)
    tags: list[list[str]] = []

    async def model_handler(_request: ModelRequest) -> ModelResponse:
        tags.append(ensure_config().get("tags") or [])
        return _response("t1") if len(tags) == 1 else ModelResponse(result=[AIMessage(content="")])

    async def tool_handler(request: ToolCallRequest) -> ToolMessage:
        await asyncio.sleep(INTERVAL * 1.5)
        return ToolMessage("done", tool_call_id=request.tool_call["id"])

    await mw.awrap_model_call(_request(), model_handler)
    await mw.awrap_tool_call(_tool_request("t1"), tool_handler)
    assert TAG_NOSTREAM not in tags[0]
    assert TAG_NOSTREAM in tags[1]
    assert "cache_keepalive" in tags[1]
