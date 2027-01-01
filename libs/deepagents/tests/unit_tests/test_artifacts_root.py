"""Tests for artifacts_root parameterization."""

import json
import re
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from deepagents.backends import CompositeBackend, FilesystemBackend
from deepagents.backends.langsmith import LangSmithSandbox
from deepagents.backends.protocol import BackendProtocol, WriteResult
from deepagents.backends.sandbox import MAX_OUTPUT_BYTES, TRUNCATION_MSG
from deepagents.backends.state import StateBackend
from deepagents.backends.store import StoreBackend
from deepagents.middleware._overflow_clip import _aclip_overflow_tail, _clip_overflow_tail
from deepagents.middleware.filesystem import FilesystemMiddleware
from deepagents.middleware.summarization import create_summarization_middleware
from tests.unit_tests.chat_model import GenericFakeChatModel as FakeChatModel


def _make_store_backend():
    mem_store = InMemoryStore()
    return StoreBackend(store=mem_store, namespace=lambda _ctx: ("filesystem",))


def _make_composite_backend(*, artifacts_root: str = "/"):
    return CompositeBackend(
        default=_make_store_backend(),
        routes={},
        artifacts_root=artifacts_root,
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("routing", ["direct", "default", "routed"])
@pytest.mark.parametrize("resolved_path", ["/sandbox/large_tool_results/call_1", None])
async def test_eviction_advertises_backend_path(*, asynchronous: bool, routing: str, resolved_path: str | None) -> None:
    backend = Mock(spec=BackendProtocol)
    backend.write.return_value = WriteResult(path=resolved_path)
    backend.awrite = AsyncMock(return_value=WriteResult(path=resolved_path))
    requested = "/large_tool_results/call_1"
    if routing == "default":
        backend = CompositeBackend(default=backend, routes={})
    elif routing == "routed":
        backend = CompositeBackend(default=StateBackend(), routes={"/large_tool_results/": backend})
    middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)
    message = ToolMessage(content="x" * 5000, tool_call_id="call_1")

    result = await middleware._aintercept_large_tool_result(message) if asynchronous else middleware._intercept_large_tool_result(message)

    expected = requested if routing == "routed" else resolved_path or requested
    assert isinstance(result, ToolMessage)
    assert f"at this path: {expected}" in result.content


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_single_line_offload_read_continues_without_loss(tmp_path: Path, *, asynchronous: bool) -> None:
    backend = CompositeBackend(default=FilesystemBackend(root_dir=tmp_path, virtual_mode=True), routes={}, artifacts_root="/artifacts")
    middleware = FilesystemMiddleware(backend=backend)
    source = json.dumps({"items": [f"item-{i:04}-é" for i in range(5785)]}, ensure_ascii=False, separators=(",", ":"))
    message = ToolMessage(content=source, tool_call_id="json_result")
    path = "/artifacts/large_tool_results/json_result"
    evicted = await middleware._aintercept_large_tool_result(message) if asynchronous else middleware._intercept_large_tool_result(message)
    assert path in evicted.content
    reader = next(tool for tool in middleware.tools if tool.name == "read_file")
    read = reader.ainvoke if asynchronous else reader.invoke
    runtime = ToolRuntime(state={}, context=None, tool_call_id="read", store=None, stream_writer=lambda _: None, config={})

    offset = char_offset = 0
    chunks = []
    for _ in range(20):
        args = {"runtime": runtime, "file_path": path, "limit": 1, "offset": offset, "char_offset": char_offset}
        result = await read(args) if asynchronous else read(args)
        assert result.status == "success"
        assert len(result.text) <= 8000
        header, chunk = result.text.split("@@\n", 1)
        assert chunk
        chunks.append(chunk)
        cursor = re.search(r"continue with offset=(\d+), char_offset=(\d+)", header)
        if cursor is None:
            break
        offset, char_offset = map(int, cursor.groups())
        assert "next offset" not in header
    assert len(chunks) > 1
    assert "".join(chunks) == source
    assert backend.download_files([path])[0].content == source.encode()

    ordinary_path = "/artifacts/large_tool_results_backup/result"
    assert backend.write(ordinary_path, source).error is None
    args = {"runtime": runtime, "file_path": ordinary_path, "limit": 1}
    ordinary = await read(args) if asynchronous else read(args)
    assert len(ordinary.text) > 75_000
    assert "char_offset=" not in ordinary.text


def test_multiline_offload_read_resumes_at_next_unshown_line() -> None:
    backend = _make_store_backend()
    path = "/large_tool_results/multiline_result"
    rows = [f"row-{i:03} " + "x" * 810 for i in range(110)]
    middleware = FilesystemMiddleware(backend=backend)
    evicted = middleware._intercept_large_tool_result(ToolMessage(content="\n".join(rows), tool_call_id="multiline_result"))
    assert path in evicted.content
    reader = next(tool for tool in middleware.tools if tool.name == "read_file")
    runtime = ToolRuntime(state={}, context=None, tool_call_id="read", store=None, stream_writer=lambda _: None, config={})

    offset = 0
    seen = []
    for _ in range(20):
        result = reader.invoke({"runtime": runtime, "file_path": path, "offset": offset, "limit": 100})
        assert result.status == "success"
        assert len(result.text) <= 8000
        header, body = result.text.split("@@\n", 1)
        seen.extend(body.split("\n"))
        cursor = re.search(r"next offset (\d+)", header)
        if cursor is None:
            break
        offset = int(cursor[1])
        assert offset == len(seen)
    assert seen == rows


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_overflow_read_preview_does_not_keep_stale_cursor(*, asynchronous: bool) -> None:
    backend = _make_store_backend()
    path = "/large_tool_results/overflow"
    source = "abcd" * 5000
    assert backend.write(path, source).error is None
    reader = next(tool for tool in FilesystemMiddleware(backend=backend).tools if tool.name == "read_file")
    args = {"file_path": path, "offset": 0, "limit": 1, "char_offset": 17}
    runtime = ToolRuntime(state={}, context=None, tool_call_id="read", store=None, stream_writer=lambda _: None, config={})
    page = reader.invoke({**args, "runtime": runtime})
    assert "continue with offset=" in page.text
    call = AIMessage(content="", tool_calls=[{"name": "read_file", "id": "read", "args": args}])
    options = {"keep": ("tokens", 1), "max_input_tokens": None, "token_counter": len, "large_tool_results_prefix": "/large_tool_results"}
    if asynchronous:
        _, [clipped] = await _aclip_overflow_tail([call, page], backend, **options)
    else:
        _, [clipped] = _clip_overflow_tail([call, page], backend, **options)
    assert "continue with offset=" not in clipped.text
    assert "same starting point with a smaller limit" in clipped.text
    assert "If one line is still too large, use grep" in clipped.text
    assert source[17:1017] in clipped.text
    assert reader.invoke({**args, "runtime": runtime}).text == page.text


def test_offload_read_discloses_capped_sandbox_line() -> None:
    sdk = Mock()
    sdk.read.return_value = ("x" * (MAX_OUTPUT_BYTES + 100) + "\nfollowing line").encode()
    backend = LangSmithSandbox(sandbox=sdk)
    reader = next(tool for tool in FilesystemMiddleware(backend=backend).tools if tool.name == "read_file")
    runtime = ToolRuntime(state={}, context=None, tool_call_id="read", store=None, stream_writer=lambda _: None, config={})
    args = {"runtime": runtime, "file_path": "/large_tool_results/capped", "limit": 1}
    page = reader.invoke(args)
    assert "unavailable through read_file" in page.text
    assert "continue with offset=0, char_offset=" in page.text
    assert len(page.text) <= 8000

    prefix_length = MAX_OUTPUT_BYTES - len(TRUNCATION_MSG.encode())
    last_page = reader.invoke({**args, "char_offset": prefix_length - 10})
    assert "unavailable through read_file" in last_page.text
    assert "next offset" not in last_page.text
    assert "continue with offset=" not in last_page.text
    assert last_page.text.split("@@\n", 1)[1] == "x" * 10


class TestCompositeBackendArtifactsRoot:
    def test_default_artifacts_root(self) -> None:
        backend = CompositeBackend(default=StateBackend(), routes={})
        assert backend.artifacts_root == "/"

    def test_custom_artifacts_root(self) -> None:
        backend = CompositeBackend(default=StateBackend(), routes={}, artifacts_root="/workspace")
        assert backend.artifacts_root == "/workspace"


class TestFilesystemMiddlewareArtifactsRoot:
    def test_trailing_slash_normalized(self) -> None:
        backend = _make_composite_backend(artifacts_root="/workspace/")
        mw = FilesystemMiddleware(backend=backend)
        assert mw._large_tool_results_prefix == "/workspace/large_tool_results"
        assert mw._conversation_history_prefix == "/workspace/conversation_history"

    def test_large_tool_result_eviction_uses_artifacts_root(self) -> None:
        backend = _make_composite_backend(artifacts_root="/workspace")
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        large_content = "x" * 5000
        msg = ToolMessage(content=large_content, tool_call_id="evict_123")
        result = mw._intercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert "/workspace/large_tool_results/evict_123" in result.content
        [resp] = backend.download_files(["/workspace/large_tool_results/evict_123"])
        assert resp.error is None
        assert resp.content is not None
        assert resp.content == b"x" * 5000

    def test_long_tool_call_id_uses_bounded_path(self) -> None:
        backend = _make_store_backend()
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)
        tool_call_id = "call_" + "thought_signature" * 300
        path = f"/large_tool_results/call-{sha256(tool_call_id.encode()).hexdigest()}"
        msg = ToolMessage(content="x" * 5000, tool_call_id=tool_call_id)

        result = mw._intercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == tool_call_id
        assert path in result.content
        assert f"{tool_call_id[:32]}..." in result.content
        assert tool_call_id not in result.content
        [resp] = backend.download_files([path])
        assert resp.content == b"x" * 5000

    def test_large_tool_result_eviction_default_root(self) -> None:
        backend = _make_store_backend()
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        large_content = "x" * 5000
        msg = ToolMessage(content=large_content, tool_call_id="evict_456")
        result = mw._intercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert "/large_tool_results/evict_456" in result.content
        [resp] = backend.download_files(["/large_tool_results/evict_456"])
        assert resp.error is None
        assert resp.content is not None
        assert resp.content == b"x" * 5000


class TestCreateSummarizationMiddlewareArtifactsRoot:
    def test_default_history_path_prefix(self) -> None:
        backend = _make_store_backend()
        model = FakeChatModel(messages=iter([]))
        mw = create_summarization_middleware(model, backend)
        assert mw._history_path_prefix == "/conversation_history"

    def test_trailing_slash_normalized(self) -> None:
        backend = _make_composite_backend(artifacts_root="/workspace/")
        model = FakeChatModel(messages=iter([]))
        mw = create_summarization_middleware(model, backend)
        assert mw._history_path_prefix == "/workspace/conversation_history"

    def test_root_slash_no_double_slash(self) -> None:
        backend = _make_store_backend()
        model = FakeChatModel(messages=iter([]))
        mw = create_summarization_middleware(model, backend)
        assert mw._history_path_prefix == "/conversation_history"


class TestCompositeBackendEvictionArtifactsRoot:
    """Tests for eviction with CompositeBackend and custom artifacts_root."""

    def test_large_tool_result_eviction(self) -> None:
        """Large tool result eviction writes to the custom artifacts_root path."""
        backend = _make_composite_backend(artifacts_root="/workspace")
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        large_content = "x" * 5000
        msg = ToolMessage(content=large_content, tool_call_id="evict_ws")
        result = mw._intercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert "/workspace/large_tool_results/evict_ws" in result.content
        [resp] = backend.download_files(["/workspace/large_tool_results/evict_ws"])
        assert resp.error is None
        assert resp.content is not None
        assert resp.content == b"x" * 5000
        [resp] = backend.download_files(["/large_tool_results/evict_ws"])
        assert resp.content is None


class TestAsyncEvictionArtifactsRoot:
    """Tests for async eviction paths with custom artifacts_root."""

    async def test_long_tool_call_id_uses_bounded_path(self) -> None:
        backend = _make_store_backend()
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)
        tool_call_id = "call_" + "thought_signature" * 300
        path = f"/large_tool_results/call-{sha256(tool_call_id.encode()).hexdigest()}"
        msg = ToolMessage(content="x" * 5000, tool_call_id=tool_call_id)

        result = await mw._aintercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == tool_call_id
        assert path in result.content
        assert f"{tool_call_id[:32]}..." in result.content
        assert tool_call_id not in result.content
        [resp] = await backend.adownload_files([path])
        assert resp.content == b"x" * 5000

    async def test_async_large_tool_result_eviction_uses_artifacts_root(self) -> None:
        backend = _make_composite_backend(artifacts_root="/workspace")
        mw = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        large_content = "x" * 5000
        msg = ToolMessage(content=large_content, tool_call_id="async_evict_123")
        result = await mw._aintercept_large_tool_result(msg)

        assert isinstance(result, ToolMessage)
        assert "/workspace/large_tool_results/async_evict_123" in result.content
        [resp] = await backend.adownload_files(["/workspace/large_tool_results/async_evict_123"])
        assert resp.error is None
        assert resp.content is not None
        assert resp.content == b"x" * 5000
