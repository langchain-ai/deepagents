import base64
import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain.agents.middleware.types import ExtendedModelResponse, ModelRequest, ModelResponse, ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from deepagents.backends import FilesystemBackend, StateBackend
from deepagents.middleware import BackendBlobStore, BlobStore
from deepagents.middleware._blob_offload import _BLOB_REF_KEY, _MISSING_BLOB_TEXT
from deepagents.middleware.filesystem import FilesystemMiddleware

PNG = b"\x89PNG\r\n\x1a\n fake image bytes"
PNG_B64 = base64.b64encode(PNG).decode("ascii")
PNG_DIGEST = hashlib.sha256(PNG).hexdigest()


def _request(tool_name: str = "read_file") -> ToolCallRequest:
    runtime = ToolRuntime(state={}, context=None, tool_call_id="call_1", store=None, stream_writer=lambda _: None, config={})
    return ToolCallRequest(runtime=runtime, tool_call={"id": "call_1", "name": tool_name, "args": {}}, state={}, tool=None)


def _media_message() -> ToolMessage:
    return ToolMessage(
        content_blocks=[{"type": "image", "base64": PNG_B64, "mime_type": "image/png"}],
        name="read_file",
        tool_call_id="call_1",
    )


def _capture_model_call(middleware: FilesystemMiddleware, messages: list[Any]) -> list[Any]:
    captured: list[ModelRequest] = []

    def handler(request: ModelRequest) -> ModelResponse:
        captured.append(request)
        return ModelResponse(result=[AIMessage(content="ok")])

    middleware.wrap_model_call(ModelRequest(model=None, messages=messages, tools=[]), handler)
    return list(captured[0].messages)


class _MemoryBlobStore(BlobStore):
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}

    def put(self, blobs: Sequence[tuple[str, bytes]]) -> list[str | None]:
        self.blobs.update(blobs)
        return [None] * len(blobs)

    def get(self, digests: Sequence[str]) -> list[bytes | None]:
        return [self.blobs.get(digest) for digest in digests]


def test_other_tools_are_offloaded(tmp_path: Path) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    message = _media_message().model_copy(update={"id": "custom_result", "name": "custom_tool"})

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert isinstance(result, ToolMessage)
    assert result.content == [{"type": "image", "mime_type": "image/png", _BLOB_REF_KEY: PNG_DIGEST}]
    assert (tmp_path / "blobs" / PNG_DIGEST).read_bytes() == PNG


@pytest.mark.parametrize(
    ("block", "stub"),
    [
        (
            {"type": "image", "url": f"data:image/png;base64,{PNG_B64}"},
            {"type": "image", "mime_type": "image/png", _BLOB_REF_KEY: PNG_DIGEST},
        ),
        (
            {"type": "image", "url": f"data:image/png;base64,{PNG_B64}", "mime_type": "image/webp", "id": "img"},
            {"type": "image", "mime_type": "image/webp", "id": "img", _BLOB_REF_KEY: PNG_DIGEST},
        ),
        (
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{PNG_B64}"}},
            {"type": "image", "mime_type": "image/jpeg", _BLOB_REF_KEY: PNG_DIGEST},
        ),
    ],
)
def test_data_url_media_is_offloaded(tmp_path: Path, block: dict[str, Any], stub: dict[str, Any]) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    message = ToolMessage(content=[{"type": "text", "text": "Screenshot."}, block], name="browser_screenshot", tool_call_id="call_1")

    result = middleware.wrap_tool_call(_request("browser_screenshot"), lambda _: message)

    assert isinstance(result, ToolMessage)
    assert result.content == [{"type": "text", "text": "Screenshot."}, stub]
    sent = _capture_model_call(middleware, [result])
    assert sent[0].content[1] == {key: value for key, value in stub.items() if key != _BLOB_REF_KEY} | {"base64": PNG_B64}


@pytest.mark.parametrize("url", ["https://example.com/a.png", "data:image/svg+xml,<svg/>", "data:image/png;base64,not base64!"])
def test_non_inline_urls_stay(tmp_path: Path, url: str) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    message = ToolMessage(content=[{"type": "image", "url": url}], name="custom_tool", tool_call_id="call_1")

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert result is message


@pytest.mark.parametrize("use_async", [False, True])
async def test_custom_blob_store_offloads_and_rehydrates(*, use_async: bool) -> None:
    store = _MemoryBlobStore()
    middleware = FilesystemMiddleware(backend=StateBackend(), offload_binary_content=store)
    human = HumanMessage(id="human_1", content=[{"type": "text", "text": "Look"}, {"type": "image", "base64": PNG_B64, "mime_type": "image/png"}])
    captured: list[ModelRequest] = []

    def handler(request: ModelRequest) -> ModelResponse:
        captured.append(request)
        return ModelResponse(result=[AIMessage(content="ok")])

    async def ahandler(request: ModelRequest) -> ModelResponse:
        return handler(request)

    request = ModelRequest(model=None, messages=[human], state={"messages": [human]}, tools=[])
    result = await middleware.awrap_model_call(request, ahandler) if use_async else middleware.wrap_model_call(request, handler)

    assert store.blobs == {PNG_DIGEST: PNG}
    assert isinstance(result, ExtendedModelResponse)
    [stubbed] = result.command.update["messages"]
    assert stubbed.content[1] == {"type": "image", "mime_type": "image/png", _BLOB_REF_KEY: PNG_DIGEST}
    assert captured[0].messages[0].content[1]["base64"] == PNG_B64

    fresh = FilesystemMiddleware(backend=StateBackend(), offload_binary_content=store)
    assert _capture_model_call(fresh, [stubbed])[0].content[1]["base64"] == PNG_B64


def test_state_backend_with_custom_store_does_not_warn(recwarn: pytest.WarningsRecorder) -> None:
    FilesystemMiddleware(backend=StateBackend(), offload_binary_content=_MemoryBlobStore())

    assert not [warning for warning in recwarn if "offload_binary_content" in str(warning.message)]


def test_backend_blob_store_reports_each_upload_error(tmp_path: Path) -> None:
    store = BackendBlobStore(FilesystemBackend(root_dir=tmp_path, virtual_mode=True), prefix="/blobs/")

    assert store.put([(PNG_DIGEST, PNG)]) == [None]
    assert store.get([PNG_DIGEST, "0" * 64]) == [PNG, None]
    assert (tmp_path / "blobs" / PNG_DIGEST).read_bytes() == PNG


def test_command_results_offload_every_message(tmp_path: Path) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    frames = HumanMessage(
        content=[
            {"type": "text", "text": "Frame at t=0"},
            {"type": "image", "base64": PNG_B64, "mime_type": "image/jpeg"},
        ],
        additional_kwargs={"read_file_media_result": True},
    )
    command = Command(update={"messages": [ToolMessage(content="sampled", name="read_file", tool_call_id="call_1"), frames]})

    result = middleware.wrap_tool_call(_request(), lambda _: command)

    assert isinstance(result, Command)
    stubbed = result.update["messages"][1]
    assert stubbed.content[1] == {"type": "image", "mime_type": "image/jpeg", _BLOB_REF_KEY: PNG_DIGEST}
    assert stubbed.additional_kwargs["read_file_media_result"] is True


def test_tampered_blob_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / PNG_DIGEST).write_bytes(b"not the original bytes")
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = ToolMessage(
        content=[{"type": "image", "mime_type": "image/png", _BLOB_REF_KEY: PNG_DIGEST}],
        name="read_file",
        tool_call_id="call_1",
    )

    sent = _capture_model_call(middleware, [stubbed])

    assert sent[0].content == [{"type": "text", "text": _MISSING_BLOB_TEXT}]


@pytest.mark.parametrize("ref", ["../../etc/passwd", [], {}, 123, None])
def test_malformed_ref_becomes_text_notice(tmp_path: Path, ref: object) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = ToolMessage(
        content=[{"type": "image", "mime_type": "image/png", _BLOB_REF_KEY: ref}],
        name="read_file",
        tool_call_id="call_1",
    )

    sent = _capture_model_call(middleware, [stubbed])

    assert sent[0].content == [{"type": "text", "text": _MISSING_BLOB_TEXT}]


def test_upload_failure_keeps_payload_inline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FilesystemBackend(root_dir=tmp_path)

    def fail(_files: list[tuple[str, bytes]]) -> list[Any]:
        msg = "sandbox unavailable"
        raise RuntimeError(msg)

    monkeypatch.setattr(backend, "upload_files", fail)
    middleware = FilesystemMiddleware(backend=backend, offload_binary_content=True)

    result = middleware.wrap_tool_call(_request(), lambda _: _media_message())

    assert isinstance(result, ToolMessage)
    assert result.content[0]["base64"] == PNG_B64
