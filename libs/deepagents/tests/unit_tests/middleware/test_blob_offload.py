import base64
import hashlib
from pathlib import Path
from typing import Any

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from deepagents.backends import FilesystemBackend
from deepagents.middleware._blob_offload import _BLOB_REF_KEY, _MISSING_BLOB_TEXT
from deepagents.middleware.filesystem import FilesystemMiddleware

PNG = b"\x89PNG\r\n\x1a\n fake image bytes"
PNG_B64 = base64.b64encode(PNG).decode("ascii")
PNG_DIGEST = hashlib.sha256(PNG).hexdigest()


def _ref(digest: object = PNG_DIGEST) -> dict[str, Any]:
    """Blob reference fields of a stub block as written today."""
    return {"extras": {_BLOB_REF_KEY: digest}}


def _legacy_ref(digest: object = PNG_DIGEST) -> dict[str, Any]:
    """Blob reference fields of a stub block written before the digest moved under `extras`."""
    return {_BLOB_REF_KEY: digest}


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


def test_other_tools_are_offloaded(tmp_path: Path) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    message = _media_message().model_copy(update={"id": "custom_result", "name": "custom_tool"})

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert isinstance(result, ToolMessage)
    assert result.content == [{"type": "image", "mime_type": "image/png", "extras": {_BLOB_REF_KEY: PNG_DIGEST}}]
    assert (tmp_path / "blobs" / PNG_DIGEST).read_bytes() == PNG


@pytest.mark.parametrize(
    ("block", "stub"),
    [
        (
            {"type": "image", "url": f"data:image/png;base64,{PNG_B64}"},
            {"type": "image", "mime_type": "image/png", **_ref()},
        ),
        (
            {"type": "image", "url": f"data:image/png;base64,{PNG_B64}", "mime_type": "image/webp", "id": "img"},
            {"type": "image", "mime_type": "image/webp", "id": "img", **_ref()},
        ),
        (
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{PNG_B64}"}},
            {"type": "image", "mime_type": "image/jpeg", **_ref()},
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
    assert sent[0].content[1] == {key: value for key, value in stub.items() if key != "extras"} | {"base64": PNG_B64}


@pytest.mark.parametrize("url", ["https://example.com/a.png", "data:image/svg+xml,<svg/>", "data:image/png;base64,not base64!"])
def test_non_inline_urls_stay(tmp_path: Path, url: str) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    message = ToolMessage(content=[{"type": "image", "url": url}], name="custom_tool", tool_call_id="call_1")

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert result is message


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
    assert stubbed.content[1] == {"type": "image", "mime_type": "image/jpeg", **_ref()}
    assert stubbed.additional_kwargs["read_file_media_result"] is True


def test_existing_extras_are_kept(tmp_path: Path) -> None:
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    block = {"type": "image", "base64": PNG_B64, "mime_type": "image/png", "extras": {"source": "camera"}}
    message = ToolMessage(content=[block], name="custom_tool", tool_call_id="call_1")

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert isinstance(result, ToolMessage)
    assert result.content == [{"type": "image", "mime_type": "image/png", "extras": {"source": "camera", _BLOB_REF_KEY: PNG_DIGEST}}]
    assert block["extras"] == {"source": "camera"}
    sent = _capture_model_call(middleware, [result])
    assert sent[0].content == [block]


@pytest.mark.parametrize("ref", [_ref(), _legacy_ref()], ids=["extras", "legacy"])
def test_stubs_are_rehydrated(tmp_path: Path, ref: dict[str, Any]) -> None:
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / PNG_DIGEST).write_bytes(PNG)
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = HumanMessage(content=[{"type": "text", "text": "Look."}, {"type": "image", "mime_type": "image/png", "id": "img", **ref}])

    sent = _capture_model_call(middleware, [stubbed])

    assert sent[0].content == [{"type": "text", "text": "Look."}, {"type": "image", "mime_type": "image/png", "id": "img", "base64": PNG_B64}]


@pytest.mark.parametrize("ref", [_ref(), _legacy_ref()], ids=["extras", "legacy"])
def test_stubs_are_not_reoffloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref: dict[str, Any]) -> None:
    backend = FilesystemBackend(root_dir=tmp_path)
    uploads: list[list[tuple[str, bytes]]] = []
    monkeypatch.setattr(backend, "upload_files", lambda files: uploads.append(files) or [])
    middleware = FilesystemMiddleware(backend=backend, offload_binary_content=True)
    message = ToolMessage(content=[{"type": "image", "mime_type": "image/png", **ref}], name="custom_tool", tool_call_id="call_1")

    result = middleware.wrap_tool_call(_request("custom_tool"), lambda _: message)

    assert result is message
    assert uploads == []


def test_extras_ref_wins_over_legacy_ref(tmp_path: Path) -> None:
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / PNG_DIGEST).write_bytes(PNG)
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = HumanMessage(content=[{"type": "image", "mime_type": "image/png", **_legacy_ref("0" * 64), **_ref()}])

    sent = _capture_model_call(middleware, [stubbed])

    assert sent[0].content == [{"type": "image", "mime_type": "image/png", "base64": PNG_B64}]


@pytest.mark.parametrize("ref", [_ref, _legacy_ref], ids=["extras", "legacy"])
def test_tampered_blob_is_rejected(tmp_path: Path, ref: Any) -> None:  # noqa: ANN401
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / PNG_DIGEST).write_bytes(b"not the original bytes")
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = ToolMessage(
        content=[{"type": "image", "mime_type": "image/png", **ref()}],
        name="read_file",
        tool_call_id="call_1",
    )

    sent = _capture_model_call(middleware, [stubbed])

    assert sent[0].content == [{"type": "text", "text": _MISSING_BLOB_TEXT}]


@pytest.mark.parametrize("shape", [_ref, _legacy_ref], ids=["extras", "legacy"])
@pytest.mark.parametrize("ref", ["../../etc/passwd", [], {}, 123, None])
def test_malformed_ref_becomes_text_notice(tmp_path: Path, ref: object, shape: Any) -> None:  # noqa: ANN401
    middleware = FilesystemMiddleware(backend=FilesystemBackend(root_dir=tmp_path), offload_binary_content=True)
    stubbed = ToolMessage(
        content=[{"type": "image", "mime_type": "image/png", **shape(ref)}],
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
