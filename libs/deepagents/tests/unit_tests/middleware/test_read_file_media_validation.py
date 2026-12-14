"""`read_file` rejects image payloads whose bytes contradict their extension."""

from __future__ import annotations

import base64
import struct
import zlib
from typing import TYPE_CHECKING, Any

from langchain.tools import ToolRuntime
from langchain_core.messages import ToolMessage

import deepagents.middleware.filesystem as filesystem_middleware
from deepagents.backends import StateBackend
from deepagents.backends.protocol import ReadResult
from deepagents.middleware.filesystem import FilesystemMiddleware, FilesystemState

if TYPE_CHECKING:
    import pytest

VALID_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
"""A real 1x1 RGBA PNG, 69 bytes."""


def _chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def _fake_png() -> bytes:
    """Signature + well-formed IHDR + garbage IDAT + no IEND: the file `file` calls a PNG."""
    ihdr = _chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 6, 0, 0, 0))
    idat = _chunk(b"IDAT", bytes((i * 37 + 11) % 256 for i in range(512)))
    return b"\x89PNG\r\n\x1a\n" + ihdr + idat


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


# ── 校验函数本身 ───────────────────────────────────────────


def test_valid_png_passes() -> None:
    raw = base64.b64decode(VALID_PNG_BASE64)
    assert filesystem_middleware._image_payload_problem(raw, "/a/real.png") is None


def test_fake_png_reports_missing_iend() -> None:
    problem = filesystem_middleware._image_payload_problem(_fake_png(), "/a/fake.png")
    assert problem is not None
    assert "IEND" in problem


def test_text_relabeled_as_png_reports_missing_signature() -> None:
    problem = filesystem_middleware._image_payload_problem(b"just some words\n", "/a/notes.png")
    assert problem == "PNG signature is missing"


def test_png_without_idat_is_rejected() -> None:
    raw = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0)) + _chunk(b"IEND", b"")
    assert filesystem_middleware._image_payload_problem(raw, "/a/empty.png") == "PNG has no IDAT chunk"


def test_png_with_impossible_dimensions_is_rejected() -> None:
    raw = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", 0, 0, 8, 6, 0, 0, 0)) + _chunk(b"IDAT", b"x") + _chunk(b"IEND", b"")
    problem = filesystem_middleware._image_payload_problem(raw, "/a/zero.png")
    assert problem is not None
    assert "impossible size" in problem


def test_truncated_jpeg_is_rejected() -> None:
    raw = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 20
    problem = filesystem_middleware._image_payload_problem(raw, "/a/clip.jpg")
    assert problem is not None
    assert "EOI" in problem


def test_complete_jpeg_passes() -> None:
    raw = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 20 + b"\xff\xd9"
    assert filesystem_middleware._image_payload_problem(raw, "/a/clip.jpeg") is None


def test_gif_without_trailer_is_rejected() -> None:
    problem = filesystem_middleware._image_payload_problem(b"GIF89a" + b"\x00" * 10, "/a/anim.gif")
    assert problem is not None
    assert "trailer" in problem


def test_webp_size_mismatch_is_rejected() -> None:
    raw = b"RIFF" + struct.pack("<I", 999) + b"WEBPVP8 " + b"\x00" * 8
    problem = filesystem_middleware._image_payload_problem(raw, "/a/pic.webp")
    assert problem is not None
    assert "declares" in problem


def test_heif_with_wrong_brand_is_rejected() -> None:
    raw = struct.pack(">I", 24) + b"ftyp" + b"mp42" + b"\x00" * 12
    problem = filesystem_middleware._image_payload_problem(raw, "/a/pic.heic")
    assert problem is not None
    assert "brand" in problem


def test_unknown_extension_is_not_checked() -> None:
    assert filesystem_middleware._image_payload_problem(b"whatever", "/a/doc.docx") is None


# ── read_file 工具层 ──────────────────────────────────────


def _read_via_middleware(path: str, payload: str) -> ToolMessage:
    """Invoke `read_file` against a backend that returns `payload` verbatim as base64."""

    class FakeBackend(StateBackend):
        def read(self, file_path: str, *, offset: int = 0, limit: int = 100) -> ReadResult:
            return ReadResult(file_data={"content": payload, "encoding": "base64"})

    middleware = FilesystemMiddleware(backend=FakeBackend())
    runtime = ToolRuntime(
        state=FilesystemState(messages=[], files={}),
        context=None,
        tool_call_id="media-check-1",
        store=None,
        stream_writer=lambda _: None,
        config={},
    )
    tool = next(tool for tool in middleware.tools if tool.name == "read_file")
    return tool.invoke({"file_path": path, "runtime": runtime})


def test_read_file_emits_image_block_for_real_png() -> None:
    result = _read_via_middleware("/app/real.png", VALID_PNG_BASE64)

    assert isinstance(result, ToolMessage)
    assert result.status == "success"
    assert isinstance(result.content, list)
    assert result.content[0]["type"] == "image"
    assert result.content[0]["mime_type"] == "image/png"


def test_read_file_refuses_fake_png_without_calling_the_model(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger=filesystem_middleware.__name__):
        result = _read_via_middleware("/app/fake.png", _b64(_fake_png()))

    assert result.status == "error"
    assert isinstance(result.content, str)
    assert "not a valid image" in result.content
    assert "IEND" in result.content
    assert "not sent to the model" in result.content
    # No image block may survive the rejection, or the provider would see it again.
    assert not result.content_blocks or all(block["type"] != "image" for block in result.content_blocks)
    assert "rejected malformed image" in caplog.text


def test_read_file_refuses_invalid_base64_image_payload() -> None:
    result = _read_via_middleware("/app/broken.png", "<base64_data>")

    assert result.status == "error"
    assert "not valid base64" in result.content


def test_read_file_still_accepts_non_image_binary() -> None:
    """`.docx` keeps its generic `file` block: only images are gated here."""
    result = _read_via_middleware("/app/report.docx", _b64(b"PK\x03\x04 not a real docx"))

    assert result.status == "success"
    assert isinstance(result.content, list)
    assert result.content[0]["type"] == "file"


def test_read_file_still_accepts_text() -> None:
    class TextBackend(StateBackend):
        def read(self, file_path: str, *, offset: int = 0, limit: int = 100) -> ReadResult:
            return ReadResult(file_data={"content": "hello\nworld\n", "encoding": "utf-8"}, total_lines=2, start_line=1, end_line=2)

    middleware = FilesystemMiddleware(backend=TextBackend())
    runtime = ToolRuntime(
        state=FilesystemState(messages=[], files={}),
        context=None,
        tool_call_id="text-1",
        store=None,
        stream_writer=lambda _: None,
        config={},
    )
    tool = next(tool for tool in middleware.tools if tool.name == "read_file")
    result: Any = tool.invoke({"file_path": "/app/a.txt", "runtime": runtime})

    assert result.status == "success"
    assert "hello" in result.content
