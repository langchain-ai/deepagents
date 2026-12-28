"""Exercise the shared async attachment downloader through its HTTP entry point."""

import asyncio
from typing import TYPE_CHECKING

import httpx
import pytest

from deepagents_talon.channels.base import ChannelMediaError, download_bounded_media

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_CHUNK = b"x" * (64 * 1024)
_LIMIT = len(_CHUNK) + 1
_URL = "https://example.com/media"


def _client(length: str | None, chunks: list[bytes | Exception]) -> httpx.AsyncClient:
    async def stream() -> AsyncIterator[bytes]:
        for chunk in chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def respond(_request: httpx.Request) -> httpx.Response:
        headers = {} if length is None else {"content-length": length}
        return httpx.Response(200, headers=headers, content=stream())

    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


@pytest.mark.parametrize(
    ("length", "tail"),
    [(None, b"y"), ("invalid", b"y"), (str(_LIMIT), b"y"), (str(len(_CHUNK)), b"")],
)
async def test_download_within_size_limit_is_private(
    tmp_path: Path, length: str | None, tail: bytes
) -> None:
    destination = tmp_path / "media.bin"
    destination.write_bytes(b"previous")
    destination.chmod(0o644)

    async with _client(length, [_CHUNK, tail]) as client:
        await download_bounded_media(client, _URL, destination, max_bytes=_LIMIT)

    assert destination.read_bytes() == _CHUNK + tail
    assert destination.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize(
    ("length", "chunks", "error"),
    [
        (str(_LIMIT + 1), [], "too large"),
        (None, [_CHUNK, b"yz"], "too large"),
        ("invalid", [_CHUNK, b"yz"], "too large"),
        (str(_LIMIT), [_CHUNK], "incomplete"),
        (None, [_CHUNK, httpx.ReadError("connection reset")], "request failed"),
    ],
    ids=["declared-overflow", "stream-overflow", "malformed-length", "short-body", "read-failure"],
)
@pytest.mark.parametrize("existing", [False, True])
async def test_failed_download_preserves_destination(
    tmp_path: Path,
    length: str | None,
    chunks: list[bytes | Exception],
    error: str,
    *,
    existing: bool,
) -> None:
    destination = tmp_path / "media.bin"
    if existing:
        destination.write_bytes(b"previous")

    async with _client(length, chunks) as client:
        with pytest.raises(ChannelMediaError, match=error):
            await download_bounded_media(client, _URL, destination, max_bytes=_LIMIT)

    if existing:
        assert destination.read_bytes() == b"previous"
    assert await asyncio.to_thread(lambda: list(tmp_path.iterdir())) == (
        [destination] if existing else []
    )
