"""Exercise attachment downloads through their HTTP entry points."""

from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from deepagents_talon.channels import slack
from deepagents_talon.channels.base import ChannelMediaError
from deepagents_talon.channels.discord import _download_attachment_file
from deepagents_talon.channels.telegram import _download_file

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

_CHUNK = b"x" * (64 * 1024)
_LIMIT = len(_CHUNK) + 1

_DOWNLOADS = [
    pytest.param(partial(_download_file, "https://api.telegram.org/file"), id="telegram"),
    pytest.param(partial(_download_attachment_file, "https://cdn.discordapp.com/a"), id="discord"),
]


def _download_slack(destination: Path, timeout: float, max_bytes: int) -> None:
    slack.download_slack_file(
        "https://files.slack.com/a", destination, token="", timeout=timeout, max_bytes=max_bytes
    )


@pytest.mark.parametrize("download", _DOWNLOADS)
@pytest.mark.parametrize(
    ("length", "tail"), [(None, b"y"), ("invalid", b"y"), (str(_LIMIT), b"y"), (str(_LIMIT), b"")]
)
def test_download_within_size_limit_is_private(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    download: Callable[[Path, float, int], None],
    length: str | None,
    tail: bytes,
) -> None:
    response = Mock(headers={} if length is None else {"content-length": length})
    response.read.side_effect = [_CHUNK, tail, b""]
    monkeypatch.setattr("urllib.request.urlopen", Mock(return_value=nullcontext(response)))
    destination = tmp_path / "media.bin"
    destination.write_bytes(b"previous")
    destination.chmod(0o644)

    download(destination, 1, _LIMIT)

    assert destination.read_bytes() == _CHUNK + tail
    assert destination.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("download", [*_DOWNLOADS, pytest.param(_download_slack, id="slack")])
@pytest.mark.parametrize(
    ("headers", "reads", "error"),
    [
        ({"content-length": str(_LIMIT + 1)}, [], ChannelMediaError),
        ({}, [_CHUNK, b"yz"], ChannelMediaError),
        ({"content-length": "invalid"}, [_CHUNK, b"yz"], ChannelMediaError),
        ({}, [_CHUNK, ConnectionResetError("connection reset")], ConnectionResetError),
    ],
    ids=["declared-overflow", "stream-overflow", "malformed-length", "read-failure"],
)
@pytest.mark.parametrize("existing", [False, True])
def test_failed_download_preserves_destination(  # noqa: PLR0913  # Fixtures and independent failure cases.
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    download: Callable[[Path, float, int], None],
    headers: dict[str, str],
    reads: list[bytes | Exception],
    error: type[Exception],
    *,
    existing: bool,
) -> None:
    response = Mock(headers=headers)
    response.read.side_effect = reads
    opener = Mock(return_value=nullcontext(response))
    monkeypatch.setattr("urllib.request.urlopen", opener)
    monkeypatch.setattr(slack, "_build_opener", lambda: Mock(open=opener))
    destination = tmp_path / "media.bin"
    if existing:
        destination.write_bytes(b"previous")

    with pytest.raises(error):
        download(destination, 1, _LIMIT)

    if existing:
        assert destination.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == ([destination] if existing else [])
