"""Boundary checks for Talon's shared file primitives."""

from typing import TYPE_CHECKING

import pytest

from deepagents_talon._files import open_private_writer, open_regular, read_bounded

if TYPE_CHECKING:
    from pathlib import Path


def test_overwrite_keeps_new_content_private(tmp_path: Path) -> None:
    path = tmp_path / "media"
    path.write_bytes(b"old")
    path.chmod(0o644)
    with path.open("rb") as old_reader:
        with open_private_writer(path, exclusive=False) as stream:
            stream.write(b"new")
        assert old_reader.read() == b"old"
    assert path.read_bytes() == b"new"
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("grow", [False, True])
def test_read_checks_byte_limit_after_open(tmp_path, grow):
    path = tmp_path / "data"
    path.write_bytes(b"1234")

    with open_regular(path, ValueError("invalid file"), max_size=4) as stream:
        if grow:
            with path.open("ab") as writer:
                writer.write(b"5")
            with pytest.raises(ValueError, match=r"^file grew past the cap$"):
                read_bounded(stream, 4, ValueError("file grew past the cap"))
        else:
            assert read_bounded(stream, 4, ValueError("file grew past the cap")) == b"1234"
