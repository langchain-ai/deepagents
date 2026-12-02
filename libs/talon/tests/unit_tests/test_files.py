"""Boundary checks for Talon's shared file primitives."""

import pytest

from deepagents_talon._files import open_regular, read_bounded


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
