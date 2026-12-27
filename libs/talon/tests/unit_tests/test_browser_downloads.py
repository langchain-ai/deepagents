"""TB-09 staging admission and completed-file publication."""

import errno
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from deepagents_talon import browser_downloads
from deepagents_talon.browser_downloads import BrowserDownloads, bounded_volume


@pytest.fixture
def intake(tmp_path):
    downloads = BrowserDownloads(tmp_path, None)
    downloads.bind("frame", "conversation/../A", lambda: 1)
    return downloads


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "a\\b", "..", "a.CRDOWNLOAD", "a\nfile"]
)
def test_rejects_unsafe_names(intake, name):
    guid = str(uuid4())
    assert not intake.begin("frame", guid, name)
    assert not intake.begin("frame", "../outside", "safe.txt")
    assert not intake.begin("unknown", guid, "safe.txt")
    intake.progress(guid, "completed", 0, 0)
    assert not list(intake.incoming.parent.glob("public/*/*"))


@pytest.mark.parametrize("kind", ["symlink", "hardlink", "partial", "short", "canceled"])
def test_does_not_publish_untrusted_or_partial_file(intake, tmp_path, kind):
    guid = str(uuid4())
    source = intake.incoming / guid
    outside = tmp_path / "outside"
    outside.write_bytes(b"secret")
    if kind == "symlink":
        source.symlink_to(outside)
    elif kind == "hardlink":
        source.hardlink_to(outside)
    elif kind == "partial":
        source.with_suffix(".crdownload").write_bytes(b"secret")
    else:
        source.write_bytes(b"short")
    assert intake.begin("frame", guid, "safe.txt")
    intake.progress(guid, "canceled" if kind == "canceled" else "completed", 6, 6)
    assert not list(intake.incoming.iterdir())
    assert not list(tmp_path.glob("public/*/*"))
    assert outside.read_bytes() == b"secret"


def _complete(intake, name, payload):
    guid = str(uuid4())
    assert intake.begin("frame", guid, name)
    (intake.incoming / guid).write_bytes(payload)
    intake.progress(guid, "completed", len(payload), len(payload))


def test_scope_byte_and_count_caps_and_no_overwrite(intake, tmp_path, monkeypatch):
    monkeypatch.setattr(browser_downloads, "_FILE_LIMIT", 4)
    monkeypatch.setattr(browser_downloads, "_SCOPE_LIMIT", 5)
    monkeypatch.setattr(browser_downloads, "_SCOPE_FILES", 2)
    _complete(intake, "foo.txt", b"abcd")
    _complete(intake, "foo.txt", b"too")
    _complete(intake, "large.txt", b"12345")
    _complete(intake, "foo.txt", b"x")
    _complete(intake, "empty.txt", b"")
    files = {p.name: p.read_bytes() for p in tmp_path.glob("public/*/*")}
    assert files == {"foo.txt": b"abcd", "foo-1.txt": b"x"}
    assert not list(intake.incoming.iterdir())


@pytest.mark.parametrize("with_progress", [True, False], ids=["stream", "completion-only"])
def test_t11_collects_8_mib_and_rejects_one_more_byte(intake, tmp_path, with_progress):
    limit = 8 * 1024 * 1024
    for size in (limit, limit + 1):
        guid = str(uuid4())
        assert intake.begin("frame", guid, f"{size}.bin")
        if with_progress:
            assert intake.progress(guid, "inProgress", size, size) == (size > limit)
        (intake.incoming / guid).write_bytes(b"x" * size)
        intake.progress(guid, "completed", size, size)
    [retained] = tmp_path.glob("public/*/*")
    assert retained.name == f"{limit}.bin"
    assert retained.read_bytes() == b"x" * limit
    assert not list(intake.incoming.iterdir())


def test_t11_retains_16_mib_per_scope_and_rejects_one_more_byte(intake, tmp_path):
    payload = b"x" * (8 * 1024 * 1024)
    _complete(intake, "first.bin", payload)
    _complete(intake, "second.bin", payload)
    _complete(intake, "over.bin", b"x")
    files = list(tmp_path.glob("public/*/*"))
    assert {path.name for path in files} == {"first.bin", "second.bin"}
    assert sum(path.stat().st_size for path in files) == 16 * 1024 * 1024
    assert not list(intake.incoming.iterdir())


def test_t11_retains_32_files_and_rejects_the_33rd(intake, tmp_path):
    for index in range(33):
        _complete(intake, f"{index}.txt", b"x")
    assert {path.name for path in tmp_path.glob("public/*/*")} == {
        f"{index}.txt" for index in range(32)
    }
    assert not list(intake.incoming.iterdir())


def test_t11_no_listed_path_or_partial_after_publish_enospc(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    downloads = BrowserDownloads(tmp_path, browser_downloads.main_root(tmp_path, profile))
    monkeypatch.setattr(browser_downloads, "bounded_volume", lambda _: True)
    downloads.bind("frame", "chat", lambda: 1)
    _complete(downloads, "prior.txt", b"prior")
    before = browser_downloads.main_downloads(tmp_path, profile, "chat")
    [prior] = before

    def full(source, destination):
        assert Path(source).read_bytes() == b"new"
        assert destination.name == "new.txt"
        assert browser_downloads.main_downloads(tmp_path, profile, "chat") == before
        msg = "test volume full"
        raise OSError(errno.ENOSPC, msg)

    monkeypatch.setattr(browser_downloads.os, "link", full)
    _complete(downloads, "new.txt", b"new")
    assert browser_downloads.main_downloads(tmp_path, profile, "chat") == before
    assert list(prior.parent.iterdir()) == [prior]
    assert prior.read_bytes() == b"prior"
    assert not list(downloads.incoming.iterdir())


@pytest.mark.parametrize(
    ("blocks", "inodes", "valid"), [(16384, 1024, True), (16385, 1024, False), (16384, 1025, False)]
)
def test_t11_validates_exact_staging_byte_and_inode_ceiling(
    tmp_path, monkeypatch, blocks, inodes, valid
):
    tmp_path.chmod(0o700)
    row = f"42 22 0:1 / {tmp_path} rw,nosuid,nodev,noexec - tmpfs tmpfs rw"
    monkeypatch.setattr(Path, "read_text", lambda _: row)
    monkeypatch.setattr(
        browser_downloads.os,
        "statvfs",
        lambda _: SimpleNamespace(f_blocks=blocks, f_frsize=4096, f_files=inodes),
    )
    assert bounded_volume(tmp_path) is valid


def test_revoked_epoch_discards_completed_and_pending(intake, tmp_path):
    epoch = 1
    intake.bind("controlled", "scope", lambda: epoch)
    guid = str(uuid4())
    assert intake.begin("controlled", guid, "safe.txt")
    epoch += 1
    assert intake.progress(guid, "inProgress", 3, 4)
    (intake.incoming / guid).write_bytes(b"late")
    intake.progress(guid, "completed", 4, 4)
    assert not list(tmp_path.glob("public/*/*"))
    assert not list(intake.incoming.iterdir())


def test_ordinary_directory_and_nonexact_mount_are_not_quota_bound(tmp_path):
    tmp_path.chmod(0o700)
    assert not bounded_volume(tmp_path)
    assert not bounded_volume(tmp_path / "..")
