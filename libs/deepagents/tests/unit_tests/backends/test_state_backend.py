"""Unit tests for StateBackend."""

from typing import Any

import pytest

from deepagents.backends.state import StateBackend


def test_state_backend_raises_outside_graph_context():
    """StateBackend operations outside a graph context should raise RuntimeError."""
    be = StateBackend()
    with pytest.raises(RuntimeError, match="inside a LangGraph graph execution"):
        be.read("/anything.txt")


def test_upload_files_raises_outside_graph_context():
    """upload_files outside a graph context should raise RuntimeError."""
    be = StateBackend()
    with pytest.raises(RuntimeError, match="inside a LangGraph graph execution"):
        be.upload_files([("/hello.txt", b"hello")])


@pytest.mark.parametrize(
    ("initial", "uploaded", "encoding"),
    [
        (None, b"\x89PNG\r\n\x1a\n\x00", "base64"),
        (b"hello", b"\x89PNG\r\n\x1a\n\x00", "base64"),
        (b"\x89PNG\r\n\x1a\n\x00", b"hello", "utf-8"),
    ],
)
def test_upload_download_round_trip(monkeypatch: pytest.MonkeyPatch, initial: bytes | None, uploaded: bytes, encoding: str) -> None:
    """Uploaded bytes download unchanged, including when overwriting across encodings."""
    backend = StateBackend()
    files: dict[str, Any] = {}
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", files.update)

    if initial is not None:
        backend.upload_files([("/file.bin", initial)])
        created_at = files["/file.bin"]["created_at"]
    backend.upload_files([("/file.bin", uploaded)])

    assert files["/file.bin"]["encoding"] == encoding
    if initial is not None:
        assert files["/file.bin"]["created_at"] == created_at
    [response] = backend.download_files(["/file.bin"])
    assert response.content == uploaded


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("max_count", [None, 1])
@pytest.mark.parametrize("glob", [None, "*.txt", "*.png"])
async def test_state_backend_grep_skips_binary_uploads(
    monkeypatch: pytest.MonkeyPatch, *, use_async: bool, max_count: int | None, glob: str | None
) -> None:
    """Binary payloads neither appear in grep results nor consume the match limit."""
    backend = StateBackend()
    files: dict[str, Any] = {}
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", files.update)
    responses = backend.upload_files([("/image.png", b"\xff\xff\xff"), ("/client.txt", b"GET /api")])
    assert all(response.error is None for response in responses)

    if use_async:
        result = await backend.agrep("/", path="/", glob=glob, max_count=max_count)
    else:
        result = backend.grep("/", path="/", glob=glob, max_count=max_count)

    assert result.error is None
    assert result.matches == ([] if glob == "*.png" else [{"path": "/client.txt", "line": 1, "text": "GET /api"}])
    assert result.truncated is False


@pytest.mark.parametrize(("offset", "limit"), [(0, 0), (0, -3), (-1, 0)])
def test_state_backend_read_non_positive_limit_returns_empty_read(monkeypatch: pytest.MonkeyPatch, offset: int, limit: int) -> None:
    """`StateBackend.read` inherits the shared clamp rather than raising."""
    backend = StateBackend()
    files = {"/notes.txt": {"content": "one\ntwo\nthree", "encoding": "utf-8"}}
    monkeypatch.setattr(backend, "_read_files", lambda: files)

    result = backend.read("/notes.txt", offset=offset, limit=limit)

    assert result.error is None
    assert result.file_data is not None
    assert result.file_data["content"] == ""
    assert result.start_line is None


def test_state_backend_read_negative_offset_starts_at_first_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A negative offset is clamped to the start of the file instead of erroring."""
    backend = StateBackend()
    files = {"/notes.txt": {"content": "one\ntwo\nthree", "encoding": "utf-8"}}
    monkeypatch.setattr(backend, "_read_files", lambda: files)

    result = backend.read("/notes.txt", offset=-1, limit=2)

    assert result.error is None
    assert result.start_line == 1
    assert result.end_line == 2


def test_state_backend_reads_legacy_list_content(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = StateBackend()
    legacy_content = ["hello", "world", ""]
    files = {
        "/legacy.txt": {
            "content": legacy_content,
            "created_at": "2025-01-01T00:00:00+00:00",
            "modified_at": "2025-01-02T00:00:00+00:00",
        }
    }
    monkeypatch.setattr(backend, "_read_files", lambda: files)

    read_result = backend.read("/legacy.txt")
    assert read_result.file_data is not None
    assert read_result.file_data["content"] == "hello\nworld\n"
    assert read_result.file_data["encoding"] == "utf-8"

    listing = backend.ls("/").entries
    assert listing is not None
    assert listing[0]["size"] == len("hello\nworld\n")

    matches = backend.grep("world", path="/").matches
    assert matches is not None
    assert matches[0]["text"] == "world"

    glob_matches = backend.glob("*.txt", path="/").matches
    assert glob_matches is not None
    assert glob_matches[0]["size"] == len("hello\nworld\n")

    download = backend.download_files(["/legacy.txt"])[0]
    assert download.content == b"hello\nworld\n"
    assert files["/legacy.txt"]["content"] == legacy_content


def test_state_backend_reports_utf8_byte_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    content = "hello 😀 €"
    files = {"/unicode.txt": {"content": content, "encoding": "utf-8"}}
    monkeypatch.setattr(StateBackend, "_read_files", lambda _self: files)
    backend = StateBackend()
    expected_size = len(content.encode("utf-8"))

    listing = backend.ls("/").entries
    assert listing is not None
    assert listing[0]["size"] == expected_size

    matches = backend.glob("*.txt", path="/").matches
    assert matches is not None
    assert matches[0]["size"] == expected_size


def test_state_backend_stores_lone_surrogates_as_replacement_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Text with lone UTF-16 surrogates, as JavaScript strings can hold, stays listable and readable."""
    backend = StateBackend()
    files: dict[str, Any] = {}
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", files.update)

    backend.write("/dir/cut.txt", "\ude00 hi")
    backend.write("/dir/pair.txt", "\ud83d\ude00")
    assert backend.edit("/dir/pair.txt", "\U0001f600", "\U0001f600 \ud800").error is None

    sizes = {"/dir/cut.txt": 6, "/dir/pair.txt": 8}
    assert {entry["path"]: entry["size"] for entry in backend.ls("/dir").entries or []} == sizes
    assert {entry["path"]: entry["size"] for entry in backend.glob("*.txt", path="/dir").matches or []} == sizes
    assert backend.read("/dir/cut.txt").file_data["content"] == "\ufffd hi"
    [cut, pair] = backend.download_files(["/dir/cut.txt", "/dir/pair.txt"])
    assert cut.content == "\ufffd hi".encode()
    assert pair.content == "\U0001f600 \ufffd".encode()


def test_state_backend_reads_legacy_list_content_for_non_text_path(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = StateBackend()
    legacy_content = ["aGVsbG8="]
    files = {"/legacy.png": {"content": legacy_content}}
    monkeypatch.setattr(backend, "_read_files", lambda: files)

    read_result = backend.read("/legacy.png")

    assert read_result.file_data is not None
    assert read_result.file_data["content"] == "aGVsbG8="
    assert read_result.file_data["encoding"] == "utf-8"
    assert files["/legacy.png"]["content"] == legacy_content


def test_state_backend_edit_migrates_legacy_list_content(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = StateBackend()
    files = {"/legacy.txt": {"content": ["hello", "world"]}}
    updates: list[dict[str, Any]] = []
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", updates.append)

    result = backend.edit("/legacy.txt", "world", "there")

    assert result.error is None
    assert updates[0]["/legacy.txt"]["content"] == "hello\nthere"
    assert updates[0]["/legacy.txt"]["encoding"] == "utf-8"


def test_state_backend_edit_empty_old_string_returns_error(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = StateBackend()
    files = {"/legacy.txt": {"content": ["hello", "world"]}}
    updates: list[dict[str, Any]] = []
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", updates.append)

    result = backend.edit("/legacy.txt", "", "there")

    assert result.error is not None
    assert "old_string cannot be empty" in result.error
    assert updates == []


@pytest.fixture
def state_backend_files(monkeypatch: pytest.MonkeyPatch) -> tuple[StateBackend, dict[str, Any]]:
    """StateBackend wired to an in-memory files dict (no graph context needed)."""
    backend = StateBackend()
    files: dict[str, Any] = {}
    monkeypatch.setattr(backend, "_read_files", lambda: files)
    monkeypatch.setattr(backend, "_send_files_update", files.update)
    return backend, files


TRAVERSAL_PATHS = ["../../dummy.md", "../outside.txt", "/safe/../../escape.txt", "~/secret.txt", "C:/windows.txt"]


@pytest.mark.parametrize("bad_path", TRAVERSAL_PATHS)
def test_state_backend_write_rejects_traversal(state_backend_files, bad_path: str) -> None:
    """write() must not store keys with traversal sequences or non-virtual paths."""
    backend, files = state_backend_files
    result = backend.write(bad_path, "content")
    assert result.error is not None
    assert files == {}


@pytest.mark.parametrize("bad_path", TRAVERSAL_PATHS)
def test_state_backend_read_edit_delete_reject_traversal(state_backend_files, bad_path: str) -> None:
    backend, files = state_backend_files
    assert backend.read(bad_path).error is not None
    assert backend.edit(bad_path, "a", "b").error is not None
    assert backend.delete(bad_path).error is not None
    assert backend.ls(bad_path).error is not None
    assert files == {}


@pytest.mark.parametrize("bad_path", TRAVERSAL_PATHS)
def test_state_backend_upload_download_reject_traversal(state_backend_files, bad_path: str) -> None:
    backend, files = state_backend_files
    [upload] = backend.upload_files([(bad_path, b"data")])
    assert upload.error == "invalid_path"
    [download] = backend.download_files([bad_path])
    assert download.error == "invalid_path"
    assert download.content is None
    assert files == {}


def test_state_backend_grep_glob_reject_traversal_path(state_backend_files) -> None:
    backend, _ = state_backend_files
    assert backend.grep("x", path="../../etc").error is not None
    assert backend.glob("*.txt", path="../../etc").error is not None


def test_state_backend_paths_are_normalized(state_backend_files) -> None:
    """Relative and redundant path forms resolve to the same canonical key."""
    backend, files = state_backend_files
    result = backend.write("docs//notes.txt", "hello")
    assert result.error is None
    assert result.path == "/docs/notes.txt"
    assert list(files) == ["/docs/notes.txt"]

    assert backend.read("/docs/./notes.txt").error is None
    [download] = backend.download_files(["docs/notes.txt"])
    assert download.error is None
    assert download.content == b"hello"
