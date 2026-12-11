"""Tests for BaseSandbox backend operations.

Verifies that read and edit (small payload) use execute() for server-side
operations, write uses upload_files, edit (large payload) uploads old/new as
temp files with a server-side replace script, and command templates format
correctly.
"""

import asyncio
import base64
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Final
from unittest.mock import Mock

import pytest

from deepagents.backends.protocol import (
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
)
from deepagents.backends.sandbox import (
    _EDIT_COMMAND_TEMPLATE,
    _EDIT_INLINE_MAX_BYTES,
    _EDIT_TMPFILE_TEMPLATE,
    _EXECUTE_CAPTURE_CLIP_NOTICE,
    _EXECUTE_CAPTURE_CLIP_NOTICE_CAPPED,
    _EXECUTE_CAPTURE_EXCERPT_CLIP_NOTICE,
    _EXECUTE_CAPTURE_HEAD_BYTES,
    _EXECUTE_CAPTURE_HEAD_LINES,
    _EXECUTE_CAPTURE_SENTINEL,
    _EXECUTE_CAPTURE_TAIL_BYTES,
    _EXECUTE_CAPTURE_TAIL_LINES,
    _GLOB_COMMAND_TEMPLATE,
    _GREP_PATH_GLOB_TEMPLATE,
    _READ_COMMAND_TEMPLATE,
    _WRITE_CHECK_TEMPLATE,
    BaseSandbox,
    _build_capture_execute_cmd,
    _build_grep_cmd,
    _build_read_cmd,
    _check_preflight_result,
    _glob_search_root,
    _map_edit_error,
    _parse_capture_execute_output,
    _parse_glob_output,
    _parse_grep_output,
    _parse_read_output,
)
from deepagents.backends.utils import TRUNCATION_MARKER_TEMPLATE


class MockSandbox(BaseSandbox):
    """Minimal concrete implementation of BaseSandbox for testing."""

    def __init__(self) -> None:
        self.last_command: str | None = None
        self.commands: list[str] = []
        self._next_output: str = "1"
        self._next_exit_code: int = 0
        self._uploaded: list[tuple[str, bytes]] = []
        self._file_store: dict[str, bytes] = {}
        # exit_code is int | None (a backend may report an unknown status).
        self._responses: list[tuple[str, int | None]] = []

    @property
    def id(self) -> str:
        return "mock-sandbox"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        self.last_command = command
        self.commands.append(command)
        # Detect temp-file upload path: upload_files() stores .deepagents_edit_*
        # keys in _file_store before execute() is called.
        has_tmp = any(".deepagents_edit_" in k for k in self._file_store)
        if "old_path = base64.b64decode(" in command and has_tmp:
            return self._simulate_edit_tmpfile(command)
        if self._responses:
            output, exit_code = self._responses.pop(0)
        else:
            output = self._next_output
            exit_code = self._next_exit_code
            self._next_output = "1"
            self._next_exit_code = 0
        return ExecuteResponse(output=output, exit_code=exit_code, truncated=False)

    def _simulate_edit_tmpfile(self, command: str) -> ExecuteResponse:
        """Simulate the server-side temp-file edit script.

        Reads temp file entries placed in `_file_store` by `upload_files()`,
        performs the replacement on the target file, and removes the temp
        entries.
        """
        old_m = re.search(r"old_path = base64\.b64decode\('([^']+)'\)", command)
        new_m = re.search(r"new_path = base64\.b64decode\('([^']+)'\)", command)
        tgt_m = re.search(r"target = base64\.b64decode\('([^']+)'\)", command)
        ra_m = re.search(r"replace_all = (True|False)", command)
        assert old_m is not None, "Could not parse old_path from command"
        assert new_m is not None, "Could not parse new_path from command"
        assert tgt_m is not None, "Could not parse target from command"
        assert ra_m is not None, "Could not parse replace_all from command"

        old_path = base64.b64decode(old_m.group(1)).decode("utf-8")
        new_path = base64.b64decode(new_m.group(1)).decode("utf-8")
        target = base64.b64decode(tgt_m.group(1)).decode("utf-8")
        replace_all = ra_m.group(1) == "True"

        old_data = self._file_store.pop(old_path, None)
        new_data = self._file_store.pop(new_path, None)
        if old_data is None or new_data is None:
            return ExecuteResponse(output=json.dumps({"error": "temp_file_not_found"}), exit_code=0)

        old_str = old_data.decode("utf-8")
        new_str = new_data.decode("utf-8")

        if target not in self._file_store:
            return ExecuteResponse(output=json.dumps({"error": "file_not_found"}), exit_code=0)

        raw = self._file_store[target]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return ExecuteResponse(output=json.dumps({"error": "not_a_text_file"}), exit_code=0)

        count = text.count(old_str)
        if count == 0:
            return ExecuteResponse(output=json.dumps({"error": "string_not_found"}), exit_code=0)
        if count > 1 and not replace_all:
            return ExecuteResponse(output=json.dumps({"error": "multiple_occurrences", "count": count}), exit_code=0)

        result = text.replace(old_str, new_str) if replace_all else text.replace(old_str, new_str, 1)
        self._file_store[target] = result.encode("utf-8")
        return ExecuteResponse(output=json.dumps({"count": count}), exit_code=0)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self._uploaded.extend(files)
        for path, content in files:
            self._file_store[path] = content
        return [FileUploadResponse(path=f[0], error=None) for f in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        results = []
        for p in paths:
            if p in self._file_store:
                results.append(FileDownloadResponse(path=p, content=self._file_store[p], error=None))
            else:
                results.append(FileDownloadResponse(path=p, content=None, error="file_not_found"))
        return results


# -- template formatting tests -----------------------------------------------


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("output", "truncated"),
    [
        ("", False),
        ("Command timed out", False),
        ("__DEEPAGENTS_EXEC_META__ 124\npartial output", True),
        ("__DEEPAGENTS_EXEC_META__ invalid 0 0\npartial output", True),
    ],
)
async def test_capture_offload_preserves_backend_failure(output: str, monkeypatch: pytest.MonkeyPatch, *, truncated: bool, use_async: bool) -> None:
    sandbox = MockSandbox()
    sandbox.enable_capture_offload = True
    response = ExecuteResponse(output=output, exit_code=124, truncated=truncated)
    monkeypatch.setattr(sandbox, "execute", Mock(return_value=response))

    if use_async:
        result = await sandbox.aexecute_with_offload("sleep 10", "/capture", max_inline_bytes=100)
    else:
        result = sandbox.execute_with_offload("sleep 10", "/capture", max_inline_bytes=100)

    assert result.offloaded is False
    assert result.response == response


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("offloaded", [False, True])
async def test_capture_offload_preserves_child_failure(monkeypatch: pytest.MonkeyPatch, *, offloaded: bool, use_async: bool) -> None:
    sandbox = MockSandbox()
    sandbox.enable_capture_offload = True
    response = ExecuteResponse(output=f"__DEEPAGENTS_EXEC_META__ 3 {int(offloaded)} 0 0\noops", exit_code=0)
    monkeypatch.setattr(sandbox, "execute", Mock(return_value=response))

    if use_async:
        result = await sandbox.aexecute_with_offload("echo oops; exit 3", "/capture", max_inline_bytes=100)
    else:
        result = sandbox.execute_with_offload("echo oops; exit 3", "/capture", max_inline_bytes=100)

    assert result.offloaded is offloaded
    assert result.response == ExecuteResponse(output="oops", exit_code=3, truncated=False)


def test_write_check_template_format() -> None:
    """Test that _WRITE_CHECK_TEMPLATE can be formatted without KeyError."""
    path_b64 = base64.b64encode(b"/test/file.txt").decode("ascii")
    cmd = _WRITE_CHECK_TEMPLATE.format(path_b64=path_b64)

    assert "python3 -c" in cmd
    assert path_b64 in cmd


def test_glob_command_template_format() -> None:
    """Test that _GLOB_COMMAND_TEMPLATE can be formatted without KeyError."""
    path_b64 = base64.b64encode(b"/test").decode("ascii")
    pattern_b64 = base64.b64encode(b"*.py").decode("ascii")

    cmd = _GLOB_COMMAND_TEMPLATE.format(path_b64=path_b64, pattern_b64=pattern_b64)

    assert "python3 -c" in cmd
    assert path_b64 in cmd
    assert pattern_b64 in cmd


def test_read_uses_execute() -> None:
    """Test that read() delegates to execute() for server-side pagination."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"encoding": "utf-8", "content": "line one\nline two\nline three"})

    result = sandbox.read("/test/file.txt")

    assert result.error is None
    assert result.file_data is not None
    assert "line one" in result.file_data["content"]
    # read() should call execute()
    assert sandbox.last_command is not None


def test_read_parses_offset_and_limit() -> None:
    """Test that read() parses paginated content from the server-side script."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"encoding": "utf-8", "content": "b\nc"})

    result = sandbox.read("/test/file.txt", offset=1, limit=2)

    assert result.error is None
    assert result.file_data is not None
    assert result.file_data["content"] == "b\nc"


def test_read_offset_exceeds_length() -> None:
    """Test that read() returns error when offset exceeds file length."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "Line offset 5 exceeds file length (1 lines)"})

    result = sandbox.read("/test/file.txt", offset=5)

    assert result.error is not None
    assert "exceeds file length" in result.error


def test_read_empty_file() -> None:
    """Test that read() returns a sentinel message for empty files."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps(
        {
            "encoding": "utf-8",
            "content": "System reminder: File exists but has empty contents",
        }
    )

    result = sandbox.read("/test/empty.txt")

    assert result.error is None
    assert result.file_data is not None
    assert "empty contents" in result.file_data["content"]


def test_read_binary_file() -> None:
    """Test that read() returns base64-encoded content for non-UTF-8 files."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"encoding": "base64", "content": "gIGC/w=="})

    result = sandbox.read("/test/binary.bin")

    assert result.error is None
    assert result.file_data is not None
    assert result.file_data["encoding"] == "base64"


def test_read_file_not_found() -> None:
    """Test that read() returns error for missing files."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "file_not_found"})

    result = sandbox.read("/test/missing.txt")

    assert result.error is not None
    assert "file_not_found" in result.error


def test_read_handles_malformed_output() -> None:
    """Test that read() gracefully handles non-JSON output from execute()."""
    sandbox = MockSandbox()
    sandbox._next_output = "not json at all"

    result = sandbox.read("/test/file.txt")

    assert result.error is not None
    assert "unexpected server response" in result.error
    assert "not json at all" in result.error


def test_read_handles_non_dict_json_output() -> None:
    """Test that read() returns error when execute() returns valid JSON that is not a dict."""
    sandbox = MockSandbox()
    sandbox._next_output = "[1, 2, 3]"

    result = sandbox.read("/test/file.txt")

    assert result.error is not None
    assert "unexpected server response" in result.error


def test_read_allows_truncated_paginated_output() -> None:
    """Test that read() accepts truncated paginated content returned by the server."""
    sandbox = MockSandbox()
    truncated_content = (
        "line one\n\n"
        "[Output was truncated due to size limits. Continue reading with a larger "
        "offset or smaller limit to inspect the rest of the file.]"
    )
    sandbox._next_output = json.dumps(
        {
            "encoding": "utf-8",
            "content": truncated_content,
        }
    )

    result = sandbox.read("/test/file.txt")

    assert result.error is None
    assert result.file_data == {
        "encoding": "utf-8",
        "content": truncated_content,
    }


def test_parse_read_output_plumbs_pagination_fields() -> None:
    """`_parse_read_output` carries the server's pagination keys onto `ReadResult`."""
    output = json.dumps(
        {
            "encoding": "utf-8",
            "content": "a\nb",
            "total_lines": 10,
            "start_line": 1,
            "end_line": 2,
            "next_offset": 2,
        }
    )

    result = _parse_read_output(output, "/test/file.txt")

    assert result.error is None
    assert result.total_lines == 10
    assert result.start_line == 1
    assert result.end_line == 2
    assert result.next_offset == 2


def test_parse_read_output_defaults_pagination_fields_to_none() -> None:
    """A payload without pagination keys (e.g. binary) leaves the fields unset."""
    output = json.dumps({"encoding": "utf-8", "content": "a\nb"})

    result = _parse_read_output(output, "/test/file.txt")

    assert result.error is None
    assert result.total_lines is None
    assert result.start_line is None
    assert result.end_line is None
    assert result.next_offset is None


def test_parse_read_output_missing_content_returns_error() -> None:
    """A success payload lacking `content` degrades to an error, not a KeyError."""
    output = json.dumps({"encoding": "utf-8", "total_lines": 3})

    result = _parse_read_output(output, "/test/file.txt")

    assert result.file_data is None
    assert result.error is not None
    assert "unexpected server response" in result.error


def test_parse_read_output_inconsistent_pagination_returns_error() -> None:
    """A payload whose pagination keys violate the ReadResult invariants errors cleanly."""
    # start_line without end_line trips ReadResult.__post_init__.
    output = json.dumps({"encoding": "utf-8", "content": "a\nb", "start_line": 1})

    result = _parse_read_output(output, "/test/file.txt")

    assert result.file_data is None
    assert result.error is not None
    assert "unexpected server response" in result.error


def test_parse_read_output_invalid_pagination_type_returns_error() -> None:
    """A nonnumeric pagination value degrades to an error, not a TypeError."""
    output = json.dumps(
        {
            "content": "a",
            "start_line": "1",
            "end_line": "2",
            "next_offset": 2,
        }
    )

    result = _parse_read_output(output, "/test/file.txt")

    assert result.file_data is None
    assert result.error is not None
    assert "unexpected server response" in result.error


# -- ls tests -----------------------------------------------------------------


def test_ls_returns_entries_for_directory_with_files() -> None:
    """ls() parses one JSON object per line into FileInfo entries."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"path": "/test/a.txt", "is_dir": False}) + "\n" + json.dumps({"path": "/test/sub", "is_dir": True})

    result = sandbox.ls("/test")

    assert result.error is None
    assert result.entries == [
        {"path": "/test/a.txt", "is_dir": False},
        {"path": "/test/sub", "is_dir": True},
    ]


def test_ls_empty_directory_returns_empty_entries_no_error() -> None:
    """A genuinely empty directory yields entries=[] with error=None."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    result = sandbox.ls("/test/empty")

    assert result.error is None
    assert result.entries == []


def test_ls_nonexistent_path_sets_error() -> None:
    """When the inline script reports a missing path, ls() surfaces it on .error.

    Mirrors read()/edit(): the sandbox emits a short snake_case code; the host
    wraps it with the path prefix.
    """
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "path_not_found"})

    result = sandbox.ls("/test/does_not_exist")

    assert result.entries is None
    assert result.error == "Path '/test/does_not_exist': path_not_found"


def test_ls_permission_denied_sets_error() -> None:
    """When the inline script reports permission denied, ls() surfaces it on .error."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "permission_denied"})

    result = sandbox.ls("/test/locked")

    assert result.entries is None
    assert result.error == "Path '/test/locked': permission_denied"


def test_ls_not_a_directory_sets_error() -> None:
    """When the inline script reports the path is a file, ls() surfaces it on .error."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "not_a_directory"})

    result = sandbox.ls("/test/file.txt")

    assert result.entries is None
    assert result.error == "Path '/test/file.txt': not_a_directory"


def test_ls_error_line_amongst_entries_takes_precedence() -> None:
    """If any line is an error record, entries=None and error is reported.

    A top-level scandir failure raises before any entries are emitted, but
    `entry.is_dir()` can raise per-entry after some entries have already been
    printed (e.g., a child becomes unreadable mid-scan). The parser is
    defensive: any error line wins over partial entries, preserving the
    documented contract (entries=None on failure).
    """
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"path": "/test/a.txt", "is_dir": False}) + "\n" + json.dumps({"error": "permission_denied"})

    result = sandbox.ls("/test")

    assert result.entries is None
    assert result.error == "Path '/test': permission_denied"


def test_ls_command_base64_encodes_path() -> None:
    """The path is base64-encoded into the inline script to prevent injection."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    sandbox.ls("/test/dir")

    assert sandbox.last_command is not None
    expected_b64 = base64.b64encode(b"/test/dir").decode("ascii")
    assert expected_b64 in sandbox.last_command
    assert "python3 -c" in sandbox.last_command


# -- grep tests ---------------------------------------------------------------


def test_grep_parses_matches() -> None:
    """grep() parses path, line number, and matched text from grep output."""
    sandbox = MockSandbox()
    sandbox._next_output = "/test/file.txt\00012:needle here"

    result = sandbox.grep("needle", "/test")

    assert result.error is None
    assert result.matches == [
        {
            "path": "/test/file.txt",
            "line": 12,
            "text": "needle here",
        }
    ]


def test_grep_parses_matches_with_colons_in_filename_and_text() -> None:
    """grep() handles colon-containing filenames and matched text."""
    sandbox = MockSandbox()
    sandbox._next_output = "/test/foo:bar.txt\00012:http://example.com"

    result = sandbox.grep("http", "/test")

    assert result.error is None
    assert result.matches == [
        {
            "path": "/test/foo:bar.txt",
            "line": 12,
            "text": "http://example.com",
        }
    ]


def test_grep_preserves_matches_when_later_output_is_malformed() -> None:
    """grep() keeps parsed matches when one output line is malformed."""
    sandbox = MockSandbox()
    sandbox._next_output = "/test/file.txt\00012:needle here\nmalformed output"

    result = sandbox.grep("needle", "/test")

    assert result.error is None
    assert result.matches == [
        {
            "path": "/test/file.txt",
            "line": 12,
            "text": "needle here",
        }
    ]


def test_grep_defaults_path_to_current_directory() -> None:
    """grep() searches the current directory when no path is provided."""
    sandbox = MockSandbox()
    sandbox._next_output = "./file.txt\0001:needle"

    result = sandbox.grep("needle")

    assert result.error is None
    assert result.matches == [
        {
            "path": "./file.txt",
            "line": 1,
            "text": "needle",
        }
    ]
    assert sandbox.last_command is not None
    assert " ." in sandbox.last_command


def test_grep_passes_glob_include() -> None:
    """grep() passes the optional glob through to grep include."""
    sandbox = MockSandbox()
    sandbox._next_output = "/test/file.py\0001:needle"

    result = sandbox.grep("needle", "/test", "*.py")

    assert result.error is None
    assert sandbox.last_command is not None
    assert "--include='*.py'" in sandbox.last_command


def test_build_grep_cmd_uses_grep_include_for_basename_glob() -> None:
    """Basename-only globs (no slash) use GNU grep --include."""
    cmd = _build_grep_cmd("needle", "/test", "*.py")
    assert "--include='*.py'" in cmd
    assert "python3" not in cmd


def test_build_grep_cmd_routes_slash_glob_to_python_template() -> None:
    """Slash-containing globs use the Python template, not grep --include."""
    cmd = _build_grep_cmd("needle", "/test", "src/**/*.py")
    assert "python3" in cmd
    assert "--include=" not in cmd
    # Raw parameters must not appear in the command...
    assert "src/**/*.py" not in cmd
    assert "needle" not in cmd
    # ...because each is base64-encoded. Assert the encodings are actually
    # present (a bare absence check passes vacuously if a param is dropped).
    assert base64.b64encode(b"src/**/*.py").decode("ascii") in cmd
    assert base64.b64encode(b"needle").decode("ascii") in cmd
    assert base64.b64encode(b"/test").decode("ascii") in cmd


def test_build_grep_cmd_routes_simple_slash_glob_to_python_template() -> None:
    """A simple slash glob (no **) also uses the Python template."""
    cmd = _build_grep_cmd("needle", None, "src/*.py")
    assert "python3" in cmd
    assert "--include=" not in cmd
    # path=None falls back to ".", which must be base64-encoded like the rest.
    assert base64.b64encode(b"src/*.py").decode("ascii") in cmd
    assert base64.b64encode(b".").decode("ascii") in cmd


def test_build_grep_cmd_slash_glob_does_not_mask_errors() -> None:
    """The Python-template command must not force exit 0 with `|| true`.

    Unlike grep (which exits 1 on no-match), the template exits 0 on a
    legitimate no-match, so `|| true` would only mask genuine crashes and
    reintroduce the silent-zero-results failure this route exists to fix.
    """
    cmd = _build_grep_cmd("needle", "/test", "src/**/*.py")
    assert "|| true" not in cmd


@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/sh").is_file(), reason="requires /bin/sh")
def test_build_grep_cmd_slash_glob_runs_through_a_shell(tmp_path: Path) -> None:
    """The template is wrapped in `python3 -c "..."`, so a stray double quote truncates the script."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("needle\n")

    for max_count in (None, 5):
        proc = subprocess.run(  # noqa: S603  # command is built from the project's sandbox template
            ["/bin/sh", "-c", _build_grep_cmd("needle", str(tmp_path), "src/**/*.py", max_count)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout == f"{tmp_path}/src/app.py\x001:needle\n"


def test_build_grep_cmd_no_glob_uses_grep() -> None:
    """No glob falls through to the plain grep command."""
    cmd = _build_grep_cmd("needle", "/test", None)
    assert "grep" in cmd
    assert "--include=" not in cmd
    assert "python3" not in cmd


def test_build_grep_cmd_max_count_adds_head_guard() -> None:
    """A `max_count` bounds output with `head -n <cap+1>` so grep stops early via SIGPIPE."""
    cmd = _build_grep_cmd("needle", "/test", None, 10)
    # One record beyond the cap so the parser can distinguish complete from capped.
    assert "head -n 11" in cmd


def test_build_grep_cmd_no_head_guard_without_max_count() -> None:
    """Without `max_count`, the command carries no `head` guard (unchanged behavior)."""
    cmd = _build_grep_cmd("needle", "/test", None)
    assert "head -n" not in cmd


def test_parse_grep_output_caps_and_flags_truncation() -> None:
    """`_parse_grep_output` caps matches to `max_count` and flags truncation when exceeded."""
    lines = [f"/test/f{i}.py\x001:needle" for i in range(5)]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0)
    result = _parse_grep_output(resp, "/test", 3)
    assert result.truncated is True
    assert result.matches is not None
    assert len(result.matches) == 3


def test_parse_grep_output_below_cap_not_truncated() -> None:
    """When matches are at or below the cap, the result is not flagged truncated."""
    lines = [f"/test/f{i}.py\x001:needle" for i in range(3)]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0)
    result = _parse_grep_output(resp, "/test", 3)
    assert result.truncated is False
    assert result.matches is not None
    assert len(result.matches) == 3


def test_grep_slash_glob_returns_matches_from_python_template() -> None:
    """grep() with a slash-containing glob parses output from the Python template."""
    sandbox = MockSandbox()
    # Record structure: path\0line_num:text. The template prefixes each match
    # with the search root, mirroring grep -HnFZ's `<root>/<match>` output.
    sandbox._next_output = "/test/src/pkg/a.py\0001:needle"

    result = sandbox.grep("needle", "/test", "src/**/*.py")

    assert result.error is None
    assert result.matches == [
        {"path": "/test/src/pkg/a.py", "line": 1, "text": "needle"},
    ]
    assert sandbox.last_command is not None
    assert "python3" in sandbox.last_command


def test_grep_slash_glob_empty_results() -> None:
    """grep() with a slash glob and no matches returns empty list."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    result = sandbox.grep("needle", "/test", "src/**/*.py")

    assert result.error is None
    assert result.matches == []


def test_grep_path_glob_template_no_shell_injection() -> None:
    """The Python path-glob template base64-encodes all parameters."""
    malicious_glob = "src/x' ; echo injected ; #"
    cmd = _build_grep_cmd("needle", "/test", malicious_glob)
    # The raw glob must not appear in the command — only its base64 encoding.
    assert malicious_glob not in cmd
    assert "echo injected" not in cmd
    assert "python3" in cmd
    # The glob is neutralized because it is base64-encoded, not because it was
    # silently dropped: assert the encoding is present.
    assert base64.b64encode(malicious_glob.encode("utf-8")).decode("ascii") in cmd


def test_grep_path_glob_is_routed_for_slash_in_glob() -> None:
    """grep() routes slash-containing globs to the Python template."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    sandbox.grep("needle", "/test", "src/**/*.py")

    assert sandbox.last_command is not None
    assert "python3" in sandbox.last_command
    assert "--include=" not in sandbox.last_command


def test_grep_path_glob_parses_multiple_matches_no_trailing_newline() -> None:
    """Two matches where the first line has no trailing newline parse correctly."""
    # Simulate the fixed template output: each record explicitly newline-terminated.
    sandbox = MockSandbox()
    sandbox._next_output = "file1.py\x001:needle\nfile2.py\x002:needle\n"

    result = sandbox.grep("needle", "/test", "src/**/*.py")

    assert result.error is None
    assert result.matches == [
        {"path": "file1.py", "line": 1, "text": "needle"},
        {"path": "file2.py", "line": 2, "text": "needle"},
    ]


def test_grep_returns_empty_matches_for_successful_empty_output() -> None:
    """grep() returns no matches when grep succeeds with no output."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    result = sandbox.grep("needle", "/test")

    assert result.error is None
    assert result.matches == []


def test_grep_returns_error_for_backend_exec_failure() -> None:
    """grep() surfaces container exec failures instead of parsing stderr text."""
    sandbox = MockSandbox()
    sandbox._next_output = "OCI runtime exec failed: chdir /does-not-exist: exec failed"
    sandbox._next_exit_code = 126

    result = sandbox.grep("needle", "/test")

    assert result.matches is None
    assert result.error == "Path '/test': OCI runtime exec failed: chdir /does-not-exist: exec failed"


def test_grep_returns_exit_code_when_backend_exec_failure_has_no_output() -> None:
    """grep() includes the exit code when the backend failure has no diagnostic."""
    sandbox = MockSandbox()
    sandbox._next_output = ""
    sandbox._next_exit_code = 126

    result = sandbox.grep("needle", "/test")

    assert result.matches is None
    assert result.error == "Path '/test': exit code 126"


def test_grep_returns_error_for_malformed_output_with_zero_exit() -> None:
    """grep() does not crash if backend diagnostics leak with a zero exit code."""
    sandbox = MockSandbox()
    sandbox._next_output = "OCI runtime exec failed: chdir /does-not-exist: exec failed"

    result = sandbox.grep("needle", "/test")

    assert result.matches is None
    assert result.error == "Path '/test': OCI runtime exec failed: chdir /does-not-exist: exec failed"


# -- write tests --------------------------------------------------------------


def test_sandbox_write_uses_upload_files() -> None:
    """Test that write() delegates data transfer to upload_files()."""
    sandbox = MockSandbox()

    sandbox.write("/test/file.txt", "test content")

    assert len(sandbox._uploaded) == 1
    path, data = sandbox._uploaded[0]
    assert path == "/test/file.txt"
    assert data == b"test content"


def test_sandbox_write_check_command_is_small() -> None:
    """Test that write() only sends a small check command to execute(), not the content."""
    sandbox = MockSandbox()
    large_content = "x" * 500_000  # 500KB — would blow ARG_MAX if embedded

    sandbox.write("/test/big.txt", large_content)

    # The command sent to execute() should be the small check, not the content
    assert sandbox.last_command is not None
    assert len(sandbox.last_command) < 1000
    assert large_content not in sandbox.last_command


def test_sandbox_write_with_special_content() -> None:
    """Test write with content containing curly braces and special characters."""
    sandbox = MockSandbox()
    content = "def foo(): return {key: value for key, value in items.items()}"

    sandbox.write("/test/code.py", content)

    assert sandbox._uploaded[0][1] == content.encode("utf-8")


def test_sandbox_write_overwrites_existing_file() -> None:
    """Test that write() replaces an existing file without error."""
    sandbox = MockSandbox()

    result = sandbox.write("/test/file.txt", "original content")
    assert result.error is None

    result = sandbox.write("/test/file.txt", "new content")
    assert result.error is None

    assert len(sandbox._uploaded) == 2
    assert sandbox._uploaded[-1] == ("/test/file.txt", b"new content")


def test_sandbox_write_returns_error_on_preflight_failure() -> None:
    """Test that write() returns an error and skips upload when the preflight fails."""
    sandbox = MockSandbox()

    def fail_execute(command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ARG001
        sandbox.last_command = command
        return ExecuteResponse(output="Error: Permission denied", exit_code=1)

    sandbox.execute = fail_execute

    result = sandbox.write("/test/protected.txt", "content")
    assert result.error is not None
    assert "Error:" in result.error
    assert len(sandbox._uploaded) == 0  # upload should not have been called


# -- edit tests (inline path: small strings → execute()) ----------------------


def test_sandbox_edit_inline_basic() -> None:
    """Test that edit() with small strings uses execute() for server-side replace."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 1})

    result = sandbox.edit("/test/file.txt", "old", "new")

    assert result.error is None
    assert result.occurrences == 1
    # Should have called execute(), not download_files
    assert sandbox.last_command is not None
    assert len(sandbox._uploaded) == 0


def test_sandbox_edit_inline_file_not_found() -> None:
    """Test that inline edit returns error when file doesn't exist."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "file_not_found"})

    result = sandbox.edit("/test/missing.txt", "old", "new")

    assert result.error is not None
    assert "not found" in result.error.lower()


def test_sandbox_edit_inline_string_not_found() -> None:
    """Test that inline edit returns error when old_string is not in the file."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "string_not_found"})

    result = sandbox.edit("/test/file.txt", "missing", "new")

    assert result.error is not None
    assert "not found" in result.error


def test_sandbox_edit_empty_old_string_never_dispatches() -> None:
    """Empty `old_string` must error before any sandbox command is sent."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 1})

    result = sandbox.edit("/test/file.txt", "", "new")

    assert result.error is not None
    assert "old_string cannot be empty" in result.error
    assert sandbox.last_command is None
    assert len(sandbox._uploaded) == 0


async def test_sandbox_aedit_empty_old_string_never_dispatches() -> None:
    """Empty `old_string` must error on the async path before any dispatch."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"count": 1})

    result = await sandbox.aedit("/foo/bar.txt", "", "new")

    assert result.error is not None
    assert "old_string cannot be empty" in result.error
    assert len(sandbox._aexecute_calls) == 0


def test_sandbox_edit_inline_multiple_occurrences() -> None:
    """Test that inline edit errors on multiple occurrences without replace_all."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "multiple_occurrences", "count": 2})

    result = sandbox.edit("/test/file.txt", "foo", "baz")

    assert result.error is not None
    assert "multiple times" in result.error.lower()


def test_sandbox_edit_inline_replace_all() -> None:
    """Test that inline edit with replace_all returns correct count."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 2})

    result = sandbox.edit("/test/file.txt", "foo", "baz", replace_all=True)

    assert result.error is None
    assert result.occurrences == 2


def test_sandbox_edit_inline_special_strings() -> None:
    """Test inline edit with strings containing curly braces."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 1})

    result = sandbox.edit("/test/file.txt", "{old_key}", "{new_key}")

    assert result.error is None
    assert result.occurrences == 1


def test_sandbox_edit_inline_binary_file() -> None:
    """Test that inline edit returns error for non-UTF-8 files."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "not_a_text_file"})

    result = sandbox.edit("/test/binary.bin", "old", "new")

    assert result.error is not None
    assert "not a text file" in result.error


def test_sandbox_edit_inline_malformed_output() -> None:
    """Test that inline edit handles non-JSON output from execute()."""
    sandbox = MockSandbox()
    sandbox._next_output = "not json at all"

    result = sandbox.edit("/test/file.txt", "old", "new")

    assert result.error is not None
    assert "unexpected server response" in result.error
    assert "not json at all" in result.error


def test_sandbox_edit_inline_non_dict_json_output() -> None:
    """Test that inline edit returns error when execute() returns non-dict JSON."""
    sandbox = MockSandbox()
    sandbox._next_output = "[1, 2, 3]"

    result = sandbox.edit("/test/file.txt", "old", "new")

    assert result.error is not None
    assert "unexpected server response" in result.error


def test_sandbox_edit_inline_does_not_download() -> None:
    """Test that inline edit never calls download_files or upload_files."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 1})
    download_called = False
    original_download = sandbox.download_files

    def tracking_download(paths: list[str]) -> list[FileDownloadResponse]:
        nonlocal download_called
        download_called = True
        return original_download(paths)

    sandbox.download_files = tracking_download  # type: ignore[assignment]

    sandbox.edit("/test/file.txt", "old", "new")

    assert not download_called
    assert len(sandbox._uploaded) == 0


# -- edit tests (upload path: large strings → temp file upload + server-side replace)


def test_sandbox_edit_upload_basic() -> None:
    """Test that edit() with large strings uses temp-file upload + server-side replace."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is None
    assert result.occurrences == 1
    assert sandbox._file_store["/test/file.txt"] == b"prefix new suffix"


def test_sandbox_edit_upload_file_not_found() -> None:
    """Test that upload-path edit returns error when file doesn't exist."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)

    result = sandbox.edit("/test/missing.txt", large_old, "new")

    assert result.error is not None
    assert "not found" in result.error.lower()


def test_sandbox_edit_upload_replace_all() -> None:
    """Test that upload-path edit with replace_all replaces all occurrences."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"a{large_old}b{large_old}c".encode()

    result = sandbox.edit("/test/file.txt", large_old, "y", replace_all=True)

    assert result.error is None
    assert result.occurrences == 2
    assert sandbox._file_store["/test/file.txt"] == b"aybyc"


def test_sandbox_edit_upload_does_not_embed_content_in_command() -> None:
    """Test that upload-path edit does not embed large strings in the command."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()

    sandbox.edit("/test/file.txt", large_old, "new")

    # The execute command should NOT contain the large old/new strings —
    # only base64-encoded temp file paths (small, fixed-size).
    assert sandbox.last_command is not None
    assert large_old not in sandbox.last_command


def test_sandbox_edit_upload_cleans_up_temp_files() -> None:
    """Test that temp files are removed from the sandbox after a successful edit."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is None
    assert not any(k.startswith("/tmp/.deepagents_edit_") for k in sandbox._file_store)  # noqa: S108


def test_sandbox_edit_upload_string_not_found() -> None:
    """Test that upload-path edit returns error when old_string is absent."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = b"completely different content"

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "not found" in result.error.lower()


def test_sandbox_edit_upload_multiple_occurrences_without_replace_all() -> None:
    """Test that upload-path edit errors on multiple matches without replace_all."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"a{large_old}b{large_old}c".encode()

    result = sandbox.edit("/test/file.txt", large_old, "y")

    assert result.error is not None
    assert "multiple times" in result.error.lower()


def test_sandbox_edit_upload_partial_upload_failure() -> None:
    """Test that upload-path edit surfaces error when one of two uploads fails."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()

    def partial_failure(
        files: list[tuple[str, bytes]],
    ) -> list[FileUploadResponse]:
        return [
            FileUploadResponse(path=files[0][0], error=None),
            FileUploadResponse(path=files[1][0], error="disk_full"),
        ]

    sandbox.upload_files = partial_failure  # type: ignore[assignment]

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "disk_full" in result.error


# -- remaining template tests --------------------------------------------------


def test_shell_templates_have_no_command_substitution() -> None:
    """Shell templates must not contain backticks or `$(...)` substitutions.

    The templates run through POSIX `sh` inside double-quoted strings, where
    backticks and `$()` trigger command substitution. A comment with a harmless
    backticked identifier (like `limit`) gets executed as a shell command, and
    the resulting "command not found" stderr noise corrupts the JSON stdout
    consumers parse.
    """
    templates = [
        _READ_COMMAND_TEMPLATE,
        _EDIT_COMMAND_TEMPLATE,
        _EDIT_TMPFILE_TEMPLATE,
        _GLOB_COMMAND_TEMPLATE,
        _GREP_PATH_GLOB_TEMPLATE,
        _WRITE_CHECK_TEMPLATE,
    ]
    for template in templates:
        assert "`" not in template
        assert "$(" not in template


def test_read_command_template_format() -> None:
    """Test that _READ_COMMAND_TEMPLATE can be formatted without KeyError."""
    path_b64 = base64.b64encode(b"/test/file.txt").decode("ascii")
    cmd = _READ_COMMAND_TEMPLATE.format(
        path_b64=path_b64,
        file_type="text",
        offset=0,
        limit=2000,
    )

    assert "python3 -c" in cmd
    assert path_b64 in cmd


def test_edit_command_template_format() -> None:
    """Test that _EDIT_COMMAND_TEMPLATE can be formatted without KeyError."""
    payload_b64 = base64.b64encode(b'{"path":"/f","old":"a","new":"b"}').decode("ascii")
    cmd = _EDIT_COMMAND_TEMPLATE.format(payload_b64=payload_b64)

    assert "python3 -c" in cmd
    assert payload_b64 in cmd
    assert "__DEEPAGENTS_EDIT_EOF__" in cmd


def test_edit_command_template_ends_with_newline() -> None:
    """Test that _EDIT_COMMAND_TEMPLATE preserves the trailing newline after EOF."""
    assert _EDIT_COMMAND_TEMPLATE.endswith("\n")


def test_edit_tmpfile_template_format() -> None:
    """Test that _EDIT_TMPFILE_TEMPLATE can be formatted without KeyError."""
    old_b64 = base64.b64encode(b"/tmp/old").decode("ascii")
    new_b64 = base64.b64encode(b"/tmp/new").decode("ascii")
    tgt_b64 = base64.b64encode(b"/test/file.txt").decode("ascii")

    cmd = _EDIT_TMPFILE_TEMPLATE.format(
        old_path_b64=old_b64,
        new_path_b64=new_b64,
        target_b64=tgt_b64,
        replace_all=False,
    )

    assert "python3 -c" in cmd
    assert old_b64 in cmd
    assert new_b64 in cmd
    assert tgt_b64 in cmd


def test_sandbox_read_embeds_b64_path_not_raw() -> None:
    """Test that read() uses base64-encoded path, not raw path in execute()."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"encoding": "utf-8", "content": "content"})

    sandbox.read("/test/file.txt", offset=0, limit=50)

    # read() should call execute() with base64-encoded path
    assert sandbox.last_command is not None
    assert "/test/file.txt" not in sandbox.last_command


def test_sandbox_grep_literal_search() -> None:
    """Test that grep performs literal search using grep -F flag."""
    sandbox = MockSandbox()

    # Override execute to return mock grep results
    def mock_execute(command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ARG001
        sandbox.last_command = command
        # Return mock grep output for literal search tests
        if "grep" in command:
            # Check that -F flag (fixed-strings/literal) is present in the flags
            # -F can appear as standalone "-F" or combined like "-rHnF"
            assert "-F" in command or "F" in command.split("grep", 1)[1].split(maxsplit=1)[0], "grep should use -F flag for literal search"
            return ExecuteResponse(
                output="/test/code.py\0001:def __init__(self):\n/test/types.py\0001:str | int",
                exit_code=0,
                truncated=False,
            )
        return ExecuteResponse(output="", exit_code=0, truncated=False)

    sandbox.execute = mock_execute

    # Test with parentheses (should be literal, not regex grouping)
    matches = sandbox.grep("def __init__(", path="/test").matches
    assert matches is not None
    assert len(matches) == 2

    # Test with pipe character (should be literal, not regex OR)
    matches = sandbox.grep("str | int", path="/test").matches
    assert matches is not None

    # Verify the command uses grep -rHnFZ for literal search and NUL-delimited paths.
    assert sandbox.last_command is not None
    assert "grep -rHnFZ" in sandbox.last_command


def test_sandbox_grep_quotes_include_glob() -> None:
    """Test that grep shell-quotes the include glob pattern."""
    sandbox = MockSandbox()

    def mock_execute(command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ARG001
        sandbox.last_command = command
        return ExecuteResponse(output="", exit_code=0, truncated=False)

    sandbox.execute = mock_execute

    sandbox.grep("needle", path="/test", glob="x' ; echo injected ; #")

    assert sandbox.last_command is not None
    assert "--include='x'\"'\"' ; echo injected ; #'" in sandbox.last_command
    assert "--include='x'\"'\"' ; echo injected ; #' -e needle /test" in sandbox.last_command


# -- upload/download failure tests --------------------------------------------


def test_sandbox_write_returns_error_on_upload_failure() -> None:
    """Test that write() surfaces upload_files errors."""
    sandbox = MockSandbox()

    def failing_upload(
        files: list[tuple[str, bytes]],
    ) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=files[0][0], error="permission_denied")]

    sandbox.upload_files = failing_upload  # type: ignore[assignment]

    result = sandbox.write("/test/file.txt", "content")

    assert result.error is not None
    assert "Failed to write" in result.error
    assert result.path is None


def test_sandbox_edit_upload_returns_error_on_upload_failure() -> None:
    """Test that upload-path edit surfaces upload_files errors."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()

    def failing_upload(
        files: list[tuple[str, bytes]],
    ) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=f[0], error="permission_denied") for f in files]

    sandbox.upload_files = failing_upload  # type: ignore[assignment]

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "Error editing file" in result.error


def test_sandbox_edit_upload_binary_file_returns_error() -> None:
    """Test that upload-path edit returns a clear error for non-UTF-8 files."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/binary.bin"] = b"\x80\x81\x82\xff"

    result = sandbox.edit("/test/binary.bin", large_old, "new")

    assert result.error is not None
    assert "not a text file" in result.error


def test_sandbox_write_returns_correct_result_on_success() -> None:
    """Test that write() returns a well-formed WriteResult on success."""
    sandbox = MockSandbox()

    result = sandbox.write("/test/file.txt", "content")

    assert result.error is None
    assert result.path == "/test/file.txt"


def test_sandbox_edit_upload_returns_error_on_empty_upload_response() -> None:
    """Test that upload-path edit handles upload_files returning empty list."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()
    sandbox.upload_files = lambda _files: []  # type: ignore[assignment]

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "no response" in result.error


def test_sandbox_edit_upload_surfaces_upload_error_code() -> None:
    """Test that upload-path edit includes error code from upload_files."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)

    def upload_with_error(
        files: list[tuple[str, bytes]],
    ) -> list[FileUploadResponse]:
        return [
            FileUploadResponse(path=files[0][0], error="permission_denied"),
            FileUploadResponse(path=files[1][0], error="permission_denied"),
        ]

    sandbox.upload_files = upload_with_error  # type: ignore[assignment]

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "permission_denied" in result.error


# -- boundary + catch-all tests ------------------------------------------------


def test_sandbox_edit_at_exact_threshold_uses_inline() -> None:
    """Test that payload of exactly _EDIT_INLINE_MAX_BYTES uses the inline path."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"count": 1})
    # Create old+new whose combined UTF-8 byte length == threshold
    old = "x" * _EDIT_INLINE_MAX_BYTES
    new = ""

    result = sandbox.edit("/test/file.txt", old, new)

    assert result.error is None
    assert len(sandbox._uploaded) == 0  # inline path — no uploads


def test_sandbox_edit_one_over_threshold_uses_upload() -> None:
    """Test that payload of _EDIT_INLINE_MAX_BYTES + 1 uses the upload path."""
    sandbox = MockSandbox()
    old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {old} suffix".encode()

    result = sandbox.edit("/test/file.txt", old, "new")

    assert result.error is None
    assert len(sandbox._uploaded) > 0  # upload path — temp files uploaded


def test_map_edit_error_unknown_code_falls_through() -> None:
    """Test that _map_edit_error returns a generic error for unrecognized codes."""
    result = _map_edit_error("temp_read_failed", "/test/file.txt", "old")

    assert result.error is not None
    assert "temp_read_failed" in result.error
    assert "/test/file.txt" in result.error


def test_sandbox_edit_upload_malformed_output_cleans_up() -> None:
    """Test that upload-path edit cleans up temp files on malformed output."""
    sandbox = MockSandbox()
    large_old = "x" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/test/file.txt"] = f"prefix {large_old} suffix".encode()
    cleanup_commands: list[str] = []

    original_execute = sandbox.execute

    def tracking_execute(command: str, *, timeout: int | None = None) -> ExecuteResponse:
        if command.startswith("rm -f"):
            cleanup_commands.append(command)
            return ExecuteResponse(output="", exit_code=0)
        # For the edit command, return malformed output
        resp = original_execute(command, timeout=timeout)
        if "old_path = base64.b64decode(" in command:
            return ExecuteResponse(output="crash traceback", exit_code=1)
        return resp

    sandbox.execute = tracking_execute  # type: ignore[assignment]

    result = sandbox.edit("/test/file.txt", large_old, "new")

    assert result.error is not None
    assert "unexpected server response" in result.error
    assert len(cleanup_commands) == 1
    assert ".deepagents_edit_" in cleanup_commands[0]


# -- read script binary-detection behavior -----------------------------------
# Direct execution of the formatted _READ_COMMAND_TEMPLATE script via
# subprocess. Exercises the binary-vs-text classification logic that
# _FakeSandbox-style tests cannot reach because they stub execute() output.


def _run_read_cmd(cmd: str) -> dict:
    """Execute the read script embedded in `cmd` and return its parsed JSON.

    Accepts any command string in `_READ_COMMAND_TEMPLATE`'s shape, so callers
    can pass either a directly-formatted template or the output of
    `_build_read_cmd` to cover the argument-clamping it performs.
    """
    _, _, tail = cmd.partition('python3 -c "')
    script, _, _ = tail.rpartition('" 2>&1')
    proc = subprocess.run(  # noqa: S603  # script is the project's own _READ_COMMAND_TEMPLATE, not user input
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def _run_read_script(target: Path, *, file_type: str = "text", offset: int = 0, limit: int = 2000) -> dict:
    return _run_read_cmd(
        _READ_COMMAND_TEMPLATE.format(
            path_b64=base64.b64encode(str(target).encode("utf-8")).decode("ascii"),
            file_type=file_type,
            offset=offset,
            limit=limit,
        )
    )


def test_read_script_cjk_at_prefix_boundary(tmp_path: Path) -> None:
    """3-byte CJK char straddling byte 8192 must classify as text, not binary."""
    target = tmp_path / "cjk.md"
    target.write_bytes((b"a" * 8190) + "가나다".encode())

    result = _run_read_script(target)

    assert result["encoding"] == "utf-8"
    assert result["content"].endswith("가나다")


@pytest.mark.parametrize("pad", [8189, 8190, 8191])
def test_read_script_emoji_at_prefix_boundary(tmp_path: Path, pad: int) -> None:
    """4-byte emoji at any sub-boundary offset must classify as text."""
    target = tmp_path / f"emoji_{pad}.md"
    target.write_bytes((b"a" * pad) + "😀tail".encode())

    result = _run_read_script(target)

    assert result["encoding"] == "utf-8"
    assert "😀tail" in result["content"]


def test_read_script_genuine_binary_returns_base64(tmp_path: Path) -> None:
    target = tmp_path / "bin.dat"
    target.write_bytes(b"\x00\x01\x02\xff\xfe" * 2000)

    result = _run_read_script(target)

    assert result["encoding"] == "base64"


def test_build_read_cmd_classifies_mkv_as_video() -> None:
    """`.mkv` reads must run the binary path, not the text path, in the sandbox."""
    assert "file_type = 'video'" in _build_read_cmd("/clips/a.mkv", 0, 100)
    # Sanity: a plain text file still classifies as text.
    assert "file_type = 'text'" in _build_read_cmd("/notes.txt", 0, 100)


@pytest.mark.skipif(sys.platform == "win32", reason="/bin/sh is unavailable on Windows")
def test_build_read_cmd_shell_outputs_single_json_document(tmp_path: Path) -> None:
    """The generated sandbox command must not append prose after the JSON result."""
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree")

    proc = subprocess.run(  # noqa: S603  # command is built from the project's sandbox template
        ["/bin/sh", "-c", _build_read_cmd(str(target), 0, 100)],
        capture_output=True,
        text=True,
        check=True,
    )

    result = json.loads(proc.stdout.strip())
    assert result["content"] == "one\ntwo\nthree"
    assert result["total_lines"] == 3
    # Real consumers merge stderr into stdout (the template ends with `2>&1`),
    # so any stderr noise — e.g. a stray command substitution in the template —
    # would corrupt the JSON those consumers parse.
    assert proc.stderr == ""


def test_read_script_mid_buffer_invalid_utf8_returns_base64(tmp_path: Path) -> None:
    """Corruption inside the prefix must still route to base64 (not swallowed)."""
    target = tmp_path / "midbad.dat"
    target.write_bytes(b"a" * 100 + b"\xff\xff" + b"a" * 9000)

    result = _run_read_script(target)

    assert result["encoding"] == "base64"


def test_read_script_ascii_larger_than_prefix(tmp_path: Path) -> None:
    """Pure-ASCII control: file >8192 bytes must classify as text."""
    target = tmp_path / "ascii.txt"
    target.write_bytes(b"hello\n" * 2000)

    result = _run_read_script(target)

    assert result["encoding"] == "utf-8"


def test_read_script_reports_pagination_metadata(tmp_path: Path) -> None:
    """The read script emits the source-line range and next offset for a partial page."""
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree\nfour\nfive")

    result = _run_read_script(target, offset=1, limit=2)

    assert result["total_lines"] == 5
    assert result["start_line"] == 2
    assert result["end_line"] == 3
    assert result["next_offset"] == 3


def test_read_script_final_window_has_null_next_offset(tmp_path: Path) -> None:
    """Reaching EOF reports `next_offset` as null while still counting all lines."""
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree")

    result = _run_read_script(target, offset=1, limit=100)

    assert result["total_lines"] == 3
    assert result["start_line"] == 2
    assert result["end_line"] == 3
    assert result["next_offset"] is None


def test_read_script_zero_limit_returns_empty_content(tmp_path: Path) -> None:
    """A degenerate `limit` reads nothing, with no pagination keys to validate.

    `no_lines_requested` flags the window as never inspected so the middleware
    can tell it apart from an inspected-but-empty file.
    """
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree")

    result = _run_read_script(target, offset=0, limit=0)

    assert result == {"encoding": "utf-8", "content": "", "no_lines_requested": True}


def test_build_read_cmd_clamps_negative_offset_to_first_line(tmp_path: Path) -> None:
    """A negative offset is clamped by the builder, which the script relies on.

    Asserted through the script's output rather than the generated source: the
    script has no negative-offset guard of its own, so an unclamped value would
    reach `_parse_read_output` as `start_line=-2` and surface to the model as an
    opaque "unexpected server response".
    """
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree")

    result = _run_read_cmd(_build_read_cmd(str(target), -3, 2))

    assert result["start_line"] == 1
    assert result["end_line"] == 2
    assert result["content"] == "one\ntwo"


def test_build_read_cmd_clamps_negative_limit_to_empty_read(tmp_path: Path) -> None:
    """A negative limit is floored to the zero-limit case the script handles."""
    target = tmp_path / "notes.txt"
    target.write_text("one\ntwo\nthree")

    result = _run_read_cmd(_build_read_cmd(str(target), -3, -1))

    assert result == {"encoding": "utf-8", "content": "", "no_lines_requested": True}


def test_read_script_zero_limit_on_empty_file_reports_empty_file(tmp_path: Path) -> None:
    """The empty-file check precedes the limit check, so the reminder wins."""
    target = tmp_path / "blank.txt"
    target.write_text("")

    result = _run_read_script(target, offset=0, limit=0)

    assert "empty contents" in result["content"]


def test_read_script_bounds_total_count_and_does_not_decode_unrequested_bytes(tmp_path: Path) -> None:
    target = tmp_path / "large.txt"
    target.write_bytes(b"first\n" + (b"a" * (1024 * 1024)) + b"\xff")

    result = _run_read_script(target, offset=0, limit=1)

    assert result["encoding"] == "utf-8"
    assert result["content"] == "first"
    assert result["total_lines"] is None
    assert result["start_line"] == 1
    assert result["end_line"] == 1
    assert result["next_offset"] == 1


def test_read_script_truncation_next_offset_reflects_rendered_lines(tmp_path: Path) -> None:
    """A byte-capped page must not advance `next_offset` past lines it dropped.

    Regression: counting a partially rendered boundary line toward the resume
    offset made a re-read from `next_offset` skip that line's remaining bytes.
    """
    line = "x" * 100_000
    target = tmp_path / "big.txt"
    target.write_text("\n".join([line] * 8))

    result = _run_read_script(target, offset=0, limit=8)

    assert result["total_lines"] == 8
    assert result["start_line"] == 1
    assert "truncated" in result["content"].lower()
    assert result["next_offset"] is not None
    # Resume at the count of fully rendered lines, short of the 8-line window.
    assert result["end_line"] == result["next_offset"]
    assert 0 < result["next_offset"] < 8


def test_read_script_single_oversized_line_advances_to_avoid_loop(tmp_path: Path) -> None:
    """A lone line larger than the byte cap still advances `next_offset` (no re-read loop)."""
    target = tmp_path / "huge_line.txt"
    target.write_text("small0\n" + ("y" * 600_000) + "\nsmall2")

    result = _run_read_script(target, offset=1, limit=5)

    assert result["total_lines"] == 3
    assert result["start_line"] == 2
    # The oversized line cannot be paginated within, so resume past it.
    assert result["end_line"] == 2
    assert result["next_offset"] == 2


# -- script-level permission/error tests --------------------------------------
# Direct subprocess runs of read/edit/glob inline scripts on the local FS,
# exercising the OSError-handling branches that mock-bypassed tests cannot
# reach.


_PERMISSION_DENIED_SKIP = pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod 000 does not deny access on Windows or as root",
)


def _run_edit_script(
    path: Path,
    old: str,
    new: str,
    replace_all: bool = False,  # noqa: FBT001, FBT002
) -> dict:
    payload = json.dumps({"path": str(path), "old": old, "new": new, "replace_all": replace_all})
    payload_b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
    cmd = _EDIT_COMMAND_TEMPLATE.format(payload_b64=payload_b64)
    _, _, tail = cmd.partition('python3 -c "')
    script, _, _ = tail.partition('" 2>&1')
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        input=payload_b64,
        capture_output=True,
        text=True,
        check=False,
    )
    return json.loads(proc.stdout.strip())


def _run_glob_script(path: Path, pattern: str) -> str:
    cmd = _GLOB_COMMAND_TEMPLATE.format(
        path_b64=base64.b64encode(str(path).encode("utf-8")).decode("ascii"),
        pattern_b64=base64.b64encode(pattern.encode("utf-8")).decode("ascii"),
    )
    _, _, tail = cmd.partition('python3 -c "')
    script, _, _ = tail.partition('" 2>&1')
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout


@_PERMISSION_DENIED_SKIP
def test_read_script_permission_denied(tmp_path: Path) -> None:
    """Read script must surface permission_denied, not crash with a traceback."""
    target = tmp_path / "locked.txt"
    target.write_text("secret")
    target.chmod(0o000)
    try:
        result = _run_read_script(target)
        assert result == {"error": "permission_denied"}
    finally:
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_read_script_is_a_directory(tmp_path: Path) -> None:
    """Read script must surface a structured error when path is a directory."""
    result = _run_read_script(tmp_path)
    assert result.get("error") == "not_a_file"


@_PERMISSION_DENIED_SKIP
def test_edit_script_permission_denied(tmp_path: Path) -> None:
    """Edit script must surface permission_denied, not crash with a traceback."""
    target = tmp_path / "locked.txt"
    target.write_text("old content")
    target.chmod(0o000)
    try:
        result = _run_edit_script(target, "old", "new")
        assert result == {"error": "permission_denied"}
    finally:
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)


def test_glob_script_path_not_found(tmp_path: Path) -> None:
    """Glob script must surface path_not_found instead of crashing on chdir."""
    missing = tmp_path / "does_not_exist"
    output = _run_glob_script(missing, "*.py")
    data = json.loads(output.strip().split("\n")[0])
    assert data == {"error": "path_not_found"}


@_PERMISSION_DENIED_SKIP
def test_glob_script_permission_denied(tmp_path: Path) -> None:
    """Glob script must surface permission_denied instead of crashing on chdir."""
    locked = tmp_path / "locked_dir"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        output = _run_glob_script(locked, "*.py")
        data = json.loads(output.strip().split("\n")[0])
        assert data == {"error": "permission_denied"}
    finally:
        locked.chmod(stat.S_IRWXU)


def test_glob_script_keeps_absolute_pattern_under_search_root(tmp_path: Path) -> None:
    """Absolute glob patterns are treated as search-root-relative, not host-rooted."""
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    (workspace / "src").mkdir(parents=True)
    outside.mkdir()
    (workspace / "src" / "ok.py").write_text("print('ok')")
    (outside / "secret.py").write_text("print('secret')")

    output = _run_glob_script(workspace, "/src/*.py")
    records = [json.loads(line) for line in output.strip().split("\n") if line]

    assert [record["path"] for record in records] == [str(PurePosixPath("src") / "ok.py")]
    assert str(outside / "secret.py") not in output


def test_glob_script_rejects_traversal_pattern(tmp_path: Path) -> None:
    """Relative patterns must not climb outside the requested search root."""
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.py").write_text("print('secret')")

    output = _run_glob_script(workspace, "../outside/*.py")
    records = [json.loads(line) for line in output.strip().split("\n") if line]

    assert records == [{"error": "invalid_pattern"}]
    assert str(outside / "secret.py") not in output


# -- grep path-glob template runtime behavior ---------------------------------
# Direct execution of the formatted _GREP_PATH_GLOB_TEMPLATE script. Mock-based
# tests stub execute() output and so cannot catch a real defect in the template
# body (a dropped `recursive=True`, a wrong delimiter, a broken chdir) — exactly
# the silent-zero-results class this route exists to fix.


def _run_grep_glob_script(
    path: Path,
    pattern: str,
    glob: str,
    max_count: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute the formatted `_GREP_PATH_GLOB_TEMPLATE` script directly.

    Extracts the inline `python3 -c` body from the command `_build_grep_cmd`
    produces (dropping the shell wrapper) and runs it via the interpreter,
    mirroring `_run_glob_script`. Returns the `CompletedProcess` so callers can
    assert on both stdout and the exit code — the template's error-surfacing
    contract depends on a non-zero exit propagating rather than being masked.
    """
    cmd = _build_grep_cmd(pattern, str(path), glob, max_count)
    _, _, tail = cmd.partition('python3 -c "')
    script, _, _ = tail.rpartition('"')
    return subprocess.run(  # noqa: S603  # script is the project's own _GREP_PATH_GLOB_TEMPLATE, not user input
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )


def _parse_script_records(stdout: str) -> list[tuple[str, int, str]]:
    r"""Parse the template's `path\0line_num:text\n` records for assertions."""
    records: list[tuple[str, int, str]] = []
    for line in stdout.split("\n"):
        if not line:
            continue
        file_path, rest = line.split("\0", 1)
        num, text = rest.split(":", 1)
        records.append((file_path, int(num), text))
    return records


def test_grep_glob_script_matches_recursively_and_prefixes_path(tmp_path: Path) -> None:
    """`src/**/*.py` matches .py files at any depth under src, path-prefixed and sorted."""
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("alpha needle here\n")
    (tmp_path / "src" / "pkg" / "b.py").write_text("needle in b\n")
    (tmp_path / "src" / "pkg" / "c.txt").write_text("needle in c\n")  # excluded: not .py
    (tmp_path / "other.py").write_text("needle in other\n")  # excluded: not under src

    proc = _run_grep_glob_script(tmp_path, "needle", "src/**/*.py")

    assert proc.returncode == 0
    records = _parse_script_records(proc.stdout)
    # Paths are prefixed with the search root and sorted, and only src/*.py match.
    assert [r[0] for r in records] == [
        str(tmp_path / "src" / "a.py"),
        str(tmp_path / "src" / "pkg" / "b.py"),
    ]
    assert "c.txt" not in proc.stdout
    assert "other.py" not in proc.stdout


def test_grep_glob_script_stops_after_cap_probe(tmp_path: Path) -> None:
    """A slash-glob search emits only the cap plus one truncation probe record."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "matches.py").write_text("needle\n" * 20)

    proc = _run_grep_glob_script(tmp_path, "needle", "src/*.py", max_count=2)

    assert proc.returncode == 0
    assert len(_parse_script_records(proc.stdout)) == 3
    result = _parse_grep_output(
        ExecuteResponse(output=proc.stdout, exit_code=proc.returncode, truncated=False),
        str(tmp_path),
        max_count=2,
    )
    assert result.truncated is True
    assert result.matches is not None
    assert len(result.matches) == 2


def test_grep_glob_script_terminates_records_end_to_end(tmp_path: Path) -> None:
    """Two matched files whose last line lacks a newline parse as two records.

    Drives the real template (not a hand-written mock string) through
    `_parse_grep_output` to prove the newline-termination fix prevents record
    concatenation across files.
    """
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"needle")  # no trailing newline
    (tmp_path / "src" / "b.py").write_bytes(b"needle")  # no trailing newline

    proc = _run_grep_glob_script(tmp_path, "needle", "src/*.py")

    assert proc.returncode == 0
    resp = ExecuteResponse(output=proc.stdout, exit_code=proc.returncode, truncated=False)
    result = _parse_grep_output(resp, str(tmp_path))
    assert result.error is None
    assert result.matches is not None
    assert len(result.matches) == 2
    assert {m["path"] for m in result.matches} == {
        str(tmp_path / "src" / "a.py"),
        str(tmp_path / "src" / "b.py"),
    }


def test_grep_glob_script_strips_leading_slash(tmp_path: Path) -> None:
    """A leading `/` in the glob stays relative to the search root, not the host root."""
    (tmp_path / "sub").mkdir()
    (tmp_path / "top.py").write_text("needle\n")
    (tmp_path / "sub" / "deep.py").write_text("needle\n")

    proc = _run_grep_glob_script(tmp_path, "needle", "/*.py")

    assert proc.returncode == 0
    records = _parse_script_records(proc.stdout)
    # `/*.py` -> `*.py`: matches only the top-level file under the search root.
    assert [r[0] for r in records] == [str(tmp_path / "top.py")]


def test_grep_glob_script_rejects_traversal_pattern(tmp_path: Path) -> None:
    """Slash globs must not allow `..` to escape the search root."""
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("needle\n")

    proc = _run_grep_glob_script(workspace, "needle", "../outside/*.txt")

    assert proc.returncode != 0
    assert proc.stdout == ""
    assert "path traversal" in proc.stderr


def test_grep_glob_script_skips_symlinks_outside_root(tmp_path: Path) -> None:
    """Realpath containment keeps symlink matches inside the declared root."""
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    src = workspace / "src"
    outside.mkdir()
    src.mkdir(parents=True)
    (outside / "secret.py").write_text("needle\n")
    (src / "link.py").symlink_to(outside / "secret.py")
    (src / "safe.py").write_text("needle\n")

    proc = _run_grep_glob_script(workspace, "needle", "src/*.py")

    assert proc.returncode == 0
    records = _parse_script_records(proc.stdout)
    assert [r[0] for r in records] == [str(src / "safe.py")]


@_PERMISSION_DENIED_SKIP
def test_grep_glob_script_surfaces_error_on_unreadable_root(tmp_path: Path) -> None:
    """An inaccessible search root yields a non-zero exit, not a silent empty result.

    Confirms `|| true` was removed: a `chdir` failure propagates so
    `_parse_grep_output` reports an error instead of `matches=[]`.
    """
    locked = tmp_path / "locked_dir"
    locked.mkdir()
    locked.chmod(0o000)
    try:
        proc = _run_grep_glob_script(locked, "needle", "src/*.py")
    finally:
        locked.chmod(stat.S_IRWXU)

    assert proc.returncode != 0
    resp = ExecuteResponse(output=proc.stdout, exit_code=proc.returncode, truncated=False)
    result = _parse_grep_output(resp, str(locked))
    assert result.error is not None
    assert result.matches is None


# -- glob host-side error surfacing -------------------------------------------


def test_glob_surfaces_error_from_script() -> None:
    """When the inline script emits an error JSON line, GlobResult.error is set.

    Mirrors read()/ls() convention: sandbox emits a short code; host wraps
    with the path prefix and reports entries=None.
    """
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "permission_denied"})

    result = sandbox.glob("*.py", path="/locked")

    assert result.matches is None
    assert result.error == "Path '/locked': permission_denied"


def test_glob_path_not_found_sets_error() -> None:
    """Glob path_not_found code is wrapped with the search path."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "path_not_found"})

    result = sandbox.glob("*.py", path="/missing")

    assert result.matches is None
    assert result.error == "Path '/missing': path_not_found"


def test_glob_error_code_is_not_logged(caplog: pytest.LogCaptureFixture) -> None:
    """A helper error code is a normal tool outcome, so glob logs nothing, like `read`."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "path_not_found"})

    with caplog.at_level(logging.DEBUG, logger="deepagents.backends.sandbox"):
        result = sandbox.glob("*.py", path="/missing")

    assert result.error == "Path '/missing': path_not_found"
    assert not caplog.records


def test_glob_empty_returns_empty_matches() -> None:
    """Empty stdout still means a successful, empty search."""
    sandbox = MockSandbox()
    sandbox._next_output = ""

    result = sandbox.glob("*.py", path="/some/dir")

    assert result.error is None
    assert result.matches == []


# -- glob output parsing: partial and malformed results ------------------------


def test_glob_absolutizes_search_root_relative_paths() -> None:
    """The script reports relative paths; `deny` rules only match absolute ones."""
    resp = ExecuteResponse(output=json.dumps({"path": "sub/b.py", "is_dir": False}), exit_code=0)

    result = _parse_glob_output(resp, "/workspace")

    assert result.matches == [{"path": "/workspace/sub/b.py", "is_dir": False}]


def test_glob_absolutizes_against_root_search_path() -> None:
    """A `/` search root must not produce a doubled slash."""
    resp = ExecuteResponse(output=json.dumps({"path": "a.py", "is_dir": False}), exit_code=0)

    result = _parse_glob_output(resp, "/")

    assert result.matches == [{"path": "/a.py", "is_dir": False}]


def test_glob_propagates_transport_truncation() -> None:
    """`ExecuteResponse.truncated` must reach `GlobResult`, or a clipped list reads as complete."""
    resp = ExecuteResponse(
        output=json.dumps({"path": "a.py", "is_dir": False}),
        exit_code=0,
        truncated=True,
    )

    result = _parse_glob_output(resp, "/w")

    assert result.truncated is True
    assert result.matches == [{"path": "/w/a.py", "is_dir": False}]


def test_glob_keeps_complete_matches_before_transport_clipped_line() -> None:
    """A clipped final JSONL record must not discard its complete predecessors."""
    resp = ExecuteResponse(
        output='{"path": "a.py", "is_dir": false}\n{"path": "b.py", "is_d',
        exit_code=0,
        truncated=True,
    )

    result = _parse_glob_output(resp, "/w")

    assert result.error is None
    assert result.truncated is True
    assert result.matches == [{"path": "/w/a.py", "is_dir": False}]


def test_glob_walk_warning_marks_result_truncated() -> None:
    """A budget-exhausted or partial walk is valid but incomplete."""
    lines = [
        json.dumps({"path": "a.py", "is_dir": False}),
        json.dumps({"warning": "truncated"}),
    ]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0)

    result = _parse_glob_output(resp, "/w")

    assert result.truncated is True
    assert result.matches == [{"path": "/w/a.py", "is_dir": False}]


@pytest.mark.parametrize(
    "output",
    [
        pytest.param("Traceback (most recent call last):\nRecursionError: boom", id="traceback"),
        pytest.param("sh: 1: python3: not found", id="no_interpreter"),
        pytest.param('{"path": "a.py", "is_dir": false}\n{"path": "b.py", "is_d', id="clipped_line"),
        pytest.param("5", id="non_dict_json"),
        pytest.param('{"is_dir": false}', id="missing_path"),
    ],
)
def test_glob_unparseable_output_is_an_error_not_an_empty_search(output: str) -> None:
    """Silently skipping unreadable lines turns any remote crash into "no files found".

    `2>&1` merges stderr into stdout, so a traceback, a missing interpreter or a
    transport-clipped line all arrive here as non-JSON.
    """
    resp = ExecuteResponse(output=output, exit_code=0)

    result = _parse_glob_output(resp, "/w")

    assert result.matches is None
    assert result.error is not None
    assert "unexpected output" in result.error


@pytest.mark.parametrize(
    ("exit_code", "output"),
    [
        pytest.param(137, "", id="sigkill_no_output"),
        pytest.param(127, "", id="missing_interpreter"),
        pytest.param(1, '{"path": "a.py", "is_dir": false}', id="partial_then_failure"),
    ],
)
def test_glob_nonzero_exit_is_an_error_not_an_empty_search(exit_code: int, output: str) -> None:
    """A killed helper must not report "no files found" with full confidence.

    This is the most damaging failure a search tool has: the agent concludes the
    files do not exist and may recreate them. The partial case matters too -- a
    crash after some matches must not be presented as an exhaustive result.
    """
    resp = ExecuteResponse(output=output, exit_code=exit_code)

    result = _parse_glob_output(resp, "/w")

    assert result.matches is None
    assert result.error is not None
    assert "glob helper failed" in result.error


def test_glob_empty_output_preserves_transport_truncation() -> None:
    """Output clipped to nothing is not a confident empty result."""
    resp = ExecuteResponse(output="", exit_code=0, truncated=True)

    result = _parse_glob_output(resp, "/w")

    assert result.matches == []
    assert result.truncated is True
    assert result.truncation_reason == "transport"


def test_glob_empty_output_without_truncation_is_a_clean_empty_result() -> None:
    """The ordinary "nothing matched" case stays untruncated."""
    result = _parse_glob_output(ExecuteResponse(output="", exit_code=0), "/w")

    assert result.matches == []
    assert result.truncated is False
    assert result.truncation_reason is None


def test_glob_walk_warning_does_not_excuse_a_trailing_traceback() -> None:
    """The clipped-final-line exemption belongs to transport truncation only.

    A walk that self-reported a budget warning cannot produce a torn JSON
    record, so a trailing traceback after one must still be a hard error --
    otherwise the exemption swallows exactly the crash it was built to surface.
    """
    lines = [
        json.dumps({"path": "a.py", "is_dir": False}),
        json.dumps({"warning": "truncated"}),
        "Traceback (most recent call last):",
    ]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0, truncated=False)

    result = _parse_glob_output(resp, "/w")

    assert result.matches is None
    assert result.error is not None
    assert "unexpected output" in result.error


def test_glob_transport_truncation_still_excuses_a_clipped_final_line() -> None:
    """The exemption itself must keep working when the transport did clip."""
    lines = [
        json.dumps({"path": "a.py", "is_dir": False}),
        '{"path": "b.py", "is_d',
    ]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0, truncated=True)

    result = _parse_glob_output(resp, "/w")

    assert result.matches == [{"path": "/w/a.py", "is_dir": False}]
    assert result.truncated is True


def test_glob_unreadable_subtree_is_distinguished_from_budget() -> None:
    """The two truncation causes need opposite advice, so they must not collapse."""
    budget = _parse_glob_output(ExecuteResponse(output=json.dumps({"warning": "truncated"}), exit_code=0), "/w")
    unreadable = _parse_glob_output(
        ExecuteResponse(
            output=json.dumps({"warning": "walk_errors", "count": 2, "sample": ["PermissionError:./x"]}),
            exit_code=0,
        ),
        "/w",
    )

    assert budget.truncation_reason == "budget"
    assert unreadable.truncation_reason == "unreadable"


def test_glob_unreadable_outranks_budget_when_both_are_reported() -> None:
    """`unreadable` is the cause narrowing cannot fix, so it must not be masked."""
    lines = [
        json.dumps({"warning": "walk_errors", "count": 1, "sample": ["PermissionError:./x"]}),
        json.dumps({"warning": "truncated"}),
    ]
    resp = ExecuteResponse(output="\n".join(lines), exit_code=0)

    result = _parse_glob_output(resp, "/w")

    assert result.truncation_reason == "unreadable"


def test_glob_non_string_path_is_an_error_not_a_crash() -> None:
    """A non-`str` path would raise inside `_absolutize_glob_path`."""
    resp = ExecuteResponse(output=json.dumps({"path": 5, "is_dir": False}), exit_code=0)

    result = _parse_glob_output(resp, "/w")

    assert result.matches is None
    assert result.error is not None


def test_glob_pattern_too_broad_is_distinct_from_traversal() -> None:
    """Over-broad and rejected patterns need different codes to be actionable."""
    too_broad = _parse_glob_output(ExecuteResponse(output=json.dumps({"error": "pattern_too_broad"}), exit_code=0), "/w")
    traversal = _parse_glob_output(ExecuteResponse(output=json.dumps({"error": "invalid_pattern"}), exit_code=0), "/w")

    assert too_broad.error == "Path '/w': pattern_too_broad"
    assert traversal.error == "Path '/w': invalid_pattern"


# -- _map_edit_error coverage for new codes -----------------------------------


def test_map_edit_error_permission_denied() -> None:
    """_map_edit_error returns a readable message for permission_denied."""
    result = _map_edit_error("permission_denied", "/test/file.txt", "old")
    assert result.error is not None
    assert "permission" in result.error.lower()
    assert "/test/file.txt" in result.error


# -- read host-side error wrapping for new codes -----------------------------


def test_read_permission_denied_surfaces_error() -> None:
    """read() wraps permission_denied from the inline script onto ReadResult.error."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "permission_denied"})

    result = sandbox.read("/test/locked.txt")

    assert result.file_data is None
    assert result.error is not None
    assert "permission_denied" in result.error
    assert "/test/locked.txt" in result.error


def test_sandbox_edit_inline_permission_denied() -> None:
    """edit() (inline) wraps permission_denied from the inline script."""
    sandbox = MockSandbox()
    sandbox._next_output = json.dumps({"error": "permission_denied"})

    result = sandbox.edit("/test/locked.txt", "old", "new")

    assert result.error is not None
    assert "permission" in result.error.lower()
    assert "/test/locked.txt" in result.error


# -- async override tests (issue #665) ----------------------------------------
#
# These tests verify that the async helpers on BaseSandbox call aexecute()
# rather than wrapping the sync methods with asyncio.to_thread. The fixture is
# a NativeAsyncSandbox that overrides aexecute() with a coroutine that records
# all calls, while execute() raises to prove it is never reached.


class NativeAsyncSandbox(BaseSandbox):
    """Sandbox where aexecute() is natively async; execute() always raises."""

    def __init__(self) -> None:
        self._aexecute_calls: list[str] = []
        self._aupload_calls: list[list[tuple[str, bytes]]] = []
        self._next_output: str = ""
        self._next_exit_code: int = 0

    @property
    def id(self) -> str:
        return "native-async-sandbox"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        msg = "sync execute() must not be called from async helpers"
        raise RuntimeError(msg)

    async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ASYNC109
        self._aexecute_calls.append(command)
        output = self._next_output
        exit_code = self._next_exit_code
        return ExecuteResponse(output=output, exit_code=exit_code, truncated=False)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        msg = "sync upload_files() must not be called from async helpers"
        raise RuntimeError(msg)

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self._aupload_calls.append(files)
        return [FileUploadResponse(path=f[0], error=None) for f in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        msg = "sync download_files() must not be called from async helpers"
        raise RuntimeError(msg)


async def test_als_calls_aexecute() -> None:
    """als() must call aexecute(), not the sync execute()."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"path": "/foo/bar.txt", "is_dir": False})

    result = await sandbox.als("/foo")

    assert len(sandbox._aexecute_calls) == 1
    assert result.error is None
    assert result.entries is not None


async def test_aread_calls_aexecute() -> None:
    """aread() must call aexecute(), not the sync execute()."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"encoding": "utf-8", "content": "hello"})

    result = await sandbox.aread("/foo/bar.txt")

    assert len(sandbox._aexecute_calls) == 1
    assert result.error is None
    assert result.file_data is not None


async def test_agrep_calls_aexecute() -> None:
    """agrep() must call aexecute(), not the sync execute()."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = "/foo/bar.txt\x00" + "1:hello"
    sandbox._next_exit_code = 0

    result = await sandbox.agrep("hello")

    assert len(sandbox._aexecute_calls) == 1
    assert result.error is None


async def test_aglob_calls_aexecute() -> None:
    """aglob() must call aexecute(), not the sync execute()."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"path": "/foo/bar.txt", "is_dir": False})

    result = await sandbox.aglob("**/*.txt")

    assert len(sandbox._aexecute_calls) == 1
    assert result.error is None
    assert result.matches is not None


async def test_awrite_calls_aexecute_and_aupload_files() -> None:
    """awrite() must call aexecute() for preflight and aupload_files(), not sync methods."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = ""
    sandbox._next_exit_code = 0

    result = await sandbox.awrite("/foo/new.txt", "content")

    assert len(sandbox._aexecute_calls) == 1, "expected one aexecute call for preflight"
    assert len(sandbox._aupload_calls) == 1, "expected one aupload_files call"
    assert result.error is None
    assert result.path == "/foo/new.txt"


async def test_aedit_inline_calls_aexecute() -> None:
    """aedit() (small payload) must call aexecute(), not the sync execute()."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"count": 1})

    result = await sandbox.aedit("/foo/bar.txt", "old", "new")

    assert len(sandbox._aexecute_calls) == 1
    assert result.error is None
    assert result.occurrences == 1


async def test_aedit_via_upload_calls_aexecute_and_aupload_files() -> None:
    """aedit() (large payload) must call aexecute() and aupload_files(), not sync methods."""
    sandbox = NativeAsyncSandbox()
    sandbox._next_output = json.dumps({"count": 1})
    large = "x" * (_EDIT_INLINE_MAX_BYTES + 1)

    result = await sandbox.aedit("/foo/bar.txt", large, "new")

    assert len(sandbox._aupload_calls) == 1, "expected one aupload_files call for temp files"
    assert len(sandbox._aexecute_calls) == 1, "expected one aexecute call for server-side replace"
    assert result.error is None


# -- direct unit tests for module-level helper functions ----------------------


def test_map_edit_error_file_not_found() -> None:
    result = _map_edit_error("file_not_found", "/a/b.txt", "old")
    assert result.error is not None
    assert "not found" in result.error.lower()
    assert "/a/b.txt" in result.error


def test_map_edit_error_not_a_file() -> None:
    result = _map_edit_error("not_a_file", "/a/b.txt", "old")
    assert result.error is not None
    assert "not a regular file" in result.error.lower()
    assert "/a/b.txt" in result.error


def test_map_edit_error_not_a_text_file() -> None:
    result = _map_edit_error("not_a_text_file", "/a/b.bin", "old")
    assert result.error is not None
    assert "not a text file" in result.error.lower()
    assert "/a/b.bin" in result.error


def test_map_edit_error_string_not_found() -> None:
    result = _map_edit_error("string_not_found", "/a/b.txt", "needle")
    assert result.error is not None
    assert "not found" in result.error.lower()
    assert "needle" in result.error


def test_map_edit_error_multiple_occurrences() -> None:
    result = _map_edit_error("multiple_occurrences", "/a/b.txt", "needle")
    assert result.error is not None
    assert "multiple" in result.error.lower() or "replace_all" in result.error
    assert "needle" in result.error


def test_check_preflight_result_nonzero_exit_returns_error() -> None:
    resp = ExecuteResponse(output="Error: file exists", exit_code=1, truncated=False)
    result = _check_preflight_result(resp, "/a/b.txt")
    assert result is not None
    assert result.error is not None
    assert "Error: file exists" in result.error


def test_check_preflight_result_error_in_output_returns_error() -> None:
    resp = ExecuteResponse(output="Error: parent dir missing", exit_code=0, truncated=False)
    result = _check_preflight_result(resp, "/a/b.txt")
    assert result is not None
    assert result.error is not None
    assert "Error: parent dir missing" in result.error


def test_check_preflight_result_success_returns_none() -> None:
    resp = ExecuteResponse(output="", exit_code=0, truncated=False)
    result = _check_preflight_result(resp, "/a/b.txt")
    assert result is None


def test_parse_grep_output_non_integer_line_number_is_skipped() -> None:
    # Format: path\0not_a_number:text — int() raises ValueError, line is treated as parse error.
    output = "file.py\0not_a_number:some text"
    resp = ExecuteResponse(output=output, exit_code=0, truncated=False)
    result = _parse_grep_output(resp, ".")
    # The only line has a bad line number; no valid matches → error is set.
    assert result.matches is None or result.matches == []
    assert result.error is not None


class TestSandboxDelete:
    """BaseSandbox.delete probes existence then maps the `rm -rf` exit onto DeleteResult."""

    def test_delete_success(self) -> None:
        sandbox = MockSandbox()
        sandbox._next_output = ""
        sandbox._next_exit_code = 0
        result = sandbox.delete("/file.txt")
        assert result.error is None
        assert result.path == "/file.txt"
        # The shell command quotes the path and uses rm -rf (recursive)
        assert sandbox.last_command is not None
        assert "rm -rf" in sandbox.last_command
        assert "/file.txt" in sandbox.last_command

    def test_delete_directory_uses_recursive_rm(self) -> None:
        sandbox = MockSandbox()
        sandbox._next_output = ""
        sandbox._next_exit_code = 0
        result = sandbox.delete("/some/dir")
        assert result.error is None
        assert result.path == "/some/dir"
        assert sandbox.last_command is not None
        assert "rm -rf" in sandbox.last_command
        assert "/some/dir" in sandbox.last_command

    def test_delete_missing_returns_not_found(self) -> None:
        # `test -e` exits 1 for a missing path; delete must return a not-found error.
        sandbox = MockSandbox()
        sandbox._next_exit_code = 1  # test -e reports path absent
        result = sandbox.delete("/missing.txt")
        assert result.path is None
        assert result.error is not None
        assert "not found" in result.error

    def test_delete_probe_checks_broken_symlink(self) -> None:
        # The existence probe must also `test -L` so a broken symlink (where
        # `test -e` fails but the link exists) is still deleted, not reported
        # missing. Guards the `|| test -L` clause, which the mock's single
        # exit code cannot otherwise distinguish.
        sandbox = MockSandbox()
        sandbox._responses = [("", 0), ("", 0)]  # probe ok, rm ok
        sandbox.delete("/link")
        probe = sandbox.commands[0]
        assert "test -e" in probe
        assert "test -L" in probe

    def test_delete_unknown_probe_exit_is_not_treated_as_missing(self) -> None:
        # `exit_code` may be None when the backend cannot determine a status.
        # An unknown probe result must NOT be reported as not-found; it falls
        # through to `rm` instead of fabricating a diagnosis.
        sandbox = MockSandbox()
        sandbox._responses = [("", None), ("", 0)]  # probe unknown, rm ok
        result = sandbox.delete("/file.txt")
        assert result.error is None
        assert result.path == "/file.txt"
        assert len(sandbox.commands) == 2  # probe did not short-circuit

    def test_delete_failure_reports_output(self) -> None:
        # A non-zero exit from rm (e.g. a permission error) surfaces rm's stderr.
        sandbox = MockSandbox()
        # Queue: test -e succeeds (file exists), then rm -rf fails with output.
        sandbox._responses = [
            ("", 0),
            ("rm: cannot remove '/some/dir': Is a directory", 1),
        ]
        result = sandbox.delete("/some/dir")
        assert result.path is None
        assert result.error is not None
        assert "Error deleting file" in result.error
        assert "Is a directory" in result.error

    def test_delete_failure_unknown_error(self) -> None:
        # Non-zero exit from rm with no output falls back to a generic message.
        sandbox = MockSandbox()
        # Queue: test -e succeeds (file exists), then rm -rf fails silently.
        sandbox._responses = [("", 0), ("", 1)]
        result = sandbox.delete("/file.txt")
        assert result.path is None
        assert result.error is not None
        assert "unknown error" in result.error

    async def test_adelete_success(self) -> None:
        sandbox = MockSandbox()
        sandbox._next_output = ""
        sandbox._next_exit_code = 0
        result = await sandbox.adelete("/file.txt")
        assert result.error is None
        assert result.path == "/file.txt"

    async def test_adelete_missing_returns_not_found(self) -> None:
        # `adelete` delegates to `delete`, so the not-found contract holds async.
        sandbox = MockSandbox()
        sandbox._next_exit_code = 1  # test -e reports path absent
        result = await sandbox.adelete("/missing.txt")
        assert result.path is None
        assert result.error is not None
        assert "not found" in result.error


class _HangingSandbox(MockSandbox):
    """Sandbox whose async execute never returns, standing in for a wedged host."""

    async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:  # noqa: ASYNC109  # Mirrors the BaseSandbox.aexecute signature under test
        await asyncio.sleep(3600)
        msg = "unreachable"
        raise AssertionError(msg)


@pytest.mark.asyncio
async def test_aglob_is_bounded_by_a_transport_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """The script's own TIME_BUDGET bounds only the walk, not the round-trip.

    Without an outer bound a wedged sandbox hangs the caller indefinitely, and
    `aglob` was the one search entry point with no such bound.
    """
    monkeypatch.setattr("deepagents.backends.sandbox.ASYNC_GLOB_TIMEOUT", 0.05)
    be = _HangingSandbox()

    result = await be.aglob("*.py", "/w")

    assert result.matches is None
    assert result.error is not None
    assert "timed out" in result.error


def test_glob_search_root_is_forced_absolute() -> None:
    """A relative root yields relative matches, which bypass every deny rule.

    `_check_fs_permission` only matches `deny` patterns against absolute paths,
    so a relative path silently escapes them (see test_permissions.py).
    """
    assert _glob_search_root("workspace") == "/workspace"
    assert _glob_search_root("/workspace") == "/workspace"
    assert _glob_search_root(None) == "/"
    assert _glob_search_root("") == "/"


class TestParseCaptureExecuteOutput:
    """Meta-line parsing for capture-at-source `execute` offload.

    Pure-function coverage, so these run everywhere -- unlike the end-to-end
    offload tests, which need a real shell and are gated on `RUN_SANDBOX_TESTS`.
    """

    @staticmethod
    def _meta(*fields: object) -> str:
        return " ".join([_EXECUTE_CAPTURE_SENTINEL, *(str(f) for f in fields)]) + "\nBODY"

    @pytest.mark.parametrize(
        ("surplus", "expected_marker"),
        [
            (-10, False),  # single huge line: wc -l counted fewer lines than the budget
            (-1, False),
            # The wrapper only inserts a marker when the surplus is strictly
            # positive, so `0` -- exactly head+tail lines, no middle to drop --
            # must not select the marker-explaining note.
            (0, False),
            (1, True),
            (4990, True),
        ],
    )
    def test_marker_flag_set_only_by_positive_surplus(self, *, surplus: int, expected_marker: bool) -> None:
        result = _parse_capture_execute_output(ExecuteResponse(output=self._meta(0, 1, 0, surplus)))

        assert result.offloaded is True
        assert result.preview_has_truncation_marker is expected_marker

    def test_parses_exit_code_and_cap_flag(self) -> None:
        result = _parse_capture_execute_output(ExecuteResponse(output=self._meta(3, 1, 1, 7)))

        assert result.offloaded is True
        assert result.response.exit_code == 3
        assert result.response.truncated is True
        assert result.response.output == "BODY"
        assert result.preview_has_truncation_marker is True

    def test_inline_output_is_not_offloaded(self) -> None:
        result = _parse_capture_execute_output(ExecuteResponse(output=self._meta(0, 0, 0, 0)))

        assert result.offloaded is False
        assert result.preview_has_truncation_marker is False

    @pytest.mark.parametrize(
        "bad_surplus",
        ["junk", "", "1.5"],
    )
    def test_unparseable_surplus_keeps_exit_code_and_cap_flag(self, bad_surplus: str) -> None:
        """An unreadable surplus costs only the note's wording, never the exit code.

        The surplus is parsed separately from the exit code precisely so a garbled
        fifth field cannot discard a good exit code and cap flag by dropping the
        whole result onto the raw-output fallback path -- which would also frame a
        preview as complete output and leak the sentinel line to the model.
        """
        result = _parse_capture_execute_output(ExecuteResponse(output=self._meta(3, 1, 1, bad_surplus)))

        assert result.offloaded is True
        assert result.response.exit_code == 3
        assert result.response.truncated is True
        assert result.response.output == "BODY"
        # Unknown surplus degrades to "no marker" rather than claiming one.
        assert result.preview_has_truncation_marker is False

    @pytest.mark.parametrize(
        ("bad_meta", "reason"),
        [
            (f"{_EXECUTE_CAPTURE_SENTINEL} 0 1 0\nBODY", "legacy four-field meta line"),
            (f"{_EXECUTE_CAPTURE_SENTINEL} 0 1 0 0 0\nBODY", "too many fields"),
            (f"{_EXECUTE_CAPTURE_SENTINEL} junk 1 0 0\nBODY", "non-integer exit code"),
            ("no sentinel here at all\nBODY", "sentinel absent"),
            ("sh: warning: banner\n" + f"{_EXECUTE_CAPTURE_SENTINEL} 0 1 0 0\nBODY", "banner before sentinel"),
        ],
    )
    def test_malformed_meta_falls_back_to_raw_output(self, bad_meta: str, reason: str) -> None:
        result = _parse_capture_execute_output(ExecuteResponse(output=bad_meta))

        assert result.offloaded is False, reason
        assert result.response.output == bad_meta, reason
        assert result.preview_has_truncation_marker is False, reason

    def test_malformed_meta_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """The fallback reframes a preview as complete output, so it must not be silent."""
        with caplog.at_level(logging.WARNING, logger="deepagents.backends.sandbox"):
            _parse_capture_execute_output(ExecuteResponse(output=f"{_EXECUTE_CAPTURE_SENTINEL} 0 1 0\nBODY"))

        assert any("meta line absent or malformed" in r.getMessage() for r in caplog.records)

    def test_unparseable_exit_code_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        """Same reason as its two sibling fallbacks: the caller cannot tell it happened."""
        with caplog.at_level(logging.WARNING, logger="deepagents.backends.sandbox"):
            _parse_capture_execute_output(ExecuteResponse(output=f"{_EXECUTE_CAPTURE_SENTINEL} junk 1 0 0\nBODY"))

        assert any("non-integer exit code" in r.getMessage() for r in caplog.records)

    def test_marker_flag_requires_offloaded(self) -> None:
        """A response carrying no preview can never claim a marker, whatever the surplus."""
        result = _parse_capture_execute_output(ExecuteResponse(output=self._meta(0, 0, 0, 5)))

        assert result.offloaded is False
        assert result.preview_has_truncation_marker is False

    def test_unparseable_surplus_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.WARNING, logger="deepagents.backends.sandbox"):
            _parse_capture_execute_output(ExecuteResponse(output=self._meta(0, 1, 0, "junk")))

        assert any("non-integer preview line surplus" in r.getMessage() for r in caplog.records)

    def test_backend_truncation_propagates_through_fallback(self) -> None:
        result = _parse_capture_execute_output(ExecuteResponse(output="garbage", truncated=True))

        assert result.offloaded is False
        assert result.response.truncated is True


class TestCaptureWrapperNotices:
    """The wrapper's in-band notices must match what the note promises the model.

    Every assertion here is on the static parts of the generated wrapper, so one
    build shared across the class is enough.
    """

    cmd: Final = _build_capture_execute_cmd("echo hi", "/sandbox/cap", inline_budget=100)

    def test_marker_format_derives_from_shared_template(self) -> None:
        """Wrapper marker and preview note render the same shape, from one template."""
        # The wrapper emits the marker via printf with the count as the operand.
        assert TRUNCATION_MARKER_TEMPLATE.format(omitted_lines="%s") in self.cmd
        # And nothing hardcodes a second, drifting copy of the shape.
        assert TRUNCATION_MARKER_TEMPLATE.format(omitted_lines="%s") == "... [%s lines truncated] ..."

    def test_wrapper_emits_clip_notice_only_in_byte_excerpt_branch(self) -> None:
        # Guarded by a byte comparison, so a preview that loses nothing stays quiet.
        assert _EXECUTE_CAPTURE_CLIP_NOTICE.format(captured_bytes="%s") in self.cmd
        assert f'[ "$__da_bytes" -gt $(({_EXECUTE_CAPTURE_HEAD_BYTES} + {_EXECUTE_CAPTURE_TAIL_BYTES})) ]' in self.cmd

    def test_clip_notice_has_a_capped_variant_selected_by_the_cap_flag(self) -> None:
        """A capped capture must not advertise the cap as the total, nor promise the full output."""
        assert '[ "$__da_capped" -eq 1 ]' in self.cmd
        assert _EXECUTE_CAPTURE_CLIP_NOTICE_CAPPED.format(captured_bytes="%s") in self.cmd
        assert _EXECUTE_CAPTURE_CLIP_NOTICE.format(captured_bytes="%s") in self.cmd
        # Only the uncapped wording may claim the path holds everything.
        assert _EXECUTE_CAPTURE_CLIP_NOTICE_CAPPED.count("full output at the path above") == 0

    def test_head_tail_branch_discloses_its_byte_caps(self) -> None:
        """The marker counts whole middle lines only, so byte-cap losses need their own notice.

        Guarded by comparing the line-capped excerpt sizes against the byte caps, so a
        preview whose excerpts fit stays quiet.
        """
        assert _EXECUTE_CAPTURE_EXCERPT_CLIP_NOTICE in self.cmd
        assert f'[ "$__da_head_bytes" -gt {_EXECUTE_CAPTURE_HEAD_BYTES} ]' in self.cmd
        assert f'[ "$__da_tail_bytes" -gt {_EXECUTE_CAPTURE_TAIL_BYTES} ]' in self.cmd
        # Takes no operand, so it must not smuggle in a printf conversion.
        assert "%" not in _EXECUTE_CAPTURE_EXCERPT_CLIP_NOTICE

    def test_head_tail_line_budget_matches_surplus_arithmetic(self) -> None:
        """The surplus the wrapper reports is relative to these two constants."""
        assert f"$((__da_lines - {_EXECUTE_CAPTURE_HEAD_LINES} - {_EXECUTE_CAPTURE_TAIL_LINES}))" in self.cmd


# -- grep directory exclusion ----------------------------------------------------
# Runs the real grep / Python-template commands, since exclusion semantics live in
# GNU grep's `--exclude-dir` and the template's glob walk rather than in parsing.

_GREP: Final = shutil.which("grep")
_GNU_GREP: Final = (
    bool(_GREP)
    and "(GNU grep)"
    in subprocess.run(  # noqa: S603  # fixed argv, resolved grep binary
        [_GREP or "grep", "--version"], capture_output=True, text=True, check=False
    ).stdout
)


class _ShellSandbox(MockSandbox):
    """Runs commands with the local shell."""

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        proc = subprocess.run(  # noqa: S603  # command is built from the project's sandbox templates
            ["/bin/sh", "-c", command],
            capture_output=True,
            text=True,
            check=False,
        )
        return ExecuteResponse(output=proc.stdout + proc.stderr, exit_code=proc.returncode, truncated=False)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    for rel in ("src/app.py", "src/app.js", ".git/packed-refs", "node_modules/pkg/index.js"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("needle\n")
    return tmp_path


def _grep_paths(sandbox: BaseSandbox, path: Path, glob: str | None = None) -> set[str]:
    result = sandbox.grep("needle", str(path), glob)
    assert result.error is None
    return {str(Path(match["path"]).relative_to(path)) for match in result.matches or []}


@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/sh").is_file(), reason="requires /bin/sh")
@pytest.mark.skipif(not _GNU_GREP, reason="the grep route targets GNU grep")
def test_grep_skips_git_but_still_searches_an_explicit_git_root(checkout: Path) -> None:
    sandbox = _ShellSandbox()

    assert _grep_paths(sandbox, checkout) == {"src/app.py", "src/app.js", "node_modules/pkg/index.js"}
    assert _grep_paths(sandbox, checkout / ".git") == {"packed-refs"}


@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/sh").is_file(), reason="requires /bin/sh")
@pytest.mark.skipif(not _GNU_GREP, reason="the grep route targets GNU grep")
def test_grep_exclude_dirs_can_be_extended_on_the_grep_route(checkout: Path) -> None:
    sandbox = _ShellSandbox()
    sandbox.grep_exclude_dirs = (".git", "node_modules")

    assert _grep_paths(sandbox, checkout, "*.js") == {"src/app.js"}


@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/sh").is_file(), reason="requires /bin/sh")
def test_grep_exclude_dirs_apply_to_path_globs(checkout: Path) -> None:
    sandbox = _ShellSandbox()
    sandbox.grep_exclude_dirs = (".git", "node_modules")

    assert _grep_paths(sandbox, checkout, "**/*.js") == {"src/app.js"}


@pytest.fixture(params=[False, True], ids=["gnu-grep", "ripgrep"])
def grep_shell(request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _ShellSandbox:
    if not _GNU_GREP or not Path("/bin/sh").is_file():
        pytest.skip("requires GNU grep and /bin/sh")
    rg = shutil.which("rg")
    if request.param and rg is None:
        pytest.skip("requires ripgrep")
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("grep", "head", "python3"):
        executable = shutil.which(tool)
        assert executable is not None
        (tools / tool).symlink_to(executable)
    marker = tmp_path / "rg-used"
    if request.param:
        (tools / "rg").write_text(f'#!/bin/sh\nprintf used > "{marker}"\nexec "{rg}" "$@"\n')
        (tools / "rg").chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "missing-config"))
    yield _ShellSandbox()
    assert marker.exists() == request.param


@pytest.mark.parametrize("glob", [None, "*.py", "{literal}.py", "!literal.py", "#literal.py"])
async def test_grep_remote_tool_parity(grep_shell: _ShellSandbox, tmp_path: Path, glob: str | None) -> None:
    root = tmp_path / "search"
    expected = []
    for rel in ("top:colon.py", "nested/deep.py", ".hidden.py", ".hidden/inside.py", "{literal}.py", "!literal.py", "#literal.py", "other.txt"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("not a match\nneedle[.*]: final", encoding="utf-8")
        if glob is None or (glob == "*.py" and rel.endswith(".py")) or glob == rel:
            expected.append({"path": str(target), "line": 2, "text": "needle[.*]: final"})
    for rel in (".git/data.py", "nested/.git/data.py", "node_modules/data.py", "nested/node_modules/data.py"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("needle[.*]\n", encoding="utf-8")
    (root / ".gitignore").write_text("*.py\n", encoding="utf-8")
    (root / "link.py").symlink_to(root / "top:colon.py")
    (root / "binary.py").write_bytes(b"\0needle[.*]\n")
    grep_shell.grep_exclude_dirs = (".git", "node_modules")
    for result in (grep_shell.grep("needle[.*]", str(root), glob), await grep_shell.agrep("needle[.*]", str(root), glob)):
        assert result.error is None
        assert sorted(result.matches or [], key=lambda match: match["path"]) == sorted(expected, key=lambda match: match["path"])
        assert not result.truncated
    single = grep_shell.grep("needle[.*]", str(root / "other.txt"), "*.py")
    assert single.matches == []
    assert grep_shell.grep("absent", str(root)).matches == []
    assert grep_shell.grep("needle", str(root / "missing")).matches == []
    assert grep_shell.grep("needle", str(root / "binary.py")).matches == []
    assert grep_shell.grep("needle", str(root / "link.py")).matches == [{"path": str(root / "link.py"), "line": 2, "text": "needle[.*]: final"}]
    alternatives = grep_shell.grep("not a match\nfinal", str(root), "[to]*.py")
    assert alternatives.matches == [
        {"path": str(root / "top:colon.py"), "line": 1, "text": "not a match"},
        {"path": str(root / "top:colon.py"), "line": 2, "text": "needle[.*]: final"},
    ]


@pytest.mark.parametrize(
    ("glob", "expected"),
    [
        ("{a,b}.py", {"{a,b}.py"}),
        ("#x.py", {"#x.py"}),
        ("!x.py", {"!x.py"}),
        ("a.py ", {"a.py "}),
        ("[a.py", {"[a.py"}),
        ("[[:alpha:]].py", {"a.py", "b.py"}),
        ("a.py\\", {"a.py\\"}),
        (r"\a.py", {"a.py"}),
        ("**.py", {"a.py", "b.py", "{a,b}.py", "#x.py", "!x.py", "[a.py"}),
    ],
)
async def test_grep_glob_dialect_compatibility(grep_shell: _ShellSandbox, tmp_path: Path, glob: str, expected: set[str]) -> None:
    root = tmp_path / "search"
    root.mkdir()
    for name in ("a.py", "b.py", "{a,b}.py", "#x.py", "!x.py", "a.py ", "a.py\\", "[a.py"):
        (root / name).write_text("needle\n")
    assert len(grep_shell.grep("needle", str(root)).matches or []) == 8
    assert _grep_paths(grep_shell, root, glob) == expected
    result = await grep_shell.agrep("needle", str(root), glob)
    assert result.error is None
    assert {Path(match["path"]).name for match in result.matches or []} == expected


@pytest.mark.parametrize(
    ("excluded", "expected"),
    [
        ("{a,b}", {"a/file", "b/file", "[ab]/file", "cache/file", "cache1/file"}),
        ("[ab]", {"{a,b}/file", "[ab]/file", "cache/file", "cache1/file"}),
        ("cache**", {"a/file", "b/file", "{a,b}/file", "[ab]/file"}),
        (r"\a", {"b/file", "{a,b}/file", "[ab]/file", "cache/file", "cache1/file"}),
    ],
)
def test_grep_exclusion_dialect_compatibility(grep_shell: _ShellSandbox, tmp_path: Path, excluded: str, expected: set[str]) -> None:
    root = tmp_path / "search"
    for name in ("a", "b", "{a,b}", "[ab]", "cache", "cache1"):
        (root / name).mkdir(parents=True)
        (root / name / "file").write_text("needle\n")
    assert len(grep_shell.grep("needle", str(root)).matches or []) == 6
    grep_shell.grep_exclude_dirs = (excluded,)
    assert _grep_paths(grep_shell, root) == expected


@pytest.mark.parametrize("pattern", ["needle\nother", "needle\n", "\nneedle"])
def test_grep_newline_patterns_are_alternatives(grep_shell: _ShellSandbox, tmp_path: Path, pattern: str) -> None:
    root = tmp_path / "search"
    root.mkdir()
    (root / "file").write_text("needle\nother\n")
    assert len(grep_shell.grep("needle", str(root)).matches or []) == 1
    result = grep_shell.grep(pattern, str(root))
    assert result.error is None
    assert [match["text"] for match in result.matches or []] == ["needle", "other"]


@pytest.mark.parametrize("count", [2, 3, 4])
def test_grep_remote_tool_truncation(grep_shell: _ShellSandbox, tmp_path: Path, count: int) -> None:
    root = tmp_path / "search"
    root.mkdir()
    target = root / "matches.txt"
    target.write_text("needle\n" * count, encoding="utf-8")
    result = grep_shell.grep("needle", str(root), max_count=3)
    assert result.error is None
    assert len(result.matches or []) == min(count, 3)
    assert result.truncated == (count > 3)


# -- large edit temp-dir fallback & hook tests (issue #8329) ------------------


class _WorkspaceScopedSandbox(MockSandbox):
    """Mock sandbox whose upload_files() rejects paths outside its workspace."""

    def __init__(self, workspace_root: str) -> None:
        super().__init__()
        self._workspace_root = workspace_root.rstrip("/")
        self.upload_batches: list[list[str]] = []

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        self.upload_batches.append([path for path, _ in files])
        responses: list[FileUploadResponse] = []
        prefix = f"{self._workspace_root}/"
        for path, content in files:
            if not path.startswith(prefix):
                responses.append(FileUploadResponse(path=path, error="permission_denied"))
                continue
            self._uploaded.append((path, content))
            self._file_store[path] = content
            responses.append(FileUploadResponse(path=path, error=None))
        return responses


@pytest.mark.parametrize("use_async", [False, True])
async def test_sandbox_edit_small_payload_uses_inline_when_tmp_disallowed(*, use_async: bool) -> None:
    """Small edits stay on the inline execute() path and never call upload_files()."""
    sandbox = _WorkspaceScopedSandbox("/workspace")
    sandbox._next_output = json.dumps({"count": 1})

    if use_async:
        result = await sandbox.aedit("/workspace/notes.txt", "a" * 100, "b" * 100)
    else:
        result = sandbox.edit("/workspace/notes.txt", "a" * 100, "b" * 100)

    assert result.error is None
    assert result.path == "/workspace/notes.txt"
    assert result.occurrences == 1
    assert sandbox.upload_batches == []


@pytest.mark.parametrize("use_async", [False, True])
async def test_sandbox_edit_large_payload_uses_tmp_when_writable(*, use_async: bool) -> None:
    """Large edits use /tmp in a single upload round-trip when /tmp is writable."""
    sandbox = MockSandbox()
    large_old = "c" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/workspace/notes.txt"] = f"before {large_old} after".encode()

    if use_async:
        result = await sandbox.aedit("/workspace/notes.txt", large_old, "replacement")
    else:
        result = sandbox.edit("/workspace/notes.txt", large_old, "replacement")

    assert result.error is None
    assert result.path == "/workspace/notes.txt"
    assert result.occurrences == 1
    assert sandbox._file_store["/workspace/notes.txt"] == b"before replacement after"
    assert len(sandbox._uploaded) == 2
    assert all(path.startswith("/tmp/.deepagents_edit_") for path, _ in sandbox._uploaded)  # noqa: S108
    assert not any(".deepagents_edit_" in key for key in sandbox._file_store)


@pytest.mark.parametrize("use_async", [False, True])
async def test_sandbox_edit_large_payload_falls_back_to_parent_when_tmp_upload_fails(*, use_async: bool) -> None:
    """Large edits fall back to the target file's parent directory when /tmp upload fails."""
    sandbox = _WorkspaceScopedSandbox("/workspace")
    large_old = "c" * 30_000
    large_new = "d" * 30_000
    sandbox._file_store["/workspace/sub/notes.txt"] = f"head\n{large_old}\ntail\n".encode()

    if use_async:
        result = await sandbox.aedit("/workspace/sub/notes.txt", large_old, large_new)
    else:
        result = sandbox.edit("/workspace/sub/notes.txt", large_old, large_new)

    assert result.error is None
    assert result.path == "/workspace/sub/notes.txt"
    assert result.occurrences == 1
    assert sandbox._file_store["/workspace/sub/notes.txt"] == f"head\n{large_new}\ntail\n".encode()
    assert len(sandbox.upload_batches) == 2
    assert all(path.startswith("/tmp/.deepagents_edit_") for path in sandbox.upload_batches[0])  # noqa: S108
    assert all(path.startswith("/workspace/sub/.deepagents_edit_") for path in sandbox.upload_batches[1])
    assert not any(".deepagents_edit_" in key for key in sandbox._file_store)


@pytest.mark.parametrize("use_async", [False, True])
async def test_sandbox_edit_large_payload_falls_back_on_temp_read_failed(*, use_async: bool) -> None:
    """Large edits fall back to the target parent when execute() cannot read /tmp temp files."""
    sandbox = MockSandbox()
    large_old = "e" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/workspace/notes.txt"] = f"start {large_old} end".encode()
    original_execute = sandbox.execute

    def execute_with_isolated_tmp(command: str, *, timeout: int | None = None) -> ExecuteResponse:
        old_m = re.search(r"old_path = base64\.b64decode\('([^']+)'\)", command)
        if old_m is not None:
            old_path = base64.b64decode(old_m.group(1)).decode("utf-8")
            if old_path.startswith("/tmp/"):  # noqa: S108
                return ExecuteResponse(
                    output=json.dumps({"error": "temp_read_failed", "detail": "No such file or directory"}),
                    exit_code=0,
                )
        return original_execute(command, timeout=timeout)

    sandbox.execute = execute_with_isolated_tmp  # type: ignore[assignment]

    if use_async:
        result = await sandbox.aedit("/workspace/notes.txt", large_old, "updated")
    else:
        result = sandbox.edit("/workspace/notes.txt", large_old, "updated")

    assert result.error is None
    assert result.path == "/workspace/notes.txt"
    assert result.occurrences == 1
    assert sandbox._file_store["/workspace/notes.txt"] == b"start updated end"
    assert any(path.startswith("/workspace/.deepagents_edit_") for path, _ in sandbox._uploaded)


@pytest.mark.parametrize("use_async", [False, True])
async def test_sandbox_edit_temp_dir_hook_skips_tmp(*, use_async: bool) -> None:
    """Subclasses overriding _edit_temp_dir() upload directly there without touching /tmp."""

    class _CustomTempDirSandbox(_WorkspaceScopedSandbox):
        def _edit_temp_dir(self, file_path: str) -> str:
            return str(PurePosixPath(file_path).parent)

    sandbox = _CustomTempDirSandbox("/workspace")
    large_old = "f" * (_EDIT_INLINE_MAX_BYTES + 1)
    sandbox._file_store["/workspace/notes.txt"] = f"a{large_old}b".encode()

    if use_async:
        result = await sandbox.aedit("/workspace/notes.txt", large_old, "z")
    else:
        result = sandbox.edit("/workspace/notes.txt", large_old, "z")

    assert result.error is None
    assert result.occurrences == 1
    assert sandbox._file_store["/workspace/notes.txt"] == b"azb"
    assert len(sandbox.upload_batches) == 1
    assert all(path.startswith("/workspace/.deepagents_edit_") for path in sandbox.upload_batches[0])


def test_sandbox_edit_does_not_retry_when_target_is_already_in_tmp() -> None:
    """When the target file lives in /tmp and upload fails, do not retry /tmp a second time."""
    sandbox = _WorkspaceScopedSandbox("/workspace")
    large_old = "g" * (_EDIT_INLINE_MAX_BYTES + 1)

    result = sandbox.edit("/tmp/notes.txt", large_old, "new")  # noqa: S108

    assert result.error is not None
    assert "permission_denied" in result.error
    assert len(sandbox.upload_batches) == 1


@pytest.mark.skipif(sys.platform == "win32" or not Path("/bin/sh").is_file(), reason="requires /bin/sh")
def test_sandbox_edit_large_payload_real_shell_workspace_restricted(tmp_path: Path) -> None:
    """End-to-end reproduction of #8329 with a real shell and workspace-scoped upload_files()."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class _RealWorkspaceSandbox(BaseSandbox):
        @property
        def id(self) -> str:
            return "real-workspace-sandbox"

        def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
            proc = subprocess.run(  # noqa: S603
                ["/bin/sh", "-c", command],
                capture_output=True,
                text=True,
                cwd=str(workspace),
                timeout=timeout,
                check=False,
            )
            return ExecuteResponse(output=proc.stdout + proc.stderr, exit_code=proc.returncode)

        def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
            responses: list[FileUploadResponse] = []
            prefix = f"{workspace}/"
            for path, content in files:
                if not path.startswith(prefix):
                    responses.append(FileUploadResponse(path=path, error="permission_denied"))
                    continue
                Path(path).write_bytes(content)
                responses.append(FileUploadResponse(path=path, error=None))
            return responses

        def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
            return [FileDownloadResponse(path=p, content=Path(p).read_bytes(), error=None) for p in paths]

    sandbox = _RealWorkspaceSandbox()
    target = str(workspace / "notes.txt")
    small_old, small_new = "a" * 100, "b" * 100
    large_old, large_new = "c" * 30_000, "d" * 30_000

    assert sandbox.write(target, f"{small_old}\n{large_old}\n").error is None

    small_res = sandbox.edit(target, small_old, small_new)
    assert small_res.error is None
    assert small_res.occurrences == 1

    large_res = sandbox.edit(target, large_old, large_new)
    assert large_res.error is None
    assert large_res.path == target
    assert large_res.occurrences == 1
    assert Path(target).read_text(encoding="utf-8") == f"{small_new}\n{large_new}\n"
    assert list(workspace.glob(".deepagents_edit_*")) == []
