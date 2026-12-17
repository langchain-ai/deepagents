# ruff: noqa: S108, RUF001
"""Unit tests for BaseSandbox file operations using local subprocess.

This module tests the core file operations implemented in BaseSandbox:
- write(): Create new files
- read(): Read file contents with line numbers
- edit(): String replacement in files
- ls_info(): List directory contents
- grep(): Search for patterns
- glob(): Pattern matching for files

These tests use a LocalSubprocessSandbox that implements BaseSandbox
and executes commands on the local machine using subprocess.

These tests only run when RUN_SANDBOX_TESTS=true environment variable is set.

Linting exceptions:
- ruff: noqa: S108 - /tmp paths are fine for these unit tests. These tests are only meant to run on CI.
"""

import base64
import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path

import pytest
from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from deepagents.backends import CompositeBackend
from deepagents.backends.filesystem import _map_exception_to_standard_error
from deepagents.backends.protocol import (
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    WriteResult,
)
from deepagents.backends.sandbox import _EDIT_INLINE_MAX_BYTES, BaseSandbox
from deepagents.graph import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel

# Skip all tests in this module unless RUN_SANDBOX_TESTS=true
pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_SANDBOX_TESTS", "").lower() != "true",
    reason="Sandbox tests only run when RUN_SANDBOX_TESTS=true",
)

VIRTUAL_SANDBOX_ROOT = "/tmp/test_sandbox_ops"


class LocalSubprocessSandbox(BaseSandbox):
    """Local sandbox implementation using subprocess for command execution."""

    def __init__(self) -> None:
        """Initialize the local subprocess sandbox."""
        self._id = "local-subprocess-sandbox"
        self._virtual_root = VIRTUAL_SANDBOX_ROOT
        self._real_root = self._virtual_root
        # Real host shell, so capture-at-source (opt-in, default off) is supported.
        self.enable_capture_offload = True

    def set_real_root(self, real_root: str) -> None:
        """Set the on-disk directory used for test file operations."""
        self._real_root = real_root

    def _translate_command_paths(self, command: str) -> str:
        """Map virtual sandbox paths in commands to a real test directory."""
        if self._real_root == self._virtual_root:
            return command
        # Use a lambda replacement so that Windows paths (containing `\`) in
        # `self._real_root` are not interpreted as regex backreferences.
        return re.sub(r"/tmp/+test_sandbox_ops", lambda _: self._real_root, command)

    def _translate_output_paths(self, output: str) -> str:
        """Map real test directory paths back to the virtual sandbox path."""
        if self._real_root == self._virtual_root:
            return output
        return output.replace(self._real_root, self._virtual_root)

    def _to_real_path(self, path: str) -> str:
        """Translate a virtual test path to its real on-disk location."""
        if self._real_root == self._virtual_root:
            return path
        # See `_translate_command_paths` for why a lambda is used.
        return re.sub(r"/tmp/+test_sandbox_ops", lambda _: self._real_root, path)

    def _to_virtual_path(self, value: str) -> str:
        """Translate a real on-disk path back to the virtual test path."""
        if self._real_root == self._virtual_root:
            return value
        return value.replace(self._real_root, self._virtual_root)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        """Execute a command using subprocess on the local machine.

        Args:
            command: Full shell command string to execute.
            timeout: Maximum time in seconds to wait for the command.

                If None, uses the default of 30 seconds.

        Returns:
            ExecuteResponse with combined output, exit code, and truncation flag.
        """
        effective_timeout = timeout if timeout is not None else 30
        translated_command = self._translate_command_paths(command)
        try:
            # shell=True mimics real sandbox behavior; only runs in CI, poses no risk
            result = subprocess.run(  # noqa: S602
                translated_command,
                check=False,
                shell=True,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
            # Combine stdout and stderr
            output = self._translate_output_paths(result.stdout + result.stderr)
            return ExecuteResponse(
                output=output,
                exit_code=result.returncode,
                truncated=False,
            )
        except subprocess.TimeoutExpired:
            return ExecuteResponse(
                output=f"Error: Command timed out after {effective_timeout} seconds",
                exit_code=124,
                truncated=True,
            )
        # Catching all exceptions is appropriate for sandbox error handling
        except Exception as e:  # noqa: BLE001
            return ExecuteResponse(
                output=f"Error executing command: {e}",
                exit_code=1,
                truncated=False,
            )

    def ls(self, path: str) -> LsResult:
        """List files while preserving virtual-path expectations in tests."""
        result = super().ls(self._to_real_path(path))
        if result.entries is not None:
            for entry in result.entries:
                entry["path"] = self._to_virtual_path(entry["path"])
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        return result

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        """Read file content from the mapped real path."""
        result = super().read(self._to_real_path(file_path), offset=offset, limit=limit)
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        if result.file_data is not None:
            result.file_data = {**result.file_data, "content": self._to_virtual_path(result.file_data["content"])}
        return result

    def write(self, file_path: str, content: str) -> WriteResult:
        """Write file content to the mapped real path."""
        result = super().write(self._to_real_path(file_path), content)
        if result.path is not None:
            result.path = self._to_virtual_path(result.path)
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        return result

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,  # noqa: FBT001, FBT002
    ) -> EditResult:
        """Edit file content at the mapped real path."""
        result = super().edit(
            self._to_real_path(file_path),
            old_string,
            new_string,
            replace_all=replace_all,
        )
        if result.path is not None:
            result.path = self._to_virtual_path(result.path)
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        return result

    def grep(self, pattern: str, path: str | None = None, glob: str | None = None, *, ignore_case: bool = False) -> GrepResult:  # ty: ignore[invalid-method-override]  # Test helper omits `max_count`.
        """Run grep against mapped real paths and return virtual paths."""
        mapped_path = self._to_real_path(path) if path is not None else None
        result = super().grep(pattern, path=mapped_path, glob=glob, ignore_case=ignore_case)
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        if result.matches is not None:
            for match in result.matches:
                match["path"] = self._to_virtual_path(match["path"])
        return result

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        """Run glob against mapped real paths."""
        mapped_path = self._to_real_path(path) if path is not None else None
        result = super().glob(pattern, path=mapped_path)
        if result.error is not None:
            result.error = self._to_virtual_path(result.error)
        if result.matches is not None:
            for match in result.matches:
                match["path"] = self._to_virtual_path(match["path"])
        return result

    @property
    def id(self) -> str:
        """Unique identifier for the sandbox backend."""
        return self._id

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Write files to the local filesystem."""
        results: list[FileUploadResponse] = []
        for path, data in files:
            try:
                real_path = Path(self._to_real_path(path))
                real_path.parent.mkdir(parents=True, exist_ok=True)
                real_path.write_bytes(data)
                results.append(FileUploadResponse(path=path, error=None))
            except Exception as exc:
                error = _map_exception_to_standard_error(exc)
                if error is None:
                    raise
                results.append(FileUploadResponse(path=path, error=error))
        return results

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Read files from the local filesystem."""
        results: list[FileDownloadResponse] = []
        for path in paths:
            try:
                content = Path(self._to_real_path(path)).read_bytes()
                results.append(FileDownloadResponse(path=path, content=content, error=None))
            except Exception as exc:
                error = _map_exception_to_standard_error(exc)
                if error is None:
                    raise
                results.append(FileDownloadResponse(path=path, content=None, error=error))
        return results


class TestLocalSandboxOperations:
    """Test core sandbox file operations using a local subprocess sandbox."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[LocalSubprocessSandbox]:
        """Provide a single local subprocess sandbox instance for all tests."""
        return LocalSubprocessSandbox()

    @pytest.fixture(autouse=True)
    def setup_test_dir(self, sandbox: LocalSubprocessSandbox, tmp_path: Path) -> None:
        """Set up a clean test directory before each test."""
        sandbox.set_real_root(str(tmp_path / "sandbox_ops"))
        sandbox.execute("rm -rf /tmp/test_sandbox_ops && mkdir -p /tmp/test_sandbox_ops")

    # ==================== write() tests ====================

    def test_write_new_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing a new file with basic content."""
        test_path = "/tmp/test_sandbox_ops/new_file.txt"
        content = "Hello, sandbox!\nLine 2\nLine 3"

        result = sandbox.write(test_path, content)

        assert result.error is None
        assert result.path == test_path
        # Verify file was created
        exec_result = sandbox.execute(f"cat {test_path}")
        assert exec_result.output.strip() == content

    def test_write_creates_parent_dirs(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that write creates parent directories automatically."""
        test_path = "/tmp/test_sandbox_ops/deep/nested/dir/file.txt"
        content = "Nested file content"

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify file exists
        exec_result = sandbox.execute(f"cat {test_path}")
        assert exec_result.output.strip() == content

    def test_write_existing_file_overwrites(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that writing to an existing file overwrites it."""
        test_path = "/tmp/test_sandbox_ops/existing.txt"
        # Create file first
        sandbox.write(test_path, "First content")

        # Write again should overwrite
        result = sandbox.write(test_path, "Second content")

        assert result.error is None
        # Verify new content
        exec_result = sandbox.execute(f"cat {test_path}")
        assert exec_result.output.strip() == "Second content"

    def test_write_special_characters(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing content with special characters and escape sequences."""
        test_path = "/tmp/test_sandbox_ops/special.txt"
        content = "Special chars: $VAR, `command`, $(subshell), 'quotes', \"quotes\"\nTab\there\nBackslash: \\"

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify content is preserved exactly
        exec_result = sandbox.execute(f"cat {test_path}")
        assert exec_result.output.strip() == content

    def test_write_empty_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing an empty file."""
        test_path = "/tmp/test_sandbox_ops/empty.txt"
        content = ""

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify file exists but is empty
        exec_result = sandbox.execute(f"[ -f {test_path} ] && echo 'exists' || echo 'missing'")
        assert "exists" in exec_result.output

    def test_write_path_with_spaces(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing a file with spaces in the path."""
        test_path = "/tmp/test_sandbox_ops/dir with spaces/file name.txt"
        content = "Content in file with spaces"

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify file was created
        exec_result = sandbox.execute(f"cat '{test_path}'")
        assert exec_result.output.strip() == content

    def test_write_unicode_content(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing content with unicode characters and emojis."""
        test_path = "/tmp/test_sandbox_ops/unicode.txt"
        content = "Hello 👋 世界 مرحبا Привет 🌍\nLine with émojis 🎉"

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify content is preserved exactly
        exec_result = sandbox.execute(f"cat {test_path}")
        assert exec_result.output.strip() == content

    def test_write_consecutive_slashes_in_path(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that paths with consecutive slashes are handled correctly."""
        test_path = "/tmp//test_sandbox_ops///file.txt"
        content = "Content"

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify file exists (shell should normalize the path)
        exec_result = sandbox.execute("cat /tmp/test_sandbox_ops/file.txt")
        assert exec_result.output.strip() == content

    def test_write_very_long_content(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing a file with moderately long content (1000 lines)."""
        test_path = "/tmp/test_sandbox_ops/very_long.txt"
        content = "\n".join([f"Line {i} with some content here" for i in range(1000)])

        result = sandbox.write(test_path, content)

        assert result.error is None
        # Verify file has correct number of lines
        exec_result = sandbox.execute(f"wc -l {test_path}")
        # wc -l counts newlines, so 1000 lines = 999 newlines if last line has no newline
        assert "999" in exec_result.output or "1000" in exec_result.output

    def test_write_content_with_only_newlines(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test writing content that consists only of newlines."""
        test_path = "/tmp/test_sandbox_ops/only_newlines.txt"
        content = "\n\n\n\n\n"

        result = sandbox.write(test_path, content)

        assert result.error is None
        exec_result = sandbox.execute(f"wc -l {test_path}")
        assert "5" in exec_result.output

    # ==================== read() tests ====================

    def test_read_basic_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with basic content."""
        test_path = "/tmp/test_sandbox_ops/read_test.txt"
        content = "Line 1\nLine 2\nLine 3"
        sandbox.write(test_path, content)

        result = sandbox.read(test_path)

        assert result.error is None
        content = result.file_data["content"]
        # Backend returns raw content; line-number formatting is applied by middleware
        assert content == "Line 1\nLine 2\nLine 3"

    def test_read_nonexistent_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file that doesn't exist."""
        test_path = "/tmp/test_sandbox_ops/nonexistent.txt"

        result = sandbox.read(test_path)

        assert result.error is not None
        assert "not_found" in result.error.lower() or "not found" in result.error.lower()

    def test_read_permission_denied(self, sandbox: LocalSubprocessSandbox) -> None:
        """Read on a chmod 000 file must surface permission_denied, not crash."""
        test_path = "/tmp/test_sandbox_ops/locked_read.txt"
        sandbox.write(test_path, "secret")
        sandbox.execute(f"chmod 000 {test_path}")
        try:
            result = sandbox.read(test_path)
            assert result.file_data is None
            assert result.error is not None
            assert "permission_denied" in result.error
        finally:
            sandbox.execute(f"chmod {stat.S_IRUSR | stat.S_IWUSR:o} {test_path}")

    def test_read_directory_path(self, sandbox: LocalSubprocessSandbox) -> None:
        """Read on a directory must surface not_a_file, not crash."""
        base_dir = "/tmp/test_sandbox_ops/read_dir_target"
        sandbox.execute(f"mkdir -p {base_dir}")

        result = sandbox.read(base_dir)

        assert result.file_data is None
        assert result.error is not None
        assert "not_a_file" in result.error

    def test_read_empty_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading an empty file."""
        test_path = "/tmp/test_sandbox_ops/empty_read.txt"
        sandbox.write(test_path, "")

        result = sandbox.read(test_path)

        # Empty files should return a system reminder
        assert result.error is None
        content = result.file_data["content"]
        assert "empty" in content.lower() or content.strip() == ""

    def test_read_with_offset(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with offset parameter."""
        test_path = "/tmp/test_sandbox_ops/offset_test.txt"
        content = "\n".join([f"Row_{i}_content" for i in range(1, 11)])
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=5)

        assert result.error is None
        content = result.file_data["content"]
        # Should start from line 6 (offset=5 means skip first 5 lines)
        assert "Row_6_content" in content
        assert "Row_1_content" not in content

    def test_read_with_limit(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with limit parameter."""
        test_path = "/tmp/test_sandbox_ops/limit_test.txt"
        content = "\n".join([f"Row_{i}_content" for i in range(1, 101)])
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=0, limit=5)

        assert result.error is None
        content = result.file_data["content"]
        # Should only have first 5 lines
        assert "Row_1_content" in content
        assert "Row_5_content" in content
        assert "Row_6_content" not in content

    def test_read_with_offset_and_limit(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with both offset and limit."""
        test_path = "/tmp/test_sandbox_ops/offset_limit_test.txt"
        content = "\n".join([f"Row_{i}_content" for i in range(1, 21)])
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=10, limit=5)

        assert result.error is None
        content = result.file_data["content"]
        # Should have lines 11-15
        assert "Row_11_content" in content
        assert "Row_15_content" in content
        assert "Row_10_content" not in content
        assert "Row_16_content" not in content

    def test_read_unicode_content(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with unicode content."""
        test_path = "/tmp/test_sandbox_ops/unicode_read.txt"
        content = "Hello 👋 世界\nПривет мир\nمرحبا العالم"
        sandbox.write(test_path, content)

        result = sandbox.read(test_path)

        assert result.error is None
        content = result.file_data["content"]
        assert "👋" in content
        assert "世界" in content
        assert "Привет" in content

    def test_read_file_with_very_long_lines(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a file with lines longer than 2000 characters."""
        test_path = "/tmp/test_sandbox_ops/long_lines.txt"
        # Create a line with 3000 characters
        long_line = "x" * 3000
        content = f"Short line\n{long_line}\nAnother short line"
        sandbox.write(test_path, content)

        result = sandbox.read(test_path)

        # Should still read successfully (implementation may truncate)
        assert result.error is None
        content = result.file_data["content"]
        assert "Short line" in content

    def test_read_with_zero_limit(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading with limit=0 returns nothing."""
        test_path = "/tmp/test_sandbox_ops/zero_limit.txt"
        content = "Line 1\nLine 2\nLine 3"
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=0, limit=0)

        # Should return empty or no content lines
        content = result.file_data["content"] if result.file_data else ""
        assert "Line 1" not in content or content.strip() == ""

    def test_read_offset_beyond_file_length(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading with offset beyond the file length."""
        test_path = "/tmp/test_sandbox_ops/offset_beyond.txt"
        content = "Line 1\nLine 2\nLine 3"
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=100, limit=10)

        # Should return empty result or error (no lines to read)
        content = result.file_data["content"] if result.file_data else ""
        error = result.error or ""
        assert "Line 1" not in content and "Line 1" not in error
        assert "Line 2" not in content and "Line 2" not in error
        assert "Line 3" not in content and "Line 3" not in error

    def test_read_offset_at_exact_file_length(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading with offset exactly at file length."""
        test_path = "/tmp/test_sandbox_ops/offset_exact.txt"
        content = "\n".join([f"Line {i}" for i in range(1, 6)])  # 5 lines
        sandbox.write(test_path, content)

        result = sandbox.read(test_path, offset=5, limit=10)

        # Should return empty (offset=5 means skip first 5 lines)
        content = result.file_data["content"] if result.file_data else ""
        error = result.error or ""
        assert "Line 1" not in content and "Line 1" not in error
        assert "Line 5" not in content and "Line 5" not in error

    def test_read_very_large_file_in_chunks(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test reading a large file in chunks using offset and limit."""
        test_path = "/tmp/test_sandbox_ops/large_chunked.txt"
        # Create 1000 line file
        content = "\n".join([f"Line_{i:04d}_content" for i in range(1000)])
        sandbox.write(test_path, content)

        # Read first chunk
        r1 = sandbox.read(test_path, offset=0, limit=100)
        assert r1.error is None
        c1 = r1.file_data["content"]
        assert "Line_0000_content" in c1
        assert "Line_0099_content" in c1
        assert "Line_0100_content" not in c1

        # Read middle chunk
        r2 = sandbox.read(test_path, offset=500, limit=100)
        assert r2.error is None
        c2 = r2.file_data["content"]
        assert "Line_0500_content" in c2
        assert "Line_0599_content" in c2
        assert "Line_0499_content" not in c2

        # Read last chunk
        r3 = sandbox.read(test_path, offset=900, limit=100)
        assert r3.error is None
        c3 = r3.file_data["content"]
        assert "Line_0900_content" in c3
        assert "Line_0999_content" in c3

    # ==================== edit() tests ====================

    def test_edit_single_occurrence(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing a file with a single occurrence of the search string."""
        test_path = "/tmp/test_sandbox_ops/edit_single.txt"
        content = "Hello world\nGoodbye world\nHello again"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "Goodbye", "Farewell")

        assert result.error is None
        assert result.occurrences == 1
        # Verify change
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Farewell world" in file_content
        assert "Goodbye" not in file_content

    def test_edit_multiple_occurrences_without_replace_all(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing fails when multiple occurrences exist without replace_all."""
        test_path = "/tmp/test_sandbox_ops/edit_multi.txt"
        content = "apple\nbanana\napple\norange\napple"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "apple", "pear", replace_all=False)

        assert result.error is not None
        assert "multiple times" in result.error.lower()
        # Verify file unchanged
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "apple" in file_content
        assert "pear" not in file_content

    def test_edit_multiple_occurrences_with_replace_all(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing all occurrences with replace_all=True."""
        test_path = "/tmp/test_sandbox_ops/edit_replace_all.txt"
        content = "apple\nbanana\napple\norange\napple"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "apple", "pear", replace_all=True)

        assert result.error is None
        assert result.occurrences == 3
        # Verify all replaced
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "apple" not in file_content
        assert file_content.count("pear") == 3

    def test_edit_string_not_found(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing when search string is not found."""
        test_path = "/tmp/test_sandbox_ops/edit_not_found.txt"
        content = "Hello world"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "nonexistent", "replacement")

        assert result.error is not None
        assert "not found" in result.error.lower()

    def test_edit_nonexistent_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing a file that doesn't exist."""
        test_path = "/tmp/test_sandbox_ops/nonexistent_edit.txt"

        result = sandbox.edit(test_path, "old", "new")

        assert result.error is not None
        assert "not_found" in result.error.lower() or "not found" in result.error.lower()

    def test_edit_permission_denied(self, sandbox: LocalSubprocessSandbox) -> None:
        """Edit on a chmod 000 file must surface permission_denied, not crash."""
        test_path = "/tmp/test_sandbox_ops/locked_edit.txt"
        sandbox.write(test_path, "Hello world")
        sandbox.execute(f"chmod 000 {test_path}")
        try:
            result = sandbox.edit(test_path, "Hello", "Goodbye")
            assert result.error is not None
            assert "permission" in result.error.lower()
        finally:
            sandbox.execute(f"chmod {stat.S_IRUSR | stat.S_IWUSR:o} {test_path}")

    def test_edit_special_characters(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing with special characters and regex metacharacters."""
        test_path = "/tmp/test_sandbox_ops/edit_special.txt"
        content = "Price: $100.00\nPattern: [a-z]*\nPath: /usr/bin"
        sandbox.write(test_path, content)

        # Test with dollar signs
        result = sandbox.edit(test_path, "$100.00", "$200.00")
        assert result.error is None

        # Test with regex metacharacters
        result = sandbox.edit(test_path, "[a-z]*", "[0-9]+")
        assert result.error is None

        # Verify changes
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "$200.00" in file_content
        assert "[0-9]+" in file_content

    def test_edit_multiline_support(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that edit handles multiline strings correctly."""
        test_path = "/tmp/test_sandbox_ops/edit_multiline.txt"
        content = "Line 1\nLine 2\nLine 3"
        sandbox.write(test_path, content)

        # Should successfully replace multiline content
        result = sandbox.edit(test_path, "Line 1\nLine 2", "Combined")

        assert result.error is None
        assert result.occurrences == 1
        # Verify the replacement worked correctly
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Combined" in file_content
        assert "Line 3" in file_content
        assert "Line 1" not in file_content

    def test_edit_with_empty_new_string(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing to delete content (replace with empty string)."""
        test_path = "/tmp/test_sandbox_ops/edit_delete.txt"
        content = "Keep this\nDelete this part\nKeep this too"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "Delete this part\n", "")

        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Keep this" in file_content
        assert "Keep this too" in file_content
        assert "Delete this part" not in file_content

    def test_edit_identical_strings(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing where old_string equals new_string."""
        test_path = "/tmp/test_sandbox_ops/edit_identical.txt"
        content = "Same text"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "Same text", "Same text")

        # Should succeed with 1 occurrence
        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Same text" in file_content

    def test_edit_unicode_content(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing with unicode characters and emojis."""
        test_path = "/tmp/test_sandbox_ops/edit_unicode.txt"
        content = "Hello 👋 world\n世界 is beautiful"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "👋", "🌍")

        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "🌍" in file_content
        assert "👋" not in file_content

    def test_edit_whitespace_only_strings(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing with whitespace-only strings."""
        test_path = "/tmp/test_sandbox_ops/edit_whitespace.txt"
        content = "Line1    Line2"  # 4 spaces
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "    ", " ")  # Replace 4 spaces with 1

        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Line1 Line2" in file_content

    def test_edit_with_very_long_strings(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing with very long old and new strings."""
        test_path = "/tmp/test_sandbox_ops/edit_long.txt"
        old_string = "x" * 1000
        new_string = "y" * 1000
        content = f"Start\n{old_string}\nEnd"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, old_string, new_string)

        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "y" * 100 in file_content  # Check partial presence
        assert "x" * 100 not in file_content

    def test_edit_line_ending_preservation(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that edit preserves line endings correctly."""
        test_path = "/tmp/test_sandbox_ops/edit_line_endings.txt"
        content = "Line 1\nLine 2\nLine 3\n"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "Line 2", "Modified Line 2")

        assert result.error is None
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "Line 1" in file_content
        assert "Modified Line 2" in file_content
        assert "Line 3" in file_content

    def test_edit_partial_line_match(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test editing a substring within a line."""
        test_path = "/tmp/test_sandbox_ops/edit_partial.txt"
        content = "The quick brown fox jumps over the lazy dog"
        sandbox.write(test_path, content)

        result = sandbox.edit(test_path, "brown fox", "red cat")

        assert result.error is None
        assert result.occurrences == 1
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        file_content = read_result.file_data["content"]
        assert "red cat" in file_content
        assert "The quick red cat jumps" in file_content

    # ==================== CRLF handling (issue #2880) ====================

    @staticmethod
    def _place_raw(sandbox: "LocalSubprocessSandbox", virtual_path: str, raw: bytes) -> None:
        """Write raw bytes to the real path behind a virtual sandbox path.

        Bypasses `write()` so tests can seed files with CRLF byte sequences
        exactly as they would exist on disk (e.g. templates edited on
        Windows or shipped via npm without `.gitattributes`).
        """
        real = Path(sandbox._to_real_path(virtual_path))
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_bytes(raw)

    @staticmethod
    def _read_raw(sandbox: "LocalSubprocessSandbox", virtual_path: str) -> bytes:
        """Read raw bytes from the real path behind a virtual sandbox path."""
        return Path(sandbox._to_real_path(virtual_path)).read_bytes()

    def test_edit_crlf_file_lf_old_string_inline(self, sandbox: LocalSubprocessSandbox) -> None:
        """CRLF file + LF `old_string` (as the LLM sees it via read_file) should match.

        `read()` normalizes CRLF to LF for the LLM, so `old_string` arrives
        LF-only. The edit template reads raw bytes, so without CRLF-aware
        matching the replacement deterministically fails.
        """
        path = "/tmp/test_sandbox_ops/crlf_inline.txt"
        self._place_raw(sandbox, path, b"line1\r\nline2\r\nline3\r\n")

        result = sandbox.edit(path, "line1\nline2", "REPLACED")

        assert result.error is None
        assert result.occurrences == 1
        assert self._read_raw(sandbox, path) == b"REPLACED\r\nline3\r\n"

    def test_edit_crlf_file_preserves_line_endings_on_new_string(self, sandbox: LocalSubprocessSandbox) -> None:
        """`new_string` LF content should be written as CRLF on a CRLF file."""
        path = "/tmp/test_sandbox_ops/crlf_new_string.txt"
        self._place_raw(sandbox, path, b"a\r\nb\r\nc\r\n")

        result = sandbox.edit(path, "a\nb", "x\ny\nz")

        assert result.error is None
        assert result.occurrences == 1
        assert self._read_raw(sandbox, path) == b"x\r\ny\r\nz\r\nc\r\n"

    def test_edit_lf_file_remains_lf(self, sandbox: LocalSubprocessSandbox) -> None:
        """Pure-LF file with LF `old_string` should still work and stay LF."""
        path = "/tmp/test_sandbox_ops/lf_regression.txt"
        self._place_raw(sandbox, path, b"alpha\nbeta\ngamma\n")

        result = sandbox.edit(path, "alpha\nbeta", "one\ntwo")

        assert result.error is None
        assert result.occurrences == 1
        assert self._read_raw(sandbox, path) == b"one\ntwo\ngamma\n"

    def test_edit_mixed_endings_lf_section(self, sandbox: LocalSubprocessSandbox) -> None:
        """File with mixed endings: edits in an LF section stay LF."""
        path = "/tmp/test_sandbox_ops/mixed_lf_section.txt"
        self._place_raw(sandbox, path, b"lf1\nlf2\nlf3\ncrlf1\r\ncrlf2\r\n")

        result = sandbox.edit(path, "lf1\nlf2", "LF_REPLACED")

        assert result.error is None
        assert result.occurrences == 1
        assert self._read_raw(sandbox, path) == b"LF_REPLACED\nlf3\ncrlf1\r\ncrlf2\r\n"

    def test_edit_mixed_endings_crlf_section(self, sandbox: LocalSubprocessSandbox) -> None:
        """File with mixed endings: edits in a CRLF section stay CRLF."""
        path = "/tmp/test_sandbox_ops/mixed_crlf_section.txt"
        self._place_raw(sandbox, path, b"lf1\nlf2\ncrlf1\r\ncrlf2\r\ncrlf3\r\n")

        result = sandbox.edit(path, "crlf1\ncrlf2", "CRLF_REPLACED")

        assert result.error is None
        assert result.occurrences == 1
        assert self._read_raw(sandbox, path) == b"lf1\nlf2\nCRLF_REPLACED\r\ncrlf3\r\n"

    def test_edit_crlf_genuine_string_not_found_still_surfaces(self, sandbox: LocalSubprocessSandbox) -> None:
        """If no CRLF/LF variant matches, `string_not_found` must still surface."""
        path = "/tmp/test_sandbox_ops/crlf_missing.txt"
        self._place_raw(sandbox, path, b"alpha\r\nbeta\r\n")

        result = sandbox.edit(path, "definitely not present", "x")

        assert result.error is not None
        assert "not found" in result.error.lower()
        assert self._read_raw(sandbox, path) == b"alpha\r\nbeta\r\n"

    def test_edit_crlf_replace_all(self, sandbox: LocalSubprocessSandbox) -> None:
        """`replace_all=True` on a CRLF file should match and count every occurrence."""
        path = "/tmp/test_sandbox_ops/crlf_replace_all.txt"
        self._place_raw(sandbox, path, b"foo\r\nbar\r\nfoo\r\nbaz\r\n")

        result = sandbox.edit(path, "foo", "X", replace_all=True)

        assert result.error is None
        assert result.occurrences == 2
        assert self._read_raw(sandbox, path) == b"X\r\nbar\r\nX\r\nbaz\r\n"

    def test_edit_crlf_roundtrip_after_read(self, sandbox: LocalSubprocessSandbox) -> None:
        """End-to-end: read normalizes CRLF→LF, LLM uses that for old_string, edit preserves CRLF."""
        path = "/tmp/test_sandbox_ops/crlf_roundtrip.txt"
        self._place_raw(sandbox, path, b"## Summary\r\n\r\nHuman: hi\r\nAI: hello\r\n")

        read_result = sandbox.read(path)
        assert read_result.error is None
        llm_view = read_result.file_data["content"]
        # `read()` only shows LF to the LLM (sandbox.py:259 `newline=None`).
        assert "\r" not in llm_view

        result = sandbox.edit(path, "Human: hi\nAI: hello", "Human: bye\nAI: see you")

        assert result.error is None
        assert result.occurrences == 1
        # On-disk bytes must still be CRLF — style preserved.
        raw = self._read_raw(sandbox, path)
        assert b"\r\n" in raw
        assert b"Human: bye\r\nAI: see you\r\n" in raw

    def test_edit_crlf_file_lf_old_string_upload_path(self, sandbox: LocalSubprocessSandbox) -> None:
        """Same asymmetry exists in `_EDIT_TMPFILE_TEMPLATE` for large payloads."""
        path = "/tmp/test_sandbox_ops/crlf_upload.txt"
        # Build old/new strings larger than the inline threshold so the upload
        # path is exercised; embed a CRLF-containing marker for the LLM's LF view.
        marker_lf = "a\nb\nc"
        filler = "x" * (_EDIT_INLINE_MAX_BYTES + 100)
        old_lf = f"{marker_lf}\n{filler}"
        new_lf = f"REPLACED\n{filler}"

        marker_crlf = marker_lf.replace("\n", "\r\n")
        file_bytes = f"prefix\r\n{marker_crlf}\r\n{filler}\r\nsuffix\r\n".encode()
        self._place_raw(sandbox, path, file_bytes)

        result = sandbox.edit(path, old_lf, new_lf)

        assert result.error is None
        assert result.occurrences == 1
        raw = self._read_raw(sandbox, path)
        # The filler block is CRLF-ending in the file — the written new_string
        # should match that style.
        assert b"REPLACED\r\n" in raw
        assert raw.startswith(b"prefix\r\n")

    def test_edit_crlf_multiple_occurrences_without_replace_all(self, sandbox: LocalSubprocessSandbox) -> None:
        """`multiple_occurrences` still surfaces when the matched CRLF variant hits >1."""
        path = "/tmp/test_sandbox_ops/crlf_multi.txt"
        self._place_raw(sandbox, path, b"foo\r\nbar\r\nfoo\r\nbaz\r\n")

        result = sandbox.edit(path, "foo\n", "X\n")

        assert result.error is not None
        assert "multiple times" in result.error.lower()
        # File untouched.
        assert self._read_raw(sandbox, path) == b"foo\r\nbar\r\nfoo\r\nbaz\r\n"

    def test_edit_mixed_endings_replace_all_is_non_atomic(self, sandbox: LocalSubprocessSandbox) -> None:
        """Pins current contract: `replace_all` only replaces in the first matching style.

        On a mixed-ending file, the match-driven loop picks the first variant
        with count >= 1 and breaks. `replace_all` then only touches occurrences
        in that style. A second `edit()` call converges on the remaining
        occurrences in the other style. This test pins that behavior so any
        future change to make `replace_all` cross-style is deliberate.
        """
        path = "/tmp/test_sandbox_ops/mixed_replace_all.txt"
        self._place_raw(sandbox, path, b"foo\nbar\nfoo\r\nbaz\r\n")

        first = sandbox.edit(path, "foo", "X", replace_all=True)
        assert first.error is None
        # "foo" has no newlines; the as-is variant matches both occurrences.
        assert first.occurrences == 2
        assert self._read_raw(sandbox, path) == b"X\nbar\nX\r\nbaz\r\n"

        # A newline-spanning old_string *does* split across styles.
        self._place_raw(sandbox, path, b"hit\nnext\nhit\r\nnext\r\n")
        second = sandbox.edit(path, "hit\nnext", "Y", replace_all=True)
        assert second.error is None
        # Only the LF-style occurrence is replaced on this call.
        assert second.occurrences == 1
        assert self._read_raw(sandbox, path) == b"Y\nhit\r\nnext\r\n"

        # A follow-up edit catches the CRLF-style occurrence.
        third = sandbox.edit(path, "hit\nnext", "Y", replace_all=True)
        assert third.error is None
        assert third.occurrences == 1
        assert self._read_raw(sandbox, path) == b"Y\nY\r\n"

    # ==================== ls_info() tests ====================

    def test_ls_info_path_is_absolute(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that files returned from ls_info have absolute paths."""
        base_dir = "/tmp/test_sandbox_ops/ls_absolute"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "content")
        result = sandbox.ls(base_dir).entries
        assert result is not None
        assert len(result) == 1
        assert result[0]["path"] == "/tmp/test_sandbox_ops/ls_absolute/file.txt"

    def test_ls_info_basic_directory(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing a directory with files and subdirectories."""
        base_dir = "/tmp/test_sandbox_ops/ls_test"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file1.txt", "content1")
        sandbox.write(f"{base_dir}/file2.txt", "content2")
        sandbox.execute(f"mkdir -p {base_dir}/subdir")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        assert len(result) == 3
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file1.txt" in paths
        assert f"{base_dir}/file2.txt" in paths
        assert f"{base_dir}/subdir" in paths
        # Check is_dir flag
        for info in result:
            if info["path"] == f"{base_dir}/subdir":
                assert info["is_dir"] is True
            else:
                assert info["is_dir"] is False

    def test_ls_info_empty_directory(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing an empty directory."""
        empty_dir = "/tmp/test_sandbox_ops/empty_dir"
        sandbox.execute(f"mkdir -p {empty_dir}")

        result = sandbox.ls(empty_dir)

        assert result.entries == []

    def test_ls_info_nonexistent_directory(self, sandbox: LocalSubprocessSandbox) -> None:
        """Ls on a missing path must surface the failure on .error, not return []."""
        nonexistent_dir = "/tmp/test_sandbox_ops/does_not_exist"

        result = sandbox.ls(nonexistent_dir)

        assert result.entries is None
        assert result.error == f"Path '{nonexistent_dir}': path_not_found"

    def test_ls_info_permission_denied(self, sandbox: LocalSubprocessSandbox) -> None:
        """Ls on an unreadable directory must surface the failure on .error."""
        base_dir = "/tmp/test_sandbox_ops/ls_locked"
        sandbox.execute(f"mkdir -p {base_dir} && chmod 000 {base_dir}")
        try:
            result = sandbox.ls(base_dir)
            assert result.entries is None
            assert result.error == f"Path '{base_dir}': permission_denied"
        finally:
            sandbox.execute(f"chmod {stat.S_IRWXU:o} {base_dir}")

    def test_ls_info_hidden_files(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that ls_info includes hidden files (starting with .)."""
        base_dir = "/tmp/test_sandbox_ops/hidden_test"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/.hidden", "hidden content")
        sandbox.write(f"{base_dir}/visible.txt", "visible content")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        paths = [info["path"] for info in result]
        assert f"{base_dir}/.hidden" in paths
        assert f"{base_dir}/visible.txt" in paths

    def test_ls_info_directory_with_spaces(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing a directory that has spaces in file/dir names."""
        base_dir = "/tmp/test_sandbox_ops/ls_spaces"
        sandbox.execute(f"mkdir -p '{base_dir}'")
        sandbox.write(f"{base_dir}/file with spaces.txt", "content")
        sandbox.execute(f"mkdir -p '{base_dir}/dir with spaces'")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file with spaces.txt" in paths
        assert f"{base_dir}/dir with spaces" in paths

    def test_ls_info_unicode_filenames(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing directory with unicode filenames."""
        base_dir = "/tmp/test_sandbox_ops/ls_unicode"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/测试文件.txt", "content")
        sandbox.write(f"{base_dir}/файл.txt", "content")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        paths = [info["path"] for info in result]
        # Should contain the unicode filenames
        assert len(paths) == 2

    def test_ls_info_large_directory(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing a directory with many files."""
        base_dir = "/tmp/test_sandbox_ops/ls_large"
        # Create 50 files in a single command (much faster than loop)
        # Note: Using $(seq 0 49) instead of {0..49} for better shell compatibility
        sandbox.execute(f"mkdir -p {base_dir} && cd {base_dir} && for i in $(seq 0 49); do echo 'content' > file_$(printf '%03d' $i).txt; done")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        assert len(result) == 50
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file_000.txt" in paths
        assert f"{base_dir}/file_049.txt" in paths

    def test_ls_info_path_with_trailing_slash(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that trailing slash in path is handled correctly."""
        base_dir = "/tmp/test_sandbox_ops/ls_trailing"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "content")

        # List with trailing slash
        result = sandbox.ls(f"{base_dir}/").entries

        # Should work the same as without trailing slash
        assert result is not None
        assert len(result) >= 1 or result == []  # Implementation dependent

    def test_ls_info_special_characters_in_filenames(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test listing files with special characters in names."""
        base_dir = "/tmp/test_sandbox_ops/ls_special"
        sandbox.execute(f"mkdir -p {base_dir}")
        # Create files with various special characters (shell-safe ones)
        sandbox.write(f"{base_dir}/file(1).txt", "content")
        sandbox.write(f"{base_dir}/file[2].txt", "content")
        sandbox.write(f"{base_dir}/file-3.txt", "content")

        result = sandbox.ls(base_dir).entries

        assert result is not None
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file(1).txt" in paths
        assert f"{base_dir}/file[2].txt" in paths
        assert f"{base_dir}/file-3.txt" in paths

    def test_ls_info_path_is_sanitized(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that ls base64-encodes paths to prevent injection.

        The malicious path is treated as a literal (non-existent) path on the
        sandbox side, which must surface as a structured error rather than
        executing any injected code.
        """
        malicious_path = "'; import os; os.system('echo INJECTED'); #"
        result = sandbox.ls(malicious_path)
        assert result.entries is None
        assert result.error is not None
        assert "path_not_found" in result.error

    def test_read_path_is_sanitized(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that read does not execute injected code in the path.

        The path is base64-encoded before interpolation into the
        server-side script run via `execute()`, preventing shell
        injection.  We verify that the operation returns an error and
        that the malicious command did not run.
        """
        malicious_path = "'; import os; os.system('echo INJECTED'); #"
        result = sandbox.read(malicious_path)
        assert result.error is not None
        assert result.file_data is None

    # ==================== grep() tests ====================

    def test_grep_basic_search(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test basic grep search for a literal pattern (not regex)."""
        base_dir = "/tmp/test_sandbox_ops/grep_test"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file1.txt", "Hello world\nGoodbye world")
        sandbox.write(f"{base_dir}/file2.txt", "Hello there\nGoodbye friend")

        result = sandbox.grep("Hello", path=base_dir).matches

        assert result is not None
        assert len(result) == 2
        # Check that both files matched
        paths = [match["path"] for match in result]
        assert any("file1.txt" in p for p in paths)
        assert any("file2.txt" in p for p in paths)
        # Check line numbers
        for match in result:
            assert match["line"] == 1
            assert "Hello" in match["text"]

    def test_grep_with_glob_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep with glob pattern to filter files."""
        base_dir = "/tmp/test_sandbox_ops/grep_glob"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/test.txt", "pattern")
        sandbox.write(f"{base_dir}/test.py", "pattern")
        sandbox.write(f"{base_dir}/test.md", "pattern")

        result = sandbox.grep("pattern", path=base_dir, glob="*.py").matches

        assert result is not None
        assert len(result) == 1
        assert "test.py" in result[0]["path"]

    @pytest.mark.parametrize("glob", [None, "docs/*.txt"], ids=["grep-route", "path-glob-route"])
    def test_grep_ignore_case(self, sandbox: LocalSubprocessSandbox, glob: str | None) -> None:
        """`ignore_case` matches every capitalization on both command routes."""
        base_dir = "/tmp/test_sandbox_ops/grep_ignore_case"
        sandbox.execute(f"mkdir -p {base_dir}/docs")
        sandbox.write(f"{base_dir}/docs/terms.txt", "break costs\nBreak Costs\nBREAK COSTS\nunrelated")

        exact = sandbox.grep("Break Costs", path=base_dir, glob=glob).matches
        folded = sandbox.grep("Break Costs", path=base_dir, glob=glob, ignore_case=True).matches

        assert exact is not None
        assert [m["text"] for m in exact] == ["Break Costs"]
        assert folded is not None
        assert [m["text"] for m in folded] == ["break costs", "Break Costs", "BREAK COSTS"]

    def test_grep_no_matches(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep when no matches are found."""
        base_dir = "/tmp/test_sandbox_ops/grep_empty"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "Hello world")

        result = sandbox.grep("nonexistent", path=base_dir).matches

        assert result is not None
        assert len(result) == 0

    def test_grep_multiple_matches_per_file(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep with multiple matches in a single file."""
        base_dir = "/tmp/test_sandbox_ops/grep_multi"
        sandbox.execute(f"mkdir -p {base_dir}")
        content = "apple\nbanana\napple\norange\napple"
        sandbox.write(f"{base_dir}/fruits.txt", content)

        result = sandbox.grep("apple", path=base_dir).matches

        assert result is not None
        assert len(result) == 3
        # Check line numbers
        line_numbers = [match["line"] for match in result]
        assert line_numbers == [1, 3, 5]

    def test_grep_literal_string_matching(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep with literal string matching (not regex)."""
        base_dir = "/tmp/test_sandbox_ops/grep_literal"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/numbers.txt", "test123\ntest456\nabcdef")

        # Pattern is treated as literal string, not regex
        result = sandbox.grep("test123", path=base_dir).matches

        assert result is not None
        assert len(result) == 1
        assert "test123" in result[0]["text"]

    def test_grep_unicode_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep with unicode pattern and content."""
        base_dir = "/tmp/test_sandbox_ops/grep_unicode"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/unicode.txt", "Hello 世界\nПривет мир\n测试 pattern")

        result = sandbox.grep("世界", path=base_dir).matches

        assert result is not None
        assert len(result) == 1
        assert "世界" in result[0]["text"]

    def test_grep_case_sensitivity(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that grep is case-sensitive by default."""
        base_dir = "/tmp/test_sandbox_ops/grep_case"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/case.txt", "Hello\nhello\nHELLO")

        result = sandbox.grep("Hello", path=base_dir).matches

        assert result is not None
        # Should only match "Hello", not "hello" or "HELLO"
        assert len(result) == 1
        assert "Hello" in result[0]["text"]

    def test_grep_with_special_characters(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep with patterns containing special characters (treated as literals)."""
        base_dir = "/tmp/test_sandbox_ops/grep_special"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/special.txt", "Price: $100\nPath: /usr/bin\nPattern: [a-z]*")

        # Test with dollar sign (treated as literal)
        result = sandbox.grep("$100", path=base_dir).matches
        assert result is not None
        assert len(result) == 1
        assert "$100" in result[0]["text"]

        # Test with brackets (treated as literal)
        result = sandbox.grep("[a-z]*", path=base_dir).matches
        assert result is not None
        assert len(result) == 1
        assert "[a-z]*" in result[0]["text"]

    def test_grep_empty_directory(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep in a directory with no files."""
        base_dir = "/tmp/test_sandbox_ops/grep_empty_dir"
        sandbox.execute(f"mkdir -p {base_dir}")

        result = sandbox.grep("anything", path=base_dir).matches

        assert result is not None
        assert len(result) == 0

    def test_grep_across_nested_directories(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test grep recursively searches nested directories."""
        base_dir = "/tmp/test_sandbox_ops/grep_nested"
        sandbox.execute(f"mkdir -p {base_dir}/sub1/sub2")
        sandbox.write(f"{base_dir}/root.txt", "target here")
        sandbox.write(f"{base_dir}/sub1/level1.txt", "target here")
        sandbox.write(f"{base_dir}/sub1/sub2/level2.txt", "target here")

        result = sandbox.grep("target", path=base_dir).matches

        assert result is not None
        assert len(result) == 3
        # Should find matches in all nested levels

    def test_grep_with_globstar_include_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        base_dir = "/tmp/test_sandbox_ops/grep_globstar"
        sandbox.execute(f"mkdir -p {base_dir}/a/b")
        sandbox.write(f"{base_dir}/a/b/target.py", "needle")
        sandbox.write(f"{base_dir}/a/ignore.txt", "needle")

        result = sandbox.grep("needle", path=base_dir, glob="*.py").matches

        assert result == [{"path": f"{base_dir}/a/b/target.py", "line": 1, "text": "needle"}]

    def test_grep_with_multiline_matches(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test that grep reports correct line numbers for matches."""
        base_dir = "/tmp/test_sandbox_ops/grep_multiline"
        sandbox.execute(f"mkdir -p {base_dir}")
        content = "\n".join([f"Line {i}" for i in range(1, 101)])
        sandbox.write(f"{base_dir}/long.txt", content)

        result = sandbox.grep("Line 50", path=base_dir).matches

        assert result is not None
        assert len(result) == 1
        assert result[0]["line"] == 50

    # ==================== glob() tests ====================

    def test_glob_basic_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with basic wildcard pattern."""
        base_dir = "/tmp/test_sandbox_ops/glob_test"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file1.txt", "content")
        sandbox.write(f"{base_dir}/file2.txt", "content")
        sandbox.write(f"{base_dir}/file3.py", "content")

        result = sandbox.glob("*.txt", path=base_dir).matches

        assert result is not None
        assert len(result) == 2
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file1.txt" in paths
        assert f"{base_dir}/file2.txt" in paths
        assert not any(".py" in p for p in paths)

    def test_glob_recursive_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with recursive pattern (**)."""
        base_dir = "/tmp/test_sandbox_ops/glob_recursive"
        sandbox.execute(f"mkdir -p {base_dir}/subdir1 {base_dir}/subdir2")
        sandbox.write(f"{base_dir}/root.txt", "content")
        sandbox.write(f"{base_dir}/subdir1/nested1.txt", "content")
        sandbox.write(f"{base_dir}/subdir2/nested2.txt", "content")

        result = sandbox.glob("**/*.txt", path=base_dir).matches

        assert result is not None
        assert len(result) >= 2  # At least the nested files
        paths = [info["path"] for info in result]
        assert any("nested1.txt" in p for p in paths)
        assert any("nested2.txt" in p for p in paths)

    def test_glob_no_matches(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob when no files match the pattern."""
        base_dir = "/tmp/test_sandbox_ops/glob_empty"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "content")

        result = sandbox.glob("*.py", path=base_dir).matches

        assert result == []

    def test_glob_with_directories(self, sandbox: LocalSubprocessSandbox) -> None:
        """Glob filters out directories and only returns regular files."""
        base_dir = "/tmp/test_sandbox_ops/glob_dirs"
        sandbox.execute(f"mkdir -p {base_dir}/dir1 {base_dir}/dir2")
        sandbox.write(f"{base_dir}/file.txt", "content")

        result = sandbox.glob("*", path=base_dir).matches

        assert result is not None
        assert len(result) == 1
        # All results must be regular files
        file_count = sum(1 for info in result if not info["is_dir"])
        assert file_count == 1
        assert result[0]["path"] == f"{base_dir}/file.txt"

    def test_glob_specific_extension(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with specific file extension pattern."""
        base_dir = "/tmp/test_sandbox_ops/glob_ext"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/test.py", "content")
        sandbox.write(f"{base_dir}/test.txt", "content")
        sandbox.write(f"{base_dir}/test.md", "content")

        result = sandbox.glob("*.py", path=base_dir).matches

        assert result is not None
        assert len(result) == 1
        assert "test.py" in result[0]["path"]

    def test_glob_hidden_files_explicitly(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with pattern that explicitly matches hidden files."""
        base_dir = "/tmp/test_sandbox_ops/glob_hidden"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/.hidden1", "content")
        sandbox.write(f"{base_dir}/.hidden2", "content")
        sandbox.write(f"{base_dir}/visible.txt", "content")

        result = sandbox.glob(".*", path=base_dir).matches

        assert result is not None
        # Should only match hidden files
        paths = [info["path"] for info in result]
        assert f"{base_dir}/.hidden1" in paths or f"{base_dir}/.hidden2" in paths
        # Should not match visible.txt
        assert not any("visible" in p for p in paths)

    def test_glob_with_character_class(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with character class patterns."""
        base_dir = "/tmp/test_sandbox_ops/glob_charclass"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file1.txt", "content")
        sandbox.write(f"{base_dir}/file2.txt", "content")
        sandbox.write(f"{base_dir}/file3.txt", "content")
        sandbox.write(f"{base_dir}/fileA.txt", "content")

        result = sandbox.glob("file[1-2].txt", path=base_dir).matches

        assert result is not None
        assert len(result) == 2
        paths = [info["path"] for info in result]
        assert f"{base_dir}/file1.txt" in paths
        assert f"{base_dir}/file2.txt" in paths
        assert f"{base_dir}/file3.txt" not in paths
        assert f"{base_dir}/fileA.txt" not in paths

    def test_glob_with_question_mark(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with single character wildcard (?)."""
        base_dir = "/tmp/test_sandbox_ops/glob_question"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file1.txt", "content")
        sandbox.write(f"{base_dir}/file2.txt", "content")
        sandbox.write(f"{base_dir}/file10.txt", "content")

        result = sandbox.glob("file?.txt", path=base_dir).matches

        assert result is not None
        # Should match file1.txt and file2.txt, but not file10.txt
        assert len(result) == 2
        paths = [info["path"] for info in result]
        assert "file10.txt" not in paths

    def test_glob_multiple_extensions(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob matching multiple extensions."""
        base_dir = "/tmp/test_sandbox_ops/glob_multi_ext"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "content")
        sandbox.write(f"{base_dir}/file.py", "content")
        sandbox.write(f"{base_dir}/file.md", "content")
        sandbox.write(f"{base_dir}/file.js", "content")

        # Using separate patterns (implementation may support brace expansion)
        result_txt = sandbox.glob("*.txt", path=base_dir).matches
        result_py = sandbox.glob("*.py", path=base_dir).matches

        assert result_txt is not None
        assert len(result_txt) == 1
        assert result_py is not None
        assert len(result_py) == 1

    def test_glob_deeply_nested_pattern(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with deeply nested directory structure."""
        base_dir = "/tmp/test_sandbox_ops/glob_deep"
        sandbox.execute(f"mkdir -p {base_dir}/a/b/c/d")
        sandbox.write(f"{base_dir}/a/b/c/d/deep.txt", "content")
        sandbox.write(f"{base_dir}/a/b/other.txt", "content")

        result = sandbox.glob("**/deep.txt", path=base_dir).matches

        assert result is not None
        assert len(result) >= 1
        # Should find the deeply nested file

    def test_glob_with_no_path_argument(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test glob with default path behavior."""
        base_dir = "/tmp/test_sandbox_ops/glob_default"
        sandbox.execute(f"mkdir -p {base_dir}")
        sandbox.write(f"{base_dir}/file.txt", "content")

        # Call with explicit path to match expected signature
        result = sandbox.glob("*.txt", path=base_dir)

        # Should work with explicit path
        assert result.matches is not None

    def test_glob_path_not_found(self, sandbox: LocalSubprocessSandbox) -> None:
        """Glob on a missing search path must surface path_not_found, not crash."""
        missing = "/tmp/test_sandbox_ops/glob_missing_root"

        result = sandbox.glob("*.py", path=missing)

        assert result.matches is None
        assert result.error is not None
        assert "path_not_found" in result.error

    def test_glob_permission_denied(self, sandbox: LocalSubprocessSandbox) -> None:
        """Glob on an unreadable search path must surface permission_denied."""
        locked_dir = "/tmp/test_sandbox_ops/glob_locked"
        sandbox.execute(f"mkdir -p {locked_dir} && chmod 000 {locked_dir}")
        try:
            result = sandbox.glob("*.py", path=locked_dir)
            assert result.matches is None
            assert result.error is not None
            assert "permission_denied" in result.error
        finally:
            sandbox.execute(f"chmod {stat.S_IRWXU:o} {locked_dir}")

    # ==================== Integration tests ====================

    def test_write_read_edit_workflow(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test a complete workflow: write, read, edit, read again."""
        test_path = "/tmp/test_sandbox_ops/workflow.txt"

        # Write initial content
        write_result = sandbox.write(test_path, "Original content")
        assert write_result.error is None

        # Read it back
        read_result = sandbox.read(test_path)
        assert read_result.error is None
        assert "Original content" in read_result.file_data["content"]

        # Edit it
        edit_result = sandbox.edit(test_path, "Original", "Modified")
        assert edit_result.error is None

        # Read again to verify
        read_result2 = sandbox.read(test_path)
        assert read_result2.error is None
        updated_content = read_result2.file_data["content"]
        assert "Modified content" in updated_content
        assert "Original" not in updated_content

    def test_complex_directory_operations(self, sandbox: LocalSubprocessSandbox) -> None:
        """Test complex scenario with multiple operations."""
        base_dir = "/tmp/test_sandbox_ops/complex"

        # Create directory structure
        sandbox.write(f"{base_dir}/root.txt", "root file")
        sandbox.write(f"{base_dir}/subdir1/file1.txt", "file 1")
        sandbox.write(f"{base_dir}/subdir1/file2.py", "file 2")
        sandbox.write(f"{base_dir}/subdir2/file3.txt", "file 3")

        # List root directory
        ls_result = sandbox.ls(base_dir).entries
        assert ls_result is not None
        paths = [info["path"] for info in ls_result]
        assert f"{base_dir}/root.txt" in paths
        assert f"{base_dir}/subdir1" in paths
        assert f"{base_dir}/subdir2" in paths

        # Glob for txt files
        glob_result = sandbox.glob("**/*.txt", path=base_dir).matches
        assert glob_result is not None
        assert len(glob_result) == 3

        # Grep for a pattern
        grep_result = sandbox.grep("file", path=base_dir).matches
        assert grep_result is not None
        assert len(grep_result) >= 3  # At least 3 matches


# 5000 of these lines (~250 KB) clear the default eviction budget (~80 KB).
_BIG_OUTPUT_CMD = 'for i in $(seq 1 5000); do echo "line $i: padding text to make the output long enough to offload"; done'

# ~120 KB over only 3 lines: clears the eviction budget, but has fewer lines than
# the wrapper's head+tail budget, so there is no middle to drop. The wrapper falls
# back to a leading byte excerpt (the meta field is a negative surplus, -7) and
# closes it with the in-band clip notice instead of a truncation marker.
_FEW_LONG_LINES_CMD = "for i in 1 2 3; do printf 'line %s: ' \"$i\"; head -c 40000 /dev/zero | tr '\\0' x; echo; done"

# 20 lines of 3 KB each: more lines than the head+tail budget, so this takes the
# head/tail branch -- but `head -c 2000`/`tail -c 2000` bite before the line caps,
# so the excerpts show fewer than 5 lines each and cut the outermost ones mid-line.
# The truncation marker counts only whole middle lines, so that extra loss has to be
# disclosed in-band.
_MANY_LONG_LINES_CMD = "for i in $(seq 1 20); do printf 'line %s: ' \"$i\"; head -c 3000 /dev/zero | tr '\\0' x; echo; done"

# 200 KB on a single line (no newlines at all). Paired with a 5 KB capture cap it
# is both capped and too few lines for the head/tail branch, so the byte excerpt
# has to report the cap rather than the output's real size.
_ONE_HUGE_LINE_CMD = 'head -c 200000 /dev/zero | tr "\\0" x'


class TestExecuteCaptureOffload:
    """End-to-end capture-at-source offload via the execute tool on a real shell.

    Drives the `execute` and `read_file` tools through a `CompositeBackend` whose
    default is a `LocalSubprocessSandbox` and whose `artifacts_root` lives under
    the translated virtual root, so the wrapper's capture file lands in the test
    directory rather than the host filesystem root.
    """

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[LocalSubprocessSandbox]:
        return LocalSubprocessSandbox()

    @pytest.fixture(autouse=True)
    def setup_test_dir(self, sandbox: LocalSubprocessSandbox, tmp_path: Path) -> None:
        sandbox.set_real_root(str(tmp_path / "sandbox_ops"))
        sandbox.execute("rm -rf /tmp/test_sandbox_ops && mkdir -p /tmp/test_sandbox_ops")

    @pytest.fixture
    def tools(self, sandbox: LocalSubprocessSandbox) -> tuple:
        backend = CompositeBackend(default=sandbox, routes={}, artifacts_root=VIRTUAL_SANDBOX_ROOT)
        middleware = FilesystemMiddleware(backend=backend)
        execute_tool = next(t for t in middleware.tools if t.name == "execute")
        read_tool = next(t for t in middleware.tools if t.name == "read_file")
        return execute_tool, read_tool

    @staticmethod
    def _runtime(tool_call_id: str) -> ToolRuntime:
        return ToolRuntime(
            state={},
            context=None,
            tool_call_id=tool_call_id,
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

    @pytest.fixture(params=["sync", "async"])
    def invoke(self, request: pytest.FixtureRequest) -> Callable[[BaseTool, dict], Awaitable[ToolMessage]]:
        """Drive a tool through either `invoke` or `ainvoke`.

        The execute tool forks on sync/async well before the backend does:
        `sync_execute` calls `execute_with_offload` while `async_execute` calls
        `aexecute_with_offload`, so each branch builds its own `ToolMessage` and
        neither covers the other. Running every case both ways closes that gap
        for free -- `BaseSandbox.aexecute` delegates to `execute` in a thread,
        so the async path needs no extra backend support.
        """
        if request.param == "async":
            return lambda tool, payload: tool.ainvoke(payload)

        async def invoke_sync(tool: BaseTool, payload: dict) -> ToolMessage:
            return tool.invoke(payload)

        return invoke_sync

    @staticmethod
    def _capture_path(tool_call_id: str) -> str:
        return f"{VIRTUAL_SANDBOX_ROOT}/large_tool_results/{tool_call_id}"

    async def test_large_output_truncates_visible_tool_call_id(self, tools: tuple, invoke: Callable) -> None:
        execute_tool, _ = tools
        tool_call_id = "c_" + "thought_signature" * 100
        result = await invoke(execute_tool, {"command": _BIG_OUTPUT_CMD, "runtime": self._runtime(tool_call_id)})

        assert result.tool_call_id == tool_call_id
        assert f"{tool_call_id[:32]}..." in result.content
        assert tool_call_id not in result.content
        assert "large_tool_results/call-" in result.content

    async def test_small_output_returned_inline_and_leaves_no_file(self, tools: tuple, sandbox: LocalSubprocessSandbox, invoke: Callable) -> None:
        execute_tool, _ = tools
        result = await invoke(execute_tool, {"command": "echo hello", "runtime": self._runtime("c_small")})

        assert "hello" in result.content
        assert "exit code 0" in result.content
        # Small results are not offloaded -- no pointer, and the capture file is removed.
        assert "large_tool_results" not in result.content
        assert "lc_evicted_to" not in result.additional_kwargs
        listing = sandbox.execute(f"ls {VIRTUAL_SANDBOX_ROOT}/large_tool_results/ 2>/dev/null | wc -l")
        assert listing.output.strip() == "0"

    async def test_large_output_offloads_and_full_content_roundtrips(self, tools: tuple, invoke: Callable) -> None:
        execute_tool, read_tool = tools
        rt = self._runtime("c_large")
        result = await invoke(execute_tool, {"command": _BIG_OUTPUT_CMD, "runtime": rt})

        capture_path = self._capture_path("c_large")
        # Preview + pointer, not the full output inline.
        assert capture_path in result.content
        assert result.additional_kwargs["lc_evicted_to"] == capture_path
        assert "read_file" in result.content
        assert "line 1:" in result.content  # head shown
        assert "line 5000:" in result.content  # tail shown
        assert "lines truncated" in result.content
        # A middle line is absent from the preview...
        assert "line 2500:" not in result.content
        # ...and the note explains the marker standing in for it. Asserted on the
        # note's own wording rather than "lines truncated", which the note quotes
        # and so matches whether or not a marker was inserted.
        assert "lines of the form" in result.content

        # ...but recoverable in full via read_file on the offload path: a middle
        # slice the preview never showed is present on disk.
        read = read_tool.invoke({"file_path": capture_path, "offset": 2499, "limit": 3, "runtime": rt})
        assert "line 2500:" in read.content

    def test_offloaded_preview_reports_truncation_marker(self, sandbox: LocalSubprocessSandbox) -> None:
        offload = sandbox.execute_with_offload(_BIG_OUTPUT_CMD, self._capture_path("c_omit"), max_inline_bytes=100)

        assert offload.offloaded is True
        assert offload.preview_has_truncation_marker is True
        assert "lines truncated] ..." in offload.response.output

    def test_offloaded_byte_excerpt_reports_no_marker_but_says_it_clipped(self, tools: tuple, sandbox: LocalSubprocessSandbox) -> None:
        """Few-but-huge lines: no marker to explain, yet the end is still dropped."""
        offload = sandbox.execute_with_offload(_FEW_LONG_LINES_CMD, self._capture_path("c_few"), max_inline_bytes=100)

        assert offload.offloaded is True
        assert offload.preview_has_truncation_marker is False
        # No marker is claimed because none was inserted...
        assert "lines truncated" not in offload.response.output
        # ...but the excerpt drops the end of the output, so it says so in-band.
        assert "output clipped here" in offload.response.output
        assert "full output at the path above" in offload.response.output

        # The tool message therefore drops the truncation-marker explanation while
        # the body still discloses the clip.
        execute_tool, _ = tools
        result = execute_tool.invoke({"command": _FEW_LONG_LINES_CMD, "runtime": self._runtime("c_few_tool")})
        assert "Here is a preview of the result:" in result.content
        assert "lines of the form" not in result.content
        assert "output clipped here" in result.content

    def test_capped_byte_excerpt_does_not_claim_the_path_holds_the_full_output(self, sandbox: LocalSubprocessSandbox) -> None:
        """When capture hits its cap, neither the byte count nor the path is the whole story.

        The wrapper only ever sees the capped file, so its byte count is the cap
        rather than the command's real output size, and the saved file is itself
        incomplete. The notice must not contradict the `truncated` status line the
        caller renders next to it.
        """
        offload = sandbox.execute_with_offload(
            _ONE_HUGE_LINE_CMD,
            self._capture_path("c_capped"),
            max_inline_bytes=100,
            max_capture_bytes=5000,
        )

        assert offload.offloaded is True
        assert offload.response.truncated is True
        assert offload.preview_has_truncation_marker is False

        notice = offload.response.output.splitlines()[-1]
        assert "capture stopped at its 5000-byte limit" in notice
        # The real output was 200000 bytes, so the cap must not be sold as the total...
        assert "5000 bytes total" not in notice
        # ...and the saved file is incomplete, so it must not be sold as the full output.
        assert "full output at the path above" not in notice
        assert "incomplete" in notice

    def test_uncapped_byte_excerpt_reports_the_true_total_and_full_recovery(self, sandbox: LocalSubprocessSandbox) -> None:
        """Below the cap, the captured file really is the whole output."""
        offload = sandbox.execute_with_offload(_FEW_LONG_LINES_CMD, self._capture_path("c_uncapped"), max_inline_bytes=100)

        assert offload.response.truncated is False
        notice = offload.response.output.splitlines()[-1]
        assert "bytes total, full output at the path above" in notice
        assert "capture stopped at its" not in notice

    def test_capped_head_tail_preview_has_no_clip_notice(self, sandbox: LocalSubprocessSandbox) -> None:
        """The clip notice belongs to the byte-excerpt branch only, capped or not."""
        offload = sandbox.execute_with_offload(
            _BIG_OUTPUT_CMD,
            self._capture_path("c_capped_marker"),
            max_inline_bytes=100,
            max_capture_bytes=5000,
        )

        assert offload.response.truncated is True
        assert offload.preview_has_truncation_marker is True
        assert "output clipped here" not in offload.response.output

    def test_offloaded_preview_shorter_than_excerpt_budget_omits_clip_notice(self, sandbox: LocalSubprocessSandbox) -> None:
        """Output above the inline budget but below the excerpt budget loses nothing."""
        cmd = 'printf "a\\nb\\nc\\n"; head -c 300 /dev/zero | tr "\\0" x; echo'
        offload = sandbox.execute_with_offload(cmd, self._capture_path("c_fits"), max_inline_bytes=100)

        assert offload.offloaded is True
        assert offload.preview_has_truncation_marker is False
        # Nothing was dropped, so neither notice appears.
        assert "lines truncated" not in offload.response.output
        assert "output clipped here" not in offload.response.output

    def test_head_tail_excerpts_disclose_their_byte_caps(self, sandbox: LocalSubprocessSandbox) -> None:
        """Long lines make the head/tail excerpts lose content the marker never counts.

        `head -c`/`tail -c` run before the line caps, so the outermost shown lines are
        cut mid-line and fewer lines appear than the budget. The marker only accounts
        for whole middle lines, so the preview must say the rest out loud.
        """
        offload = sandbox.execute_with_offload(_MANY_LONG_LINES_CMD, self._capture_path("c_ht_clip"), max_inline_bytes=100)

        assert offload.offloaded is True
        assert offload.preview_has_truncation_marker is True
        assert "byte-capped" in offload.response.output
        # The marker keeps its own line rather than being glued onto a mid-line cut.
        marker_lines = [line for line in offload.response.output.splitlines() if line.startswith("... [") and "lines truncated" in line]
        assert len(marker_lines) == 1

    def test_head_tail_excerpts_stay_quiet_when_byte_caps_do_not_bite(self, sandbox: LocalSubprocessSandbox) -> None:
        """Short lines fit inside the byte caps, so there is no extra loss to disclose."""
        offload = sandbox.execute_with_offload(_BIG_OUTPUT_CMD, self._capture_path("c_ht_noclip"), max_inline_bytes=100)

        assert offload.preview_has_truncation_marker is True
        assert "byte-capped" not in offload.response.output

    def test_capped_byte_excerpt_notice_agrees_with_the_status_line(self, sandbox: LocalSubprocessSandbox) -> None:
        """The capped wording exists to not contradict the `truncated` status line.

        That pairing is the whole reason for the variant, so assert both halves on the
        composed message rather than only on the raw backend value.
        """
        capture_path = self._capture_path("c_capped_msg")
        offload = sandbox.execute_with_offload(_ONE_HUGE_LINE_CMD, capture_path, max_inline_bytes=100, max_capture_bytes=5000)

        middleware = FilesystemMiddleware(backend=sandbox)
        content = middleware._interpret_capture_output(offload, capture_path, "c_capped_msg")

        # The status line and the in-band notice must tell the model the same story.
        assert "the saved file is incomplete" in content
        assert "capture stopped at its 5000-byte limit" in content
        assert "full output at the path above" not in content

    async def test_nonzero_exit_code_preserved(self, tools: tuple, invoke: Callable) -> None:
        execute_tool, _ = tools
        result = await invoke(execute_tool, {"command": "echo oops; exit 3", "runtime": self._runtime("c_ec")})

        assert "oops" in result.content
        assert "exit code 3" in result.content
        assert result.artifact == {"exit_code": 3, "truncated": False}

    async def test_offloaded_result_carries_exit_code_artifact(self, tools: tuple, invoke: Callable) -> None:
        # When the output is offloaded, `_interpret_capture_output` replaces the
        # plain `[Command ... exit code N]` formatting with a `read_file` pointer,
        # so the artifact is the only structured channel for the exit code.
        execute_tool, _ = tools
        result = await invoke(execute_tool, {"command": f"{_BIG_OUTPUT_CMD}; exit 3", "runtime": self._runtime("c_off_ec")})

        assert self._capture_path("c_off_ec") in result.content  # actually offloaded
        assert result.artifact == {"exit_code": 3, "truncated": False, "output_file": self._capture_path("c_off_ec")}

    async def test_runaway_output_is_capped_and_flagged(
        self,
        tools: tuple,
        sandbox: LocalSubprocessSandbox,
        monkeypatch: pytest.MonkeyPatch,
        invoke: Callable,
    ) -> None:
        # Cap must exceed the eviction budget so a capped result still offloads
        # (rather than fitting inline). Default budget is ~80 KB.
        cap = 100_000
        monkeypatch.setattr("deepagents.backends.sandbox._EXECUTE_CAPTURE_MAX_BYTES", cap)

        execute_tool, _ = tools
        rt = self._runtime("c_cap")
        # ~250 KB of output over the cap, but the command exits 0. The cap drains
        # the excess instead of SIGPIPE-killing the producer, so the command's real
        # exit code survives -- a regression guard: closing the pipe early would
        # report this successful command as failed.
        result = await invoke(execute_tool, {"command": f"{_BIG_OUTPUT_CMD}; exit 0", "runtime": rt})

        assert "exceeded the capture size limit" in result.content
        assert "succeeded with exit code 0" in result.content
        assert result.artifact == {"exit_code": 0, "truncated": True, "output_file": self._capture_path("c_cap")}
        # The on-disk capture file is bounded at the cap regardless of total output.
        size = sandbox.execute(f"wc -c < {self._capture_path('c_cap')}").output.strip()
        assert size == str(cap)

    def test_enable_capture_offload_flag_controls_offload(self, sandbox: LocalSubprocessSandbox) -> None:
        budget = 100  # small, so _BIG_OUTPUT_CMD would offload when capture is enabled

        # Disabled -> command runs unwrapped: full output inline, not offloaded, no file.
        sandbox.enable_capture_offload = False
        off_path = self._capture_path("flag_off")
        offload = sandbox.execute_with_offload(_BIG_OUTPUT_CMD, off_path, max_inline_bytes=budget)
        assert offload.offloaded is False
        assert "line 5000:" in offload.response.output  # full output returned, not a preview
        assert "line 2500:" in offload.response.output
        assert sandbox.execute(f"test -e {off_path} && echo Y || echo N").output.strip() == "N"

        # Enabled -> offloaded to a file; only a head/tail preview is returned.
        sandbox.enable_capture_offload = True
        on_path = self._capture_path("flag_on")
        offload = sandbox.execute_with_offload(_BIG_OUTPUT_CMD, on_path, max_inline_bytes=budget)
        assert offload.offloaded is True
        assert "line 2500:" not in offload.response.output  # middle omitted -> it's a preview


class TestBinaryContentOffload:
    """End-to-end binary read offload through `create_deep_agent` on a real shell."""

    @pytest.fixture(autouse=True)
    def setup_test_dir(self, tmp_path: Path) -> None:
        self.sandbox = LocalSubprocessSandbox()
        self.sandbox.set_real_root(str(tmp_path / "sandbox_ops"))
        self.sandbox.execute("rm -rf /tmp/test_sandbox_ops && mkdir -p /tmp/test_sandbox_ops")

    def test_read_image_snapshots_blob_in_sandbox(self) -> None:
        raw = b"\x89PNG\r\n\x1a\n fake image data"
        digest = hashlib.sha256(raw).hexdigest()
        Path(self.sandbox._to_real_path(f"{VIRTUAL_SANDBOX_ROOT}/photo.png")).write_bytes(raw)
        backend = CompositeBackend(default=self.sandbox, routes={}, artifacts_root=VIRTUAL_SANDBOX_ROOT)
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "read_file", "args": {"file_path": f"{VIRTUAL_SANDBOX_ROOT}/photo.png"}, "id": "call_img", "type": "tool_call"}
                        ],
                    ),
                    AIMessage(content="Here is the image."),
                ]
            )
        )
        agent = create_deep_agent(model=model, backend=backend, middleware=[FilesystemMiddleware(backend=backend, offload_binary_content=True)])

        result = agent.invoke({"messages": [HumanMessage(content="Read the image")]})

        tool_message = next(m for m in result["messages"] if m.type == "tool")
        assert tool_message.content == [{"type": "image", "mime_type": "image/png", "extras": {"deepagents_blob": digest}}]
        listing = self.sandbox.execute(f"sha256sum {VIRTUAL_SANDBOX_ROOT}/blobs/{digest}")
        assert listing.output.split()[0] == digest
        sent = next(m for m in model.call_history[1]["messages"] if m.type == "tool")
        assert sent.content[0]["base64"] == base64.b64encode(raw).decode("ascii")
