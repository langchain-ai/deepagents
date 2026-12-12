import logging
import mimetypes
import time
import warnings
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest, ModelResponse, ToolCallRequest
from langchain.tools import ToolRuntime
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langgraph.errors import GraphInterrupt, ParentCommand
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import ValidationError

import deepagents.middleware.filesystem as filesystem_middleware
from deepagents._api.deprecation import LangChainDeprecationWarning
from deepagents.backends import CompositeBackend, StateBackend, StoreBackend
from deepagents.backends.protocol import (
    BackendProtocol,
    ExecuteResponse,
    GlobResult,
    GrepResult,
    ReadResult,
    SandboxBackendProtocol,
)
from deepagents.backends.utils import (
    TOOL_RESULT_TOKEN_LIMIT,
    TRUNCATION_GUIDANCE,
    TRUNCATION_MARKER_TEMPLATE,
    _format_source_block,
    create_file_data,
    format_content_with_line_numbers,
    sanitize_tool_call_id,
    slice_read_response,
    truncate_if_too_long,
    update_file_data,
)
from deepagents.middleware._message_eviction import (
    PREVIEW_LINE_CHAR_LIMIT,
    _build_evicted_content,
    _create_content_preview,
    _extract_text_from_message,
    _preview_note,
    _render_too_large_tool_msg,
)
from deepagents.middleware.filesystem import (
    EMPTY_CONTENT_WARNING,
    GLOB_TRUNCATION_NOTE,
    GREP_TRUNCATION_NOTE,
    NO_LINES_REQUESTED_WARNING,
    FileData,
    FilesystemMiddleware,
    FilesystemPermission,
    FilesystemState,
    GrepSchema,
    _build_truncated_human_message,
    _format_glob_tool_result,
    supports_execution,
)
from deepagents.middleware.patch_tool_calls import PatchToolCallsMiddleware
from deepagents.middleware.subagents import GENERAL_PURPOSE_SUBAGENT, SubAgentMiddleware


def _make_backend(files=None):
    """Create a StoreBackend backed by InMemoryStore, optionally pre-populated with files."""
    mem_store = InMemoryStore()
    if files:
        for path, fdata in files.items():
            mem_store.put(
                ("filesystem",),
                path,
                {
                    "content": fdata["content"],
                    "encoding": fdata.get("encoding", "utf-8"),
                    "created_at": fdata.get("created_at", ""),
                    "modified_at": fdata.get("modified_at", ""),
                },
            )
    backend = StoreBackend(store=mem_store, namespace=lambda _rt: ("filesystem",))
    return backend, mem_store


def _runtime(tool_call_id=""):
    return ToolRuntime(state={}, context=None, tool_call_id=tool_call_id, store=None, stream_writer=lambda _: None, config={})


class _SandboxBackend(SandboxBackendProtocol, StateBackend):
    """State backend with shell execution enabled for tool-description tests."""

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        return ExecuteResponse(output="", exit_code=0)


class TestAddMiddleware:
    def test_filesystem_middleware(self):
        middleware = [FilesystemMiddleware()]
        agent = create_agent(model="claude-sonnet-4-6", middleware=middleware)
        assert "files" in agent.stream_channels
        agent_tools = agent.nodes["tools"].bound._tools_by_name.keys()
        assert "ls" in agent_tools
        assert "read_file" in agent_tools
        assert "write_file" in agent_tools
        assert "edit_file" in agent_tools
        assert "glob" in agent_tools
        assert "grep" in agent_tools

    def test_subagent_middleware(self):
        middleware = [
            SubAgentMiddleware(
                backend=StateBackend(),
                subagents=[{**GENERAL_PURPOSE_SUBAGENT, "model": "claude-sonnet-4-6", "tools": []}],
            )
        ]
        agent = create_agent(model="claude-sonnet-4-6", middleware=middleware)
        assert "task" in agent.nodes["tools"].bound._tools_by_name

    def test_multiple_middleware(self):
        middleware = [
            FilesystemMiddleware(),
            SubAgentMiddleware(
                backend=StateBackend(),
                subagents=[{**GENERAL_PURPOSE_SUBAGENT, "model": "claude-sonnet-4-6", "tools": []}],
            ),
        ]
        agent = create_agent(model="claude-sonnet-4-6", middleware=middleware)
        assert "files" in agent.stream_channels
        agent_tools = agent.nodes["tools"].bound._tools_by_name.keys()
        assert "ls" in agent_tools
        assert "read_file" in agent_tools
        assert "write_file" in agent_tools
        assert "edit_file" in agent_tools
        assert "glob" in agent_tools
        assert "grep" in agent_tools
        assert "task" in agent_tools


class TestFilesystemMiddleware:
    def test_init_default(self):
        middleware = FilesystemMiddleware()
        assert isinstance(middleware.backend, StateBackend)
        assert middleware._custom_system_prompt is None
        assert len(middleware.tools) == 8  # All tools including execute and delete

    def test_init_with_composite_backend(self):
        backend = CompositeBackend(default=StateBackend(), routes={"/memories/": StoreBackend(namespace=lambda _rt: ("filesystem",))})
        middleware = FilesystemMiddleware(backend=backend)
        assert isinstance(middleware.backend, CompositeBackend)
        assert middleware._custom_system_prompt is None
        assert len(middleware.tools) == 8  # All tools including execute and delete

    def test_init_custom_system_prompt_default(self):
        middleware = FilesystemMiddleware(system_prompt="Custom system prompt")
        assert isinstance(middleware.backend, StateBackend)
        assert middleware._custom_system_prompt == "Custom system prompt"
        assert len(middleware.tools) == 8  # All tools including execute and delete

    def test_init_custom_system_prompt_with_composite(self):
        backend = CompositeBackend(default=StateBackend(), routes={"/memories/": StoreBackend(namespace=lambda _rt: ("filesystem",))})
        middleware = FilesystemMiddleware(backend=backend, system_prompt="Custom system prompt")
        assert isinstance(middleware.backend, CompositeBackend)
        assert middleware._custom_system_prompt == "Custom system prompt"
        assert len(middleware.tools) == 8  # All tools including execute and delete

    def test_init_custom_tool_descriptions_default(self):
        middleware = FilesystemMiddleware(custom_tool_descriptions={"ls": "Custom ls tool description"})
        assert isinstance(middleware.backend, StateBackend)
        assert middleware._custom_system_prompt is None
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        assert ls_tool.description == "Custom ls tool description"

    def test_init_custom_tool_descriptions_with_composite(self):
        backend = CompositeBackend(default=StateBackend(), routes={"/memories/": StoreBackend(namespace=lambda _rt: ("filesystem",))})
        middleware = FilesystemMiddleware(backend=backend, custom_tool_descriptions={"ls": "Custom ls tool description"})
        assert isinstance(middleware.backend, CompositeBackend)
        assert middleware._custom_system_prompt is None
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        assert ls_tool.description == "Custom ls tool description"

    def test_ls_shortterm(self):
        files = {
            "/test.txt": FileData(
                content="Hello world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/test2.txt": FileData(
                content="Goodbye world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        result = ls_tool.invoke({"runtime": _runtime(), "path": "/"})
        assert result.content == str(["/test.txt", "/test2.txt"])

    def test_ls_shortterm_no_files(self):
        backend, _ = _make_backend({})
        middleware = FilesystemMiddleware(backend=backend)
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        result = ls_tool.invoke({"runtime": _runtime(), "path": "/"})
        assert result.content == "No files found"

    def test_ls_shortterm_with_path(self):
        files = {
            "/test.txt": FileData(
                content="Hello world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/pokemon/test2.txt": FileData(
                content="Goodbye world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/pokemon/charmander.txt": FileData(
                content="Ember",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/pokemon/water/squirtle.txt": FileData(
                content="Water",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        result_raw = ls_tool.invoke(
            {
                "path": "/pokemon/",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        # ls should only return files directly in /pokemon/, not in subdirectories
        assert "/pokemon/test2.txt" in result
        assert "/pokemon/charmander.txt" in result
        assert "/pokemon/water/squirtle.txt" not in result  # In subdirectory, should NOT be listed
        # ls should also list subdirectories with trailing /
        assert "/pokemon/water/" in result

    def test_ls_shortterm_lists_directories(self):
        """Test that ls lists directories with trailing / for traversal."""
        files = {
            "/test.txt": FileData(
                content="Hello world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/pokemon/charmander.txt": FileData(
                content="Ember",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/pokemon/water/squirtle.txt": FileData(
                content="Water",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/docs/readme.md": FileData(
                content="Documentation",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        ls_tool = next(tool for tool in middleware.tools if tool.name == "ls")
        result_raw = ls_tool.invoke(
            {
                "path": "/",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        # ls should list both files and directories at root level
        assert "/test.txt" in result
        assert "/pokemon/" in result
        assert "/docs/" in result
        # But NOT subdirectory files
        assert "/pokemon/charmander.txt" not in result
        assert "/pokemon/water/squirtle.txt" not in result

    def test_glob_search_shortterm_simple_pattern(self):
        files = {
            "/test.txt": FileData(
                content="Hello world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/test.py": FileData(
                content="print('hello')",
                modified_at="2021-01-02",
                created_at="2021-01-01",
            ),
            "/pokemon/charmander.py": FileData(
                content="Ember",
                modified_at="2021-01-03",
                created_at="2021-01-01",
            ),
            "/pokemon/squirtle.txt": FileData(
                content="Water",
                modified_at="2021-01-04",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result_raw = glob_search_tool.invoke(
            {
                "pattern": "*.py",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        # Bare `*.py` matches the basename at any depth under the search root.
        assert "/test.py" in result
        assert "/pokemon/charmander.py" in result
        assert "/test.txt" not in result
        assert "/pokemon/squirtle.txt" not in result

    def test_glob_search_shortterm_wildcard_pattern(self):
        files = {
            "/src/main.py": FileData(
                content="main code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/src/utils/helper.py": FileData(
                content="helper code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/tests/test_main.py": FileData(
                content="test code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result_raw = glob_search_tool.invoke(
            {
                "pattern": "**/*.py",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        assert "/src/main.py" in result
        assert "/src/utils/helper.py" in result
        assert "/tests/test_main.py" in result

    def test_glob_search_shortterm_with_path(self):
        files = {
            "/src/main.py": FileData(
                content="main code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/src/utils/helper.py": FileData(
                content="helper code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/tests/test_main.py": FileData(
                content="test code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result_raw = glob_search_tool.invoke(
            {
                "pattern": "*.py",
                "path": "/src",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        # Path scopes the tree; bare patterns still match nested basenames under it.
        assert "/src/main.py" in result
        assert "/src/utils/helper.py" in result
        assert "/tests/test_main.py" not in result

    def test_glob_search_shortterm_brace_expansion(self):
        files = {
            "/test.py": FileData(
                content="code",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/test.pyi": FileData(
                content="stubs",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/test.txt": FileData(
                content="text",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result_raw = glob_search_tool.invoke(
            {
                "pattern": "*.{py,pyi}",
                "runtime": _runtime(),
            }
        )
        result = result_raw.content
        assert "/test.py" in result
        assert "/test.pyi" in result
        assert "/test.txt" not in result

    def test_glob_search_shortterm_no_matches(self):
        files = {
            "/test.txt": FileData(
                content="Hello world",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result = glob_search_tool.invoke(
            {
                "pattern": "*.py",
                "runtime": _runtime(),
            }
        )
        assert result.content == "No files found"

    def test_glob_timeout_returns_error_message(self):
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        def slow_glob(*_args: object, **_kwargs: object) -> list[dict[str, str]]:
            time.sleep(2)
            return []

        with (
            patch.object(filesystem_middleware, "GLOB_TIMEOUT", 0.5),
            patch.object(backend, "glob", side_effect=slow_glob),
        ):
            start = time.monotonic()
            result = glob_search_tool.invoke(
                {
                    "pattern": "**/*",
                    "runtime": _runtime(),
                }
            )
            elapsed = time.monotonic() - start

        assert result.content == "Error: glob timed out after 0.5s. Try a more specific pattern or a narrower path."
        # The tool must return as soon as the timeout fires, not block until
        # the runaway glob (2s) finishes in its worker thread.
        assert elapsed < 1.5, f"glob tool blocked for {elapsed:.2f}s past its 0.5s timeout"

    def test_glob_timeout_does_not_stall_subsequent_calls(self):
        """A timed-out glob still running in a worker must not block the next glob."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        call_count = 0

        def stuck_then_fast_glob(*args: object, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                time.sleep(2)
            return backend.__class__.glob(backend, *args, **kwargs)

        with (
            patch.object(filesystem_middleware, "GLOB_TIMEOUT", 0.5),
            patch.object(backend, "glob", side_effect=stuck_then_fast_glob),
        ):
            first_start = time.monotonic()
            first = glob_search_tool.invoke({"pattern": "**/*", "runtime": _runtime()})
            first_elapsed = time.monotonic() - first_start
            start = time.monotonic()
            second = glob_search_tool.invoke({"pattern": "*.py", "runtime": _runtime()})
            elapsed = time.monotonic() - start

        assert "timed out" in first.content
        # The first (timing-out) call must itself return at the 0.5s timeout
        # rather than block until its 2s worker finishes - an independent guard
        # against the original `with`-block regression, where the timeout did
        # not bound wall-clock latency.
        assert first_elapsed < 1.5, f"first glob blocked for {first_elapsed:.2f}s past its 0.5s timeout"
        assert second.status == "success"
        assert elapsed < 1.0, f"second glob waited {elapsed:.2f}s behind a stuck one"

    def test_glob_surfaces_backend_exception_as_error(self):
        """A non-timeout exception from the backend glob is returned as a tool error, not propagated."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        def boom(*_args: object, **_kwargs: object) -> object:
            msg = "path traversal not allowed"
            raise ValueError(msg)

        with (
            patch.object(backend, "glob", side_effect=boom),
        ):
            result = glob_search_tool.invoke({"pattern": "**/*", "runtime": _runtime()})

        assert result.status == "error"
        assert result.content == "Error: glob failed: path traversal not allowed"

    @pytest.mark.parametrize("error", [GraphInterrupt(), ParentCommand(Command())], ids=["interrupt", "parent_command"])
    def test_glob_propagates_graph_control_flow(self, error: Exception) -> None:
        """An interrupt or parent command raised in the backend glob propagates instead of becoming a tool error."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        with patch.object(backend, "glob", side_effect=error), pytest.raises(type(error)):
            glob_search_tool.invoke({"pattern": "**/*", "runtime": _runtime()})

    def test_glob_backend_timeouterror_not_misreported_as_glob_timeout(self):
        """A `TimeoutError` raised inside the backend must not be reported as a glob-pattern timeout.

        `concurrent.futures.TimeoutError is TimeoutError` on Python 3.11+, so a
        single `except concurrent.futures.TimeoutError` around the future's wait
        would also swallow a backend-raised builtin `TimeoutError` and misreport
        it as the glob pattern timing out.
        """
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        def raise_timeout(*_args: object, **_kwargs: object) -> object:
            msg = "backend RPC timed out"
            raise TimeoutError(msg)

        with (
            patch.object(backend, "glob", side_effect=raise_timeout),
        ):
            result = glob_search_tool.invoke({"pattern": "**/*", "runtime": _runtime()})

        assert result.status == "error"
        assert "timed out after" not in result.content
        assert result.content == "Error: glob failed: backend RPC timed out"

    def test_glob_search_truncates_large_results(self):
        """Test that glob results are truncated when they exceed token limit."""
        # Create a large number of files that will exceed TOOL_RESULT_TOKEN_LIMIT
        # TOOL_RESULT_TOKEN_LIMIT = 20000, * 4 chars/token = 80000 chars
        # Create files with long paths to exceed this limit
        files = {}
        # Create 2000 files with 50-char paths = 100,000 chars total (exceeds 80k limit)
        for i in range(2000):
            path = f"/very_long_file_name_to_increase_size_{i:04d}.txt"
            files[path] = FileData(
                content="content",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            )

        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")
        result_raw = glob_search_tool.invoke(
            {
                "pattern": "*.txt",
                "runtime": _runtime(),
            }
        )

        # Result should be truncated
        result = result_raw.content
        assert isinstance(result, str)
        assert len(result.split(", ")) < 2000  # Should be truncated to fewer files
        # Last element should be the truncation message
        # Need to do the :-2 to account for the wrapping list characters
        assert result[:-2].endswith(TRUNCATION_GUIDANCE)

    def test_grep_search_shortterm_files_with_matches(self):
        files = {
            "/test.py": FileData(
                content="import os\nimport sys\nprint('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/main.py": FileData(
                content="def main():\n    pass",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/helper.txt": FileData(
                content="import json",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "runtime": _runtime(),
            }
        )
        assert "/test.py" in result.content
        assert "/helper.txt" in result.content
        assert "/main.py" not in result.content

    def test_grep_partial_error_preserves_matches(self):
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        result_with_partial_matches = GrepResult(
            error="Grep timed out after 30s with 1 matching file(s)",
            matches=[{"path": "/test.py", "line": 1, "text": "import os"}],
        )
        with (
            patch.object(backend, "grep", return_value=result_with_partial_matches),
        ):
            result = grep_search_tool.invoke(
                {
                    "pattern": "import",
                    "output_mode": "content",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "error"
        assert "Grep timed out after 30s" in result.content
        assert "Partial matches:" in result.content
        assert "/test.py" in result.content
        assert "1: import os" in result.content

    def test_grep_partial_error_truncates_combined_output(self):
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        error = "Grep failed on unreadable file\n" + ("x" * (TOOL_RESULT_TOKEN_LIMIT * 4 + 1000))
        result_with_partial_matches = GrepResult(
            error=error,
            matches=[{"path": "/test.py", "line": 1, "text": "import os"}],
        )
        with (
            patch.object(backend, "grep", return_value=result_with_partial_matches),
        ):
            result = grep_search_tool.invoke(
                {
                    "pattern": "import",
                    "output_mode": "content",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "error"
        assert len(result.content) < len(error)
        assert TRUNCATION_GUIDANCE in result.content
        # The error is truncated separately so partial matches survive.
        assert "Partial matches:" in result.content
        assert "/test.py" in result.content
        assert "1: import os" in result.content

    def test_grep_truncated_renders_as_success_with_note(self):
        """A truncated grep is a success with valid partial matches plus a narrow-your-search note."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        truncated_result = GrepResult(
            matches=[{"path": "/test.py", "line": 1, "text": "import os"}],
            truncated=True,
        )
        with (
            patch.object(backend, "grep", return_value=truncated_result),
        ):
            result = grep_search_tool.invoke(
                {
                    "pattern": "import",
                    "output_mode": "content",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "success"
        assert "1: import os" in result.content
        assert GREP_TRUNCATION_NOTE in result.content

    def test_grep_truncated_regex_pattern_no_matches_keeps_note(self):
        """A regex-looking miss still reports that the backend search was incomplete."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        truncated_result = GrepResult(matches=[], truncated=True)
        with (
            patch.object(backend, "grep", return_value=truncated_result),
        ):
            result = grep_search_tool.invoke(
                {
                    "pattern": "def hello|def world",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "success"
        assert result.content.startswith("No matches found")
        assert GREP_TRUNCATION_NOTE in result.content
        assert "literal text, not regex" not in result.content

    def test_glob_truncated_renders_as_success_with_note(self):
        """A truncated glob returns its partial paths as a success plus the narrow-your-search note."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        truncated_result = GlobResult(
            matches=[{"path": "/test.py", "is_dir": False}],
            truncated=True,
        )
        with (
            patch.object(backend, "glob", return_value=truncated_result),
        ):
            result = glob_search_tool.invoke(
                {
                    "pattern": "*.py",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "success"
        assert "/test.py" in result.content
        assert GLOB_TRUNCATION_NOTE in result.content

    def test_grep_not_truncated_omits_note(self):
        """A complete grep must not carry the truncation note."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        complete_result = GrepResult(matches=[{"path": "/test.py", "line": 1, "text": "import os"}], truncated=False)
        with (
            patch.object(backend, "grep", return_value=complete_result),
        ):
            result = grep_search_tool.invoke({"pattern": "import", "output_mode": "content", "runtime": _runtime()})

        assert result.status == "success"
        assert GREP_TRUNCATION_NOTE not in result.content

    def test_grep_forwards_default_max_count_to_backend(self):
        """The grep tool forwards the middleware's `grep_max_count` default to the backend."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, grep_max_count=250)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        captured: dict[str, object] = {}

        def _grep(_pattern, path=None, glob=None, *, max_count=None):  # noqa: ARG001
            captured["max_count"] = max_count
            return GrepResult(matches=[])

        with (
            patch.object(backend, "grep", side_effect=_grep),
        ):
            grep_search_tool.invoke({"pattern": "import", "runtime": _runtime()})

        assert captured["max_count"] == 250

    def test_grep_per_call_max_count_overrides_default(self):
        """A per-call `max_count` argument overrides the configured default."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, grep_max_count=1000)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        captured: dict[str, object] = {}

        def _grep(_pattern, path=None, glob=None, *, max_count=None):  # noqa: ARG001
            captured["max_count"] = max_count
            return GrepResult(matches=[])

        with (
            patch.object(backend, "grep", side_effect=_grep),
        ):
            grep_search_tool.invoke({"pattern": "import", "max_count": 5, "runtime": _runtime()})

        assert captured["max_count"] == 5

    def test_grep_max_count_none_disables_default_cap(self):
        """`grep_max_count=None` forwards no cap to the backend when no per-call value is given."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, grep_max_count=None)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        captured: dict[str, object] = {"max_count": "unset"}

        def _grep(_pattern, path=None, glob=None, *, max_count=None):  # noqa: ARG001
            captured["max_count"] = max_count
            return GrepResult(matches=[])

        with (
            patch.object(backend, "grep", side_effect=_grep),
        ):
            grep_search_tool.invoke({"pattern": "import", "runtime": _runtime()})

        assert captured["max_count"] is None

    def test_grep_caps_legacy_backend_without_forwarding_max_count(self):
        """The default cap remains compatible with a backend using the previous `grep` signature."""

        class LegacyBackend(StateBackend):
            def grep(self, pattern, path=None, glob=None):  # type: ignore[override]
                return GrepResult(
                    matches=[
                        {"path": "/one.py", "line": 1, "text": "needle"},
                        {"path": "/two.py", "line": 1, "text": "needle"},
                        {"path": "/three.py", "line": 1, "text": "needle"},
                    ]
                )

        middleware = FilesystemMiddleware(backend=LegacyBackend(), grep_max_count=2)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        result = grep_search_tool.invoke({"pattern": "needle", "output_mode": "content", "runtime": _runtime()})

        assert result.status == "success"
        assert "/one.py" in result.content
        assert "/two.py" in result.content
        assert "/three.py" not in result.content
        assert GREP_TRUNCATION_NOTE in result.content

    async def test_async_grep_caps_legacy_backend_without_forwarding_max_count(self):
        """The inherited async wrapper also supports the previous `grep` signature."""

        class LegacyBackend(StateBackend):
            def grep(self, pattern, path=None, glob=None):  # type: ignore[override]
                return GrepResult(
                    matches=[
                        {"path": "/one.py", "line": 1, "text": "needle"},
                        {"path": "/two.py", "line": 1, "text": "needle"},
                    ]
                )

        middleware = FilesystemMiddleware(backend=LegacyBackend(), grep_max_count=1)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        result = await grep_search_tool.ainvoke({"pattern": "needle", "output_mode": "content", "runtime": _runtime()})

        assert result.status == "success"
        assert "/one.py" in result.content
        assert "/two.py" not in result.content
        assert GREP_TRUNCATION_NOTE in result.content

    def test_grep_tool_ignore_case_matches_any_capitalization(self):
        """The model can request a case-insensitive search through the tool."""
        content = "break costs\nBreak Costs\nBREAK COSTS"
        backend, _ = _make_backend({"/terms.txt": FileData(content=content, modified_at="", created_at="")})
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        args = {"pattern": "Break Costs", "output_mode": "content", "runtime": _runtime()}

        exact = grep_search_tool.invoke(args)
        folded = grep_search_tool.invoke({**args, "ignore_case": True})

        assert "BREAK COSTS" not in exact.content
        assert "break costs" in folded.content
        assert "Break Costs" in folded.content
        assert "BREAK COSTS" in folded.content

    def test_grep_tool_ignore_case_clips_long_line_around_match(self):
        """A long line is clipped around the differently-cased match, not its head."""
        line = "x" * 5000 + "BREAK COSTS" + "y" * 5000
        backend, _ = _make_backend({"/result.txt": FileData(content=line, modified_at="", created_at="")})
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        result = grep_search_tool.invoke({"pattern": "break costs", "output_mode": "content", "ignore_case": True, "runtime": _runtime()})

        assert "BREAK COSTS" in result.content

    def test_grep_tool_offers_ignore_case_only_when_backend_supports_it(self):
        """The model only sees `ignore_case` when the backend's `grep` accepts it."""

        class LegacyBackend(StateBackend):
            def grep(self, pattern, path=None, glob=None):  # type: ignore[override]
                return GrepResult(matches=[{"path": "/one.py", "line": 1, "text": "needle"}])

        def grep_args(backend: BackendProtocol) -> dict[str, object]:
            return next(tool for tool in FilesystemMiddleware(backend=backend).tools if tool.name == "grep").args

        assert "ignore_case" in grep_args(StateBackend())
        assert "ignore_case" not in grep_args(LegacyBackend())
        assert "max_count" in grep_args(LegacyBackend())

    @pytest.mark.parametrize("grep_max_count", [0, -1])
    def test_invalid_grep_max_count_raises(self, grep_max_count: int):
        """A non-positive `grep_max_count` is rejected at construction."""
        backend, _ = _make_backend()
        with pytest.raises(ValueError, match="grep_max_count must be positive"):
            FilesystemMiddleware(backend=backend, grep_max_count=grep_max_count)

    def test_default_grep_max_count_is_1000(self):
        """The documented default cap (1000) is forwarded when no override is given."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        captured: dict[str, object] = {}

        def _grep(_pattern, path=None, glob=None, *, max_count=None):  # noqa: ARG001
            captured["max_count"] = max_count
            return GrepResult(matches=[])

        with (
            patch.object(backend, "grep", side_effect=_grep),
        ):
            grep_search_tool.invoke({"pattern": "import", "runtime": _runtime()})

        assert captured["max_count"] == 1000

    @pytest.mark.parametrize("max_count", [0, -1])
    def test_non_positive_per_call_max_count_is_rejected(self, max_count: int) -> None:
        """The grep tool schema accepts only positive per-call caps."""
        with pytest.raises(ValidationError, match="greater than 0"):
            GrepSchema(pattern="needle", max_count=max_count)

    def test_glob_not_truncated_omits_note(self):
        """A complete glob must not carry the truncation note."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        complete_result = GlobResult(matches=[{"path": "/test.py", "is_dir": False}], truncated=False)
        with (
            patch.object(backend, "glob", return_value=complete_result),
        ):
            result = glob_search_tool.invoke({"pattern": "*.py", "runtime": _runtime()})

        assert result.status == "success"
        assert GLOB_TRUNCATION_NOTE not in result.content

    def test_grep_truncation_note_survives_size_truncation(self):
        """A grep that is both time-truncated and size-overflowing keeps the truncation note (it isn't tail-cut)."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        # Enough matches to overflow the size limit so the match body is tail-cut.
        big_matches = [{"path": f"/f{i}.py", "line": i + 1, "text": "import os " * 8} for i in range(6000)]
        truncated_result = GrepResult(matches=big_matches, truncated=True)
        with (
            patch.object(backend, "grep", return_value=truncated_result),
        ):
            result = grep_search_tool.invoke({"pattern": "import", "output_mode": "content", "runtime": _runtime()})

        assert result.status == "success"
        # Size truncation engaged (body was cut) yet the time-limit note survived at the tail.
        assert TRUNCATION_GUIDANCE in result.content
        assert GREP_TRUNCATION_NOTE in result.content

    def test_grep_clips_long_line_around_match(self):
        """A match on a huge single line (e.g. offloaded minified JSON) shows a window around the hit, not the line."""
        line = '{"items": [' + '{"k": "v"}, ' * 8000 + '{"order_id": "abc-123"}, ' + '{"k": "v"}, ' * 8000 + "]}"
        files = {"/large_tool_results/call_1": FileData(content=line, modified_at="2021-01-01", created_at="2021-01-01")}
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        result = grep_search_tool.invoke({"pattern": "order_id", "output_mode": "content", "runtime": _runtime()})

        assert '"order_id": "abc-123"' in result.content
        assert len(result.content) < 3000
        assert "chars clipped]" in result.content

    async def test_async_grep_truncated_renders_as_success_with_note(self):
        """The async grep handler renders a truncated result as success with the note (parity with sync)."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        truncated_result = GrepResult(matches=[{"path": "/test.py", "line": 1, "text": "import os"}], truncated=True)
        with (
            patch.object(backend, "agrep", return_value=truncated_result),
        ):
            result = await grep_search_tool.ainvoke({"pattern": "import", "output_mode": "content", "runtime": _runtime()})

        assert result.status == "success"
        assert "1: import os" in result.content
        assert GREP_TRUNCATION_NOTE in result.content

    async def test_async_glob_truncated_renders_as_success_with_note(self):
        """The async glob handler renders a truncated result as success with the note (parity with sync)."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        glob_search_tool = next(tool for tool in middleware.tools if tool.name == "glob")

        truncated_result = GlobResult(matches=[{"path": "/test.py", "is_dir": False}], truncated=True)
        with (
            patch.object(backend, "aglob", return_value=truncated_result),
        ):
            result = await glob_search_tool.ainvoke({"pattern": "*.py", "runtime": _runtime()})

        assert result.status == "success"
        assert "/test.py" in result.content
        assert GLOB_TRUNCATION_NOTE in result.content

    def test_grep_search_shortterm_content_mode(self):
        files = {
            "/test.py": FileData(
                content="import os\nimport sys\nprint('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "output_mode": "content",
                "runtime": _runtime(),
            }
        )
        assert "1: import os" in result.content
        assert "2: import sys" in result.content
        assert "print" not in result.content

    def test_grep_search_shortterm_count_mode(self):
        files = {
            "/test.py": FileData(
                content="import os\nimport sys\nprint('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/main.py": FileData(
                content="import json\ndata = {}",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "output_mode": "count",
                "runtime": _runtime(),
            }
        )
        assert "/test.py:2" in result.content or "/test.py: 2" in result.content
        assert "/main.py:1" in result.content or "/main.py: 1" in result.content

    def test_grep_search_shortterm_with_include(self):
        files = {
            "/test.py": FileData(
                content="import os",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/test.txt": FileData(
                content="import nothing",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "glob": "*.py",
                "runtime": _runtime(),
            }
        )
        assert "/test.py" in result.content
        assert "/test.txt" not in result.content

    def test_grep_search_shortterm_with_path(self):
        files = {
            "/src/main.py": FileData(
                content="import os",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
            "/tests/test.py": FileData(
                content="import pytest",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "path": "/src",
                "runtime": _runtime(),
            }
        )
        assert "/src/main.py" in result.content
        assert "/tests/test.py" not in result.content

    def test_grep_search_shortterm_regex_pattern(self):
        """Test grep with literal pattern (not regex)."""
        files = {
            "/test.py": FileData(
                content="def hello():\ndef world():\nx = 5",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        # Search for literal "def " - literal search, not regex
        result = grep_search_tool.invoke(
            {
                "pattern": "def ",
                "output_mode": "content",
                "runtime": _runtime(),
            }
        )
        assert "1: def hello():" in result.content
        assert "2: def world():" in result.content
        assert "x = 5" not in result.content

    def test_grep_search_shortterm_no_matches(self):
        files = {
            "/test.py": FileData(
                content="print('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "runtime": _runtime(),
            }
        )
        assert result.content == "No matches found"

    def test_grep_search_shortterm_invalid_regex(self):
        """Test grep with special characters (literal search, not regex)."""
        files = {
            "/test.py": FileData(
                content="print('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        # Special characters are treated literally, so no matches expected
        result = grep_search_tool.invoke(
            {
                "pattern": "[invalid",
                "runtime": _runtime(),
            }
        )
        assert "No matches found" in result.content

    def test_grep_regex_pattern_no_matches_adds_hint(self):
        """A no-match pattern that looks like regex gets a literal-search hint."""
        files = {
            "/test.py": FileData(
                content="def hello():",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "def hello|def world",
                "runtime": _runtime(),
            }
        )
        assert result.content.startswith("No matches found")
        assert "literal text, not regex" in result.content

    def test_grep_literal_no_matches_omits_hint(self):
        """A plain literal no-match pattern does not get the regex hint."""
        files = {
            "/test.py": FileData(
                content="print('hello')",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "import",
                "runtime": _runtime(),
            }
        )
        assert result.content == "No matches found"

    def test_grep_regex_pattern_with_matches_omits_hint(self):
        """A regex-looking pattern that still matches literally shows no hint."""
        files = {
            "/test.py": FileData(
                content="a = b|c",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "b|c",
                "output_mode": "content",
                "runtime": _runtime(),
            }
        )
        assert "a = b|c" in result.content
        assert "literal text, not regex" not in result.content

    def test_grep_regex_pattern_all_matches_permission_filtered_omits_hint(self):
        """A miss caused by permission redaction, not regex syntax, shows no hint.

        The backend matches the literal `b|c` in `/secret.py`, but a deny rule
        strips that match. The empty result then reads "No matches found" for a
        redaction reason, so the regex hint would misattribute the cause.
        """
        files = {
            "/secret.py": FileData(
                content="a = b|c",
                modified_at="2021-01-01",
                created_at="2021-01-01",
            ),
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(
            backend=backend,
            permissions=[FilesystemPermission(operations=["read"], paths=["/secret.py"], mode="deny")],
        )
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        result = grep_search_tool.invoke(
            {
                "pattern": "b|c",
                "runtime": _runtime(),
            }
        )
        assert result.content == "No matches found"
        assert "literal text, not regex" not in result.content

    def test_grep_error_regex_pattern_omits_hint(self):
        """A backend error result never gets the regex hint appended."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        grep_search_tool = next(tool for tool in middleware.tools if tool.name == "grep")

        error_result = GrepResult(error="boom: backend exploded", matches=[])
        with (
            patch.object(backend, "grep", return_value=error_result),
        ):
            result = grep_search_tool.invoke(
                {
                    "pattern": "def hello|def world",
                    "runtime": _runtime(),
                }
            )

        assert result.status == "error"
        assert "literal text, not regex" not in result.content

    def test_search_store_paginated_empty(self):
        """Test pagination with no items."""
        store = InMemoryStore()
        result = StoreBackend._search_store_paginated(self, store, ("filesystem",))
        assert result == []

    def test_search_store_paginated_less_than_page_size(self):
        """Test pagination with fewer items than page size."""
        store = InMemoryStore()
        for i in range(5):
            store.put(
                ("filesystem",),
                f"/file{i}.txt",
                {
                    "content": [f"content {i}"],
                    "encoding": "utf-8",
                    "created_at": "2021-01-01",
                    "modified_at": "2021-01-01",
                },
            )

        result = StoreBackend._search_store_paginated(self, store, ("filesystem",), page_size=10)
        assert len(result) == 5
        # Check that all files are present (order may vary)
        keys = {item.key for item in result}
        assert keys == {f"/file{i}.txt" for i in range(5)}

    def test_search_store_paginated_exact_page_size(self):
        """Test pagination with exactly one page of items."""
        store = InMemoryStore()
        for i in range(10):
            store.put(
                ("filesystem",),
                f"/file{i}.txt",
                {
                    "content": [f"content {i}"],
                    "encoding": "utf-8",
                    "created_at": "2021-01-01",
                    "modified_at": "2021-01-01",
                },
            )

        result = StoreBackend._search_store_paginated(self, store, ("filesystem",), page_size=10)
        assert len(result) == 10
        keys = {item.key for item in result}
        assert keys == {f"/file{i}.txt" for i in range(10)}

    def test_search_store_paginated_multiple_pages(self):
        """Test pagination with multiple pages of items."""
        store = InMemoryStore()
        for i in range(250):
            store.put(
                ("filesystem",),
                f"/file{i}.txt",
                {
                    "content": [f"content {i}"],
                    "encoding": "utf-8",
                    "created_at": "2021-01-01",
                    "modified_at": "2021-01-01",
                },
            )

        result = StoreBackend._search_store_paginated(self, store, ("filesystem",), page_size=100)
        assert len(result) == 250
        keys = {item.key for item in result}
        assert keys == {f"/file{i}.txt" for i in range(250)}

    def test_search_store_paginated_with_filter(self):
        """Test pagination with filter parameter."""
        store = InMemoryStore()
        for i in range(20):
            store.put(
                ("filesystem",),
                f"/file{i}.txt",
                {
                    "content": [f"content {i}"],
                    "encoding": "utf-8",
                    "created_at": "2021-01-01",
                    "modified_at": "2021-01-01",
                    "type": "test" if i % 2 == 0 else "other",
                },
            )

        # Filter for type="test" (every other item, so 10 items)
        result = StoreBackend._search_store_paginated(self, store, ("filesystem",), filter={"type": "test"}, page_size=5)
        assert len(result) == 10
        # Verify all returned items have type="test"
        for item in result:
            assert item.value.get("type") == "test"

    def test_search_store_paginated_custom_page_size(self):
        """Test pagination with custom page size."""
        store = InMemoryStore()
        # Add 55 items
        for i in range(55):
            store.put(
                ("filesystem",),
                f"/file{i}.txt",
                {
                    "content": [f"content {i}"],
                    "encoding": "utf-8",
                    "created_at": "2021-01-01",
                    "modified_at": "2021-01-01",
                },
            )

        result = StoreBackend._search_store_paginated(self, store, ("filesystem",), page_size=20)
        # Should make 3 calls: 20, 20, 15
        assert len(result) == 55
        keys = {item.key for item in result}
        assert keys == {f"/file{i}.txt" for i in range(55)}

    def test_create_file_data_preserves_long_lines(self):
        """Test that create_file_data stores content as a single string."""
        long_line = "a" * 3500
        short_line = "short line"
        content = f"{short_line}\n{long_line}"

        file_data = create_file_data(content)

        assert isinstance(file_data["content"], str)
        assert file_data["content"] == content
        assert file_data["encoding"] == "utf-8"

    def test_update_file_data_preserves_long_lines(self):
        """Test that update_file_data stores content as a single string."""
        initial_file_data = create_file_data("initial content")

        long_line = "b" * 5000
        short_line = "another short line"
        new_content = f"{short_line}\n{long_line}"

        updated_file_data = update_file_data(initial_file_data, new_content)

        assert isinstance(updated_file_data["content"], str)
        assert updated_file_data["content"] == new_content
        assert updated_file_data["encoding"] == "utf-8"

        assert updated_file_data["created_at"] == initial_file_data["created_at"]

    def test_format_source_block_returns_source_verbatim(self):
        """The body carries no markers, so no source line needs escaping."""
        content = ["    def foo():", "        return 1"]

        assert _format_source_block(content) == "    def foo():\n        return 1"

    def test_format_content_with_line_numbers_short_lines(self):
        """Test that short lines (<=5000 chars) are displayed normally."""
        content = ["short line 1", "short line 2", "short line 3"]
        result = format_content_with_line_numbers(content, start_line=1)

        assert result.split("\n") == [
            "1  short line 1",
            "2  short line 2",
            "3  short line 3",
        ]

    def test_format_content_with_line_numbers_empty_and_single(self):
        """Empty content yields an empty string; a single line needs no padding."""
        assert format_content_with_line_numbers("") == ""
        assert format_content_with_line_numbers([]) == ""
        assert format_content_with_line_numbers(["only"]) == "1  only"

    def test_format_content_with_line_numbers_blank_line_in_middle(self):
        """A blank source line keeps its own gutter row, ending at the separator.

        The row is `marker + "  "` with empty content — trailing whitespace that
        a careless refactor could strip or drop entirely. Exact equality guards
        the row's presence and shape.
        """
        result = format_content_with_line_numbers(["code", "", "more"], start_line=1)

        assert result.split("\n") == ["1  code", "2  ", "3  more"]

    def test_format_content_with_line_numbers_aligns_across_magnitude(self):
        """Markers right-justify to a shared width when line counts cross 9->10.

        The gutter is exactly `marker_width + 2` spaces, so an over-wide gutter
        (a `marker_width` bug) is caught here that substring checks would miss.
        """
        content = [f"line{i}" for i in range(12)]
        result = format_content_with_line_numbers(content, start_line=1)

        lines = result.split("\n")
        # Widest marker is "12" (width 2), so single-digit markers get one pad.
        assert lines[0] == " 1  line0"
        assert lines[8] == " 9  line8"
        assert lines[9] == "10  line9"
        assert lines[11] == "12  line11"

    def test_format_content_with_line_numbers_offset_crosses_magnitude(self):
        """A `start_line` offset that pushes numbers past 9 widens the gutter."""
        content = ["a", "b", "c", "d", "e"]
        result = format_content_with_line_numbers(content, start_line=8)

        assert result.split("\n") == [
            " 8  a",
            " 9  b",
            "10  c",
            "11  d",
            "12  e",
        ]

    def test_format_content_with_line_numbers_preserves_source_tabs(self):
        """Test that source tabs remain source content after the gutter."""
        content = ["\tif config:", "\t\tbilling_cfg = {}"]
        result = format_content_with_line_numbers(content, start_line=1)

        assert result.split("\n") == ["1  \tif config:", "2  \t\tbilling_cfg = {}"]

    def test_format_content_with_line_numbers_preserves_source_spaces(self):
        """Leading source spaces survive intact after the two-space gutter.

        The gutter itself is spaces, so this documents that space-indented
        source is preserved byte-for-byte even though the boundary is not
        marked by a distinct separator character.
        """
        content = ["    def foo():", "        return 1"]
        result = format_content_with_line_numbers(content, start_line=1)

        assert result.split("\n") == ["1      def foo():", "2          return 1"]

    def test_format_content_with_line_numbers_long_line_with_continuation(self):
        """Test that long lines (>5000 chars) are split with continuation markers."""
        long_line = "a" * 25000
        content = ["short line", long_line, "another short line"]
        result = format_content_with_line_numbers(content, start_line=1)

        lines = result.split("\n")
        assert len(lines) == 7  # 1 short + 5 continuation (2, 2.1, 2.2, 2.3, 2.4) + 1 short
        assert lines[0] == "  1  short line"
        assert lines[1].startswith("  2  ")
        assert lines[1].count("a") == 5000
        assert lines[2].startswith("2.1  ")
        assert lines[2].count("a") == 5000
        assert lines[3].startswith("2.2  ")
        assert lines[3].count("a") == 5000
        assert lines[4].startswith("2.3  ")
        assert lines[4].count("a") == 5000
        assert lines[5].startswith("2.4  ")
        assert lines[5].count("a") == 5000
        assert lines[6] == "  3  another short line"

    def test_format_content_with_line_numbers_multiple_long_lines(self):
        """Test multiple long lines in sequence with proper line numbering."""
        long_line_1 = "x" * 15000
        long_line_2 = "y" * 15000
        content = [long_line_1, "middle", long_line_2]
        result = format_content_with_line_numbers(content, start_line=5)
        lines = result.split("\n")
        assert len(lines) == 7  # 3 (line 5, 5.1, 5.2) + 1 middle + 3 (line 7, 7.1, 7.2)
        assert lines[0].startswith("  5  ")
        assert lines[0].count("x") == 5000
        assert lines[1].startswith("5.1  ")
        assert lines[1].count("x") == 5000
        assert lines[2].startswith("5.2  ")
        assert lines[2].count("x") == 5000
        assert lines[3] == "  6  middle"
        assert lines[4].startswith("  7  ")
        assert lines[4].count("y") == 5000
        assert lines[5].startswith("7.1  ")
        assert lines[5].count("y") == 5000
        assert lines[6].startswith("7.2  ")
        assert lines[6].count("y") == 5000

    def test_format_content_with_line_numbers_exact_limit(self):
        """Test that a line exactly at the 5000 char limit is not split."""
        exact_line = "b" * 5000
        content = [exact_line]
        result = format_content_with_line_numbers(content, start_line=1)

        lines = result.split("\n")
        assert len(lines) == 1
        assert lines[0].startswith("1  b")
        assert lines[0].count("b") == 5000

    def test_read_file_with_long_lines_shows_continuation_markers(self):
        """Test that read_file displays long lines with continuation markers."""
        long_line = "z" * 15000
        content = f"first line\n{long_line}\nthird line"
        file_data = create_file_data(content)
        sliced = slice_read_response(file_data, offset=0, limit=100)
        assert sliced.file_data is not None
        result = format_content_with_line_numbers(sliced.file_data["content"], start_line=1)
        lines = result.split("\n")
        assert len(lines) == 5  # 1 first + 3 continuation (2, 2.1, 2.2) + 1 third
        assert lines[0] == "  1  first line"
        assert lines[1].startswith("  2  ")
        assert lines[1].count("z") == 5000
        assert lines[2].startswith("2.1  ")
        assert lines[2].count("z") == 5000
        assert lines[3].startswith("2.2  ")
        assert lines[3].count("z") == 5000
        assert lines[4] == "  3  third line"

    def test_read_file_with_offset_and_long_lines(self):
        """Test that read_file with offset handles long lines correctly."""
        long_line = "m" * 12000
        content = f"line1\nline2\n{long_line}\nline4"
        file_data = create_file_data(content)
        sliced = slice_read_response(file_data, offset=2, limit=10)
        assert sliced.file_data is not None
        result = format_content_with_line_numbers(sliced.file_data["content"], start_line=3)
        lines = result.split("\n")
        assert len(lines) == 4  # 3 continuation (3, 3.1, 3.2) + 1 line4
        assert lines[0].startswith("  3  ")
        assert lines[0].count("m") == 5000
        assert lines[1].startswith("3.1  ")
        assert lines[1].count("m") == 5000
        assert lines[2].startswith("3.2  ")
        assert lines[2].count("m") == 2000
        assert lines[3] == "  4  line4"

    @pytest.mark.parametrize("limit", [None, 2])
    @pytest.mark.parametrize("use_async", [False, True])
    async def test_read_file_default_limit_and_explicit_override(self, limit: int | None, *, use_async: bool) -> None:
        content = "\n".join(f"line {i}" for i in range(1001))
        backend, _ = _make_backend({"/notes.txt": create_file_data(content)})
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        args = {"runtime": _runtime(), "file_path": "/notes.txt"}
        if limit is not None:
            args["limit"] = limit

        result = await read_file_tool.ainvoke(args) if use_async else read_file_tool.invoke(args)

        expected_limit = 1000 if limit is None else limit
        assert isinstance(result, ToolMessage)
        assert result.content == (
            f"@@ lines 1-{expected_limit} of 1001 | next offset {expected_limit} @@\n" + "\n".join(f"line {i}" for i in range(expected_limit))
        )

    def test_read_file_partial_window_includes_remaining_lines_notice(self):
        files = {
            "/notes.txt": FileData(
                content="one\ntwo\nthree\nfour\nfive",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 2})

        assert isinstance(result, ToolMessage)
        assert result.content == ("@@ lines 1-2 of 5 | next offset 2 @@\none\ntwo")

    def test_read_file_full_window_omits_remaining_lines_notice(self):
        files = {
            "/notes.txt": FileData(
                content="one\ntwo\nthree",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 10})

        assert isinstance(result, ToolMessage)
        assert result.content == "@@ lines 1-3 of 3 @@\none\ntwo\nthree"
        assert "next offset" not in result.content

    def test_read_file_offset_window_reports_source_line_range(self):
        files = {
            "/notes.txt": FileData(
                content="one\ntwo\nthree\nfour\nfive",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 2, "limit": 2})

        assert isinstance(result, ToolMessage)
        assert result.content == ("@@ lines 3-4 of 5 | next offset 4 @@\nthree\nfour")

    def test_read_file_single_line_window_uses_singular_read_unit(self):
        files = {
            "/notes.txt": FileData(
                content="one\ntwo\nthree\nfour\nfive",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 1})

        assert isinstance(result, ToolMessage)
        assert result.content == ("@@ lines 1-1 of 5 | next offset 1 @@\none")

    def _read_notes(self, *, offset: int, limit: int) -> ToolMessage:
        """Invoke `read_file` against a fixed 3-line file with the given window."""
        files = {
            "/notes.txt": FileData(
                content="one\ntwo\nthree",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": offset, "limit": limit})
        assert isinstance(result, ToolMessage)
        return result

    @pytest.mark.parametrize("limit", [0, -3])
    def test_read_file_non_positive_limit_does_not_claim_the_file_is_empty(self, limit):
        """A zero-line window must not borrow the empty-file reminder.

        The `read_file` description teaches the model that reminder means the
        file itself is empty, so reusing it here would state something false
        about a file that has contents.
        """
        result = self._read_notes(offset=0, limit=limit)

        assert result.status == "success"
        assert result.content == NO_LINES_REQUESTED_WARNING.format(limit=limit)
        assert result.content != EMPTY_CONTENT_WARNING
        assert "empty contents" not in result.content

    @pytest.mark.parametrize("limit", [0, -3])
    def test_read_file_non_positive_limit_empty_binary_keeps_empty_file_reminder(self, limit):
        """An inspected-but-empty file must not borrow the zero-line-window warning.

        Binary reads ignore `limit`, so a zero-byte binary is fully inspected
        and comes back as empty base64; claiming it "was not inspected and may
        have contents" would be false on both counts.
        """
        files = {
            "/image.png": FileData(
                content="",
                encoding="base64",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/image.png", "offset": 0, "limit": limit})

        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        assert result.content == EMPTY_CONTENT_WARNING

    @pytest.mark.parametrize("limit", [0, -3])
    def test_read_file_non_positive_limit_empty_text_keeps_empty_file_reminder(self, limit):
        """A genuinely empty text file reports emptiness regardless of `limit`.

        The blank-content branch in `slice_read_response` runs before the
        zero-`limit` check, so an empty file arrives as whitespace-only text,
        not as a backend-declared zero-line window.
        """
        files = {
            "/notes.txt": FileData(
                content="",
                encoding="utf-8",
            )
        }
        backend, _ = _make_backend(files)
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": limit})

        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        assert result.content == EMPTY_CONTENT_WARNING

    def test_read_file_negative_offset_clamps_and_discloses(self):
        """A clamped offset still reads, and says so.

        The window reaches EOF here, which suppresses the pagination notice, so
        the disclosure has to come from its own notice or the model gets a range
        starting at line 1 with no sign its request was reinterpreted.
        """
        result = self._read_notes(offset=-1, limit=100)

        assert result.status == "success"
        assert result.content == (
            "[Requested offset -1 is before the start of the file; read from line 1 instead.]\n@@ lines 1-3 of 3 @@\none\ntwo\nthree"
        )

    def test_read_file_non_negative_offset_has_no_clamp_notice(self):
        """The clamp notice must not appear on ordinary reads."""
        result = self._read_notes(offset=0, limit=100)

        assert result.content == "@@ lines 1-3 of 3 @@\none\ntwo\nthree"

    @pytest.mark.parametrize(("offset", "expected"), [(0, "1-3"), (5, "6-8"), (-1, "1-3")])
    def test_read_file_without_window_metadata_still_states_a_range(self, offset: int, expected: str):
        """A backend may return numberable text with no window metadata.

        The header always states a range, so one is derived from the requested
        offset. Emitting a fieldless `@@  @@` would match neither the TUI
        parser nor the continuation middleware, leaving the model and the user
        looking at bare protocol scaffolding.
        """
        backend, _ = _make_backend()
        read_result = ReadResult(file_data=FileData(content="alpha\nbeta\ngamma", encoding="utf-8"))
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/x.txt", "offset": offset, "limit": 100})

        assert isinstance(result, ToolMessage)
        header = next(line for line in result.content.splitlines() if line.startswith("@@ "))
        assert header.startswith(f"@@ lines {expected}")
        assert result.content.endswith("alpha\nbeta\ngamma")

    def test_read_file_unknown_total_reports_next_offset(self):
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(content="one", encoding="utf-8"),
            start_line=1,
            end_line=1,
            next_offset=1,
        )
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 1})

        assert isinstance(result, ToolMessage)
        assert result.content == "@@ lines 1-1 | next offset 1 @@\none"

    def test_read_file_truncation_omits_notice_when_no_complete_line_fits(self):
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(content="x" * 1000, encoding="utf-8"),
            total_lines=2,
            start_line=1,
            end_line=1,
            next_offset=1,
        )
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 1})

        assert isinstance(result, ToolMessage)
        assert "truncated mid-line" in result.content
        assert "next offset" not in result.content

    def test_read_file_truncation_recomputes_remaining_lines_notice(self):
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(
                content="\n".join(f"line {line}: " + "x" * 80 for line in range(1, 101)),
                encoding="utf-8",
            ),
            total_lines=120,
            start_line=1,
            end_line=100,
            next_offset=100,
        )
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=500)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 100})

        assert isinstance(result, ToolMessage)
        header = next(line for line in result.content.splitlines() if line.startswith("@@ "))
        last_displayed_line = int(header.split(" | ")[0].split("-")[1].split(" ")[0])
        assert last_displayed_line < 100
        assert f"next offset {last_displayed_line} " in header

    def test_read_file_truncation_rebuilds_opening_marker_to_retained_range(self):
        """Both envelope markers report the range actually retained.

        A stale opening marker is not cosmetic: consumers take the source-line
        count from it, so a marker still claiming the full requested window
        advertises a resume offset past the rows truncation dropped.
        """
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(
                content="\n".join(f"line {line}: " + "x" * 80 for line in range(1, 101)),
                encoding="utf-8",
            ),
            total_lines=120,
            start_line=1,
            end_line=100,
            next_offset=100,
        )
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=500)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 100})

        assert isinstance(result, ToolMessage)
        notice, header, *rows = result.content.split("\n")
        retained = len(rows)
        assert retained < 100
        assert notice.startswith("[Output was truncated due to size limits.")
        assert header == f"@@ lines 1-{retained} of 120 | next offset {retained} | truncated due to size @@"

    def test_read_file_truncation_adds_notice_when_backend_reached_eof(self):
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(
                content="\n".join(f"line {line}: " + "x" * 80 for line in range(1, 101)),
                encoding="utf-8",
            ),
            total_lines=100,
            start_line=1,
            end_line=100,
            next_offset=None,
        )
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=500)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 100})

        assert isinstance(result, ToolMessage)
        header = next(line for line in result.content.splitlines() if line.startswith("@@ "))
        last_displayed_line = int(header.split(" | ")[0].split("-")[1].split(" ")[0])
        assert last_displayed_line < 100
        assert f"line {last_displayed_line}: " + "x" * 80 in result.content
        assert f"next offset {last_displayed_line} " in header

    def test_read_file_truncation_never_splits_a_wrapped_source_line(self):
        """When the budget cannot fit an oversized line, resume before that line.

        Source line 3 is 15000 chars. The char budget fits lines 1-2 but not
        that line, so the header must report line 2 and resume from offset 2 —
        never an offset that lands inside the undisplayed tail of line 3.
        """
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(
                content="aaa\nbbb\n" + ("c" * 15000) + "\nddd",
                encoding="utf-8",
            ),
            total_lines=10,
            start_line=1,
            end_line=4,
            next_offset=4,
        )
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=400)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt", "offset": 0, "limit": 100})

        assert isinstance(result, ToolMessage)
        assert "truncated due to size" in result.content
        # Line 2 is the last complete source line that fits; the wrapped line 3
        # is dropped whole and the resume offset points at it, not inside it.
        notice, header, *rows = result.content.split("\n")
        assert notice.startswith("[Output was truncated due to size limits.")
        assert header == "@@ lines 1-2 of 10 | next offset 2 | truncated due to size @@"
        assert rows == ["aaa", "bbb"]
        # No partial rendering of the wrapped line leaked through.
        assert "c" * 5000 not in result.content

    def test_intercept_short_toolmessage(self):
        """Test that small ToolMessages pass through unchanged."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        small_content = "x" * 1000
        tool_message = ToolMessage(content=small_content, tool_call_id="test_123")
        result = middleware._intercept_large_tool_result(tool_message)

        assert result == tool_message

    def test_intercept_long_toolmessage(self):
        """Test that large ToolMessages are intercepted and saved to filesystem."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "x" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None
        assert "Tool result too large" in result.content

    def test_intercept_long_toolmessage_preserves_name(self):
        """Test that ToolMessage name is preserved after eviction."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "x" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123", name="example_tool")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert result.name == "example_tool"

    def test_intercept_long_toolmessage_preserves_artifact_and_metadata(self):
        """Test that ToolMessage artifact and metadata fields are preserved after eviction."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "x" * 5000
        artifact_payload = {"urls": ["https://example.com"], "ids": [42]}
        tool_message = ToolMessage(
            content=large_content,
            tool_call_id="test_123",
            name="example_tool",
            id="tool_msg_1",
            artifact=artifact_payload,
            status="error",
            additional_kwargs={"source": "unit-test"},
            response_metadata={"provider": "mock"},
        )
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        processed_message = result
        assert isinstance(processed_message, ToolMessage)
        assert processed_message.artifact == artifact_payload
        assert processed_message.id == "tool_msg_1"
        assert processed_message.status == "error"
        assert processed_message.additional_kwargs == {"source": "unit-test"}
        assert processed_message.response_metadata == {"provider": "mock"}

    def test_intercept_command_with_short_toolmessage(self):
        """Test that Commands with small messages pass through unchanged."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        small_content = "x" * 1000
        tool_message = ToolMessage(content=small_content, tool_call_id="test_123")
        command = Command(update={"messages": [tool_message], "files": {}})
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        assert result.update["messages"][0].content == small_content

    def test_intercept_command_with_long_toolmessage(self):
        """Test that Commands with large messages are intercepted."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "y" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        command = Command(update={"messages": [tool_message], "files": {}})
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None
        assert "Tool result too large" in result.update["messages"][0].content

    def test_intercept_command_with_files_and_long_toolmessage(self):
        """Test that file updates are properly merged with existing files and other keys preserved."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "z" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        existing_file = FileData(content="existing", created_at="2021-01-01", modified_at="2021-01-01")
        command = Command(update={"messages": [tool_message], "files": {"/existing.txt": existing_file}, "custom_key": "custom_value"})
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        assert "/existing.txt" in result.update["files"]
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None
        assert result.update["custom_key"] == "custom_value"

    def test_intercept_command_with_remove_all_sentinel(self):
        """Commands prefixed with a `REMOVE_ALL_MESSAGES` sentinel are handled."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "y" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        command = Command(
            update={
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), tool_message],
                "files": {},
            }
        )
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None
        assert "Tool result too large" in messages[1].content

    async def test_aintercept_command_with_remove_all_sentinel(self):
        """Async path handles `REMOVE_ALL_MESSAGES`-prefixed message lists."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "y" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        command = Command(
            update={
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), tool_message],
                "files": {},
            }
        )
        result = await middleware._aintercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None
        assert "Tool result too large" in messages[1].content

    def test_intercept_command_with_short_sentinel_messages(self):
        """A small ToolMessage stays prefixed with the sentinel and unchanged."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        small_content = "x" * 1000
        tool_message = ToolMessage(content=small_content, tool_call_id="test_123")
        command = Command(
            update={
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), tool_message],
                "files": {},
                "custom_key": "custom_value",
            }
        )
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert messages[1:] == [tool_message]
        assert result.update["custom_key"] == "custom_value"
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is None

    def test_intercept_command_with_mixed_sentinel_messages(self):
        """Non-tool messages in a sentinel-prefixed update survive in order."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        ai_message = AIMessage(content="Use a tool")
        large_content = "y" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        final_message = AIMessage(content="Done")
        command = Command(
            update={
                "messages": [
                    RemoveMessage(id=REMOVE_ALL_MESSAGES),
                    ai_message,
                    tool_message,
                    final_message,
                ],
                "files": {},
                "custom_key": "custom_value",
            }
        )
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert messages[1] == ai_message
        assert "Tool result too large" in messages[2].content
        assert messages[3] == final_message
        assert result.update["custom_key"] == "custom_value"
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None

    async def test_aintercept_command_with_mixed_sentinel_messages(self):
        """Async path preserves non-tool messages in sentinel-prefixed updates."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        ai_message = AIMessage(content="Use a tool")
        large_content = "y" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        command = Command(
            update={
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), ai_message, tool_message],
            }
        )
        result = await middleware._aintercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert messages[1] == ai_message
        assert "Tool result too large" in messages[2].content
        assert mem_store.get(("filesystem",), "/large_tool_results/test_123") is not None

    def test_intercept_command_with_empty_sentinel_messages(self):
        """A sentinel-only message list stays as just the sentinel."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        command = Command(
            update={
                "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
                "custom_key": "custom_value",
            }
        )
        result = middleware._intercept_large_tool_result(command)

        assert isinstance(result, Command)
        messages = result.update["messages"]
        assert isinstance(messages, list)
        assert len(messages) == 1
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        assert result.update["custom_key"] == "custom_value"

    def test_sanitize_tool_call_id(self):
        """Test that tool_call_id is sanitized to prevent path traversal."""
        assert sanitize_tool_call_id("call_123") == "call_123"
        assert sanitize_tool_call_id("call/123") == "call_123"
        assert sanitize_tool_call_id("test.id") == "test_id"

    def test_intercept_sanitizes_tool_call_id(self):
        """Test that tool_call_id with dangerous characters is sanitized in file path."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        large_content = "x" * 5000
        tool_message = ToolMessage(content=large_content, tool_call_id="test/call.id")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_call_id") is not None

    def test_intercept_empty_tool_call_id_offloads_unique_files(self):
        """Test that two large ToolMessages with empty tool_call_id don't collide on one offload path."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        first = middleware._intercept_large_tool_result(ToolMessage(content="A" * 5000, tool_call_id=""))
        second = middleware._intercept_large_tool_result(ToolMessage(content="B" * 5000, tool_call_id=""))

        assert isinstance(first, ToolMessage)
        assert isinstance(second, ToolMessage)
        offloads = [i.key for i in mem_store.search(("filesystem",)) if i.key.startswith("/large_tool_results/unknown")]
        assert len(offloads) == 2
        assert first.content != second.content
        assert "AAAA" not in second.content
        assert "BBBB" not in first.content
        first_file = mem_store.get(("filesystem",), offloads[0])
        second_file = mem_store.get(("filesystem",), offloads[1])
        assert first_file is not None and second_file is not None
        assert {first_file.value["content"][:1], second_file.value["content"][:1]} == {"A", "B"}

    async def test_aintercept_empty_tool_call_id_offloads_unique_files(self):
        """Async empty-id offloads also get distinct paths."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        first = await middleware._aintercept_large_tool_result(ToolMessage(content="A" * 5000, tool_call_id=""))
        second = await middleware._aintercept_large_tool_result(ToolMessage(content="B" * 5000, tool_call_id=""))

        assert isinstance(first, ToolMessage)
        assert isinstance(second, ToolMessage)
        offloads = [i.key for i in mem_store.search(("filesystem",)) if i.key.startswith("/large_tool_results/unknown")]
        assert len(offloads) == 2
        assert first.content != second.content

    def test_intercept_content_block_with_large_text(self):
        """Test that content blocks with large text get evicted and converted to string."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        # Create list with content block with large text
        content_blocks = [{"type": "text", "text": "x" * 5000}]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_cb")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_cb") is not None
        # After eviction, content is always converted to plain string
        assert isinstance(result.content, str)
        assert "Tool result too large" in result.content

    def test_intercept_content_block_with_small_text(self):
        """Test that content blocks with small text are not evicted."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        # Create list with content block with small text
        content_blocks = [{"type": "text", "text": "small text"}]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_small_cb")
        result = middleware._intercept_large_tool_result(tool_message)

        # Should return original message unchanged
        assert result == tool_message
        assert result.content == content_blocks

    def test_intercept_content_block_non_text_type_not_evicted(self):
        """Test that non-text-only content blocks are not evicted regardless of size."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)

        content_blocks = [{"type": "image", "base64": "x" * 5000, "mime_type": "image/png"}]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_other")
        result = middleware._intercept_large_tool_result(tool_message)

        assert result == tool_message

    def test_single_text_block_extracts_text_directly(self):
        """Test that single text block extracts text content directly, not stringified structure."""
        mem_store = InMemoryStore()
        be = StoreBackend(store=mem_store, namespace=lambda _rt: ("filesystem",))
        middleware = FilesystemMiddleware(backend=be, tool_token_limit_before_evict=100)

        # Create single text block with large text
        content_blocks = [{"type": "text", "text": "Hello world! " * 1000}]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_single")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        # Check that the file contains actual text, not stringified dict
        item = mem_store.get(("filesystem",), "/large_tool_results/test_single")
        assert item is not None
        file_content = item.value["content"]
        assert isinstance(file_content, str)
        text = file_content
        # Should start with the actual text, not with "[{" which would indicate stringified dict
        assert text.startswith("Hello world!")
        assert not text.startswith("[{")

    def test_multiple_text_blocks_joins_text(self):
        """Test that multiple text blocks are joined, not stringified."""
        mem_store = InMemoryStore()
        be = StoreBackend(store=mem_store, namespace=lambda _rt: ("filesystem",))
        middleware = FilesystemMiddleware(backend=be, tool_token_limit_before_evict=100)

        content_blocks = [
            {"type": "text", "text": "First block " * 500},
            {"type": "text", "text": "Second block " * 500},
        ]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_multi")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        item = mem_store.get(("filesystem",), "/large_tool_results/test_multi")
        assert item is not None
        file_content = item.value["content"]
        assert isinstance(file_content, str)
        text = file_content
        assert text.startswith("First block")
        assert "Second block" in text
        assert not text.startswith("[{")

    def test_mixed_content_blocks_preserves_non_text(self):
        """Test that mixed content blocks (text + image) evict text but preserve image blocks."""
        mem_store = InMemoryStore()
        be = StoreBackend(store=mem_store, namespace=lambda _rt: ("filesystem",))
        middleware = FilesystemMiddleware(backend=be, tool_token_limit_before_evict=100)

        image_block = {"type": "image", "url": "https://example.com/image.png"}
        content_blocks = [
            {"type": "text", "text": "Some text " * 200},
            image_block,
        ]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_mixed")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        item = mem_store.get(("filesystem",), "/large_tool_results/test_mixed")
        assert item is not None
        text = item.value["content"]
        assert text.startswith("Some text")

        returned_content = result.content
        assert isinstance(returned_content, list)
        assert len(returned_content) == 2
        assert returned_content[0]["type"] == "text"
        assert "Tool result too large" in returned_content[0]["text"]
        assert returned_content[1] == image_block

    def test_mixed_content_small_text_large_image_not_evicted(self):
        """Test that text+image content is not evicted when only the image is large."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        content_blocks = [
            {"type": "text", "text": "small text"},
            {"type": "image", "base64": "x" * 50000, "mime_type": "image/png"},
        ]
        tool_message = ToolMessage(content=content_blocks, tool_call_id="test_no_evict")
        result = middleware._intercept_large_tool_result(tool_message)

        assert result == tool_message

    def test_read_file_zero_limit_on_image_still_returns_the_image(self):
        """A zero limit must not turn a binary read into a no-lines reminder.

        `limit` never applies to binary payloads, so the no-lines guard is
        conditioned on empty content as well. Guarding on `limit` alone would
        regress every image read that happens to carry a degenerate limit.
        """

        class ImageBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(file_data={"content": "<base64_data>", "encoding": "base64"})

        middleware = FilesystemMiddleware(backend=ImageBackend())
        runtime = ToolRuntime(
            state=FilesystemState(messages=[], files={}),
            context=None,
            tool_call_id="img-zero-limit",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/app/screenshot.png", "runtime": runtime, "limit": 0})

        assert isinstance(result, ToolMessage)
        assert isinstance(result.content, list)
        assert result.content[0]["type"] == "image"

    def test_read_file_image_returns_standard_image_content_block(self):
        """Test image reads return standard image blocks with base64 + mime_type."""

        class ImageBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(
                    file_data={
                        "content": "<base64_data>",
                        "encoding": "base64",
                    }
                )

        middleware = FilesystemMiddleware(backend=ImageBackend())
        state = FilesystemState(messages=[], files={})
        runtime = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="img-read-1",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/app/screenshot.png", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.name == "read_file"
        assert result.tool_call_id == "img-read-1"
        assert result.additional_kwargs["read_file_path"] == "/app/screenshot.png"
        assert result.additional_kwargs["read_file_media_type"] == "image/png"
        assert isinstance(result.content, list)
        assert result.content[0]["type"] == "image"
        assert result.content[0]["mime_type"] == "image/png"
        assert result.content[0]["base64"] == "<base64_data>"

    def test_read_file_base64_unknown_extension_returns_file_block(self):
        """Binary reads route on `encoding`, not the extension map (#3657).

        A backend may return `encoding="base64"` for a file whose extension is
        absent from `_EXTENSION_TO_FILE_TYPE` (e.g. `.docx`). The base64 payload
        must be emitted as a generic `file` content block, never line-numbered
        as text into the LLM context.
        """

        class DocxBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(
                    file_data={
                        "content": "<docx_base64_data>",
                        "encoding": "base64",
                    }
                )

        middleware = FilesystemMiddleware(backend=DocxBackend())
        state = FilesystemState(messages=[], files={})
        runtime = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="docx-read-1",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/app/report.docx", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        # Binary content_blocks, not a line-numbered text string.
        assert isinstance(result.content, list)
        assert result.content[0]["type"] == "file"
        assert result.content[0]["base64"] == "<docx_base64_data>"
        # The block carries the best media type `mimetypes` can resolve for the
        # extension, falling back to `application/octet-stream`. The resolved
        # value is platform-dependent (`.docx` maps to the full Office type on
        # macOS/Linux but to `application/octet-stream` on Windows, where
        # `mimetypes` reads the registry), so mirror the production logic rather
        # than hardcoding a single value.
        expected_mime = mimetypes.guess_type("file.docx")[0] or "application/octet-stream"
        assert result.content[0]["mime_type"] == expected_mime

    def test_read_file_empty_mapped_binary_returns_empty_content_warning(self):
        """Empty reads of mapped binary extensions (e.g. .pdf) return the empty-file warning (#3664)."""

        class EmptyPdfBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(
                    file_data={
                        "content": "",
                        "encoding": "base64",
                    }
                )

        middleware = FilesystemMiddleware(backend=EmptyPdfBackend())
        state = FilesystemState(messages=[], files={})
        runtime = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="empty-pdf-1",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/docs/report.pdf", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        assert result.content == EMPTY_CONTENT_WARNING

    def test_read_file_empty_unmapped_binary_returns_empty_content_warning(self):
        """Empty reads of unmapped binary extensions (e.g. .docx) return the empty-file warning (#3664)."""

        class EmptyDocxBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(
                    file_data={
                        "content": "",
                        "encoding": "base64",
                    }
                )

        middleware = FilesystemMiddleware(backend=EmptyDocxBackend())
        state = FilesystemState(messages=[], files={})
        runtime = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="empty-docx-1",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/docs/report.docx", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.status == "success"
        assert result.content == EMPTY_CONTENT_WARNING

    def test_read_file_image_returns_error_when_download_fails(self):
        """Image reads should return a clear backend error string."""

        class ImageBackend(StateBackend):
            def read(self, path, *, offset=0, limit=100):
                return ReadResult(error="file_not_found")

        middleware = FilesystemMiddleware(backend=ImageBackend())
        state = FilesystemState(messages=[], files={})
        runtime = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="img-read-err",
            store=None,
            stream_writer=lambda _: None,
            config={},
        )

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/app/missing.png", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.content == "Error: file_not_found"

    def test_read_file_empty_file_returns_warning(self):
        """ReadResult with empty content returns the empty-content warning."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        runtime = _runtime("empty-read")

        backend.write("/empty.txt", "")

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/empty.txt", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.content == EMPTY_CONTENT_WARNING

    @pytest.mark.parametrize(
        ("body", "offset", "limit", "expected_rows"),
        [
            # Mid-file blank window.
            ("line1\n\n\n\n\nline6\n", 1, 4, [2, 3, 4, 5]),
            # Blank window starting at line 1 of a file that continues.
            ("\n\n\nline4\nline5\n", 0, 3, [1, 2, 3]),
            # Blank window ending at EOF but not starting at line 1.
            ("line1\n\n\n", 1, 2, [2, 3]),
        ],
    )
    def test_read_file_blank_window_of_non_empty_file_renders_lines(self, body: str, offset: int, limit: int, expected_rows: list[int]):
        """A blank window of a file with content renders numbered blank lines."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)
        runtime = _runtime("blank-window-read")

        backend.write("/f.txt", body)

        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")
        result = read_file_tool.invoke({"file_path": "/f.txt", "offset": offset, "limit": limit, "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert result.content != EMPTY_CONTENT_WARNING
        header, *rows = result.content.split("\n")
        assert header.startswith(f"@@ lines {expected_rows[0]}-{expected_rows[-1]} ")
        assert rows == ["" for _ in expected_rows]

    @pytest.mark.parametrize(
        ("content", "serialization"),
        [
            # Lines joined with "\n" as a separator: no trailing terminator.
            ("a\nb\n\n", "separator-joined"),
            # Terminators kept: the same window splits into a phantom "".
            ("a\nb\n\n\n", "terminator-kept"),
        ],
    )
    def test_read_file_window_ending_in_blank_row_keeps_that_row(self, content: str, serialization: str):
        """A window whose last source row is blank renders every row it reports."""
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(content=content, encoding="utf-8"),
            total_lines=5,
            start_line=1,
            end_line=4,
            next_offset=4,
        )
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/f.txt"})

        assert isinstance(result, ToolMessage)
        assert result.content == "@@ lines 1-4 of 5 | next offset 4 @@\na\nb\n\n", serialization

    def test_read_file_whitespace_only_file_with_pagination_returns_warning(self):
        """A window spanning a whole whitespace-only file still describes an empty file."""
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(content=" \n\t", encoding="utf-8"),
            total_lines=2,
            start_line=1,
            end_line=2,
        )
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/blank.txt"})

        assert isinstance(result, ToolMessage)
        assert result.content == EMPTY_CONTENT_WARNING

    @pytest.mark.parametrize(("content", "end_line"), [("", 2), ("\n\n\n", 5)])
    def test_read_file_blank_window_pads_to_reported_rows(self, content: str, end_line: int):
        """A separator-joined blank window renders one row per line it reports."""
        backend, _ = _make_backend()
        read_result = ReadResult(
            file_data=FileData(content=content, encoding="utf-8"),
            total_lines=end_line + 1,
            start_line=2,
            end_line=end_line,
            next_offset=end_line,
        )
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/notes.txt"})

        assert isinstance(result, ToolMessage)
        blank_rows = "\n".join("" for _ in range(2, end_line + 1))
        expected_header = f"@@ lines 2-{end_line} of {end_line + 1} | next offset {end_line} @@"
        assert result.content == f"{expected_header}\n{blank_rows}"

    def test_read_file_keeps_backend_truncation_banner_past_window(self):
        """Rows a backend appends beyond `end_line` survive padding."""
        backend, _ = _make_backend()
        banner = "\n\n[Output was truncated due to size limits.]"
        read_result = ReadResult(
            file_data=FileData(content="a\nb" + banner, encoding="utf-8"),
            total_lines=9,
            start_line=1,
            end_line=2,
            next_offset=2,
        )
        middleware = FilesystemMiddleware(backend=backend)
        read_file_tool = next(tool for tool in middleware.tools if tool.name == "read_file")

        with patch.object(backend, "read", return_value=read_result):
            result = read_file_tool.invoke({"runtime": _runtime(), "file_path": "/big.txt"})

        assert isinstance(result, ToolMessage)
        assert "[Output was truncated due to size limits.]" in result.content

    def test_execute_tool_returns_error_when_backend_doesnt_support(self):
        """Test that execute tool returns friendly error instead of raising exception."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend)

        # Find the execute tool
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")

        # Create runtime with StoreBackend
        runtime = ToolRuntime(
            state={},
            context=None,
            tool_call_id="test_exec",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        # Execute should return error message, not raise exception
        result = execute_tool.invoke({"command": "ls -la", "runtime": runtime})

        assert isinstance(result, ToolMessage)
        assert "Error: Execution not available" in result.content
        assert "does not support command execution" in result.content

    def test_delete_filtered_when_backend_lacks_delete(self):
        """Delete is removed from the request when the backend can't delete.

        Mirrors how the execute tool is filtered out when the backend doesn't
        support execution, rather than advertising a tool that fails at call time.
        """

        class _NoDeleteBackend(StateBackend):
            # Opt out of delete support by inheriting the protocol's default.
            delete = BackendProtocol.delete

        middleware = FilesystemMiddleware(backend=_NoDeleteBackend(), system_prompt="")

        ls_tool = MagicMock()
        ls_tool.name = "ls"
        delete_tool = MagicMock()
        delete_tool.name = "delete"
        request = MagicMock()
        request.tools = [ls_tool, delete_tool]
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        request.override.assert_called_once()
        filtered_names = {tool.name for tool in request.override.call_args.kwargs["tools"]}
        assert "delete" not in filtered_names
        assert "ls" in filtered_names

    def test_delete_kept_when_backend_supports_delete(self):
        """Delete stays in the request when the backend supports deletion."""
        middleware = FilesystemMiddleware(backend=StateBackend(), system_prompt="")

        ls_tool = MagicMock()
        ls_tool.name = "ls"
        delete_tool = MagicMock()
        delete_tool.name = "delete"
        request = MagicMock()
        request.tools = [ls_tool, delete_tool]
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        # StateBackend supports delete (and no execute tool is present), so no
        # tool filtering — and with an empty system prompt, no override at all.
        request.override.assert_not_called()

    def test_enabled_tools_raises_when_read_file_excluded(self):
        """read_file must be in tools when a non-empty allowlist is given."""
        with pytest.raises(ValueError, match="read_file must be included in tools"):
            FilesystemMiddleware(backend=StateBackend(), tools=["write_file"])

    def test_enabled_tools_filters_multiple_unlisted(self):
        """Only tools in the allowlist are registered; the rest are absent from `self.tools`."""
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            system_prompt="",
            tools=["read_file", "ls", "grep"],
        )
        names = {tool.name for tool in middleware.tools}
        assert "write_file" not in names
        assert "delete" not in names
        assert "ls" in names
        assert "grep" in names

    def test_enabled_tools_does_not_double_filter_user_provided_tools(self):
        """`wrap_model_call` doesn't re-filter or touch non-filesystem tools.

        `request.tools` here mirrors what `create_agent` actually assembles:
        the middleware's own (already-restricted) `self.tools`, plus a
        separate user-provided tool it never owns.
        """
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            system_prompt="",
            tools=["read_file", "ls"],
        )
        custom_tool = MagicMock()
        custom_tool.name = "search"
        request = MagicMock()
        request.tools = [*middleware.tools, custom_tool]
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        # Nothing left to filter as the allowlist was already applied at
        # construction, so no `tools=...` override should occur.
        tools_overrides = [c for c in request.override.call_args_list if "tools" in c.kwargs]
        assert tools_overrides == []

    def test_enabled_tools_read_file_only_filters_everything_else(self):
        """tools=["read_file"] leaves only read_file registered on `self.tools`."""
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            system_prompt="",
            tools=["read_file"],
        )
        names = {tool.name for tool in middleware.tools}
        assert names == {"read_file"}

    def test_enabled_tools_none_default_passes_all_tools(self):
        """tools=None (default) does not filter any tools."""
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            system_prompt="",
        )
        tools = [MagicMock() for _ in range(3)]
        for t, name in zip(tools, ["ls", "read_file", "write_file"], strict=True):
            t.name = name
        request = MagicMock()
        request.tools = tools
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        # No tools=... override should have been made (nothing filtered)
        tools_overrides = [c for c in request.override.call_args_list if "tools" in c.kwargs]
        assert tools_overrides == []

    def test_enabled_tools_excluded_from_self_tools_not_just_request(self):
        """Excluded tools are absent from `self.tools` itself, not just `request.tools`.

        `self.tools` is what `create_agent` registers on the dispatchable
        `ToolNode` — filtering only `request.tools` in `wrap_model_call` would
        leave an excluded tool callable if a `ToolCall` for it ever appeared
        (e.g. a stray/hallucinated tool call), since `ToolNode` dispatches by
        name lookup independent of what was bound for a given request.
        """
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            tools=["read_file", "ls"],
        )
        names = {tool.name for tool in middleware.tools}
        assert names == {"ls", "read_file"}

    def test_enabled_tools_none_default_keeps_all_self_tools(self):
        """tools=None (default) still registers every filesystem tool."""
        middleware = FilesystemMiddleware(backend=StateBackend())
        names = {tool.name for tool in middleware.tools}
        assert names == {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute"}

    def test_enabled_tools_all_keeps_all_self_tools(self):
        """tools="all" registers every filesystem tool, same as the default."""
        middleware = FilesystemMiddleware(backend=StateBackend(), tools="all")
        names = {tool.name for tool in middleware.tools}
        assert names == {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "execute"}

    def test_enabled_tools_execute_listed_but_backend_unsupported_is_noop(self):
        """Execute in tools list is still filtered when the backend doesn't support execution."""
        middleware = FilesystemMiddleware(
            backend=StateBackend(),  # StateBackend has no execution support
            system_prompt="",
            tools=["read_file", "ls", "execute"],
        )
        ls_tool = MagicMock()
        ls_tool.name = "ls"
        execute_tool = MagicMock()
        execute_tool.name = "execute"
        request = MagicMock()
        request.tools = [ls_tool, execute_tool]
        request.runtime = MagicMock()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        filtered_names = {tool.name for tool in request.override.call_args.kwargs["tools"]}
        assert "execute" not in filtered_names
        assert "ls" in filtered_names

    def test_grep_description_omits_execute_fallback_when_backend_lacks_execution(self):
        """Default grep docs must not advertise hidden execute tooling."""
        middleware = FilesystemMiddleware(backend=StateBackend(), system_prompt="")
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_override = [c.kwargs["tools"] for c in request.override.call_args_list if "tools" in c.kwargs][-1]
        grep_tool = next(tool for tool in tools_override if tool.name == "grep")
        assert "execute tool" not in grep_tool.description
        assert "rg '<regex>'" not in grep_tool.description
        assert next(tool for tool in middleware.tools if tool.name == "grep").description != grep_tool.description

    def test_grep_description_omits_execute_fallback_when_execute_unlisted(self):
        """Default grep docs follow the tools allowlist even if the backend can execute."""

        class _SandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="", exit_code=0)

        middleware = FilesystemMiddleware(
            backend=_SandboxBackend(),
            system_prompt="",
            tools=["read_file", "ls", "grep"],
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_override = [c.kwargs["tools"] for c in request.override.call_args_list if "tools" in c.kwargs][-1]
        grep_tool = next(tool for tool in tools_override if tool.name == "grep")
        assert "execute" not in {tool.name for tool in tools_override}
        assert "execute tool" not in grep_tool.description
        assert "rg '<regex>'" not in grep_tool.description

    def test_grep_description_keeps_execute_fallback_when_execution_visible(self):
        """Default grep docs can recommend execute only when execute is available."""

        class _SandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="", exit_code=0)

        middleware = FilesystemMiddleware(backend=_SandboxBackend(), system_prompt="")
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [c for c in request.override.call_args_list if "tools" in c.kwargs]
        grep_tool = next(tool for tool in middleware.tools if tool.name == "grep")
        assert tools_overrides == []
        assert "execute tool" in grep_tool.description
        assert "rg '<regex>'" in grep_tool.description

    def test_custom_grep_description_is_not_rewritten_when_execute_hidden(self):
        """User-provided grep docs remain authoritative."""
        custom_description = "Custom literal search guidance."
        middleware = FilesystemMiddleware(
            backend=StateBackend(),
            system_prompt="",
            custom_tool_descriptions={"grep": custom_description},
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_override = [c.kwargs["tools"] for c in request.override.call_args_list if "tools" in c.kwargs][-1]
        grep_tool = next(tool for tool in tools_override if tool.name == "grep")
        assert grep_tool.description == custom_description

    def test_grep_description_swap_copies_dict_tool_specs(self):
        """Dict-shaped grep specs are swapped via a copy, leaving the input untouched."""
        middleware = FilesystemMiddleware(backend=StateBackend(), system_prompt="")
        default_description = next(tool for tool in middleware.tools if tool.name == "grep").description
        original = {"name": "grep", "description": default_description}

        rewritten = middleware._with_filtered_grep_description([original], include_execution=False)

        rewritten_grep = next(tool for tool in rewritten if tool["name"] == "grep")
        # Swapped via a copy, never mutated in place.
        assert rewritten_grep is not original
        assert original["description"] == default_description
        # The copy carries the without-execute variant.
        assert "execute tool" not in rewritten_grep["description"]
        assert "rg '<regex>'" not in rewritten_grep["description"]
        assert "LITERAL text pattern" in rewritten_grep["description"]

    def test_execute_description_keeps_search_guidance_when_grep_and_glob_visible(self):
        """Default execute docs recommend both visible search tools."""
        middleware = FilesystemMiddleware(backend=_SandboxBackend(), system_prompt="")
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [call for call in request.override.call_args_list if "tools" in call.kwargs]
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        assert tools_overrides == []
        assert "use the grep, glob tools to search" in execute_tool.description
        assert "# Use glob tool instead" in execute_tool.description
        assert "# Use grep tool instead" in execute_tool.description

    def test_execute_description_omits_search_guidance_when_grep_and_glob_hidden(self):
        """Execute docs omit search guidance when neither search tool is visible."""
        middleware = FilesystemMiddleware(
            backend=_SandboxBackend(),
            system_prompt="",
            tools=["read_file", "execute"],
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [call for call in request.override.call_args_list if "tools" in call.kwargs]
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        assert tools_overrides == []
        assert "use the grep, glob tools" not in execute_tool.description
        assert "grep, glob tools to search" not in execute_tool.description
        assert "# Use glob tool instead" not in execute_tool.description
        assert "# Use grep tool instead" not in execute_tool.description
        assert "Use read_file rather than cat/head/tail." in execute_tool.description

    def test_execute_description_references_only_visible_grep_tool(self):
        """Execute docs retain grep guidance when glob is hidden."""
        middleware = FilesystemMiddleware(
            backend=_SandboxBackend(),
            system_prompt="",
            tools=["read_file", "grep", "execute"],
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [call for call in request.override.call_args_list if "tools" in call.kwargs]
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        assert tools_overrides == []
        assert "grep tool to search text" in execute_tool.description
        assert "glob" not in execute_tool.description
        assert "# Use glob tool instead" not in execute_tool.description
        assert "# Use grep tool instead" in execute_tool.description

    def test_execute_description_references_only_visible_glob_tool(self):
        """Execute docs retain glob guidance when grep is hidden."""
        middleware = FilesystemMiddleware(
            backend=_SandboxBackend(),
            system_prompt="",
            tools=["read_file", "glob", "execute"],
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [call for call in request.override.call_args_list if "tools" in call.kwargs]
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        assert tools_overrides == []
        assert "glob tool to find files" in execute_tool.description
        assert "grep" not in execute_tool.description
        assert "# Use glob tool instead" in execute_tool.description
        assert "# Use grep tool instead" not in execute_tool.description

    def test_custom_execute_description_is_not_rewritten_when_search_tools_hidden(self):
        """User-provided execute docs remain authoritative."""
        custom_description = "Custom."
        middleware = FilesystemMiddleware(
            backend=_SandboxBackend(),
            system_prompt="",
            tools=["read_file", "execute"],
            custom_tool_descriptions={"execute": custom_description},
        )
        request = MagicMock()
        request.tools = middleware.tools
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_overrides = [call for call in request.override.call_args_list if "tools" in call.kwargs]
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        assert tools_overrides == []
        assert execute_tool.description == custom_description

    def test_execute_description_swap_copies_dict_tool_specs(self):
        """Dict-shaped execute specs are swapped via a copy, leaving the input untouched."""
        middleware = FilesystemMiddleware(backend=_SandboxBackend(), system_prompt="")
        default_description = next(tool for tool in middleware.tools if tool.name == "execute").description
        original = {"name": "execute", "description": default_description}
        tools = [original]

        rewritten = middleware._with_filtered_execute_description(tools, visible_search_tools=set())

        rewritten_execute = next(tool for tool in rewritten if tool["name"] == "execute")
        assert rewritten is not tools
        assert rewritten_execute is not original
        assert original["description"] == default_description
        assert "# Use glob tool instead" not in rewritten_execute["description"]
        assert "# Use grep tool instead" not in rewritten_execute["description"]
        assert "Use read_file rather than cat/head/tail." in rewritten_execute["description"]

    def test_execute_description_rewrites_when_search_tools_are_filtered_from_request(self):
        """Runtime filtering corrects execute docs without mutating the registered tool."""
        middleware = FilesystemMiddleware(backend=_SandboxBackend(), system_prompt="")
        registered_execute = next(tool for tool in middleware.tools if tool.name == "execute")
        request = MagicMock()
        request.tools = [tool for tool in middleware.tools if tool.name not in {"grep", "glob"}]
        request.runtime = _runtime()
        request.override.return_value = request

        middleware._filter_unsupported_tools_and_apply_prompt(request)

        tools_override = [call.kwargs["tools"] for call in request.override.call_args_list if "tools" in call.kwargs][-1]
        rewritten_execute = next(tool for tool in tools_override if tool.name == "execute")
        assert rewritten_execute is not registered_execute
        assert "use the grep, glob tools to search" in registered_execute.description
        assert "grep" not in rewritten_execute.description
        assert "glob" not in rewritten_execute.description

    def test_delete_invalid_path_returns_error(self):
        """The sync delete tool rejects a traversal path before deleting."""
        middleware = FilesystemMiddleware(backend=StateBackend(), system_prompt="")
        delete_tool = next(tool for tool in middleware.tools if tool.name == "delete")
        result = delete_tool.invoke({"file_path": "../etc/passwd", "runtime": _runtime("d1")})
        assert isinstance(result, ToolMessage)
        assert result.status == "error"
        assert "traversal" in result.content

    def test_execute_tool_output_formatting(self):
        """Test execute tool formats output correctly."""

        # Mock sandbox backend that returns specific output
        class FormattingMockSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(
                    output="Hello world\nLine 2",
                    exit_code=0,
                    truncated=False,
                )

            @property
            def id(self):
                return "formatting-mock-sandbox-backend"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_fmt",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = FormattingMockSandboxBackend()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "echo test", "runtime": rt})

        assert "Hello world\nLine 2" in result.content
        assert "succeeded" in result.content
        assert "exit code 0" in result.content
        assert result.artifact == {"exit_code": 0, "truncated": False}

    def test_execute_tool_output_formatting_with_failure(self):
        """Test execute tool formats failure output correctly."""

        # Mock sandbox backend that returns failure
        class FailureMockSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(
                    output="Error: command not found",
                    exit_code=127,
                    truncated=False,
                )

            @property
            def id(self):
                return "failure-mock-sandbox-backend"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_fail",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = FailureMockSandboxBackend()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "nonexistent", "runtime": rt})

        assert "Error: command not found" in result.content
        assert "failed" in result.content
        assert "exit code 127" in result.content
        assert result.artifact == {"exit_code": 127, "truncated": False}

    def test_execute_tool_omits_artifact_exit_code_when_unknown(self):
        """Test execute tool omits `exit_code` when the backend reports none."""

        # Backends may leave exit_code unset, and the capture-offload parse falls
        # back to None when the wrapper's meta line is unreadable. None must not be
        # published as a value: it is falsy like a successful 0 but unequal to it, so
        # both `!= 0` and `if not exit_code` would misclassify it.
        class UnknownExitCodeMockSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="some output")

            @property
            def id(self):
                return "unknown-exit-code-mock-sandbox-backend"

        rt = ToolRuntime(
            state=FilesystemState(messages=[], files={}),
            context=None,
            tool_call_id="test_unknown_ec",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        middleware = FilesystemMiddleware(backend=UnknownExitCodeMockSandboxBackend())
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "echo test", "runtime": rt})

        # The content omits the status line entirely for an unknown exit code, so the
        # artifact must not imply one either.
        assert "exit code" not in result.content
        assert result.artifact == {"truncated": False}

    def test_execute_tool_error_paths_carry_no_artifact(self):
        """Test execute tool returns no artifact when no command ran."""

        # Errors raised before the command runs have no exit code to report, so
        # `artifact` stays None. Consumers must therefore guard rather than index --
        # inventing a sentinel exit code here would be indistinguishable from a real
        # command that exited with it.
        class ErrorPathMockSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                msg = "bad parameter"
                raise ValueError(msg)

            @property
            def id(self):
                return "error-path-mock-sandbox-backend"

        rt = ToolRuntime(
            state=FilesystemState(messages=[], files={}),
            context=None,
            tool_call_id="test_err_artifact",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        middleware = FilesystemMiddleware(backend=ErrorPathMockSandboxBackend())
        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")

        # Validation error: rejected before the backend is reached.
        rejected = execute_tool.invoke({"command": "echo test", "timeout": -1, "runtime": rt})
        assert rejected.status == "error"
        assert rejected.artifact is None

        # Backend raised: the command was attempted but produced no exit code.
        raised = execute_tool.invoke({"command": "echo test", "runtime": rt})
        assert raised.status == "error"
        assert raised.artifact is None

    def test_execute_tool_output_formatting_with_truncation(self):
        """Test execute tool formats truncated output correctly."""

        # Mock sandbox backend that returns truncated output
        class TruncatedMockSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(
                    output="Very long output...",
                    exit_code=0,
                    truncated=True,
                )

            @property
            def id(self):
                return "failure-mock-sandbox-backend"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_trunc",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TruncatedMockSandboxBackend()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "cat large_file", "runtime": rt})

        assert "Very long output..." in result.content
        assert "truncated" in result.content
        assert result.artifact == {"exit_code": 0, "truncated": True}

    def testsupports_execution_helper_with_composite_backend(self):
        """Test supports_execution correctly identifies CompositeBackend capabilities."""

        # Mock sandbox backend
        class TestSandboxBackend(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="test", exit_code=0, truncated=False)

            @property
            def id(self) -> str:
                return "test-sandbox-backend"

        state = FilesystemState(messages=[], files={})
        ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        # StateBackend doesn't support execution
        state_backend = StateBackend()
        assert not supports_execution(state_backend)

        # TestSandboxBackend supports execution
        sandbox_backend = TestSandboxBackend()
        assert supports_execution(sandbox_backend)

        # CompositeBackend with sandbox default supports execution
        comp_with_sandbox = CompositeBackend(default=sandbox_backend, routes={})
        assert supports_execution(comp_with_sandbox)

        # CompositeBackend with non-sandbox default doesn't support execution
        comp_without_sandbox = CompositeBackend(default=state_backend, routes={})
        assert not supports_execution(comp_without_sandbox)

    def test_intercept_truncates_content_sample_lines(self):
        """Test that content sample shows head and tail with truncation notice and lines limited to 1000 chars."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)

        # Create content with 15 lines (more than head_lines + tail_lines = 10) to trigger truncation
        # Some lines are longer than 1000 chars to test line truncation
        lines_content = [
            "line 0",
            "a" * 2000,  # Long line in head
            "line 2",
            "line 3",
            "line 4",
            "line 5",  # This will be truncated
            "line 6",
            "line 7",
            "line 8",
            "line 9",
            "line 10",
            "line 11",
            "b" * 2000,  # Long line in tail
            "line 13",
            "line 14",
        ]
        large_content = "\n".join(lines_content)

        tool_message = ToolMessage(content=large_content, tool_call_id="test_123")
        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        content_sample_section = result.content

        # Verify the message contains the expected structure with head and tail
        assert "Tool result too large" in content_sample_section
        assert "head and tail" in content_sample_section

        # Verify truncation notice is present
        assert "lines truncated" in content_sample_section
        assert "[5 lines truncated]" in content_sample_section

        # Verify head lines are present (lines 0-4)
        assert "line 0" in content_sample_section
        assert "line 4" in content_sample_section

        # Verify tail lines are present (lines 10-14)
        assert "line 10" in content_sample_section
        assert "line 14" in content_sample_section

        # Verify middle lines are NOT present (lines 5-9)
        assert "line 5" not in content_sample_section
        assert "line 9" not in content_sample_section

        # Check each line in the content sample doesn't exceed 1000 chars
        lines = content_sample_section.split("\n")
        for line in lines:
            if line.strip() and "truncated" not in line:  # Skip empty lines and truncation notice
                assert len(line) <= 1010, f"Line exceeds 1000 chars: {len(line)} chars"

    @pytest.mark.parametrize(
        ("num_lines", "should_truncate"),
        [
            (0, False),  # Empty content
            (1, False),  # Single line
            (5, False),  # Fewer than head_lines + tail_lines
            (10, False),  # Exactly head_lines + tail_lines
            (11, True),  # Just over threshold
            (20, True),  # Well over threshold
        ],
    )
    def test_content_preview_edge_cases(self, num_lines, should_truncate):
        """Test _create_content_preview with various line counts."""
        # Create content with specified number of lines
        if num_lines == 0:
            content_str = ""
        else:
            lines = [f"line {i}" for i in range(num_lines)]
            content_str = "\n".join(lines)

        preview = _create_content_preview(content_str)

        assert preview.lines_omitted is should_truncate
        if should_truncate:
            # Should have truncation notice
            assert "truncated" in preview.text
            # Should have head lines (0-4)
            assert "line 0" in preview.text
            assert "line 4" in preview.text
            # Should have tail lines
            assert f"line {num_lines - 5}" in preview.text
            assert f"line {num_lines - 1}" in preview.text
            # Should NOT have middle lines
            if num_lines > 11:
                assert "line 5" not in preview.text
                assert f"line {num_lines - 6}" not in preview.text
        else:
            # Should NOT have truncation notice
            assert "truncated" not in preview.text
            # Should have all lines
            for i in range(num_lines):
                assert f"line {i}" in preview.text


class TestPreviewNote:
    def test_explains_marker_when_preview_omits_lines(self):
        assert _preview_note(lines_omitted=True) == (
            "Here is a preview showing the head and tail of the result "
            "(lines of the form `... [N lines truncated] ...` indicate omitted lines in the middle of the content):"
        )

    def test_omits_marker_explanation_when_nothing_omitted(self):
        assert _preview_note(lines_omitted=False) == "Here is a preview of the result:"

    def test_custom_subject(self):
        assert _preview_note(lines_omitted=False, subject="content") == "Here is a preview of the content:"

    def test_explains_per_line_clipping(self):
        assert _preview_note(lines_omitted=False, lines_clipped=True) == (
            f"Here is a preview of the result (the output contains lines longer than {PREVIEW_LINE_CHAR_LIMIT} characters; "
            f"this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters):"
        )

    def test_explains_both_kinds_of_loss(self):
        """Exact wording, so a separator or ordering change is a deliberate edit."""
        assert _preview_note(lines_omitted=True, lines_clipped=True) == (
            "Here is a preview showing the head and tail of the result "
            "(lines of the form `... [N lines truncated] ...` indicate omitted lines "
            f"in the middle of the content; the output contains lines longer than {PREVIEW_LINE_CHAR_LIMIT} "
            f"characters; this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters):"
        )

    def test_clipping_in_the_tail_is_reported(self):
        """Clipping in the tail must be reported too.

        A long *last* line is the common `.jsonl`/log shape, so the tail half of the
        clipping check has to be live or its loss goes undisclosed.
        """
        content = "\n".join([f"line {i}" for i in range(20)] + ["Z" * (PREVIEW_LINE_CHAR_LIMIT + 1)])
        preview = _create_content_preview(content)

        assert preview.lines_omitted is True
        assert preview.lines_clipped is True

    def test_line_at_exactly_the_limit_is_not_reported_as_clipped(self):
        """A line exactly at the limit is not clipped.

        `PREVIEW_LINE_CHAR_LIMIT` characters survive whole, so claiming loss here
        would be the same untruth as omitting a caveat, in the other direction.
        """
        assert _create_content_preview("C" * PREVIEW_LINE_CHAR_LIMIT).lines_clipped is False
        assert _create_content_preview("C" * (PREVIEW_LINE_CHAR_LIMIT + 1)).lines_clipped is True

    def test_offloaded_tool_message_explains_both_losses_together(self):
        """Both caveats must be reachable from a real preview.

        Otherwise the combined wording is only ever verified against hand-set flags.
        """
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=10)
        content = "\n".join([f"line {i}" for i in range(20)] + ["Z" * (PREVIEW_LINE_CHAR_LIMIT + 1)])
        tool_message = ToolMessage(content=content, tool_call_id="test_both")

        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert "lines of the form" in result.content
        assert f"this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters" in result.content

    def test_marker_explanation_quotes_the_shared_template(self):
        """The shape the note describes comes from the marker's single source of truth."""
        assert TRUNCATION_MARKER_TEMPLATE.format(omitted_lines="N") in _preview_note(lines_omitted=True)

    def test_literal_marker_in_content_does_not_claim_omission(self):
        """Content that literally contains a marker is not mistaken for a truncated preview."""
        content = "header\n... [42 lines truncated] ...\nfooter"
        preview = _create_content_preview(content)

        assert preview.lines_omitted is False
        assert _preview_note(lines_omitted=preview.lines_omitted) == "Here is a preview of the result:"
        # The literal marker survives verbatim in the rendered preview -- with a
        # line-number gutter, unlike an inserted marker, and with contiguous
        # numbering that shows nothing was dropped.
        assert "2  ... [42 lines truncated] ..." in preview.text

    def test_offloaded_tool_message_discloses_clipping_for_one_long_line(self):
        """A single huge line omits no lines, but the preview still loses most of it."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=10)
        tool_message = ToolMessage(content="x" * 5000, tool_call_id="test_short")

        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        # No lines were dropped, so no marker is explained...
        assert "lines of the form" not in result.content
        # ...but ~4000 characters were clipped away, and the note says so rather
        # than presenting the excerpt as the whole result.
        assert f"this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters" in result.content

    def test_offloaded_tool_message_explains_marker_when_lines_dropped(self):
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=10)
        tool_message = ToolMessage(content="\n".join(f"line {i}" for i in range(50)), tool_call_id="test_long")

        result = middleware._intercept_large_tool_result(tool_message)

        assert isinstance(result, ToolMessage)
        assert "Here is a preview showing the head and tail of the result" in result.content
        assert "lines of the form" in result.content
        # Short lines, so nothing was clipped and that caveat stays out.
        assert "this preview shows only their first" not in result.content


class TestTruncatedHumanMessage:
    """The truncated-human-message stub describes *content*, not a tool *result*."""

    def test_explains_marker_and_names_content_as_the_subject(self):
        message = HumanMessage(content="\n".join(f"line {i}" for i in range(50)), id="h1")

        result = _build_truncated_human_message(message, "/evicted/h1")

        assert "Here is a preview showing the head and tail of the content" in result.content
        assert "lines of the form" in result.content
        # The subject is "content" -- an evicted human message is not a result.
        assert "head and tail of the result" not in result.content

    def test_omits_marker_explanation_when_nothing_omitted(self):
        message = HumanMessage(content="alpha\nbeta\ngamma", id="h2")

        result = _build_truncated_human_message(message, "/evicted/h2")

        assert "Here is a preview of the content:" in result.content
        assert "lines of the form" not in result.content

    def test_discloses_clipping_for_one_long_line(self):
        message = HumanMessage(content="y" * 5000, id="h3")

        result = _build_truncated_human_message(message, "/evicted/h3")

        assert f"this preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters" in result.content
        assert "of the content (" in result.content


class TestTooLargeToolMessage:
    def test_render_helper_pairs_note_with_its_own_preview(self):
        rendered = _render_too_large_tool_msg(
            tool_call_id="call_1",
            file_path="/large_tool_results/call_1",
            content_str="\n".join(f"line {i}" for i in range(50)),
        )

        assert "call_1" in rendered
        assert "/large_tool_results/call_1" in rendered
        assert "lines of the form" in rendered
        assert "lines truncated] ..." in rendered


class TestLargeResultTemplateDeprecation:
    """Legacy public templates keep their released contract while warning."""

    def test_tool_template_import_warns_and_preserves_formatting(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from deepagents.middleware.filesystem import TOO_LARGE_TOOL_MSG  # noqa: PLC0415  # verifies legacy import

        rendered = TOO_LARGE_TOOL_MSG.format(
            tool_call_id="call_1",
            file_path="/large_tool_results/call_1",
            content_sample="preview",
        )

        assert "call_1" in rendered
        assert "/large_tool_results/call_1" in rendered
        assert rendered.endswith("preview\n")
        self._assert_deprecation(caught, "TOO_LARGE_TOOL_MSG")

    def test_human_template_import_warns_and_preserves_formatting(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            from deepagents.middleware.filesystem import TOO_LARGE_HUMAN_MSG  # noqa: PLC0415  # verifies legacy import

        rendered = TOO_LARGE_HUMAN_MSG.format(
            file_path="/large_tool_results/message_1",
            content_sample="preview",
        )

        assert "/large_tool_results/message_1" in rendered
        assert rendered.endswith("preview\n")
        self._assert_deprecation(caught, "TOO_LARGE_HUMAN_MSG")

    @staticmethod
    def _assert_deprecation(caught: list[warnings.WarningMessage], name: str) -> None:
        deprecations = [warning for warning in caught if issubclass(warning.category, DeprecationWarning)]

        assert len(deprecations) == 1
        assert deprecations[0].category is LangChainDeprecationWarning
        assert name in str(deprecations[0].message)
        assert "deepagents==0.7.7" in str(deprecations[0].message)
        assert "deepagents==0.9.0" in str(deprecations[0].message)
        assert deprecations[0].filename == __file__


class TestExtractTextFromMessage:
    def test_string_content(self):
        msg = ToolMessage(content="hello", tool_call_id="t1")
        assert _extract_text_from_message(msg) == "hello"

    def test_single_text_block(self):
        msg = ToolMessage(content=[{"type": "text", "text": "hello"}], tool_call_id="t1")
        assert _extract_text_from_message(msg) == "hello"

    def test_multiple_text_blocks_joined(self):
        msg = ToolMessage(
            content=[
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
            tool_call_id="t1",
        )
        assert _extract_text_from_message(msg) == "first\nsecond"

    def test_text_and_image_extracts_text_only(self):
        msg = ToolMessage(
            content=[
                {"type": "text", "text": "description"},
                {"type": "image", "url": "https://example.com/img.png"},
            ],
            tool_call_id="t1",
        )
        assert _extract_text_from_message(msg) == "description"

    def test_image_only_returns_empty(self):
        msg = ToolMessage(content=[{"type": "image", "url": "https://example.com/img.png"}], tool_call_id="t1")
        assert _extract_text_from_message(msg) == ""

    def test_plain_string_blocks(self):
        msg = ToolMessage(content=["hello", "world"], tool_call_id="t1")
        assert _extract_text_from_message(msg) == "hello\nworld"

    def test_mixed_string_and_text_blocks(self):
        msg = ToolMessage(
            content=["plain string", {"type": "text", "text": "text block"}],
            tool_call_id="t1",
        )
        assert _extract_text_from_message(msg) == "plain string\ntext block"


class TestBuildEvictedContent:
    def test_string_content_returns_string(self):
        msg = ToolMessage(content="original", tool_call_id="t1")
        result = _build_evicted_content(msg, "replacement")
        assert result == "replacement"

    def test_text_only_blocks_returns_string(self):
        msg = ToolMessage(content=[{"type": "text", "text": "big text"}], tool_call_id="t1")
        result = _build_evicted_content(msg, "replacement")
        assert result == "replacement"

    def test_text_and_image_preserves_image(self):
        image_block = {"type": "image", "url": "https://example.com/img.png"}
        msg = ToolMessage(
            content=[{"type": "text", "text": "big text"}, image_block],
            tool_call_id="t1",
        )
        result = _build_evicted_content(msg, "replacement")
        assert isinstance(result, list)
        assert len(result) == 2
        assert result[0] == {"type": "text", "text": "replacement"}
        assert result[1] == image_block

    def test_multiple_non_text_blocks_preserved(self):
        img1 = {"type": "image", "url": "https://example.com/1.png"}
        img2 = {"type": "image", "url": "https://example.com/2.png"}
        msg = ToolMessage(
            content=[{"type": "text", "text": "big"}, img1, img2],
            tool_call_id="t1",
        )
        result = _build_evicted_content(msg, "replacement")
        assert isinstance(result, list)
        assert len(result) == 3
        assert result[0] == {"type": "text", "text": "replacement"}
        assert result[1] == img1
        assert result[2] == img2


def _patched_model_messages(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Return the messages `PatchToolCallsMiddleware` sends to the model for `messages`."""
    sent: list[list[AnyMessage]] = []

    def handler(request: ModelRequest) -> ModelResponse:
        sent.append(request.messages)
        return ModelResponse(result=[AIMessage(content="ok")])

    PatchToolCallsMiddleware().wrap_model_call(ModelRequest(model=MagicMock(), messages=messages, state={"messages": messages}), handler)
    return sent[0]


class TestPatchToolCallsMiddleware:
    def test_first_message(self) -> None:
        input_messages = [
            SystemMessage(content="You are a helpful assistant.", id="1"),
            HumanMessage(content="Hello, how are you?", id="2"),
        ]
        middleware = PatchToolCallsMiddleware()
        state_update = middleware.before_agent({"messages": input_messages}, None)
        assert state_update is None

    def test_missing_tool_call(self) -> None:
        input_messages = [
            SystemMessage(content="You are a helpful assistant.", id="1"),
            HumanMessage(content="Hello, how are you?", id="2"),
            AIMessage(
                content="I'm doing well, thank you!",
                tool_calls=[ToolCall(id="123", name="get_events_for_days", args={"date_str": "2025-01-01"})],
                id="3",
            ),
            HumanMessage(content="What is the weather in Tokyo?", id="4"),
        ]
        middleware = PatchToolCallsMiddleware()
        state_update = middleware.before_agent({"messages": input_messages}, None)
        assert state_update is not None
        messages = state_update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        patched_messages = messages[1:]
        assert len(patched_messages) == 5
        assert patched_messages[0].type == "system"
        assert patched_messages[0].content == "You are a helpful assistant."
        assert patched_messages[1].type == "human"
        assert patched_messages[1].content == "Hello, how are you?"
        assert patched_messages[2].type == "ai"
        assert len(patched_messages[2].tool_calls) == 1
        assert patched_messages[2].tool_calls[0]["id"] == "123"
        assert patched_messages[2].tool_calls[0]["name"] == "get_events_for_days"
        assert patched_messages[2].tool_calls[0]["args"] == {"date_str": "2025-01-01"}
        assert patched_messages[3].type == "tool"
        assert patched_messages[3].name == "get_events_for_days"
        assert patched_messages[3].tool_call_id == "123"
        assert patched_messages[3].status == "error"
        assert patched_messages[4].type == "human"
        assert patched_messages[4].content == "What is the weather in Tokyo?"

    def test_no_missing_tool_calls(self) -> None:
        input_messages = [
            SystemMessage(content="You are a helpful assistant.", id="1"),
            HumanMessage(content="Hello, how are you?", id="2"),
            AIMessage(
                content="I'm doing well, thank you!",
                tool_calls=[ToolCall(id="123", name="get_events_for_days", args={"date_str": "2025-01-01"})],
                id="3",
            ),
            ToolMessage(content="I have no events for that date.", tool_call_id="123", id="4"),
            HumanMessage(content="What is the weather in Tokyo?", id="5"),
        ]
        middleware = PatchToolCallsMiddleware()
        state_update = middleware.before_agent({"messages": input_messages}, None)
        assert state_update is None

    def test_two_missing_tool_calls(self) -> None:
        input_messages = [
            SystemMessage(content="You are a helpful assistant.", id="1"),
            HumanMessage(content="Hello, how are you?", id="2"),
            AIMessage(
                content="I'm doing well, thank you!",
                tool_calls=[ToolCall(id="123", name="get_events_for_days", args={"date_str": "2025-01-01"})],
                id="3",
            ),
            HumanMessage(content="What is the weather in Tokyo?", id="4"),
            AIMessage(
                content="I'm doing well, thank you!",
                tool_calls=[ToolCall(id="456", name="get_events_for_days", args={"date_str": "2025-01-01"})],
                id="5",
            ),
            HumanMessage(content="What is the weather in Tokyo?", id="6"),
        ]
        middleware = PatchToolCallsMiddleware()
        state_update = middleware.before_agent({"messages": input_messages}, None)
        assert state_update is not None
        messages = state_update["messages"]
        assert isinstance(messages, list)
        assert isinstance(messages[0], RemoveMessage)
        assert messages[0].id == REMOVE_ALL_MESSAGES
        patched_messages = messages[1:]
        assert len(patched_messages) == 8
        assert patched_messages[0].type == "system"
        assert patched_messages[0].content == "You are a helpful assistant."
        assert patched_messages[1].type == "human"
        assert patched_messages[1].content == "Hello, how are you?"
        assert patched_messages[2].type == "ai"
        assert len(patched_messages[2].tool_calls) == 1
        assert patched_messages[2].tool_calls[0]["id"] == "123"
        assert patched_messages[2].tool_calls[0]["name"] == "get_events_for_days"
        assert patched_messages[2].tool_calls[0]["args"] == {"date_str": "2025-01-01"}
        assert patched_messages[3].type == "tool"
        assert patched_messages[3].name == "get_events_for_days"
        assert patched_messages[3].tool_call_id == "123"
        assert patched_messages[4].type == "human"
        assert patched_messages[4].content == "What is the weather in Tokyo?"
        assert patched_messages[5].type == "ai"
        assert len(patched_messages[5].tool_calls) == 1
        assert patched_messages[5].tool_calls[0]["id"] == "456"
        assert patched_messages[5].tool_calls[0]["name"] == "get_events_for_days"
        assert patched_messages[5].tool_calls[0]["args"] == {"date_str": "2025-01-01"}
        assert patched_messages[6].type == "tool"
        assert patched_messages[6].name == "get_events_for_days"
        assert patched_messages[6].tool_call_id == "456"
        assert patched_messages[7].type == "human"
        assert patched_messages[7].content == "What is the weather in Tokyo?"

    def test_history_spliced_from_two_executions(self) -> None:
        # Two executions of one step each wrote an AI turn; the surviving history kept one
        # execution's call and the other's result.
        input_messages = [
            HumanMessage(content="Push the branch", id="1"),
            AIMessage(content="", tool_calls=[ToolCall(id="kept", name="shell", args={})], id="2"),
            ToolMessage(content="pushed", tool_call_id="lost", id="3"),
            AIMessage(content="Done", id="4"),
            HumanMessage(content="Thanks", id="5"),
        ]
        state_update = PatchToolCallsMiddleware().before_agent({"messages": input_messages}, None)
        assert state_update is not None
        patched = state_update["messages"][1:]
        assert [(m.type, getattr(m, "tool_call_id", None)) for m in patched] == [
            ("human", None),
            ("ai", None),
            ("tool", "kept"),
            ("tool", "lost"),
            ("ai", None),
            ("human", None),
        ]
        assert patched[2].status == "error"
        sent = _patched_model_messages(patched)
        assert [(m.type, getattr(m, "tool_call_id", None)) for m in sent] == [
            ("human", None),
            ("ai", None),
            ("tool", "kept"),
            ("ai", None),
            ("human", None),
        ]

    def test_results_move_after_their_calls_and_duplicates_drop(self) -> None:
        input_messages = [
            HumanMessage(content="Run both", id="1"),
            AIMessage(content="", tool_calls=[ToolCall(id="a", name="first", args={})], id="2"),
            AIMessage(content="", tool_calls=[ToolCall(id="b", name="second", args={})], id="3"),
            ToolMessage(content="a done", tool_call_id="a", id="4"),
            ToolMessage(content="b done", tool_call_id="b", id="5"),
            ToolMessage(content="a again", tool_call_id="a", id="6"),
        ]
        assert PatchToolCallsMiddleware().before_agent({"messages": input_messages}, None) is None
        assert [m.id for m in _patched_model_messages(input_messages)] == ["1", "2", "4", "3", "5"]

    async def test_async_model_call_is_repaired(self) -> None:
        input_messages = [
            AIMessage(content="", tool_calls=[ToolCall(id="a", name="first", args={})], id="1"),
            HumanMessage(content="Interject", id="2"),
            ToolMessage(content="a done", tool_call_id="a", id="3"),
        ]
        sent: list[list[AnyMessage]] = []

        async def handler(request: ModelRequest) -> ModelResponse:
            sent.append(request.messages)
            return ModelResponse(result=[AIMessage(content="ok")])

        request = ModelRequest(model=MagicMock(), messages=input_messages, state={"messages": input_messages})
        await PatchToolCallsMiddleware().awrap_model_call(request, handler)
        assert [m.id for m in sent[0]] == ["1", "3", "2"]

    @staticmethod
    def _search_call(call_kind: str, turn: str) -> AIMessage:
        if call_kind == "content_block":
            return AIMessage(content=[{"type": "function_call", "call_id": "shared", "name": "search", "arguments": "{}"}], id=turn)
        if call_kind == "invalid":
            return AIMessage(content="", invalid_tool_calls=[{"id": "shared", "name": "search", "args": "{"}], id=turn)
        return AIMessage(content="", tool_calls=[ToolCall(id="shared", name="search", args={})], id=turn)

    @pytest.mark.parametrize("call_kind", ["parsed", "invalid", "content_block"])
    def test_reused_tool_call_id_with_both_results_is_unchanged(self, call_kind: str) -> None:
        input_messages = [
            self._search_call(call_kind, "first"),
            ToolMessage(content="first result", tool_call_id="shared"),
            HumanMessage(content="Search again"),
            self._search_call(call_kind, "second"),
            ToolMessage(content="second result", tool_call_id="shared"),
        ]
        assert _patched_model_messages(input_messages) is input_messages

    @pytest.mark.parametrize("call_kind", ["parsed", "invalid", "content_block"])
    def test_reused_tool_call_id_drops_duplicate_results(self, call_kind: str) -> None:
        first_call, second_call = self._search_call(call_kind, "first"), self._search_call(call_kind, "second")
        first = ToolMessage(content="first result", tool_call_id="shared")
        second = ToolMessage(content="second result", tool_call_id="shared")
        boundary = HumanMessage(content="Search again")
        sent = _patched_model_messages(
            [
                first_call,
                first,
                ToolMessage(content="first duplicate", tool_call_id="shared"),
                boundary,
                second_call,
                second,
                ToolMessage(content="second duplicate", tool_call_id="shared"),
            ]
        )
        assert sent == [first_call, first, boundary, second_call, second]

    @pytest.mark.parametrize("call_kind", ["parsed", "invalid"])
    def test_reused_tool_call_id_with_missing_first_result_gets_error(self, call_kind: str) -> None:
        first_call, second_call = self._search_call(call_kind, "first"), self._search_call(call_kind, "second")
        second = ToolMessage(content="second result", tool_call_id="shared")
        boundary = HumanMessage(content="Search again")
        sent = _patched_model_messages([first_call, boundary, second_call, second])
        assert sent[0] == first_call
        assert (sent[1].type, sent[1].tool_call_id, sent[1].status) == ("tool", "shared", "error")
        assert sent[2:] == [boundary, second_call, second]

    def test_content_block_call_without_result_gets_no_error(self) -> None:
        input_messages = [
            self._search_call("content_block", "first"),
            HumanMessage(content="Search again"),
            self._search_call("content_block", "second"),
            ToolMessage(content="second result", tool_call_id="shared"),
        ]
        assert _patched_model_messages(input_messages) is input_messages

    @pytest.mark.parametrize("result_before_call", [True, False])
    def test_reused_tool_call_ids_with_misplaced_result(self, *, result_before_call: bool) -> None:
        first_call = AIMessage(content="", tool_calls=[ToolCall(id="shared", name="search", args={})])
        first_result = ToolMessage(content="first result", tool_call_id="shared")
        second_call = AIMessage(content="", tool_calls=[ToolCall(id="shared", name="search", args={})])
        second_result = ToolMessage(content="second result", tool_call_id="shared")
        boundary = HumanMessage(content="Search again")
        misplaced = [first_result, first_call, boundary] if result_before_call else [first_call, boundary, first_result]
        sent = _patched_model_messages([*misplaced, second_call, second_result])
        assert sent == [first_call, first_result, boundary, second_call, second_result]

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "tool_use", "id": "c", "name": "search", "input": {}},
            {"type": "tool_call", "id": "c", "name": "search", "args": {}},
            {"type": "function_call", "call_id": "c", "name": "search", "arguments": "{}"},
            {"type": "computer_call", "id": "cu_1", "call_id": "c", "action": {"type": "screenshot"}},
            {"type": "non_standard", "value": {"type": "computer_call", "id": "cu_1", "call_id": "c", "action": {"type": "screenshot"}}},
        ],
        ids=["tool_use", "tool_call", "function_call", "computer_call", "non_standard"],
    )
    def test_result_for_content_block_call_moves_after_it(self, block: dict[str, Any]) -> None:
        call = AIMessage(content=[block], id="call")
        interjection = HumanMessage(content="Interject", id="human")
        result = ToolMessage(content="found", tool_call_id="c", id="result")
        assert _patched_model_messages([call, interjection, result]) == [call, result, interjection]

    def test_call_in_both_tool_calls_and_content_gets_one_result(self) -> None:
        call = AIMessage(
            content=[{"type": "tool_use", "id": "t", "name": "search", "input": {}}],
            tool_calls=[ToolCall(id="t", name="search", args={})],
        )
        result = ToolMessage(content="found", tool_call_id="t")
        assert _patched_model_messages([call, result, ToolMessage(content="again", tool_call_id="t")]) == [call, result]

    def test_repeated_ids_in_one_turn_keep_every_result(self) -> None:
        # Some OpenAI-compatible backends send the same id, or an empty one, for every parallel call.
        call = AIMessage(content="", tool_calls=[ToolCall(id="", name="a", args={}), ToolCall(id="", name="b", args={})])
        interjection = HumanMessage(content="Interject")
        first, second = ToolMessage(content="A result", tool_call_id=""), ToolMessage(content="B result", tool_call_id="")
        assert _patched_model_messages([call, interjection, first, second]) == [call, first, second, interjection]

    def test_real_result_beats_synthetic_error(self) -> None:
        # A result recorded after `before_agent` patched the call replaces the error result.
        state_update = PatchToolCallsMiddleware().before_agent(
            {"messages": [HumanMessage(content="Run it"), AIMessage(content="", tool_calls=[ToolCall(id="a", name="run", args={})])]}, None
        )
        assert state_update is not None
        question, call, error = state_update["messages"][1:]
        assert error.status == "error"
        follow_up = HumanMessage(content="Any news?")
        real = ToolMessage(content="real result", tool_call_id="a")
        assert _patched_model_messages([question, call, error, follow_up, real]) == [question, call, real, follow_up]

    def test_dropped_orphan_result_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        messages = [HumanMessage(content="old"), ToolMessage(content="stray", tool_call_id="lost"), HumanMessage(content="new")]
        with caplog.at_level(logging.WARNING, logger="deepagents.middleware.patch_tool_calls"):
            _patched_model_messages(messages)
        assert "lost" in caplog.text


class TestTruncation:
    def test_truncate_list_result_no_truncation(self):
        items = ["/file1.py", "/file2.py", "/file3.py"]
        result = truncate_if_too_long(items)
        assert result == items

    def test_truncate_list_result_with_truncation(self):
        # Create a list that exceeds the token limit (20000 tokens * 4 chars = 80000 chars)
        large_items = [f"/very_long_file_path_{'x' * 100}_{i}.py" for i in range(1000)]
        result = truncate_if_too_long(large_items)

        # Should be truncated
        assert len(result) < len(large_items)
        # Last item should be the truncation message
        assert "results truncated" in result[-1]
        assert "try being more specific" in result[-1]

    def test_truncate_list_result_accounts_for_rendering(self):
        # Many short paths: the repr overhead alone pushes the rendered list over budget.
        paths = [f"/{index:04x}" for index in range(10_000)]
        result = truncate_if_too_long(paths)

        assert len(str(result)) <= TOOL_RESULT_TOKEN_LIMIT * 4
        assert result[-1] == TRUNCATION_GUIDANCE

    def test_truncate_list_result_uneven_item_lengths(self):
        # A single oversized leading item must not be retained whole.
        paths = ["/" + "x" * (TOOL_RESULT_TOKEN_LIMIT * 4), *[f"/{index}.py" for index in range(100)]]
        result = truncate_if_too_long(paths)

        assert len(str(result)) <= TOOL_RESULT_TOKEN_LIMIT * 4
        assert result == [TRUNCATION_GUIDANCE]

    def test_truncate_string_result_no_truncation(self):
        content = "short content"
        result = truncate_if_too_long(content)
        assert result == content

    def test_truncate_string_result_with_truncation(self):
        # Create string that exceeds the token limit (20000 tokens * 4 chars = 80000 chars)
        large_content = "x" * 100000
        result = truncate_if_too_long(large_content)

        # Should be truncated
        assert len(result) < len(large_content)
        # Should end with truncation message
        assert "results truncated" in result
        assert "try being more specific" in result


class TestBuiltinTruncationTools:
    def test_builtin_truncation_tool_not_evicted(self):
        """Test that tools excluded from eviction (grep, ls, glob, etc.) are NOT evicted to filesystem."""
        backend, _ = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)  # Very low limit
        runtime = _runtime("test_grep_123")

        # Create a large tool result
        large_content = "x" * 5000
        expected_result = ToolMessage(content=large_content, tool_call_id="test_grep_123")

        # Mock handler that returns the large result
        def mock_handler(request):  # noqa: ARG001 - request required by handler interface
            return expected_result

        # Create a request for a tool in TOOLS_EXCLUDED_FROM_EVICTION
        request = ToolCallRequest(
            runtime=runtime,
            tool_call={"id": "test_grep_123", "name": "grep", "args": {"pattern": "test"}},
            state={},
            tool=None,
        )

        # Call wrap_tool_call
        result = middleware.wrap_tool_call(request, mock_handler)

        # Result should NOT be intercepted - should be the original ToolMessage
        assert isinstance(result, ToolMessage)
        assert result == expected_result
        assert result.content == large_content

    def test_non_builtin_truncation_tool_evicted(self):
        """Test that tools NOT in TOOLS_EXCLUDED_FROM_EVICTION are evicted to filesystem."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=100)  # Very low limit
        runtime = _runtime("test_custom_123")

        # Create a large tool result
        large_content = "y" * 5000
        large_result = ToolMessage(content=large_content, tool_call_id="test_custom_123")

        # Mock handler that returns the large result
        def mock_handler(request):  # noqa: ARG001 - request required by handler interface
            return large_result

        # Create a request for a tool NOT in TOOLS_EXCLUDED_FROM_EVICTION
        request = ToolCallRequest(
            runtime=runtime,
            tool_call={"id": "test_custom_123", "name": "custom_tool", "args": {"input": "test"}},
            state={},
            tool=None,
        )

        # Call wrap_tool_call
        result = middleware.wrap_tool_call(request, mock_handler)

        # Result SHOULD be intercepted - evicted file goes to store
        assert isinstance(result, ToolMessage)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_custom_123") is not None
        assert "Tool result too large" in result.content

    def test_execute_tool_large_output_evicted(self) -> None:
        """Test that execute tool with large output gets evicted to filesystem."""
        backend, mem_store = _make_backend()
        middleware = FilesystemMiddleware(backend=backend, tool_token_limit_before_evict=1000)  # Low threshold
        runtime = _runtime("test_exec_123")

        # Simulate large execute output (like a command that outputs many lines)
        large_execute_output = "x" * 10000
        large_execute_output += "\n[Command succeeded with exit code 0]"

        # Create a ToolMessage with the large execute output
        large_result = ToolMessage(content=large_execute_output, tool_call_id="test_exec_123", name="execute")

        # Mock handler that returns the large result
        def mock_handler(request):  # noqa: ARG001 - request required by handler interface
            return large_result

        # Create a request for the execute tool
        request = ToolCallRequest(
            runtime=runtime,
            tool_call={"id": "test_exec_123", "name": "execute", "args": {"command": "echo large output"}},
            state={},
            tool=None,
        )

        # Call wrap_tool_call - this is where eviction happens
        result = middleware.wrap_tool_call(request, mock_handler)

        # Result SHOULD be intercepted - evicted file goes to store
        assert isinstance(result, ToolMessage)
        assert mem_store.get(("filesystem",), "/large_tool_results/test_exec_123") is not None
        assert "Tool result too large" in result.content

        # Verify the message has the tool name preserved
        assert result.name == "execute"

    def test_execute_tool_forwards_zero_timeout_to_backend(self):
        """Middleware should forward timeout=0 for backends that support no-timeout."""
        captured_timeout = {}

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                captured_timeout["value"] = timeout
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_zero_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "echo hello", "timeout": 0, "runtime": rt})

        assert isinstance(result, ToolMessage)
        assert "ok" in result.content
        assert captured_timeout["value"] == 0

    def test_execute_tool_rejects_negative_timeout(self):
        """Middleware should return a friendly error for negative timeout."""

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_neg_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "echo hello", "timeout": -5, "runtime": rt})

        assert isinstance(result, ToolMessage)
        assert "error" in result.content.lower()
        assert "non-negative" in result.content.lower()

    def test_execute_tool_forwards_valid_timeout_to_backend(self):
        """Middleware should forward a valid timeout to the backend."""
        captured_timeout = {}

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                captured_timeout["value"] = timeout
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_fwd_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        execute_tool.invoke({"command": "echo hello", "timeout": 300, "runtime": rt})

        assert captured_timeout["value"] == 300

    def test_execute_tool_rejects_timeout_exceeding_max(self):
        """Middleware should return a friendly error when timeout exceeds max_execute_timeout."""

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_max_execute_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend, max_execute_timeout=600)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        result = execute_tool.invoke({"command": "echo hello", "timeout": 601, "runtime": rt})

        assert isinstance(result, ToolMessage)
        assert "error" in result.content.lower()
        assert "601" in result.content
        assert "600" in result.content

    def test_execute_tool_accepts_timeout_at_max(self):
        """Middleware should accept timeout exactly equal to max_execute_timeout."""
        captured_timeout = {}

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                captured_timeout["value"] = timeout
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_at_max_execute_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend, max_execute_timeout=300)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        execute_tool.invoke({"command": "echo hello", "timeout": 300, "runtime": rt})

        assert captured_timeout["value"] == 300

    def test_execute_tool_none_timeout_skips_max_check(self):
        """Middleware should not reject None timeout against max_execute_timeout."""
        captured_timeout = {}

        class TimeoutCaptureSandbox(SandboxBackendProtocol, StateBackend):
            def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
                captured_timeout["value"] = timeout
                return ExecuteResponse(output="ok", exit_code=0, truncated=False)

            @property
            def id(self):
                return "timeout-capture-sandbox"

        state = FilesystemState(messages=[], files={})
        rt = ToolRuntime(
            state=state,
            context=None,
            tool_call_id="test_none_timeout",
            store=InMemoryStore(),
            stream_writer=lambda _: None,
            config={},
        )

        backend = TimeoutCaptureSandbox()
        middleware = FilesystemMiddleware(backend=backend, max_execute_timeout=10)

        execute_tool = next(tool for tool in middleware.tools if tool.name == "execute")
        execute_tool.invoke({"command": "echo hello", "runtime": rt})

        # None should be forwarded without max_execute_timeout rejection
        assert captured_timeout["value"] is None

    def test_max_execute_timeout_init_validation(self):
        """FilesystemMiddleware should reject non-positive max_execute_timeout at init."""
        with pytest.raises(ValueError, match="max_execute_timeout must be positive"):
            FilesystemMiddleware(max_execute_timeout=0)

        with pytest.raises(ValueError, match="max_execute_timeout must be positive"):
            FilesystemMiddleware(max_execute_timeout=-1)


class TestGlobTruncationNoteMatchesTheCause:
    """The remedy differs by cause, so the note must not assert the wrong one."""

    def test_budget_truncation_advises_narrowing(self):
        content = _format_glob_tool_result(["/a.py"], truncated=True, truncation_reason="budget")

        assert "Narrow the search" in content

    def test_unreadable_truncation_does_not_advise_narrowing(self):
        """Narrowing can never surface files under a directory we cannot read.

        Telling the model to narrow here sends it into a retry loop that cannot
        succeed, which is why the cause is carried through `GlobResult`.
        """
        content = _format_glob_tool_result(["/a.py"], truncated=True, truncation_reason="unreadable")

        assert "could not be read" in content
        assert "will NOT reveal" in content

    def test_unknown_cause_falls_back_to_the_generic_note(self):
        content = _format_glob_tool_result(["/a.py"], truncated=True, truncation_reason=None)

        assert "Narrow the search" in content

    def test_complete_result_has_no_note(self):
        content = _format_glob_tool_result(["/a.py"], truncated=False)

        assert "Note:" not in content
