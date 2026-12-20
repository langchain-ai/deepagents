"""End to end unit tests that verify that the deepagents can use file system tools.

At the moment these tests are written against the state backend, but we will need
to extend them to other backends as well.
"""

from pathlib import Path

import pytest
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from deepagents.backends.composite import CompositeBackend
from deepagents.backends.filesystem import FilesystemBackend
from deepagents.backends.local_shell import LocalShellBackend
from deepagents.backends.state import StateBackend
from deepagents.backends.store import StoreBackend
from deepagents.graph import create_deep_agent
from deepagents.middleware.filesystem import FilesystemMiddleware, FilesystemPermission
from tests.unit_tests.chat_model import GenericFakeChatModel
from tests.unit_tests.test_local_sandbox_operations import VIRTUAL_SANDBOX_ROOT, LocalSubprocessSandbox


def test_parallel_write_file_calls_trigger_list_reducer() -> None:
    """Verify that parallel write_file calls correctly update file state.

    This test ensures that when an agent's model issues multiple `write_file`
    tool calls in parallel, the `_file_data_reducer` correctly handles the
    list of file updates and merges them into the final state.
    It guards against regressions of the `TypeError` that occurred when the
    reducer received a list instead of a dictionary.
    """
    # Fake model will issue two write_file tool calls in a single turn
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/test1.txt", "content": "hello"},
                            "id": "call_write_file_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "write_file",
                            "args": {"file_path": "/test2.txt", "content": "world"},
                            "id": "call_write_file_2",
                            "type": "tool_call",
                        },
                    ],
                ),
                # Final acknowledgment message
                AIMessage(content="I have written the files."),
            ]
        )
    )

    # Create a deep agent with the fake model and a memory saver
    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
        backend=StateBackend(),
    )

    # Invoke the agent, which will trigger the parallel tool calls
    result = agent.invoke(
        {"messages": [HumanMessage(content="Write two files")]},
        config={"configurable": {"thread_id": "test_thread_parallel_writes"}},
    )

    # Verify that both files exist in the final state
    assert "/test1.txt" in result["files"], "File /test1.txt should exist in the final state"
    assert "/test2.txt" in result["files"], "File /test2.txt should exist in the final state"

    # Verify the content of the files
    assert result["files"]["/test1.txt"]["content"] == "hello"
    assert result["files"]["/test2.txt"]["content"] == "world"


def test_edit_file_single_replacement() -> None:
    """Verify that edit_file correctly replaces a single occurrence of a string."""
    # Fake model will write a file, then edit it
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/code.py", "content": "def hello():\n    print('hello world')"},
                            "id": "call_write_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/code.py",
                                "old_string": "hello world",
                                "new_string": "hello universe",
                            },
                            "id": "call_edit_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I have edited the file."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
        backend=StateBackend(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit the file")]},
        config={"configurable": {"thread_id": "test_thread_edit"}},
    )

    # Verify the file was edited correctly
    assert "/code.py" in result["files"], "File /code.py should exist"
    full_content = result["files"]["/code.py"]["content"]
    assert isinstance(full_content, str)
    text = full_content
    assert "hello universe" in text, f"Content should be updated, got: {text}"
    assert "hello world" not in text, "Old content should be replaced"


def test_edit_file_replace_all() -> None:
    """Verify that edit_file with replace_all replaces all occurrences of a string."""
    # Fake model will write a file with repeated content, then edit all occurrences
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {
                                "file_path": "/data.txt",
                                "content": "foo bar foo baz foo",
                            },
                            "id": "call_write_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/data.txt",
                                "old_string": "foo",
                                "new_string": "qux",
                                "replace_all": True,
                            },
                            "id": "call_edit_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I have edited all occurrences."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
        backend=StateBackend(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit all occurrences")]},
        config={"configurable": {"thread_id": "test_thread_edit_all"}},
    )

    # Verify all occurrences were replaced
    assert "/data.txt" in result["files"], "File /data.txt should exist"
    content = result["files"]["/data.txt"]["content"]
    assert content == "qux bar qux baz qux", "All occurrences of 'foo' should be replaced with 'qux'"


def test_edit_file_nonexistent_file() -> None:
    """Verify that edit_file returns an error when attempting to edit a nonexistent file."""
    # Fake model will attempt to edit a file that doesn't exist
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/nonexistent.txt",
                                "old_string": "hello",
                                "new_string": "goodbye",
                            },
                            "id": "call_edit_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I tried to edit the file."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit nonexistent file")]},
        config={"configurable": {"thread_id": "test_thread_edit_nonexistent"}},
    )

    # Verify the error message in the ToolMessage
    tool_message = result["messages"][-2]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "Error: File '/nonexistent.txt' not found"

    # Verify the file doesn't exist in state
    assert "/nonexistent.txt" not in result.get("files", {}), "Nonexistent file should not be in state"


def test_edit_file_string_not_found() -> None:
    """Verify that edit_file returns an error when the old_string is not found in the file."""
    # Fake model will write a file, then attempt to edit with a string that doesn't exist
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/test.txt", "content": "hello world"},
                            "id": "call_write_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/test.txt",
                                "old_string": "goodbye",
                                "new_string": "farewell",
                            },
                            "id": "call_edit_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I tried to edit the file."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit with non-existent string")]},
        config={"configurable": {"thread_id": "test_thread_edit_not_found"}},
    )

    tool_message = result["messages"][-2]
    assert isinstance(tool_message, ToolMessage)
    assert tool_message.content == "Error: String not found in file: 'goodbye'"


def test_grep_finds_written_file() -> None:
    """Verify that grep can find content in a file that was written."""
    # Fake model will write files with specific content, then grep for it
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {
                                "file_path": "/project/main.py",
                                "content": "import os\nimport sys\n\ndef main():\n    print('Hello World')",
                            },
                            "id": "call_write_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "write_file",
                            "args": {
                                "file_path": "/project/utils.py",
                                "content": "def helper():\n    return 42",
                            },
                            "id": "call_write_2",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "grep",
                            "args": {
                                "pattern": "import",
                                "output_mode": "content",
                            },
                            "id": "call_grep_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="Found the imports."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Write files and search")]},
        config={"configurable": {"thread_id": "test_thread_grep"}},
    )

    # Verify files were created
    assert "/project/main.py" in result["files"], "File /project/main.py should exist"
    assert "/project/utils.py" in result["files"], "File /project/utils.py should exist"

    # Verify grep found the pattern in messages
    grep_message = result["messages"][-2]
    assert isinstance(grep_message, ToolMessage)
    assert "import" in grep_message.content.lower(), "Grep should find 'import' in the files"
    assert "/project/main.py" in grep_message.content, "Grep should reference the file containing 'import'"


def test_parallel_edit_file_calls() -> None:
    """Apply parallel edits to the same file in order instead of dropping any."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {
                                "file_path": "/multi.txt",
                                "content": "line one\nline two\nline three",
                            },
                            "id": "call_write_1",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/multi.txt",
                                "old_string": "one",
                                "new_string": "1",
                            },
                            "id": "call_edit_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "/./multi.txt",
                                "old_string": "two",
                                "new_string": "2",
                            },
                            "id": "call_edit_2",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I have edited the file in parallel."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit file in parallel")]},
        config={"configurable": {"thread_id": "test_thread_parallel_edits"}},
    )

    edits = [message for message in result["messages"] if isinstance(message, ToolMessage) and message.name == "edit_file"]
    assert [message.status for message in edits] == ["success", "success"]
    assert result["files"]["/multi.txt"]["content"] == "line 1\nline 2\nline three"


def test_path_traversal_returns_error_message() -> None:
    """Verify that path traversal attempts return error messages instead of crashing."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "edit_file",
                            "args": {
                                "file_path": "./question/..",
                                "old_string": "test",
                                "new_string": "replaced",
                            },
                            "id": "call_path_traversal",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I see there was an error with the path."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    # This should NOT raise an exception - it should return an error message
    result = agent.invoke(
        {"messages": [HumanMessage(content="Edit a file with bad path")]},
        config={"configurable": {"thread_id": "test_path_traversal"}},
    )

    # Find the ToolMessage in the result
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1, "Expected at least one ToolMessage"

    # The tool message should contain an error about path traversal
    error_message = tool_messages[0].content
    assert error_message == "Error: Path traversal not allowed: ./question/.."


def test_windows_absolute_path_returns_error_message() -> None:
    """Verify that Windows absolute paths return error messages instead of crashing."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {
                                "file_path": "C:\\Users\\test\\file.txt",
                            },
                            "id": "call_windows_path",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I see there was an error with the path."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Read a file with Windows path")]},
        config={"configurable": {"thread_id": "test_windows_path"}},
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1, "Expected at least one ToolMessage"

    error_message = tool_messages[0].content
    expected_error = (
        "Error: Windows absolute paths are not supported: C:\\Users\\test\\file.txt. "
        "Please use virtual paths starting with / (e.g., /workspace/file.txt)"
    )
    assert error_message == expected_error


def test_tilde_path_returns_error_message() -> None:
    """Verify that tilde paths return error messages instead of crashing."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {
                                "file_path": "~/secret.txt",
                                "content": "secret data",
                            },
                            "id": "call_tilde_path",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I see there was an error with the path."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="Write a file with tilde path")]},
        config={"configurable": {"thread_id": "test_tilde_path"}},
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1, "Expected at least one ToolMessage"

    error_message = tool_messages[0].content
    assert error_message == "Error: Path traversal not allowed: ~/secret.txt"


def test_ls_with_invalid_path_returns_error_message() -> None:
    """Verify that ls tool with invalid path returns error message instead of crashing."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "ls",
                            "args": {
                                "path": "../../../etc",
                            },
                            "id": "call_ls_invalid",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="I see there was an error with the path."),
            ]
        )
    )

    agent = create_deep_agent(
        model=fake_model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [HumanMessage(content="List directory with invalid path")]},
        config={"configurable": {"thread_id": "test_ls_invalid_path"}},
    )

    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1, "Expected at least one ToolMessage"

    error_message = tool_messages[0].content
    assert error_message == "Error: Path traversal not allowed: ../../../etc"


def test_parallel_write_and_edit_same_file_rejects_later_call() -> None:
    """A `write_file` and an `edit_file` on one file in the same response keep the first and reject the rest."""
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "write_file", "args": {"file_path": "/f.txt", "content": "one"}, "id": "call_write", "type": "tool_call"},
                        {
                            "name": "edit_file",
                            "args": {"file_path": "/f.txt", "old_string": "one", "new_string": "1"},
                            "id": "call_edit",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )
    agent = create_deep_agent(model=fake_model, checkpointer=InMemorySaver())

    result = agent.invoke({"messages": [HumanMessage(content="Write then edit")]}, config={"configurable": {"thread_id": "test_thread_write_edit"}})

    statuses = {message.tool_call_id: message.status for message in result["messages"] if isinstance(message, ToolMessage)}
    assert statuses == {"call_write": "success", "call_edit": "error"}
    assert result["files"]["/f.txt"]["content"] == "one"


@pytest.mark.parametrize(
    ("decisions", "expected"),
    [
        (["approve", "reject"], "a = 10\nb = 2\n"),
        (["reject", "approve"], "a = 1\nb = 20\n"),
    ],
)
def test_parallel_edits_skip_calls_rejected_by_human(decisions: list[str], expected: str) -> None:
    """Only the edits a human approved are applied when same-file edits are interrupted."""
    edits = [
        {"name": "edit_file", "args": {"file_path": "/f.py", "old_string": old, "new_string": new}, "id": f"e{i}", "type": "tool_call"}
        for i, (old, new) in enumerate([("a = 1", "a = 10"), ("b = 2", "b = 20")])
    ]
    write = {"name": "write_file", "args": {"file_path": "/f.py", "content": "a = 1\nb = 2\n"}, "id": "w", "type": "tool_call"}
    fake_model = GenericFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=[write]), AIMessage(content="", tool_calls=edits), AIMessage(content="Done.")])
    )
    agent = create_deep_agent(model=fake_model, checkpointer=InMemorySaver(), interrupt_on={"edit_file": True})
    config = {"configurable": {"thread_id": "test_thread_hitl_parallel_edits"}}
    agent.invoke({"messages": [HumanMessage(content="Edit")]}, config)

    result = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"} if d == "approve" else {"type": "reject", "message": "no"} for d in decisions]}),
        config,
    )

    assert result["files"]["/f.py"]["content"] == expected


@pytest.mark.parametrize(
    "backend_kind",
    [
        "state",
        "filesystem_virtual",
        "filesystem_real",
        "local_shell",
        "store",
        "composite",
        "sandbox",
    ],
)
def test_parallel_edits_nested_paths_across_backends(backend_kind: str, tmp_path: Path) -> None:
    """Dependent parallel edits on ordinary nested paths apply in order across all backends."""
    store = InMemoryStore()
    if backend_kind == "state":
        backend = StateBackend()
        path, alias = "/pkg/sub/mod.py", "pkg/./sub//mod.py"
    elif backend_kind == "filesystem_virtual":
        backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
        path, alias = "/pkg/sub/mod.py", "pkg/./sub//mod.py"
    elif backend_kind == "filesystem_real":
        backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=False)
        target = str(tmp_path / "pkg" / "sub" / "mod.py")
        path, alias = target, f"{tmp_path}/pkg/./sub//mod.py"
    elif backend_kind == "local_shell":
        backend = LocalShellBackend(root_dir=tmp_path, virtual_mode=True)
        path, alias = "/pkg/sub/mod.py", "pkg/./sub//mod.py"
    elif backend_kind == "store":
        backend = StoreBackend(store=store, namespace=lambda _rt: ("filesystem",))
        path, alias = "/pkg/sub/mod.py", "pkg/./sub//mod.py"
    elif backend_kind == "composite":
        backend = CompositeBackend(default=StateBackend(), routes={"/memories/": StoreBackend(store=store, namespace=lambda _rt: ("filesystem",))})
        path, alias = "/memories/pkg/sub/mod.py", "memories/pkg/./sub//mod.py"
    else:
        sandbox = LocalSubprocessSandbox()
        sandbox.set_real_root(str(tmp_path))
        backend = sandbox
        path, alias = f"{VIRTUAL_SANDBOX_ROOT}/pkg/sub/mod.py", f"{VIRTUAL_SANDBOX_ROOT}/pkg/./sub//mod.py"

    write = {"name": "write_file", "args": {"file_path": path, "content": "x = 1\ny = 2\n"}, "id": "w", "type": "tool_call"}
    edits = [
        {"name": "edit_file", "args": {"file_path": path, "old_string": "x = 1", "new_string": "x = 10"}, "id": "e1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": alias, "old_string": "x = 10", "new_string": "x = 99"}, "id": "e2", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": path, "old_string": "missing", "new_string": "nope"}, "id": "e3", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": alias, "old_string": "y = 2", "new_string": "y = 20"}, "id": "e4", "type": "tool_call"},
    ]
    read = {"name": "read_file", "args": {"file_path": path}, "id": "r", "type": "tool_call"}
    fake_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[write]),
                AIMessage(content="", tool_calls=edits),
                AIMessage(content="", tool_calls=[read]),
                AIMessage(content="Done."),
            ]
        )
    )
    agent = create_deep_agent(model=fake_model, backend=backend, store=store, checkpointer=InMemorySaver())
    result = agent.invoke({"messages": [HumanMessage(content="Edit")]}, {"configurable": {"thread_id": f"t_{backend_kind}"}})

    tool_msgs = {m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)}
    assert tool_msgs["e1"].status == "error"
    assert "one or more failed" in str(tool_msgs["e1"].content)
    assert "x = 99" in str(tool_msgs["r"].content)
    assert "y = 20" in str(tool_msgs["r"].content)


async def test_parallel_edits_async_nested_file(tmp_path: Path) -> None:
    """Async parallel edits on a nested file apply dependent changes in order."""
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    path = "/src/nested/app.py"
    write = {"name": "write_file", "args": {"file_path": path, "content": "a = 1\nb = 2\n"}, "id": "w", "type": "tool_call"}
    edits = [
        {"name": "edit_file", "args": {"file_path": path, "old_string": "a = 1", "new_string": "a = 10"}, "id": "e1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": path, "old_string": "a = 10", "new_string": "a = 42"}, "id": "e2", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": path, "old_string": "b = 2", "new_string": "b = 20"}, "id": "e3", "type": "tool_call"},
    ]
    fake_model = GenericFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=[write]), AIMessage(content="", tool_calls=edits), AIMessage(content="Done.")])
    )
    agent = create_deep_agent(model=fake_model, backend=backend, checkpointer=InMemorySaver())
    result = await agent.ainvoke({"messages": [HumanMessage(content="Edit async")]}, {"configurable": {"thread_id": "t_async"}})

    tool_msgs = {m.tool_call_id: m for m in result["messages"] if isinstance(m, ToolMessage)}
    assert tool_msgs["e1"].status == "success"
    assert (tmp_path / "src" / "nested" / "app.py").read_text() == "a = 42\nb = 20\n"


def test_parallel_edits_symlink_alias_serialized_and_mixed_rejected(tmp_path: Path) -> None:
    """Symlink aliases to the same target serialize `edit_file` and reject mixed mutations."""
    nested = tmp_path / "nested" / "dir"
    nested.mkdir(parents=True)
    target = nested / "target.py"
    target.write_text("a = 1\nb = 2\n")
    (tmp_path / "link.py").symlink_to(target)
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)

    edits = [
        {"name": "edit_file", "args": {"file_path": "/link.py", "old_string": "a = 1", "new_string": "a = 10"}, "id": "e1", "type": "tool_call"},
        {
            "name": "edit_file",
            "args": {"file_path": "/nested/dir/target.py", "old_string": "a = 10", "new_string": "a = 99"},
            "id": "e2",
            "type": "tool_call",
        },
    ]
    model = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=edits), AIMessage(content="Done.")]))
    agent = create_deep_agent(model=model, backend=backend, checkpointer=InMemorySaver())
    agent.invoke({"messages": [HumanMessage(content="Edit symlink")]}, {"configurable": {"thread_id": "t_symlink_edit"}})
    assert target.read_text() == "a = 99\nb = 2\n"

    mixed = [
        {"name": "write_file", "args": {"file_path": "/link.py", "content": "fresh\n"}, "id": "w1", "type": "tool_call"},
        {
            "name": "edit_file",
            "args": {"file_path": "/nested/dir/target.py", "old_string": "a = 99", "new_string": "a = 0"},
            "id": "e3",
            "type": "tool_call",
        },
    ]
    model2 = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=mixed), AIMessage(content="Done.")]))
    agent2 = create_deep_agent(model=model2, backend=backend, checkpointer=InMemorySaver())
    res2 = agent2.invoke({"messages": [HumanMessage(content="Mixed symlink")]}, {"configurable": {"thread_id": "t_symlink_mixed"}})
    msgs2 = {m.tool_call_id: m for m in res2["messages"] if isinstance(m, ToolMessage)}
    assert msgs2["w1"].status == "success"
    assert msgs2["e3"].status == "error"
    assert "parallel file mutations" in str(msgs2["e3"].content)
    assert target.read_text() == "fresh\n"


def test_parallel_edits_in_subagent_and_unowned_nested_call(tmp_path: Path) -> None:
    """Subagent parallel edits apply in order and unowned synthetic calls run solo."""
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    nested = tmp_path / "pkg" / "mod.py"
    nested.parent.mkdir(parents=True)
    nested.write_text("v = 1\nw = 2\n")

    sub_edits = [
        {"name": "edit_file", "args": {"file_path": "/pkg/mod.py", "old_string": "v = 1", "new_string": "v = 10"}, "id": "se1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": "/pkg/mod.py", "old_string": "v = 10", "new_string": "v = 77"}, "id": "se2", "type": "tool_call"},
    ]
    sub_model = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=sub_edits), AIMessage(content="Sub done.")]))
    parent_model = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "task", "args": {"description": "edit mod", "subagent_type": "editor"}, "id": "t1", "type": "tool_call"}],
                ),
                AIMessage(content="Parent done."),
            ]
        )
    )
    agent = create_deep_agent(
        model=parent_model,
        backend=backend,
        subagents=[{"name": "editor", "description": "Edits files", "system_prompt": "Edit.", "model": sub_model, "tools": []}],
        checkpointer=InMemorySaver(),
    )
    agent.invoke({"messages": [HumanMessage(content="Run subagent")]}, {"configurable": {"thread_id": "t_subagent"}})
    assert nested.read_text() == "v = 77\nw = 2\n"

    mw = FilesystemMiddleware(backend=backend)
    outer_ai = AIMessage(content="", tool_calls=sub_edits)
    synthetic_call = {
        "name": "edit_file",
        "args": {"file_path": "/pkg/mod.py", "old_string": "w = 2", "new_string": "w = 20"},
        "id": "synthetic_nested",
        "type": "tool_call",
    }
    req = ToolCallRequest(tool_call=synthetic_call, tool=None, state={"messages": [outer_ai]}, runtime=None)  # type: ignore[arg-type]
    ran: list[str] = []

    def fake_handler(r: ToolCallRequest) -> ToolMessage:
        ran.append(str(r.tool_call["id"]))
        return ToolMessage(content="ok", name="edit_file", tool_call_id=r.tool_call["id"], status="success")

    out = mw.wrap_tool_call(req, fake_handler)
    assert isinstance(out, ToolMessage)
    assert ran == ["synthetic_nested"]


def test_parallel_edits_hitl_edit_decisions() -> None:
    """HITL `edit` decisions reclassify effective target paths and tool names."""
    writes = [
        {"name": "write_file", "args": {"file_path": "/a.txt", "content": "a=1\nb=2\n"}, "id": "w1", "type": "tool_call"},
        {"name": "write_file", "args": {"file_path": "/b.txt", "content": "a=1\nb=2\n"}, "id": "w2", "type": "tool_call"},
    ]

    into_calls = [
        {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "a=1", "new_string": "a=10"}, "id": "e1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": "/b.txt", "old_string": "b=2", "new_string": "b=20"}, "id": "e2", "type": "tool_call"},
    ]
    model1 = GenericFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=writes), AIMessage(content="", tool_calls=into_calls), AIMessage(content="Done.")])
    )
    agent1 = create_deep_agent(model=model1, checkpointer=InMemorySaver(), interrupt_on={"edit_file": True})
    cfg1 = {"configurable": {"thread_id": "t_hitl_into"}}
    agent1.invoke({"messages": [HumanMessage(content="Edit")]}, cfg1)
    res1 = agent1.invoke(
        Command(
            resume={
                "decisions": [
                    {"type": "approve"},
                    {
                        "type": "edit",
                        "edited_action": {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "b=2", "new_string": "b=99"}},
                    },
                ]
            }
        ),
        cfg1,
    )
    assert res1["files"]["/a.txt"]["content"] == "a=10\nb=99\n"
    assert res1["files"]["/b.txt"]["content"] == "a=1\nb=2\n"

    same_calls = [
        {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "a=1", "new_string": "a=10"}, "id": "e1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "b=2", "new_string": "b=20"}, "id": "e2", "type": "tool_call"},
    ]
    model2 = GenericFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=writes), AIMessage(content="", tool_calls=same_calls), AIMessage(content="Done.")])
    )
    agent2 = create_deep_agent(model=model2, checkpointer=InMemorySaver(), interrupt_on={"edit_file": True})
    cfg2 = {"configurable": {"thread_id": "t_hitl_away"}}
    agent2.invoke({"messages": [HumanMessage(content="Edit")]}, cfg2)
    res2 = agent2.invoke(
        Command(
            resume={
                "decisions": [
                    {"type": "approve"},
                    {
                        "type": "edit",
                        "edited_action": {"name": "edit_file", "args": {"file_path": "/b.txt", "old_string": "b=2", "new_string": "b=99"}},
                    },
                ]
            }
        ),
        cfg2,
    )
    msgs2 = {m.tool_call_id: m for m in res2["messages"] if isinstance(m, ToolMessage)}
    assert res2["files"]["/a.txt"]["content"] == "a=10\nb=2\n"
    assert res2["files"]["/b.txt"]["content"] == "a=1\nb=99\n"
    assert "Executed instead" in str(msgs2["e2"].content)
    assert "Applied 2" not in str(msgs2["e1"].content)

    model3 = GenericFakeChatModel(
        messages=iter([AIMessage(content="", tool_calls=writes[:1]), AIMessage(content="", tool_calls=same_calls), AIMessage(content="Done.")])
    )
    agent3 = create_deep_agent(model=model3, checkpointer=InMemorySaver(), interrupt_on={"edit_file": True})
    cfg3 = {"configurable": {"thread_id": "t_hitl_mixed"}}
    agent3.invoke({"messages": [HumanMessage(content="Edit")]}, cfg3)
    res3 = agent3.invoke(
        Command(
            resume={
                "decisions": [
                    {"type": "approve"},
                    {"type": "edit", "edited_action": {"name": "write_file", "args": {"file_path": "/a.txt", "content": "wiped"}}},
                ]
            }
        ),
        cfg3,
    )
    msgs3 = {m.tool_call_id: m for m in res3["messages"] if isinstance(m, ToolMessage)}
    assert res3["files"]["/a.txt"]["content"] == "a=10\nb=2\n"
    assert msgs3["e1"].status == "success"
    assert msgs3["e2"].status == "error"


def test_parallel_edits_permissions_deny_and_interrupt(tmp_path: Path) -> None:
    """`FilesystemPermission` deny blocks both edits and interrupt honors respond/approve/reject."""
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    secret = tmp_path / "secret" / "cfg.py"
    guarded = tmp_path / "guarded" / "cfg.py"
    secret.parent.mkdir(parents=True)
    guarded.parent.mkdir(parents=True)
    secret.write_text("k = 1\nv = 2\n")
    guarded.write_text("k = 1\nv = 2\n")
    perms = [
        FilesystemPermission(operations=["write"], paths=["/secret/**"], mode="deny"),
        FilesystemPermission(operations=["write"], paths=["/guarded/**"], mode="interrupt"),
    ]

    deny_edits = [
        {"name": "edit_file", "args": {"file_path": "/secret/cfg.py", "old_string": "k = 1", "new_string": "k = 9"}, "id": "d1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": "/secret/cfg.py", "old_string": "v = 2", "new_string": "v = 9"}, "id": "d2", "type": "tool_call"},
    ]
    model_deny = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=deny_edits), AIMessage(content="Done.")]))
    agent_deny = create_deep_agent(model=model_deny, backend=backend, permissions=perms, checkpointer=InMemorySaver())
    res_deny = agent_deny.invoke({"messages": [HumanMessage(content="Deny")]}, {"configurable": {"thread_id": "t_perm_deny"}})
    msgs_deny = {m.tool_call_id: m for m in res_deny["messages"] if isinstance(m, ToolMessage)}
    assert msgs_deny["d1"].status == "error"
    assert secret.read_text() == "k = 1\nv = 2\n"

    guard_edits = [
        {
            "name": "edit_file",
            "args": {"file_path": "/guarded/cfg.py", "old_string": "k = 1", "new_string": "k = 9"},
            "id": "g1",
            "type": "tool_call",
        },
        {
            "name": "edit_file",
            "args": {"file_path": "/guarded/cfg.py", "old_string": "v = 2", "new_string": "v = 9"},
            "id": "g2",
            "type": "tool_call",
        },
    ]
    model_int = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=guard_edits), AIMessage(content="Done.")]))
    agent_int = create_deep_agent(model=model_int, backend=backend, permissions=perms, checkpointer=InMemorySaver())
    cfg_int = {"configurable": {"thread_id": "t_perm_int"}}
    agent_int.invoke({"messages": [HumanMessage(content="Guard")]}, cfg_int)
    agent_int.invoke(
        Command(resume={"decisions": [{"type": "respond", "message": "skip k"}, {"type": "approve"}]}),
        cfg_int,
    )
    assert guarded.read_text() == "k = 1\nv = 9\n"


def test_parallel_edits_per_call_hitl_prevents_replay_corruption(tmp_path: Path) -> None:
    """Per-call HITL on `edit_file` falls back to rejecting later same-file calls instead of replaying."""
    target = tmp_path / "a.txt"
    target.write_text("a=1\nb=2\n")
    edits = [
        {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "a=1", "new_string": "a=10"}, "id": "e1", "type": "tool_call"},
        {"name": "edit_file", "args": {"file_path": "/a.txt", "old_string": "b=2", "new_string": "b=20"}, "id": "e2", "type": "tool_call"},
    ]
    model = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=edits), AIMessage(content="Done.")]))
    agent = create_deep_agent(
        model=model,
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        checkpointer=InMemorySaver(),
        middleware=[HumanInTheLoopMiddleware(interrupt_on={"edit_file": True}, interrupt_mode="per_call")],
    )
    cfg = {"configurable": {"thread_id": "t_per_call"}}
    paused = agent.invoke({"messages": [HumanMessage(content="Edit")]}, cfg, version="v2")
    assert len(paused.interrupts) == 1
    assert paused.interrupts[0].value["tool_call_id"] == "e1"

    done = agent.invoke(Command(resume={paused.interrupts[0].id: {"type": "approve"}}), cfg, version="v2")
    assert not done.interrupts
    assert target.read_text() == "a=10\nb=2\n"
    statuses = {m.tool_call_id: m.status for m in done.value["messages"] if isinstance(m, ToolMessage)}
    assert statuses == {"e1": "success", "e2": "error"}
