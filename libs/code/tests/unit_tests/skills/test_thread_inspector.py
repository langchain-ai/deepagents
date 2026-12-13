"""Tests for the built-in Deep Agents thread inspector script."""

import importlib.util
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

    from langchain_core.runnables import RunnableConfig
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph.state import CompiledStateGraph
    from langgraph.types import Durability

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "deepagents_code"
    / "built_in_skills"
    / "deepagents-thread-inspector"
    / "scripts"
    / "inspect_sessions.py"
)


@pytest.fixture
def inspector(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the standalone script without requiring it to be importable as a module."""
    monkeypatch.delenv("LANGGRAPH_STRICT_MSGPACK", raising=False)
    spec = importlib.util.spec_from_file_location("inspect_sessions", _SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _create_database(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE checkpoints (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL,
            checkpoint_id TEXT NOT NULL,
            metadata TEXT,
            type TEXT,
            checkpoint BLOB
        );
        CREATE TABLE writes (
            thread_id TEXT NOT NULL,
            checkpoint_ns TEXT NOT NULL,
            checkpoint_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            idx INTEGER NOT NULL,
            channel TEXT NOT NULL,
            type TEXT,
            value BLOB
        );
        """
    )
    return conn


def test_connects_read_only_and_resolves_thread_prefix(
    inspector: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    writable.executemany(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata) VALUES (?, '', ?, ?)",
        [
            ("thread-123", "001", "{}"),
            ("thread-456", "002", "{}"),
        ],
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        assert inspector._resolve_thread_id(conn, "thread-1") == "thread-123"
        with pytest.raises(SystemExit, match="ambiguous"):
            inspector._resolve_thread_id(conn, "thread-")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(
                "INSERT INTO checkpoints "
                "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
                "VALUES (?, '', ?, ?)",
                ("new-thread", "003", "{}"),
            )
    finally:
        conn.close()


def test_thread_queries_exclude_subagent_namespaces(
    inspector: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    root_metadata = json.dumps(
        {
            "updated_at": "2026-01-01T00:00:01Z",
            "agent_name": "root-agent",
            "git_branch": "root-branch",
            "cwd": "/root",
            "turn_number": 1,
            "turn_id": "root-turn",
        }
    )
    subagent_metadata = json.dumps(
        {
            "updated_at": "2026-01-01T00:00:02Z",
            "agent_name": "subagent",
            "git_branch": "subagent-branch",
            "cwd": "/subagent",
            "turn_number": 99,
            "turn_id": "subagent-turn",
        }
    )
    writable.executemany(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata) VALUES (?, ?, ?, ?)",
        [
            ("thread-123", "", "001", root_metadata),
            ("thread-123", "subagent:abc", "999", subagent_metadata),
            ("subagent-only", "subagent:def", "999", subagent_metadata),
        ],
    )
    writable.executemany(
        "INSERT INTO writes VALUES (?, ?, ?, 'task', 0, 'messages', NULL, NULL)",
        [
            ("thread-123", "", "001"),
            ("thread-123", "subagent:abc", "999"),
        ],
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        summary, metadata = inspector._thread_summary(conn, "thread-123")
        threads = inspector._list_threads(conn, 10)
        with pytest.raises(SystemExit, match="Thread not found"):
            inspector._resolve_thread_id(conn, "subagent-only")
    finally:
        conn.close()

    assert metadata["turn_number"] == 1
    assert metadata["turn_id"] == "root-turn"
    assert summary["agent_name"] == "root-agent"
    assert summary["created_at"] == "2026-01-01T00:00:01Z"
    assert summary["updated_at"] == "2026-01-01T00:00:01Z"
    assert summary["latest_checkpoint_id"] == "001"
    assert summary["checkpoint_count"] == 1
    assert summary["writes_count"] == 1
    assert threads == [
        {
            "thread_id": "thread-123",
            "updated_at": "2026-01-01T00:00:01Z",
            "created_at": "2026-01-01T00:00:01Z",
            "agent_name": "root-agent",
            "git_branch": "root-branch",
            "cwd": "/root",
            "checkpoint_count": 1,
        }
    ]


def test_reconstructs_messages_and_latest_turn(
    inspector: ModuleType, tmp_path: Path
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    db = tmp_path / "sessions.db"
    thread_id = "thread-123"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    writes = [
        [HumanMessage(content="first", id="user-1")],
        [AIMessage(content="answer", id="assistant-1")],
        [HumanMessage(content="second", id="user-2")],
        [AIMessage(content="done", id="assistant-2")],
    ]
    for index, messages in enumerate(writes, start=1):
        checkpoint_id = f"{index:03d}"
        metadata = json.dumps(
            {
                "updated_at": f"2026-01-01T00:00:0{index}Z",
                "turn_number": 2,
                "turn_id": "turn-2",
            }
        )
        writable.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
            "VALUES (?, '', ?, ?)",
            (thread_id, checkpoint_id, metadata),
        )
        type_name, value = serde.dumps_typed(messages)
        writable.execute(
            "INSERT INTO writes VALUES (?, '', ?, 'task', 0, 'messages', ?, ?)",
            (thread_id, checkpoint_id, type_name, value),
        )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        messages = inspector._reconstruct_messages(conn, thread_id)
        turns, preamble = inspector._turns(messages, 100)
    finally:
        conn.close()

    assert preamble == []
    assert len(turns) == 2
    assert [message["content"] for message in turns[-1]["messages"]] == [
        "second",
        "done",
    ]


def test_reconstructs_messages_from_latest_inline_checkpoint(
    inspector: ModuleType, tmp_path: Path
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    db = tmp_path / "sessions.db"
    thread_id = "historical-thread"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    checkpoint = {
        "channel_values": {
            "messages": [
                HumanMessage(content="historical question"),
                AIMessage(content="historical answer"),
            ]
        }
    }
    type_name, value = serde.dumps_typed(checkpoint)
    writable.execute(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata, type, checkpoint) "
        "VALUES (?, '', '001', '{}', ?, ?)",
        (thread_id, type_name, value),
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        messages = inspector._reconstruct_messages(conn, thread_id)
    finally:
        conn.close()

    assert [message.content for message in messages] == [
        "historical question",
        "historical answer",
    ]


def test_reconstructs_pending_writes_from_latest_inline_checkpoint(
    inspector: ModuleType, tmp_path: Path
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    db = tmp_path / "sessions.db"
    thread_id = "active-thread"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    checkpoint = {
        "channel_values": {
            "messages": [
                HumanMessage(content="historical question", id="user-1"),
                AIMessage(content="historical answer", id="assistant-1"),
            ]
        }
    }
    type_name, value = serde.dumps_typed(checkpoint)
    writable.execute(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata, type, checkpoint) "
        "VALUES (?, '', '002', '{}', ?, ?)",
        (thread_id, type_name, value),
    )
    pending = [
        [HumanMessage(content="current question", id="user-2")],
        [AIMessage(content="current answer", id="assistant-2")],
    ]
    for index, messages in enumerate(pending):
        write_type, write_value = serde.dumps_typed(messages)
        writable.execute(
            "INSERT INTO writes VALUES (?, '', '002', 'task', ?, 'messages', ?, ?)",
            (thread_id, index, write_type, write_value),
        )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        messages = inspector._reconstruct_messages(conn, thread_id)
    finally:
        conn.close()

    assert [message.content for message in messages] == [
        "historical question",
        "historical answer",
        "current question",
        "current answer",
    ]


def test_turns_skips_system_user_messages(inspector: ModuleType) -> None:
    turns, preamble = inspector._turns(
        [
            {"role": "user", "content": "[SYSTEM] injected"},
            {"role": "assistant", "content": "hi"},
        ],
        100,
    )

    assert turns == []
    assert [record["content"] for record in preamble] == ["[SYSTEM] injected", "hi"]


def test_resolve_thread_id_escapes_like_metacharacters(
    inspector: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    writable.executemany(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata) VALUES (?, '', ?, '{}')",
        [("a_bc", "001"), ("axbc", "002"), ("a%d", "003"), ("aXd", "004")],
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    try:
        # "_" and "%" must be treated literally, not as SQL LIKE wildcards.
        assert inspector._resolve_thread_id(conn, "a_b") == "a_bc"
        assert inspector._resolve_thread_id(conn, "a%") == "a%d"
    finally:
        conn.close()


def test_connect_read_only_rejects_unsupported_schema(
    inspector: ModuleType, tmp_path: Path
) -> None:
    db = tmp_path / "sessions.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE checkpoints (thread_id TEXT)")
    conn.commit()
    conn.close()

    with pytest.raises(SystemExit, match="missing tables: writes"):
        inspector._connect_read_only(db)


def test_decode_metadata_warns_on_corrupt_json(inspector: ModuleType) -> None:
    warnings: list[str] = []
    assert inspector._decode_metadata("not json", warnings) == {}
    assert any("JSON" in warning for warning in warnings)


def test_reconstruct_applies_and_skips_malformed_overwrite(
    inspector: ModuleType, tmp_path: Path
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    from langgraph.types import Overwrite

    db = tmp_path / "sessions.db"
    thread_id = "thread-ow"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    for checkpoint_id in ("001", "002", "003"):
        writable.execute(
            "INSERT INTO checkpoints "
            "(thread_id, checkpoint_ns, checkpoint_id, metadata) "
            "VALUES (?, '', ?, '{}')",
            (thread_id, checkpoint_id),
        )
    first_type, first_value = serde.dumps_typed(
        [HumanMessage(content="a", id="u1"), AIMessage(content="b", id="a1")]
    )
    ow_type, ow_value = serde.dumps_typed(
        Overwrite(value=[HumanMessage(content="c", id="u2")])
    )
    bad_type, bad_value = serde.dumps_typed(Overwrite(value="not-a-list"))
    writable.executemany(
        "INSERT INTO writes VALUES (?, '', ?, 'task', 0, 'messages', ?, ?)",
        [
            (thread_id, "001", first_type, first_value),
            (thread_id, "002", ow_type, ow_value),
            (thread_id, "003", bad_type, bad_value),
        ],
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    warnings: list[str] = []
    try:
        messages = inspector._reconstruct_messages(conn, thread_id, warnings)
    finally:
        conn.close()

    # 001 seeds [a, b]; 002 overwrites to [c]; 003 is malformed and preserves [c].
    assert [message.content for message in messages] == ["c"]
    assert any("malformed channel overwrite" in warning for warning in warnings)


def test_load_inline_messages_falls_back_when_malformed(
    inspector: ModuleType, tmp_path: Path
) -> None:
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    type_name, value = serde.dumps_typed(
        {"channel_values": {"messages": {"not": "a list"}}}
    )
    writable.execute(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata, type, checkpoint) "
        "VALUES ('t', '', '001', '{}', ?, ?)",
        (type_name, value),
    )
    writable.commit()
    writable.close()

    conn = inspector._connect_read_only(db)
    warnings: list[str] = []
    try:
        result = inspector._load_inline_messages(conn, "t", serde, warnings)
    finally:
        conn.close()

    assert result is None
    assert any("malformed" in warning.lower() for warning in warnings)


def _append(
    base: list[AnyMessage], writes: Sequence[list[AnyMessage]]
) -> list[AnyMessage]:
    return [*base, *(message for write in writes for message in write)]


@dataclass
class _NoteState:
    """Graph state that stores `messages` the way the dcode agent does.

    The channel is a LangGraph `DeltaChannel`: a checkpoint holds the full list
    only when the channel snapshots, here after three updates.
    """

    messages: Annotated[
        list[AnyMessage], DeltaChannel(_append, snapshot_frequency=3)
    ] = field(default_factory=list)


def _note_graph(checkpointer: SqliteSaver, *, ask: bool = False) -> CompiledStateGraph:
    """Build a graph where each run adds two AI messages.

    With `ask`, a sibling task interrupts the run, so the two messages stay
    pending on the stored checkpoint.
    """
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def note(state: _NoteState) -> dict[str, object]:
        count = len(state.messages)
        texts = (f"note {count}", f"more {count}")
        return {"messages": [AIMessage(text, id=text) for text in texts]}

    def question(state: _NoteState) -> dict[str, object]:
        answer = interrupt("question")
        count = len(state.messages)
        return {"messages": [AIMessage(answer, id=f"answer-{count}")]}

    builder = StateGraph(_NoteState)
    nodes = {"note": note, "question": question} if ask else {"note": note}
    for name, node in nodes.items():
        builder.add_node(name, node)
        builder.add_edge(START, name)
        builder.add_edge(name, END)
    return builder.compile(checkpointer=checkpointer)


def _assert_transcript_matches_state(
    inspector: ModuleType,
    db: Path,
    graph: CompiledStateGraph,
    count: int,
    *,
    ordered: bool = True,
) -> None:
    """Compare the inspector's transcript with the state a resume would load.

    Args:
        inspector: The loaded inspector script.
        db: Database that the graph wrote.
        graph: Graph whose state is the reference.
        count: Expected number of messages.
        ordered: `False` when two tasks of one superstep store writes on the
            same checkpoint. The inspector orders those writes by task ID and
            LangGraph orders them by task path, so only the content is compared.
    """
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    state = graph.get_state(config).values["messages"]
    warnings: list[str] = []
    conn = inspector._connect_read_only(db)
    try:
        messages = inspector._reconstruct_messages(conn, "thread", warnings)
    finally:
        conn.close()

    shown = [message.content for message in messages]
    expected = [message.content for message in state]
    assert len(state) == count
    assert shown == expected if ordered else sorted(shown) == sorted(expected)
    assert warnings == []


@pytest.mark.parametrize("durability", ["exit", "async"])
def test_reconstructs_every_turn_when_a_run_ends_on_a_snapshot(
    inspector: ModuleType, tmp_path: Path, durability: Durability
) -> None:
    """The transcript keeps the turns whose writes LangGraph does not store.

    The second run reaches the snapshot threshold. With `durability="exit"`
    LangGraph then stores the full list and none of that run's writes, and the
    third run's writes follow the snapshot.
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    db = tmp_path / "sessions.db"
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    with SqliteSaver.from_conn_string(str(db)) as saver:
        graph = _note_graph(saver)
        for index in range(3):
            prompt = HumanMessage(f"prompt {index}", id=f"human-{index}")
            graph.invoke(_NoteState([prompt]), config, durability=durability)
            _assert_transcript_matches_state(inspector, db, graph, 3 * (index + 1))


@pytest.mark.parametrize(
    ("prompt_mode", "answer_mode"),
    [("exit", "exit"), ("async", "async"), ("exit", "async")],
    ids=["exit", "async", "prompt-exit-answer-async"],
)
def test_reconstructs_what_a_resume_loads_after_an_interrupt(
    inspector: ModuleType,
    tmp_path: Path,
    prompt_mode: Durability,
    answer_mode: Durability,
) -> None:
    """The transcript follows the writes that LangGraph keeps and discards.

    A finished sibling's two messages stay pending on the interrupted
    checkpoint and show. A new prompt in place of an answer discards them, and
    the second interrupted run leaves two new ones pending. An answer keeps
    them. dcode sends `"exit"` with a prompt and `"async"` with an answer, so
    one thread holds runs of both modes.
    """
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.types import Command

    db = tmp_path / "sessions.db"
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    with SqliteSaver.from_conn_string(str(db)) as saver:
        graph = _note_graph(saver, ask=True)
        for index, count in enumerate((3, 4)):
            prompt = HumanMessage(f"prompt {index}", id=f"human-{index}")
            graph.invoke(_NoteState([prompt]), config, durability=prompt_mode)
            _assert_transcript_matches_state(inspector, db, graph, count)
        graph.invoke(Command(resume="answer"), config, durability=answer_mode)
        _assert_transcript_matches_state(inspector, db, graph, 5, ordered=False)
        prompt = HumanMessage("prompt 2", id="human-2")
        graph.invoke(_NoteState([prompt]), config, durability=prompt_mode)
        _assert_transcript_matches_state(inspector, db, graph, 8, ordered=False)


def test_main_lists_threads(
    inspector: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    writable.execute(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata) VALUES (?, '', ?, ?)",
        ("thread-abc", "001", json.dumps({"updated_at": "2026-01-01T00:00:01Z"})),
    )
    writable.commit()
    writable.close()

    monkeypatch.setattr(
        inspector.sys,
        "argv",
        ["prog", "--db", str(db), "--list", "5", "--include-metadata"],
    )
    inspector.main()
    output = json.loads(capsys.readouterr().out)

    assert [thread["thread_id"] for thread in output["threads"]] == ["thread-abc"]
    # --include-metadata is not meaningful with --list; surfaced as a warning.
    assert any("ignored when listing" in warning for warning in output["warnings"])


@pytest.mark.parametrize(
    ("has_names_table", "saved_name", "checkpoint_name"),
    [
        (True, "Renamed title", "Stale title"),
        (True, "Saved title", None),
        (True, None, "Checkpoint title"),
        (False, None, "Legacy title"),
        (True, None, None),
        (False, None, None),
    ],
)
def test_main_summary_includes_thread_name(
    inspector: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    has_names_table: bool,
    saved_name: str | None,
    checkpoint_name: str | None,
) -> None:
    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    writable.executemany(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata) VALUES (?, ?, ?, ?)",
        [
            ("thread-abc", "", "001", json.dumps({"thread_name": "Old title"})),
            ("thread-abc", "", "002", json.dumps({"thread_name": checkpoint_name})),
            ("thread-abc", "subagent", "999", '{"thread_name": "Subagent title"}'),
        ],
    )
    if has_names_table:
        writable.execute(
            "CREATE TABLE dcode_thread_names (thread_id TEXT PRIMARY KEY, name TEXT)"
        )
        writable.execute(
            "INSERT INTO dcode_thread_names VALUES ('other-thread', 'Other title')"
        )
        if saved_name is not None:
            writable.execute(
                "INSERT INTO dcode_thread_names VALUES (?, ?)",
                ("thread-abc", saved_name),
            )
    writable.commit()
    writable.close()

    monkeypatch.setattr(
        inspector.sys,
        "argv",
        ["prog", "thread-abc", "--db", str(db), "--mode", "summary"],
    )
    inspector.main()
    output = json.loads(capsys.readouterr().out)
    assert output["thread"]["thread_name"] == (saved_name or checkpoint_name)


def test_main_latest_turn_end_to_end(
    inspector: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    db = tmp_path / "sessions.db"
    writable = _create_database(db)
    serde = JsonPlusSerializer()
    checkpoint = {
        "channel_values": {
            "messages": [
                HumanMessage(content="hi", id="u1"),
                AIMessage(content="hello", id="a1"),
            ]
        }
    }
    type_name, value = serde.dumps_typed(checkpoint)
    writable.execute(
        "INSERT INTO checkpoints "
        "(thread_id, checkpoint_ns, checkpoint_id, metadata, type, checkpoint) "
        "VALUES (?, '', '001', ?, ?, ?)",
        (
            "thread-xyz",
            json.dumps(
                {
                    "updated_at": "2026-01-01T00:00:01Z",
                    "turn_number": 1,
                    "turn_id": "turn-1",
                }
            ),
            type_name,
            value,
        ),
    )
    writable.commit()
    writable.close()

    monkeypatch.setattr(inspector.sys, "argv", ["prog", "thread-xyz", "--db", str(db)])
    inspector.main()
    output = json.loads(capsys.readouterr().out)

    assert output["thread"]["thread_id"] == "thread-xyz"
    assert output["turn_count"] == 1
    assert output["latest_turn"]["turn_id"] == "turn-1"
    assert output["latest_turn"]["stored_turn_number"] == 1
    assert [record["content"] for record in output["latest_turn"]["messages"]] == [
        "hi",
        "hello",
    ]
    assert "warnings" not in output
