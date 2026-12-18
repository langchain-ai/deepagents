"""Graphs for the threadfs memory experiment on LongMemEval-S (`datasets/threadfs-memory`).

Each trial's sandbox holds its question's haystack in /task/sessions.json (no answers). The arms:

- `threadfs-grep`: boots a local Agent Server, seeds one thread per session, mounts them read-only
  at /threads with threadfs, and runs a deep agent whose only tool is `execute`.
- `threadfs-sql`: the same agent over /threads.sqlite, a `messages` table plus its FTS5 index
  `messages_fts` (the raw-log setup of "The bitter lesson for agent memory").
- `threadfs-full`: every session in the prompt, LongMemEval's own reader prompt, no tools.
"""

import json
import os
import sqlite3
import subprocess
import time
import urllib.request
from contextlib import closing
from pathlib import Path

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import LocalShellBackend
from langgraph.graph import START, MessagesState, StateGraph

# Sibling module: Harbor loads graphs with the project dir on sys.path, and the arms build models like the other graphs.
from langgraph_agent import (  # ty: ignore[unresolved-import]
    _build_model,
    _configurable,
    _model_name,
)
from langgraph_sdk import get_sync_client

SESSIONS = Path("/task/sessions.json")
MOUNT = Path("/threads")
DATABASE = Path("/threads.sqlite")
SERVER = "http://127.0.0.1:2024"

GREP_PROMPT = """You answer the user's questions using your past conversations with them.
/threads/ holds one directory per past session, read-only: thread.md is the conversation, one
"## human [date]" or "## ai [date]" heading per message, and metadata.json has the session_id and
session_date. Search them with shell commands (ls, grep, rg, cat, ...) through `execute`.
Answer concisely. If the past sessions don't hold the answer, say so."""

SQL_PROMPT = """You answer the user's questions using your past conversations with them.
/threads.sqlite is a read-only SQLite database of your past sessions: messages(session_id,
session_date, role, content, idx) has one row per message, idx being its position in the session,
and messages_fts is an FTS5 index over the same rows, e.g. `SELECT session_date, role, content FROM
messages_fts WHERE messages_fts MATCH 'degree OR graduat*' ORDER BY rank LIMIT 10`.
Query it with `sqlite3 -readonly /threads.sqlite "<sql>"` through `execute`.
Answer concisely. If the past sessions don't hold the answer, say so."""

# LongMemEval's chain-of-thought reader prompt (src/generation/run_generation.py), verbatim; the
# instruction supplies its "Current Date: ...\nQuestion: ..." lines.
FULL_PROMPT = (
    "I will give you several history chats between you and a user. Please answer the question based on the "
    "relevant chat history. Answer the question step by step: first extract all the relevant information, "
    "and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\n{}\nAnswer (step by step):"
)

# Everything `create_deep_agent` adds besides `execute`.
EXCLUDED_TOOLS = frozenset(
    {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "write_todos", "task"}
)
TYPES = {"user": "human", "assistant": "ai"}


def make_grep_graph(config: dict[str, object] | None = None) -> object:
    """Seed a local Agent Server, mount it at /threads with threadfs, and return the execute-only agent."""
    if not MOUNT.is_mount():
        seed_server()
        mount()
        SESSIONS.unlink()  # the agent searches /threads, not the raw file
    return agent(config, GREP_PROMPT)


def make_sql_graph(config: dict[str, object] | None = None) -> object:
    """Write /threads.sqlite and return the execute-only agent."""
    if not DATABASE.exists():
        write_sqlite()
        SESSIONS.unlink()  # the agent queries /threads.sqlite, not the raw file
    return agent(config, SQL_PROMPT)


def make_full_graph(config: dict[str, object] | None = None) -> object:
    """Return a one-step graph that answers with every session in the prompt."""
    history = "".join(
        f"\n### Session {i}:\nSession Date: {s['session_date']}\nSession Content:\n\n{json.dumps(s['turns'])}\n"
        for i, s in enumerate(sessions(), 1)
    )
    model = _build_model(_configurable(config))

    async def answer(state: MessagesState) -> dict:
        return {
            "messages": [
                await model.ainvoke(FULL_PROMPT.format(history, state["messages"][-1].content))
            ]
        }

    graph = StateGraph(MessagesState)  # ty: ignore[invalid-argument-type]  # ty rejects MessagesState as a TypedDict
    return graph.add_node(answer).add_edge(START, "answer").compile()


def agent(config: dict[str, object] | None, prompt: str) -> object:
    """A deep agent whose only tool is `execute`."""
    configurable = _configurable(config)
    profile = HarnessProfile(
        excluded_tools=EXCLUDED_TOOLS,
        general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
    )
    register_harness_profile(_model_name(configurable), profile)
    backend = LocalShellBackend(root_dir="/", virtual_mode=False, env={"PATH": os.environ["PATH"]})
    return create_deep_agent(
        model=_build_model(configurable), system_prompt=prompt, backend=backend
    )


def sessions() -> list[dict]:
    """The question's haystack: `{session_id, session_date, turns: [{role, content}]}`, in dataset order."""
    return json.loads(SESSIONS.read_text())["sessions"]


def seed_server() -> None:
    """Boot the image's message-store Agent Server and write one thread per session."""
    server = ["/opt/server/bin/langgraph", "dev", "--no-browser", "--no-reload"]
    subprocess.Popen(server, cwd="/opt/server/app")  # noqa: S603  # fixed command from the task image
    deadline = time.monotonic() + 120
    while True:
        try:
            urllib.request.urlopen(f"{SERVER}/ok", timeout=2)  # noqa: S310  # localhost
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    client = get_sync_client(url=SERVER)
    question_id = json.loads(SESSIONS.read_text())["question_id"]
    for s in sessions():
        metadata = {
            "question_id": question_id,
            "session_id": s["session_id"],
            "session_date": s["session_date"],
        }
        thread = client.threads.create(metadata=metadata, graph_id="store")
        messages = [
            {
                "type": TYPES[t["role"]],
                "content": t["content"],
                "additional_kwargs": {"timestamp": s["session_date"]},
            }
            for t in s["turns"]
        ]
        client.threads.update_state(thread["thread_id"], {"messages": messages}, as_node="noop")


def mount() -> None:
    """Start threadfs on /threads and wait for the mount."""
    MOUNT.mkdir(exist_ok=True)
    command = [
        "/usr/local/bin/threadfs",
        "--max-threads",
        "1000",
        "--fresh",
        "3600",
        str(MOUNT),
    ]  # sessions are static
    proc = subprocess.Popen(command, env={**os.environ, "LANGGRAPH_API_URL": SERVER})  # noqa: S603  # fixed command
    deadline = time.monotonic() + 10
    while not MOUNT.is_mount():
        if proc.poll() is not None or time.monotonic() > deadline:
            msg = "threadfs failed to mount /threads"
            raise RuntimeError(msg)
        time.sleep(0.05)


def write_sqlite() -> None:
    """Write the sessions to /threads.sqlite: a read-only `messages` table plus its FTS5 index `messages_fts`."""
    rows = [
        (s["session_id"], s["session_date"], t["role"], t["content"], idx)
        for s in sessions()
        for idx, t in enumerate(s["turns"])
    ]
    with closing(sqlite3.connect(DATABASE)) as db:
        db.execute(
            "CREATE TABLE messages (session_id TEXT, session_date TEXT, role TEXT, content TEXT, idx INTEGER)"
        )
        db.executemany("INSERT INTO messages VALUES (?, ?, ?, ?, ?)", rows)
        db.execute(
            "CREATE VIRTUAL TABLE messages_fts USING fts5(content, session_id UNINDEXED, session_date UNINDEXED, role UNINDEXED, content='messages')"
        )
        db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
        db.commit()
    DATABASE.chmod(0o444)
