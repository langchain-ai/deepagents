"""The graphs Harbor runs in each trial sandbox, one per arm.

- grep: a deep agent whose only tool is `execute`, with the question's sessions mounted at /threads by threadfs.
- sql: the same agent with /threads.sqlite, a read-only table of the same sessions (a stand-in for a threadfs view).
- full: every session in the prompt, LongMemEval's own reader prompt, no tools.

Each graph reads only its own question's sessions from the Agent Server: the task sets QUESTION_ID,
THREADS_URL and THREADS_TOKEN in the sandbox environment. The model comes from Harbor's `--model`.
"""

import json
import os
import sqlite3
import subprocess
import time
from contextlib import closing
from pathlib import Path

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import LocalShellBackend
from langchain.chat_models import init_chat_model
from langgraph.graph import START, MessagesState, StateGraph
from langgraph_sdk import get_client

QUESTION_ID = os.environ.get("QUESTION_ID", "")
THREADS_URL = os.environ.get("THREADS_URL", "http://localhost:2024")
HEADERS = {"X-Langsmith-Sandbox-Service-Token": os.environ["THREADS_TOKEN"]} if os.environ.get("THREADS_TOKEN") else {}
MOUNT = Path("/threads")
DATABASE = Path("/threads.sqlite")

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
EXCLUDED_TOOLS = frozenset({"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "write_todos", "task"})
ROLES = {"human": "user", "ai": "assistant"}


async def make_grep_graph(config: dict) -> object:
    """Mount the question's threads at /threads and return the execute-only agent."""
    if not MOUNT.is_mount():
        mount()
    return agent(config, GREP_PROMPT)


async def make_sql_graph(config: dict) -> object:
    """Write the question's sessions to /threads.sqlite and return the execute-only agent."""
    if not DATABASE.exists():
        write_sqlite(await sessions())
    return agent(config, SQL_PROMPT)


async def make_full_graph(config: dict) -> object:
    """Return a one-step graph that answers with every session in the prompt."""
    history = "".join(
        f"\n### Session {i}:\nSession Date: {date}\nSession Content:\n\n{json.dumps(turns)}\n"
        for i, (_, date, turns) in enumerate(await sessions(), 1)
    )
    model = init_chat_model(config["configurable"]["model"])

    async def answer(state: MessagesState) -> dict:
        return {"messages": [await model.ainvoke(FULL_PROMPT.format(history, state["messages"][-1].content))]}

    return StateGraph(MessagesState).add_node(answer).add_edge(START, "answer").compile()


def agent(config: dict, prompt: str) -> object:
    """A deep agent whose only tool is `execute`."""
    model = config["configurable"]["model"]
    profile = HarnessProfile(excluded_tools=EXCLUDED_TOOLS, general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False))
    register_harness_profile(model, profile)
    backend = LocalShellBackend(root_dir="/", virtual_mode=False, env={"PATH": os.environ["PATH"]})
    return create_deep_agent(model=model, system_prompt=prompt, backend=backend)


def mount() -> None:
    """Start threadfs on /threads, filtered to the question, and wait for the mount."""
    MOUNT.mkdir(exist_ok=True)
    env = {**os.environ, "LANGGRAPH_API_URL": THREADS_URL, "THREADFS_HEADERS": json.dumps(HEADERS)}
    filter_ = json.dumps({"question_id": QUESTION_ID})
    proc = subprocess.Popen(["threadfs", "--filter", filter_, "--max-threads", "1000", str(MOUNT)], env=env)
    deadline = time.monotonic() + 10
    while not MOUNT.is_mount():
        if proc.poll() is not None or time.monotonic() > deadline:
            msg = "threadfs failed to mount /threads"
            raise RuntimeError(msg)
        time.sleep(0.05)


async def sessions() -> list[tuple[str, str, list[dict]]]:
    """The question's sessions from the Agent Server as `(session_id, session_date, turns)`, oldest first."""
    client = get_client(url=THREADS_URL, headers=HEADERS)
    threads = await client.threads.search(metadata={"question_id": QUESTION_ID}, limit=1000)
    result = []
    for thread in sorted(threads, key=lambda t: t["metadata"]["session_date"]):
        state = await client.threads.get_state(thread["thread_id"])
        turns = [{"role": ROLES[m["type"]], "content": m["content"]} for m in state["values"]["messages"]]
        result.append((thread["metadata"]["session_id"], thread["metadata"]["session_date"], turns))
    return result


def write_sqlite(rows: list[tuple[str, str, list[dict]]]) -> None:
    """Write sessions to /threads.sqlite as a read-only `messages` table plus its FTS5 index `messages_fts`."""
    with closing(sqlite3.connect(DATABASE)) as db:
        db.execute("CREATE TABLE messages (session_id TEXT, session_date TEXT, role TEXT, content TEXT, idx INTEGER)")
        db.executemany(
            "INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
            [(sid, date, t["role"], t["content"], idx) for sid, date, turns in rows for idx, t in enumerate(turns)],
        )
        db.execute(
            "CREATE VIRTUAL TABLE messages_fts USING fts5(content, session_id UNINDEXED, session_date UNINDEXED, role UNINDEXED, content='messages')"
        )
        db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
        db.commit()
    DATABASE.chmod(0o444)
