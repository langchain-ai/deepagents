"""Graphs for the threadfs memory experiment on LongMemEval-S (`datasets/threadfs-memory`).

They follow the LongMemEval V1 runners of "The bitter lesson for agent memory"
(github.com/clavia-labs/agent-memory-benchmarks, `benchmarks/longmemeval-v1`, `lib/sessions.ts`):
a fresh agent per question with the same user prompt, system prompt and output budget. Each
trial's sandbox holds its question's haystack in /task/sessions.json (no answers). The arms:

- `threadfs-sql`: the essay's raw-log tools (`sessions_list`, `sessions_search` over FTS5,
  `sessions_read`, `sessions_query` over SQL) on the same index schema and limits.
- `threadfs-grep`: the same agent and prompt, but its only tool is a shell, with the sessions seeded
  into a local Agent Server and mounted read-only at /threads by threadfs.
- `threadfs-full`: the essay's bare in-context baseline: every session in the system prompt, no tools.
"""

import json
import os
import re
import sqlite3
import subprocess
import time
import urllib.request
from contextlib import closing
from pathlib import Path

from deepagents.backends import LocalShellBackend
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph

# Sibling module: Harbor loads graphs with the project dir on sys.path, and the arms build models like the other graphs.
from langgraph_agent import _build_model, _configurable  # ty: ignore[unresolved-import]
from langgraph_sdk import get_sync_client

SESSIONS = Path("/task/sessions.json")
MOUNT = Path("/threads")
INDEX = Path("/threads.sqlite")
SERVER = "http://127.0.0.1:2024"
AGENT_LOGS = Path("/logs/agent")  # collected with the trial
MAX_OUTPUT_TOKENS = 16_384  # the essay's per-call output budget
# The essay's tool limits (DEFAULT_MULTI_SESSION_LOG_POLICY).
POLICY = {
    "maxListResults": 50,
    "maxSearchResults": 25,
    "maxReadTurns": 60,
    "maxSqlRows": 100,
    "maxRecordChars": 32_768,
    "maxQueryChars": 8_192,
    "maxSnippetTokens": 32,
}

SQL_PROMPT = """You are answering a question about a user's past conversation history.
Each past session is stored verbatim in its own SQLite log and synced into a cross-session index.
Use sessions_search (FTS5), sessions_read (read turns from a session DB), sessions_list (chronological session overview), and sessions_query (read-only SQL over sessions and turns) to find the exact evidence.
For multi-session, temporal, or knowledge-update questions, check session dates and verify whether later sessions updated earlier facts.
Answer concisely and directly. If the logs do not contain enough information to answer, say so clearly."""

# The essay's prompt with its tool line swapped for the shell over threadfs; everything else is identical.
GREP_PROMPT = """You are answering a question about a user's past conversation history.
Each past session is stored verbatim as a read-only thread under /threads/<thread_id>/: thread.md holds its turns, each heading carrying the session date, and metadata.json its session_id and session_date.
Use execute (shell commands such as ls, grep, rg and cat over /threads) to find the exact evidence.
For multi-session, temporal, or knowledge-update questions, check session dates and verify whether later sessions updated earlier facts.
Answer concisely and directly. If the logs do not contain enough information to answer, say so clearly."""

TYPES = {"user": "human", "assistant": "ai"}


def make_sql_graph(config: dict[str, object] | None = None) -> object:
    """The essay's raw-log agent: four session tools over a SQLite + FTS5 index."""
    if not INDEX.exists():
        write_index()
        SESSIONS.unlink()  # the agent reads through its tools, not the raw file
    tools = [sessions_list, sessions_search, sessions_read, sessions_query]
    return create_agent(model(config), tools, system_prompt=SQL_PROMPT).with_config(
        recursion_limit=1000
    )


def make_grep_graph(config: dict[str, object] | None = None) -> object:
    """The same agent with a shell over the sessions mounted at /threads by threadfs."""
    if not MOUNT.is_mount():
        seed_server()
        mount()
        SESSIONS.unlink()  # the agent searches /threads, not the raw file
    return create_agent(model(config), [execute], system_prompt=GREP_PROMPT).with_config(
        recursion_limit=1000
    )


def make_full_graph(config: dict[str, object] | None = None) -> object:
    """The essay's bare in-context baseline: the dated haystack as the system prompt, no tools."""
    parts = [
        "You are answering a question about a user's past conversation history.",
        "Use only the conversation history below. Answer concisely and directly.",
        "If the history does not contain enough information to answer, say so clearly.",
        "",
        "=== CONVERSATION HISTORY ===",
    ]
    for s in sessions():
        parts.append(f"\n--- Session {s['session_index']} ({s['session_date']}) ---")
        parts += [
            f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['content']}" for t in s["turns"]
        ]
    system, llm = SystemMessage("\n".join(parts)), model(config)

    async def answer(state: MessagesState) -> dict:
        return {"messages": [await llm.ainvoke([system, *state["messages"]])]}

    graph = StateGraph(MessagesState)  # ty: ignore[invalid-argument-type]  # ty rejects MessagesState as a TypedDict
    return graph.add_node(answer).add_edge(START, "answer").compile()


def model(config: dict[str, object] | None) -> BaseChatModel:
    """The run's model, with the essay's output budget unless the run sets one."""
    configurable = _configurable(config)
    kwargs = {"max_tokens": MAX_OUTPUT_TOKENS, **dict(configurable.get("model_kwargs") or {})}
    return _build_model({**configurable, "model_kwargs": kwargs})


def sessions() -> list[dict]:
    """The question's haystack, in dataset order: `{session_id, session_index, session_date, turns}`."""
    return json.loads(SESSIONS.read_text())["sessions"]


def clip(text: str, limit: int = POLICY["maxRecordChars"]) -> str:
    """Cut text to the essay's per-record limit."""
    return text[:limit]


# ---------------------------------------------------------------- threadfs-grep


_shell = LocalShellBackend(
    root_dir="/",
    virtual_mode=False,
    env={"PATH": os.environ.get("PATH", "")},
    max_output_bytes=POLICY["maxRecordChars"],
)


@tool
def execute(command: str) -> str:
    """Run a shell command (bash) and return its combined stdout and stderr."""
    result = _shell.execute(command)
    return f"{result.output}\n[exit code {result.exit_code}]"


def seed_server() -> None:
    """Boot the image's message-store Agent Server and write one thread per session."""
    server = ["/opt/server/bin/langgraph", "dev", "--no-browser", "--no-reload"]
    subprocess.Popen(server, cwd="/opt/server/app", **_detached("langgraph-dev.log"))  # noqa: S603  # fixed command from the task image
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


def _detached(log: str) -> dict:
    """Popen options for a daemon that outlives the graph: its own session, logging to Harbor's agent log dir.

    Inheriting the runner's stdout would keep Harbor's agent command open until its timeout.
    """
    return {
        "stdin": subprocess.DEVNULL,
        "stdout": (AGENT_LOGS / log).open("ab"),
        "stderr": subprocess.STDOUT,
        "start_new_session": True,
    }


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
    env = {**os.environ, "LANGGRAPH_API_URL": SERVER}
    proc = subprocess.Popen(command, env=env, **_detached("threadfs.log"))  # noqa: S603  # fixed command
    deadline = time.monotonic() + 10
    while not MOUNT.is_mount():
        if proc.poll() is not None or time.monotonic() > deadline:
            msg = "threadfs failed to mount /threads"
            raise RuntimeError(msg)
        time.sleep(0.05)


# ---------------------------------------------------------------- threadfs-sql: the essay's session tools


def write_index() -> None:
    """Write the essay's global session index: `sessions`, `turns` and the FTS5 table `turns_fts`."""
    with closing(sqlite3.connect(INDEX)) as db:
        db.executescript("""
            CREATE TABLE sessions (session_id TEXT PRIMARY KEY, session_index INTEGER NOT NULL, date TEXT NOT NULL,
                turn_count INTEGER NOT NULL, preview TEXT NOT NULL);
            CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, session_index INTEGER NOT NULL,
                date TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, UNIQUE(session_id, seq));
            CREATE VIRTUAL TABLE turns_fts USING fts5(content, content='turns', content_rowid='id', tokenize='porter unicode61');
        """)
        for s in sessions():
            turns = s["turns"]
            preview = clip(f"{turns[0]['role']}: {turns[0]['content']}", 160) if turns else ""
            db.execute(
                "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
                (s["session_id"], s["session_index"], s["session_date"], len(turns), preview),
            )
            db.executemany(
                "INSERT INTO turns (session_id, session_index, date, seq, role, content) VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (
                        s["session_id"],
                        s["session_index"],
                        s["session_date"],
                        i,
                        t["role"],
                        t["content"],
                    )
                    for i, t in enumerate(turns)
                ],
            )
        db.execute("INSERT INTO turns_fts(turns_fts) VALUES ('rebuild')")
        db.commit()


def _rows(sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(f"file:{INDEX}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return db.execute(sql, params).fetchall()


def _date_filter(
    column: str, from_date: str | None, to_date: str | None
) -> tuple[list[str], list[str]]:
    """The essay's date filters: YYYY/MM/DD prefix comparison on `column`."""
    where, params = [], []
    if from_date:
        where.append(f"{column} >= ?")
        params.append(from_date)
    if to_date:
        where.append(f"{column} <= ?")
        params.append(f"{to_date}\uffff")
    return where, params


@tool
def sessions_list(
    from_date: str | None = None,
    to_date: str | None = None,
    cursor: int | None = None,
    limit: int | None = None,
) -> str:
    """List past conversation sessions in chronological order with sessionIndex, sessionId, date, turnCount, and a short first-turn preview. Optionally filter by fromDate/toDate (YYYY/MM/DD prefix comparison) or paginate with cursor and limit."""
    where, params = _date_filter("date", from_date, to_date)
    clause = f"WHERE {' AND '.join(where)}" if where else ""
    total = _rows(f"SELECT COUNT(*) FROM sessions {clause}", tuple(params))[0][0]  # noqa: S608  # fixed column names
    start, size = cursor or 0, min(limit or POLICY["maxListResults"], POLICY["maxListResults"])
    sql = f"SELECT * FROM sessions {clause} ORDER BY session_index LIMIT ? OFFSET ?"  # noqa: S608  # fixed column names
    rows = _rows(sql, (*params, size, start))
    listed = [
        {
            "sessionIndex": r["session_index"],
            "sessionId": r["session_id"],
            "date": r["date"],
            "turnCount": r["turn_count"],
            "preview": r["preview"],
        }
        for r in rows
    ]
    next_cursor = start + len(rows) if start + len(rows) < total else None
    return json.dumps(
        {"totalSessions": total, "sessions": listed, "nextCursor": next_cursor, "policy": POLICY}
    )


@tool
def sessions_search(
    query: str,
    session_ids: list[str] | None = None,
    from_date: str | None = None,
    to_date: str | None = None,
    role: str | None = None,
    limit: int | None = None,
) -> str:
    """Full-text search across all past session logs using SQLite FTS5 MATCH syntax (porter unicode61 tokenizer; supports quoted phrases, AND, OR, NOT, prefix*). Lower scores rank better. Optionally filter by sessionIds, fromDate, toDate, or role. Use sessions_read with sessionId and seq to read surrounding context."""
    if len(query) > POLICY["maxQueryChars"]:
        return f"Query exceeds maxQueryChars {POLICY['maxQueryChars']}"
    where, params = _date_filter("t.date", from_date, to_date)
    where, params = ["turns_fts MATCH ?", *where], [query, *params]
    if session_ids:
        where.append(f"t.session_id IN ({', '.join('?' * len(session_ids))})")
        params += session_ids
    if role:
        where.append("t.role = ?")
        params.append(role)
    size = min(limit or POLICY["maxSearchResults"], POLICY["maxSearchResults"])
    sql = f"""SELECT t.session_id, t.session_index, t.date, t.seq, t.role, bm25(turns_fts) AS score,
        snippet(turns_fts, 0, '[', ']', '...', {POLICY["maxSnippetTokens"]}) AS snippet
        FROM turns_fts JOIN turns t ON t.id = turns_fts.rowid WHERE {" AND ".join(where)} ORDER BY score LIMIT ?"""  # noqa: S608
    try:
        rows = _rows(sql, (*params, size + 1))
    except sqlite3.Error as e:
        return str(e)
    hits = [
        {"sessionId": r["session_id"], "sessionIndex": r["session_index"], "date": r["date"], "seq": r["seq"], "role": r["role"],
         "score": r["score"], "snippet": clip(r["snippet"]), "truncated": len(r["snippet"]) > POLICY["maxRecordChars"]}
        for r in rows[:size]
    ]  # fmt: skip
    return json.dumps({"hits": hits, "more": len(rows) > size, "policy": POLICY})


@tool
def sessions_read(
    session_id: str,
    from_seq: int | None = None,
    to_seq: int | None = None,
    limit: int | None = None,
) -> str:
    """Read verbatim turns directly from a single session's SQLite database. Optionally specify fromSeq and toSeq (0-based turn indices) to read a window around a search hit."""
    meta = _rows("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
    if not meta:
        return f"Unknown sessionId: {session_id}"
    size = min(limit or POLICY["maxReadTurns"], POLICY["maxReadTurns"])
    rows = _rows(
        "SELECT seq, role, content FROM turns WHERE session_id = ? AND seq >= ? AND seq <= ? ORDER BY seq LIMIT ?",
        (session_id, from_seq or 0, meta[0]["turn_count"] if to_seq is None else to_seq, size + 1),
    )
    remaining, turns = POLICY["maxRecordChars"], []
    for r in rows[:size]:
        text = clip(r["content"], max(256, remaining))
        remaining = max(0, remaining - len(text))
        turns.append(
            {
                "seq": r["seq"],
                "role": r["role"],
                "content": text,
                "truncated": len(text) < len(r["content"]),
            }
        )
    m = meta[0]
    return json.dumps({"sessionId": m["session_id"], "sessionIndex": m["session_index"], "date": m["date"], "turnCount": m["turn_count"],
                       "turns": turns, "more": len(rows) > size, "policy": POLICY})  # fmt: skip


@tool
def sessions_query(sql: str) -> str:
    """Execute one read-only SQLite SELECT over the global synced session index. Available tables: sessions(session_id, session_index, date, turn_count, preview) and turns(session_id, session_index, date, seq, role, content). Useful for chronological sorting, counting, date-range scans, or LIKE queries."""
    sql = sql.strip()
    if len(sql) > POLICY["maxQueryChars"]:
        return f"SQL exceeds maxQueryChars {POLICY['maxQueryChars']}"
    if not re.match(r"^(SELECT|WITH)\b", sql, re.IGNORECASE):
        return "Only read-only SELECT or WITH queries are allowed"
    try:
        rows = _rows(sql)
    except sqlite3.Error as e:
        return str(e)
    kept = [dict(r) for r in rows[: POLICY["maxSqlRows"]]]
    text = json.dumps({"columns": list(kept[0]) if kept else [], "rows": kept})
    return json.dumps(
        {
            "text": clip(text),
            "truncated": len(text) > POLICY["maxRecordChars"],
            "moreRows": len(rows) > POLICY["maxSqlRows"],
            "policy": POLICY,
        }
    )
