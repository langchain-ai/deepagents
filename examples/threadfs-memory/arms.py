"""The three ways of answering a LongMemEval question.

- grep: a deep agent whose only tool is `execute`, over a threadfs mount of the question's sessions.
- sql: the same agent over a read-only SQLite file of the sessions (a stand-in for a threadfs view).
- full: every session in the prompt (LongMemEval's own reader prompt), no tools.
"""

import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from deepagents import GeneralPurposeSubagentProfile, HarnessProfile, create_deep_agent, register_harness_profile
from deepagents.backends import LocalShellBackend
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from data import sessions, write_sqlite

THREADFS_BIN = os.environ.get("THREADFS_BIN", "threadfs")

GREP_PROMPT = """You answer the user's questions using your past conversations with them.
./threads/ holds one directory per past session, read-only: thread.md is the conversation, one
"## human [date]" or "## ai [date]" heading per message, and metadata.json has the session_id and
session_date. Search them with shell commands (ls, grep, rg, cat, ...) through `execute`.
Answer concisely. If the past sessions don't hold the answer, say so."""

SQL_PROMPT = """You answer the user's questions using your past conversations with them.
./threads.sqlite is a read-only SQLite database of your past sessions with one table:
messages(session_id, session_date, role, content, idx), one row per message, idx being its
position in the session. Query it with `sqlite3 -readonly threads.sqlite "<sql>"` through `execute`.
Answer concisely. If the past sessions don't hold the answer, say so."""

# LongMemEval's chain-of-thought reader prompt (src/generation/run_generation.py), verbatim.
FULL_PROMPT = (
    "I will give you several history chats between you and a user. Please answer the question based on the "
    "relevant chat history. Answer the question step by step: first extract all the relevant information, "
    "and then reason over the information to get the answer.\n\n\nHistory Chats:\n\n{}\n\nCurrent Date: {}\n"
    "Question: {}\nAnswer (step by step):"
)

# Everything `create_deep_agent` adds besides `execute`.
EXCLUDED_TOOLS = frozenset({"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "write_todos", "task"})


def execute_only(model: str) -> None:
    """Register a harness profile that leaves the model with `execute` as its only tool."""
    register_harness_profile(
        model,
        HarnessProfile(
            excluded_tools=EXCLUDED_TOOLS,
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )


@contextmanager
def threadfs(question_id: str, mountpoint: Path) -> Iterator[None]:
    """Mount the question's threads at `mountpoint` for the duration of the block."""
    mountpoint.mkdir()
    filter_ = json.dumps({"question_id": question_id})
    proc = subprocess.Popen([THREADFS_BIN, "--filter", filter_, "--max-threads", "1000", str(mountpoint)])
    try:
        deadline = time.monotonic() + 10
        while not mountpoint.is_mount():
            if proc.poll() is not None or time.monotonic() > deadline:
                msg = f"threadfs failed to mount {mountpoint}"
                raise RuntimeError(msg)
            time.sleep(0.05)
        yield
    finally:
        subprocess.run(["umount", str(mountpoint)], check=False)
        proc.wait(timeout=10)


async def run_agent(model: str | BaseChatModel, arm: str, question: dict, workdir: Path) -> list[BaseMessage]:
    """Run the grep or sql agent on one question with `workdir` as its working directory."""
    agent = create_deep_agent(
        model=model,
        system_prompt=GREP_PROMPT if arm == "grep" else SQL_PROMPT,
        backend=LocalShellBackend(root_dir=workdir, virtual_mode=False, env={"PATH": os.environ["PATH"]}),
    )
    ask = f"Current date: {question['question_date']}\nQuestion: {question['question']}"
    if arm == "sql":
        write_sqlite(question, workdir / "threads.sqlite")
        result = await agent.ainvoke({"messages": [{"role": "user", "content": ask}]})
    else:
        with threadfs(question["question_id"], workdir / "threads"):
            result = await agent.ainvoke({"messages": [{"role": "user", "content": ask}]})
    return result["messages"]


async def run_full(model: str | BaseChatModel, question: dict) -> list[BaseMessage]:
    """Answer with every session in the prompt, formatted as LongMemEval's reader does."""
    history = "".join(
        f"\n### Session {i}:\nSession Date: {date}\nSession Content:\n\n{json.dumps(turns)}\n"
        for i, (_, date, turns) in enumerate(sessions(question), 1)
    )
    llm = init_chat_model(model) if isinstance(model, str) else model
    prompt = FULL_PROMPT.format(history, question["question_date"], question["question"])
    answer: AIMessage = await llm.ainvoke(prompt)
    return [answer]
