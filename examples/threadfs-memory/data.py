"""LongMemEval-S questions and their haystack sessions."""

import json
import sqlite3
from pathlib import Path

import httpx

DATA_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_s"
DATA_PATH = Path(__file__).parent / "data" / "longmemeval_s"


def load_questions(path: Path, limit: int | None, question_types: list[str] | None) -> list[dict]:
    """Load questions, keeping `limit` of them spread evenly across the file (it is grouped by type)."""
    if not path.exists():
        download(path)
    questions = json.loads(path.read_text())
    if question_types:
        questions = [q for q in questions if q["question_type"] in question_types]
    if limit:
        questions = questions[:: max(1, len(questions) // limit)][:limit]
    return questions


def download(path: Path) -> None:
    """Download LongMemEval-S (~280 MB) from Hugging Face."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", DATA_URL, follow_redirects=True, timeout=None) as response:
        response.raise_for_status()
        with path.open("wb") as f:
            for chunk in response.iter_bytes():
                f.write(chunk)


def sessions(question: dict) -> list[tuple[str, str, list[dict]]]:
    """The question's haystack as `(session_id, session_date, turns)`, turns being `{role, content}`."""
    return [
        (sid, date, [{"role": t["role"], "content": t["content"]} for t in turns])
        for sid, date, turns in zip(question["haystack_session_ids"], question["haystack_dates"], question["haystack_sessions"], strict=True)
    ]


def write_sqlite(question: dict, path: Path) -> None:
    """Write the question's sessions to a read-only SQLite file with one `messages` table."""
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE messages (session_id TEXT, session_date TEXT, role TEXT, content TEXT, idx INTEGER)")
        db.executemany(
            "INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
            [(sid, date, turn["role"], turn["content"], idx) for sid, date, turns in sessions(question) for idx, turn in enumerate(turns)],
        )
    db.close()
    path.chmod(0o444)
